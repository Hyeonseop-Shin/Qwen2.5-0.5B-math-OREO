#!/usr/bin/env python3
"""
Multi-Process Trajectory Generation for Offline RL.

Generates offline trajectories from GSM8K using the SFT model.
Produces a JSONL file with (prompt, completion, reward) tuples.
Used for both OREO and ILQL training.

Usage:
    # Run with 4 processes per GPU on 4 GPUs (16 total processes)
    python generate_trajectories.py --num_gpus 4 --procs_per_gpu 4

    # Quick test
    python generate_trajectories.py --num_gpus 4 --procs_per_gpu 4 --max_samples 100

    # With ground truth replacement (useful for OREO)
    python generate_trajectories.py --add-ground-truth
"""

import os
import sys

# Suppress NumExpr threads warning
os.environ["NUMEXPR_MAX_THREADS"] = "16"
os.environ["NUMEXPR_NUM_THREADS"] = "16"

import re
import argparse
import logging
import warnings

# Suppress warnings globally
warnings.filterwarnings("ignore", message=".*NumExpr.*")
logging.getLogger("accelerate.utils.modeling").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
import json
import tempfile
import multiprocessing as mp
from typing import List, Dict, Any, Optional

# NOTE: Do NOT import torch here - it must be imported AFTER setting CUDA_VISIBLE_DEVICES in workers

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging - will be set per process
logging.basicConfig(
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# System prompt for math problems - must match SFT training format
MATH_SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""


def create_ground_truth_completion(ground_truth: str) -> str:
    """
    Create a ground truth completion in the expected format.

    GSM8K ground truth format: "reasoning text\n#### NUMBER"
    Output format: "<think>reasoning</think>\n#### NUMBER"
    """
    answer_match = re.search(r'####\s*(\S+)', ground_truth)
    if answer_match:
        answer = answer_match.group(1).strip()
        reasoning = ground_truth.split('####')[0].strip()
    else:
        reasoning = "The answer is"
        answer = ground_truth.strip()

    return f"<think>\n{reasoning}\n</think>\n#### {answer}"


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-process trajectory generation for offline RL training"
    )

    # Model
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to SFT model checkpoint. If not specified, uses latest."
    )

    # Multi-process settings
    parser.add_argument("--num_gpus", type=int, default=8,
                        help="Number of GPUs to use")
    parser.add_argument("--procs_per_gpu", type=int, default=4,
                        help="Number of processes per GPU")

    # Generation settings
    parser.add_argument("--num_trajectories", type=int, default=16,
                        help="Number of trajectories per problem")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=1024)

    # Dataset
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max GSM8K samples to process (None = all)")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="Path to custom dataset JSONL (overrides GSM8K). "
                             "Format: {\"question\": str, \"answer\": str} per line")

    # Output
    parser.add_argument(
        "--output_path", type=str,
        default=None,
        help="Output path for trajectories. Default: ./generate_trajectories/offline_dataset.jsonl"
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42)

    # Ground truth replacement (useful for ensuring some correct examples)
    parser.add_argument("--add-ground-truth", action="store_true", default=False,
                        help="Replace one trajectory with ground truth if none are correct")

    return parser.parse_args()


# =============================================================================
# Worker Process
# =============================================================================

def worker_generate(
    worker_id: int,
    gpu_id: int,
    problems: List[Dict[str, Any]],
    model_path: str,
    num_trajectories: int,
    gen_config: Dict[str, Any],
    output_file: str,
    is_main: bool,
    add_ground_truth: bool = False
):
    """
    Worker function that runs on a specific GPU.

    Args:
        worker_id: Global worker ID (0 = main process for logging)
        gpu_id: GPU to use
        problems: List of problems to process
        model_path: Path to model checkpoint
        num_trajectories: Trajectories per problem
        gen_config: Generation config dict
        output_file: Temp file to write results
        is_main: Whether this is the main process (for logging)
        add_ground_truth: Replace one trajectory with GT if none correct
    """
    # CRITICAL: Set GPU BEFORE importing torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # Suppress NumExpr warning in worker
    os.environ["NUMEXPR_MAX_THREADS"] = "16"

    # Suppress "PyTorch version X available" message from accelerate/transformers
    import logging as _logging
    _logging.getLogger("accelerate.utils.modeling").setLevel(_logging.ERROR)
    _logging.getLogger("transformers.modeling_utils").setLevel(_logging.ERROR)

    # Now import torch and transformers AFTER setting CUDA_VISIBLE_DEVICES
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, logging as transformers_logging
    from tqdm import tqdm

    # Suppress transformers warnings
    transformers_logging.set_verbosity_error()
    warnings.filterwarnings("ignore", message=".*logits.*model output.*")
    warnings.filterwarnings("ignore", message=".*NumExpr.*")

    # Import reward functions
    from algorithms.OREO.reward_functions import compute_single_reward, apply_qwen_chat_template, extract_gsm8k_ground_truth

    # Configure logging only for main process
    if is_main:
        logging.basicConfig(
            format="%(asctime)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=logging.INFO,
            force=True
        )
    else:
        logging.basicConfig(level=logging.ERROR, force=True)

    local_logger = logging.getLogger(__name__)

    device = torch.device("cuda:0")  # Always 0 since we set CUDA_VISIBLE_DEVICES

    # Load model and tokenizer
    if is_main:
        local_logger.info(f"Worker {worker_id} (GPU {gpu_id}): Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Add <think> and </think> tokens if not already present
    special_tokens = []
    if "<think>" not in tokenizer.get_vocab():
        special_tokens.append("<think>")
    if "</think>" not in tokenizer.get_vocab():
        special_tokens.append("</think>")
    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=True
    )

    # Resize model embeddings if tokenizer has new tokens
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    model.eval()
    model = model.to(device)

    if is_main:
        local_logger.info(f"Worker {worker_id} (GPU {gpu_id}): Starting generation for {len(problems)} problems...")

    # Generate trajectories
    trajectories = []

    progress = tqdm(
        problems,
        desc=f"Worker {worker_id} (GPU {gpu_id})",
        disable=not is_main,
        position=0
    )

    for problem in progress:
        question = problem["question"]
        ground_truth = extract_gsm8k_ground_truth(problem["answer"])

        # Build prompt
        messages = [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ]
        prompt = apply_qwen_chat_template(tokenizer, messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False, truncation=True, max_length=256)

        # Generate trajectories for this problem
        problem_trajectories = []
        for _ in range(num_trajectories):
            completion = generate_completion(
                model, tokenizer, prompt_ids, gen_config, device, torch
            )
            reward = compute_single_reward(completion, ground_truth)

            problem_trajectories.append({
                "prompt": prompt,
                "completion": completion,
                "reward": reward,
                "ground_truth": ground_truth,
            })

        # Optionally replace with ground truth if none are correct
        if add_ground_truth:
            any_correct = any(t["reward"] > 0.5 for t in problem_trajectories)
            if not any_correct and len(problem_trajectories) > 0:
                gt_completion = create_ground_truth_completion(problem["answer"])
                gt_reward = compute_single_reward(gt_completion, ground_truth)
                problem_trajectories[-1] = {
                    "prompt": prompt,
                    "completion": gt_completion,
                    "reward": gt_reward,
                    "ground_truth": ground_truth,
                    "is_ground_truth": True,
                }

        trajectories.extend(problem_trajectories)

        if is_main:
            correct = sum(1 for t in problem_trajectories if t["reward"] > 0.5)
            progress.set_postfix({"correct": f"{correct}/{num_trajectories}", "total": len(trajectories)})

    # Write results to temp file
    with open(output_file, "w") as f:
        for traj in trajectories:
            f.write(json.dumps(traj) + "\n")

    if is_main:
        local_logger.info(f"Worker {worker_id}: Generated {len(trajectories)} trajectories")

    return len(trajectories)


def generate_completion(
    model,
    tokenizer,
    prompt_ids: List[int],
    config: Dict[str, Any],
    device,
    torch_module
) -> str:
    """Generate a single completion from prompt IDs."""
    with torch_module.no_grad():
        input_ids = torch_module.tensor([prompt_ids], device=device)

        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=config["max_new_tokens"],
            do_sample=True,
            temperature=config["temperature"],
            top_p=config["top_p"],
            top_k=config["top_k"],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

        completion_ids = outputs[0, len(prompt_ids):].tolist()
        # Keep <think> and </think> tokens, only skip other special tokens like <|im_end|>
        text = tokenizer.decode(completion_ids, skip_special_tokens=False)
        # Remove only the end-of-sequence tokens
        for token in ['<|im_end|>', '<|endoftext|>']:
            text = text.replace(token, '')
        return text.strip()


# =============================================================================
# Main Process
# =============================================================================

def get_latest_checkpoint() -> str:
    """Get the latest SFT checkpoint path."""
    from algorithms.OREO.config import list_available_checkpoints
    checkpoints = list_available_checkpoints()
    if not checkpoints:
        raise ValueError("No SFT checkpoints found")
    return checkpoints[0]  # Returns 'best' first due to sorting


def load_gsm8k_problems(split: str, max_samples: Optional[int], seed: int) -> List[Dict[str, Any]]:
    """Load GSM8K problems."""
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split=split)

    if max_samples is not None and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))

    return [{"question": ex["question"], "answer": ex["answer"]} for ex in dataset]


def load_custom_dataset(dataset_path: str, max_samples: Optional[int], seed: int) -> List[Dict[str, Any]]:
    """
    Load custom dataset from JSONL file.

    Expected format: {"question": str, "answer": str} per line
    """
    import random

    problems = []
    with open(dataset_path, "r") as f:
        for line in f:
            item = json.loads(line.strip())
            problems.append({
                "question": item["question"],
                "answer": item["answer"]
            })

    # Sample if needed
    if max_samples is not None and max_samples < len(problems):
        random.seed(seed)
        problems = random.sample(problems, max_samples)

    return problems


def distribute_problems(
    problems: List[Dict[str, Any]],
    num_workers: int
) -> List[List[Dict[str, Any]]]:
    """Distribute problems evenly across workers."""
    chunks = [[] for _ in range(num_workers)]
    for i, problem in enumerate(problems):
        chunks[i % num_workers].append(problem)
    return chunks


def merge_results(temp_files: List[str], output_path: str):
    """Merge all temp files into final output."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    total = 0
    correct = 0

    with open(output_path, "w") as out_f:
        for temp_file in temp_files:
            if os.path.exists(temp_file):
                with open(temp_file, "r") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        traj = json.loads(line)
                        total += 1
                        if traj.get("reward", 0) > 0.5:
                            correct += 1
                # Clean up temp file
                os.remove(temp_file)

    return total, correct


def get_dataset_name(dataset_path: Optional[str]) -> str:
    """Extract dataset name from path or return 'gsm8k' for default."""
    if dataset_path is None:
        return "gsm8k"
    # Extract filename without extension
    basename = os.path.basename(dataset_path)
    name = os.path.splitext(basename)[0]
    # If it looks like a formatted name, extract the base dataset
    if "_" in name:
        return name.split("_")[0]
    return name


def main():
    """Main entry point."""
    args = parse_args()

    # Determine dataset name and set default output path
    dataset_name = get_dataset_name(args.dataset_path)

    if args.output_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Create output directory: offline_dataset/{dataset}/
        output_dir = os.path.join(script_dir, "offline_dataset", dataset_name)
        os.makedirs(output_dir, exist_ok=True)

        # Generate filename: {dataset}_temp{temp}_topp{topp}_traj{traj}.jsonl
        # Convert temperature and top_p to integer format (e.g., 0.8 -> 80, 0.95 -> 95)
        temp_str = str(int(args.temperature * 100)).replace("100", "10")  # 1.0 -> 10
        topp_str = str(int(args.top_p * 100))
        filename = f"{dataset_name}_temp{temp_str}_topp{topp_str}_traj{args.num_trajectories}.jsonl"
        args.output_path = os.path.join(output_dir, filename)

    # Configure logging for main process
    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
        force=True
    )

    # Get model path
    model_path = args.model_path or get_latest_checkpoint()

    # Calculate total workers
    num_workers = args.num_gpus * args.procs_per_gpu

    logger.info("=" * 60)
    logger.info("Multi-Process Trajectory Generation")
    logger.info("=" * 60)
    logger.info(f"Number of GPUs: {args.num_gpus}")
    logger.info(f"Processes per GPU: {args.procs_per_gpu}")
    logger.info(f"Total workers: {num_workers}")
    logger.info(f"Model: {model_path}")
    logger.info(f"Trajectories per problem: {args.num_trajectories}")
    logger.info(f"Temperature: {args.temperature}")
    logger.info(f"Top-p: {args.top_p}")
    logger.info(f"Max samples: {args.max_samples or 'All'}")
    logger.info(f"Add ground truth if none correct: {args.add_ground_truth}")
    if args.dataset_path:
        logger.info(f"Custom dataset: {args.dataset_path}")
    logger.info(f"Output: {args.output_path}")
    logger.info("=" * 60)

    # Load problems
    if args.dataset_path:
        logger.info(f"Loading custom dataset from {args.dataset_path}...")
        problems = load_custom_dataset(args.dataset_path, args.max_samples, args.seed)
    else:
        logger.info("Loading GSM8K dataset...")
        problems = load_gsm8k_problems(args.split, args.max_samples, args.seed)
    logger.info(f"Loaded {len(problems)} problems")

    # Distribute problems across workers
    problem_chunks = distribute_problems(problems, num_workers)

    # Create temp files for each worker
    temp_dir = tempfile.mkdtemp()
    temp_files = [os.path.join(temp_dir, f"worker_{i}.jsonl") for i in range(num_workers)]

    # Generation config
    gen_config = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
    }

    # Create worker arguments
    worker_args = []
    for worker_id in range(num_workers):
        gpu_id = worker_id // args.procs_per_gpu
        is_main = (worker_id == 0)

        worker_args.append((
            worker_id,
            gpu_id,
            problem_chunks[worker_id],
            model_path,
            args.num_trajectories,
            gen_config,
            temp_files[worker_id],
            is_main,
            args.add_ground_truth
        ))

    logger.info(f"Starting {num_workers} worker processes...")
    logger.info(f"GPU assignment: Workers 0-{args.procs_per_gpu-1} -> GPU 0, "
                f"Workers {args.procs_per_gpu}-{2*args.procs_per_gpu-1} -> GPU 1, ...")

    # Use spawn method for CUDA compatibility
    ctx = mp.get_context("spawn")

    # Run workers in parallel
    with ctx.Pool(num_workers) as pool:
        results = pool.starmap(worker_generate, worker_args)

    # Merge results
    logger.info("Merging results from all workers...")
    total, correct = merge_results(temp_files, args.output_path)

    # Clean up temp directory
    os.rmdir(temp_dir)

    # Log final statistics
    logger.info("=" * 60)
    logger.info("Generation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total trajectories: {total}")
    logger.info(f"Correct: {correct} ({correct/total*100:.1f}%)" if total > 0 else "Correct: 0")
    logger.info(f"Incorrect: {total - correct}")
    logger.info(f"Output saved to: {args.output_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
