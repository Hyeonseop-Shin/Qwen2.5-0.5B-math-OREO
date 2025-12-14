#!/usr/bin/env python3
"""
Multi-GPU Evaluation on GSM8K.

Uses all available GPUs to evaluate model in parallel.
Each GPU evaluates a shard of the test set.

Usage:
    python evaluate_multigpu.py --checkpoint ./checkpoints/sft_enhanced/final
    python evaluate_multigpu.py --checkpoint ./checkpoints/sft_enhanced/final --num-gpus 4
"""

import os
import sys
import re
import json
import argparse
import logging
import torch
import torch.multiprocessing as mp
from typing import Dict, Any, Optional, List

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
from tqdm import tqdm

# Suppress transformers warnings about logits dtype
transformers.logging.set_verbosity_error()

# System prompt (must match training data format!)
MATH_SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""


def setup_logging(rank: int):
    """Setup logging for each process."""
    logging.basicConfig(
        format=f"%(asctime)s - [GPU {rank}] - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    return logging.getLogger(__name__)


# ============================================================================
# Answer Extraction
# ============================================================================

def extract_answer_from_tags(text: str) -> Optional[str]:
    """Extract answer from #### marker (primary) or <answer> tags (fallback)."""
    # Try #### format first (training format)
    match = re.search(r'####\s*(\S+)', text)
    if match:
        answer = match.group(1).strip()
        answer = answer.replace(',', '')
        answer = answer.replace('$', '')
        # Remove trailing punctuation
        answer = re.sub(r'[.!?]+$', '', answer)
        return answer

    # Fallback: <answer>...</answer> tags
    match = re.search(r'<answer>\s*([^<]+?)\s*</answer>', text, re.DOTALL)
    if match:
        answer = match.group(1).strip()
        answer = answer.replace(',', '')
        answer = answer.replace('$', '')
        return answer

    # Fallback: last number in text
    numbers = re.findall(r'-?\d+\.?\d*', text)
    if numbers:
        return numbers[-1].replace(',', '')

    return None


def extract_ground_truth(answer_field: str) -> Optional[str]:
    """Extract ground truth from GSM8K format."""
    if '####' in answer_field:
        parts = answer_field.split('####')
        if len(parts) >= 2:
            return parts[-1].strip().replace(',', '')
    return None


def normalize_number(s: str) -> Optional[float]:
    """Normalize a number string to float."""
    try:
        s = s.strip().replace(',', '').replace('$', '').replace('%', '')
        return float(s)
    except ValueError:
        return None


def answers_match(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    if not predicted or not ground_truth:
        return False

    pred = predicted.strip().replace(',', '').lower()
    gt = ground_truth.strip().replace(',', '').lower()

    if pred == gt:
        return True

    pred_num = normalize_number(pred)
    gt_num = normalize_number(gt)

    if pred_num is not None and gt_num is not None:
        return abs(pred_num - gt_num) < 0.001

    return False


# ============================================================================
# Format Checking
# ============================================================================

def check_format_compliance(response: str) -> Dict[str, bool]:
    """Check if response has proper format: <think>...</think>#### NUMBER."""
    has_think_open = '<think>' in response
    has_think_close = '</think>' in response
    has_answer_marker = '####' in response

    has_think = has_think_open and has_think_close

    proper_order = True
    if has_think and has_answer_marker:
        think_pos = response.find('</think>')
        answer_pos = response.find('####')
        proper_order = think_pos < answer_pos

    return {
        "has_think": has_think,
        "has_answer": has_answer_marker,
        "proper_order": proper_order,
        "fully_compliant": has_think and has_answer_marker and proper_order,
    }


def count_reasoning_steps(response: str) -> int:
    """Count reasoning steps in response."""
    match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not match:
        return 0

    think_content = match.group(1)

    step_count = 0
    step_count += len(re.findall(r'step\s*\d+', think_content, re.IGNORECASE))
    step_count += len(re.findall(r'^\s*\d+[\.\)]\s', think_content, re.MULTILINE))

    if step_count == 0:
        paragraphs = [p for p in think_content.split('\n\n') if p.strip()]
        step_count = len(paragraphs)

    return step_count


# ============================================================================
# Worker Process
# ============================================================================

def worker_process(
    rank: int,
    num_workers: int,
    checkpoint_path: str,
    dataset_items: List[Dict],
    output_dir: str,
    gpu_id: int = None,
):
    """
    Worker process for evaluation on a single GPU.

    Args:
        rank: Worker rank (0, 1, 2, ..., num_workers-1)
        num_workers: Total number of workers
        checkpoint_path: Path to model checkpoint
        dataset_items: List of dataset items to evaluate
        output_dir: Output directory for shard results
        gpu_id: GPU ID to use (if None, uses rank % num_gpus)
    """
    logger = setup_logging(rank)
    device = f"cuda:{gpu_id}" if gpu_id is not None else f"cuda:{rank}"

    logger.info(f"Starting evaluation worker on {device}, {len(dataset_items)} samples")

    # Load model

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Add special tokens for reasoning format
    special_tokens = []
    if "<think>" not in tokenizer.get_vocab():
        special_tokens.append("<think>")
    if "</think>" not in tokenizer.get_vocab():
        special_tokens.append("</think>")
    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        trust_remote_code=True,
    )

    # Resize embeddings if special tokens were added
    if len(tokenizer) > model.config.vocab_size:
        model.resize_token_embeddings(len(tokenizer))

    model.eval()
    model.to(device)

    # Stats for this worker
    stats = {
        "rank": rank,
        "total": len(dataset_items),
        "evaluated": 0,
        "correct": 0,
        "format_compliant": 0,
        "total_steps": 0,
    }

    # Results
    results = []

    # Evaluate
    iterator = tqdm(dataset_items, desc=f"GPU {rank}", position=rank) if rank == 0 else dataset_items

    for item in iterator:
        question = item["question"]
        ground_truth = extract_ground_truth(item["answer"])

        if not ground_truth:
            continue

        # Generate response
        messages = [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                top_p=None,
                top_k=None,
                temperature=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=False,  # Preserve <think> tokens
        )
        # Clean up EOS tokens but keep <think> tags
        if tokenizer.eos_token:
            response = response.replace(tokenizer.eos_token, "")
        response = response.strip()

        # Extract and check
        predicted = extract_answer_from_tags(response)
        correct = answers_match(predicted, ground_truth) if predicted else False
        format_check = check_format_compliance(response)
        num_steps = count_reasoning_steps(response)

        result = {
            "question": question,
            "ground_truth": ground_truth,
            "response": response,
            "predicted": predicted,
            "correct": correct,
            "format": format_check,
            "num_steps": num_steps,
        }
        results.append(result)

        stats["evaluated"] += 1
        if correct:
            stats["correct"] += 1
        if format_check["fully_compliant"]:
            stats["format_compliant"] += 1
        stats["total_steps"] += num_steps

        # Log progress every 50 samples
        if stats["evaluated"] % 50 == 0:
            accuracy = stats["correct"] / max(stats["evaluated"], 1) * 100
            logger.info(
                f"Progress: {stats['evaluated']}/{stats['total']} | "
                f"Accuracy: {accuracy:.1f}%"
            )

    # Save results
    shard_path = os.path.join(output_dir, f"results_{rank}.json")
    with open(shard_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Save stats
    stats_path = os.path.join(output_dir, f"stats_{rank}.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f)

    logger.info(f"Worker complete. Accuracy: {stats['correct']}/{stats['evaluated']}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU evaluation on GSM8K"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--samples", type=int, default=None,
        help="Max samples to evaluate (default: all)"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=None,
        help="Number of GPUs to use (default: all available)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for results JSON"
    )
    parser.add_argument(
        "--procs-per-gpu", type=int, default=1,
        help="Number of processes per GPU (default: 1)"
    )

    args = parser.parse_args()

    # Setup logging for main process
    logging.basicConfig(
        format="%(asctime)s - [MAIN] - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    logger = logging.getLogger(__name__)

    # Determine number of GPUs
    if args.num_gpus:
        num_gpus = args.num_gpus
    else:
        num_gpus = torch.cuda.device_count()

    procs_per_gpu = args.procs_per_gpu
    num_workers = num_gpus * procs_per_gpu

    logger.info("=" * 60)
    logger.info("Multi-GPU GSM8K Evaluation")
    logger.info("=" * 60)
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Number of GPUs: {num_gpus}")
    logger.info(f"Processes per GPU: {procs_per_gpu}")
    logger.info(f"Total workers: {num_workers}")

    # Load dataset
    logger.info("Loading GSM8K test set...")
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    logger.info(f"Loaded {len(dataset)} test samples")

    if args.samples:
        dataset = dataset.select(range(min(args.samples, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")

    # Convert to list for sharding
    dataset_items = [item for item in dataset]

    # Shard dataset across all workers (num_gpus * procs_per_gpu)
    shards = [[] for _ in range(num_workers)]
    for i, item in enumerate(dataset_items):
        shards[i % num_workers].append(item)


    # Setup output directory
    output_dir = os.path.join(os.path.dirname(args.checkpoint), "eval_shards")
    os.makedirs(output_dir, exist_ok=True)

    # Launch workers
    logger.info("Launching workers...")
    mp.set_start_method('spawn', force=True)

    processes = []
    for rank in range(num_workers):
        gpu_id = rank // procs_per_gpu
        p = mp.Process(
            target=worker_process,
            args=(rank, num_workers, args.checkpoint, shards[rank], output_dir, gpu_id)
        )
        p.start()
        processes.append(p)

    # Wait for all workers
    for p in processes:
        p.join()

    # Collect stats from files
    total_stats = {
        "total": 0,
        "evaluated": 0,
        "correct": 0,
        "format_compliant": 0,
        "total_steps": 0,
    }

    all_results = []

    for rank in range(num_workers):
        # Collect stats
        stats_path = os.path.join(output_dir, f"stats_{rank}.json")
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                stats = json.load(f)
                for key in ["total", "evaluated", "correct", "format_compliant", "total_steps"]:
                    total_stats[key] += stats[key]
            os.remove(stats_path)

        # Collect results
        results_path = os.path.join(output_dir, f"results_{rank}.json")
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                results = json.load(f)
                all_results.extend(results)
            os.remove(results_path)

    # Remove output directory if empty
    try:
        os.rmdir(output_dir)
    except:
        pass

    # Compute metrics
    accuracy = total_stats["correct"] / max(total_stats["evaluated"], 1)
    format_rate = total_stats["format_compliant"] / max(total_stats["evaluated"], 1)
    avg_steps = total_stats["total_steps"] / max(total_stats["evaluated"], 1)

    metrics = {
        "total": total_stats["evaluated"],
        "correct": total_stats["correct"],
        "accuracy": accuracy,
        "format_compliant": total_stats["format_compliant"],
        "format_rate": format_rate,
        "avg_reasoning_steps": avg_steps,
    }

    # Final report
    logger.info("")
    logger.info("=" * 60)
    logger.info("Evaluation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total samples: {metrics['total']}")
    logger.info(f"Accuracy: {metrics['accuracy']*100:.1f}% ({metrics['correct']}/{metrics['total']})")
    logger.info(f"Format compliance: {metrics['format_rate']*100:.1f}%")
    logger.info(f"Avg reasoning steps: {metrics['avg_reasoning_steps']:.1f}")

    # Save results
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(
            os.path.dirname(args.checkpoint),
            "gsm8k_eval_results.json"
        )

    evaluation = {
        "metrics": metrics,
        "results": all_results,
    }

    with open(output_path, 'w') as f:
        json.dump(evaluation, f, indent=2, default=str)

    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
