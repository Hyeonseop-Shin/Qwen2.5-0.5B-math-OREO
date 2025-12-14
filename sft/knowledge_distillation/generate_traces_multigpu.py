#!/usr/bin/env python3
"""
Multi-GPU Reasoning Trace Generation.

Uses all available GPUs to generate reasoning traces in parallel.
Each GPU runs multiple independent workers processing shards of the dataset.

Usage:
    python generate_traces_multigpu.py --max-samples 1000
    python generate_traces_multigpu.py --num-gpus 8
    python generate_traces_multigpu.py --num-gpus 8 --workers-per-gpu 3
"""

import os
import sys
import json
import argparse
import logging
import time
import torch
import torch.multiprocessing as mp
from typing import Dict, Any, List, Optional
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

# Suppress transformers loading messages
import transformers
transformers.logging.set_verbosity_error()
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_distillation.config import DistillationConfig, TEACHER_SYSTEM_PROMPT
from knowledge_distillation.teacher_model import TeacherModel


def setup_logging(worker_id: int, gpu_id: int):
    """Setup logging for each process. Only worker 0 logs to console."""
    # Only worker 0 logs to console, others are silent
    if worker_id == 0:
        logging.basicConfig(
            format=f"%(asctime)s - [Worker {worker_id} GPU {gpu_id}] - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=logging.INFO,
        )
    else:
        # Suppress logging for non-main workers
        logging.basicConfig(
            level=logging.ERROR,  # Only show errors
        )
    return logging.getLogger(__name__)


def extract_ground_truth(answer_field: str) -> Optional[str]:
    """Extract ground truth answer from GSM8K format."""
    if '####' in answer_field:
        parts = answer_field.split('####')
        if len(parts) >= 2:
            return parts[-1].strip().replace(',', '')
    return None


def format_to_training_example(
    question: str,
    trace: Dict[str, Any],
    ground_truth: str,
) -> Dict[str, Any]:
    """Format a trace into training example format."""
    reasoning = trace.get("reasoning", "")
    answer = trace.get("answer", ground_truth)

    assistant_response = f"<think>\n{reasoning}\n</think>\n#### {answer}"
    system_prompt = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_response},
        ],
        "question": question,
        "reasoning": reasoning,
        "answer": answer,
        "ground_truth": ground_truth,
        "source": "gsm8k_distilled",
    }


def worker_process(
    worker_id: int,
    gpu_id: int,
    num_workers: int,
    dataset_items: List[Dict],
    config_dict: Dict,
    output_dir: str,
    shared_stats: Optional[Dict] = None,
    stats_lock: Optional[mp.Lock] = None,
):
    """
    Worker process for a single GPU.

    Args:
        worker_id: Unique worker ID (0 to num_workers-1)
        gpu_id: GPU device ID to use
        num_workers: Total number of workers
        dataset_items: List of dataset items to process
        config_dict: Configuration as dict
        output_dir: Output directory for shard files
        shared_stats: Shared dict for aggregating stats across workers
        stats_lock: Lock for thread-safe stats updates
    """
    logger = setup_logging(worker_id, gpu_id)
    device = f"cuda:{gpu_id}"

    # Create config with correct device
    config = DistillationConfig(
        teacher_model=config_dict["teacher_model"],
        num_generations=config_dict["num_generations"],
        temperature=config_dict["temperature"],
        device=device,
    )

    # Suppress logging during model loading for non-main workers
    if worker_id != 0:
        logging.getLogger("transformers").setLevel(logging.ERROR)

    # Initialize teacher model (quietly for non-main workers)
    teacher = TeacherModel(config)
    teacher.load(verbose=(worker_id == 0))

    # Signal that this worker has loaded the model
    if shared_stats is not None and stats_lock is not None:
        with stats_lock:
            shared_stats["loaded_workers"] += 1
            loaded = shared_stats["loaded_workers"]
        if worker_id == 0:
            # Wait a moment for other workers to update
            time.sleep(1)
            logger.info(f"Worker {worker_id} model loaded ({loaded}/{num_workers} workers ready)")

    # Stats for this worker
    stats = {
        "worker_id": worker_id,
        "gpu_id": gpu_id,
        "total": len(dataset_items),
        "processed": 0,
        "success": 0,
        "correct": 0,
        "failed": 0,
    }

    # Output file for this shard
    shard_path = os.path.join(output_dir, f"shard_{worker_id}.jsonl")

    with open(shard_path, 'w', encoding='utf-8') as f_out:
        # Use tqdm only for worker 0 to avoid cluttered output
        iterator = tqdm(dataset_items, desc=f"Worker {worker_id}", position=0) if worker_id == 0 else dataset_items

        for item in iterator:
            question = item['question']
            answer_field = item['answer']
            ground_truth = extract_ground_truth(answer_field)

            if not ground_truth:
                stats["failed"] += 1
                continue

            best_trace = None
            is_success = False
            is_correct = False

            try:
                best_trace = teacher.generate_and_select_best(
                    question,
                    ground_truth=ground_truth if config.verify_answers else None,
                )

                if best_trace and best_trace.get("reasoning"):
                    example = format_to_training_example(
                        question, best_trace, ground_truth
                    )
                    f_out.write(json.dumps(example, ensure_ascii=False) + '\n')
                    f_out.flush()
                    stats["success"] += 1
                    is_success = True

                    if best_trace.get("answer"):
                        pred = best_trace["answer"].strip().replace(',', '')
                        if pred == ground_truth:
                            stats["correct"] += 1
                            is_correct = True
                else:
                    stats["failed"] += 1

            except Exception as e:
                logger.error(f"Error: {e}")
                stats["failed"] += 1

            stats["processed"] += 1

            # Update shared stats every step
            if shared_stats is not None and stats_lock is not None:
                with stats_lock:
                    shared_stats["processed"] += 1
                    if is_success:
                        shared_stats["success"] += 1
                    if is_correct:
                        shared_stats["correct"] += 1

            # Log aggregated progress every 50 samples (only worker 0)
            if worker_id == 0 and stats["processed"] % 50 == 0:
                if shared_stats is not None:
                    with stats_lock:
                        total_processed = shared_stats["processed"]
                        total_success = shared_stats["success"]
                        total_correct = shared_stats["correct"]
                    total_samples = stats["total"] * num_workers
                    avg_accuracy = total_correct / max(total_success, 1) * 100
                    logger.info(
                        f"[All Workers] Progress: {total_processed}/{total_samples} | "
                        f"Success: {total_success} | Accuracy: {avg_accuracy:.1f}%"
                    )
                else:
                    accuracy = stats["correct"] / max(stats["success"], 1) * 100
                    logger.info(
                        f"Progress: {stats['processed']}/{stats['total']} | "
                        f"Success: {stats['success']} | Accuracy: {accuracy:.1f}%"
                    )

    # Cleanup
    teacher.unload()

    # Report results
    logger.info(f"Worker complete. Success: {stats['success']}, Failed: {stats['failed']}")

    # Write stats to file (more reliable than queue with spawn)
    stats_file = os.path.join(output_dir, f"stats_{worker_id}.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f)


def merge_shards(output_dir: str, final_output: str, num_workers: int):
    """Merge shard files into final output."""
    logger = logging.getLogger(__name__)
    logger.info("Merging shards...")

    total_lines = 0
    with open(final_output, 'w', encoding='utf-8') as f_out:
        for worker_id in range(num_workers):
            shard_path = os.path.join(output_dir, f"shard_{worker_id}.jsonl")
            if os.path.exists(shard_path):
                with open(shard_path, 'r', encoding='utf-8') as f_in:
                    for line in f_in:
                        f_out.write(line)
                        total_lines += 1
                # Remove shard file after merging
                os.remove(shard_path)

    logger.info(f"Merged {total_lines} samples into {final_output}")
    return total_lines


def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU reasoning trace generation"
    )
    parser.add_argument(
        "--teacher-model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Teacher model name"
    )
    parser.add_argument(
        "--num-generations", type=int, default=3,
        help="Number of traces per problem"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum samples to process"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=None,
        help="Number of GPUs to use (default: all available)"
    )
    parser.add_argument(
        "--workers-per-gpu", type=int, default=3,
        help="Number of workers per GPU (default: 3)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path"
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

    workers_per_gpu = args.workers_per_gpu
    num_workers = num_gpus * workers_per_gpu

    logger.info("=" * 60)
    logger.info("Multi-GPU Reasoning Trace Generation")
    logger.info("=" * 60)
    logger.info(f"Teacher model: {args.teacher_model}")
    logger.info(f"Number of GPUs: {num_gpus}")
    logger.info(f"Workers per GPU: {workers_per_gpu}")
    logger.info(f"Total workers: {num_workers}")
    logger.info(f"Num generations per problem: {args.num_generations}")
    logger.info(f"Temperature: {args.temperature}")

    # Load dataset
    logger.info("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    logger.info(f"Loaded {len(dataset)} samples")

    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")

    # Convert to list for sharding
    dataset_items = [item for item in dataset]

    # Shard dataset across all workers (num_gpus * workers_per_gpu)
    shards = [[] for _ in range(num_workers)]
    for i, item in enumerate(dataset_items):
        shards[i % num_workers].append(item)

    for i, shard in enumerate(shards):
        gpu_id = i // workers_per_gpu
        logger.info(f"Worker {i} (GPU {gpu_id}): {len(shard)} samples")

    # Setup output
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, "data", "distilled", "shards")
    os.makedirs(output_dir, exist_ok=True)

    final_output = args.output or os.path.join(
        base_dir, "data", "distilled", "teacher_traces.jsonl"
    )

    # Config dict for workers
    config_dict = {
        "teacher_model": args.teacher_model,
        "num_generations": args.num_generations,
        "temperature": args.temperature,
    }

    # Launch workers
    logger.info("Launching workers...")
    mp.set_start_method('spawn', force=True)

    # Create shared stats using Manager
    manager = mp.Manager()
    shared_stats = manager.dict({
        "loaded_workers": 0,
        "processed": 0,
        "success": 0,
        "correct": 0,
    })
    stats_lock = manager.Lock()

    processes = []
    for worker_id in range(num_workers):
        gpu_id = worker_id // workers_per_gpu
        p = mp.Process(
            target=worker_process,
            args=(worker_id, gpu_id, num_workers, shards[worker_id], config_dict, output_dir, shared_stats, stats_lock)
        )
        p.start()
        processes.append(p)

    # Wait for all workers to load models
    logger.info("Waiting for all workers to load models...")
    while True:
        time.sleep(2)
        with stats_lock:
            loaded = shared_stats["loaded_workers"]
        if loaded >= num_workers:
            break
        running_count = sum(1 for p in processes if p.is_alive())
        if running_count < num_workers:
            logger.warning(f"Some workers may have failed. Running: {running_count}/{num_workers}")
            break

    logger.info(f"All {num_workers} workers loaded models successfully")
    logger.info("Only showing aggregated progress from all workers...")

    # Wait for all workers to complete
    for p in processes:
        p.join()

    logger.info("All workers completed")

    # Collect stats from files
    total_stats = {
        "total": 0,
        "processed": 0,
        "success": 0,
        "correct": 0,
        "failed": 0,
    }

    logger.info("Collecting stats from all workers...")
    for worker_id in range(num_workers):
        stats_file = os.path.join(output_dir, f"stats_{worker_id}.json")
        if os.path.exists(stats_file):
            with open(stats_file, 'r') as f:
                stats = json.load(f)
                for key in ["total", "processed", "success", "correct", "failed"]:
                    total_stats[key] += stats[key]
            os.remove(stats_file)

    # Merge shards
    merge_shards(output_dir, final_output, num_workers)

    # Remove shards directory if empty
    try:
        os.rmdir(output_dir)
    except:
        pass

    # Final report
    logger.info("")
    logger.info("=" * 60)
    logger.info("Generation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total processed: {total_stats['processed']}")
    logger.info(f"Success: {total_stats['success']}")
    logger.info(f"Correct answers: {total_stats['correct']}")
    logger.info(f"Failed: {total_stats['failed']}")
    if total_stats['success'] > 0:
        accuracy = total_stats['correct'] / total_stats['success'] * 100
        logger.info(f"Accuracy: {accuracy:.1f}%")
    logger.info(f"Output saved to: {final_output}")

    # Save stats
    stats_path = final_output.replace('.jsonl', '_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(total_stats, f, indent=2)


if __name__ == "__main__":
    main()
