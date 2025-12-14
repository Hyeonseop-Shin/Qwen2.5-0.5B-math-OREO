#!/usr/bin/env python3
"""
Generate Reasoning Traces using Teacher Model.

Uses Qwen-7B to generate high-quality reasoning traces for GSM8K problems.

Usage:
    # Single GPU (default)
    CUDA_VISIBLE_DEVICES=0 python generate_traces.py

    # Custom settings
    python generate_traces.py --num-generations 5 --max-samples 1000
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, Any, List, Optional

from datasets import load_dataset
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_distillation.config import DistillationConfig, TEACHER_SYSTEM_PROMPT
from knowledge_distillation.teacher_model import TeacherModel


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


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

    # Format assistant response
    assistant_response = f"<think>\n{reasoning}\n</think>\n#### {answer}"

    # System prompt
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


def generate_traces_for_dataset(
    config: DistillationConfig,
    max_samples: Optional[int] = None,
    resume_from: int = 0,
) -> Dict[str, Any]:
    """
    Generate reasoning traces for GSM8K dataset.

    Args:
        config: DistillationConfig with settings
        max_samples: Maximum samples to process (None for all)
        resume_from: Resume from this sample index

    Returns:
        Statistics dict
    """
    logger.info("=" * 60)
    logger.info("Generating Reasoning Traces")
    logger.info("=" * 60)
    logger.info(f"Teacher model: {config.teacher_model}")
    logger.info(f"Num generations per problem: {config.num_generations}")
    logger.info(f"Output: {config.output_path}")
    logger.info("")

    # Load GSM8K
    logger.info("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    logger.info(f"Loaded {len(dataset)} samples")

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")

    # Initialize teacher
    teacher = TeacherModel(config)
    teacher.load()

    # Stats
    stats = {
        "total": len(dataset),
        "processed": 0,
        "success": 0,
        "correct": 0,
        "failed": 0,
    }

    # Open output file (append mode for resume support)
    mode = 'a' if resume_from > 0 else 'w'
    os.makedirs(os.path.dirname(config.output_path), exist_ok=True)

    with open(config.output_path, mode, encoding='utf-8') as f_out:
        for idx, item in enumerate(tqdm(dataset, desc="Generating traces")):
            if idx < resume_from:
                continue

            question = item['question']
            answer_field = item['answer']
            ground_truth = extract_ground_truth(answer_field)

            if not ground_truth:
                logger.warning(f"Could not extract ground truth for sample {idx}")
                stats["failed"] += 1
                continue

            try:
                # Generate best trace
                best_trace = teacher.generate_and_select_best(
                    question,
                    ground_truth=ground_truth if config.verify_answers else None,
                )

                if best_trace and best_trace.get("reasoning"):
                    # Format for training
                    example = format_to_training_example(
                        question, best_trace, ground_truth
                    )

                    # Write to file
                    f_out.write(json.dumps(example, ensure_ascii=False) + '\n')
                    f_out.flush()

                    stats["success"] += 1

                    # Check if answer is correct
                    if best_trace.get("answer"):
                        pred = best_trace["answer"].strip().replace(',', '')
                        if pred == ground_truth:
                            stats["correct"] += 1
                else:
                    stats["failed"] += 1
                    logger.debug(f"Failed to generate trace for sample {idx}")

            except Exception as e:
                logger.error(f"Error processing sample {idx}: {e}")
                stats["failed"] += 1

            stats["processed"] += 1

            # Log progress every 100 samples
            if (idx + 1) % 100 == 0:
                accuracy = stats["correct"] / max(stats["success"], 1) * 100
                logger.info(
                    f"Progress: {idx+1}/{len(dataset)} | "
                    f"Success: {stats['success']} | "
                    f"Correct: {stats['correct']} ({accuracy:.1f}%)"
                )

    # Cleanup
    teacher.unload()

    # Final stats
    logger.info("\n" + "=" * 60)
    logger.info("Generation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total processed: {stats['processed']}")
    logger.info(f"Success: {stats['success']}")
    logger.info(f"Correct answers: {stats['correct']}")
    logger.info(f"Failed: {stats['failed']}")
    if stats['success'] > 0:
        logger.info(f"Accuracy: {stats['correct']/stats['success']*100:.1f}%")
    logger.info(f"Output saved to: {config.output_path}")

    # Save stats
    stats_path = config.output_path.replace('.jsonl', '_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    return stats


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate reasoning traces using teacher model"
    )
    parser.add_argument(
        "--teacher-model", type=str, default="Qwen/Qwen2.5-3B-Instruct",
        help="Teacher model name (default: Qwen/Qwen2.5-3B-Instruct)"
    )
    parser.add_argument(
        "--num-generations", type=int, default=3,
        help="Number of traces to generate per problem (default: 3)"
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum samples to process (default: all)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--resume-from", type=int, default=0,
        help="Resume from sample index (default: 0)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path (default: sft/data/distilled/teacher_traces.jsonl)"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Device to use (default: cuda:0)"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    config = DistillationConfig(
        teacher_model=args.teacher_model,
        num_generations=args.num_generations,
        temperature=args.temperature,
        device=args.device,
    )

    if args.output:
        config.output_path = args.output

    generate_traces_for_dataset(
        config,
        max_samples=args.max_samples,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
