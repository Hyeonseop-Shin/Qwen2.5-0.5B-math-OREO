#!/usr/bin/env python3
"""
Filter distilled traces to keep only correct answers.

Usage:
    python filter_correct_only.py
    python filter_correct_only.py --input path/to/traces.jsonl --output path/to/filtered.jsonl
"""

import os
import sys
import json
import argparse
import logging

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    if not answer:
        return ""
    return answer.strip().replace(',', '').replace('$', '').replace('%', '').lower()


def answers_match(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    pred = normalize_answer(predicted)
    gt = normalize_answer(ground_truth)

    if not pred or not gt:
        return False

    # Direct match
    if pred == gt:
        return True

    # Numeric comparison
    try:
        pred_num = float(pred)
        gt_num = float(gt)
        return abs(pred_num - gt_num) < 0.001
    except ValueError:
        pass

    return False


def filter_correct_traces(input_path: str, output_path: str) -> dict:
    """Filter traces to keep only correct answers."""
    stats = {
        "total": 0,
        "correct": 0,
        "incorrect": 0,
        "missing_fields": 0,
    }

    logger.info(f"Reading from: {input_path}")
    logger.info(f"Writing to: {output_path}")

    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            stats["total"] += 1

            try:
                item = json.loads(line.strip())
                predicted = item.get("answer", "")
                ground_truth = item.get("ground_truth", "")

                if not predicted or not ground_truth:
                    stats["missing_fields"] += 1
                    continue

                if answers_match(predicted, ground_truth):
                    f_out.write(line)
                    stats["correct"] += 1
                else:
                    stats["incorrect"] += 1

            except json.JSONDecodeError:
                stats["missing_fields"] += 1
                continue

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Filter distilled traces to keep only correct answers"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input JSONL file (default: sft/data/distilled/teacher_traces.jsonl)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL file (default: input file with _correct suffix)"
    )
    parser.add_argument(
        "--replace", action="store_true",
        help="Replace original file with filtered version"
    )

    args = parser.parse_args()

    # Default paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_input = os.path.join(base_dir, "data", "distilled", "teacher_traces.jsonl")

    input_path = args.input or default_input

    if not os.path.exists(input_path):
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    if args.replace:
        output_path = input_path + ".tmp"
    elif args.output:
        output_path = args.output
    else:
        output_path = input_path.replace(".jsonl", "_correct.jsonl")

    # Filter
    stats = filter_correct_traces(input_path, output_path)

    # Replace original if requested
    if args.replace:
        os.replace(output_path, input_path)
        output_path = input_path

    # Report
    logger.info("")
    logger.info("=" * 60)
    logger.info("Filtering Complete!")
    logger.info("=" * 60)
    logger.info(f"Total traces: {stats['total']}")
    logger.info(f"Correct (kept): {stats['correct']}")
    logger.info(f"Incorrect (removed): {stats['incorrect']}")
    logger.info(f"Missing fields: {stats['missing_fields']}")

    if stats['total'] > 0:
        accuracy = stats['correct'] / stats['total'] * 100
        logger.info(f"Accuracy: {accuracy:.1f}%")

    logger.info(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
