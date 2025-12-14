#!/usr/bin/env python3
"""
Filter distilled traces and replace bad ones with original GSM8K data.

Logic:
1. Keep correct distilled traces with proper format (teacher's high-quality reasoning)
2. Replace with original GSM8K data if:
   - Wrong answer, OR
   - Missing <think>...</think>#### format

Usage:
    python filter_and_replace.py
    python filter_and_replace.py --input path/to/traces.jsonl --output path/to/output.jsonl
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, Any, Optional

from datasets import load_dataset

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# System prompt (same as used in distillation)
MATH_SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""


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


def normalize_question(question: str) -> str:
    """Normalize question for matching."""
    # Remove extra whitespace and lowercase for comparison
    return ' '.join(question.strip().lower().split())


def has_valid_format(item: Dict[str, Any]) -> bool:
    """
    Check if the trace has proper <think>...</think>#### format.

    Checks the assistant message in the messages list for proper tags.
    """
    messages = item.get("messages", [])

    # Find assistant message
    assistant_content = ""
    for msg in messages:
        if msg.get("role") == "assistant":
            assistant_content = msg.get("content", "")
            break

    if not assistant_content:
        return False

    # Check for proper tags
    has_think_open = "<think>" in assistant_content
    has_think_close = "</think>" in assistant_content
    has_answer_marker = "####" in assistant_content

    # Must have all tags
    if not (has_think_open and has_think_close and has_answer_marker):
        return False

    # Check proper order: </think> should come before ####
    think_close_pos = assistant_content.find("</think>")
    answer_marker_pos = assistant_content.find("####")

    if think_close_pos >= answer_marker_pos:
        return False

    return True


def build_gsm8k_lookup() -> Dict[str, Dict[str, str]]:
    """
    Build a lookup table from GSM8K dataset.

    Returns:
        Dict mapping normalized question -> {"reasoning": ..., "answer": ...}
    """
    logger.info("Loading GSM8K dataset for replacement...")
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    lookup = {}
    for item in dataset:
        question = item["question"]
        answer_field = item["answer"]

        # Parse GSM8K format: "reasoning steps\n#### final_answer"
        if "####" in answer_field:
            parts = answer_field.split("####")
            reasoning = parts[0].strip()
            answer = parts[1].strip().replace(',', '')
        else:
            reasoning = answer_field
            answer = ""

        # Use normalized question as key
        key = normalize_question(question)
        lookup[key] = {
            "question": question,  # Keep original formatting
            "reasoning": reasoning,
            "answer": answer,
        }

    logger.info(f"Built lookup table with {len(lookup)} GSM8K entries")
    return lookup


def format_gsm8k_to_training_example(
    question: str,
    reasoning: str,
    answer: str,
) -> Dict[str, Any]:
    """Convert GSM8K data to training example format (same as distilled format)."""
    assistant_response = f"<think>\n{reasoning}\n</think>\n#### {answer}"

    return {
        "messages": [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_response},
        ],
        "question": question,
        "reasoning": reasoning,
        "answer": answer,
        "ground_truth": answer,
        "source": "gsm8k_original",  # Mark as original GSM8K data
    }


def filter_and_replace(
    input_path: str,
    output_path: str,
    gsm8k_lookup: Dict[str, Dict[str, str]],
) -> Dict[str, int]:
    """
    Filter traces and replace wrong/malformed ones with GSM8K data.

    Replaces traces that have:
    - Wrong answer, OR
    - Missing/malformed <think>...</think>#### format

    Returns:
        Stats dictionary
    """
    stats = {
        "total": 0,
        "kept_distilled": 0,           # Correct distilled traces with proper format kept
        "replaced_wrong_answer": 0,     # Wrong answer traces replaced with GSM8K
        "replaced_bad_format": 0,       # Bad format traces replaced with GSM8K
        "not_found_removed": 0,         # Bad traces with no GSM8K match (removed)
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
                question = item.get("question", "")

                if not question or not ground_truth:
                    stats["missing_fields"] += 1
                    continue

                # Check if distilled answer is correct
                is_correct = predicted and answers_match(predicted, ground_truth)

                # Check if format is valid
                is_valid_format = has_valid_format(item)

                # Keep only if BOTH correct AND properly formatted
                if is_correct and is_valid_format:
                    # Keep the distilled trace (teacher's reasoning)
                    f_out.write(line)
                    stats["kept_distilled"] += 1
                else:
                    # Need to replace - try to find GSM8K match
                    key = normalize_question(question)

                    if key in gsm8k_lookup:
                        # Found matching GSM8K entry - use it
                        gsm8k_data = gsm8k_lookup[key]
                        replacement = format_gsm8k_to_training_example(
                            question=gsm8k_data["question"],
                            reasoning=gsm8k_data["reasoning"],
                            answer=gsm8k_data["answer"],
                        )
                        f_out.write(json.dumps(replacement, ensure_ascii=False) + '\n')

                        # Track reason for replacement
                        if not is_correct:
                            stats["replaced_wrong_answer"] += 1
                        else:
                            stats["replaced_bad_format"] += 1
                    else:
                        # No matching GSM8K entry found - skip
                        stats["not_found_removed"] += 1
                        logger.debug(f"No GSM8K match for: {question[:50]}...")

            except json.JSONDecodeError:
                stats["missing_fields"] += 1
                continue

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Filter distilled traces and replace wrong answers with GSM8K data"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input JSONL file (default: sft/data/distilled/teacher_traces.jsonl)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL file (default: input file with _filtered suffix)"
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
        output_path = input_path.replace(".jsonl", "_filtered.jsonl")

    # Build GSM8K lookup table
    gsm8k_lookup = build_gsm8k_lookup()

    # Filter and replace
    stats = filter_and_replace(input_path, output_path, gsm8k_lookup)

    # Replace original if requested
    if args.replace:
        os.replace(output_path, input_path)
        output_path = input_path

    # Report
    logger.info("")
    logger.info("=" * 60)
    logger.info("Filter and Replace Complete!")
    logger.info("=" * 60)
    logger.info(f"Total input traces: {stats['total']}")
    logger.info(f"")
    logger.info(f"Kept distilled (correct + valid format): {stats['kept_distilled']}")
    logger.info(f"Replaced (wrong answer): {stats['replaced_wrong_answer']}")
    logger.info(f"Replaced (bad format): {stats['replaced_bad_format']}")
    logger.info(f"Removed (no GSM8K match): {stats['not_found_removed']}")
    logger.info(f"Missing fields: {stats['missing_fields']}")

    total_replaced = stats['replaced_wrong_answer'] + stats['replaced_bad_format']
    total_output = stats['kept_distilled'] + total_replaced
    logger.info(f"")
    logger.info(f"Total output traces: {total_output}")
    logger.info(f"  - From teacher (distilled): {stats['kept_distilled']}")
    logger.info(f"  - From GSM8K (replaced): {total_replaced}")

    if stats['total'] > 0:
        distilled_rate = stats['kept_distilled'] / stats['total'] * 100
        logger.info(f"")
        logger.info(f"Teacher success rate: {distilled_rate:.1f}%")

    logger.info(f"")
    logger.info(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
