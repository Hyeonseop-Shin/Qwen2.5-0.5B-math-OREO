#!/usr/bin/env python3
"""
Evaluate SFT Model on GSM8K.

Evaluates model accuracy and reasoning quality on GSM8K test set.

Usage:
    python evaluate.py --checkpoint ./checkpoints/sft_enhanced/final
    python evaluate.py --checkpoint ./checkpoints/sft_enhanced/final --samples 100
"""

import os
import sys
import re
import json
import argparse
import logging
from typing import Dict, Any, Optional, List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
from tqdm import tqdm

# Suppress transformers warnings about logits dtype
transformers.logging.set_verbosity_error()

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# System prompt
MATH_SYSTEM_PROMPT = "You are a helpful math assistant. Always structure your response with <think> tags for your reasoning process and <answer> tags for the final numerical answer."


# ============================================================================
# Answer Extraction
# ============================================================================

def extract_answer_from_tags(text: str) -> Optional[str]:
    """Extract answer from <answer>...</answer> tags."""
    match = re.search(r'<answer>\s*([^<]+?)\s*</answer>', text, re.DOTALL)
    if match:
        answer = match.group(1).strip()
        # Clean up
        answer = answer.replace(',', '')
        answer = answer.replace('$', '')
        return answer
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
        # Remove common formatting
        s = s.strip().replace(',', '').replace('$', '').replace('%', '')
        return float(s)
    except ValueError:
        return None


def answers_match(predicted: str, ground_truth: str) -> bool:
    """Check if predicted answer matches ground truth."""
    if not predicted or not ground_truth:
        return False

    # Normalize
    pred = predicted.strip().replace(',', '').lower()
    gt = ground_truth.strip().replace(',', '').lower()

    # Direct match
    if pred == gt:
        return True

    # Numeric match
    pred_num = normalize_number(pred)
    gt_num = normalize_number(gt)

    if pred_num is not None and gt_num is not None:
        return abs(pred_num - gt_num) < 0.001

    return False


# ============================================================================
# Format Checking
# ============================================================================

def check_format_compliance(response: str) -> Dict[str, bool]:
    """Check if response has proper format."""
    has_think_open = '<think>' in response
    has_think_close = '</think>' in response
    has_answer_open = '<answer>' in response
    has_answer_close = '</answer>' in response

    has_think = has_think_open and has_think_close
    has_answer = has_answer_open and has_answer_close

    # Check order (think before answer)
    proper_order = True
    if has_think and has_answer:
        think_pos = response.find('</think>')
        answer_pos = response.find('<answer>')
        proper_order = think_pos < answer_pos

    return {
        "has_think": has_think,
        "has_answer": has_answer,
        "proper_order": proper_order,
        "fully_compliant": has_think and has_answer and proper_order,
    }


def count_reasoning_steps(response: str) -> int:
    """Count reasoning steps in response."""
    # Extract think section
    match = re.search(r'<think>(.*?)</think>', response, re.DOTALL)
    if not match:
        return 0

    think_content = match.group(1)

    # Count steps
    step_count = 0
    step_count += len(re.findall(r'step\s*\d+', think_content, re.IGNORECASE))
    step_count += len(re.findall(r'^\s*\d+[\.\)]\s', think_content, re.MULTILINE))

    # Count by paragraphs if no explicit steps
    if step_count == 0:
        paragraphs = [p for p in think_content.split('\n\n') if p.strip()]
        step_count = len(paragraphs)

    return step_count


# ============================================================================
# Evaluation
# ============================================================================

class Evaluator:
    """Evaluator for SFT models on GSM8K."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda:0",
    ):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Load model and tokenizer."""
        logger.info(f"Loading model from {self.checkpoint_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.checkpoint_path,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            self.checkpoint_path,
            torch_dtype=torch.float16,
            attn_implementation="eager",
            trust_remote_code=True,
        )

        self.model.eval()
        self.model.to(self.device)

        logger.info("Model loaded")

    @torch.no_grad()
    def generate(
        self,
        question: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Generate response for a question."""
        messages = [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=None if temperature <= 0 else 0.95,
            top_k=None if temperature <= 0 else 50,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode only new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return response

    def evaluate_sample(
        self,
        question: str,
        ground_truth: str,
    ) -> Dict[str, Any]:
        """Evaluate a single sample."""
        response = self.generate(question)

        # Extract answer
        predicted = extract_answer_from_tags(response)

        # Check correctness
        correct = answers_match(predicted, ground_truth) if predicted else False

        # Check format
        format_check = check_format_compliance(response)

        # Count steps
        num_steps = count_reasoning_steps(response)

        return {
            "question": question,
            "ground_truth": ground_truth,
            "response": response,
            "predicted": predicted,
            "correct": correct,
            "format": format_check,
            "num_steps": num_steps,
        }

    def evaluate_dataset(
        self,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluate on GSM8K test set."""
        logger.info("Loading GSM8K test set...")
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        logger.info(f"Loaded {len(dataset)} test samples")

        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            logger.info(f"Evaluating on {len(dataset)} samples")

        # Load model
        self.load_model()

        # Evaluate
        results = []
        correct_count = 0
        format_count = 0
        total_steps = 0

        for item in tqdm(dataset, desc="Evaluating"):
            question = item["question"]
            ground_truth = extract_ground_truth(item["answer"])

            if not ground_truth:
                continue

            result = self.evaluate_sample(question, ground_truth)
            results.append(result)

            if result["correct"]:
                correct_count += 1
            if result["format"]["fully_compliant"]:
                format_count += 1
            total_steps += result["num_steps"]

        # Compute metrics
        total = len(results)
        accuracy = correct_count / total if total > 0 else 0
        format_rate = format_count / total if total > 0 else 0
        avg_steps = total_steps / total if total > 0 else 0

        metrics = {
            "total": total,
            "correct": correct_count,
            "accuracy": accuracy,
            "format_compliant": format_count,
            "format_rate": format_rate,
            "avg_reasoning_steps": avg_steps,
        }

        return {
            "metrics": metrics,
            "results": results,
        }


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate SFT model on GSM8K"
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
        "--output", type=str, default=None,
        help="Output path for results JSON"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Device to use (default: cuda:0)"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    logger.info("=" * 60)
    logger.info("GSM8K Evaluation")
    logger.info("=" * 60)
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Max samples: {args.samples or 'all'}")

    evaluator = Evaluator(args.checkpoint, args.device)
    evaluation = evaluator.evaluate_dataset(args.samples)

    metrics = evaluation["metrics"]

    logger.info("\n" + "=" * 60)
    logger.info("Results")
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

    with open(output_path, 'w') as f:
        json.dump(evaluation, f, indent=2, default=str)

    logger.info(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
