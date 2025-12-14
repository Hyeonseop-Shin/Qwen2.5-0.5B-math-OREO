#!/usr/bin/env python3
"""
Format Converters for Math Datasets.

Converts various dataset formats to unified <think>/<answer> structure.

Supported formats:
- MetaMathQA: response field with CoT reasoning
- OpenMathInstruct: generated_solution field
- GSM8K: answer field with #### marker
- Bespoke-Stratos: <|begin_of_thought|>/<|begin_of_solution|> tags
"""

import os
import sys
import re
import json
import argparse
import logging
from typing import Dict, Any, Optional, Tuple, List

from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preparation.config import RAW_DIR, DataConfig


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# System prompt for Qwen chat template
MATH_SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract answer from \\boxed{} notation."""
    # Match \boxed{...} including nested braces
    pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
    matches = re.findall(pattern, text)
    if matches:
        return matches[-1].strip()
    return None


def extract_numerical_answer(text: str) -> Optional[str]:
    """Extract the last numerical value from text."""
    # Look for numbers (including negatives, decimals, fractions)
    pattern = r'-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?'
    matches = re.findall(pattern, text)
    if matches:
        # Return last match, remove commas
        return matches[-1].replace(',', '')
    return None


def clean_reasoning(text: str) -> str:
    """Clean and normalize reasoning text."""
    # Remove <llm-code> blocks and their output (OpenMathInstruct format)
    text = re.sub(r'<llm-code>.*?</llm-code>', '', text, flags=re.DOTALL)
    text = re.sub(r'<llm-code-output>.*?</llm-code-output>', '', text, flags=re.DOTALL)

    # Remove orphaned closing tags (when opening tag was already removed)
    text = re.sub(r'</llm-code-output>', '', text)
    text = re.sub(r'</llm-code>', '', text)
    text = re.sub(r'<llm-code-output>', '', text)
    text = re.sub(r'<llm-code>', '', text)

    # Remove any remaining code block markers
    text = re.sub(r'```python.*?```', '', text, flags=re.DOTALL)
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)

    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Remove markdown headers
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)

    return text.strip()


# =============================================================================
# Dataset-specific converters
# =============================================================================

def convert_bespoke_stratos(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert Bespoke-Stratos format to <think>/<answer>.

    Input format:
        conversations: [{"role": "...", "content": "..."}]
        Contains <|begin_of_thought|>...<|begin_of_solution|>...\boxed{answer}
    """
    try:
        # Extract conversation
        conversations = item.get('conversations', [])
        if not conversations:
            return None

        # Find user question and assistant response
        question = None
        response = None

        for conv in conversations:
            # Handle both 'role'/'content' and 'from'/'value' formats
            role = conv.get('role', conv.get('from', ''))
            content = conv.get('content', conv.get('value', ''))

            if role == 'user':
                question = content
            elif role == 'assistant':
                response = content

        if not question or not response:
            return None

        # Extract reasoning from <|begin_of_thought|>...<|end_of_thought|>
        # or <|begin_of_thought|>...<|begin_of_solution|>
        thought_match = re.search(
            r'<\|begin_of_thought\|>(.*?)(?:<\|end_of_thought\|>|<\|begin_of_solution\|>)',
            response, re.DOTALL
        )

        if thought_match:
            reasoning = thought_match.group(1).strip()
        else:
            # Fallback: use everything before \boxed
            boxed_idx = response.find('\\boxed')
            if boxed_idx > 0:
                reasoning = response[:boxed_idx].strip()
            else:
                reasoning = response

        # Extract answer from \boxed{}
        answer = extract_boxed_answer(response)
        if not answer:
            answer = extract_numerical_answer(response)

        if not answer:
            return None

        # Clean reasoning
        reasoning = clean_reasoning(reasoning)
        # Remove the tags
        reasoning = re.sub(r'<\|[^|]+\|>', '', reasoning)

        return {
            "question": question.strip(),
            "reasoning": reasoning,
            "answer": answer.strip(),
            "source": "bespoke",
        }

    except Exception as e:
        logger.debug(f"Failed to convert bespoke item: {e}")
        return None


def convert_metamath(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert MetaMathQA format to <think>/<answer>.

    Input format:
        query: question text
        response: CoT reasoning with final answer
    """
    try:
        question = item.get('query', item.get('question', ''))
        response = item.get('response', '')

        if not question or not response:
            return None

        # Extract answer (usually at the end after "The answer is" or similar)
        answer = None

        # Try \boxed first
        answer = extract_boxed_answer(response)

        # Try "The answer is X" pattern
        if not answer:
            answer_match = re.search(
                r'(?:the\s+)?(?:final\s+)?answer\s+is[:\s]+([^\n.]+)',
                response, re.IGNORECASE
            )
            if answer_match:
                answer = extract_numerical_answer(answer_match.group(1))

        # Fallback to last number
        if not answer:
            answer = extract_numerical_answer(response)

        if not answer:
            return None

        # Use response as reasoning (everything before the final answer statement)
        reasoning = response
        # Try to remove the final answer statement
        reasoning = re.sub(
            r'(?:the\s+)?(?:final\s+)?answer\s+is[:\s]+[^\n.]+\.?\s*$',
            '', reasoning, flags=re.IGNORECASE
        )
        reasoning = clean_reasoning(reasoning)

        return {
            "question": question.strip(),
            "reasoning": reasoning,
            "answer": answer.strip(),
            "source": "metamath",
        }

    except Exception as e:
        logger.debug(f"Failed to convert metamath item: {e}")
        return None


def convert_openmath(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert OpenMathInstruct format to <think>/<answer>.

    Input format:
        problem: question text
        generated_solution: solution with reasoning
        expected_answer: ground truth answer
    """
    try:
        question = item.get('problem', item.get('question', ''))
        solution = item.get('generated_solution', item.get('solution', ''))
        expected = item.get('expected_answer', '')

        if not question or not solution:
            return None

        # Extract answer from solution or use expected
        answer = extract_boxed_answer(solution)
        if not answer:
            answer = extract_numerical_answer(solution)
        if not answer and expected:
            answer = str(expected).strip()

        if not answer:
            return None

        # Use solution as reasoning
        reasoning = solution
        # Remove boxed answer from reasoning
        reasoning = re.sub(r'\\boxed\{[^}]+\}', '', reasoning)
        reasoning = clean_reasoning(reasoning)

        return {
            "question": question.strip(),
            "reasoning": reasoning,
            "answer": answer.strip(),
            "source": "openmath",
        }

    except Exception as e:
        logger.debug(f"Failed to convert openmath item: {e}")
        return None


def convert_gsm8k(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert GSM8K format to <think>/<answer>.

    Input format:
        question: problem text
        answer: "reasoning steps\n#### final_answer"
    """
    try:
        question = item.get('question', '')
        answer_field = item.get('answer', '')

        if not question or not answer_field:
            return None

        # Split at #### marker
        if '####' in answer_field:
            parts = answer_field.split('####')
            reasoning = parts[0].strip()
            answer = parts[1].strip()
        else:
            reasoning = answer_field
            answer = extract_numerical_answer(answer_field)

        if not answer:
            return None

        # Clean answer (remove commas, extra spaces)
        answer = answer.replace(',', '').strip()

        reasoning = clean_reasoning(reasoning)

        return {
            "question": question.strip(),
            "reasoning": reasoning,
            "answer": answer,
            "source": "gsm8k",
        }

    except Exception as e:
        logger.debug(f"Failed to convert gsm8k item: {e}")
        return None


def convert_orcamath(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert Orca-Math format to <think>/\\boxed{} format.

    Input format:
        question: problem text
        answer: full solution with reasoning and final answer
    """
    try:
        question = item.get('question', '')
        answer_field = item.get('answer', '')

        if not question or not answer_field:
            return None

        # The answer field contains full reasoning + final answer
        # Try to extract the final numerical answer
        answer = None

        # Try \boxed first (some may have it)
        answer = extract_boxed_answer(answer_field)

        # Try "The answer is X" pattern
        if not answer:
            answer_match = re.search(
                r'(?:the\s+)?(?:final\s+)?answer\s+is[:\s]+([^\n.]+)',
                answer_field, re.IGNORECASE
            )
            if answer_match:
                answer = extract_numerical_answer(answer_match.group(1))

        # Try to find answer after "=" at the end of text
        if not answer:
            # Look for patterns like "= 42" or "= $42" near the end
            end_match = re.search(r'=\s*\$?\s*(-?\d[\d,]*\.?\d*)\s*$', answer_field)
            if end_match:
                answer = end_match.group(1).replace(',', '')

        # Fallback to last number in text
        if not answer:
            answer = extract_numerical_answer(answer_field)

        if not answer:
            return None

        # Use the full answer field as reasoning
        reasoning = answer_field
        # Remove "The answer is X" from end if present
        reasoning = re.sub(
            r'(?:the\s+)?(?:final\s+)?answer\s+is[:\s]+[^\n.]+\.?\s*$',
            '', reasoning, flags=re.IGNORECASE
        )
        reasoning = clean_reasoning(reasoning)

        return {
            "question": question.strip(),
            "reasoning": reasoning,
            "answer": answer.strip(),
            "source": "orcamath",
        }

    except Exception as e:
        logger.debug(f"Failed to convert orcamath item: {e}")
        return None


# =============================================================================
# Main converter
# =============================================================================

CONVERTERS = {
    "bespoke": convert_bespoke_stratos,
    "metamath": convert_metamath,
    "openmath": convert_openmath,
    "gsm8k": convert_gsm8k,
    "orcamath": convert_orcamath,
}


def format_to_think_answer(item: Dict[str, Any]) -> str:
    """
    Format a converted item to <think>/#### structure.

    Returns the assistant response with proper tags.
    """
    reasoning = item.get("reasoning", "")
    answer = item.get("answer", "")

    # Remove any existing \boxed{} or #### from reasoning to avoid duplication
    reasoning = re.sub(r'\\boxed\{[^}]*\}', '', reasoning)
    reasoning = re.sub(r'####\s*\S+\s*$', '', reasoning)
    reasoning = reasoning.strip()

    # Clean answer - ensure it's number only (remove commas)
    answer = answer.replace(',', '')

    return f"<think>\n{reasoning}\n</think>\n#### {answer}"


def format_to_chat_template(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Format a converted item to Qwen chat template.

    Returns a dict with messages list for training.
    """
    question = item.get("question", "")
    reasoning = item.get("reasoning", "")
    answer = item.get("answer", "")

    # Clean reasoning - remove any existing \boxed{} or #### to avoid duplication
    cleaned_reasoning = re.sub(r'\\boxed\{[^}]*\}', '', reasoning)
    cleaned_reasoning = re.sub(r'####\s*\S+\s*$', '', cleaned_reasoning).strip()

    # Clean answer - remove commas from numbers (e.g., 12,650 -> 12650)
    cleaned_answer = answer.replace(',', '')

    # Use #### NUMBER format (GSM8K native format, compatible with lm-evaluation-harness)
    assistant_response = f"<think>\n{cleaned_reasoning}\n</think>\n#### {cleaned_answer}"

    return {
        "messages": [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": assistant_response},
        ],
        "question": question,
        "reasoning": cleaned_reasoning,
        "answer": cleaned_answer,
        "source": item.get("source", "unknown"),
    }


def convert_dataset_file(
    input_path: str,
    output_path: str,
    dataset_name: str,
) -> Tuple[int, int]:
    """
    Convert a single dataset file.

    Returns:
        Tuple of (success_count, fail_count)
    """
    if dataset_name not in CONVERTERS:
        logger.error(f"No converter for dataset: {dataset_name}")
        return 0, 0

    converter = CONVERTERS[dataset_name]
    success_count = 0
    fail_count = 0

    # Count total lines
    with open(input_path, 'r', encoding='utf-8') as f:
        total = sum(1 for _ in f)

    # Convert
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:

        for line in tqdm(f_in, total=total, desc=f"Converting {dataset_name}"):
            try:
                item = json.loads(line.strip())
                converted = converter(item)

                if converted:
                    formatted = format_to_chat_template(converted)
                    f_out.write(json.dumps(formatted, ensure_ascii=False) + '\n')
                    success_count += 1
                else:
                    fail_count += 1

            except json.JSONDecodeError:
                fail_count += 1
            except Exception as e:
                logger.debug(f"Conversion error: {e}")
                fail_count += 1

    return success_count, fail_count


def convert_all_datasets() -> Dict[str, Dict[str, int]]:
    """
    Convert all downloaded datasets.

    Returns:
        Dict mapping dataset names to conversion stats
    """
    logger.info("=" * 60)
    logger.info("Converting Datasets to <think>/<answer> Format")
    logger.info("=" * 60)

    stats = {}

    for name in CONVERTERS.keys():
        input_path = os.path.join(RAW_DIR, f"{name}.jsonl")
        output_path = os.path.join(RAW_DIR, f"{name}_formatted.jsonl")

        if not os.path.exists(input_path):
            logger.info(f"Skipping {name} - not downloaded")
            continue

        logger.info(f"\nConverting {name}...")
        success, fail = convert_dataset_file(input_path, output_path, name)

        stats[name] = {"success": success, "fail": fail}
        logger.info(f"  Success: {success}, Failed: {fail}")

    logger.info("\n" + "=" * 60)
    logger.info("Conversion Complete!")
    logger.info("=" * 60)

    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Convert math datasets to <think>/<answer> format"
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Specific dataset to convert (default: all)"
    )
    args = parser.parse_args()

    if args.dataset:
        if args.dataset not in CONVERTERS:
            logger.error(f"Unknown dataset: {args.dataset}")
            logger.info(f"Available: {list(CONVERTERS.keys())}")
            return

        input_path = os.path.join(RAW_DIR, f"{args.dataset}.jsonl")
        output_path = os.path.join(RAW_DIR, f"{args.dataset}_formatted.jsonl")

        if not os.path.exists(input_path):
            logger.error(f"Input file not found: {input_path}")
            return

        success, fail = convert_dataset_file(input_path, output_path, args.dataset)
        logger.info(f"Converted {args.dataset}: {success} success, {fail} failed")
    else:
        convert_all_datasets()


if __name__ == "__main__":
    main()
