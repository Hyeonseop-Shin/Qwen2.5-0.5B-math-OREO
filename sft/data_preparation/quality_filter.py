#!/usr/bin/env python3
"""
Quality Filter for Math Datasets.

Filters out low-quality samples based on:
- Reasoning length and step count
- Answer validity
- Format compliance (<think>/<answer> tags)
"""

import os
import sys
import re
import json
import argparse
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preparation.config import DataConfig, RAW_DIR


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class FilterStats:
    """Statistics for quality filtering."""
    total: int = 0
    passed: int = 0
    failed_reasoning_length: int = 0
    failed_reasoning_steps_too_few: int = 0
    failed_reasoning_steps_too_many: int = 0
    failed_answer_invalid: int = 0
    failed_format: int = 0
    failed_contains_code: int = 0
    failed_contains_html: int = 0
    failed_contains_latex: int = 0
    failed_verbose_reasoning: int = 0
    failed_incomplete_reasoning: int = 0
    failed_other: int = 0

    def __repr__(self) -> str:
        pass_rate = (self.passed / self.total * 100) if self.total > 0 else 0
        return (
            f"FilterStats(\n"
            f"  total={self.total},\n"
            f"  passed={self.passed} ({pass_rate:.1f}%),\n"
            f"  failed_reasoning_length={self.failed_reasoning_length},\n"
            f"  failed_reasoning_steps_too_few={self.failed_reasoning_steps_too_few},\n"
            f"  failed_reasoning_steps_too_many={self.failed_reasoning_steps_too_many},\n"
            f"  failed_answer_invalid={self.failed_answer_invalid},\n"
            f"  failed_format={self.failed_format},\n"
            f"  failed_contains_code={self.failed_contains_code},\n"
            f"  failed_contains_html={self.failed_contains_html},\n"
            f"  failed_contains_latex={self.failed_contains_latex},\n"
            f"  failed_verbose_reasoning={self.failed_verbose_reasoning},\n"
            f"  failed_incomplete_reasoning={self.failed_incomplete_reasoning},\n"
            f"  failed_other={self.failed_other}\n"
            f")"
        )


class QualityFilter:
    """
    Quality filter for math reasoning samples.

    Filters based on:
    - Reasoning length (min/max)
    - Reasoning step count
    - Answer validity (numeric)
    - Format compliance (has proper tags)
    """

    def __init__(self, config: DataConfig):
        """Initialize filter with configuration."""
        self.config = config
        self.min_reasoning_length = config.min_reasoning_length
        self.max_reasoning_length = config.max_reasoning_length
        self.min_reasoning_steps = config.min_reasoning_steps
        self.max_reasoning_steps = config.max_reasoning_steps
        self.require_valid_answer = config.require_valid_answer
        self.require_format_compliance = config.require_format_compliance

    def count_reasoning_steps(self, reasoning: str) -> int:
        """Count the number of reasoning steps in text."""
        if not reasoning:
            return 0

        # Count by various step indicators
        step_patterns = [
            r'step\s*\d+',           # Step 1, Step 2, etc.
            r'^\s*\d+[\.\)]\s',      # 1. or 1) at start of line
            r'first|second|third|then|next|finally',  # Transition words
            r'we\s+(?:need|have|get|find|calculate)',  # Action phrases
        ]

        step_count = 0
        for pattern in step_patterns:
            matches = re.findall(pattern, reasoning, re.IGNORECASE | re.MULTILINE)
            step_count += len(matches)

        # Also count by paragraphs/sections if few explicit steps
        if step_count < 2:
            paragraphs = [p for p in reasoning.split('\n\n') if p.strip()]
            step_count = max(step_count, len(paragraphs))

        return step_count

    def is_valid_answer(self, answer: str) -> bool:
        """Check if answer is a valid numerical value."""
        if not answer:
            return False

        # Clean the answer
        cleaned = answer.strip()
        cleaned = cleaned.replace(',', '')
        cleaned = cleaned.replace('$', '')
        cleaned = cleaned.replace('%', '')

        # Check if it's a number (int, float, or fraction)
        try:
            if '/' in cleaned:
                # Fraction
                parts = cleaned.split('/')
                if len(parts) == 2:
                    float(parts[0])
                    float(parts[1])
                    return True
            else:
                float(cleaned)
                return True
        except ValueError:
            pass

        return False

    def has_format_compliance(self, item: Dict[str, Any]) -> bool:
        """Check if item has proper <think>/#### format."""
        messages = item.get('messages', [])

        for msg in messages:
            if msg.get('role') == 'assistant':
                content = msg.get('content', '')
                has_think = '<think>' in content and '</think>' in content
                # Check for #### NUMBER pattern (GSM8K native format)
                has_answer_marker = '#### ' in content
                return has_think and has_answer_marker

        return False

    def contains_code_patterns(self, text: str) -> bool:
        """Check if text contains code patterns that should be filtered out."""
        code_patterns = [
            # Code block markers (high confidence)
            r'<llm-code>',
            r'</llm-code>',
            r'<llm-code-output>',
            r'</llm-code-output>',
            r'```python',
            r'```\s*\n.*?import\s+',
            r'```',  # Any code block

            # Python import statements (anywhere in text)
            r'import\s+sympy',
            r'import\s+numpy',
            r'import\s+scipy',
            r'import\s+math\b',
            r'from\s+sympy\s+import',
            r'from\s+numpy\s+import',

            # Python-specific patterns (require more context)
            r'def\s+\w+\s*\([^)]*\)\s*:',  # Function definitions with colon
            r'for\s+\w+\s+in\s+range\s*\(',  # Python for loops with range()
            r'print\s*\(["\']',  # Print statements with string
            r'result\s*=\s*\w+\(',  # Variable assignment with function call

            # Tool/language references that indicate code was used
            r'using\s+python',
            r"python's\s+",
            r'python\s+code',
            r'write\s+a\s+program',
            r"let's\s+code",
            r'sagemathcell',
            r'SageMath',
            r'use\s+sympy',
            r'use\s+python',
            r'modular\s+arithmetic',  # Often indicates code-based solution
            r'we\s+will\s+use\s+python',
            r'to\s+compute\s+this\s+using',
            r'we\s+can\s+use\s+python',
            r'using\s+a\s+(program|script|code)',
        ]
        for pattern in code_patterns:
            if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
                return True
        return False

    def contains_html_patterns(self, text: str) -> bool:
        """Check if text contains HTML/XML tags that should be filtered out."""
        html_patterns = [
            # Common HTML tags
            r'<div[^>]*>',
            r'</div>',
            r'<span[^>]*>',
            r'</span>',
            r'<p[^>]*>',
            r'</p>',
            r'<br\s*/?>',
            r'<table[^>]*>',
            r'<tr[^>]*>',
            r'<td[^>]*>',
            r'<img[^>]*>',
            r'<a\s+href=',
            r'<script[^>]*>',
            r'<style[^>]*>',
            r'&nbsp;',
            r'&lt;',
            r'&gt;',
            r'&amp;',
            # XML-like tags (but not our <think> tags)
            r'<\|[^|]+\|>',  # Tags like <|begin_of_thought|>
        ]
        for pattern in html_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def contains_complex_latex(self, text: str) -> bool:
        """Check if text contains complex LaTeX that makes reasoning unclear."""
        # We allow simple math like \boxed{}, basic fractions, etc.
        # But filter out complex LaTeX environments
        complex_latex_patterns = [
            r'\\begin\{',  # LaTeX environments
            r'\\end\{',
            r'\\frac\{[^}]*\{',  # Nested fractions
            r'\\sum_',  # Summation
            r'\\int_',  # Integrals
            r'\\prod_',  # Products
            r'\\lim_',  # Limits
            r'\\sqrt\[',  # nth roots
            r'\\matrix',
            r'\\bmatrix',
            r'\\pmatrix',
            r'\\left\\',
            r'\\right\\',
            r'\\mathbb\{',
            r'\\mathcal\{',
            r'\\text\{[^}]{20,}\}',  # Long text in math mode
            r'\$\$[^$]{100,}\$\$',  # Long display math
        ]
        for pattern in complex_latex_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def is_verbose_reasoning(self, text: str) -> bool:
        """Check if reasoning is too verbose/conversational (not GSM8K style)."""
        # GSM8K style is concise, direct math reasoning.
        # Filter out chatty, stream-of-consciousness style reasoning.

        # Patterns that appear in conversational/chatty reasoning
        verbose_patterns = [
            # Thinking out loud
            r"^okay,?\s",
            r"^alright,?\s",
            r"^so,?\s+i\s",
            r"let me see",
            r"let me think",
            r"let me check",
            r"let me confirm",
            r"hmm+",
            r"hm+,",
            r"um+,?\s",
            r"uh+,?\s",
            # First person hedging
            r"i think\s+(that\s+)?i",
            r"i believe\s+that",
            r"i remember\s+that",
            r"i'm not\s+(really\s+)?sure",
            r"i guess\s+that",
            r"i need to",
            # Self-correction/doubt
            r"wait,?\s",
            r"oh,?\s+i\s+see",
            r"actually,?\s+no",
            r"no,?\s+wait",
            r"let me redo",
            r"let me recalculate",
            # Meta-commentary
            r"this is (a )?(tricky|interesting|simple|easy|straightforward)",
            r"that's (a )?(good|great|interesting) question",
            r"the problem (says|states|tells|asks)",
            r", right\?",
        ]

        verbose_count = 0
        for pattern in verbose_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            verbose_count += len(matches)

        # If more than 2 verbose patterns, it's too conversational
        if verbose_count > 2:
            return True

        # Check for very long sentences (GSM8K has short, direct sentences)
        sentences = re.split(r'[.!?]\s+', text)
        long_sentences = [s for s in sentences if len(s) > 250]
        if len(long_sentences) > 2:
            return True

        return False

    def is_incomplete_reasoning(self, text: str) -> bool:
        """
        Check if reasoning appears incomplete or broken.

        Relaxed filter: If we can extract a valid answer, minor informal
        endings (human-style) are acceptable. Only reject truly broken text.
        """
        text_stripped = text.strip()

        # Very short reasoning is likely incomplete
        if len(text_stripped) < 20:
            return True

        # Check for truly incomplete patterns (use \Z for actual end of string)
        end_patterns = [
            r'\.\.\.\s*\Z',  # Ends with ...
            r'…\s*\Z',  # Ends with ellipsis character
            r'=\s*\Z',  # Ends with equals sign only (incomplete equation)
            r'\(\s*\Z',  # Ends with open paren
            r'\[\s*\Z',  # Ends with open bracket
        ]

        for pattern in end_patterns:
            if re.search(pattern, text_stripped):
                return True

        # Check for placeholder text patterns (can appear anywhere)
        placeholder_patterns = [
            r'\[\.{3,}\]',  # [...]
            r'\[insert\b',
            r'\[TODO\b',
            r'\bTBD\b',
            r'\bXXX\b',
            r'_{3,}',  # Three+ underscores (blanks)
        ]

        for pattern in placeholder_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True

        return False

    def filter_sample(self, item: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check if a sample passes quality filters.

        Filters to make output similar to GSM8K:
        - No code/programming
        - No HTML/XML tags
        - No complex LaTeX
        - No verbose/conversational reasoning
        - No incomplete/broken reasoning

        Returns:
            Tuple of (passed: bool, failure_reason: str)
        """
        reasoning = item.get('reasoning', '')
        answer = item.get('answer', '')
        question = item.get('question', '')

        # Check for code patterns (reject samples with code)
        if self.contains_code_patterns(reasoning):
            return False, "contains_code"
        if self.contains_code_patterns(question):
            return False, "contains_code"

        # Check for HTML/XML patterns
        if self.contains_html_patterns(reasoning):
            return False, "contains_html"

        # Check for complex LaTeX
        if self.contains_complex_latex(reasoning):
            return False, "contains_latex"

        # Check for verbose/conversational reasoning (not GSM8K style)
        if self.is_verbose_reasoning(reasoning):
            return False, "verbose_reasoning"

        # Check for incomplete/broken reasoning
        if self.is_incomplete_reasoning(reasoning):
            return False, "incomplete_reasoning"

        # Check reasoning length
        reasoning_len = len(reasoning)
        if reasoning_len < self.min_reasoning_length:
            return False, "reasoning_length"
        if reasoning_len > self.max_reasoning_length:
            return False, "reasoning_length"

        # Check reasoning steps
        step_count = self.count_reasoning_steps(reasoning)
        if self.min_reasoning_steps > 0:
            if step_count < self.min_reasoning_steps:
                return False, "reasoning_steps_too_few"
        if self.max_reasoning_steps > 0:
            if step_count > self.max_reasoning_steps:
                return False, "reasoning_steps_too_many"

        # Check answer validity
        if self.require_valid_answer:
            if not self.is_valid_answer(answer):
                return False, "answer_invalid"

        # Check numerical answer (for lm-evaluation-harness compatibility)
        # Clean commas first, then check if purely numerical
        answer_clean = answer.replace(',', '')
        is_numerical = bool(re.match(r'^-?\d+\.?\d*$', answer_clean)) or \
                       bool(re.match(r'^-?\d+/\d+$', answer_clean))
        if not is_numerical:
            return False, "answer_not_numerical"

        # Check format compliance
        if self.require_format_compliance:
            if not self.has_format_compliance(item):
                return False, "format"

        return True, ""

    def filter_dataset(
        self,
        input_path: str,
        output_path: str,
    ) -> FilterStats:
        """
        Filter a dataset file.

        Returns:
            FilterStats with counts
        """
        stats = FilterStats()

        # Count total
        with open(input_path, 'r', encoding='utf-8') as f:
            stats.total = sum(1 for _ in f)

        # Filter
        with open(input_path, 'r', encoding='utf-8') as f_in, \
             open(output_path, 'w', encoding='utf-8') as f_out:

            for line in tqdm(f_in, total=stats.total, desc="Filtering"):
                try:
                    item = json.loads(line.strip())
                    passed, reason = self.filter_sample(item)

                    if passed:
                        f_out.write(line)
                        stats.passed += 1
                    else:
                        if reason == "reasoning_length":
                            stats.failed_reasoning_length += 1
                        elif reason == "reasoning_steps_too_few":
                            stats.failed_reasoning_steps_too_few += 1
                        elif reason == "reasoning_steps_too_many":
                            stats.failed_reasoning_steps_too_many += 1
                        elif reason == "answer_invalid":
                            stats.failed_answer_invalid += 1
                        elif reason == "format":
                            stats.failed_format += 1
                        elif reason == "contains_code":
                            stats.failed_contains_code += 1
                        elif reason == "contains_html":
                            stats.failed_contains_html += 1
                        elif reason == "contains_latex":
                            stats.failed_contains_latex += 1
                        elif reason == "verbose_reasoning":
                            stats.failed_verbose_reasoning += 1
                        elif reason == "incomplete_reasoning":
                            stats.failed_incomplete_reasoning += 1
                        else:
                            stats.failed_other += 1

                except json.JSONDecodeError:
                    stats.failed_other += 1
                except Exception as e:
                    logger.debug(f"Filter error: {e}")
                    stats.failed_other += 1

        return stats


def filter_all_datasets(config: DataConfig) -> Dict[str, FilterStats]:
    """
    Filter all formatted datasets.

    Returns:
        Dict mapping dataset names to FilterStats
    """
    logger.info("=" * 60)
    logger.info("Quality Filtering Datasets")
    logger.info("=" * 60)
    logger.info(f"Min reasoning length: {config.min_reasoning_length}")
    logger.info(f"Max reasoning length: {config.max_reasoning_length}")
    logger.info(f"Min reasoning steps: {config.min_reasoning_steps}")
    logger.info(f"Max reasoning steps: {config.max_reasoning_steps}")
    logger.info("")

    quality_filter = QualityFilter(config)
    all_stats = {}

    # Find formatted files
    for filename in os.listdir(RAW_DIR):
        if filename.endswith('_formatted.jsonl'):
            dataset_name = filename.replace('_formatted.jsonl', '')
            input_path = os.path.join(RAW_DIR, filename)
            output_path = os.path.join(RAW_DIR, f"{dataset_name}_filtered.jsonl")

            logger.info(f"\nFiltering {dataset_name}...")
            stats = quality_filter.filter_dataset(input_path, output_path)
            all_stats[dataset_name] = stats
            logger.info(f"  {stats}")

    logger.info("\n" + "=" * 60)
    logger.info("Filtering Complete!")
    logger.info("=" * 60)

    # Summary
    total_passed = sum(s.passed for s in all_stats.values())
    total_total = sum(s.total for s in all_stats.values())
    logger.info(f"\nTotal: {total_passed}/{total_total} samples passed")

    return all_stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Filter math datasets for quality"
    )
    parser.add_argument(
        "--min-reasoning-length", type=int, default=50,
        help="Minimum reasoning length in characters (default: 50)"
    )
    parser.add_argument(
        "--max-reasoning-length", type=int, default=3000,
        help="Maximum reasoning length in characters (default: 3000)"
    )
    parser.add_argument(
        "--min-steps", type=int, default=0,
        help="Minimum reasoning steps (default: 0, allow any)"
    )
    args = parser.parse_args()

    config = DataConfig(
        min_reasoning_length=args.min_reasoning_length,
        max_reasoning_length=args.max_reasoning_length,
        min_reasoning_steps=args.min_steps,
    )

    filter_all_datasets(config)


if __name__ == "__main__":
    main()
