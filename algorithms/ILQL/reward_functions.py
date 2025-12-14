"""
Reward Functions for ILQL Training.

Provides reward computation for GSM8K mathematical reasoning task:
- Correctness reward: +1.0 if answer matches ground truth, 0.0 otherwise
- Format reward: 0-1.0 based on <think>/<answer> tag structure

Uses OREO's reward model with explicit penalties for exploitation:
- Multiple #### markers: -2 * (n-1)
- Multiple <think> or </think> tags: -(n-1)
- Garbage characters after ####: -2
"""

import re
from typing import List, Optional, Tuple


# =============================================================================
# Chat Template Helpers
# =============================================================================

def apply_qwen_chat_template(
    tokenizer,
    messages: List[dict],
    tokenize: bool = False,
    add_generation_prompt: bool = False
) -> str:
    """
    Apply Qwen chat template manually for compatibility with older transformers.

    Falls back to manual formatting if apply_chat_template is not available.

    Args:
        tokenizer: Tokenizer (may or may not have apply_chat_template)
        messages: List of message dicts with 'role' and 'content'
        tokenize: Whether to return tokens (always False for this helper)
        add_generation_prompt: Whether to add assistant prompt for generation

    Returns:
        Formatted chat string
    """
    # Try using built-in method first
    if hasattr(tokenizer, 'apply_chat_template'):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt
            )
        except Exception:
            pass  # Fall back to manual formatting

    # Manual Qwen chat template formatting
    formatted = ""

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"

    if add_generation_prompt:
        formatted += "<|im_start|>assistant\n"

    return formatted


# =============================================================================
# Answer Extraction Helpers
# =============================================================================

def extract_answer_from_tags(text: str) -> Optional[str]:
    """
    Extract content between <answer>...</answer> tags.

    Args:
        text: Text containing answer tags

    Returns:
        Extracted answer text or None if not found
    """
    pattern = r'<answer>(.*?)</answer>'
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def extract_boxed_answer(text: str) -> Optional[str]:
    """
    Extract content from \\boxed{...} format (common in math).

    Args:
        text: Text containing boxed answer

    Returns:
        Extracted answer text or None if not found
    """
    pattern = r'\\boxed\{([^}]+)\}'
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def extract_gsm8k_ground_truth(answer: str) -> str:
    """
    Extract numerical answer after "####" in GSM8K format.

    GSM8K answers are formatted as:
    "Explanation text...\\n#### 72"

    Args:
        answer: GSM8K answer string

    Returns:
        Numerical answer as string (e.g., "72")
    """
    pattern = r'####\s*(\S+)'
    match = re.search(pattern, answer)
    return match.group(1).strip() if match else answer.strip()


def normalize_number(text: str) -> Optional[float]:
    """
    Normalize numerical string for comparison.

    Handles edge cases:
    - "1,000" vs "1000" (removes commas)
    - "$72" (removes currency symbols)
    - "72 apples" (extracts number)
    - Multiple numbers (uses last occurrence - typically the final answer)

    Args:
        text: Text containing a number

    Returns:
        Float value or None if no number found
    """
    if not text:
        return None

    # Remove whitespace and commas
    text = text.replace(',', '').replace(' ', '')

    # Extract numbers (handles negative and decimals)
    number_pattern = r'-?\d+\.?\d*'
    matches = re.findall(number_pattern, text)

    if matches:
        try:
            # Use last number (most likely to be final answer in GSM8K)
            return float(matches[-1])
        except ValueError:
            return None
    return None


def extract_answer_marker(text: str) -> Optional[str]:
    """
    Extract answer after #### marker (GSM8K native format).

    Args:
        text: Text containing #### answer

    Returns:
        Extracted answer or None
    """
    pattern = r'####\s*(\S+)'
    match = re.search(pattern, text)
    return match.group(1).strip() if match else None


def extract_final_answer(text: str) -> Optional[str]:
    """
    Extract final answer from completion using multiple strategies.

    Tries in order:
    1. #### NUMBER format (primary format, GSM8K native)
    2. \\boxed{...} format (legacy SFT format)
    3. <answer>...</answer> tags (legacy format)
    4. Last number in text

    Args:
        text: Completion text

    Returns:
        Extracted answer or None
    """
    # Try #### format first (primary format, GSM8K native)
    answer = extract_answer_marker(text)
    if answer:
        return answer

    # Try \\boxed{} format (legacy SFT format)
    answer = extract_boxed_answer(text)
    if answer:
        return answer

    # Try <answer> tags (legacy format)
    answer = extract_answer_from_tags(text)
    if answer:
        return answer

    # Fall back to extracting the last number
    number_pattern = r'-?\d+\.?\d*'
    matches = re.findall(number_pattern, text)
    if matches:
        return matches[-1]

    return None


# =============================================================================
# Repetition Detection (Reward Hacking Prevention)
# =============================================================================

def count_boxed_occurrences(text: str) -> int:
    """Count the number of \\boxed{ occurrences in text."""
    return len(re.findall(r'\\boxed\{', text))


def count_answer_marker_occurrences(text: str) -> int:
    """Count the number of #### occurrences in text."""
    return len(re.findall(r'####', text))


def count_tag_occurrences(text: str, tag: str) -> int:
    """Count occurrences of a specific tag (case-insensitive)."""
    return len(re.findall(re.escape(tag), text, re.IGNORECASE))


def detect_text_repetition(text: str, min_phrase_len: int = 10, min_repeats: int = 3) -> float:
    """
    Detect repetitive patterns in text.

    Returns a penalty score between 0.0 (no repetition) and 1.0 (severe repetition).

    Args:
        text: Text to analyze
        min_phrase_len: Minimum phrase length to consider
        min_repeats: Minimum number of repeats to trigger penalty

    Returns:
        Repetition penalty score (0.0 to 1.0)
    """
    if len(text) < min_phrase_len * min_repeats:
        return 0.0

    # Check for repeated substrings
    max_repetition_score = 0.0

    for phrase_len in [10, 20, 30, 50]:
        if len(text) < phrase_len * 2:
            continue

        # Slide through text and count repeated phrases
        phrase_counts = {}
        for i in range(len(text) - phrase_len + 1):
            phrase = text[i:i + phrase_len]
            # Skip whitespace-only phrases
            if phrase.strip():
                phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1

        # Find max repetition count
        if phrase_counts:
            max_count = max(phrase_counts.values())
            if max_count >= min_repeats:
                # Score based on repetition severity
                repetition_score = min(1.0, (max_count - min_repeats + 1) / 5.0)
                max_repetition_score = max(max_repetition_score, repetition_score)

    return max_repetition_score


def compute_repetition_penalty(completion: str) -> float:
    """
    Compute penalty for reward hacking patterns.

    Detects:
    1. Multiple #### occurrences (primary format)
    2. Multiple \\boxed{} occurrences (legacy format)
    3. Multiple <think> or </think> tags
    4. Repetitive text patterns

    Args:
        completion: Generated completion text

    Returns:
        Penalty value (0.0 to 1.0, where 1.0 is maximum penalty)
    """
    penalty = 0.0

    # Penalty for multiple #### markers (should only have one)
    answer_marker_count = count_answer_marker_occurrences(completion)
    if answer_marker_count > 1:
        penalty += min(0.5, 0.1 * (answer_marker_count - 1))

    # Penalty for multiple \boxed{} (legacy format, should only have one)
    boxed_count = count_boxed_occurrences(completion)
    if boxed_count > 1:
        # Increasingly harsh penalty for more occurrences
        penalty += min(0.5, 0.1 * (boxed_count - 1))

    # Penalty for multiple <think> tags (should only have one pair)
    think_open_count = count_tag_occurrences(completion, '<think>')
    think_close_count = count_tag_occurrences(completion, '</think>')

    if think_open_count > 1:
        penalty += min(0.3, 0.1 * (think_open_count - 1))
    if think_close_count > 1:
        penalty += min(0.3, 0.1 * (think_close_count - 1))

    # Penalty for repetitive text patterns ONLY after #### marker
    # Repetition in reasoning (inside <think>) is acceptable
    # Repetition after answer (e.g., "box, box, box") is exploitation
    after_answer = ""
    if "####" in completion:
        parts = completion.split("####", 1)
        if len(parts) > 1:
            # Get text after the answer number (skip the number itself)
            after_answer_part = parts[1].strip()
            # Find where the answer number ends (first non-digit/non-whitespace after ####)
            import re
            match = re.match(r'^[\s\-\d.,]+', after_answer_part)
            if match:
                after_answer = after_answer_part[match.end():].strip()
            else:
                after_answer = after_answer_part

    if after_answer:
        text_repetition = detect_text_repetition(after_answer)
        penalty += 0.5 * text_repetition

    return min(1.0, penalty)


# =============================================================================
# Reward Functions
# =============================================================================

def is_exploitation_attempt(completion: str) -> Tuple[bool, float]:
    """
    Detect reward hacking / exploitation patterns.

    Returns (is_exploit, severity) where:
    - is_exploit: True if the completion shows signs of gaming the reward
    - severity: How severe the exploitation is (1.0 to 10.0+)

    Exploitation patterns (HARD PENALTIES):
    - Multiple #### markers (CRITICAL - immediate max penalty)
    - Multiple <think> or </think> tags (SEVERE - exponential penalty)
    - Very short reasoning with answer
    - Missing <think> tags entirely
    - Repetitive garbage patterns
    """
    marker_count = len(re.findall(r'####', completion))
    think_open = completion.count('<think>')
    think_close = completion.count('</think>')

    severity = 0.0
    is_exploit = False

    # CRITICAL: Multiple #### markers - immediate max penalty
    if marker_count > 1:
        is_exploit = True
        # Exponential penalty: 2->2.0, 3->4.0, 5->8.0
        severity += 2.0 ** (marker_count - 1)

    # SEVERE: Multiple <think> tags - exponential penalty
    if think_open > 1:
        is_exploit = True
        # 2->1.0, 3->2.0, 5->4.0, 10->9.0
        severity += 1.0 * (think_open - 1)

    # SEVERE: Multiple </think> tags - this is the main mode collapse pattern
    if think_close > 1:
        is_exploit = True
        # HARD penalty: 2->2.0, 5->8.0, 10->18.0, 47->92.0
        severity += 2.0 * (think_close - 1)

    # Missing <think> tags entirely (format violation)
    if think_open == 0 or think_close == 0:
        severity += 0.5  # Moderate penalty for missing format

    # Check for repetitive garbage patterns (e.g., repeated substrings)
    if len(completion) > 100:
        # Check for repeated short patterns (degenerate output)
        for pattern_len in [5, 10, 20]:
            if len(completion) >= pattern_len * 5:
                # Check last portion for repetition
                last_portion = completion[-pattern_len * 10:]
                pattern = last_portion[:pattern_len]
                repeat_count = last_portion.count(pattern)
                if repeat_count >= 5:
                    is_exploit = True
                    severity += 2.0 * repeat_count

    return is_exploit, severity


def is_exploitation_attempt_simple(completion: str) -> bool:
    """Simple version for backward compatibility."""
    is_exploit, _ = is_exploitation_attempt(completion)
    return is_exploit


def correctness_reward(completion: str, ground_truth: str, strict_format: bool = True) -> float:
    """
    Compute correctness reward for a single completion.

    Binary reward: 1.0 if correct, 0.0 otherwise.
    With strict_format=True, applies weak penalty for exploitation attempts.

    Args:
        completion: Generated completion text
        ground_truth: Ground truth answer (GSM8K format with ####)
        strict_format: If True, apply weak penalty for exploitation attempts

    Returns:
        1.0 if correct, 0.0 if wrong, -0.1 to -0.5 for exploitation (weak penalty)
    """
    # Check for exploitation first (if strict mode)
    if strict_format:
        is_exploit, severity = is_exploitation_attempt(completion)
        if is_exploit:
            # Return weak negative reward (capped at -0.5)
            # This signals bad behavior without confusing the model
            return -min(0.5, 0.1 * min(severity, 5.0))

    # Extract predicted answer using multiple strategies
    predicted_text = extract_final_answer(completion)

    if predicted_text is None:
        return 0.0

    # Extract ground truth (handles GSM8K #### format)
    true_text = extract_gsm8k_ground_truth(ground_truth)

    # Normalize both values
    predicted = normalize_number(predicted_text)
    true = normalize_number(true_text)

    if predicted is None or true is None:
        return 0.0

    # Compare with tolerance for floating point
    is_correct = abs(predicted - true) < 1e-6

    # Simple binary reward: 1.0 if correct, 0.0 if wrong
    return 1.0 if is_correct else 0.0


def format_reward(completion: str, apply_repetition_penalty: bool = True) -> float:
    """
    Compute format reward for a single completion.

    Soft reward: 0.0-1.0 based on <think>...</think>#### format.
    Includes penalty for reward hacking (multiple tags/markers).

    Args:
        completion: Generated completion text
        apply_repetition_penalty: Whether to apply penalty for repetitive patterns

    Returns:
        Format reward between 0.0 and 1.0
    """
    score = 0.0
    completion_lower = completion.lower()

    # Check for <think> tags (only reward if exactly one pair)
    think_open_count = count_tag_occurrences(completion, '<think>')
    think_close_count = count_tag_occurrences(completion, '</think>')

    if think_open_count == 1:
        score += 0.25
    if think_close_count == 1:
        score += 0.25

    # Check for #### format (only reward if exactly one)
    answer_marker_count = count_answer_marker_occurrences(completion)

    if answer_marker_count == 1:
        score += 0.25
        # Check if #### has a number after it
        answer_match = re.search(r'####\s*(\S+)', completion)
        if answer_match:
            score += 0.25

    # Bonus: Check proper ordering (think closes before ####)
    think_end = completion_lower.find('</think>')
    answer_pos = completion.find('####')

    if think_end != -1 and answer_pos != -1 and think_end < answer_pos:
        score += 0.25  # Bonus for correct ordering

    # Normalize to 0-1 range
    base_score = min(score, 1.0)

    # Apply repetition penalty if enabled
    if apply_repetition_penalty:
        repetition_penalty = compute_repetition_penalty(completion)
        # Penalty reduces the reward (multiplier approach)
        base_score = base_score * (1.0 - repetition_penalty)

    return base_score


def compute_combined_reward(
    completion: str,
    ground_truth: str,
    correctness_weight: float = 1.0,
    format_weight: float = 0.0  # OREO uses binary rewards by default
) -> Tuple[float, float, float]:
    """
    Compute combined reward for a single completion.

    For OREO, we typically use correctness_weight=1.0 and format_weight=0.0
    to get pure binary rewards.

    Args:
        completion: Generated completion text
        ground_truth: Ground truth answer
        correctness_weight: Weight for correctness reward
        format_weight: Weight for format reward (0.0 for OREO)

    Returns:
        Tuple of (combined_reward, correctness_reward, format_reward)
    """
    corr_reward = correctness_reward(completion, ground_truth)
    fmt_reward = format_reward(completion) if format_weight > 0 else 0.0

    combined = (correctness_weight * corr_reward) + (format_weight * fmt_reward)

    return combined, corr_reward, fmt_reward


def compute_batch_rewards(
    completions: List[str],
    ground_truths: List[str],
    correctness_weight: float = 1.0,
    format_weight: float = 0.0
) -> List[float]:
    """
    Compute rewards for a batch of completions.

    For OREO, completions is a flat list (not grouped like GRPO).

    Args:
        completions: List of completion strings
        ground_truths: List of ground truth answers (same length as completions)
        correctness_weight: Weight for correctness reward
        format_weight: Weight for format reward

    Returns:
        List of rewards
    """
    rewards = []

    for completion, ground_truth in zip(completions, ground_truths):
        combined, _, _ = compute_combined_reward(
            completion, ground_truth,
            correctness_weight, format_weight
        )
        rewards.append(combined)

    return rewards


# =============================================================================
# Batch Processing Functions
# =============================================================================

def compute_single_reward(
    completion: str,
    ground_truth: str,
    **kwargs  # Ignore legacy parameters for backward compatibility
) -> float:
    """
    Compute reward for a single (completion, ground_truth) pair.

    This is the main function used in OREO trajectory generation.

    Reward scale:
    - 1.0: Correct answer with proper <think>...</think> format
    - 0.8: Correct answer but missing <think> or </think> tags
    - 0.0: Wrong answer (complete format but incorrect)

    Penalties (skip answer extraction):
    - Multiple #### markers (n markers): -2 * (n-1)
    - Multiple <think> or </think> tags (n tags): -(n-1)
    - Garbage characters after #### (fractions, text, etc.): -2

    Args:
        completion: Generated completion text
        ground_truth: Ground truth answer string (can be "42" or "#### 42")

    Returns:
        Reward value
    """
    # =================================================================
    # Step 1: Check for multiple #### markers
    # =================================================================
    marker_count = completion.count('####')
    if marker_count > 1:
        return -2.0 * (marker_count - 1)

    # =================================================================
    # Step 2: Check for multiple <think> or </think> tags
    # =================================================================
    think_open_count = completion.count('<think>')
    think_close_count = completion.count('</think>')

    if think_open_count > 1:
        return -1.0 * (think_open_count - 1)
    if think_close_count > 1:
        return -1.0 * (think_close_count - 1)

    # =================================================================
    # Step 3: Check if answer after #### is a valid number
    # Valid: integers (42), floats (1.5, 2.99), negative (-10)
    # Invalid: fractions (2/3), text (340apple), expressions (250-491.6)
    # =================================================================
    answer_match = re.search(r'####\s*(.+?)(?:\s*$)', completion)
    if answer_match:
        answer_part = answer_match.group(1).strip()
        # Must be a valid number: optional negative, digits, optional decimal
        if answer_part and not re.match(r'^-?[\d.]+$', answer_part):
            return -2.0  # Garbage characters penalty

    # =================================================================
    # Step 4: Extract answer using #### marker only
    # =================================================================
    predicted_text = extract_answer_marker(completion)
    if predicted_text is None:
        return 0.0  # No answer found

    # =================================================================
    # Step 5: Compare with ground truth (numeric comparison)
    # =================================================================
    # Handle ground_truth that may have "#### " prefix
    true_text = extract_gsm8k_ground_truth(ground_truth)

    predicted = normalize_number(predicted_text)
    true = normalize_number(true_text)

    if predicted is None or true is None:
        return 0.0

    is_correct = abs(predicted - true) < 1e-6

    if not is_correct:
        return 0.0  # Wrong answer

    # =================================================================
    # Step 6: Check format for <think> and </think> presence
    # =================================================================
    has_think_open = think_open_count == 1
    has_think_close = think_close_count == 1

    if has_think_open and has_think_close:
        return 1.0  # Correct with proper format
    else:
        return 0.8  # Correct but missing format
