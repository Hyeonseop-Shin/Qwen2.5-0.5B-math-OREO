"""
Data Loading for OREO Training.

Provides data loading for both phases:
1. Generation phase: Load GSM8K for trajectory generation
2. Training phase: Load offline trajectories for OREO training
"""

import os
import json
from typing import Dict, List, Optional, Any

import torch
from datasets import load_dataset, Dataset
from torch.utils.data import DataLoader

from .reward_functions import (
    apply_qwen_chat_template,
    extract_gsm8k_ground_truth,
    compute_single_reward
)


# =============================================================================
# Constants
# =============================================================================

MATH_SYSTEM_PROMPT = """You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"""


# =============================================================================
# Phase 1: Generation Dataset Loading
# =============================================================================

def load_gsm8k_dataset(
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42
) -> Dataset:
    """Load GSM8K dataset with optional sampling."""
    dataset = load_dataset("openai/gsm8k", "main", split=split)

    if max_samples is not None and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))

    return dataset


def format_single_sample(
    example: Dict[str, Any],
    tokenizer,
    max_prompt_length: int
) -> Dict[str, Any]:
    """Format a single GSM8K sample for generation."""
    question = example["question"]

    # Build chat messages
    messages = [
        {"role": "system", "content": MATH_SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    # Format prompt
    formatted_prompt = apply_qwen_chat_template(
        tokenizer, messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    prompt_ids = tokenizer.encode(
        formatted_prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_prompt_length
    )

    # Extract ground truth
    ground_truth = extract_gsm8k_ground_truth(example["answer"])

    return {
        "prompt": formatted_prompt,
        "prompt_ids": prompt_ids,
        "ground_truth": ground_truth,
        "question": question,
        "full_answer": example["answer"],
    }


def format_gsm8k_for_generation(
    dataset: Dataset,
    tokenizer,
    max_prompt_length: int = 256
) -> Dataset:
    """Format GSM8K dataset for trajectory generation."""

    def format_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        return format_single_sample(example, tokenizer, max_prompt_length)

    return dataset.map(
        format_fn,
        remove_columns=dataset.column_names,
        desc="Formatting GSM8K for generation"
    )


def generation_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for generation dataloader."""
    return {
        "prompts": [item["prompt"] for item in batch],
        "prompt_ids": [item["prompt_ids"] for item in batch],
        "ground_truths": [item["ground_truth"] for item in batch],
        "questions": [item["question"] for item in batch],
        "full_answers": [item["full_answer"] for item in batch],
    }


def create_generation_dataloader(
    tokenizer,
    split: str = "train",
    batch_size: int = 1,
    max_samples: Optional[int] = None,
    max_prompt_length: int = 256,
    seed: int = 42,
    num_workers: int = 0,
    shuffle: bool = False
) -> DataLoader:
    """Create DataLoader for trajectory generation (Phase 1)."""
    raw_dataset = load_gsm8k_dataset(split, max_samples, seed)
    formatted_dataset = format_gsm8k_for_generation(
        raw_dataset, tokenizer, max_prompt_length
    )

    return DataLoader(
        formatted_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=generation_collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


# =============================================================================
# Phase 2: Offline Dataset Loading
# =============================================================================

def load_offline_dataset(path: str) -> Dataset:
    """
    Load pre-generated offline trajectories from JSONL file.

    Expected format:
    {"prompt": "...", "completion": "...", "reward": 1.0, "ground_truth": "42"}
    """
    return load_dataset("json", data_files=path, split="train")


def tokenize_trajectory(
    example: Dict[str, Any],
    tokenizer,
    max_length: int,
    recompute_rewards: bool = True
) -> Dict[str, Any]:
    """
    Tokenize a single trajectory for training.

    Args:
        example: Dict with 'prompt', 'completion', 'reward', 'ground_truth'
        tokenizer: Tokenizer instance
        max_length: Max sequence length
        recompute_rewards: If True, recompute rewards using the latest reward function
                          (important for applying updated exploitation penalties)
    """
    # Full sequence: prompt + completion
    full_text = example["prompt"] + example["completion"]

    # Tokenize
    encoding = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None
    )

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]

    # Create labels: mask prompt tokens with -100
    prompt_ids = tokenizer.encode(
        example["prompt"],
        add_special_tokens=False,
        truncation=True,
        max_length=max_length
    )
    prompt_len = len(prompt_ids)

    labels = input_ids.copy()
    labels[:prompt_len] = [-100] * prompt_len

    # Recompute rewards with updated reward function (strict exploitation penalties)
    if recompute_rewards and "ground_truth" in example:
        reward = compute_single_reward(
            completion=example["completion"],
            ground_truth=example["ground_truth"],
            apply_repetition_penalty=True,
            strict_format=True
        )
    else:
        reward = example.get("reward", 0.0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "reward": reward,
    }


def format_offline_for_training(
    dataset: Dataset,
    tokenizer,
    max_length: int = 1280,
    recompute_rewards: bool = True
) -> Dataset:
    """
    Format offline dataset for OREO training.

    Args:
        dataset: Raw dataset with prompt, completion, reward, ground_truth
        tokenizer: Tokenizer instance
        max_length: Max sequence length
        recompute_rewards: If True, recompute rewards with updated reward function
                          (applies stricter exploitation penalties)
    """
    def tokenize_fn(example: Dict[str, Any]) -> Dict[str, Any]:
        return tokenize_trajectory(example, tokenizer, max_length, recompute_rewards)

    return dataset.map(
        tokenize_fn,
        remove_columns=dataset.column_names,
        desc="Tokenizing offline dataset (recomputing rewards)" if recompute_rewards else "Tokenizing offline dataset"
    )


def get_pad_token_id(tokenizer) -> int:
    """Get pad token ID, falling back to eos token if needed."""
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return tokenizer.eos_token_id


def pad_sequence_left(
    sequence: List[int],
    max_len: int,
    pad_value: int
) -> List[int]:
    """Left-pad a sequence to max_len."""
    padding_len = max_len - len(sequence)
    return [pad_value] * padding_len + sequence


def oreo_collate_fn(batch: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    """Collate function for OREO training with left padding."""
    max_len = max(len(item["input_ids"]) for item in batch)

    padded_input_ids = []
    padded_attention_mask = []
    padded_labels = []
    rewards = []

    for item in batch:
        padded_input_ids.append(
            pad_sequence_left(item["input_ids"], max_len, pad_token_id)
        )
        padded_attention_mask.append(
            pad_sequence_left(item["attention_mask"], max_len, 0)
        )
        padded_labels.append(
            pad_sequence_left(item["labels"], max_len, -100)
        )
        rewards.append(item["reward"])

    return {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
        "rewards": torch.tensor(rewards, dtype=torch.float32),
    }


def create_oreo_dataloader(
    tokenizer,
    offline_data_path: str,
    batch_size: int = 8,
    max_length: int = 1280,
    num_workers: int = 0,
    shuffle: bool = True,
    recompute_rewards: bool = True
) -> DataLoader:
    """
    Create DataLoader for OREO training (Phase 2).

    Args:
        tokenizer: Tokenizer instance
        offline_data_path: Path to offline dataset JSONL
        batch_size: Batch size per GPU
        max_length: Max sequence length
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data
        recompute_rewards: If True, recompute rewards with updated reward function
    """
    raw_dataset = load_offline_dataset(offline_data_path)
    formatted_dataset = format_offline_for_training(
        raw_dataset, tokenizer, max_length, recompute_rewards
    )

    pad_token_id = get_pad_token_id(tokenizer)

    def collate_fn(batch):
        return oreo_collate_fn(batch, pad_token_id)

    return DataLoader(
        formatted_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


def create_eval_dataloader(
    tokenizer,
    max_samples: int = 100,
    max_prompt_length: int = 256,
    seed: int = 42
) -> DataLoader:
    """Create DataLoader for evaluation (batch_size=1, no shuffle)."""
    return create_generation_dataloader(
        tokenizer=tokenizer,
        split="test",
        batch_size=1,
        max_samples=max_samples,
        max_prompt_length=max_prompt_length,
        seed=seed,
        shuffle=False
    )


# =============================================================================
# Trajectory Saving Utilities
# =============================================================================

def save_trajectory(
    output_path: str,
    prompt: str,
    completion: str,
    reward: float,
    ground_truth: str,
    question: str = "",
    append: bool = True
):
    """Save a single trajectory to JSONL file."""
    trajectory = {
        "prompt": prompt,
        "completion": completion,
        "reward": reward,
        "ground_truth": ground_truth,
        "question": question,
    }

    mode = "a" if append else "w"
    with open(output_path, mode) as f:
        f.write(json.dumps(trajectory) + "\n")


def save_trajectories_batch(
    output_path: str,
    trajectories: List[Dict[str, Any]],
    append: bool = True
):
    """Save a batch of trajectories to JSONL file."""
    mode = "a" if append else "w"
    with open(output_path, mode) as f:
        for traj in trajectories:
            f.write(json.dumps(traj) + "\n")


# =============================================================================
# Trajectory Statistics
# =============================================================================

def count_trajectories(path: str) -> int:
    """Count number of trajectories in a JSONL file."""
    if not os.path.exists(path):
        return 0

    count = 0
    with open(path, "r") as f:
        for _ in f:
            count += 1
    return count


def get_trajectory_stats(path: str) -> Dict[str, Any]:
    """Get statistics about trajectories in a JSONL file."""
    if not os.path.exists(path):
        return {"total": 0, "correct": 0, "incorrect": 0, "accuracy": 0.0}

    total = 0
    correct = 0

    with open(path, "r") as f:
        for line in f:
            traj = json.loads(line)
            total += 1
            if traj.get("reward", 0) > 0.5:
                correct += 1

    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": correct / total if total > 0 else 0.0
    }
