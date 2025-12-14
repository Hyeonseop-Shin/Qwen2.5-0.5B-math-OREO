#!/usr/bin/env python3
"""
Merge Datasets for SFT Training.

Combines filtered datasets according to configured proportions
and creates train/val splits.

Usage:
    python merge_datasets.py --target-size 60000
    python merge_datasets.py --include-distilled --target-size 100000
"""

import os
import sys
import json
import random
import argparse
import logging
from typing import Dict, List, Any, Optional

from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preparation.config import (
    DataConfig, RAW_DIR, DISTILLED_DIR, FINAL_DIR, create_config_from_args
)


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def load_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load samples from JSONL file."""
    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            try:
                samples.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return samples


def save_jsonl(samples: List[Dict[str, Any]], path: str):
    """Save samples to JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for sample in tqdm(samples, desc=f"Saving to {os.path.basename(path)}"):
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')


def get_available_datasets() -> Dict[str, str]:
    """Find available filtered datasets."""
    datasets = {}

    # Check raw directory for filtered files
    if os.path.exists(RAW_DIR):
        for filename in os.listdir(RAW_DIR):
            if filename.endswith('_filtered.jsonl'):
                name = filename.replace('_filtered.jsonl', '')
                datasets[name] = os.path.join(RAW_DIR, filename)

    return datasets


def get_distilled_dataset() -> Optional[str]:
    """Find distilled dataset if available. Prefer cleaned version."""
    # Prefer cleaned version (filtered + replaced with GSM8K for wrong answers)
    cleaned_path = os.path.join(DISTILLED_DIR, "teacher_traces_cleaned.jsonl")
    if os.path.exists(cleaned_path):
        return cleaned_path

    # Fall back to raw traces if cleaned not available
    distilled_path = os.path.join(DISTILLED_DIR, "teacher_traces.jsonl")
    if os.path.exists(distilled_path):
        return distilled_path
    return None


def sample_from_dataset(
    samples: List[Dict[str, Any]],
    n_samples: int,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """Sample n_samples from a list of samples."""
    if len(samples) <= n_samples:
        return samples

    random.seed(seed)
    return random.sample(samples, n_samples)


def merge_datasets(
    config: DataConfig,
    include_distilled: bool = False,
) -> Dict[str, Any]:
    """
    Merge datasets according to configuration.

    Returns:
        Dict with merge statistics
    """
    logger.info("=" * 60)
    logger.info("Merging Datasets")
    logger.info("=" * 60)
    logger.info(f"Target size: {config.target_size}")
    logger.info(f"Train/Val split: {1-config.val_split:.0%}/{config.val_split:.0%}")
    logger.info(f"Include distilled: {include_distilled}")
    logger.info("")

    # Get available datasets
    available = get_available_datasets()
    logger.info(f"Available datasets: {list(available.keys())}")

    # Check for distilled data
    distilled_path = get_distilled_dataset() if include_distilled else None
    if include_distilled and distilled_path:
        logger.info(f"Found distilled dataset: {distilled_path}")

    # Calculate samples per dataset
    samples_needed = config.samples_per_dataset
    logger.info(f"\nSamples needed per dataset:")
    for name, count in samples_needed.items():
        logger.info(f"  {name}: {count}")

    # Load and sample from each dataset
    all_samples = []
    stats = {"datasets": {}}

    for name, count in samples_needed.items():
        # Handle distilled data specially
        if "distilled" in name:
            if distilled_path:
                samples = load_jsonl(distilled_path, count)
                sampled = sample_from_dataset(samples, count, config.seed)
                all_samples.extend(sampled)
                stats["datasets"][name] = len(sampled)
                logger.info(f"  Loaded {len(sampled)} from distilled data")
            else:
                logger.warning(f"  Distilled data not available, skipping")
            continue

        # Regular datasets
        if name not in available:
            logger.warning(f"  Dataset {name} not available, skipping")
            continue

        path = available[name]
        samples = load_jsonl(path, count * 2)  # Load extra for sampling
        sampled = sample_from_dataset(samples, count, config.seed)
        all_samples.extend(sampled)
        stats["datasets"][name] = len(sampled)
        logger.info(f"  Loaded {len(sampled)} from {name}")

    logger.info(f"\nTotal samples: {len(all_samples)}")

    # Shuffle
    random.seed(config.seed)
    random.shuffle(all_samples)

    # Split into train/val
    val_size = int(len(all_samples) * config.val_split)
    train_samples = all_samples[val_size:]
    val_samples = all_samples[:val_size]

    logger.info(f"Train samples: {len(train_samples)}")
    logger.info(f"Val samples: {len(val_samples)}")

    # Save
    output_paths = config.get_output_paths()

    save_jsonl(train_samples, output_paths["train"])
    logger.info(f"\nSaved train set to: {output_paths['train']}")

    save_jsonl(val_samples, output_paths["val"])
    logger.info(f"Saved val set to: {output_paths['val']}")

    # Save stats
    stats["total"] = len(all_samples)
    stats["train_size"] = len(train_samples)
    stats["val_size"] = len(val_samples)
    stats["config"] = {
        "target_size": config.target_size,
        "val_split": config.val_split,
        "seed": config.seed,
    }

    with open(output_paths["stats"], 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved stats to: {output_paths['stats']}")

    logger.info("\n" + "=" * 60)
    logger.info("Merge Complete!")
    logger.info("=" * 60)

    return stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Merge math datasets for SFT training"
    )
    parser.add_argument(
        "--target-size", type=int, default=60000,
        help="Total target dataset size (default: 60000)"
    )
    parser.add_argument(
        "--include-distilled", action="store_true",
        help="Include teacher-distilled data if available"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--proportions", type=str, default=None,
        help="Dataset proportions as 'name:prop,name:prop'"
    )
    args = parser.parse_args()

    config = create_config_from_args(args)
    logger.info(f"Configuration:\n{config}")

    merge_datasets(config, include_distilled=args.include_distilled)


if __name__ == "__main__":
    main()
