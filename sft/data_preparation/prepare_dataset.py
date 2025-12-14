#!/usr/bin/env python3
"""
Integrated Dataset Preparation Pipeline.

Processes datasets iteratively until target final count is reached.
This ensures we get the exact number of filtered samples we want.

Usage:
    python prepare_dataset.py --target-size 60000
    python prepare_dataset.py --target-size 10000 --batch-size 5000
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

from datasets import load_dataset
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preparation.config import (
    DataConfig, DATASETS, RAW_DIR, FINAL_DIR, create_config_from_args
)
from data_preparation.format_converters import (
    CONVERTERS, format_to_chat_template
)
from data_preparation.quality_filter import QualityFilter


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class DatasetProgress:
    """Track progress for a single dataset."""
    name: str
    target: int
    collected: int = 0
    processed: int = 0
    format_failed: int = 0
    filter_failed: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.target - self.collected)

    @property
    def is_complete(self) -> bool:
        return self.collected >= self.target

    def __repr__(self) -> str:
        return (
            f"{self.name}: {self.collected}/{self.target} "
            f"(processed={self.processed}, format_fail={self.format_failed}, "
            f"filter_fail={self.filter_failed})"
        )


class IntegratedPipeline:
    """
    Integrated pipeline that processes until target is reached.

    For each dataset:
    1. Load dataset from HuggingFace (streaming if large)
    2. Convert each sample
    3. Filter each sample
    4. Keep collecting until target is reached
    """

    def __init__(self, config: DataConfig, batch_size: int = 10000):
        self.config = config
        self.batch_size = batch_size
        self.quality_filter = QualityFilter(config)

    def process_sample(
        self,
        item: Dict[str, Any],
        dataset_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Process a single sample: convert + filter."""
        # Get converter
        converter = CONVERTERS.get(dataset_name)
        if not converter:
            return None

        # Convert to unified format
        converted = converter(item)
        if not converted:
            return None

        # Format to chat template
        formatted = format_to_chat_template(converted)

        # Apply quality filter
        passed, reason = self.quality_filter.filter_sample(formatted)
        if not passed:
            return None

        return formatted

    def process_dataset(
        self,
        name: str,
        target_count: int,
        seed: int = 42,
    ) -> Tuple[list, DatasetProgress]:
        """
        Process a dataset until target count is reached.

        Returns:
            Tuple of (collected_samples, progress_stats)
        """
        if name not in DATASETS:
            logger.error(f"Unknown dataset: {name}")
            return [], DatasetProgress(name=name, target=target_count)

        if name not in CONVERTERS:
            logger.error(f"No converter for dataset: {name}")
            return [], DatasetProgress(name=name, target=target_count)

        info = DATASETS[name]
        progress = DatasetProgress(name=name, target=target_count)
        collected_samples = []

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {name}: target={target_count}")
        logger.info(f"{'='*60}")

        # Load dataset
        kwargs = {}
        if "config" in info:
            kwargs["name"] = info["config"]
        if "split" in info:
            kwargs["split"] = info["split"]
        else:
            kwargs["split"] = "train"

        try:
            dataset = load_dataset(info["path"], **kwargs)
            logger.info(f"Loaded {len(dataset)} samples from {info['path']}")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            return [], progress

        # Shuffle for randomness
        dataset = dataset.shuffle(seed=seed)

        # Check if dataset is large enough
        dataset_size = len(dataset)
        if dataset_size < target_count:
            logger.warning(
                f"Dataset {name} has only {dataset_size} samples, "
                f"target is {target_count}. Will use all available."
            )

        # Process samples with progress bar
        with tqdm(total=target_count, desc=f"Collecting {name}") as pbar:
            for item in dataset:
                if progress.is_complete:
                    break

                progress.processed += 1

                # Convert to dict if needed
                if hasattr(item, 'to_dict'):
                    item = item.to_dict()
                elif not isinstance(item, dict):
                    item = dict(item)

                # Process (convert + filter)
                result = self.process_sample(item, name)

                if result is not None:
                    collected_samples.append(result)
                    progress.collected += 1
                    pbar.update(1)
                else:
                    # Determine failure reason for stats
                    converter = CONVERTERS[name]
                    converted = converter(item)
                    if converted is None:
                        progress.format_failed += 1
                    else:
                        progress.filter_failed += 1

        logger.info(f"Completed: {progress}")
        return collected_samples, progress

    def run(self, fill_dataset: str = "metamath") -> Dict[str, Any]:
        """
        Run the full pipeline for all datasets.

        If any dataset has a shortfall, fill with the fill_dataset.

        Args:
            fill_dataset: Dataset to use for filling gaps (default: metamath)

        Returns:
            Dict with collected samples and statistics
        """
        all_samples = []
        all_progress = {}

        logger.info("="*60)
        logger.info("Integrated Dataset Preparation Pipeline")
        logger.info("="*60)
        logger.info(f"Target size: {self.config.target_size}")
        logger.info(f"Targets per dataset: {self.config.samples_per_dataset}")
        logger.info(f"Fill dataset: {fill_dataset}")
        logger.info("")

        # Process non-fill datasets first
        for name, target in self.config.samples_per_dataset.items():
            if target == 0 or name == fill_dataset:
                continue

            samples, progress = self.process_dataset(
                name=name,
                target_count=target,
                seed=self.config.seed,
            )

            all_samples.extend(samples)
            all_progress[name] = progress

        # Calculate shortfall and add to fill_dataset target
        current_collected = len(all_samples)
        fill_target = self.config.samples_per_dataset.get(fill_dataset, 0)
        shortfall = self.config.target_size - current_collected - fill_target

        if shortfall > 0:
            logger.info(f"\nShortfall detected: {shortfall} samples")
            logger.info(f"Increasing {fill_dataset} target from {fill_target} to {fill_target + shortfall}")
            fill_target += shortfall

        # Process fill dataset with adjusted target
        if fill_target > 0:
            samples, progress = self.process_dataset(
                name=fill_dataset,
                target_count=fill_target,
                seed=self.config.seed,
            )
            all_samples.extend(samples)
            all_progress[fill_dataset] = progress

        # Summary
        logger.info("\n" + "="*60)
        logger.info("Pipeline Complete!")
        logger.info("="*60)

        total_collected = sum(p.collected for p in all_progress.values())
        total_target = self.config.target_size

        logger.info(f"\nTotal collected: {total_collected}/{total_target}")
        logger.info("\nPer-dataset breakdown:")
        for name, progress in all_progress.items():
            pct = (progress.collected / progress.target * 100) if progress.target > 0 else 0
            logger.info(f"  {name}: {progress.collected}/{progress.target} ({pct:.1f}%)")

        return {
            "samples": all_samples,
            "progress": all_progress,
            "total_collected": total_collected,
            "total_target": total_target,
        }


def save_dataset(
    samples: list,
    output_path: str,
    config: DataConfig,
    val_count: int = 3000,
) -> Tuple[str, str]:
    """
    Save samples to train/val splits.

    Args:
        samples: List of samples to save
        output_path: Base output path
        config: DataConfig for seed
        val_count: Exact number of validation samples (default: 3000)

    Returns:
        Tuple of (train_path, val_path)
    """
    import random
    random.seed(config.seed)
    random.shuffle(samples)

    # Split with exact val count
    val_size = min(val_count, len(samples))
    train_samples = samples[val_size:]
    val_samples = samples[:val_size]

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    train_path = output_path.replace('.jsonl', '_train.jsonl')
    val_path = output_path.replace('.jsonl', '_val.jsonl')

    with open(train_path, 'w', encoding='utf-8') as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    with open(val_path, 'w', encoding='utf-8') as f:
        for sample in val_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    logger.info(f"\nSaved {len(train_samples)} train samples to {train_path}")
    logger.info(f"Saved {len(val_samples)} val samples to {val_path}")

    return train_path, val_path


def save_stats(
    result: Dict[str, Any],
    stats_path: str,
):
    """Save pipeline statistics."""
    stats = {
        "total_collected": result["total_collected"],
        "total_target": result["total_target"],
        "per_dataset": {}
    }

    for name, progress in result["progress"].items():
        stats["per_dataset"][name] = {
            "target": progress.target,
            "collected": progress.collected,
            "processed": progress.processed,
            "format_failed": progress.format_failed,
            "filter_failed": progress.filter_failed,
        }

    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Saved stats to {stats_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare SFT dataset with target final counts"
    )
    parser.add_argument(
        "--target-size", type=int, default=60000,
        help="Total target dataset size (default: 60000)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=10000,
        help="Batch size for processing (default: 10000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--proportions", type=str, default=None,
        help="Dataset proportions as 'name:prop,name:prop'"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path (default: data/final/sft_dataset.jsonl)"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    config = create_config_from_args(args)

    logger.info(f"Configuration:\n{config}")

    # Run pipeline
    pipeline = IntegratedPipeline(config, batch_size=args.batch_size)
    result = pipeline.run()

    if not result["samples"]:
        logger.error("No samples collected!")
        return

    # Save
    output_path = args.output or os.path.join(FINAL_DIR, "sft_dataset.jsonl")
    train_path, val_path = save_dataset(result["samples"], output_path, config)

    # Save stats
    stats_path = output_path.replace('.jsonl', '_stats.json')
    save_stats(result, stats_path)

    # Print examples
    logger.info("\n" + "="*60)
    logger.info("Sample outputs (first 2 per source):")
    logger.info("="*60)

    by_source = {}
    for sample in result["samples"]:
        source = sample.get("source", "unknown")
        if source not in by_source:
            by_source[source] = []
        if len(by_source[source]) < 2:
            by_source[source].append(sample)

    for source, samples in by_source.items():
        logger.info(f"\n--- {source.upper()} ---")
        for i, sample in enumerate(samples):
            logger.info(f"\nExample {i+1}:")
            logger.info(f"Q: {sample['question'][:100]}...")
            logger.info(f"A: {sample['answer']}")


if __name__ == "__main__":
    main()
