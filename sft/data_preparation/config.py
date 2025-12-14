"""
Data Preparation Configuration.

Provides configurable settings for dataset sizes and proportions.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Optional


# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
DISTILLED_DIR = os.path.join(DATA_DIR, "distilled")
FINAL_DIR = os.path.join(DATA_DIR, "final")


# Available datasets
DATASETS = {
    "metamath": {
        "path": "meta-math/MetaMathQA",
        "size": 395000,
        "description": "MetaMathQA - 395K math QA pairs with CoT",
    },
    "openmath": {
        "path": "nvidia/OpenMathInstruct-1",
        "size": 1800000,
        "description": "OpenMathInstruct-1 - 1.8M math problems with solutions",
    },
    "gsm8k": {
        "path": "openai/gsm8k",
        "size": 7473,
        "split": "train",
        "config": "main",
        "description": "GSM8K - 7.5K grade school math problems",
    },
    "bespoke": {
        "path": "bespokelabs/Bespoke-Stratos-17k",
        "size": 16710,
        "description": "Bespoke-Stratos - 17K reasoning examples",
    },
    "orcamath": {
        "path": "microsoft/orca-math-word-problems-200k",
        "size": 200035,
        "description": "Orca-Math - 200K grade school math word problems",
    },
}


@dataclass
class DataConfig:
    """
    Configuration for data preparation pipeline.

    Args:
        target_size: Total number of samples in final dataset (default: 60000)
        dataset_proportions: Dict mapping dataset names to proportions (must sum to 1.0)
        val_split: Fraction of data to use for validation (default: 0.1)
        seed: Random seed for reproducibility (default: 42)

    Example:
        # Default: 60K samples
        config = DataConfig()

        # Custom size: 100K samples
        config = DataConfig(target_size=100000)

        # Custom proportions
        config = DataConfig(
            target_size=80000,
            dataset_proportions={"bespoke": 0.3, "metamath": 0.3, "openmath": 0.4}
        )
    """

    # Target dataset size (configurable)
    target_size: int = 60000

    # Dataset proportions (must sum to 1.0)
    # Orca-Math as base, all GSM8K, fill rest with MetaMath
    # Only 3 clean datasets with GSM8K-style reasoning
    dataset_proportions: Dict[str, float] = field(default_factory=lambda: {
        "orcamath": 0.60,          # 36K - primary dataset (clean word problems)
        "gsm8k": 0.12,             # ~7.2K - all available benchmark data
        "metamath": 0.28,          # 16.8K - fill remainder with diverse math
    })

    # Validation split (5% for test)
    val_split: float = 0.05

    # Random seed
    seed: int = 42

    # Quality filter settings
    min_reasoning_length: int = 50
    max_reasoning_length: int = 3000
    min_reasoning_steps: int = 0  # Allow any number of steps (simple problems are fine)
    max_reasoning_steps: int = 10  # Filter out samples with >10 steps (too complex for 0.5B)
    require_valid_answer: bool = True
    require_format_compliance: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Validate proportions sum to ~1.0
        total = sum(self.dataset_proportions.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Dataset proportions must sum to 1.0, got {total:.3f}"
            )

        # Ensure directories exist
        os.makedirs(RAW_DIR, exist_ok=True)
        os.makedirs(DISTILLED_DIR, exist_ok=True)
        os.makedirs(FINAL_DIR, exist_ok=True)

    @property
    def samples_per_dataset(self) -> Dict[str, int]:
        """Calculate number of samples per dataset based on target size."""
        return {
            name: int(self.target_size * prop)
            for name, prop in self.dataset_proportions.items()
        }

    @property
    def train_size(self) -> int:
        """Number of training samples."""
        return int(self.target_size * (1 - self.val_split))

    @property
    def val_size(self) -> int:
        """Number of validation samples."""
        return int(self.target_size * self.val_split)

    def get_output_paths(self) -> Dict[str, str]:
        """Get paths for output files."""
        return {
            "train": os.path.join(FINAL_DIR, "train.jsonl"),
            "val": os.path.join(FINAL_DIR, "val.jsonl"),
            "stats": os.path.join(FINAL_DIR, "stats.json"),
        }

    def __repr__(self) -> str:
        samples = self.samples_per_dataset
        lines = [
            f"DataConfig(",
            f"  target_size={self.target_size},",
            f"  train_size={self.train_size},",
            f"  val_size={self.val_size},",
            f"  samples_per_dataset={{",
        ]
        for name, count in samples.items():
            lines.append(f"    '{name}': {count},")
        lines.append("  }")
        lines.append(")")
        return "\n".join(lines)


def create_config_from_args(args) -> DataConfig:
    """Create DataConfig from command line arguments."""
    proportions = None
    if hasattr(args, 'proportions') and args.proportions:
        # Parse proportions from string like "bespoke:0.3,metamath:0.3,openmath:0.4"
        proportions = {}
        for item in args.proportions.split(','):
            name, prop = item.split(':')
            proportions[name.strip()] = float(prop.strip())

    return DataConfig(
        target_size=getattr(args, 'target_size', 60000),
        dataset_proportions=proportions if proportions else DataConfig().dataset_proportions,
        seed=getattr(args, 'seed', 42),
    )
