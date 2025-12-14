"""
Data Preparation Module.

Provides tools for:
- Downloading math reasoning datasets
- Converting formats to <think>/<answer> structure
- Quality filtering
- Merging datasets with configurable proportions
"""

from .config import DataConfig, DATASETS
