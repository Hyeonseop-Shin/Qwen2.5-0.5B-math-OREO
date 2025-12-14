"""
OREO (Offline REasoning Optimization) Implementation.

A two-phase algorithm for training language models on mathematical reasoning:
1. Generate trajectories from SFT model (offline)
2. Train using Soft Bellman Optimization

Key features:
- Critic value head for V(s) estimation (default)
- Alternative log-prob regression method
- Multi-GPU support via accelerate
- PyTorch 1.12 compatible (eager attention)
"""

from .config import OREOConfig, get_default_config, list_available_checkpoints
from .oreo_model import QwenWithValueHead, ValueHead, create_oreo_model
from .oreo_trainer import OREOTrainer
from .reward_functions import correctness_reward, format_reward, compute_batch_rewards
from .data_loader import (
    load_offline_dataset,
    create_oreo_dataloader,
    create_generation_dataloader
)

__all__ = [
    "OREOConfig",
    "get_default_config",
    "list_available_checkpoints",
    "QwenWithValueHead",
    "ValueHead",
    "create_oreo_model",
    "OREOTrainer",
    "correctness_reward",
    "format_reward",
    "compute_batch_rewards",
    "load_offline_dataset",
    "create_oreo_dataloader",
    "create_generation_dataloader",
]
