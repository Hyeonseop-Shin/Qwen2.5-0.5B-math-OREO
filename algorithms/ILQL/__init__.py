"""ILQL - Implicit Language Q-Learning for Qwen2.5-0.5B on GSM8K.

ILQL is an offline RL algorithm that learns Q(s,a) and V(s) functions
to compute advantages for policy optimization without requiring online
generation during training.

Key components:
- Expectile regression for V-function (handles distribution shift)
- TD-style Q-learning with double Q-networks
- Advantage-weighted behavioral cloning for policy updates
- Optional CQL regularization for conservatism
"""

from .config import ILQLConfig, get_default_config
from .ilql_model import QwenWithQVHeads, ILQLModelOutput, create_ilql_model
from .ilql_trainer import ILQLTrainer, ILQLOutput

__all__ = [
    "ILQLConfig",
    "get_default_config",
    "QwenWithQVHeads",
    "ILQLModelOutput",
    "create_ilql_model",
    "ILQLTrainer",
    "ILQLOutput",
]
