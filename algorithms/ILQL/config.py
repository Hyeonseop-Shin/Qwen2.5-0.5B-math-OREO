"""
ILQL Training Configuration.

Dataclass-based configuration for Implicit Language Q-Learning training
on Qwen2.5-0.5B-Instruct with PyTorch 1.12 compatibility.
"""

from dataclasses import dataclass, field
from typing import Optional, List
import os


@dataclass
class ILQLConfig:
    """Configuration for ILQL training."""

    # =========================================================================
    # Model Paths
    # =========================================================================
    model_path: str = "/home/hsshin/allganize/checkpoints/sft/best"
    tokenizer_path: Optional[str] = None  # If None, uses model_path

    # Attention implementation for PyTorch 1.12 compatibility
    # Must be "eager" since PyTorch 1.12 lacks SDPA support
    attn_implementation: str = "eager"

    # =========================================================================
    # ILQL Algorithm Hyperparameters
    # =========================================================================
    # Expectile for V-function (tau=0.5 is mean, tau>0.5 emphasizes high values)
    tau: float = 0.7                      # Expectile parameter for V-loss
    gamma: float = 0.99                   # Discount factor
    beta: float = 1.0                     # Temperature for advantage-weighted BC

    # Double Q-learning for stability
    two_qs: bool = True                   # Use two Q-heads
    target_update_rate: float = 0.005     # Polyak averaging for target networks

    # CQL (Conservative Q-Learning) regularization
    use_cql: bool = True                  # Enable CQL loss
    cql_alpha: float = 0.005              # CQL regularization coefficient

    # KL divergence penalty (prevents distribution collapse in offline RL)
    use_kl_penalty: bool = True           # Enable KL penalty against reference model
    kl_coef: float = 0.1                  # KL penalty coefficient (β in RLHF literature)

    # Loss weights - conservative for 0.5B model
    q_loss_weight: float = 1.0
    v_loss_weight: float = 1.0
    policy_loss_weight: float = 0.5       # Reduced to prevent aggressive policy updates
    cql_loss_weight: float = 1.0

    # =========================================================================
    # Generation Phase - Trajectory Collection
    # =========================================================================
    num_trajectories: int = 16            # Trajectories per problem
    gen_temperature: float = 1.0          # High temp for exploration
    gen_top_p: float = 0.95
    gen_top_k: int = 50
    gen_max_new_tokens: int = 1024
    gen_batch_size: int = 1
    gen_do_sample: bool = True

    # =========================================================================
    # Training Hyperparameters
    # =========================================================================
    learning_rate: float = 1e-5           # Base model learning rate
    q_head_lr: float = 5e-5               # Separate LR for Q heads
    v_head_lr: float = 5e-5               # Separate LR for V head
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0            # Gradient clipping

    num_epochs: int = 3
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 8  # Effective batch ~256 with 4 GPUs

    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"

    # =========================================================================
    # Sequence Length
    # =========================================================================
    max_seq_length: int = 1024            # Maximum total sequence length (reduced for memory)
    max_prompt_length: int = 256          # Maximum prompt length

    # =========================================================================
    # Precision and Memory
    # =========================================================================
    model_dtype: str = "float32"          # "float32" or "float16"
    mixed_precision: str = "no"           # Must be "no" for PyTorch 1.12
    gradient_checkpointing: bool = True

    # =========================================================================
    # Dataset
    # =========================================================================
    dataset_name: str = "openai/gsm8k"
    dataset_split: str = "train"
    max_samples: Optional[int] = None     # None = use full dataset (~7.5k)

    # =========================================================================
    # Paths
    # =========================================================================
    offline_data_path: str = "/home/hsshin/allganize/rl/ILQL/offline_dataset.jsonl"
    output_dir: str = "/home/hsshin/allganize/checkpoints/ilql"
    logging_dir: str = "/home/hsshin/allganize/logs/ilql_logs"

    # =========================================================================
    # Logging and Checkpointing
    # =========================================================================
    logging_steps: int = 10
    save_steps: int = 1000
    eval_steps: int = 1000
    save_total_limit: int = 3             # Keep only last N checkpoints

    # =========================================================================
    # Reproducibility
    # =========================================================================
    seed: int = 42

    # =========================================================================
    # Evaluation
    # =========================================================================
    eval_samples: int = 100               # Number of samples for quick evaluation
    eval_during_training: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path

        # Ensure output directories exist
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.logging_dir, exist_ok=True)

        # Ensure offline data directory exists
        offline_dir = os.path.dirname(self.offline_data_path)
        if offline_dir:
            os.makedirs(offline_dir, exist_ok=True)

        # Validate attention implementation for PyTorch 1.12
        if self.attn_implementation != "eager":
            raise ValueError(
                f"attn_implementation must be 'eager' for PyTorch 1.12 compatibility, "
                f"got '{self.attn_implementation}'"
            )

        # Validate tau (expectile) - must be in [0.5, 1.0]
        if not 0.5 <= self.tau <= 1.0:
            raise ValueError(
                f"tau (expectile) must be in [0.5, 1.0], got {self.tau}"
            )

        # Validate gamma (discount factor) - must be in [0.0, 1.0]
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(
                f"gamma (discount factor) must be in [0.0, 1.0], got {self.gamma}"
            )

        # Validate beta (temperature) - must be non-negative
        if self.beta < 0:
            raise ValueError(
                f"beta (temperature) must be non-negative, got {self.beta}"
            )

        # Validate model dtype
        if self.model_dtype not in ["float32", "float16"]:
            raise ValueError(
                f"model_dtype must be 'float32' or 'float16', got '{self.model_dtype}'"
            )

    @classmethod
    def from_args(cls, args) -> "ILQLConfig":
        """Create config from argparse namespace."""
        config_dict = {}
        for f in cls.__dataclass_fields__:
            if hasattr(args, f):
                config_dict[f] = getattr(args, f)
        return cls(**config_dict)


def get_default_config() -> ILQLConfig:
    """Return default ILQL configuration."""
    return ILQLConfig()


def list_available_checkpoints(
    base_paths: List[str] = None
) -> List[str]:
    """List available SFT checkpoints for selection."""
    if base_paths is None:
        base_paths = [
            "/home/hsshin/allganize/checkpoints/sft",
            "/home/hsshin/allganize/checkpoints/sft_cold_start"
        ]

    checkpoints = []

    for base_path in base_paths:
        if not os.path.exists(base_path):
            continue

        for item in os.listdir(base_path):
            item_path = os.path.join(base_path, item)
            if os.path.isdir(item_path):
                # Check for 'checkpoint-N' format or 'best'/'final' named checkpoints
                if item.startswith("checkpoint-") or item in ["best", "final"]:
                    checkpoints.append(item_path)

    # Sort: named checkpoints (best, final) first, then by checkpoint number
    def sort_key(path):
        name = os.path.basename(path)
        if name == "best":
            return (0, 0)
        elif name == "final":
            return (0, 1)
        elif name.startswith("checkpoint-"):
            try:
                return (1, int(name.split("-")[-1]))
            except ValueError:
                return (2, 0)
        return (2, 0)

    checkpoints.sort(key=sort_key)
    return checkpoints
