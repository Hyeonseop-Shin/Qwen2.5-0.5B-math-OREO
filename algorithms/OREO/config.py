"""
OREO Training Configuration.

Dataclass-based configuration for Offline REasoning Optimization training
on Qwen2.5-0.5B-Instruct with PyTorch 1.12 compatibility.
"""

from dataclasses import dataclass, field
from typing import Optional, List
import os


@dataclass
class OREOConfig:
    """Configuration for OREO training."""

    # =========================================================================
    # Model Paths
    # =========================================================================
    model_path: str = "/home/hsshin/allganize/checkpoints/sft/best"
    tokenizer_path: Optional[str] = None  # If None, uses model_path

    # Attention implementation for PyTorch 1.12 compatibility
    # Must be "eager" since PyTorch 1.12 lacks SDPA support
    attn_implementation: str = "eager"

    # =========================================================================
    # Generation Phase (Phase 1) - Trajectory Collection
    # =========================================================================
    num_trajectories: int = 16          # Trajectories per problem
    gen_temperature: float = 1.0        # High temp for exploration
    gen_top_p: float = 0.95
    gen_top_k: int = 50
    gen_max_new_tokens: int = 1024
    gen_batch_size: int = 1             # Per GPU (generation is memory-heavy)
    gen_do_sample: bool = True

    # =========================================================================
    # Training Phase (Phase 2) - OREO Hyperparameters
    # =========================================================================
    beta: float = 0.5                   # Temperature for Soft Bellman (higher = more conservative)
    learning_rate: float = 5e-6         # Lower LR to prevent mode collapse
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # KL divergence penalty to prevent drift from reference model
    kl_coef: float = 0.1                # KL penalty coefficient
    entropy_coef: float = 0.01          # Entropy bonus to prevent mode collapse

    num_epochs: int = 1                 # Fewer epochs to prevent overfitting
    per_device_batch_size: int = 8
    gradient_accumulation_steps: int = 8  # Global batch ~256 with 4 GPUs

    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"

    # =========================================================================
    # Value Estimation Method
    # =========================================================================
    # "value_head" (default): Separate Linear layer for V(s) prediction
    # "log_prob": MSE(beta * sum(log_probs), reward)
    value_method: str = "value_head"
    value_head_lr: float = 5e-5         # Separate LR for value head (if used)
    policy_loss_weight: float = 0.1     # Weight for policy loss (reduced to prevent instability)
    max_policy_loss: float = 10.0       # Clip policy loss to prevent explosion

    # =========================================================================
    # Sequence Length
    # =========================================================================
    max_seq_length: int = 1280          # Max total sequence (prompt + completion)
    max_prompt_length: int = 256        # Max prompt length

    # =========================================================================
    # Precision
    # =========================================================================
    model_dtype: str = "float32"        # "float32" or "float16"
    mixed_precision: str = "no"         # "no", "fp16" - start with no, use fp16 if OOM

    # =========================================================================
    # Memory Optimization
    # =========================================================================
    gradient_checkpointing: bool = True

    # =========================================================================
    # Dataset
    # =========================================================================
    dataset_name: str = "openai/gsm8k"
    dataset_split: str = "train"
    max_samples: Optional[int] = None   # None = use full dataset (~7.5k)

    # =========================================================================
    # Paths
    # =========================================================================
    offline_data_path: str = "/home/hsshin/allganize/generate_trajectories/offline_dataset.jsonl"
    output_dir: str = "/home/hsshin/allganize/checkpoints/oreo"
    logging_dir: str = "/home/hsshin/allganize/logs/oreo_logs"

    # =========================================================================
    # Logging and Checkpointing
    # =========================================================================
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3

    # =========================================================================
    # Reproducibility
    # =========================================================================
    seed: int = 42

    # =========================================================================
    # Evaluation
    # =========================================================================
    eval_samples: int = 100
    eval_during_training: bool = False

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path

        # Ensure output directories exist
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.logging_dir, exist_ok=True)

        # Validate attention implementation
        if self.attn_implementation != "eager":
            raise ValueError(
                f"attn_implementation must be 'eager' for PyTorch 1.12 compatibility, "
                f"got '{self.attn_implementation}'"
            )

        # Validate value method
        if self.value_method not in ["value_head", "log_prob"]:
            raise ValueError(
                f"value_method must be 'value_head' or 'log_prob', "
                f"got '{self.value_method}'"
            )

        # Validate model dtype
        if self.model_dtype not in ["float32", "float16"]:
            raise ValueError(
                f"model_dtype must be 'float32' or 'float16', "
                f"got '{self.model_dtype}'"
            )

    @classmethod
    def from_args(cls, args) -> "OREOConfig":
        """Create config from argparse namespace."""
        config_dict = {}
        for f in cls.__dataclass_fields__:
            if hasattr(args, f):
                config_dict[f] = getattr(args, f)
        return cls(**config_dict)


def get_default_config() -> OREOConfig:
    """Return default OREO configuration."""
    return OREOConfig()


def list_available_checkpoints(
    base_paths: List[str] = None
) -> List[str]:
    """
    List available SFT checkpoints for selection.

    Searches multiple directories for checkpoints.
    """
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
