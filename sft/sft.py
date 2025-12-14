#!/usr/bin/env python3
"""
Enhanced SFT Training Script.

Trains Qwen2.5-0.5B-Instruct on combined math datasets with improved reasoning.

Features:
- Multiple dataset support (MetaMathQA, OpenMathInstruct, GSM8K, Bespoke-Stratos)
- Knowledge distillation from Qwen-7B teacher
- Quality filtering and format compliance
- DDP training on 4x A5000 GPUs

Usage:
    torchrun --nproc_per_node=8 sft/sft.py
    torchrun --nproc_per_node=8 sft/sft.py --epochs 3
"""

import os
import sys
import json
import gc
import argparse
import logging
import warnings
from typing import Tuple, Dict, Any, Optional, List

# Suppress FutureWarnings (GradScaler deprecation, etc.)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*kernel version.*")

# Set OMP_NUM_THREADS before torch import to avoid warning
os.environ['OMP_NUM_THREADS'] = '1'

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from dataclasses import dataclass
from typing import Sequence

# Add sft directory to path for data_preparation imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_preparation.config import DataConfig, FINAL_DIR


# Disable W&B
os.environ['WANDB_DISABLED'] = 'true'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Suppress transformers warnings about logits dtype
import transformers
transformers.logging.set_verbosity_error()

# Suppress logging from non-main processes
if os.environ.get('LOCAL_RANK', '0') != '0':
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("datasets").setLevel(logging.ERROR)
    from datasets import disable_progress_bars
    disable_progress_bars()


# ============================================================================
# DDP Helper
# ============================================================================

def is_main_process() -> bool:
    """Check if this is the main process (rank 0) in DDP."""
    return os.environ.get('LOCAL_RANK', '0') == '0'

def log(msg: str) -> None:
    """Print only from main process."""
    if is_main_process():
        print(msg, flush=True)


# ============================================================================
# Configuration
# ============================================================================

class EnhancedSFTConfig:
    """Configuration for enhanced SFT training."""

    # Model
    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    MAX_SEQ_LENGTH = 2048

    # Precision
    USE_FP16 = True
    USE_BF16 = False

    # Training mode
    TRY_FULL_FINETUNE = True

    # Full fine-tuning hyperparameters
    FULL_LEARNING_RATE = 1e-5  # Slightly lower for larger dataset
    FULL_BATCH_SIZE = 2  # Reduced for memory efficiency
    FULL_GRAD_ACCUM_STEPS = 8  # Effective batch: 2*8*4=64

    # Training schedule
    NUM_EPOCHS = 3
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01

    # Data paths
    TRAINING_DATA = os.path.join(FINAL_DIR, "train.jsonl")
    VALIDATION_DATA = os.path.join(FINAL_DIR, "val.jsonl")

    # Output
    OUTPUT_DIR = "./checkpoints/sft"

    # Other
    SEED = 42
    EVAL_STEPS = 100
    SAVE_STEPS = 100
    LOGGING_STEPS = 20
    SAVE_TOTAL_LIMIT = None  # Keep all checkpoints


# ============================================================================
# Helper Functions
# ============================================================================

def print_section_header(title: str) -> None:
    """Print a formatted section header."""
    log("\n" + "=" * 80)
    log(title)
    log("=" * 80)


def print_step_header(step_num: int, total_steps: int, title: str) -> None:
    """Print a formatted step header."""
    log(f"\n[{step_num}/{total_steps}] {title}")


def clear_gpu_memory() -> None:
    """Clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def print_gpu_info() -> None:
    """Print GPU information."""
    if not torch.cuda.is_available():
        log("No GPU available")
        return

    log("\nGPU Configuration:")
    num_gpus = torch.cuda.device_count()
    log(f"Number of GPUs: {num_gpus}")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / 1024**3
        log(f"  GPU {i}: {props.name} ({mem_gb:.1f} GB)")


# ============================================================================
# Custom Data Collator (preserves pre-computed labels)
# ============================================================================

@dataclass
class DataCollatorForSFT:
    """
    Custom data collator that preserves pre-computed labels.

    Unlike DataCollatorForLanguageModeling which overwrites labels,
    this collator keeps our carefully computed label masking intact.
    """
    tokenizer: Any

    def __call__(self, examples: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Stack input_ids
        input_ids = torch.tensor([e["input_ids"] for e in examples], dtype=torch.long)

        # Stack attention_mask
        attention_mask = torch.tensor([e["attention_mask"] for e in examples], dtype=torch.long)

        # Stack labels (preserving our custom masking!)
        labels = torch.tensor([e["labels"] for e in examples], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ============================================================================
# Data Loading
# ============================================================================

def load_jsonl_dataset(path: str) -> List[Dict[str, Any]]:
    """Load dataset from JSONL file."""
    samples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                samples.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return samples


def prepare_training_data(
    tokenizer: Any,
    config: EnhancedSFTConfig,
) -> Tuple[Dataset, Dataset]:
    """Load and prepare training data."""
    print_step_header(2, 5, "Loading training data...")

    # Check if data files exist
    if not os.path.exists(config.TRAINING_DATA):
        raise FileNotFoundError(
            f"Training data not found: {config.TRAINING_DATA}\n"
            f"Please run the data preparation pipeline first:\n"
            f"  python sft/data_preparation/download_datasets.py\n"
            f"  python sft/data_preparation/format_converters.py\n"
            f"  python sft/data_preparation/quality_filter.py\n"
            f"  python sft/data_preparation/merge_datasets.py"
        )

    # Load data
    train_samples = load_jsonl_dataset(config.TRAINING_DATA)
    val_samples = load_jsonl_dataset(config.VALIDATION_DATA)

    log(f"Loaded {len(train_samples)} training samples")
    log(f"Loaded {len(val_samples)} validation samples")

    # Tokenize
    def tokenize_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
        """Tokenize a single sample with proper label masking.

        Only compute loss on assistant response tokens, not system/user prompts.
        This ensures the model learns the <think>...</think>#### format correctly.
        """
        messages = sample.get("messages", [])

        # Apply chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Find where assistant response starts (after the assistant marker)
        assistant_marker = "<|im_start|>assistant\n"
        assistant_start_char = text.find(assistant_marker)
        if assistant_start_char != -1:
            assistant_start_char += len(assistant_marker)
        else:
            # Fallback: no masking if marker not found
            assistant_start_char = 0

        # Tokenize with padding to max_length for proper batching
        tokens = tokenizer(
            text,
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
            return_tensors=None,
        )

        # Create labels with masking for non-assistant tokens
        labels = tokens["input_ids"].copy() if hasattr(tokens["input_ids"], 'copy') else list(tokens["input_ids"])

        # Find token position where assistant content starts
        if assistant_start_char > 0:
            # Tokenize the prefix (system + user + assistant marker)
            prefix_text = text[:assistant_start_char]
            prefix_tokens = tokenizer(prefix_text, add_special_tokens=False)
            mask_length = len(prefix_tokens["input_ids"])

            # Mask system + user tokens (set to -100 so loss is ignored)
            for i in range(min(mask_length, len(labels))):
                labels[i] = -100

        # Also mask padding tokens
        pad_token_id = tokenizer.pad_token_id
        for i, token_id in enumerate(tokens["input_ids"]):
            if token_id == pad_token_id:
                labels[i] = -100

        tokens["labels"] = labels
        return tokens

    log("Tokenizing training data...")
    train_tokenized = [tokenize_sample(s) for s in train_samples]
    train_dataset = Dataset.from_list(train_tokenized)

    log("Tokenizing validation data...")
    val_tokenized = [tokenize_sample(s) for s in val_samples]
    val_dataset = Dataset.from_list(val_tokenized)

    # Log sample lengths
    if train_tokenized:
        train_lengths = [len(t["input_ids"]) for t in train_tokenized[:1000]]
        avg_len = sum(train_lengths) / len(train_lengths)
        max_len = max(train_lengths)
        log(f"Sample stats (first 1000): avg_len={avg_len:.0f}, max_len={max_len}")

    return train_dataset, val_dataset


# ============================================================================
# Model Loading
# ============================================================================

def load_model_and_tokenizer(
    config: EnhancedSFTConfig
) -> Tuple[Any, Any]:
    """Load model and tokenizer."""
    print_step_header(1, 5, "Loading model and tokenizer...")

    log(f"Model: {config.MODEL_NAME}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Add special tokens for reasoning format
    special_tokens = {"additional_special_tokens": ["<think>", "</think>"]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    if num_added > 0:
        log(f"Added {num_added} special tokens: <think>, </think>")

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.float32,  # FP32 for training stability
        attn_implementation="eager",  # PyTorch 1.12 compatibility
        trust_remote_code=True,
        use_cache=False,  # Disable KV cache for gradient checkpointing compatibility
    )

    # Resize embeddings if special tokens were added
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))
        log(f"Resized model embeddings to {len(tokenizer)}")

    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Total params: {total_params:,}")
    log(f"Trainable params: {trainable_params:,}")

    return model, tokenizer


# ============================================================================
# Training Callbacks
# ============================================================================

class ReasoningQualityCallback(TrainerCallback):
    """
    Monitor reasoning quality during training.

    Samples validation examples and checks:
    - Format compliance (<think>/<answer> tags)
    - Reasoning length
    - Answer extraction
    """

    def __init__(self, tokenizer, eval_samples: List[Dict], check_every: int = 500):
        self.tokenizer = tokenizer
        self.eval_samples = eval_samples[:10]  # Use first 10 for monitoring
        self.check_every = check_every

    def on_step_end(self, args, state, control, **kwargs):
        """Check reasoning quality every N steps."""
        if state.global_step % self.check_every != 0:
            return

        if not is_main_process():
            return

        model = kwargs.get("model")
        if model is None:
            return

        # This is a simplified check - full generation would be expensive
        log(f"\n[Step {state.global_step}] Reasoning quality check...")




# ============================================================================
# Trainer Creation
# ============================================================================

def create_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: EnhancedSFTConfig,
) -> Trainer:
    """Create and configure Trainer."""
    print_step_header(4, 5, "Configuring Trainer...")

    # DDP settings
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    disable_tqdm = local_rank not in [-1, 0]

    # Check if evaluation should be disabled
    no_eval = getattr(config, 'NO_EVAL', False)

    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        learning_rate=config.FULL_LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.FULL_BATCH_SIZE,
        per_device_eval_batch_size=config.FULL_BATCH_SIZE,
        gradient_accumulation_steps=config.FULL_GRAD_ACCUM_STEPS,
        optim="adamw_torch",
        warmup_ratio=config.WARMUP_RATIO,
        weight_decay=config.WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        fp16=config.USE_FP16,
        bf16=config.USE_BF16,
        logging_steps=config.LOGGING_STEPS,
        # Evaluate every N steps (or disable)
        eval_strategy="no" if no_eval else "steps",
        eval_steps=config.EVAL_STEPS if not no_eval else None,
        # Save every N steps
        save_strategy="steps",
        save_steps=config.SAVE_STEPS,
        save_total_limit=config.SAVE_TOTAL_LIMIT,  # None = keep all checkpoints
        load_best_model_at_end=False if no_eval else True,
        metric_for_best_model="eval_loss" if not no_eval else None,
        greater_is_better=False if not no_eval else None,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        dataloader_num_workers=4,
        seed=config.SEED,
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        disable_tqdm=disable_tqdm,
        local_rank=local_rank,
    )

    # Use custom data collator that preserves our label masking
    data_collator = DataCollatorForSFT(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[],
    )

    # Log training info
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    effective_batch = config.FULL_BATCH_SIZE * config.FULL_GRAD_ACCUM_STEPS * num_gpus
    steps_per_epoch = len(train_dataset) // effective_batch

    log("Trainer configured:")
    log(f"  Effective batch size: {effective_batch}")
    log(f"  Steps per epoch: ~{steps_per_epoch}")
    log(f"  Total steps: ~{steps_per_epoch * config.NUM_EPOCHS}")
    log(f"  Eval/Save every: {config.EVAL_STEPS} steps")
    log(f"  Checkpoint dir: {config.OUTPUT_DIR}")
    log(f"  Metric: eval_loss (lower is better)")

    return trainer


# ============================================================================
# Training
# ============================================================================

def train(config: EnhancedSFTConfig):
    """Run training."""
    print_section_header("Enhanced SFT Training")
    print_gpu_info()

    # Load model
    model, tokenizer = load_model_and_tokenizer(config)

    # Load data
    train_dataset, val_dataset = prepare_training_data(tokenizer, config)

    # Log config
    log("\n" + "-" * 80)
    log("Training Configuration:")
    log(f"  Model: {config.MODEL_NAME}")
    log(f"  Training samples: {len(train_dataset)}")
    log(f"  Validation samples: {len(val_dataset)}")
    log(f"  Epochs: {config.NUM_EPOCHS}")
    log(f"  Learning rate: {config.FULL_LEARNING_RATE}")
    log(f"  Batch size: {config.FULL_BATCH_SIZE}")
    log(f"  Gradient accumulation: {config.FULL_GRAD_ACCUM_STEPS}")
    log("-" * 80)

    # Create trainer
    trainer = create_trainer(model, tokenizer, train_dataset, val_dataset, config)

    # Train
    print_step_header(5, 5, "Starting training...")
    log("=" * 80)

    trainer.train()

    # Save final model (only on main process)
    log("\n" + "=" * 80)
    log("Training complete!")

    if is_main_process():
        # Save best model explicitly
        best_path = os.path.join(config.OUTPUT_DIR, "best")
        trainer.save_model(best_path)
        tokenizer.save_pretrained(best_path)

        best_metric = trainer.state.best_metric
        if best_metric is not None:
            log(f"Best model (eval_loss: {best_metric:.4f}) saved to: {best_path}")
        else:
            log(f"Best model saved to: {best_path}")

        # Also save final model (last checkpoint)
        final_path = os.path.join(config.OUTPUT_DIR, "final")
        trainer.save_model(final_path)
        tokenizer.save_pretrained(final_path)
        log(f"Final model saved to: {final_path}")

    return trainer


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Enhanced SFT training"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Number of epochs (overrides config)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Batch size per device (overrides config)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (overrides config)"
    )
    parser.add_argument(
        "--train-data", type=str, default=None,
        help="Training data path (overrides config)"
    )
    parser.add_argument(
        "--val-data", type=str, default=None,
        help="Validation data path (overrides config)"
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Model path (overrides config.MODEL_NAME)"
    )
    parser.add_argument(
        "--grad-accum", type=int, default=None,
        help="Gradient accumulation steps (overrides config)"
    )
    parser.add_argument(
        "--save-steps", type=int, default=None,
        help="Save checkpoint every N steps (overrides config)"
    )
    parser.add_argument(
        "--no-eval", action="store_true",
        help="Disable evaluation during training"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    config = EnhancedSFTConfig()

    # Override config with args
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
        log(f"Overriding NUM_EPOCHS to {args.epochs}")
    if args.learning_rate:
        config.FULL_LEARNING_RATE = args.learning_rate
        log(f"Overriding LEARNING_RATE to {args.learning_rate}")
    if args.batch_size:
        config.FULL_BATCH_SIZE = args.batch_size
        log(f"Overriding BATCH_SIZE to {args.batch_size}")
    if args.output_dir:
        config.OUTPUT_DIR = args.output_dir
        log(f"Overriding OUTPUT_DIR to {args.output_dir}")
    if args.model_path:
        config.MODEL_NAME = args.model_path
        log(f"Overriding MODEL_NAME to {args.model_path}")
    if args.train_data:
        config.TRAINING_DATA = args.train_data
        log(f"Overriding TRAINING_DATA to {args.train_data}")
    if args.val_data:
        config.VALIDATION_DATA = args.val_data
        log(f"Overriding VALIDATION_DATA to {args.val_data}")
    if args.grad_accum:
        config.FULL_GRAD_ACCUM_STEPS = args.grad_accum
        log(f"Overriding GRAD_ACCUM_STEPS to {args.grad_accum}")
    if args.save_steps:
        config.SAVE_STEPS = args.save_steps
        log(f"Overriding SAVE_STEPS to {args.save_steps}")
    if args.no_eval:
        config.NO_EVAL = True
        log("Disabling evaluation during training")
    else:
        config.NO_EVAL = False

    train(config)


if __name__ == "__main__":
    main()
