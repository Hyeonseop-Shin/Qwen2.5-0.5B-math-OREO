#!/usr/bin/env python3
"""
OREO Phase 2: Training Script.

Main entry point for OREO (Offline REasoning Optimization) training
on pre-generated offline trajectories.

Usage:
    # Single GPU (for testing)
    python train_oreo.py

    # Multi-GPU with accelerate
    accelerate launch --num_processes=4 train_oreo.py

    # Custom settings
    python train_oreo.py --offline_data_path /path/to/data.jsonl --beta 0.1
"""

import os
import sys
import math
import argparse
import logging
import warnings
from contextlib import nullcontext
from typing import Dict, List, Tuple

# Suppress distributed warnings
warnings.filterwarnings("ignore", message=".*No device id is provided.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed")

import gc
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, logging as transformers_logging
from accelerate import Accelerator

# Suppress transformers warnings
transformers_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*logits.*model output.*")
from accelerate.utils import set_seed
from tqdm import tqdm

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from algorithms.OREO.config import OREOConfig, list_available_checkpoints
from algorithms.OREO.oreo_model import QwenWithValueHead, create_oreo_model
from algorithms.OREO.oreo_trainer import OREOTrainer
from algorithms.OREO.data_loader import (
    create_oreo_dataloader,
    create_eval_dataloader,
    get_trajectory_stats
)
from algorithms.OREO.reward_functions import correctness_reward

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="OREO Training")

    # Model paths
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to model checkpoint. If not specified, uses latest SFT checkpoint."
    )

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)

    # OREO hyperparameters
    parser.add_argument("--beta", type=float, default=0.5,
                        help="Temperature for Soft Bellman")
    parser.add_argument("--value_method", type=str, default="value_head",
                        choices=["value_head", "log_prob"])
    parser.add_argument("--value_head_lr", type=float, default=5e-5,
                        help="Learning rate for value head")
    parser.add_argument("--policy_loss_weight", type=float, default=0.1,
                        help="Weight for policy loss (reduced to prevent instability)")
    parser.add_argument("--kl_coef", type=float, default=0.1,
                        help="KL divergence penalty coefficient")

    # Data
    parser.add_argument(
        "--offline_data_path", type=str,
        default="/home/hsshin/allganize/generate_trajectories/offline_dataset.jsonl"
    )

    # Output
    parser.add_argument(
        "--output_dir", type=str,
        default="/home/hsshin/allganize/checkpoints/oreo"
    )

    # Precision
    parser.add_argument("--model_dtype", type=str, default="float32",
                        choices=["float32", "float16"])
    parser.add_argument("--mixed_precision", type=str, default="no",
                        choices=["no", "fp16"])

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=2000,
                        help="Save checkpoint every N micro-batches (before grad accum)")
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)

    return parser.parse_args()


# =============================================================================
# Model and Tokenizer Loading
# =============================================================================

def get_latest_checkpoint() -> str:
    """Get the latest SFT checkpoint path."""
    checkpoints = list_available_checkpoints()
    if not checkpoints:
        raise ValueError(
            "No SFT checkpoints found in /home/hsshin/allganize/checkpoints/sft_cold_start/"
        )
    return checkpoints[-1]


def load_tokenizer(path: str):
    """Load and configure tokenizer with special tokens for reasoning format."""
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Add <think> and </think> tokens if not already present
    special_tokens = []
    if "<think>" not in tokenizer.get_vocab():
        special_tokens.append("<think>")
    if "</think>" not in tokenizer.get_vocab():
        special_tokens.append("</think>")

    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
        logger.info(f"Added special tokens to tokenizer: {special_tokens}")

    return tokenizer


def load_model(config: OREOConfig, accelerator: Accelerator) -> QwenWithValueHead:
    """Load the OREO model with value head."""
    if accelerator.is_main_process:
        logger.info(f"Loading model from {config.model_path}")

    return create_oreo_model(
        model_path=config.model_path,
        use_value_head=(config.value_method == "value_head"),
        torch_dtype=getattr(torch, config.model_dtype),
        attn_implementation=config.attn_implementation,
        gradient_checkpointing=config.gradient_checkpointing
    )


def load_reference_model(config: OREOConfig, accelerator: Accelerator):
    """Load frozen reference model for KL penalty."""
    kl_coef = getattr(config, 'kl_coef', 0.0)
    if kl_coef <= 0:
        return None

    if accelerator.is_main_process:
        logger.info(f"Loading reference model from {config.model_path} for KL penalty")

    from transformers import AutoModelForCausalLM

    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        torch_dtype=getattr(torch, config.model_dtype),
        attn_implementation=config.attn_implementation,
        trust_remote_code=True
    )

    # Freeze and set to eval mode
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    return ref_model


# =============================================================================
# Learning Rate Scheduler
# =============================================================================

def create_lr_scheduler(
    optimizer: AdamW,
    total_steps: int,
    warmup_steps: int
) -> LambdaLR:
    """Create learning rate scheduler with warmup and cosine decay."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# =============================================================================
# Evaluation
# =============================================================================

def convert_prompt_ids_to_tensor(
    prompt_ids: List[int],
    device: torch.device
) -> torch.Tensor:
    """Convert prompt IDs to tensor on the correct device."""
    if isinstance(prompt_ids, list):
        return torch.tensor([prompt_ids], device=device)
    return prompt_ids.unsqueeze(0).to(device)


def generate_completion(
    model: QwenWithValueHead,
    input_ids: torch.Tensor,
    tokenizer,
    max_new_tokens: int
) -> str:
    """Generate completion from input IDs."""
    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    prompt_len = input_ids.size(1)
    completion_ids = outputs[0, prompt_len:].tolist()
    # Keep <think> and </think> tokens, only skip other special tokens like <|im_end|>
    text = tokenizer.decode(completion_ids, skip_special_tokens=False)
    # Remove only the end-of-sequence tokens
    for token in ['<|im_end|>', '<|endoftext|>']:
        text = text.replace(token, '')
    return text.strip()


@torch.no_grad()
def evaluate_single_sample(
    model: QwenWithValueHead,
    prompt_ids: List[int],
    ground_truth: str,
    tokenizer,
    device: torch.device,
    max_new_tokens: int
) -> bool:
    """Evaluate a single sample and return whether it's correct."""
    input_ids = convert_prompt_ids_to_tensor(prompt_ids, device)
    completion = generate_completion(model, input_ids, tokenizer, max_new_tokens)
    return correctness_reward(completion, ground_truth) > 0.5


@torch.no_grad()
def evaluate(
    trainer: OREOTrainer,
    eval_dataloader: DataLoader,
    accelerator: Accelerator,
    max_samples: int = 100
) -> Dict[str, float]:
    """
    Evaluate model on GSM8K test set.

    Note: Evaluation runs only on main process since eval_dataloader is not
    distributed. Results are directly returned without gathering.
    """
    trainer.model.eval()
    correct = 0
    total = 0

    # Only run evaluation on main process
    if not accelerator.is_main_process:
        trainer.model.train()
        return {"accuracy": 0.0, "correct": 0, "total": 0}

    unwrapped_model = trainer._get_unwrapped_model()

    progress = tqdm(
        eval_dataloader,
        desc="Evaluating",
        disable=False  # Main process always shows progress
    )

    for batch in progress:
        if total >= max_samples:
            break

        for prompt_ids, ground_truth in zip(batch["prompt_ids"], batch["ground_truths"]):
            is_correct = evaluate_single_sample(
                unwrapped_model,
                prompt_ids,
                ground_truth,
                trainer.tokenizer,
                accelerator.device,
                trainer.config.gen_max_new_tokens
            )
            if is_correct:
                correct += 1
            total += 1

    trainer.model.train()

    # No need to gather - evaluation only runs on main process
    accuracy = correct / total if total > 0 else 0.0
    return {"accuracy": accuracy, "correct": int(correct), "total": int(total)}


# =============================================================================
# Logging
# =============================================================================

def log_config(config: OREOConfig, accelerator: Accelerator, data_stats: Dict):
    """Log training configuration."""
    if not accelerator.is_main_process:
        return

    effective_batch = (
        config.per_device_batch_size *
        accelerator.num_processes *
        config.gradient_accumulation_steps
    )

    logger.info("=" * 60)
    logger.info("OREO Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Number of GPUs: {accelerator.num_processes}")
    logger.info(f"Model: {config.model_path}")
    logger.info(f"Value method: {config.value_method}")
    logger.info(f"Beta (temperature): {config.beta}")
    logger.info(f"Learning rate: {config.learning_rate}")
    logger.info(f"Batch size per device: {config.per_device_batch_size}")
    logger.info(f"Gradient accumulation: {config.gradient_accumulation_steps}")
    logger.info(f"Effective batch size: {effective_batch}")
    logger.info(f"Number of epochs: {config.num_epochs}")
    logger.info(f"Model dtype: {config.model_dtype}")
    logger.info(f"Offline data: {config.offline_data_path}")
    logger.info(f"  - Total trajectories: {data_stats['total']}")
    logger.info(f"  - Accuracy: {data_stats['accuracy']*100:.1f}%")
    logger.info(f"Output directory: {config.output_dir}")
    logger.info("=" * 60)


def log_training_step(
    metrics: Dict[str, float],
    scheduler: LambdaLR,
    global_step: int,
    accelerator: Accelerator,
    progress_bar
):
    """Log metrics for a training step."""
    if not accelerator.is_main_process:
        return

    log_metrics = {
        "train/loss": metrics["loss"],
        "train/value_loss": metrics["value_loss"],
        "train/policy_loss": metrics.get("policy_loss", 0.0),
        "train/mean_reward": metrics["mean_reward"],
        "train/mean_value": metrics["mean_value"],
        "train/accuracy": metrics["accuracy"],
        "train/learning_rate": scheduler.get_last_lr()[0],
    }

    accelerator.log(log_metrics, step=global_step)
    progress_bar.set_postfix({
        "loss": f"{metrics['loss']:.4f}",
        "v_loss": f"{metrics['value_loss']:.4f}",
        "acc": f"{metrics['accuracy']:.2f}"
    })


# =============================================================================
# Training Step
# =============================================================================

def run_micro_batch(
    trainer: OREOTrainer,
    batch: Dict[str, torch.Tensor],
    accelerator: Accelerator,
    grad_accum_steps: int
) -> Tuple[Dict[str, float], torch.Tensor]:
    """Execute a single micro-batch forward/backward pass."""
    output, metrics = trainer.training_step(batch)

    # Scale loss by gradient accumulation steps
    scaled_loss = output.loss / grad_accum_steps
    accelerator.backward(scaled_loss)

    return metrics, output.loss


def handle_evaluation(
    trainer: OREOTrainer,
    eval_dataloader: DataLoader,
    accelerator: Accelerator,
    config: OREOConfig,
    global_step: int,
    best_accuracy: float
) -> float:
    """Run evaluation and save best checkpoint if improved."""
    eval_metrics = evaluate(
        trainer, eval_dataloader, accelerator,
        max_samples=config.eval_samples
    )

    if accelerator.is_main_process:
        logger.info(f"Step {global_step}: Accuracy = {eval_metrics['accuracy']:.4f}")
        accelerator.log({"eval/accuracy": eval_metrics['accuracy']}, step=global_step)

        if eval_metrics['accuracy'] > best_accuracy:
            best_accuracy = eval_metrics['accuracy']
            trainer.save_checkpoint(config.output_dir, "best")

    return best_accuracy


# =============================================================================
# Epoch Training
# =============================================================================

def train_epoch(
    trainer: OREOTrainer,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    accelerator: Accelerator,
    config: OREOConfig,
    epoch: int,
    global_step: int,
    best_accuracy: float,
    steps_per_epoch: int
) -> Tuple[int, float]:
    """Train for one epoch."""
    if accelerator.is_main_process:
        logger.info(f"Epoch {epoch + 1}/{config.num_epochs}")

    progress_bar = tqdm(
        train_dataloader,
        desc=f"Epoch {epoch + 1}",
        disable=not accelerator.is_main_process
    )

    epoch_step = 0
    micro_step = 0
    grad_accum_steps = config.gradient_accumulation_steps

    for batch in progress_bar:
        micro_step += 1
        is_accumulating = (micro_step % grad_accum_steps != 0)

        # Use no_sync for intermediate accumulation steps (skip gradient sync)
        context = trainer.model.no_sync if is_accumulating and hasattr(trainer.model, 'no_sync') else nullcontext
        with context():
            # Forward and backward pass (gradients accumulate)
            metrics, loss = run_micro_batch(
                trainer, batch, accelerator, grad_accum_steps
            )

        # Only update weights after accumulation is complete
        if not is_accumulating:
            # Gradient clipping
            if config.max_grad_norm > 0:
                accelerator.clip_grad_norm_(
                    trainer.model.parameters(),
                    config.max_grad_norm
                )

            # Optimizer step
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            global_step += 1
            epoch_step += 1
            is_epoch_end = (epoch_step >= steps_per_epoch)

            # Aggressive memory cleanup to prevent OOM
            if global_step % 10 == 0:
                gc.collect()
                torch.cuda.empty_cache()

            # Logging
            if global_step % config.logging_steps == 0:
                log_training_step(metrics, scheduler, global_step, accelerator, progress_bar)

            # Evaluation (skip at epoch boundaries)
            if config.eval_during_training and global_step % config.eval_steps == 0 and not is_epoch_end:
                best_accuracy = handle_evaluation(
                    trainer, eval_dataloader, accelerator, config,
                    global_step, best_accuracy
                )

            # Save checkpoint (save_steps is in micro-batch count, not optimizer steps)
            # Naming convention: e{epoch}b{micro-batch}
            if micro_step % config.save_steps == 0:
                # Clean memory before save
                gc.collect()
                torch.cuda.empty_cache()
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    logger.info(f"Saving checkpoint at micro_step {micro_step} (optimizer step {global_step})...")
                    trainer.save_checkpoint(config.output_dir, f"e{epoch + 1}b{micro_step}")
                accelerator.wait_for_everyone()

            # Save checkpoint at epoch end
            if is_epoch_end:
                gc.collect()
                torch.cuda.empty_cache()
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    logger.info(f"Saving checkpoint at epoch {epoch + 1} end...")
                    trainer.save_checkpoint(config.output_dir, f"e{epoch + 1}b{micro_step}")
                accelerator.wait_for_everyone()

    return global_step, best_accuracy


# =============================================================================
# Main Training Function
# =============================================================================

def create_dataloaders(
    tokenizer,
    config: OREOConfig
) -> Tuple[DataLoader, DataLoader]:
    """Create training and evaluation dataloaders."""
    train_dataloader = create_oreo_dataloader(
        tokenizer=tokenizer,
        offline_data_path=config.offline_data_path,
        batch_size=config.per_device_batch_size,
        max_length=config.max_seq_length,
        shuffle=True
    )

    eval_dataloader = create_eval_dataloader(
        tokenizer=tokenizer,
        max_samples=config.eval_samples,
        max_prompt_length=config.max_prompt_length,
        seed=config.seed
    )

    return train_dataloader, eval_dataloader


def create_optimizer_and_scheduler(
    model: QwenWithValueHead,
    train_dataloader: DataLoader,
    config: OREOConfig
) -> Tuple[AdamW, LambdaLR]:
    """Create optimizer and learning rate scheduler."""
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    num_update_steps = len(train_dataloader) // config.gradient_accumulation_steps
    total_steps = num_update_steps * config.num_epochs
    warmup_steps = int(config.warmup_ratio * total_steps)

    scheduler = create_lr_scheduler(optimizer, total_steps, warmup_steps)

    return optimizer, scheduler


def train(config: OREOConfig):
    """Main training function."""
    # Initialize accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        mixed_precision=config.mixed_precision,
        log_with="tensorboard",
        project_dir=config.logging_dir
    )

    set_seed(config.seed)

    # Validate offline data exists
    if not os.path.exists(config.offline_data_path):
        raise FileNotFoundError(
            f"Offline data not found at {config.offline_data_path}. "
            f"Please run generate_trajectories.py first."
        )

    # Get data statistics and log config
    data_stats = get_trajectory_stats(config.offline_data_path)
    log_config(config, accelerator, data_stats)

    # Load components
    tokenizer = load_tokenizer(config.tokenizer_path)
    model = load_model(config, accelerator)
    reference_model = load_reference_model(config, accelerator)

    # Resize model embeddings if tokenizer has new tokens
    if len(tokenizer) > model.model.config.vocab_size:
        if accelerator.is_main_process:
            logger.info(f"Resizing model embeddings from {model.model.config.vocab_size} to {len(tokenizer)}")
        model.model.resize_token_embeddings(len(tokenizer))
        if reference_model is not None:
            reference_model.resize_token_embeddings(len(tokenizer))

    train_dataloader, eval_dataloader = create_dataloaders(tokenizer, config)
    optimizer, scheduler = create_optimizer_and_scheduler(model, train_dataloader, config)

    # Prepare with accelerator (eval_dataloader excluded for sequential evaluation)
    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, scheduler
    )

    # Move reference model to same device (not prepared, stays frozen)
    if reference_model is not None:
        device = accelerator.device
        reference_model = reference_model.to(device)
        if accelerator.is_main_process:
            logger.info(f"Reference model moved to {device}")

    # Initialize tracker
    if accelerator.is_main_process:
        accelerator.init_trackers("oreo_training", config=vars(config))

    # Create trainer
    trainer = OREOTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        accelerator=accelerator,
        reference_model=reference_model
    )

    # Training loop
    if accelerator.is_main_process:
        logger.info("Starting OREO training...")
    global_step = 0
    best_accuracy = 0.0
    steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps

    for epoch in range(config.num_epochs):
        global_step, best_accuracy = train_epoch(
            trainer, train_dataloader, eval_dataloader,
            optimizer, scheduler, accelerator, config,
            epoch, global_step, best_accuracy, steps_per_epoch
        )

    if accelerator.is_main_process:
        logger.info(f"Best accuracy: {best_accuracy:.4f}")
        trainer.save_checkpoint(config.output_dir, "final")
        accelerator.end_training()
        logger.info("Training completed!")


# =============================================================================
# Config Creation
# =============================================================================

def create_config_from_args(args: argparse.Namespace) -> OREOConfig:
    """Create OREOConfig from command line arguments."""
    config = OREOConfig()

    # Set model path
    if args.model_path:
        config.model_path = args.model_path
        config.tokenizer_path = args.model_path
    else:
        config.model_path = get_latest_checkpoint()
        config.tokenizer_path = config.model_path

    # Override parameters from args
    config.learning_rate = args.learning_rate
    config.num_epochs = args.num_epochs
    config.per_device_batch_size = args.per_device_batch_size
    config.gradient_accumulation_steps = args.gradient_accumulation_steps
    config.beta = args.beta
    config.value_method = args.value_method
    config.value_head_lr = args.value_head_lr
    config.policy_loss_weight = args.policy_loss_weight
    config.kl_coef = args.kl_coef
    config.offline_data_path = args.offline_data_path
    config.output_dir = args.output_dir
    config.model_dtype = args.model_dtype
    config.mixed_precision = args.mixed_precision
    config.seed = args.seed
    config.logging_steps = args.logging_steps
    config.save_steps = args.save_steps
    config.eval_steps = args.eval_steps
    config.gradient_checkpointing = args.gradient_checkpointing

    return config


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    """Main entry point."""
    args = parse_args()
    config = create_config_from_args(args)
    train(config)


if __name__ == "__main__":
    main()
