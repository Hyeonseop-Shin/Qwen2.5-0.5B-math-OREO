#!/usr/bin/env python3
"""
ILQL Phase 2: Training Script.

Main entry point for ILQL (Implicit Language Q-Learning) training
on pre-generated offline trajectories.

Usage:
    # Single GPU (for testing)
    python train_ilql.py

    # Multi-GPU with accelerate
    accelerate launch --num_processes=4 train_ilql.py

    # Custom settings
    python train_ilql.py --offline_data_path /path/to/data.jsonl --tau 0.7 --beta 1.0
"""

import os
import sys
import gc
import copy
import math
import argparse
import logging
import warnings
from typing import Dict, List, Tuple

# Suppress transformers warnings
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
warnings.filterwarnings("ignore", message=".*logits.*model output will have the same type.*")
warnings.filterwarnings("ignore", message=".*do_sample.*is set to.*")

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm import tqdm

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from algorithms.ILQL.config import ILQLConfig, list_available_checkpoints
from algorithms.ILQL.ilql_model import QwenWithQVHeads, create_ilql_model, create_target_model
from algorithms.ILQL.ilql_trainer import ILQLTrainer
from algorithms.ILQL.data_loader import (
    create_ilql_dataloader,
    create_eval_dataloader,
    get_trajectory_stats
)
from algorithms.ILQL.reward_functions import correctness_reward

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="ILQL Training")

    # Model paths
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to model checkpoint. If not specified, uses latest SFT checkpoint."
    )

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--q_head_lr", type=float, default=5e-5)
    parser.add_argument("--v_head_lr", type=float, default=5e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)

    # ILQL hyperparameters
    parser.add_argument("--tau", type=float, default=0.7,
                        help="Expectile for V-function (0.5-1.0)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="Temperature for advantage-weighted BC")
    parser.add_argument("--target_update_rate", type=float, default=0.005,
                        help="Polyak averaging rate for target network")

    # Double Q-learning
    parser.add_argument("--two_qs", action="store_true", default=True,
                        help="Use double Q-learning")
    parser.add_argument("--no_two_qs", action="store_false", dest="two_qs",
                        help="Disable double Q-learning")

    # CQL
    parser.add_argument("--use_cql", action="store_true", default=True,
                        help="Use CQL regularization")
    parser.add_argument("--no_cql", action="store_false", dest="use_cql",
                        help="Disable CQL regularization")
    parser.add_argument("--cql_alpha", type=float, default=0.005,
                        help="CQL regularization coefficient")

    # KL divergence penalty (prevents distribution collapse)
    parser.add_argument("--use_kl_penalty", action="store_true", default=True,
                        help="Use KL divergence penalty against reference model")
    parser.add_argument("--no_kl_penalty", action="store_false", dest="use_kl_penalty",
                        help="Disable KL penalty")
    parser.add_argument("--kl_coef", type=float, default=0.1,
                        help="KL penalty coefficient (higher = closer to reference)")

    # Loss weights
    parser.add_argument("--q_loss_weight", type=float, default=1.0)
    parser.add_argument("--v_loss_weight", type=float, default=1.0)
    parser.add_argument("--policy_loss_weight", type=float, default=1.0)
    parser.add_argument("--cql_loss_weight", type=float, default=1.0)

    # Data
    parser.add_argument(
        "--offline_data_path", type=str,
        default="/home/hsshin/allganize/rl/ILQL/offline_dataset.jsonl"
    )

    # Output
    parser.add_argument(
        "--output_dir", type=str,
        default="/home/hsshin/allganize/checkpoints/ilql"
    )

    # Precision
    parser.add_argument("--model_dtype", type=str, default="float32",
                        choices=["float32", "float16"])
    parser.add_argument("--mixed_precision", type=str, default="no",
                        choices=["no", "fp16"])

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--no_eval", action="store_true", help="Disable evaluation during training")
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
            "No SFT checkpoints found in /home/hsshin/allganize/checkpoints/sft/"
        )
    # Return first checkpoint (best is sorted first)
    return checkpoints[0]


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


def load_model(config: ILQLConfig, accelerator: Accelerator) -> QwenWithQVHeads:
    """Load the ILQL model with Q and V heads."""
    if accelerator.is_main_process:
        logger.info(f"Loading model from {config.model_path}")

    return create_ilql_model(
        model_path=config.model_path,
        two_qs=config.two_qs,
        torch_dtype=getattr(torch, config.model_dtype),
        attn_implementation=config.attn_implementation,
        gradient_checkpointing=config.gradient_checkpointing
    )


def load_target_model(config: ILQLConfig, accelerator: Accelerator) -> QwenWithQVHeads:
    """Load frozen target model for stable Q-targets.

    Uses float16 to save memory since this model is frozen (no gradients).
    """
    if accelerator.is_main_process:
        logger.info("Loading target model for stable Q-targets (float16 to save memory)...")

    # Use float16 for frozen models to save ~50% memory
    return create_target_model(
        model_path=config.model_path,
        two_qs=config.two_qs,
        torch_dtype=torch.float16,  # Always float16 for frozen target
        attn_implementation=config.attn_implementation
    )


def load_reference_model(config: ILQLConfig, accelerator: Accelerator):
    """Load frozen reference model for KL divergence penalty.

    This is the original SFT model used to prevent distribution collapse.
    We only need the base model (no Q/V heads) for computing log_probs.

    Uses float16 to save memory since this model is frozen (no gradients).
    """
    if not config.use_kl_penalty:
        return None

    if accelerator.is_main_process:
        logger.info("Loading reference model for KL penalty (float16 to save memory)...")

    from transformers import AutoModelForCausalLM

    # Use float16 for frozen models to save ~50% memory
    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        torch_dtype=torch.float16,  # Always float16 for frozen reference
        attn_implementation=config.attn_implementation,
        trust_remote_code=True
    )

    # Freeze all parameters
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()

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
    model: QwenWithQVHeads,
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
    return tokenizer.decode(completion_ids, skip_special_tokens=True)


@torch.no_grad()
def evaluate_single_sample(
    model: QwenWithQVHeads,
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
    trainer: ILQLTrainer,
    eval_dataloader: DataLoader,
    accelerator: Accelerator,
    max_samples: int = 100
) -> Dict[str, float]:
    """Evaluate model on GSM8K test set."""
    trainer.model.eval()
    correct = 0
    total = 0

    unwrapped_model = trainer._get_unwrapped_model()

    progress = tqdm(
        eval_dataloader,
        desc="Evaluating",
        disable=not accelerator.is_main_process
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
                1024  # max_new_tokens
            )
            if is_correct:
                correct += 1
            total += 1

    trainer.model.train()

    # Gather results across processes
    correct_tensor = torch.tensor([correct], device=accelerator.device)
    total_tensor = torch.tensor([total], device=accelerator.device)

    correct = accelerator.gather(correct_tensor).sum().item()
    total = accelerator.gather(total_tensor).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    return {"accuracy": accuracy, "correct": int(correct), "total": int(total)}


# =============================================================================
# Logging
# =============================================================================

def log_config(config: ILQLConfig, accelerator: Accelerator, data_stats: Dict):
    """Log training configuration."""
    if not accelerator.is_main_process:
        return

    effective_batch = (
        config.per_device_batch_size *
        accelerator.num_processes *
        config.gradient_accumulation_steps
    )

    logger.info("=" * 60)
    logger.info("ILQL Training Configuration")
    logger.info("=" * 60)
    logger.info(f"Number of GPUs: {accelerator.num_processes}")
    logger.info(f"Model: {config.model_path}")
    logger.info(f"Tau (expectile): {config.tau}")
    logger.info(f"Gamma (discount): {config.gamma}")
    logger.info(f"Beta (policy temp): {config.beta}")
    logger.info(f"Two Q-heads: {config.two_qs}")
    logger.info(f"Use CQL: {config.use_cql}")
    logger.info(f"CQL alpha: {config.cql_alpha}")
    logger.info(f"Learning rate (base): {config.learning_rate}")
    logger.info(f"Learning rate (Q-head): {config.q_head_lr}")
    logger.info(f"Learning rate (V-head): {config.v_head_lr}")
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
        "train/q_loss": metrics["q_loss"],
        "train/v_loss": metrics["v_loss"],
        "train/policy_loss": metrics["policy_loss"],
        "train/cql_loss": metrics["cql_loss"],
        "train/kl_loss": metrics.get("kl_loss", 0.0),
        "train/mean_reward": metrics["mean_reward"],
        "train/mean_q": metrics["mean_q"],
        "train/mean_v": metrics["mean_v"],
        "train/mean_advantage": metrics["mean_advantage"],
        "train/learning_rate": scheduler.get_last_lr()[0],
    }

    accelerator.log(log_metrics, step=global_step)
    progress_bar.set_postfix({
        "loss": f"{metrics['loss']:.4f}",
        "kl": f"{metrics.get('kl_loss', 0.0):.3f}",
        "q": f"{metrics['mean_q']:.3f}",
        "adv": f"{metrics['mean_advantage']:.3f}"
    })


# =============================================================================
# Training Step
# =============================================================================

def run_training_step(
    trainer: ILQLTrainer,
    batch: Dict[str, torch.Tensor],
    optimizer: AdamW,
    scheduler: LambdaLR,
    accelerator: Accelerator,
    config: ILQLConfig
) -> Dict[str, float]:
    """Execute a single training step."""
    output, metrics = trainer.training_step(batch)

    accelerator.backward(output.loss)

    if config.max_grad_norm > 0:
        accelerator.clip_grad_norm_(
            trainer.model.parameters(),
            config.max_grad_norm
        )

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    # Update target network (Polyak averaging)
    trainer.update_target_network()

    # Clear intermediate tensors to free memory
    del output

    return metrics


def handle_evaluation(
    trainer: ILQLTrainer,
    eval_dataloader: DataLoader,
    accelerator: Accelerator,
    config: ILQLConfig,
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
    trainer: ILQLTrainer,
    train_dataloader: DataLoader,
    eval_dataloader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    accelerator: Accelerator,
    config: ILQLConfig,
    epoch: int,
    global_step: int,
    best_accuracy: float
) -> Tuple[int, float]:
    """Train for one epoch."""
    if accelerator.is_main_process:
        logger.info(f"Epoch {epoch + 1}/{config.num_epochs}")

    progress_bar = tqdm(
        train_dataloader,
        desc=f"Epoch {epoch + 1}",
        disable=not accelerator.is_main_process
    )

    # Track micro batch count within epoch for saving
    step_in_epoch = 0
    save_interval = 300  # Save checkpoint every N micro batches
    last_saved_at = 0

    for batch in progress_bar:
        with accelerator.accumulate(trainer.model):
            metrics = run_training_step(
                trainer, batch, optimizer, scheduler, accelerator, config
            )

        global_step += 1
        step_in_epoch += 1

        # Periodic memory cleanup every 100 steps
        if step_in_epoch % 100 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        # Logging
        if global_step % config.logging_steps == 0:
            log_training_step(metrics, scheduler, global_step, accelerator, progress_bar)

        # Evaluation
        if config.eval_during_training and global_step % config.eval_steps == 0:
            best_accuracy = handle_evaluation(
                trainer, eval_dataloader, accelerator, config,
                global_step, best_accuracy
            )

        # Save checkpoint every save_interval micro batches
        if step_in_epoch >= last_saved_at + save_interval:
            if accelerator.is_main_process:
                trainer.save_checkpoint(config.output_dir, f"e{epoch+1}b{step_in_epoch}")
                logger.info(f"Saved checkpoint: e{epoch+1}b{step_in_epoch}")
            last_saved_at = step_in_epoch

    # Save at end of epoch
    if accelerator.is_main_process:
        trainer.save_checkpoint(config.output_dir, f"e{epoch+1}b{step_in_epoch}")
        logger.info(f"Saved checkpoint: e{epoch+1}b{step_in_epoch}")

    return global_step, best_accuracy


# =============================================================================
# Main Training Function
# =============================================================================

def create_dataloaders(
    tokenizer,
    config: ILQLConfig
) -> Tuple[DataLoader, DataLoader]:
    """Create training and evaluation dataloaders."""
    train_dataloader = create_ilql_dataloader(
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
    model: QwenWithQVHeads,
    train_dataloader: DataLoader,
    config: ILQLConfig
) -> Tuple[AdamW, LambdaLR]:
    """Create optimizer and learning rate scheduler with separate LRs for heads."""
    # Get parameter groups with different learning rates
    param_groups = model.get_parameter_groups(
        base_lr=config.learning_rate,
        q_head_lr=config.q_head_lr,
        v_head_lr=config.v_head_lr,
        weight_decay=config.weight_decay
    )

    optimizer = AdamW(param_groups)

    num_update_steps = len(train_dataloader) // config.gradient_accumulation_steps
    total_steps = num_update_steps * config.num_epochs
    warmup_steps = int(config.warmup_ratio * total_steps)

    scheduler = create_lr_scheduler(optimizer, total_steps, warmup_steps)

    return optimizer, scheduler


def train(config: ILQLConfig):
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
    target_model = load_target_model(config, accelerator)
    ref_model = load_reference_model(config, accelerator)

    # Resize model embeddings if tokenizer has new tokens
    if len(tokenizer) > model.model.config.vocab_size:
        if accelerator.is_main_process:
            logger.info(f"Resizing model embeddings from {model.model.config.vocab_size} to {len(tokenizer)}")
        model.model.resize_token_embeddings(len(tokenizer))
        target_model.model.resize_token_embeddings(len(tokenizer))
        if ref_model is not None:
            ref_model.resize_token_embeddings(len(tokenizer))

    # Move target model to device
    target_model = target_model.to(accelerator.device)

    # Move reference model to device if using KL penalty
    if ref_model is not None:
        ref_model = ref_model.to(accelerator.device)

    # Clean up after model loading
    gc.collect()
    torch.cuda.empty_cache()

    train_dataloader, eval_dataloader = create_dataloaders(tokenizer, config)
    optimizer, scheduler = create_optimizer_and_scheduler(model, train_dataloader, config)

    # Prepare with accelerator (eval_dataloader excluded for sequential evaluation)
    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, scheduler
    )

    # Initialize tracker
    if accelerator.is_main_process:
        accelerator.init_trackers("ilql_training", config=vars(config))

    # Create trainer
    trainer = ILQLTrainer(
        model=model,
        target_model=target_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=config,
        accelerator=accelerator
    )

    # Training loop
    if accelerator.is_main_process:
        logger.info("Starting ILQL training...")
    global_step = 0
    best_accuracy = 0.0

    for epoch in range(config.num_epochs):
        global_step, best_accuracy = train_epoch(
            trainer, train_dataloader, eval_dataloader,
            optimizer, scheduler, accelerator, config,
            epoch, global_step, best_accuracy
        )

    # Final evaluation
    final_metrics = evaluate(
        trainer, eval_dataloader, accelerator,
        max_samples=config.eval_samples
    )

    if accelerator.is_main_process:
        logger.info(f"Final accuracy: {final_metrics['accuracy']:.4f}")
        logger.info(f"Best accuracy: {best_accuracy:.4f}")
        trainer.save_final_checkpoint(config.output_dir)
        accelerator.end_training()
        logger.info("Training completed!")


# =============================================================================
# Config Creation
# =============================================================================

def create_config_from_args(args: argparse.Namespace) -> ILQLConfig:
    """Create ILQLConfig from command line arguments."""
    config = ILQLConfig()

    # Set model path
    if args.model_path:
        config.model_path = args.model_path
        config.tokenizer_path = args.model_path
    else:
        config.model_path = get_latest_checkpoint()
        config.tokenizer_path = config.model_path

    # Override parameters from args
    config.learning_rate = args.learning_rate
    config.q_head_lr = args.q_head_lr
    config.v_head_lr = args.v_head_lr
    config.num_epochs = args.num_epochs
    config.per_device_batch_size = args.per_device_batch_size
    config.gradient_accumulation_steps = args.gradient_accumulation_steps

    # ILQL hyperparameters
    config.tau = args.tau
    config.gamma = args.gamma
    config.beta = args.beta
    config.target_update_rate = args.target_update_rate
    config.two_qs = args.two_qs
    config.use_cql = args.use_cql
    config.cql_alpha = args.cql_alpha

    # KL penalty
    config.use_kl_penalty = args.use_kl_penalty
    config.kl_coef = args.kl_coef

    # Loss weights
    config.q_loss_weight = args.q_loss_weight
    config.v_loss_weight = args.v_loss_weight
    config.policy_loss_weight = args.policy_loss_weight
    config.cql_loss_weight = args.cql_loss_weight

    # Data and output
    config.offline_data_path = args.offline_data_path
    config.output_dir = args.output_dir
    config.model_dtype = args.model_dtype
    config.mixed_precision = args.mixed_precision
    config.seed = args.seed
    config.logging_steps = args.logging_steps
    config.save_steps = args.save_steps
    config.eval_steps = args.eval_steps
    config.eval_during_training = not args.no_eval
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
