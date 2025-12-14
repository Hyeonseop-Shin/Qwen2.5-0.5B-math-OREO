"""
OREO Trainer - Core Implementation.

Implements the OREO (Offline REasoning Optimization) algorithm
using Soft Bellman Optimization for training on offline trajectories.

Two value estimation methods:
1. Value Head (default): V(s) from a learned critic
2. Log-Prob Regression: MSE(beta * sum(log_probs), reward)
"""

import os
import json
import logging
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from .config import OREOConfig
from .oreo_model import QwenWithValueHead

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class OREOOutput:
    """Output from an OREO training step."""
    loss: torch.Tensor
    value_loss: torch.Tensor
    policy_loss: torch.Tensor
    mean_reward: float
    mean_value: float
    accuracy: float


# =============================================================================
# Loss Computation Functions
# =============================================================================

def compute_kl_divergence(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor
) -> torch.Tensor:
    """
    Compute KL divergence between current policy and reference policy.
    Memory-efficient version: computes KL only at predicted token positions.

    Uses the approximation: KL ≈ (log_prob - ref_log_prob) for each predicted token
    This is the "reverse KL" approximation that's commonly used in RLHF.
    """
    # Shift for language modeling
    shift_logits = logits[..., :-1, :].contiguous()
    shift_ref_logits = ref_logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    # Create mask for valid tokens (labels != -100)
    mask = (shift_labels != -100)

    # Get valid positions
    batch_size, seq_len, vocab_size = shift_logits.shape

    # Compute log probs only at the label positions (memory efficient)
    # Use log_softmax and gather to avoid materializing full softmax
    log_probs = F.log_softmax(shift_logits, dim=-1)
    ref_log_probs = F.log_softmax(shift_ref_logits, dim=-1)

    # Delete the original tensors to free memory
    del shift_logits, shift_ref_logits

    # Gather log probs at label positions
    # Replace -100 labels with 0 for gathering (will be masked out)
    gather_labels = shift_labels.clone()
    gather_labels[~mask] = 0
    gather_labels = gather_labels.unsqueeze(-1)

    # Gather: [batch, seq, 1] -> squeeze to [batch, seq]
    token_log_probs = log_probs.gather(dim=-1, index=gather_labels).squeeze(-1)
    token_ref_log_probs = ref_log_probs.gather(dim=-1, index=gather_labels).squeeze(-1)

    # Free memory
    del log_probs, ref_log_probs

    # KL divergence approximation: log_prob - ref_log_prob
    # For the actual token sampled, this approximates KL(policy || ref)
    kl_per_token = token_log_probs - token_ref_log_probs

    # Masked mean (only on valid tokens)
    mask_float = mask.float()
    kl = (kl_per_token * mask_float).sum() / (mask_float.sum() + 1e-8)

    return kl


def compute_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> torch.Tensor:
    """
    Compute entropy of the policy distribution at label positions.
    Memory-efficient: computes entropy only at positions where labels are valid.
    Higher entropy = more diverse outputs.

    Uses approximation: entropy ≈ -log_prob at the sampled token
    This approximates the contribution of the sampled token to entropy.
    """
    # Shift for language modeling
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    # Mask for valid tokens
    mask = (shift_labels != -100)

    # Compute log probs
    log_probs = F.log_softmax(shift_logits, dim=-1)

    # Free memory
    del shift_logits

    # Gather log probs at label positions
    gather_labels = shift_labels.clone()
    gather_labels[~mask] = 0
    gather_labels = gather_labels.unsqueeze(-1)

    token_log_probs = log_probs.gather(dim=-1, index=gather_labels).squeeze(-1)

    # Free memory
    del log_probs

    # Entropy approximation: -log_prob at sampled token
    # This gives us an estimate of how "surprising" the sampled tokens are
    entropy_per_token = -token_log_probs

    # Masked mean
    mask_float = mask.float()
    entropy = (entropy_per_token * mask_float).sum() / (mask_float.sum() + 1e-8)

    return entropy


def compute_trajectory_log_prob(
    logits: torch.Tensor,
    labels: torch.Tensor
) -> torch.Tensor:
    """
    Compute sum of log probabilities for completion tokens.

    Args:
        logits: Model output logits [batch, seq_len, vocab_size]
        labels: Token labels with -100 for masked positions [batch, seq_len]

    Returns:
        Trajectory log probabilities [batch]
    """
    log_probs = F.log_softmax(logits, dim=-1)

    # Shift for autoregressive: logits[t] predicts labels[t+1]
    shift_log_probs = log_probs[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Mask for completion tokens only (labels != -100)
    completion_mask = (shift_labels != -100).float()

    # Clamp labels to valid range for gathering
    gather_labels = shift_labels.clamp(min=0)

    # Gather log probs for actual tokens
    token_log_probs = shift_log_probs.gather(
        dim=-1,
        index=gather_labels.unsqueeze(-1)
    ).squeeze(-1)

    # Apply mask and sum
    masked_log_probs = token_log_probs * completion_mask
    trajectory_log_prob = masked_log_probs.sum(dim=-1)

    return trajectory_log_prob


def compute_policy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor = None
) -> torch.Tensor:
    """
    Compute language modeling cross-entropy loss with optional per-sample weighting.
    Memory-optimized version that processes samples individually.

    Args:
        logits: Model logits [batch, seq_len, vocab_size]
        labels: Labels with -100 for masked positions [batch, seq_len]
        weights: Optional per-sample weights [batch] for advantage-weighted loss

    Returns:
        Cross-entropy loss scalar
    """
    batch_size = logits.size(0)
    device = logits.device

    if weights is None:
        # Standard cross-entropy - memory efficient version
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction='mean'
        )
        del shift_logits, shift_labels
        return loss
    else:
        # Per-sample weighted cross-entropy - compute per sample to save memory
        per_sample_losses = []

        for i in range(batch_size):
            sample_logits = logits[i, :-1, :]  # [seq_len-1, vocab_size]
            sample_labels = labels[i, 1:]  # [seq_len-1]

            # Compute loss for this sample
            sample_loss = F.cross_entropy(
                sample_logits,
                sample_labels,
                ignore_index=-100,
                reduction='mean'
            )
            per_sample_losses.append(sample_loss)

        # Stack losses and apply weights
        per_sample_losses = torch.stack(per_sample_losses)
        weighted_loss = (weights * per_sample_losses).sum() / (weights.sum() + 1e-8)

        return weighted_loss


def compute_batch_metrics(
    rewards: torch.Tensor,
    values: torch.Tensor
) -> Dict[str, float]:
    """
    Compute metrics for a batch.

    Args:
        rewards: Ground truth rewards [batch]
        values: Predicted values [batch]

    Returns:
        Dictionary of metrics
    """
    with torch.no_grad():
        accuracy = (rewards > 0.5).float().mean().item()
        mean_value = values.mean().item()
        mean_reward = rewards.mean().item()

    return {
        "accuracy": accuracy,
        "mean_value": mean_value,
        "mean_reward": mean_reward,
    }


# =============================================================================
# OREO Trainer Class
# =============================================================================

class OREOTrainer:
    """
    OREO Trainer implementing Soft Bellman Optimization.

    Supports two value estimation methods:
    - value_head: Learned critic V(s)
    - log_prob: MSE(beta * sum(log_probs), reward)
    """

    def __init__(
        self,
        model: QwenWithValueHead,
        tokenizer,
        config: OREOConfig,
        accelerator=None,
        reference_model: Optional[nn.Module] = None
    ):
        """
        Initialize OREO Trainer.

        Args:
            model: QwenWithValueHead model
            tokenizer: Tokenizer for the model
            config: OREOConfig with training hyperparameters
            accelerator: Optional Accelerator for distributed training
            reference_model: Frozen reference model for KL penalty (optional)
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.accelerator = accelerator
        self.value_method = config.value_method
        self.reference_model = reference_model

        # Freeze reference model if provided
        if self.reference_model is not None:
            self.reference_model.eval()
            for param in self.reference_model.parameters():
                param.requires_grad = False
            logger.info("Reference model loaded and frozen for KL penalty")

        self._ensure_pad_token()

    def _ensure_pad_token(self):
        """Ensure tokenizer has a pad token."""
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _get_device(self) -> torch.device:
        """Get the device of the model."""
        return next(self.model.parameters()).device

    def _get_unwrapped_model(self) -> nn.Module:
        """Get the unwrapped model (handles DDP wrapping)."""
        if self.accelerator is not None:
            return self.accelerator.unwrap_model(self.model)
        return self.model

    # =========================================================================
    # Value Head Loss
    # =========================================================================

    def _compute_value_head_loss(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute loss using value head method with OREO soft Bellman optimization.
        Memory-optimized version with explicit cleanup.

        OREO Loss = MSE(V(s), reward) + weight * advantage_weighted_policy_loss

        The policy loss is weighted by exp(advantage / beta) where:
        - advantage = reward - V(s).detach()
        - This makes the model focus more on high-reward trajectories
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        rewards = batch["rewards"]

        # Forward pass with value computation
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_value=True
        )

        # Extract what we need and prepare for cleanup
        logits = outputs.logits
        value = outputs.value

        # Value loss: MSE(V(s), reward)
        value_loss = F.mse_loss(value, rewards)

        # Compute metrics before cleanup
        metrics = compute_batch_metrics(rewards, value)

        # Policy loss with advantage weighting (OREO core)
        policy_loss = torch.tensor(0.0, device=input_ids.device)
        raw_policy_loss = torch.tensor(0.0, device=input_ids.device)
        mean_advantage = 0.0
        mean_weight = 1.0

        if self.config.policy_loss_weight > 0:
            # Compute advantage: A = reward - V(s)
            with torch.no_grad():
                advantages = rewards - value.detach()

                # Soft Bellman weighting: w = exp(A / beta)
                # Use more conservative clipping to prevent explosive weights
                scaled_advantages = torch.clamp(advantages / self.config.beta, min=-2, max=2)
                advantage_weights = torch.exp(scaled_advantages)

                # Clip weights to prevent extreme values [0.1, 3.0]
                advantage_weights = torch.clamp(advantage_weights, min=0.1, max=3.0)

                # Normalize weights to have mean 1.0
                advantage_weights = advantage_weights / (advantage_weights.mean() + 1e-8)

                mean_advantage = advantages.mean().item()
                mean_weight = advantage_weights.mean().item()

            # Compute advantage-weighted policy loss
            raw_policy_loss = compute_policy_loss(logits, labels, weights=advantage_weights)

            # CRITICAL: Clip policy loss to prevent explosion
            # Normal cross-entropy for language models is ~2-4
            max_policy_loss = getattr(self.config, 'max_policy_loss', 10.0)
            policy_loss = torch.clamp(raw_policy_loss, max=max_policy_loss)

            # Cleanup advantage tensors
            del advantages, scaled_advantages, advantage_weights

        # Get coefficients with safe defaults for backwards compatibility
        kl_coef = getattr(self.config, 'kl_coef', 0.0)
        entropy_coef = getattr(self.config, 'entropy_coef', 0.0)

        # KL divergence penalty (prevents drift from reference model)
        kl_loss = torch.tensor(0.0, device=input_ids.device)
        if self.reference_model is not None and kl_coef > 0:
            with torch.no_grad():
                ref_outputs = self.reference_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                ref_logits = ref_outputs.logits
            raw_kl = compute_kl_divergence(logits, ref_logits, labels)
            # Use absolute value - penalize ANY deviation from reference
            # (raw KL can be negative when policy assigns lower prob than ref)
            kl_loss = torch.abs(raw_kl)
            del ref_outputs, ref_logits

        # Entropy bonus (prevents mode collapse)
        entropy_loss = torch.tensor(0.0, device=input_ids.device)
        if entropy_coef > 0:
            entropy = compute_entropy(logits, labels)
            entropy_loss = -entropy  # Negative because we want to maximize entropy

        # Total loss with KL and entropy
        total_loss = (
            value_loss
            + self.config.policy_loss_weight * policy_loss
            + kl_coef * kl_loss
            + entropy_coef * entropy_loss
        )

        # Cleanup large tensors
        del logits, value, outputs

        metrics.update({
            "loss": total_loss.item(),
            "value_loss": value_loss.item(),
            "policy_loss": policy_loss.item() if isinstance(policy_loss, torch.Tensor) else policy_loss,
            "raw_policy_loss": raw_policy_loss.item() if isinstance(raw_policy_loss, torch.Tensor) else raw_policy_loss,
            "kl_loss": kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss,
            "entropy": -entropy_loss.item() if isinstance(entropy_loss, torch.Tensor) else 0.0,
            "mean_advantage": mean_advantage,
            "mean_weight": mean_weight,
        })

        return total_loss, metrics

    # =========================================================================
    # Log-Prob Loss
    # =========================================================================

    def _compute_log_prob_loss(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute loss using log-prob regression method.

        Loss = MSE(beta * sum(log_probs), reward)
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        rewards = batch["rewards"]

        # Forward pass (no value head)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_value=False
        )

        # Compute trajectory log probabilities
        trajectory_log_prob = compute_trajectory_log_prob(outputs.logits, labels)

        # Predicted value = beta * sum(log_probs)
        predicted_value = self.config.beta * trajectory_log_prob

        # MSE loss
        loss = F.mse_loss(predicted_value, rewards)

        # Metrics
        metrics = compute_batch_metrics(rewards, predicted_value)
        metrics.update({
            "loss": loss.item(),
            "value_loss": loss.item(),
            "policy_loss": 0.0,
            "mean_log_prob": trajectory_log_prob.mean().item(),
        })

        return loss, metrics

    # =========================================================================
    # Training Step
    # =========================================================================

    def training_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[OREOOutput, Dict[str, float]]:
        """
        Execute one OREO training step.

        Args:
            batch: Dictionary with input_ids, attention_mask, labels, rewards

        Returns:
            Tuple of (OREOOutput, metrics_dict)
        """
        if self.value_method == "value_head":
            loss, metrics = self._compute_value_head_loss(batch)
        else:
            loss, metrics = self._compute_log_prob_loss(batch)

        output = OREOOutput(
            loss=loss,
            value_loss=torch.tensor(metrics["value_loss"]),
            policy_loss=torch.tensor(metrics.get("policy_loss", 0.0)),
            mean_reward=metrics["mean_reward"],
            mean_value=metrics["mean_value"],
            accuracy=metrics["accuracy"]
        )

        return output, metrics

    # =========================================================================
    # Evaluation
    # =========================================================================

    @torch.no_grad()
    def evaluate_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Evaluate model on a batch without gradients."""
        self.model.eval()

        if self.value_method == "value_head":
            _, metrics = self._compute_value_head_loss(batch)
        else:
            _, metrics = self._compute_log_prob_loss(batch)

        self.model.train()
        return metrics

    # =========================================================================
    # Checkpointing
    # =========================================================================

    def save_checkpoint(self, output_dir: str, step: int):
        """
        Save model checkpoint.

        Args:
            output_dir: Base output directory
            step: Training step number or "best"/"final"
        """
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-{step}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save model
        model_to_save = self._get_unwrapped_model()
        model_to_save.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        # Save OREO config
        self._save_config(checkpoint_dir)

        # Only log from main process
        if self.accelerator is None or self.accelerator.is_main_process:
            logger.info(f"Checkpoint saved to {checkpoint_dir}")

    def _save_config(self, checkpoint_dir: str):
        """Save OREO config to checkpoint directory."""
        config_path = os.path.join(checkpoint_dir, "oreo_config.json")
        config_dict = {
            k: v for k, v in vars(self.config).items()
            if not k.startswith('_')
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

    def load_checkpoint(self, checkpoint_dir: str):
        """
        Load model from checkpoint.

        Args:
            checkpoint_dir: Path to checkpoint directory
        """
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            checkpoint_dir,
            torch_dtype=getattr(torch, self.config.model_dtype),
            attn_implementation=self.config.attn_implementation,
            trust_remote_code=True
        )

        # Create model with value head
        use_value_head = (self.config.value_method == "value_head")
        new_model = QwenWithValueHead(base_model, use_value_head=use_value_head)

        # Load value head weights if they exist
        if use_value_head:
            self._load_value_head(new_model, checkpoint_dir)

        self.model = new_model

        # Only log from main process
        if self.accelerator is None or self.accelerator.is_main_process:
            logger.info(f"Checkpoint loaded from {checkpoint_dir}")

    def _load_value_head(self, model: QwenWithValueHead, checkpoint_dir: str):
        """Load value head weights from checkpoint."""
        value_head_path = os.path.join(checkpoint_dir, "value_head.pt")
        if os.path.exists(value_head_path):
            model.value_head.load_state_dict(
                torch.load(value_head_path, map_location="cpu")
            )
