"""
ILQL Trainer - Core Implementation.

Implements Implicit Language Q-Learning for language model fine-tuning.

Key components:
1. V-Loss: Expectile regression L_tau(Q(s,a) - V(s))
2. Q-Loss: TD update (r + gamma*V(s') - Q(s,a))^2
3. Policy Loss: Advantage-weighted BC: exp(beta*(Q-V)) * log(pi(a|s))
4. CQL Loss (optional): Conservative regularization
"""

import os
import gc
import json
import logging
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ILQLConfig
from .ilql_model import QwenWithQVHeads

logger = logging.getLogger(__name__)


# =============================================================================
# Output Dataclass
# =============================================================================

@dataclass
class ILQLOutput:
    """Output from an ILQL training step."""
    loss: torch.Tensor
    q_loss: torch.Tensor
    v_loss: torch.Tensor
    policy_loss: torch.Tensor
    cql_loss: torch.Tensor
    kl_loss: torch.Tensor
    mean_reward: float
    mean_q: float
    mean_v: float
    mean_advantage: float


# =============================================================================
# ILQL Trainer
# =============================================================================

class ILQLTrainer:
    """
    ILQL Trainer implementing Implicit Language Q-Learning.

    ILQL learns Q(s,a) and V(s) functions to compute advantages for
    policy optimization without requiring online generation during training.

    Key components:
    1. V-Loss: Expectile regression to estimate optimistic state values
    2. Q-Loss: TD update using target network for stable Q-learning
    3. Policy Loss: Advantage-weighted behavioral cloning
    4. CQL Loss (optional): Conservative regularization to stay in-distribution
    """

    def __init__(
        self,
        model: QwenWithQVHeads,
        target_model: Optional[QwenWithQVHeads],
        ref_model: Optional[nn.Module],
        tokenizer,
        config: ILQLConfig,
        accelerator=None
    ):
        """
        Initialize ILQL trainer.

        Args:
            model: Main model with Q and V heads for training
            target_model: Frozen target model for stable Q-targets
            ref_model: Frozen reference model for KL penalty (prevents collapse)
            tokenizer: Tokenizer for the model
            config: ILQL configuration
            accelerator: Accelerate accelerator for distributed training
        """
        self.model = model
        self.target_model = target_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config
        self.accelerator = accelerator

        self._ensure_pad_token()
        self._setup_target_model()
        self._setup_ref_model()

    def _setup_ref_model(self):
        """Freeze reference model for KL penalty."""
        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

    def _ensure_pad_token(self):
        """Ensure tokenizer has a pad token."""
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _setup_target_model(self):
        """Freeze target model for stable Q-targets."""
        if self.target_model is not None:
            self.target_model.eval()
            for param in self.target_model.parameters():
                param.requires_grad = False

    def _get_device(self) -> torch.device:
        """Get the device of the model."""
        return next(self.model.parameters()).device

    def _get_unwrapped_model(self) -> nn.Module:
        """Get the unwrapped model (handles DDP wrapping)."""
        if self.accelerator is not None:
            return self.accelerator.unwrap_model(self.model)
        return self.model

    # =========================================================================
    # Expectile Loss for V-function
    # =========================================================================

    def expectile_loss(self, diff: torch.Tensor, tau: float) -> torch.Tensor:
        """
        Compute expectile regression loss.

        L_tau(u) = |tau - 1(u < 0)| * u^2

        When tau > 0.5, this emphasizes positive differences (high Q-values),
        making V an optimistic estimate of Q.

        Args:
            diff: Difference tensor (Q - V)
            tau: Expectile parameter in [0.5, 1.0]

        Returns:
            Expectile loss scalar
        """
        # Use float32 for numerical stability with float16 inputs
        # Keep loss in float32 for stable gradient computation
        diff_f32 = diff.float()
        weight = torch.where(diff_f32 >= 0, tau, 1 - tau)
        loss = (weight * diff_f32.pow(2)).mean()
        return loss  # Keep float32 for stable backward pass

    def compute_v_loss(
        self,
        q_values: torch.Tensor,
        v_values: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute V-loss using expectile regression.

        V-loss = L_tau(Q(s,a) - V(s))

        The V-function learns to estimate an optimistic value of
        the Q-function under the expectile distribution.

        Args:
            q_values: [batch, seq_len] Q-values at actual action positions (memory-efficient)
                      OR [batch, seq_len, vocab_size] Q-values for all actions (legacy)
            v_values: [batch, seq_len] V-values
            actions: [batch, seq_len] actual token IDs (only used if q_values has vocab dim)
            mask: [batch, seq_len] completion mask

        Returns:
            V-loss scalar
        """
        # Handle both memory-efficient (2D) and legacy (3D) Q-value formats
        # Use float32 for numerical stability
        if q_values.dim() == 3:
            # Legacy: full vocab Q-values, need to gather at action positions
            safe_actions = actions.clamp(min=0)
            q_selected = q_values.float().gather(
                dim=-1,
                index=safe_actions.unsqueeze(-1)
            ).squeeze(-1)  # [batch, seq_len]
        else:
            # Memory-efficient: Q-values already at action positions
            q_selected = q_values.float()  # [batch, seq_len]

        # Compute difference: Q(s,a) - V(s) in float32
        diff = q_selected - v_values.float()

        # Apply mask and compute expectile loss
        masked_diff = diff[mask.bool()]

        if masked_diff.numel() == 0:
            return torch.tensor(0.0, device=v_values.device, dtype=torch.float32)

        return self.expectile_loss(masked_diff, self.config.tau)  # Returns float32

    # =========================================================================
    # Q-Loss (TD Update)
    # =========================================================================

    def compute_q_loss(
        self,
        q1_values: torch.Tensor,
        q2_values: Optional[torch.Tensor],
        target_v_values: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        mask: torch.Tensor,
        done_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Q-loss using TD update.

        Q-loss = E[(r + gamma*V(s') - Q(s,a))^2]

        For language models, reward is only at the final token,
        so we use TD learning to propagate the reward back through
        the sequence.

        Args:
            q1_values: [batch, seq_len] Q1 values at actions (memory-efficient)
                       OR [batch, seq_len, vocab_size] Q1 values (legacy)
            q2_values: Same format as q1_values, optional
            target_v_values: [batch, seq_len] target V-values (from target network)
            actions: [batch, seq_len] actual token IDs (only used if q_values has vocab dim)
            rewards: [batch] terminal rewards
            mask: [batch, seq_len] completion mask
            done_mask: [batch, seq_len] 1 at final position, 0 elsewhere

        Returns:
            Q-loss scalar
        """
        batch_size, seq_len = mask.shape
        device = mask.device

        # Handle both memory-efficient (2D) and legacy (3D) Q-value formats
        if q1_values.dim() == 3:
            # Legacy: full vocab Q-values, need to gather at action positions
            safe_actions = actions.clamp(min=0)
            q1_selected = q1_values.gather(
                dim=-1,
                index=safe_actions.unsqueeze(-1)
            ).squeeze(-1)  # [batch, seq_len]
        else:
            # Memory-efficient: Q-values already at action positions
            q1_selected = q1_values  # [batch, seq_len]

        # Compute TD targets in float32 for numerical stability
        # For non-terminal: target = gamma * V(s')
        # For terminal: target = reward
        target_v_f32 = target_v_values.float()
        next_v = torch.zeros_like(target_v_f32)
        next_v[:, :-1] = target_v_f32[:, 1:]  # V(s') is V at next position

        # Expand rewards for broadcasting: [batch] -> [batch, seq_len]
        rewards_expanded = rewards.float().unsqueeze(1).expand(-1, seq_len)

        # Terminal positions get reward, others get gamma * V(s')
        td_target = torch.where(
            done_mask.bool(),
            rewards_expanded,
            self.config.gamma * next_v
        )

        # Q1 loss - compute in float32
        q1_diff = q1_selected.float() - td_target.detach()
        mask_f32 = mask.float()
        q1_loss = (q1_diff.pow(2) * mask_f32).sum() / (mask_f32.sum() + 1e-8)

        # Q2 loss (if using double Q)
        if q2_values is not None:
            if q2_values.dim() == 3:
                safe_actions = actions.clamp(min=0)
                q2_selected = q2_values.float().gather(
                    dim=-1,
                    index=safe_actions.unsqueeze(-1)
                ).squeeze(-1)
            else:
                q2_selected = q2_values.float()
            q2_diff = q2_selected - td_target.detach()
            q2_loss = (q2_diff.pow(2) * mask_f32).sum() / (mask_f32.sum() + 1e-8)
            return (q1_loss + q2_loss) / 2  # Keep float32

        return q1_loss  # Keep float32

    # =========================================================================
    # Policy Loss (Advantage-Weighted BC)
    # =========================================================================

    def compute_policy_loss(
        self,
        hidden_states: torch.Tensor,
        lm_head: nn.Linear,
        q_values: torch.Tensor,
        v_values: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute advantage-weighted behavioral cloning loss.

        Policy-loss = -E[exp(beta * (Q(s,a) - V(s))) * log pi(a|s)]

        The advantage A = Q - V determines how much to upweight each action.
        Higher beta means stronger weighting toward high-advantage actions.

        Uses memory-efficient computation: computes log_probs from hidden_states
        without materializing the full [batch, seq, 151k] logits tensor.

        Args:
            hidden_states: [batch, seq_len, hidden_size] from transformer
            lm_head: Linear layer mapping hidden_states to vocab logits
            q_values: [batch, seq_len] Q-values at actions
            v_values: [batch, seq_len] V-values
            actions: [batch, seq_len] actual token IDs
            mask: [batch, seq_len] completion mask

        Returns:
            Policy loss scalar
        """
        # Clamp actions to valid indices (handle -100 padding)
        safe_actions = actions.clamp(min=0)
        batch_size, seq_len, hidden_size = hidden_states.shape
        vocab_size = lm_head.weight.shape[0]

        # Memory-efficient log_prob computation without materializing full logits
        # log_prob(a) = logit(a) - logsumexp(logits)
        # We compute this by:
        # 1. Compute logit at action position: h @ W[a].T + b[a]
        # 2. Compute logsumexp over vocab in chunks
        #
        # IMPORTANT: Use float32 for logsumexp computation to avoid numerical instability
        # with float16. The result is cast back to the original dtype.

        original_dtype = hidden_states.dtype
        device = hidden_states.device

        # Step 1: Compute logit at action positions
        W = lm_head.weight  # [vocab_size, hidden_size]
        b = lm_head.bias if lm_head.bias is not None else torch.zeros(W.shape[0], device=W.device, dtype=W.dtype)

        # Get weights for specific actions: W[actions] -> [batch, seq, hidden]
        W_a = W[safe_actions]  # [batch, seq, hidden]
        b_a = b[safe_actions]  # [batch, seq]

        # logit_a = (h * W_a).sum(-1) + b_a - compute in float32 for stability
        # Detach hidden_states to prevent gradient flow through transformer backbone
        # (reduces memory significantly and prevents float16 instability)
        # The gradient still flows to W_a (lm_head weights)
        h_detached = hidden_states.detach().float()
        logit_a = (h_detached * W_a.float()).sum(dim=-1) + b_a.float()  # [batch, seq], float32
        del W_a, b_a, h_detached

        # Step 2: Compute logsumexp using efficient log-softmax approach
        # Instead of manually computing logsumexp in chunks (expensive backward),
        # we detach hidden_states for the normalization term to save memory.
        # The gradient only flows through logit_a, not through the logsumexp.
        #
        # This is an approximation that treats the normalization constant as fixed,
        # which is standard in many policy gradient methods.

        with torch.no_grad():
            # Compute logsumexp without gradients (for normalization only)
            chunk_size = 4096  # Can be larger since no backward needed
            first_end = min(chunk_size, vocab_size)
            W_chunk = W[:first_end].float()
            b_chunk = b[:first_end].float()
            logits_chunk = torch.matmul(hidden_states.float(), W_chunk.T) + b_chunk
            max_val = logits_chunk.max(dim=-1)[0]
            sum_exp = torch.exp(logits_chunk - max_val.unsqueeze(-1)).sum(dim=-1)
            del logits_chunk, W_chunk, b_chunk

            for start in range(chunk_size, vocab_size, chunk_size):
                end = min(start + chunk_size, vocab_size)
                W_chunk = W[start:end].float()
                b_chunk = b[start:end].float()
                logits_chunk = torch.matmul(hidden_states.float(), W_chunk.T) + b_chunk
                chunk_max = logits_chunk.max(dim=-1)[0]
                new_max = torch.max(max_val, chunk_max)
                sum_exp = sum_exp * torch.exp(max_val - new_max) + \
                          torch.exp(logits_chunk - new_max.unsqueeze(-1)).sum(dim=-1)
                max_val = new_max
                del logits_chunk, W_chunk, b_chunk, chunk_max, new_max

            logsumexp = max_val + torch.log(sum_exp + 1e-10)
            del max_val, sum_exp

        # log_prob = logit_a - logsumexp
        # Gradient flows through logit_a (action-specific), not logsumexp (normalization)
        action_log_probs = logit_a - logsumexp.detach()  # [batch, seq], float32
        del logit_a, logsumexp

        # Cast back to original dtype for consistency with rest of computation
        action_log_probs = action_log_probs.to(original_dtype)

        # Compute advantages - handle both 2D and 3D Q-values
        # Use float32 for numerical stability
        if q_values.dim() == 3:
            # Legacy: full vocab Q-values
            q_selected = q_values.float().gather(
                dim=-1,
                index=safe_actions.unsqueeze(-1)
            ).squeeze(-1)  # [batch, seq_len]
        else:
            # Memory-efficient: Q-values already at action positions
            q_selected = q_values.float()  # [batch, seq_len]

        advantages = q_selected - v_values.float()

        # Compute weights: exp(beta * advantage)
        # Clamp advantages to prevent numerical issues (in float32)
        clamped_advantages = torch.clamp(
            self.config.beta * advantages.detach(),
            min=-20.0,
            max=20.0
        )
        weights = torch.exp(clamped_advantages)

        # Normalize weights per sequence to prevent explosion
        mask_f32 = mask.float()
        weights = weights / (weights.sum(dim=-1, keepdim=True) / mask_f32.sum(dim=-1, keepdim=True).clamp(min=1) + 1e-8)

        # Weighted negative log likelihood - compute in float32 and keep float32
        weighted_nll = -weights * action_log_probs.float() * mask_f32

        return weighted_nll.sum() / (mask_f32.sum() + 1e-8)  # Keep float32

    # =========================================================================
    # CQL Loss (Conservative Q-Learning)
    # =========================================================================

    def compute_cql_loss(
        self,
        q1_values: torch.Tensor,
        q2_values: Optional[torch.Tensor],
        actions: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute CQL regularization loss.

        CQL pushes down Q-values for actions not in the dataset:
        CQL-loss = E[log(sum_a exp(Q(s,a))) - Q(s, a_data)]

        This encourages conservatism in Q-estimates by penalizing
        high Q-values for out-of-distribution actions.

        Args:
            q1_values: [batch, seq_len, vocab_size] Q1 values
            q2_values: [batch, seq_len, vocab_size] Q2 values (optional)
            actions: [batch, seq_len] actual token IDs
            mask: [batch, seq_len] completion mask

        Returns:
            CQL loss scalar
        """
        # Clamp actions to valid indices (handle -100 padding)
        safe_actions = actions.clamp(min=0)

        # LogSumExp over all actions (with numerical stability)
        logsumexp_q1 = torch.logsumexp(q1_values, dim=-1)  # [batch, seq_len]

        # Q-value for actual action
        q1_selected = q1_values.gather(
            dim=-1,
            index=safe_actions.unsqueeze(-1)
        ).squeeze(-1)  # [batch, seq_len]

        # CQL loss: logsumexp(Q) - Q(s, a_data)
        cql_loss_q1 = (logsumexp_q1 - q1_selected) * mask
        cql_loss = cql_loss_q1.sum() / (mask.sum() + 1e-8)

        if q2_values is not None:
            logsumexp_q2 = torch.logsumexp(q2_values, dim=-1)
            q2_selected = q2_values.gather(
                dim=-1,
                index=safe_actions.unsqueeze(-1)
            ).squeeze(-1)
            cql_loss_q2 = (logsumexp_q2 - q2_selected) * mask
            cql_loss = (cql_loss + cql_loss_q2.sum() / (mask.sum() + 1e-8)) / 2

        return cql_loss

    # =========================================================================
    # KL Divergence Penalty
    # =========================================================================

    def compute_kl_loss(
        self,
        policy_hidden_states: torch.Tensor,
        policy_lm_head: nn.Linear,
        ref_log_probs: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KL divergence penalty against reference model.

        KL(policy || ref) = E[log(policy(a|s)) - log(ref(a|s))]

        This prevents the policy from drifting too far from the reference,
        which helps avoid distribution collapse and degenerate outputs.

        Args:
            policy_hidden_states: [batch, seq_len, hidden_size] from policy model
            policy_lm_head: Linear layer for policy log-prob computation
            ref_log_probs: [batch, seq_len] log-probs from reference model
            actions: [batch, seq_len] actual token IDs
            mask: [batch, seq_len] completion mask

        Returns:
            KL loss scalar
        """
        safe_actions = actions.clamp(min=0)
        batch_size, seq_len, hidden_size = policy_hidden_states.shape
        vocab_size = policy_lm_head.weight.shape[0]

        W = policy_lm_head.weight  # [vocab_size, hidden_size]
        b = policy_lm_head.bias if policy_lm_head.bias is not None else torch.zeros(
            W.shape[0], device=W.device, dtype=W.dtype
        )

        # Get weights for specific actions
        W_a = W[safe_actions]  # [batch, seq, hidden]
        b_a = b[safe_actions]  # [batch, seq]

        # Compute logit at action positions in float32
        h_f32 = policy_hidden_states.detach().float()
        logit_a = (h_f32 * W_a.float()).sum(dim=-1) + b_a.float()
        del W_a, b_a, h_f32

        # Compute logsumexp without gradients (normalization term)
        with torch.no_grad():
            chunk_size = 4096
            first_end = min(chunk_size, vocab_size)
            W_chunk = W[:first_end].float()
            b_chunk = b[:first_end].float()
            logits_chunk = torch.matmul(policy_hidden_states.float(), W_chunk.T) + b_chunk
            max_val = logits_chunk.max(dim=-1)[0]
            sum_exp = torch.exp(logits_chunk - max_val.unsqueeze(-1)).sum(dim=-1)
            del logits_chunk, W_chunk, b_chunk

            for start in range(chunk_size, vocab_size, chunk_size):
                end = min(start + chunk_size, vocab_size)
                W_chunk = W[start:end].float()
                b_chunk = b[start:end].float()
                logits_chunk = torch.matmul(policy_hidden_states.float(), W_chunk.T) + b_chunk
                chunk_max = logits_chunk.max(dim=-1)[0]
                new_max = torch.max(max_val, chunk_max)
                sum_exp = sum_exp * torch.exp(max_val - new_max) + \
                          torch.exp(logits_chunk - new_max.unsqueeze(-1)).sum(dim=-1)
                max_val = new_max
                del logits_chunk, W_chunk, b_chunk, chunk_max, new_max

            logsumexp = max_val + torch.log(sum_exp + 1e-10)
            del max_val, sum_exp

        # Policy log-prob at action
        policy_log_probs = logit_a - logsumexp.detach()  # [batch, seq], float32
        del logit_a, logsumexp

        # KL divergence = E[log_policy - log_ref]
        kl_div = policy_log_probs - ref_log_probs.float()

        # Apply mask and compute mean
        mask_f32 = mask.float()
        kl_loss = (kl_div * mask_f32).sum() / (mask_f32.sum() + 1e-8)

        return kl_loss

    @torch.no_grad()
    def compute_ref_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        action_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute log-probs from reference model at action positions.

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            action_indices: [batch, seq_len] action token IDs (shifted)

        Returns:
            ref_log_probs: [batch, seq_len-1] log-probs at action positions
        """
        if self.ref_model is None:
            return None

        outputs = self.ref_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        # Get hidden states and lm_head
        hidden_states = outputs.hidden_states[-1]  # [batch, seq_len, hidden]
        lm_head = self.ref_model.lm_head

        # Slice to align with shifted labels (position t predicts t+1)
        hidden_states = hidden_states[:, :-1, :]  # [batch, seq_len-1, hidden]
        actions = action_indices[:, :-1]  # [batch, seq_len-1]

        batch_size, seq_len, hidden_size = hidden_states.shape
        vocab_size = lm_head.weight.shape[0]

        safe_actions = actions.clamp(min=0)
        W = lm_head.weight
        b = lm_head.bias if lm_head.bias is not None else torch.zeros(
            W.shape[0], device=W.device, dtype=W.dtype
        )

        # Compute logit at action positions
        W_a = W[safe_actions]
        b_a = b[safe_actions]
        logit_a = (hidden_states.float() * W_a.float()).sum(dim=-1) + b_a.float()
        del W_a, b_a

        # Compute logsumexp in chunks
        chunk_size = 4096
        first_end = min(chunk_size, vocab_size)
        W_chunk = W[:first_end].float()
        b_chunk = b[:first_end].float()
        logits_chunk = torch.matmul(hidden_states.float(), W_chunk.T) + b_chunk
        max_val = logits_chunk.max(dim=-1)[0]
        sum_exp = torch.exp(logits_chunk - max_val.unsqueeze(-1)).sum(dim=-1)
        del logits_chunk, W_chunk, b_chunk

        for start in range(chunk_size, vocab_size, chunk_size):
            end = min(start + chunk_size, vocab_size)
            W_chunk = W[start:end].float()
            b_chunk = b[start:end].float()
            logits_chunk = torch.matmul(hidden_states.float(), W_chunk.T) + b_chunk
            chunk_max = logits_chunk.max(dim=-1)[0]
            new_max = torch.max(max_val, chunk_max)
            sum_exp = sum_exp * torch.exp(max_val - new_max) + \
                      torch.exp(logits_chunk - new_max.unsqueeze(-1)).sum(dim=-1)
            max_val = new_max
            del logits_chunk, W_chunk, b_chunk, chunk_max, new_max

        logsumexp = max_val + torch.log(sum_exp + 1e-10)
        ref_log_probs = logit_a - logsumexp

        del outputs, hidden_states
        return ref_log_probs

    # =========================================================================
    # Target Network Update
    # =========================================================================

    def update_target_network(self):
        """
        Polyak averaging update for target network.

        target = tau * policy + (1 - tau) * target

        This provides slowly-changing Q-targets for stable training.
        """
        if self.target_model is None:
            return

        tau = self.config.target_update_rate

        # Get unwrapped models for proper parameter access
        policy_model = self._get_unwrapped_model()
        target_model = (
            self.accelerator.unwrap_model(self.target_model)
            if self.accelerator is not None
            else self.target_model
        )

        with torch.no_grad():
            for param, target_param in zip(
                policy_model.parameters(),
                target_model.parameters()
            ):
                # Handle mixed dtypes (policy may be float32, target may be float16)
                target_param.data.copy_(
                    (tau * param.data.to(target_param.dtype) +
                     (1 - tau) * target_param.data)
                )

    # =========================================================================
    # Training Step
    # =========================================================================

    def training_step(
        self,
        batch: Dict[str, torch.Tensor]
    ) -> Tuple[ILQLOutput, Dict[str, float]]:
        """
        Execute one ILQL training step.

        Args:
            batch: Dictionary with:
                - input_ids: [batch, seq_len]
                - attention_mask: [batch, seq_len]
                - labels: [batch, seq_len] (-100 for non-completion tokens)
                - rewards: [batch] terminal rewards

        Returns:
            Tuple of (ILQLOutput, metrics_dict)
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        rewards = batch["rewards"]

        device = input_ids.device

        # Create completion mask (labels != -100)
        completion_mask = (labels != -100).float()

        # Create done mask (1 only at last completion token)
        done_mask = torch.zeros_like(completion_mask)
        for i in range(input_ids.size(0)):
            positions = completion_mask[i].nonzero(as_tuple=True)[0]
            if len(positions) > 0:
                done_mask[i, positions[-1]] = 1.0

        # Shift for autoregressive: predict token t+1 from position t
        # The model predicts the next token, so we align:
        # - logits[:, t, :] predicts input_ids[:, t+1]
        # - Q(s_t, a_t) should predict value of taking action a_t = input_ids[:, t+1]
        shifted_labels = labels[:, 1:].contiguous()
        completion_mask = completion_mask[:, 1:].contiguous()
        done_mask = done_mask[:, 1:].contiguous()

        # Create action indices for memory-efficient Q computation
        # action_indices[t] = input_ids[t+1] (the action taken at state t)
        # Pad with 0 at the last position (will be masked out anyway)
        batch_size, seq_len = input_ids.shape
        action_indices = torch.cat([
            input_ids[:, 1:],
            torch.zeros(batch_size, 1, dtype=input_ids.dtype, device=device)
        ], dim=1)  # [batch, seq_len]

        # Forward pass through main model with action_indices for memory-efficient Q
        # Skip logits computation to save ~780MB - we'll compute log_probs from hidden_states
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_q=True,
            return_v=True,
            return_logits=False,  # Skip full logits to save memory
            action_indices=action_indices  # Memory-efficient: Q outputs are [batch, seq_len]
        )

        # Slice outputs to align with shifted labels
        # hidden_states[:, t, :] used for predicting input_ids[:, t+1]
        hidden_states = outputs.last_hidden_state[:, :-1, :].contiguous()
        # Q-values are now [batch, seq_len] but we only need [batch, seq_len-1]
        q1_values = outputs.q1_values[:, :-1].contiguous()  # [batch, seq_len-1]
        q2_values = (
            outputs.q2_values[:, :-1].contiguous()
            if outputs.q2_values is not None
            else None
        )
        v_values = outputs.v_values[:, :-1].contiguous()

        # Clean up main model outputs to free memory
        del outputs

        # Get target V-values for TD updates
        with torch.no_grad():
            if self.target_model is not None:
                target_outputs = self.target_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_q=False,
                    return_v=True,
                    return_logits=False  # Skip lm_head to save memory (594 MiB)
                )
                # Cast to float32 for loss computation (target model may be float16)
                target_v_values = target_outputs.v_values[:, :-1].contiguous().float()
                # Clean up target outputs immediately to free memory
                del target_outputs
            else:
                # If no target model, use current V-values (detached)
                target_v_values = v_values.detach()

        # Use minimum Q for double Q-learning (reduces overestimation)
        if q2_values is not None:
            q_for_v = torch.min(q1_values, q2_values)
        else:
            q_for_v = q1_values

        # Compute losses
        # V-loss: expectile regression on Q - V
        v_loss = self.compute_v_loss(
            q_for_v.detach(),  # Detach Q to train V independently
            v_values,
            shifted_labels,
            completion_mask
        )

        # Q-loss: TD update
        q_loss = self.compute_q_loss(
            q1_values,
            q2_values,
            target_v_values,
            shifted_labels,
            rewards,
            completion_mask,
            done_mask
        )

        # Clear CUDA cache before policy loss to reduce fragmentation
        torch.cuda.empty_cache()

        # Get lm_head for memory-efficient policy loss computation
        unwrapped_model = self._get_unwrapped_model()
        lm_head = unwrapped_model.get_lm_head()

        # Policy loss: advantage-weighted BC using hidden_states (memory-efficient)
        policy_loss = self.compute_policy_loss(
            hidden_states,
            lm_head,
            q_for_v.detach(),    # Detach Q
            v_values.detach(),   # Detach V
            shifted_labels,
            completion_mask
        )

        # KL divergence penalty (optional) - prevents distribution collapse
        kl_loss = torch.tensor(0.0, device=device)
        if getattr(self.config, 'use_kl_penalty', False) and self.ref_model is not None:
            # Compute ref log probs
            ref_log_probs = self.compute_ref_log_probs(
                input_ids, attention_mask, action_indices
            )
            # Compute KL divergence: KL(policy || ref)
            kl_loss = self.compute_kl_loss(
                hidden_states,
                lm_head,
                ref_log_probs,
                shifted_labels,
                completion_mask
            )
            del ref_log_probs

        # Delete hidden_states to free memory
        del hidden_states

        # CQL loss (optional) - requires 3D Q-values (full vocab), not compatible with
        # memory-efficient 2D Q-values. Skip if Q-values are 2D.
        cql_loss = torch.tensor(0.0, device=device)
        if self.config.use_cql:
            if q1_values.dim() == 3:
                cql_loss = self.compute_cql_loss(
                    q1_values,
                    q2_values,
                    shifted_labels,
                    completion_mask
                )
            else:
                # CQL requires full vocab Q-values; skip with memory-efficient mode
                pass

        # Total loss
        kl_coef = getattr(self.config, 'kl_coef', 0.0)
        total_loss = (
            self.config.q_loss_weight * q_loss +
            self.config.v_loss_weight * v_loss +
            self.config.policy_loss_weight * policy_loss +
            self.config.cql_loss_weight * self.config.cql_alpha * cql_loss +
            kl_coef * kl_loss
        )

        # Compute metrics for logging
        with torch.no_grad():
            # Handle both 2D and 3D Q-values for metrics
            if q_for_v.dim() == 3:
                safe_labels = shifted_labels.clamp(min=0)
                q_selected = q_for_v.gather(
                    dim=-1,
                    index=safe_labels.unsqueeze(-1)
                ).squeeze(-1)
            else:
                q_selected = q_for_v  # Already [batch, seq_len]
            mean_q = (q_selected * completion_mask).sum() / (completion_mask.sum() + 1e-8)
            mean_v = (v_values * completion_mask).sum() / (completion_mask.sum() + 1e-8)
            mean_advantage = mean_q - mean_v

        metrics = {
            "loss": total_loss.item(),
            "q_loss": q_loss.item(),
            "v_loss": v_loss.item(),
            "policy_loss": policy_loss.item(),
            "cql_loss": cql_loss.item(),
            "kl_loss": kl_loss.item(),
            "mean_reward": rewards.mean().item(),
            "mean_q": mean_q.item(),
            "mean_v": mean_v.item(),
            "mean_advantage": mean_advantage.item(),
        }

        output = ILQLOutput(
            loss=total_loss,
            q_loss=q_loss,
            v_loss=v_loss,
            policy_loss=policy_loss,
            cql_loss=cql_loss,
            kl_loss=kl_loss,
            mean_reward=metrics["mean_reward"],
            mean_q=metrics["mean_q"],
            mean_v=metrics["mean_v"],
            mean_advantage=metrics["mean_advantage"]
        )

        return output, metrics

    # =========================================================================
    # Checkpointing
    # =========================================================================

    def save_checkpoint(self, output_dir: str, step: int):
        """
        Save model checkpoint.

        Args:
            output_dir: Base output directory
            step: Current training step
        """
        checkpoint_dir = os.path.join(output_dir, f"checkpoint-{step}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        model_to_save = self._get_unwrapped_model()
        model_to_save.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        # Save ILQL config
        config_path = os.path.join(checkpoint_dir, "ilql_config.json")
        config_dict = {
            k: v for k, v in vars(self.config).items()
            if not k.startswith('_')
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        if self.accelerator is None or self.accelerator.is_main_process:
            logger.info(f"Checkpoint saved to {checkpoint_dir}")

    def save_final_checkpoint(self, output_dir: str):
        """Save final model checkpoint."""
        final_dir = os.path.join(output_dir, "final")
        os.makedirs(final_dir, exist_ok=True)

        model_to_save = self._get_unwrapped_model()
        model_to_save.save_pretrained(final_dir)
        self.tokenizer.save_pretrained(final_dir)

        # Save ILQL config
        config_path = os.path.join(final_dir, "ilql_config.json")
        config_dict = {
            k: v for k, v in vars(self.config).items()
            if not k.startswith('_')
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        if self.accelerator is None or self.accelerator.is_main_process:
            logger.info(f"Final checkpoint saved to {final_dir}")
