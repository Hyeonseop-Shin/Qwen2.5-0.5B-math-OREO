"""
ILQL Model with Q and V Heads.

Wraps a base Qwen language model with Q-heads and V-head for ILQL training.
Q-heads output Q(s,a) values for each token in the vocabulary.
V-head outputs V(s) state values.
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


# =============================================================================
# Model Output
# =============================================================================

@dataclass
class ILQLModelOutput:
    """Output from ILQL model forward pass."""
    logits: torch.Tensor                      # [batch, seq_len, vocab_size] or None if return_logits=False
    q1_values: Optional[torch.Tensor] = None  # [batch, seq_len, vocab_size]
    q2_values: Optional[torch.Tensor] = None  # [batch, seq_len, vocab_size] (if two_qs)
    v_values: Optional[torch.Tensor] = None   # [batch, seq_len]
    hidden_states: Optional[tuple] = None
    last_hidden_state: Optional[torch.Tensor] = None  # [batch, seq_len, hidden_size] for memory-efficient log_prob


# =============================================================================
# Q-Head
# =============================================================================

class QHead(nn.Module):
    """
    Q-head that outputs Q-values for each token in vocabulary.

    Maps hidden states to Q(s,a) values where 'a' is any possible token.
    Output shape: [batch, seq_len, vocab_size] or [batch, seq_len] if action_indices provided
    """

    def __init__(self, hidden_size: int, vocab_size: int, init_std: float = 0.02):
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self._initialize_weights(init_std)

    def _initialize_weights(self, std: float):
        """Initialize weights with small normal distribution."""
        nn.init.normal_(self.linear.weight, std=std)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        action_indices: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute Q-values from hidden states.

        Args:
            hidden_states: [batch, seq_len, hidden_size]
            action_indices: Optional [batch, seq_len] - if provided, only compute Q at these indices
                           This is memory-efficient for large vocab (151k)

        Returns:
            If action_indices is None: Q-values [batch, seq_len, vocab_size]
            If action_indices provided: Q-values [batch, seq_len] (only at action positions)
        """
        if action_indices is None:
            # Full computation (memory intensive for large vocab)
            return self.linear(hidden_states)

        # Memory-efficient: Q(s,a) = h @ W[a] + b[a]
        # Instead of computing h @ W for all vocab, compute only at action indices
        batch_size, seq_len, _ = hidden_states.shape

        # Get the weight rows and bias values for the specific actions
        # action_indices: [batch, seq_len]
        # W: [vocab_size, hidden_size], b: [vocab_size]
        W = self.linear.weight  # [vocab_size, hidden_size]
        b = self.linear.bias    # [vocab_size]

        # Clamp action indices to valid range
        safe_actions = action_indices.clamp(min=0, max=self.vocab_size - 1)

        # Gather weights for specific actions: [batch, seq_len, hidden_size]
        W_selected = W[safe_actions]  # Advanced indexing: [batch, seq_len, hidden_size]

        # Gather biases for specific actions: [batch, seq_len]
        b_selected = b[safe_actions]  # [batch, seq_len]

        # Compute Q = sum(h * W_a) + b_a for each position
        # hidden_states: [batch, seq_len, hidden_size]
        # W_selected: [batch, seq_len, hidden_size]
        q_values = (hidden_states * W_selected).sum(dim=-1) + b_selected

        return q_values


# =============================================================================
# V-Head
# =============================================================================

class VHead(nn.Module):
    """
    V-head that outputs state values V(s).

    Maps hidden states to scalar state values.
    Output shape: [batch, seq_len]
    """

    def __init__(self, hidden_size: int, init_std: float = 0.02):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)
        self._initialize_weights(init_std)

    def _initialize_weights(self, std: float):
        """Initialize weights with small normal distribution."""
        nn.init.normal_(self.linear.weight, std=std)
        nn.init.zeros_(self.linear.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Compute V-values from hidden states.

        Args:
            hidden_states: [batch, seq_len, hidden_size]

        Returns:
            V-values: [batch, seq_len]
        """
        return self.linear(hidden_states).squeeze(-1)


# =============================================================================
# ILQL Model
# =============================================================================

class QwenWithQVHeads(nn.Module):
    """
    Qwen model with Q-heads and V-head for ILQL training.

    Architecture:
    - Base LM: Qwen2.5-0.5B
    - Q1 Head: Linear(hidden_size, vocab_size) for Q(s,a)
    - Q2 Head: Linear(hidden_size, vocab_size) for double Q-learning (optional)
    - V Head: Linear(hidden_size, 1) for V(s)

    The Q-heads predict Q-values for every possible next token (action),
    enabling proper Q-learning over the token vocabulary.
    """

    def __init__(
        self,
        base_model: nn.Module,
        two_qs: bool = True,
        init_std: float = 0.02
    ):
        super().__init__()
        self.model = base_model
        self.config = base_model.config
        self.two_qs = two_qs

        hidden_size = base_model.config.hidden_size
        vocab_size = base_model.config.vocab_size

        # Q-heads (predict Q-value for each possible action/token)
        self.q1_head = QHead(hidden_size, vocab_size, init_std)
        if two_qs:
            self.q2_head = QHead(hidden_size, vocab_size, init_std)
        else:
            self.q2_head = None

        # V-head (predict state value)
        self.v_head = VHead(hidden_size, init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_q: bool = True,
        return_v: bool = True,
        return_logits: bool = True,
        output_hidden_states: bool = False,
        action_indices: Optional[torch.Tensor] = None,
        **kwargs
    ) -> ILQLModelOutput:
        """
        Forward pass through the model.

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]
            return_q: Whether to compute Q-values
            return_v: Whether to compute V-values
            return_logits: Whether to compute logits (set False to save memory)
            output_hidden_states: Whether to return all hidden states
            action_indices: Optional [batch, seq_len] - for memory-efficient Q computation
                           If provided, Q outputs are [batch, seq_len] instead of [batch, seq_len, vocab]

        Returns:
            ILQLModelOutput with logits, q_values, v_values
        """
        # Need hidden states for Q/V heads
        need_hidden = return_q or return_v

        # If we don't need logits and only need hidden states, use transformer directly
        if not return_logits and need_hidden:
            # Access the underlying transformer model to avoid computing logits
            # Qwen2 uses model.model for the transformer
            transformer = getattr(self.model, 'model', self.model)
            outputs = transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
                **kwargs
            )
            result = ILQLModelOutput(
                logits=None,
                hidden_states=outputs.hidden_states if output_hidden_states else None
            )
            last_hidden = outputs.last_hidden_state
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=need_hidden or output_hidden_states,
                return_dict=True,
                **kwargs
            )
            result = ILQLModelOutput(
                logits=outputs.logits if return_logits else None,
                hidden_states=outputs.hidden_states if output_hidden_states else None
            )
            last_hidden = outputs.hidden_states[-1] if need_hidden and outputs.hidden_states else None

        if need_hidden and last_hidden is not None:
            # Always set last_hidden_state for memory-efficient policy loss computation
            result.last_hidden_state = last_hidden

            if return_q:
                result.q1_values = self.q1_head(last_hidden, action_indices)
                if self.two_qs and self.q2_head is not None:
                    result.q2_values = self.q2_head(last_hidden, action_indices)

            if return_v:
                result.v_values = self.v_head(last_hidden)

        return result

    def get_q_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Get Q-values only (more efficient for Q-loss computation)."""
        output = self.forward(
            input_ids, attention_mask,
            return_q=True, return_v=False
        )
        return output.q1_values, output.q2_values

    def get_v_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get V-values only."""
        output = self.forward(
            input_ids, attention_mask,
            return_q=False, return_v=True
        )
        return output.v_values

    # =========================================================================
    # Generation (uses base model)
    # =========================================================================

    def generate(self, *args, **kwargs):
        """Generate sequences using the base model."""
        return self.model.generate(*args, **kwargs)

    # =========================================================================
    # Gradient Checkpointing
    # =========================================================================

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing on the base model."""
        self.model.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing on the base model."""
        self.model.gradient_checkpointing_disable()

    # =========================================================================
    # Embeddings
    # =========================================================================

    def get_input_embeddings(self):
        """Get input embeddings from base model."""
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        """Set input embeddings on base model."""
        self.model.set_input_embeddings(value)

    def get_lm_head(self):
        """Get the language model head (lm_head) for memory-efficient log_prob computation."""
        return self.model.lm_head

    # =========================================================================
    # Saving and Loading
    # =========================================================================

    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Save the model to a directory.

        Saves:
        - Base model weights
        - Q and V head weights (ilql_heads.pt)
        - Configuration metadata
        """
        self.model.save_pretrained(save_directory, **kwargs)

        # Save Q and V heads
        heads_path = os.path.join(save_directory, "ilql_heads.pt")
        heads_state = {
            "q1_head": self.q1_head.state_dict(),
            "v_head": self.v_head.state_dict(),
            "two_qs": self.two_qs,
        }
        if self.two_qs and self.q2_head is not None:
            heads_state["q2_head"] = self.q2_head.state_dict()

        torch.save(heads_state, heads_path)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        two_qs: bool = True,
        **kwargs
    ) -> "QwenWithQVHeads":
        """
        Load a QwenWithQVHeads from a pretrained checkpoint.

        Args:
            pretrained_model_name_or_path: Path to checkpoint directory
            two_qs: Whether to use double Q-learning
            **kwargs: Additional arguments for AutoModelForCausalLM.from_pretrained

        Returns:
            QwenWithQVHeads model with loaded weights
        """
        base_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            **kwargs
        )

        model = cls(base_model, two_qs=two_qs)

        # Load Q/V heads if they exist
        heads_path = os.path.join(pretrained_model_name_or_path, "ilql_heads.pt")
        if os.path.exists(heads_path):
            heads_state = torch.load(heads_path, map_location="cpu")
            model.q1_head.load_state_dict(heads_state["q1_head"])
            model.v_head.load_state_dict(heads_state["v_head"])
            if heads_state.get("two_qs") and "q2_head" in heads_state:
                if model.q2_head is not None:
                    model.q2_head.load_state_dict(heads_state["q2_head"])

        return model

    # =========================================================================
    # Parameter Groups for Different Learning Rates
    # =========================================================================

    def get_parameter_groups(
        self,
        base_lr: float,
        q_head_lr: float,
        v_head_lr: float,
        weight_decay: float = 0.01
    ) -> List[Dict[str, Any]]:
        """
        Get parameter groups with different learning rates.

        Args:
            base_lr: Learning rate for base model parameters
            q_head_lr: Learning rate for Q-head parameters
            v_head_lr: Learning rate for V-head parameters
            weight_decay: Weight decay coefficient

        Returns:
            List of parameter group dictionaries for optimizer
        """
        # Base model parameters
        param_groups = [
            {
                "params": self.model.parameters(),
                "lr": base_lr,
                "weight_decay": weight_decay,
            },
            # Q1 head
            {
                "params": self.q1_head.parameters(),
                "lr": q_head_lr,
                "weight_decay": weight_decay,
            },
            # V head
            {
                "params": self.v_head.parameters(),
                "lr": v_head_lr,
                "weight_decay": weight_decay,
            },
        ]

        # Q2 head (if using double Q-learning)
        if self.two_qs and self.q2_head is not None:
            param_groups.append({
                "params": self.q2_head.parameters(),
                "lr": q_head_lr,
                "weight_decay": weight_decay,
            })

        return param_groups

    def get_q_head_parameters(self):
        """Get parameters of Q-heads for separate optimization."""
        params = list(self.q1_head.parameters())
        if self.two_qs and self.q2_head is not None:
            params.extend(self.q2_head.parameters())
        return params

    def get_v_head_parameters(self):
        """Get parameters of V-head for separate optimization."""
        return list(self.v_head.parameters())

    def get_base_model_parameters(self):
        """Get parameters of the base model."""
        return self.model.parameters()


# =============================================================================
# Model Creation Helper
# =============================================================================

def create_ilql_model(
    model_path: str,
    two_qs: bool = True,
    torch_dtype: torch.dtype = torch.float32,
    attn_implementation: str = "eager",
    trust_remote_code: bool = True,
    gradient_checkpointing: bool = True
) -> QwenWithQVHeads:
    """
    Create an ILQL model with Q and V heads.

    Args:
        model_path: Path to base model checkpoint
        two_qs: Whether to use double Q-learning
        torch_dtype: Model dtype (float32 or float16)
        attn_implementation: Attention implementation ("eager" for PyTorch 1.12)
        trust_remote_code: Whether to trust remote code
        gradient_checkpointing: Whether to enable gradient checkpointing

    Returns:
        QwenWithQVHeads model ready for training
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code
    )

    model = QwenWithQVHeads(base_model, two_qs=two_qs)

    # Convert Q and V heads to same dtype as base model
    if torch_dtype != torch.float32:
        model.q1_head = model.q1_head.to(torch_dtype)
        if model.q2_head is not None:
            model.q2_head = model.q2_head.to(torch_dtype)
        model.v_head = model.v_head.to(torch_dtype)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model


def create_target_model(
    model_path: str,
    two_qs: bool = True,
    torch_dtype: torch.dtype = torch.float32,
    attn_implementation: str = "eager",
    trust_remote_code: bool = True
) -> QwenWithQVHeads:
    """
    Create a frozen target model for stable Q-targets.

    The target model is used to compute TD targets and is updated
    via Polyak averaging during training.

    Args:
        model_path: Path to base model checkpoint
        two_qs: Whether to use double Q-learning
        torch_dtype: Model dtype
        attn_implementation: Attention implementation
        trust_remote_code: Whether to trust remote code

    Returns:
        Frozen QwenWithQVHeads model for target computation
    """
    # Create target model with same dtype as main model
    model = create_ilql_model(
        model_path=model_path,
        two_qs=two_qs,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        gradient_checkpointing=False  # No checkpointing for target
    )

    # Freeze all parameters
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return model
