"""
OREO Model with Value Head.

Wraps a base language model with an optional critic value head
for estimating trajectory values V(s).
"""

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


# =============================================================================
# Model Output
# =============================================================================

@dataclass
class OREOModelOutput:
    """Output from OREO model forward pass."""
    logits: torch.Tensor                    # [batch, seq_len, vocab_size]
    value: Optional[torch.Tensor] = None    # [batch] if value head is used
    hidden_states: Optional[tuple] = None   # Optional hidden states


# =============================================================================
# Value Head
# =============================================================================

class ValueHead(nn.Module):
    """
    MLP value head for predicting trajectory values.

    Architecture: hidden_size → 256 → 1
    Compact design for memory efficiency.
    """

    def __init__(self, hidden_size: int, init_std: float = 0.02, dropout: float = 0.1):
        super().__init__()

        # MLP layers: 896 → 256 → 1 (compact for memory)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

        self._initialize_weights(init_std)

    def _initialize_weights(self, std: float):
        """Initialize weights with small values for stable training."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                nn.init.zeros_(module.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute value from hidden states."""
        return self.mlp(hidden_states).squeeze(-1)


# =============================================================================
# OREO Model
# =============================================================================

class QwenWithValueHead(nn.Module):
    """
    Qwen model with optional value head for OREO training.

    The value head maps the last hidden state to a scalar value V(s),
    used in Soft Bellman optimization to predict trajectory rewards.
    """

    def __init__(
        self,
        base_model: nn.Module,
        use_value_head: bool = True,
        value_head_init_std: float = 0.02
    ):
        super().__init__()
        self.model = base_model
        self.use_value_head = use_value_head
        self.config = base_model.config

        if use_value_head:
            hidden_size = base_model.config.hidden_size
            self.value_head = ValueHead(hidden_size, value_head_init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_value: bool = True,
        output_hidden_states: Optional[bool] = None,
        **kwargs
    ) -> OREOModelOutput:
        """
        Forward pass through the model.

        Args:
            input_ids: Input token IDs [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            labels: Labels for language modeling loss (optional)
            return_value: Whether to compute and return value estimates
            output_hidden_states: Whether to return hidden states

        Returns:
            OREOModelOutput with logits and optionally value estimates
        """
        need_hidden_states = return_value and self.use_value_head

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=need_hidden_states or output_hidden_states,
            use_cache=False,  # Required for gradient checkpointing
            return_dict=True,
            **kwargs
        )

        # Extract logits first
        logits = outputs.logits

        # Compute value from last hidden state if needed
        value = None
        if return_value and self.use_value_head:
            # Only keep last layer hidden state, immediately delete the rest
            last_hidden = outputs.hidden_states[-1]
            value = self._compute_value(last_hidden, attention_mask)
            del last_hidden

        # Clear hidden states from memory (they're huge - all layers)
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            del outputs.hidden_states

        result = OREOModelOutput(
            logits=logits,
            hidden_states=None,  # Don't keep hidden states to save memory
            value=value
        )

        del outputs
        return result

    def _compute_value(
        self,
        last_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Compute value from last hidden state at final token position."""
        last_token_hidden = self._get_last_token_hidden(
            last_hidden, attention_mask
        )
        return self.value_head(last_token_hidden)

    def _get_last_token_hidden(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Get hidden states at the last non-padding position."""
        if attention_mask is not None:
            seq_lengths = attention_mask.sum(dim=1) - 1
            batch_size = hidden_states.size(0)
            hidden_size = hidden_states.size(-1)

            last_positions = seq_lengths.unsqueeze(-1).unsqueeze(-1)
            last_positions = last_positions.expand(-1, -1, hidden_size)
            return hidden_states.gather(1, last_positions).squeeze(1)
        else:
            return hidden_states[:, -1, :]

    # =========================================================================
    # Generation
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

    # =========================================================================
    # Saving and Loading
    # =========================================================================

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save the model to a directory."""
        self.model.save_pretrained(save_directory, **kwargs)

        if self.use_value_head:
            self._save_value_head(save_directory)

    def _save_value_head(self, save_directory: str):
        """Save value head weights separately."""
        value_head_path = os.path.join(save_directory, "value_head.pt")
        torch.save(self.value_head.state_dict(), value_head_path)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        base_model_class,
        use_value_head: bool = True,
        **kwargs
    ) -> "QwenWithValueHead":
        """Load a QwenWithValueHead from a pretrained checkpoint."""
        base_model = base_model_class.from_pretrained(
            pretrained_model_name_or_path,
            **kwargs
        )

        model = cls(base_model, use_value_head=use_value_head)

        if use_value_head:
            cls._load_value_head(model, pretrained_model_name_or_path)

        return model

    @staticmethod
    def _load_value_head(model: "QwenWithValueHead", checkpoint_dir: str):
        """Load value head weights from checkpoint."""
        value_head_path = os.path.join(checkpoint_dir, "value_head.pt")
        if os.path.exists(value_head_path):
            model.value_head.load_state_dict(
                torch.load(value_head_path, map_location="cpu")
            )

    # =========================================================================
    # Parameter Access
    # =========================================================================

    def get_value_head_parameters(self):
        """Get parameters of the value head for separate optimization."""
        if self.use_value_head:
            return self.value_head.parameters()
        return []

    def get_base_model_parameters(self):
        """Get parameters of the base model."""
        return self.model.parameters()


# =============================================================================
# Model Creation
# =============================================================================

def create_oreo_model(
    model_path: str,
    use_value_head: bool = True,
    torch_dtype: torch.dtype = torch.float32,
    attn_implementation: str = "eager",
    trust_remote_code: bool = True,
    gradient_checkpointing: bool = True
) -> QwenWithValueHead:
    """
    Create an OREO model with value head.

    Args:
        model_path: Path to base model checkpoint
        use_value_head: Whether to add value head
        torch_dtype: Model dtype (float32 or float16)
        attn_implementation: Attention implementation ("eager" for PyTorch 1.12)
        trust_remote_code: Whether to trust remote code
        gradient_checkpointing: Whether to enable gradient checkpointing

    Returns:
        QwenWithValueHead model
    """
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code
    )

    model = QwenWithValueHead(base_model, use_value_head=use_value_head)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model
