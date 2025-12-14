"""
Knowledge Distillation Configuration.

Settings for teacher model and trace generation.
"""

import os
from dataclasses import dataclass
from typing import Optional


# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISTILLED_DIR = os.path.join(BASE_DIR, "data", "distilled")


@dataclass
class DistillationConfig:
    """
    Configuration for knowledge distillation.

    Args:
        teacher_model: HuggingFace model name for teacher
        teacher_dtype: Data type for teacher model ("float16" or "float32")
        device: Device to run teacher on
        num_generations: Number of traces to generate per problem
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        max_tokens: Maximum tokens to generate
        batch_size: Batch size for generation
    """

    # Teacher model settings
    # Note: Using 3B model due to FP16 stability issues with 7B on older PyTorch
    teacher_model: str = "Qwen/Qwen2.5-3B-Instruct"
    teacher_dtype: str = "float16"
    device: str = "cuda:0"

    # Generation settings
    num_generations: int = 3
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    max_tokens: int = 1024

    # Batch settings
    batch_size: int = 1  # Keep small for 7B model

    # Verification
    verify_answers: bool = True

    # Paths
    output_path: str = os.path.join(DISTILLED_DIR, "teacher_traces.jsonl")

    # Attention implementation for PyTorch 1.12 compatibility
    attn_implementation: str = "eager"

    def __post_init__(self):
        """Ensure output directory exists."""
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)


# System prompt for teacher to generate detailed reasoning
TEACHER_SYSTEM_PROMPT = """You are an expert math tutor. Solve problems with extremely detailed step-by-step reasoning.

For each step:
1. State what you're calculating and why
2. Show the arithmetic clearly
3. Explain the logic connecting steps

IMPORTANT: You must use this exact format:
<think>
Step 1: [explanation of what we're doing]
[calculation]

Step 2: [explanation of what we're doing]
[calculation]

... (continue with all necessary steps)
</think>
#### [final numerical answer only, no units or explanation]"""
