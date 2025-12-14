"""
Teacher Model Wrapper.

Provides interface for Qwen-7B teacher model for knowledge distillation.
"""

import os
import sys
import re
import logging
from typing import Optional, List, Dict, Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers
import warnings

# Suppress transformers warnings and loading messages
transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*checkpoint.*")
warnings.filterwarnings("ignore", message=".*shard.*")

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge_distillation.config import DistillationConfig, TEACHER_SYSTEM_PROMPT


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


class TeacherModel:
    """
    Wrapper for Qwen-7B teacher model.

    Generates detailed step-by-step reasoning traces for math problems.
    """

    def __init__(
        self,
        config: Optional[DistillationConfig] = None,
    ):
        """
        Initialize teacher model.

        Args:
            config: DistillationConfig with model settings
        """
        self.config = config or DistillationConfig()
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def load(self, verbose: bool = True):
        """Load model and tokenizer."""
        if self._loaded:
            return

        if verbose:
            logger.info(f"Loading teacher model: {self.config.teacher_model}")
            logger.info(f"Device: {self.config.device}")
            logger.info(f"Dtype: {self.config.teacher_dtype}")

        # Determine dtype
        dtype = torch.float16 if self.config.teacher_dtype == "float16" else torch.float32

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.teacher_model,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.teacher_model,
            torch_dtype=dtype,
            attn_implementation=self.config.attn_implementation,
            trust_remote_code=True,
            device_map=self.config.device,
        )

        self.model.eval()
        self._loaded = True

        # Log memory usage
        if verbose and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"GPU memory allocated: {allocated:.2f} GB")

    def unload(self):
        """Unload model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        self._loaded = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Teacher model unloaded")

    def _prepare_prompt(self, question: str) -> str:
        """Prepare prompt using chat template."""
        messages = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def _extract_response(self, full_text: str, prompt: str) -> str:
        """Extract just the generated response from full text."""
        # Remove prompt from the beginning
        if full_text.startswith(prompt):
            response = full_text[len(prompt):]
        else:
            # Find where generation starts
            response = full_text

        # Clean up
        response = response.strip()

        # Remove any trailing special tokens
        for token in ['<|im_end|>', '<|endoftext|>', '</s>']:
            if response.endswith(token):
                response = response[:-len(token)].strip()

        return response

    def _extract_answer_from_response(self, response: str) -> Optional[str]:
        """Extract numerical answer from response."""
        # Look for #### format first (primary format)
        match = re.search(r'####\s*(\S+)', response)
        if match:
            answer = match.group(1).strip()
            answer = answer.replace(',', '')
            return answer

        # Fallback: Look for <answer>...</answer> tags (legacy format)
        match = re.search(r'<answer>\s*([^<]+?)\s*</answer>', response, re.DOTALL)
        if match:
            answer = match.group(1).strip()
            answer = answer.replace(',', '')
            return answer

        return None

    def _extract_reasoning_from_response(self, response: str) -> Optional[str]:
        """Extract reasoning from response."""
        # Look for <think>...</think> tags
        match = re.search(r'<think>\s*(.*?)\s*</think>', response, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    @torch.no_grad()
    def generate_trace(
        self,
        question: str,
        num_generations: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Generate reasoning traces for a question.

        Args:
            question: Math problem to solve
            num_generations: Number of traces to generate

        Returns:
            List of dicts with keys: response, reasoning, answer
        """
        if not self._loaded:
            self.load()

        prompt = self._prepare_prompt(question)

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
        ).to(self.config.device)

        traces = []

        for _ in range(num_generations):
            # Generate with proper temperature handling
            # Use do_sample only when temperature > 0
            do_sample = self.config.temperature > 0

            gen_kwargs = {
                "max_new_tokens": self.config.max_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }

            if do_sample:
                gen_kwargs.update({
                    "do_sample": True,
                    "temperature": self.config.temperature,
                    "top_p": self.config.top_p,
                    "top_k": self.config.top_k,
                })
            else:
                gen_kwargs["do_sample"] = False

            outputs = self.model.generate(
                **inputs,
                **gen_kwargs,
            )

            # Decode
            full_text = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
            response = self._extract_response(full_text, prompt)

            # Extract components
            reasoning = self._extract_reasoning_from_response(response)
            answer = self._extract_answer_from_response(response)

            traces.append({
                "response": response,
                "reasoning": reasoning,
                "answer": answer,
            })

            # Debug: log if parsing failed
            if not reasoning or not answer:
                logger.debug(f"Parsing failed for trace. Response preview: {response[:500] if response else 'None'}...")

        return traces

    def generate_and_select_best(
        self,
        question: str,
        ground_truth: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Generate multiple traces and select the best one.

        Selection criteria:
        1. If ground_truth provided: Select correct answer with best reasoning
        2. Otherwise: Select trace with longest, most structured reasoning

        Args:
            question: Math problem to solve
            ground_truth: Expected answer for verification

        Returns:
            Best trace dict, or None if all failed
        """
        traces = self.generate_trace(
            question,
            num_generations=self.config.num_generations,
        )

        if not traces:
            return None

        # Score each trace
        scored_traces = []
        for trace in traces:
            score = 0
            reasoning = trace.get("reasoning", "")
            answer = trace.get("answer", "")

            # Must have both reasoning and answer
            if not reasoning or not answer:
                continue

            # Check correctness if ground truth provided
            if ground_truth:
                if self._answers_match(answer, ground_truth):
                    score += 1000  # High bonus for correct answer

            # Score reasoning quality
            score += min(len(reasoning), 2000) / 100  # Length up to 2000 chars
            score += reasoning.count("Step") * 5  # Explicit steps
            score += reasoning.count("\n\n") * 2  # Paragraph structure

            scored_traces.append((score, trace))

        if not scored_traces:
            return None

        # Select highest scored
        scored_traces.sort(key=lambda x: x[0], reverse=True)
        return scored_traces[0][1]

    def _answers_match(self, predicted: str, ground_truth: str) -> bool:
        """Check if predicted answer matches ground truth."""
        if not predicted or not ground_truth:
            return False

        # Normalize both
        pred = predicted.strip().replace(',', '').lower()
        gt = ground_truth.strip().replace(',', '').lower()

        # Direct match
        if pred == gt:
            return True

        # Try numeric comparison
        try:
            pred_num = float(pred)
            gt_num = float(gt)
            return abs(pred_num - gt_num) < 0.001
        except ValueError:
            pass

        return False


def test_teacher_model():
    """Test the teacher model with a simple problem."""
    config = DistillationConfig(
        num_generations=2,
        temperature=0.7,
    )

    teacher = TeacherModel(config)

    question = "If a store has 24 apples and sells 3/4 of them, how many apples are left?"
    ground_truth = "6"

    logger.info(f"Question: {question}")
    logger.info(f"Ground truth: {ground_truth}")

    best_trace = teacher.generate_and_select_best(question, ground_truth)

    if best_trace:
        logger.info(f"\nBest trace:")
        logger.info(f"Answer: {best_trace['answer']}")
        logger.info(f"Reasoning:\n{best_trace['reasoning']}")
    else:
        logger.info("Failed to generate valid trace")

    teacher.unload()


if __name__ == "__main__":
    test_teacher_model()
