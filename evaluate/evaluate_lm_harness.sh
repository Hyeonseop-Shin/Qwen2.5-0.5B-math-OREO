#!/bin/bash
# Evaluate OREO checkpoints using EleutherAI's lm-evaluation-harness
# Usage: ./evaluate_lm_harness.sh [CHECKPOINT_PATH] [TASKS] [NUM_FEWSHOT] [LIMIT]
#
# Examples:
#   ./evaluate_lm_harness.sh                                    # Evaluate final checkpoint on gsm8k
#   ./evaluate_lm_harness.sh ./checkpoints/oreo/checkpoint-e3b5605
#   ./evaluate_lm_harness.sh ./checkpoints/oreo/checkpoint-final gsm8k_cot 8
#   ./evaluate_lm_harness.sh ./checkpoints/oreo/checkpoint-final gsm8k_cot 8 100  # limit to 100 samples
#
# WARNING: lm_eval requires PyTorch 2.x which conflicts with training environment (PyTorch 1.12).
#          Make sure to restore PyTorch 1.12.1 after using this script if you need to train.

set -e

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate allganize

# System prompt for math reasoning (matches training format)
SYSTEM_PROMPT="You are a math problem solver. Follow these steps:
1. Solve the problem inside <think> tags.
2. Break down the solution into numbered steps (1., 2., etc.).
3. Write out every calculation explicitly (e.g., 2 + 3 = 5).
4. Output the final numerical answer after #### following the </think> tag.
Output format: <think>reasoning</think>
#### Number"

# Configuration
DEFAULT_CHECKPOINT="/home/hsshin/allganize/checkpoints/oreo/checkpoint-final"
CHECKPOINT="${1:-$DEFAULT_CHECKPOINT}"
TASKS="${2:-gsm8k_cot}"
NUM_FEWSHOT="${3:-8}"  # 8-shot is standard for gsm8k_cot
LIMIT="${4:-}"  # Empty means all samples
OUTPUT_DIR="/home/hsshin/allganize/checkpoints/oreo/lm_harness_results"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Get checkpoint name for output file
CKPT_NAME=$(basename "$CHECKPOINT")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_PATH="${OUTPUT_DIR}/${CKPT_NAME}_${TASKS}_${TIMESTAMP}"

echo "=============================================="
echo "LM Evaluation Harness - GSM8K Evaluation"
echo "=============================================="
echo "Checkpoint: ${CHECKPOINT}"
echo "Tasks: ${TASKS}"
echo "Num fewshot: ${NUM_FEWSHOT}"
echo "Limit: ${LIMIT:-all}"
echo "Output: ${OUTPUT_PATH}"
echo "Chat template: enabled"
echo "System prompt: enabled (math solver)"
echo "Fewshot as multiturn: enabled"
echo "=============================================="

# Check if lm_eval is installed
if ! command -v lm_eval &> /dev/null; then
    echo "ERROR: lm_eval not found."
    echo "Install with: pip install lm_eval"
    echo "WARNING: This will upgrade PyTorch to 2.x, breaking training scripts."
    exit 1
fi

# Build limit argument
LIMIT_ARG=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARG="--limit ${LIMIT}"
    echo "WARNING: --limit is for testing only. Real metrics should not use limit."
fi

# Run evaluation
# Using hf backend for local HuggingFace models
# --apply_chat_template uses the model's chat template
# --system_instruction adds the system prompt as prefix
# --fewshot_as_multiturn treats each few-shot example as separate conversation turn
lm_eval \
    --model hf \
    --model_args "pretrained=${CHECKPOINT},dtype=float16,trust_remote_code=True" \
    --tasks "${TASKS}" \
    --num_fewshot "${NUM_FEWSHOT}" \
    --apply_chat_template \
    --system_instruction "${SYSTEM_PROMPT}" \
    --fewshot_as_multiturn \
    --device cuda \
    --batch_size auto \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    ${LIMIT_ARG}

echo ""
echo "=============================================="
echo "Evaluation Complete!"
echo "=============================================="
echo "Results saved to: ${OUTPUT_PATH}"
echo "=============================================="
