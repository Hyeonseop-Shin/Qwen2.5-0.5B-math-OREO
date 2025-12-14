#!/bin/bash
# Run knowledge distillation on single GPU
# Qwen-7B requires ~14GB VRAM in FP16

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "Knowledge Distillation with Qwen-7B"
echo "=============================================="
echo ""

# Default settings
NUM_GENERATIONS=${NUM_GENERATIONS:-3}
MAX_SAMPLES=${MAX_SAMPLES:-}
TEMPERATURE=${TEMPERATURE:-0.7}
DEVICE=${DEVICE:-"cuda:0"}

# Show settings
echo "Settings:"
echo "  Num generations: $NUM_GENERATIONS"
echo "  Max samples: ${MAX_SAMPLES:-all}"
echo "  Temperature: $TEMPERATURE"
echo "  Device: $DEVICE"
echo ""

# Check GPU memory
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | while read mem; do
    echo "Available GPU memory: ${mem} MB"
    if [ "$mem" -lt 14000 ]; then
        echo "WARNING: Qwen-7B requires ~14GB VRAM. You may encounter OOM errors."
    fi
done
echo ""

# Build command
CMD="python knowledge_distillation/generate_traces.py"
CMD="$CMD --num-generations $NUM_GENERATIONS"
CMD="$CMD --temperature $TEMPERATURE"
CMD="$CMD --device $DEVICE"

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max-samples $MAX_SAMPLES"
fi

# Run
echo "Running: $CMD"
echo ""

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} $CMD

echo ""
echo "Done!"
