#!/bin/bash
# Multi-Process Trajectory Generation for Offline RL
# Runs multiple processes per GPU to maximize utilization (~23% per process)
# Used for both OREO and ILQL training

set -e

# Get the project root directory
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Default values
NUM_GPUS=${NUM_GPUS:-8}
PROCS_PER_GPU=${PROCS_PER_GPU:-4}
CHECKPOINT=${CHECKPOINT:-"$PROJECT_ROOT/checkpoints/sft/best"}
MAX_SAMPLES=${MAX_SAMPLES:-""}
NUM_TRAJECTORIES=${NUM_TRAJECTORIES:-16}
TEMPERATURE=${TEMPERATURE:-1.0}
TOP_P=${TOP_P:-0.95}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
OUTPUT_PATH=${OUTPUT_PATH:-""}  # Empty = let Python script generate path with naming convention
ADD_GROUND_TRUTH=${ADD_GROUND_TRUTH:-false}
DATASET_PATH=${DATASET_PATH:-""}

# Change to generate_trajectories directory
cd "$SCRIPT_DIR"

TOTAL_PROCS=$((NUM_GPUS * PROCS_PER_GPU))

echo "=================================================="
echo "Multi-Process Trajectory Generation"
echo "=================================================="
echo "Number of GPUs: $NUM_GPUS"
echo "Processes per GPU: $PROCS_PER_GPU"
echo "Total processes: $TOTAL_PROCS"
echo "Checkpoint: $CHECKPOINT"
echo "Max samples: ${MAX_SAMPLES:-'All (~7.5k)'}"
echo "Trajectories per problem: $NUM_TRAJECTORIES"
echo "Temperature: $TEMPERATURE"
echo "Top-p: $TOP_P"
echo "Max new tokens: $MAX_NEW_TOKENS"
echo "Add ground truth if none correct: $ADD_GROUND_TRUTH"
if [ -n "$DATASET_PATH" ]; then
    echo "Custom dataset: $DATASET_PATH"
fi
if [ -n "$OUTPUT_PATH" ]; then
    echo "Output path: $OUTPUT_PATH"
else
    echo "Output path: auto-generated (offline_dataset/{dataset}/{dataset}_temp{T}_topp{P}_traj{N}.jsonl)"
fi
echo "=================================================="

# Extract dataset name for logging
if [ -n "$DATASET_PATH" ]; then
    # Extract dataset name from path (e.g., metamath from metamath_similar_10k.jsonl)
    DATASET_BASENAME=$(basename "$DATASET_PATH" .jsonl)
    DATASET_NAME=$(echo "$DATASET_BASENAME" | cut -d'_' -f1)
else
    DATASET_NAME="gsm8k"
fi

# Setup logging directory
LOG_DIR="$PROJECT_ROOT/logs/generate_trajectories/$DATASET_NAME"
mkdir -p "$LOG_DIR"

# Generate log filename with parameters
TEMP_STR=$(echo "$TEMPERATURE" | tr '.' '')
TOPP_STR=$(echo "$TOP_P" | tr '.' '')
LOG_FILENAME="${DATASET_NAME}_temp${TEMP_STR}_topp${TOPP_STR}_traj${NUM_TRAJECTORIES}.log"
LOG_FILE="$LOG_DIR/$LOG_FILENAME"

echo "Log will be saved to: $LOG_FILE"
echo "=================================================="

# Build command
CMD="python generate_trajectories.py \
    --num_gpus $NUM_GPUS \
    --procs_per_gpu $PROCS_PER_GPU \
    --model_path $CHECKPOINT \
    --num_trajectories $NUM_TRAJECTORIES \
    --temperature $TEMPERATURE \
    --top_p $TOP_P \
    --max_new_tokens $MAX_NEW_TOKENS"

# Add optional arguments
if [ -n "$OUTPUT_PATH" ]; then
    CMD="$CMD --output_path $OUTPUT_PATH"
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

if [ "$ADD_GROUND_TRUTH" = "true" ]; then
    CMD="$CMD --add-ground-truth"
fi

if [ -n "$DATASET_PATH" ]; then
    CMD="$CMD --dataset_path $DATASET_PATH"
fi

# Run generation
echo "Running: $CMD"
echo ""

eval $CMD 2>&1 | tee "$LOG_FILE"

echo ""
echo "Generation complete. Log saved to: $LOG_FILE"
