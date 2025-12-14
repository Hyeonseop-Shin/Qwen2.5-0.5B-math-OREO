#!/bin/bash
# ============================================================================
# Enhanced SFT Training Pipeline
# ============================================================================
# This script runs the complete SFT training pipeline:
# 1. Download datasets
# 2. Format conversion
# 3. Quality filtering
# 4. Merge datasets
# 5. (Optional) Knowledge distillation with Qwen-7B
# 6. Train on 8 GPUs
# 7. Evaluate on GSM8K
#
# Usage:
#   ./run_sft.sh                    # Skip distillation (faster)
#   ./run_sft.sh --with-distillation # Include teacher distillation
#   ./run_sft.sh --target-size 100000 # Custom dataset size
# ============================================================================

set -e  # Exit on error

# Set OMP_NUM_THREADS to avoid torchrun warning
export OMP_NUM_THREADS=4

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ============================================================================
# Configuration
# ============================================================================
TARGET_SIZE=${TARGET_SIZE:-65000}
NUM_GPUS=${NUM_GPUS:-8}
OUTPUT_DIR=${OUTPUT_DIR:-"./checkpoints/sft"}
WITH_DISTILLATION=false
DISTILL_MAX_SAMPLES=${DISTILL_MAX_SAMPLES:-7473}
SKIP_DOWNLOAD=false
SKIP_TRAIN=false
EVAL_ONLY=false

# Training hyperparameters (can be overridden via environment variables)
LEARNING_RATE=${LEARNING_RATE:-1e-5}
BATCH_SIZE=${BATCH_SIZE:-2}
GRAD_ACCUM=${GRAD_ACCUM:-8}
EPOCHS=${EPOCHS:-3}
SAVE_STEPS=${SAVE_STEPS:-100}
MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen2.5-0.5B-Instruct"}
TRAIN_DATA=${TRAIN_DATA:-"sft/data/final/train.jsonl"}
VAL_DATA=${VAL_DATA:-""}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --with-distillation)
            WITH_DISTILLATION=true
            shift
            ;;
        --target-size)
            TARGET_SIZE="$2"
            shift 2
            ;;
        --num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --distill-samples)
            DISTILL_MAX_SAMPLES="$2"
            shift 2
            ;;
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --skip-train)
            SKIP_TRAIN=true
            shift
            ;;
        --eval-only)
            EVAL_ONLY=true
            shift
            ;;
        --help)
            echo "Usage: ./run_sft.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --with-distillation    Include Qwen-7B teacher distillation (slow)"
            echo "  --target-size N        Target dataset size (default: 65000)"
            echo "  --num-gpus N           Number of GPUs for training (default: 8)"
            echo "  --distill-samples N    Max samples for distillation (default: 7473)"
            echo "  --skip-download        Skip data download/preparation"
            echo "  --skip-train           Skip training, only evaluate"
            echo "  --eval-only            Only run evaluation"
            echo "  --help                 Show this help message"
            echo ""
            echo "Environment variables for hyperparameters:"
            echo "  LEARNING_RATE          Learning rate (default: 1e-5)"
            echo "  BATCH_SIZE             Batch size per GPU (default: 2)"
            echo "  GRAD_ACCUM             Gradient accumulation steps (default: 8)"
            echo "  EPOCHS                 Number of training epochs (default: 3)"
            echo "  SAVE_STEPS             Save checkpoint every N steps (default: 100)"
            echo "  MODEL_PATH             Base model path (default: Qwen/Qwen2.5-0.5B-Instruct)"
            echo "  TRAIN_DATA             Training data path"
            echo "  VAL_DATA               Validation data path"
            echo "  OUTPUT_DIR             Output directory (default: ./checkpoints/sft)"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ============================================================================
# Helper functions
# ============================================================================
print_header() {
    echo ""
    echo "============================================================================"
    echo "$1"
    echo "============================================================================"
}

print_step() {
    echo ""
    echo "[$1/$2] $3"
    echo "----------------------------------------------------------------------------"
}

check_gpu() {
    if ! command -v nvidia-smi &> /dev/null; then
        echo "ERROR: nvidia-smi not found. GPU required for training."
        exit 1
    fi

    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    echo "Detected $GPU_COUNT GPU(s)"

    if [ "$GPU_COUNT" -lt "$NUM_GPUS" ]; then
        echo "WARNING: Requested $NUM_GPUS GPUs but only $GPU_COUNT available"
        NUM_GPUS=$GPU_COUNT
    fi
}

# ============================================================================
# Main
# ============================================================================
print_header "Enhanced SFT Training Pipeline"

echo "Configuration:"
echo "  Target size: $TARGET_SIZE"
echo "  Num GPUs: $NUM_GPUS"
echo "  With distillation: $WITH_DISTILLATION"
if [ "$WITH_DISTILLATION" = true ]; then
    echo "  Distill samples: $DISTILL_MAX_SAMPLES"
fi

check_gpu

# Determine total steps
if [ "$EVAL_ONLY" = true ]; then
    TOTAL_STEPS=1
elif [ "$SKIP_TRAIN" = true ]; then
    TOTAL_STEPS=5
elif [ "$SKIP_DOWNLOAD" = true ]; then
    if [ "$WITH_DISTILLATION" = true ]; then
        TOTAL_STEPS=5  # distill + filter + merge + train + eval
    else
        TOTAL_STEPS=2
    fi
else
    if [ "$WITH_DISTILLATION" = true ]; then
        TOTAL_STEPS=8  # download + format + filter + distill + filter_replace + merge + train + eval
    else
        TOTAL_STEPS=5
    fi
fi

CURRENT_STEP=0

# ============================================================================
# Evaluation only mode
# ============================================================================
if [ "$EVAL_ONLY" = true ]; then
    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Evaluating on GSM8K (Multi-GPU)"

    CHECKPOINT="./checkpoints/sft/best"
    if [ ! -d "$CHECKPOINT" ]; then
        echo "ERROR: Checkpoint not found at $CHECKPOINT"
        exit 1
    fi

    python evaluate/evaluate_multigpu.py \
        --checkpoint "$CHECKPOINT" \
        --num-gpus "$NUM_GPUS"

    print_header "Pipeline Complete!"
    exit 0
fi

# ============================================================================
# Data preparation
# ============================================================================
if [ "$SKIP_DOWNLOAD" = false ]; then
    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Downloading datasets"
    python sft/data_preparation/download_datasets.py --target-size "$TARGET_SIZE"

    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Converting formats to <think>/<answer>"
    python sft/data_preparation/format_converters.py

    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Filtering low-quality samples"
    python sft/data_preparation/quality_filter.py
fi

# ============================================================================
# Knowledge distillation (optional)
# ============================================================================
if [ "$WITH_DISTILLATION" = true ]; then
    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Generating teacher traces with Qwen-3B (Multi-GPU)"
    echo "Using $NUM_GPUS GPUs in parallel..."
    python sft/knowledge_distillation/generate_traces_multigpu.py \
        --max-samples "$DISTILL_MAX_SAMPLES" \
        --num-gpus "$NUM_GPUS"

    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Filtering and replacing wrong traces with GSM8K data"
    python sft/knowledge_distillation/filter_and_replace.py --replace

    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Merging datasets (with distillation)"
    python sft/data_preparation/merge_datasets.py \
        --include-distilled \
        --target-size "$TARGET_SIZE"
else
    if [ "$SKIP_DOWNLOAD" = false ]; then
        CURRENT_STEP=$((CURRENT_STEP + 1))
        print_step $CURRENT_STEP $TOTAL_STEPS "Merging datasets"
        python sft/data_preparation/merge_datasets.py --target-size "$TARGET_SIZE"
    fi
fi

# ============================================================================
# Training
# ============================================================================
if [ "$SKIP_TRAIN" = false ]; then
    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Training on $NUM_GPUS GPUs"

    # Check if data exists
    if [ ! -f "sft/data/final/train.jsonl" ]; then
        echo "ERROR: Training data not found at sft/data/final/train.jsonl"
        echo "Please run data preparation first (remove --skip-download flag)"
        exit 1
    fi

    # Setup logging directories
    CHECKPOINT_NAME=$(basename "$OUTPUT_DIR")
    LOG_DIR="./logs/$CHECKPOINT_NAME"
    mkdir -p "$OUTPUT_DIR"
    mkdir -p "$LOG_DIR"

    # Save training config to both directories
    CONFIG_FILE="training_config.json"
    cat > "$OUTPUT_DIR/$CONFIG_FILE" << EOF
{
    "algorithm": "SFT",
    "timestamp": "$(date -Iseconds)",
    "model": {
        "base_model": "$MODEL_PATH"
    },
    "training": {
        "num_gpus": $NUM_GPUS,
        "batch_size_per_gpu": $BATCH_SIZE,
        "gradient_accumulation": $GRAD_ACCUM,
        "effective_batch_size": $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUM)),
        "epochs": $EPOCHS,
        "save_steps": $SAVE_STEPS
    },
    "hyperparameters": {
        "learning_rate": "$LEARNING_RATE"
    },
    "data": {
        "train_data": "$TRAIN_DATA",
        "val_data": "$VAL_DATA",
        "target_size": $TARGET_SIZE,
        "with_distillation": $WITH_DISTILLATION
    },
    "output": {
        "output_dir": "$OUTPUT_DIR",
        "log_dir": "$LOG_DIR"
    }
}
EOF
    cp "$OUTPUT_DIR/$CONFIG_FILE" "$LOG_DIR/$CONFIG_FILE"

    echo "Logs will be saved to:"
    echo "  - $OUTPUT_DIR/training.log"
    echo "  - $LOG_DIR/training.log"
    echo "Config saved to:"
    echo "  - $OUTPUT_DIR/$CONFIG_FILE"
    echo "  - $LOG_DIR/$CONFIG_FILE"

    # Build training command with hyperparameters
    TRAIN_CMD="torchrun --nproc_per_node=$NUM_GPUS sft/sft.py --output-dir $OUTPUT_DIR --epochs $EPOCHS --learning-rate $LEARNING_RATE --batch-size $BATCH_SIZE --grad-accum $GRAD_ACCUM --save-steps $SAVE_STEPS"

    if [ -n "$MODEL_PATH" ] && [ "$MODEL_PATH" != "Qwen/Qwen2.5-0.5B-Instruct" ]; then
        TRAIN_CMD="$TRAIN_CMD --model-path $MODEL_PATH"
    fi

    if [ -n "$TRAIN_DATA" ] && [ "$TRAIN_DATA" != "sft/data/final/train.jsonl" ]; then
        TRAIN_CMD="$TRAIN_CMD --train-data $TRAIN_DATA"
    fi

    if [ -n "$VAL_DATA" ]; then
        TRAIN_CMD="$TRAIN_CMD --val-data $VAL_DATA"
    fi

    # Run training with logs saved to both directories
    echo "Running: $TRAIN_CMD"
    eval $TRAIN_CMD 2>&1 | tee "$OUTPUT_DIR/training.log" "$LOG_DIR/training.log"

    # Clean up: remove training log from checkpoint dir (keep only in logs dir)
    rm -f "$OUTPUT_DIR/training.log"
    echo "Training complete. Log saved to: $LOG_DIR/training.log"

    # ============================================================================
    # Evaluation
    # ============================================================================
    CURRENT_STEP=$((CURRENT_STEP + 1))
    print_step $CURRENT_STEP $TOTAL_STEPS "Evaluating on GSM8K (Multi-GPU)"
    python evaluate/evaluate_multigpu.py \
        --checkpoint "$OUTPUT_DIR/best" \
        --num-gpus "$NUM_GPUS" 2>&1 | tee "$OUTPUT_DIR/eval.log" "$LOG_DIR/eval.log"

    # Clean up: remove eval log from checkpoint dir (keep only in logs dir)
    rm -f "$OUTPUT_DIR/eval.log"
    echo "Evaluation complete. Log saved to: $LOG_DIR/eval.log"
fi

# ============================================================================
# Done
# ============================================================================
print_header "Pipeline Complete!"

echo ""
echo "Results:"
echo "  Model checkpoint: $OUTPUT_DIR/best"
echo "  Training data: sft/data/final/train.jsonl"
echo "  Config: $OUTPUT_DIR/training_config.json"
echo "  Logs: $LOG_DIR/"
echo ""
