#!/bin/bash
# OREO Phase 2: Training Launch Script
# Multi-GPU training with accelerate for 4-8x A5000 GPUs

set -e

# Get the project root directory (parent of algorithms/OREO)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Default values (use absolute paths)
NUM_GPUS=${NUM_GPUS:-4}
CHECKPOINT=${CHECKPOINT:-"$PROJECT_ROOT/checkpoints/sft/best"}
OFFLINE_DATA_PATH=${OFFLINE_DATA_PATH:-"$SCRIPT_DIR/offline_dataset.jsonl"}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-32}
LEARNING_RATE=${LEARNING_RATE:-5e-6}      # Lower LR to prevent mode collapse
VALUE_HEAD_LR=${VALUE_HEAD_LR:-5e-5}      # Separate LR for value head
BETA=${BETA:-0.1}                          # Optimal beta based on research (was 0.5)
KL_COEF=${KL_COEF:-0.1}                   # KL penalty coefficient
POLICY_LOSS_WEIGHT=${POLICY_LOSS_WEIGHT:-0.1}  # Reduced to prevent instability
VALUE_METHOD=${VALUE_METHOD:-"value_head"}
NUM_EPOCHS=${NUM_EPOCHS:-1}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_ROOT/checkpoints/oreo"}
MODEL_DTYPE=${MODEL_DTYPE:-"float32"}
MIXED_PRECISION=${MIXED_PRECISION:-"no"}
SAVE_STEPS=${SAVE_STEPS:-250}
LOGGING_STEPS=${LOGGING_STEPS:-10}

# Change to OREO directory
cd "$(dirname "$0")"

echo "=================================================="
echo "OREO Phase 2: Training"
echo "=================================================="
echo "Number of GPUs: $NUM_GPUS"
echo "Checkpoint: ${CHECKPOINT:-'Latest SFT'}"
echo "Offline data: $OFFLINE_DATA_PATH"
echo "Batch size per GPU: $BATCH_SIZE"
echo "Gradient accumulation: $GRAD_ACCUM"
echo "Effective batch size: $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUM))"
echo "Learning rate: $LEARNING_RATE"
echo "Value head LR: $VALUE_HEAD_LR"
echo "Beta (temperature): $BETA"
echo "KL coefficient: $KL_COEF"
echo "Policy loss weight: $POLICY_LOSS_WEIGHT"
echo "Value method: $VALUE_METHOD"
echo "Number of epochs: $NUM_EPOCHS"
echo "Model dtype: $MODEL_DTYPE"
echo "Mixed precision: $MIXED_PRECISION"
echo "Output directory: $OUTPUT_DIR"
echo "Save steps: $SAVE_STEPS"
echo "Logging steps: $LOGGING_STEPS"
echo "=================================================="

# Setup logging directories
# Extract checkpoint name from OUTPUT_DIR (e.g., oreo_v5 from /path/to/checkpoints/oreo_v5)
CHECKPOINT_NAME=$(basename "$OUTPUT_DIR")
LOG_DIR="$PROJECT_ROOT/logs/$CHECKPOINT_NAME"
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Save training config to both directories
CONFIG_FILE="training_config.json"
cat > "$OUTPUT_DIR/$CONFIG_FILE" << EOF
{
    "algorithm": "OREO",
    "timestamp": "$(date -Iseconds)",
    "model": {
        "checkpoint": "$CHECKPOINT",
        "dtype": "$MODEL_DTYPE",
        "mixed_precision": "$MIXED_PRECISION"
    },
    "training": {
        "num_gpus": $NUM_GPUS,
        "batch_size_per_gpu": $BATCH_SIZE,
        "gradient_accumulation": $GRAD_ACCUM,
        "effective_batch_size": $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUM)),
        "num_epochs": $NUM_EPOCHS,
        "save_steps": $SAVE_STEPS,
        "logging_steps": $LOGGING_STEPS
    },
    "hyperparameters": {
        "learning_rate": "$LEARNING_RATE",
        "value_head_lr": "$VALUE_HEAD_LR",
        "beta": $BETA,
        "kl_coef": $KL_COEF,
        "policy_loss_weight": $POLICY_LOSS_WEIGHT,
        "value_method": "$VALUE_METHOD"
    },
    "data": {
        "offline_data_path": "$OFFLINE_DATA_PATH"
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
echo "=================================================="

# Use random port to avoid conflicts
MASTER_PORT=${MASTER_PORT:-$((29500 + RANDOM % 1000))}

# Build command using torchrun (more reliable than accelerate launch)
CMD="torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT train_oreo.py --model_path $CHECKPOINT --offline_data_path $OFFLINE_DATA_PATH --per_device_batch_size $BATCH_SIZE --gradient_accumulation_steps $GRAD_ACCUM --learning_rate $LEARNING_RATE --value_head_lr $VALUE_HEAD_LR --beta $BETA --kl_coef $KL_COEF --policy_loss_weight $POLICY_LOSS_WEIGHT --value_method $VALUE_METHOD --num_epochs $NUM_EPOCHS --model_dtype $MODEL_DTYPE --mixed_precision $MIXED_PRECISION --output_dir $OUTPUT_DIR --save_steps $SAVE_STEPS --logging_steps $LOGGING_STEPS"

# Run training and save logs to both directories
echo "Running: $CMD"
echo ""

eval $CMD 2>&1 | tee "$OUTPUT_DIR/training.log" "$LOG_DIR/training.log"

# Clean up: remove log from checkpoint dir (keep only in logs dir)
rm -f "$OUTPUT_DIR/training.log"
echo "Training complete. Log saved to: $LOG_DIR/training.log"
