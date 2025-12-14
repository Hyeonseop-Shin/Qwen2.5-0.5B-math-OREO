#!/bin/bash
# ILQL Phase 2: Training Launch Script
# Multi-GPU training with accelerate for 8x A5000 GPUs

set -e

# Get the project root directory (parent of rl/ILQL)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Default values for Qwen2.5-0.5B-Instruct (conservative settings for small model)
NUM_GPUS=${NUM_GPUS:-8}
CHECKPOINT=${CHECKPOINT:-"$PROJECT_ROOT/checkpoints/sft/best"}
OFFLINE_DATA_PATH=${OFFLINE_DATA_PATH:-"$SCRIPT_DIR/offline_dataset.jsonl"}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-16}

# Learning rates - conservative for 0.5B model
LEARNING_RATE=${LEARNING_RATE:-5e-6}   # Lower base LR for small model stability
Q_HEAD_LR=${Q_HEAD_LR:-1e-5}           # Q-head can learn faster but not too fast
V_HEAD_LR=${V_HEAD_LR:-1e-5}           # V-head same as Q-head

# ILQL hyperparameters - conservative for 0.5B
TAU=${TAU:-0.6}                        # Lower expectile = more conservative V estimates
BETA=${BETA:-0.1}                      # Very low = gentle advantage weighting (key for stability)
GAMMA=${GAMMA:-0.99}
TARGET_UPDATE_RATE=${TARGET_UPDATE_RATE:-0.001}  # Slower target updates for stability

# Q-learning settings
TWO_QS=${TWO_QS:-false}                # Single Q-head to fit in GPU memory
USE_CQL=${USE_CQL:-false}              # Disabled to avoid OOM from logsumexp over 151k vocab
CQL_ALPHA=${CQL_ALPHA:-0.005}

# KL penalty - critical for preventing collapse
USE_KL_PENALTY=${USE_KL_PENALTY:-true}
KL_COEF=${KL_COEF:-1.0}                # Strong KL penalty to stay close to SFT

NUM_EPOCHS=${NUM_EPOCHS:-3}
OUTPUT_DIR=${OUTPUT_DIR:-"/home/hsshin/allganize/checkpoints/ilql"}
MODEL_DTYPE=${MODEL_DTYPE:-"float32"}
NO_EVAL=${NO_EVAL:-true}  # Disable evaluation during training by default

# Change to ILQL directory
cd "$(dirname "$0")"

echo "=================================================="
echo "ILQL Phase 2: Training"
echo "=================================================="
echo "Number of GPUs: $NUM_GPUS"
echo "Checkpoint: ${CHECKPOINT:-'Latest SFT'}"
echo "Offline data: $OFFLINE_DATA_PATH"
echo "Batch size per GPU: $BATCH_SIZE"
echo "Gradient accumulation: $GRAD_ACCUM"
echo "Effective batch size: $((BATCH_SIZE * NUM_GPUS * GRAD_ACCUM))"
echo "Learning rate (base): $LEARNING_RATE"
echo "Learning rate (Q-head): $Q_HEAD_LR"
echo "Learning rate (V-head): $V_HEAD_LR"
echo "Tau (expectile): $TAU"
echo "Beta (policy temp): $BETA"
echo "Gamma (discount): $GAMMA"
echo "Target update rate: $TARGET_UPDATE_RATE"
echo "Two Q-heads: $TWO_QS"
echo "Use CQL: $USE_CQL"
echo "CQL alpha: $CQL_ALPHA"
echo "Use KL penalty: $USE_KL_PENALTY"
echo "KL coefficient: $KL_COEF"
echo "Number of epochs: $NUM_EPOCHS"
echo "Output directory: $OUTPUT_DIR"
echo "=================================================="

# Build command
CMD="accelerate launch \
    --multi_gpu \
    --num_processes=$NUM_GPUS \
    --num_machines=1 \
    --mixed_precision=no \
    --dynamo_backend=no \
    train_ilql.py \
    --offline_data_path $OFFLINE_DATA_PATH \
    --per_device_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --q_head_lr $Q_HEAD_LR \
    --v_head_lr $V_HEAD_LR \
    --tau $TAU \
    --beta $BETA \
    --gamma $GAMMA \
    --target_update_rate $TARGET_UPDATE_RATE \
    --cql_alpha $CQL_ALPHA \
    --kl_coef $KL_COEF \
    --num_epochs $NUM_EPOCHS \
    --model_dtype $MODEL_DTYPE \
    --output_dir $OUTPUT_DIR"

# Add checkpoint argument (always use CHECKPOINT)
CMD="$CMD --model_path $CHECKPOINT"

if [ "$TWO_QS" = "true" ]; then
    CMD="$CMD --two_qs"
else
    CMD="$CMD --no_two_qs"
fi

if [ "$USE_CQL" = "true" ]; then
    CMD="$CMD --use_cql"
else
    CMD="$CMD --no_cql"
fi

if [ "$USE_KL_PENALTY" = "true" ]; then
    CMD="$CMD --use_kl_penalty"
else
    CMD="$CMD --no_kl_penalty"
fi

if [ "$NO_EVAL" = "true" ]; then
    CMD="$CMD --no_eval"
fi

# Run training
echo "Running: $CMD"
echo ""

eval $CMD
