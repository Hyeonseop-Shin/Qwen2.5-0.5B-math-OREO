#!/bin/bash
# Evaluate all OREO checkpoints and compare performance
# Usage: ./evaluate_all_checkpoints.sh [NUM_GPUS] [PROCS_PER_GPU] [MAX_SAMPLES]

set -e

# Activate conda environment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate allganize

# Configuration
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/home/hsshin/allganize/checkpoints/oreo}"
EVAL_SCRIPT="/home/hsshin/allganize/evaluate/evaluate_multigpu.py"
LOG_DIR="${CHECKPOINT_DIR}/eval_logs"
NUM_GPUS="${1:-4}"
PROCS_PER_GPU="${2:-5}"
MAX_SAMPLES="${3:-}"  # Empty means all samples
RESULTS_FILE="${CHECKPOINT_DIR}/evaluation_results.txt"

# Setup dual logging (checkpoint dir + logs dir)
CHECKPOINT_NAME=$(basename "${CHECKPOINT_DIR}")
GLOBAL_LOG_DIR="/home/hsshin/allganize/logs/${CHECKPOINT_NAME}/eval_logs"

# Create log directories
mkdir -p "${LOG_DIR}"
mkdir -p "${GLOBAL_LOG_DIR}"

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "=============================================="
echo "OREO Checkpoint Evaluation"
echo "=============================================="
echo "Checkpoint directory: ${CHECKPOINT_DIR}"
echo "Number of GPUs: ${NUM_GPUS}"
echo "Processes per GPU: ${PROCS_PER_GPU}"
echo "Total workers: $((NUM_GPUS * PROCS_PER_GPU))"
echo "Max samples: ${MAX_SAMPLES:-all}"
echo "Results file: ${RESULTS_FILE}"
echo "Logs also saved to: ${GLOBAL_LOG_DIR}"
echo "=============================================="

# Initialize results files (both locations)
GLOBAL_RESULTS_FILE="/home/hsshin/allganize/logs/${CHECKPOINT_NAME}/evaluation_results.txt"

echo "OREO Checkpoint Evaluation Results" > "${RESULTS_FILE}"
echo "Date: $(date)" >> "${RESULTS_FILE}"
echo "=============================================" >> "${RESULTS_FILE}"
echo "" >> "${RESULTS_FILE}"

echo "OREO Checkpoint Evaluation Results" > "${GLOBAL_RESULTS_FILE}"
echo "Date: $(date)" >> "${GLOBAL_RESULTS_FILE}"
echo "=============================================" >> "${GLOBAL_RESULTS_FILE}"
echo "" >> "${GLOBAL_RESULTS_FILE}"

# Get all checkpoints sorted by epoch and batch (reverse order - newest first)
# Only match directories, not files
CHECKPOINTS=$(find ${CHECKPOINT_DIR} -maxdepth 1 -type d -name "checkpoint-*" | sort -t'-' -k2 -V -r)

if [ -z "$CHECKPOINTS" ]; then
    echo "No checkpoints found in ${CHECKPOINT_DIR}"
    exit 1
fi

# Count checkpoints
NUM_CHECKPOINTS=$(echo "$CHECKPOINTS" | wc -l)
echo "Found ${NUM_CHECKPOINTS} checkpoints to evaluate"
echo ""

# Build sample limit argument
SAMPLE_ARG=""
if [ -n "$MAX_SAMPLES" ]; then
    SAMPLE_ARG="--samples ${MAX_SAMPLES}"
fi

# Evaluate each checkpoint
COUNTER=0
declare -A RESULTS

for CKPT in $CHECKPOINTS; do
    COUNTER=$((COUNTER + 1))
    CKPT_NAME=$(basename "$CKPT")

    echo -e "${YELLOW}[${COUNTER}/${NUM_CHECKPOINTS}] Evaluating: ${CKPT_NAME}${NC}"

    # Run evaluation (show tqdm progress in real-time, capture to log files)
    START_TIME=$(date +%s)
    LOG_FILE="${LOG_DIR}/${CKPT_NAME}_eval.log"
    GLOBAL_LOG_FILE="${GLOBAL_LOG_DIR}/${CKPT_NAME}_eval.log"

    python "${EVAL_SCRIPT}" \
        --checkpoint "${CKPT}" \
        --num-gpus "${NUM_GPUS}" \
        --procs-per-gpu "${PROCS_PER_GPU}" \
        ${SAMPLE_ARG} 2>&1 | tee "${LOG_FILE}" "${GLOBAL_LOG_FILE}"

    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))

    # Extract accuracy from log file
    ACCURACY=$(grep -oP "Final Accuracy:\s*\K[\d.]+%" "${LOG_FILE}" | tail -1)
    if [ -z "$ACCURACY" ]; then
        # Try alternative pattern
        ACCURACY=$(grep -oP "Accuracy:\s*\K[\d.]+%" "${LOG_FILE}" | tail -1)
    fi
    if [ -z "$ACCURACY" ]; then
        # Try to extract from correct/total pattern
        CORRECT=$(grep -oP "correct\":\s*\K\d+" "${LOG_FILE}" | tail -1)
        TOTAL=$(grep -oP "evaluated\":\s*\K\d+" "${LOG_FILE}" | tail -1)
        if [ -n "$CORRECT" ] && [ -n "$TOTAL" ] && [ "$TOTAL" -gt 0 ]; then
            ACCURACY=$(echo "scale=2; $CORRECT * 100 / $TOTAL" | bc)%
        fi
    fi

    if [ -z "$ACCURACY" ]; then
        ACCURACY="N/A"
    fi

    # Store result
    RESULTS["$CKPT_NAME"]="$ACCURACY"

    # Print and log result to both files
    echo -e "${GREEN}  -> Accuracy: ${ACCURACY} (${DURATION}s)${NC}"
    echo "${CKPT_NAME}: ${ACCURACY}" >> "${RESULTS_FILE}"
    echo "${CKPT_NAME}: ${ACCURACY}" >> "${GLOBAL_RESULTS_FILE}"
    echo ""
done

# Print summary
echo "=============================================="
echo "EVALUATION SUMMARY"
echo "=============================================="
echo "" >> "${RESULTS_FILE}"
echo "=============================================" >> "${RESULTS_FILE}"
echo "SUMMARY (sorted by checkpoint)" >> "${RESULTS_FILE}"
echo "=============================================" >> "${RESULTS_FILE}"

# Print sorted results
for CKPT in $CHECKPOINTS; do
    CKPT_NAME=$(basename "$CKPT")
    echo "${CKPT_NAME}: ${RESULTS[$CKPT_NAME]}"
    echo "${CKPT_NAME}: ${RESULTS[$CKPT_NAME]}" >> "${RESULTS_FILE}"
done

echo ""
echo "Results saved to: ${RESULTS_FILE}"
echo "=============================================="
