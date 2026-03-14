#!/bin/bash
# Compare disaggregated vs non-disaggregated (baseline) performance.
#
# This script assumes:
#   1. The disaggregated setup (router) is running on DISAGG_PORT
#   2. A baseline (single vLLM/SGLang server) is running on BASELINE_PORT
#
# Usage:
#   # First, start the disaggregated setup (prefill + decode + router)
#   # Then, start a baseline single-GPU server:
#   #   python -m sglang.launch_server --model Qwen/Qwen2.5-7B-Instruct --port 9000
#   # Then run:
#   ./benchmark_comparison.sh

source .sglang/bin/activate 2>/dev/null || true

HOST="${1:-127.0.0.1}"
DISAGG_PORT="${2:-8000}"
BASELINE_PORT="${3:-9000}"
MODEL="Qwen/Qwen2.5-7B-Instruct"
NUM_REQUESTS=30
CONCURRENCY=8
RESULTS_DIR="./benchmark_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p "${RESULTS_DIR}"

echo "============================================================"
echo " Disaggregated vs Baseline Comparison Benchmark"
echo " Disaggregated: http://${HOST}:${DISAGG_PORT}"
echo " Baseline:      http://${HOST}:${BASELINE_PORT}"
echo " Model:         ${MODEL}"
echo " Requests:      ${NUM_REQUESTS} per scenario"
echo " Concurrency:   ${CONCURRENCY}"
echo "============================================================"

# --- Benchmark Disaggregated Setup ---
echo ""
echo "========== DISAGGREGATED (Prefill/Decode Split) =========="
python benchmark_custom.py \
    --host "${HOST}" \
    --port "${DISAGG_PORT}" \
    --model "${MODEL}" \
    --num-requests "${NUM_REQUESTS}" \
    --concurrency "${CONCURRENCY}" \
    --output-file "${RESULTS_DIR}/disagg_${TIMESTAMP}.json"

# --- Benchmark Baseline Setup ---
echo ""
echo "========== BASELINE (Single Server) =========="
python benchmark_custom.py \
    --host "${HOST}" \
    --port "${BASELINE_PORT}" \
    --model "${MODEL}" \
    --num-requests "${NUM_REQUESTS}" \
    --concurrency "${CONCURRENCY}" \
    --output-file "${RESULTS_DIR}/baseline_${TIMESTAMP}.json"

echo ""
echo "============================================================"
echo " Comparison complete!"
echo " Disaggregated results: ${RESULTS_DIR}/disagg_${TIMESTAMP}.json"
echo " Baseline results:      ${RESULTS_DIR}/baseline_${TIMESTAMP}.json"
echo ""
echo " Compare with:"
echo "   python compare_results.py ${RESULTS_DIR}/disagg_${TIMESTAMP}.json ${RESULTS_DIR}/baseline_${TIMESTAMP}.json"
echo "============================================================"
