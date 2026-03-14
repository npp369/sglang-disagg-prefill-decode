#!/bin/bash
# Benchmark TTFT, TPOT, ITL, and E2E latency using SGLang's built-in bench_serving
# Usage: ./benchmark_latency.sh [ROUTER_HOST] [ROUTER_PORT]
#
# Runs three scenarios:
#   1. Short prompts  (input=128,  output=256)  — chatbot-like
#   2. Medium prompts (input=1024, output=512)   — document Q&A
#   3. Long prompts   (input=2048, output=1024)  — heavy workload

source .sglang/bin/activate 2>/dev/null || true

HOST="${1:-127.0.0.1}"
PORT="${2:-8000}"
MODEL="Qwen/Qwen2.5-7B-Instruct"
RESULTS_DIR="./benchmark_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p "${RESULTS_DIR}"

echo "============================================"
echo " SGLang Disaggregated P/D Benchmark"
echo " Target: http://${HOST}:${PORT}"
echo " Model:  ${MODEL}"
echo " Time:   ${TIMESTAMP}"
echo "============================================"

# --- Scenario 1: Short prompts (chatbot) ---
echo ""
echo ">>> Scenario 1: Short prompts (input=128, output=256)"
python3 -m sglang.bench_serving \
    --backend sglang \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL}" \
    --dataset-name random \
    --random-input-len 128 \
    --random-output-len 256 \
    --random-range-ratio 0.5 \
    --num-prompts 100 \
    --request-rate 10 \
    --max-concurrency 32 \
    --output-file "${RESULTS_DIR}/short_${TIMESTAMP}.jsonl" \
    --output-details

# --- Scenario 2: Medium prompts (document Q&A) ---
echo ""
echo ">>> Scenario 2: Medium prompts (input=1024, output=512)"
python3 -m sglang.bench_serving \
    --backend sglang \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL}" \
    --dataset-name random \
    --random-input-len 1024 \
    --random-output-len 512 \
    --random-range-ratio 0.5 \
    --num-prompts 50 \
    --request-rate 5 \
    --max-concurrency 16 \
    --output-file "${RESULTS_DIR}/medium_${TIMESTAMP}.jsonl" \
    --output-details

# --- Scenario 3: Long prompts (heavy workload) ---
echo ""
echo ">>> Scenario 3: Long prompts (input=2048, output=1024)"
python3 -m sglang.bench_serving \
    --backend sglang \
    --host "${HOST}" \
    --port "${PORT}" \
    --model "${MODEL}" \
    --dataset-name random \
    --random-input-len 2048 \
    --random-output-len 1024 \
    --random-range-ratio 0.5 \
    --num-prompts 30 \
    --request-rate 2 \
    --max-concurrency 8 \
    --output-file "${RESULTS_DIR}/long_${TIMESTAMP}.jsonl" \
    --output-details

echo ""
echo "============================================"
echo " Benchmark complete!"
echo " Results in: ${RESULTS_DIR}/"
echo "============================================"
