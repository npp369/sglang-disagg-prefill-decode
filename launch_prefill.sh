#!/bin/bash
# Launch the PREFILL server on Pod 1
# Usage: ./launch_prefill.sh [MODEL] [PORT]

source .sglang/bin/activate 2>/dev/null || true

MODEL="${1:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${2:-30000}"

LOCAL_IP=$(hostname -I | awk '{print $1}')
echo "============================================"
echo " PREFILL SERVER"
echo " Model:  ${MODEL}"
echo " Listen: 0.0.0.0:${PORT}"
echo " IP:     ${LOCAL_IP}"
echo "============================================"

python -m sglang.launch_server \
    --model-path "${MODEL}" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend nixl \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --mem-fraction-static 0.80 \
    --max-model-len 4096 \
    --disable-radix-cache \
    --log-level info
