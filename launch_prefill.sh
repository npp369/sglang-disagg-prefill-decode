#!/bin/bash
# Launch the PREFILL server on Pod 1
# Usage: ./launch_prefill.sh [MODEL] [PORT]

cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./env.sh

MODEL="${1:-${MODEL}}"
PORT="${2:-30000}"

echo "============================================"
echo " PREFILL SERVER"
echo " Model:  ${MODEL}"
echo " Listen: 0.0.0.0:${PORT}"
echo " IP:     ${LOCAL_IP}  (DNS: ${POD_DNS})"
echo "============================================"

python -m sglang.launch_server \
    --model-path "${MODEL}" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend nixl \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --mem-fraction-static 0.80 \
    --context-length 4096 \
    --disable-radix-cache \
    --log-level info
