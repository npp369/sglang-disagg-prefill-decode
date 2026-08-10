#!/bin/bash
# Launch the router that coordinates prefill and decode servers
# Usage: ./launch_router.sh <PREFILL_HOST> <DECODE_HOST>
#
# Examples:
#   ./launch_router.sh abc123.runpod.internal def456.runpod.internal
#   ./launch_router.sh 10.0.0.5 10.0.0.6
#   ./launch_router.sh 127.0.0.1 127.0.0.1   # single-node testing

cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./env.sh

PREFILL_HOST="${1:?Usage: $0 <PREFILL_HOST> <DECODE_HOST>}"
DECODE_HOST="${2:?Usage: $0 <PREFILL_HOST> <DECODE_HOST>}"
PREFILL_PORT="${3:-30000}"
DECODE_PORT="${4:-30001}"
ROUTER_PORT="${5:-8000}"

echo "============================================"
echo " ROUTER"
echo " Prefill: http://${PREFILL_HOST}:${PREFILL_PORT}"
echo " Decode:  http://${DECODE_HOST}:${DECODE_PORT}"
echo " Router:  http://0.0.0.0:${ROUTER_PORT}"
echo "============================================"

python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "http://${PREFILL_HOST}:${PREFILL_PORT}" \
    --decode "http://${DECODE_HOST}:${DECODE_PORT}" \
    --host 0.0.0.0 \
    --port "${ROUTER_PORT}"
