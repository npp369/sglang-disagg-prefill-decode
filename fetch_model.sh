#!/bin/bash
# Pre-download model weights to this pod's container disk, so that the first
# launch doesn't spend several minutes downloading while you watch a log.
# Usage: ./fetch_model.sh [MODEL]
set -e

cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./env.sh

MODEL="${1:-${MODEL}}"

echo "Downloading ${MODEL} -> ${HF_HOME}"
df -h / | tail -1

hf download "${MODEL}" --exclude "original/*"

echo ""
echo "Done."
du -sh "${HF_HOME}"
df -h / | tail -1
