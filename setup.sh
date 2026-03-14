#!/bin/bash
set -e

echo "=== SGLang Disaggregated P/D Setup ==="

# Install uv if not present
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env"
fi

# Create virtual environment
uv venv .sglang --python 3.12
source .sglang/bin/activate

# Install SGLang with all extras
uv pip install "sglang[all]"

# Install router and NIXL transfer backend
uv pip install sglang-router
uv pip install nixl

# Reinstall compatible torch for CUDA 12.4 (RunPod default)
uv pip install --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install benchmarking / client dependencies
uv pip install httpx aiohttp openai

echo ""
echo "=== Setup complete ==="
echo "Activate with: source .sglang/bin/activate"
