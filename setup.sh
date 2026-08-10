#!/bin/bash
set -e

echo "=== SGLang Disaggregated P/D Setup ==="
echo "Pod: ${RUNPOD_POD_ID:-unknown}  GPU: ${RUNPOD_GPU_NAME:-unknown}  DC: ${RUNPOD_DC_ID:-unknown}"

# Install uv if not present
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck disable=SC1091
    source "$HOME/.local/bin/env"
fi
export PATH="$HOME/.local/bin:$PATH"

# ---------------------------------------------------------------------------
# The venv goes on the pod's CONTAINER DISK, not on /workspace.
#
# /workspace is a network volume mounted by BOTH pods at once: a venv there
# gets clobbered when both pods install, makes every import a network
# round-trip, and blows the volume's (small) quota. We leave a symlink at
# ./.sglang so `source .sglang/bin/activate` still works unchanged — the
# symlink lives on the shared volume but resolves to each pod's own disk.
#
# uv's wheel cache goes in /dev/shm instead of the container disk, which is
# what stops the torch install from dying with ENOSPC halfway through. Note
# /dev/shm is its own tmpfs with a fixed size (19 GB here, not "however much
# RAM the pod has") and does NOT get reclaimed by a plain `rm -rf` of files
# still open in another process, so a failed install can leave it full for
# the next attempt — hence wiping it first.
# ---------------------------------------------------------------------------
VENV_DIR=/root/.sglang
export UV_CACHE_DIR="${UV_CACHE_DIR:-/dev/shm/uv-cache}"
rm -rf "${UV_CACHE_DIR}"
mkdir -p "${UV_CACHE_DIR}"

uv venv "${VENV_DIR}" --python 3.12
[ -L .sglang ] || { rm -rf .sglang; ln -s "${VENV_DIR}" .sglang; }

PY="${VENV_DIR}/bin/python"

# sgl_kernel needs libnuma at runtime; not present on the base image.
command -v dpkg >/dev/null && dpkg -s libnuma1 >/dev/null 2>&1 || \
    (apt-get update -qq && apt-get install -y -qq libnuma1)

# SGLang + router + NIXL transfer backend + benchmark/client deps.
#
# Pinned to sglang==0.5.6, NOT latest. Letting this resolve unpinned picks
# sglang 0.5.13+, whose default deps are flashinfer_python[cu13] + torch
# 2.11.0+cu130 — CUDA 13 wheels that this pod's driver (570.x, CUDA 12.8 max)
# can't initialize (torch.cuda.is_available() -> False). Versions >=0.4.x's
# default sgl-kernel wheel also dropped sm89 (Ada/4090) binaries entirely
# (ships sm90/sm100 only), so even forcing cu128 torch back in isn't enough
# on its own. sglang==0.5.6 is the newest release still on a torch==2.9.1 /
# sgl-kernel==0.3.18.post2 lineage that (a) ships sm89 and (b) already has
# --disaggregation-mode/--disaggregation-transfer-backend nixl (added before
# 0.5.4, which is itself uninstallable — a transitive apache-tvm-ffi pin
# that was pulled from the index). We install cu128 builds of torch/
# torchvision/torchaudio explicitly since the plain version pin from PyPI
# resolves to a CPU-only wheel.
uv pip install --python "${PY}" \
    "sglang[srt]==0.5.6" "torch==2.9.1+cu128" "torchvision" "torchaudio==2.9.1+cu128" \
    sglang-router \
    nixl \
    httpx aiohttp openai hf_transfer \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match

# Leftover from transformers' optional hub_kernels integration: pulls
# huggingface-hub>=1.10.0 as an unenforced soft dependency, which conflicts
# with the <1.0 hub client sglang's stack actually installs and crashes
# `sglang.launch_server --help` at import time with a StrictDataclass error.
# Not needed for serving; drop it if uv happened to pull it in.
uv pip uninstall --python "${PY}" kernels >/dev/null 2>&1 || true

rm -rf "${UV_CACHE_DIR}"

echo ""
echo "=== Setup complete ==="
"${PY}" -c "import torch, sglang; print('torch', torch.__version__, '| sglang', sglang.__version__, '| cuda', torch.version.cuda, '| gpu', torch.cuda.get_device_name(0))"
echo ""
echo "Next: bash fetch_model.sh    # pre-download weights to the container disk"
