# SGLang Disaggregated Prefill/Decode on Two RunPod 4090 Pods

## Overview

This guide walks through running **prefill/decode disaggregation** using [SGLang](https://github.com/sgl-project/sglang) across two separate RunPod pods, each with an RTX 4090 (24GB VRAM). The prefill pod handles the compute-intensive prompt processing phase, while the decode pod handles the memory-bandwidth-intensive token generation phase.

---

## 1. Architecture

```
┌─────────────────────┐         ┌─────────────────────┐
│   RunPod Pod 1      │         │   RunPod Pod 2      │
│   (Prefill)         │         │   (Decode)          │
│                     │         │                     │
│  RTX 4090 (24GB)    │  NIXL   │  RTX 4090 (24GB)    │
│  SGLang Server      │◄──TCP──►│  SGLang Server      │
│  --disagg prefill   │         │  --disagg decode     │
│  Port 30000         │         │  Port 30001         │
└────────┬────────────┘         └────────┬────────────┘
         │                               │
         └───────────┬───────────────────┘
                     │
              ┌──────┴──────┐
              │   Router    │
              │  Port 8000  │
              │ (on either  │
              │   pod)      │
              └──────┬──────┘
                     │
              ┌──────┴──────┐
              │   Client    │
              │  Benchmark  │
              └─────────────┘
```

### Why Disaggregation?

| Phase   | Bottleneck       | Optimized For               |
|---------|------------------|-----------------------------|
| Prefill | Compute-bound    | Maximizes GPU FLOPs usage   |
| Decode  | Memory-bound     | Maximizes memory bandwidth  |

By separating them, you can independently tune TTFT (prefill) and TPOT (decode) without interference.

---

## 2. Networking: Connecting Two RunPod Pods

### NVLink — NOT Available for 4090s

**RTX 4090 does not support NVLink.** NVLink is only available on professional/data-center GPUs (A100, H100, RTX 6000 Ada, etc.). Two separate RunPod pods with 4090s cannot use NVLink.

### What We Use Instead: RunPod Global Networking + NIXL over TCP

RunPod provides a **private internal network** (`.runpod.internal`) for pod-to-pod communication:

- Each pod gets a private IP accessible only to your other pods
- No public port exposure needed
- Bandwidth: ~100 Mbps between pods (sufficient for KV cache transfer of smaller models)
- Pod DNS: `<POD_ID>.runpod.internal`

**NIXL** (NVIDIA's inference transfer library) supports **TCP transport** as a fallback when NVLink/RDMA aren't available. This is the key enabler — NIXL abstracts away the transport layer, so the same SGLang disaggregation code works over TCP between pods.

### RunPod Pod Setup

1. **Create two GPU pods**, each with 1x RTX 4090
2. Select the **same datacenter region** for both pods (minimizes latency)
3. Use a **PyTorch template** (e.g., `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`)
4. Ensure **"Expose TCP Ports"** is enabled, or use RunPod's global networking

### Finding Internal IPs

On each pod, run:
```bash
hostname -I
# Or use the RunPod dashboard to find the pod ID
# Other pods reach this one at: <POD_ID>.runpod.internal
```

---

## 3. Model Selection

### Recommendation: **Qwen/Qwen2.5-7B-Instruct** or **meta-llama/Llama-3.1-8B-Instruct**

| Criteria              | Qwen2.5-7B-Instruct     | Llama-3.1-8B-Instruct   |
|-----------------------|--------------------------|--------------------------|
| Parameters            | 7B                       | 8B                       |
| FP16 VRAM             | ~14GB                    | ~16GB                    |
| Fits on 4090 (24GB)?  | Yes, comfortably         | Yes                      |
| Context Length         | 32K                      | 128K (limited by VRAM)   |
| Quality               | Excellent                | Excellent                |
| HF Gated?             | No                       | Yes (need approval)      |

**We use `Qwen/Qwen2.5-7B-Instruct`** in the scripts below for simplicity (no gating). You can swap to Llama if you have HF access.

For disaggregated serving, each pod loads the **full model** independently. At ~14GB for Qwen2.5-7B in FP16, that leaves ~10GB per GPU for KV cache, which is sufficient for moderate context lengths.

---

## 4. Installation & Setup Scripts

### `setup.sh` — Run on BOTH pods

```bash
#!/bin/bash
set -e

echo "=== SGLang Disaggregated P/D Setup ==="

# Install uv if not present
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
fi

# Create virtual environment
uv venv .sglang --python 3.12
source .sglang/bin/activate

# Install SGLang and dependencies
uv pip install "sglang[all]"
uv pip install sglang-router
uv pip install nixl

# Reinstall compatible torch for CUDA 12.4
uv pip install --force-reinstall torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install benchmarking dependencies
uv pip install httpx aiohttp

echo "=== Setup complete ==="
echo "Activate with: source .sglang/bin/activate"
```

---

## 5. Launch Scripts

### `launch_prefill.sh` — Run on Pod 1 (Prefill)

```bash
#!/bin/bash
# Launch the PREFILL server on Pod 1
# Usage: ./launch_prefill.sh

source .sglang/bin/activate

MODEL="Qwen/Qwen2.5-7B-Instruct"
PORT=30000

# Get this pod's IP for multi-node communication
LOCAL_IP=$(hostname -I | awk '{print $1}')
echo "Prefill server starting on ${LOCAL_IP}:${PORT}"

python -m sglang.launch_server \
    --model-path ${MODEL} \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend nixl \
    --host 0.0.0.0 \
    --port ${PORT} \
    --mem-fraction-static 0.80 \
    --max-model-len 4096 \
    --disable-radix-cache \
    --log-level info
```

### `launch_decode.sh` — Run on Pod 2 (Decode)

```bash
#!/bin/bash
# Launch the DECODE server on Pod 2
# Usage: ./launch_decode.sh

source .sglang/bin/activate

MODEL="Qwen/Qwen2.5-7B-Instruct"
PORT=30001

LOCAL_IP=$(hostname -I | awk '{print $1}')
echo "Decode server starting on ${LOCAL_IP}:${PORT}"

python -m sglang.launch_server \
    --model-path ${MODEL} \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend nixl \
    --host 0.0.0.0 \
    --port ${PORT} \
    --mem-fraction-static 0.80 \
    --max-model-len 4096 \
    --disable-radix-cache \
    --log-level info
```

### `launch_router.sh` — Run on either pod (or a third lightweight pod)

```bash
#!/bin/bash
# Launch the router that coordinates prefill and decode servers
# Usage: ./launch_router.sh <PREFILL_POD_IP_OR_DNS> <DECODE_POD_IP_OR_DNS>
#
# Example:
#   ./launch_router.sh abc123.runpod.internal def456.runpod.internal

source .sglang/bin/activate

PREFILL_HOST=${1:-"127.0.0.1"}
DECODE_HOST=${2:-"127.0.0.1"}
PREFILL_PORT=30000
DECODE_PORT=30001
ROUTER_PORT=8000

echo "Starting router..."
echo "  Prefill: http://${PREFILL_HOST}:${PREFILL_PORT}"
echo "  Decode:  http://${DECODE_HOST}:${DECODE_PORT}"
echo "  Router:  http://0.0.0.0:${ROUTER_PORT}"

python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "http://${PREFILL_HOST}:${PREFILL_PORT}" \
    --decode "http://${DECODE_HOST}:${DECODE_PORT}" \
    --host 0.0.0.0 \
    --port ${ROUTER_PORT}
```

---

## 6. Step-by-Step Deployment

### Step 1: Create RunPod Pods

1. Go to RunPod dashboard → **Pods** → **+ GPU Pod**
2. Select **RTX 4090** in the **same datacenter**
3. Use template: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`
4. Create **two pods** (name them `prefill-pod` and `decode-pod`)
5. Note each pod's ID (visible in dashboard) — e.g., `abc123` and `def456`

### Step 2: SSH into Both Pods

```bash
# Terminal 1 - Prefill Pod
ssh root@<prefill-pod-ssh-address>

# Terminal 2 - Decode Pod
ssh root@<decode-pod-ssh-address>
```

### Step 3: Run Setup on Both Pods

```bash
# On BOTH pods:
git clone <this-repo-or-copy-scripts>
chmod +x *.sh
bash setup.sh
```

### Step 4: Launch Servers

```bash
# Terminal 1 (Prefill Pod):
bash launch_prefill.sh
# Wait for "Server is ready" message

# Terminal 2 (Decode Pod):
bash launch_decode.sh
# Wait for "Server is ready" message
```

### Step 5: Launch Router

```bash
# Terminal 3 (on either pod):
bash launch_router.sh <PREFILL_POD_ID>.runpod.internal <DECODE_POD_ID>.runpod.internal
```

### Step 6: Test

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "prompt": "Explain disaggregated inference in one paragraph.",
    "max_tokens": 150,
    "temperature": 0.7
  }'
```

---

## 7. Benchmarking

See the scripts in this directory:

- **`benchmark_latency.sh`** — Runs SGLang's built-in bench_serving to measure TTFT, TPOT, ITL, and E2E latency
- **`benchmark_custom.py`** — Custom Python script with fine-grained control over test scenarios and CSV/JSON output
- **`benchmark_comparison.sh`** — Runs benchmarks against both disaggregated and non-disaggregated setups for comparison

---

## 8. Limitations & Notes

1. **TCP bandwidth between RunPod pods is ~100 Mbps** — this is the main bottleneck. KV cache transfer will add latency to TTFT compared to NVLink/RDMA setups. For a 7B model with 4K context, expect KV transfer to add 50-200ms to TTFT.

2. **No NVLink on 4090s** — This is a hardware limitation. For production P/D disaggregation, consider A100/H100 pods with NVLink or InfiniBand.

3. **Both pods must load the full model** — Each pod needs the full model weights in VRAM. Disaggregation doesn't split the model; it splits the *inference phases*.

4. **Best for learning/prototyping** — This setup demonstrates the P/D disaggregation concept. Real production benefits emerge with high-bandwidth interconnects and many concurrent requests.

5. **Alternative: Single multi-GPU pod** — If RunPod offers a 2x4090 pod in the same node, prefer that over two separate pods — you get PCIe-level bandwidth (~32 GB/s) instead of TCP (~12.5 MB/s).

---

## Sources

- [SGLang PD Disaggregation Docs](https://docs.sglang.io/advanced_features/pd_disaggregation.html)
- [SGLang Bench Serving Guide](https://docs.sglang.io/developer_guide/bench_serving.html)
- [NVIDIA Forums: SGLang + NIXL Disaggregation](https://forums.developer.nvidia.com/t/disaggregated-prefill-decode-using-sglang-and-nixl-dual-nvidia-rtx-pro-6000-blackwell/361316)
- [AMD Blog: SGLang Disaggregation on MI300X](https://rocm.blogs.amd.com/software-tools-optimization/disaggregation/README.html)
- [RunPod Global Networking](https://docs.runpod.io/pods/networking)
- [RunPod RTX 4090](https://www.runpod.io/gpu-models/rtx-4090)
