#!/bin/bash
# Common environment for all launch/benchmark scripts. Source this, don't run it.
#
# STORAGE LAYOUT — and why
# ------------------------
# /workspace is a RunPod *network volume* that BOTH pods mount simultaneously,
# and it is small (writes start failing with EDQUOT well before 10 GB, and
# MooseFS trash retention means `rm` does not free quota right away). It is
# also the wrong place for a venv: every Python import becomes a network
# round-trip, and two pods installing into one directory clobber each other.
#
# So: everything big and pod-specific lives on the pod's CONTAINER DISK.
#   venv     -> /root/.sglang         (./.sglang is a symlink to it, so
#                                      `source .sglang/bin/activate` still
#                                      works unchanged on either pod)
#   weights  -> /root/hf_cache
# /workspace holds only the scripts and the benchmark results.
#
# Pod 1 only has a 20 GB container disk (can't be resized without a dashboard
# restart), so this experiment runs Qwen2.5-3B-Instruct with a trimmed
# sglang[srt] install instead of sglang[all] + the 7B model: venv ~8 GB +
# weights ~6 GB fits with headroom. Both pods must use the same model, so
# Pod 2 needs to match this MODEL value.

export PATH="$HOME/.local/bin:$PATH"

SGLANG_VENV="${SGLANG_VENV:-/root/.sglang}"
if [ -f "${SGLANG_VENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${SGLANG_VENV}/bin/activate"
else
    echo "ERROR: no venv at ${SGLANG_VENV} — run 'bash setup.sh' on this pod first." >&2
    return 1 2>/dev/null || exit 1
fi

export HF_HOME="${HF_HOME:-/root/hf_cache}"
# hf_transfer's accelerated downloader 403s partway through against this
# repo's CDN redirect chain regardless of the Xet setting below (fails with
# "error occurred while downloading using hf_transfer"); plain HTTPS works
# fine and the model is small enough (~6 GB) that the speedup doesn't matter.
export HF_HUB_ENABLE_HF_TRANSFER=0
# Xet's chunk-reconstruction writes fail on the MooseFS-backed network volume
# with EDQUOT (os error 122). Not that it matters with hf_transfer off above,
# but leave it disabled in case a future edit re-enables hf_transfer.
export HF_HUB_DISABLE_XET=1
mkdir -p "${HF_HOME}"

export MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"

# Each pod has two NICs: eth0 (172.x, docker bridge, the default route — NOT
# cross-pod routable) and podnet1 (10.x, RunPod's global-networking overlay,
# the only one reachable from the other pod). `hostname -I` lists eth0 first,
# so naively taking the first address is wrong here — pull podnet1's address
# by interface name instead.
export LOCAL_IP="$(ip -4 -o addr show podnet1 | awk '{print $4}' | cut -d/ -f1)"
export POD_DNS="${RUNPOD_POD_ID:-localhost}.runpod.internal"

# NIXL/UCX auto-detects the default-route interface (eth0) for the actual
# KV-cache transfer channel and hangs forever on the first real request —
# health checks and the HTTP bootstrap handshake still work fine since the
# router dials the right IP directly, so this doesn't surface until
# /generate is hit for real. UCX_NET_DEVICES alone isn't sufficient: sglang
# separately self-reports its own address via get_local_ip_by_remote() (a
# UDP-connect-to-8.8.8.8 trick that also resolves to the default-route NIC),
# which is what actually gets advertised to the other pod for the transfer
# handshake. SGLANG_HOST_IP overrides that self-report; both are set so the
# advertised address and the interface UCX actually uses agree.
export UCX_NET_DEVICES=podnet1
export SGLANG_HOST_IP="${LOCAL_IP}"
