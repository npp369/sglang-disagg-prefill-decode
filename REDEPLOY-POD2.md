# Redeploying Pod 2 (decode)

Pod 2 as originally deployed (`zyb6lrkxu2ntzh`) cannot run this experiment. Two
settings are only choosable at deploy time, and both were wrong:

| Setting | Old Pod 2 | Needed | Why |
|---|---|---|---|
| Global Networking | **off** | **on** | `<POD_ID>.runpod.internal` was NXDOMAIN and only port 22 was TCP-mapped, so Pod 1 had no route to the decode server at all. Pod 1 already has it. |
| Container disk | 20 GB | **≥ 30 GB** | venv (sglang[srt]) ~8 GB + Qwen2.5-3B weights ~6 GB, on top of the ~11 GB base image. At 20 GB free that's tight; 30 GB leaves real headroom. |

**Update:** this now targets **Qwen2.5-3B-Instruct**, not 7B, and installs
`sglang[srt]` instead of `sglang[all]` — Pod 1's container disk turned out to
be a fixed 20 GB (no easy resize), which doesn't fit the 7B model + full
install even with the container-disk layout below. `env.sh` on Pod 1 now
defaults `MODEL` to `Qwen/Qwen2.5-3B-Instruct`; Pod 2 needs to match (it will,
automatically, once it sources the same `env.sh` from this repo). This also
relaxes the container-disk requirement back down from 60 GB to ~30 GB.

## Deploy settings for the new Pod 2

- GPU: **1× RTX 4090**
- Datacenter: **US-IL-1** — must match Pod 1, because the network volume is
  DC-scoped and both pods mount it.
- **Global Networking: ON** (toggle it before deploying; it cannot be added later)
- **Container disk: 30 GB** (not the 20 GB default; more is fine)
- Network volume: attach the existing one (`ftj7oazeri`) at `/workspace`
- Template: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`
  (only the CUDA driver matters; setup.sh builds its own Python 3.12 venv)

## Then, on the new Pod 2

```bash
cd /workspace/sglang-disagg-prefill-decode
bash setup.sh        # ~4 min
bash fetch_model.sh  # ~2 min, 6 GB to the container disk
bash launch_decode.sh
```

And confirm the two pods can see each other — from Pod 1:

```bash
curl -s http://<NEW_POD2_ID>.runpod.internal:30001/health
```

## Storage layout (why things are where they are)

`/workspace` is a network volume mounted by **both** pods at once, and it is
small — writes begin failing with `EDQUOT` (os error 122) well before 10 GB,
and MooseFS trash retention means `rm` does not return quota immediately.
During setup both pods were writing to it simultaneously and starving each
other.

So the scripts keep everything big on each pod's own container disk:

- venv → `/root/.sglang`, with `./.sglang` a symlink to it (the symlink sits on
  the shared volume but resolves pod-locally, so `source .sglang/bin/activate`
  works unchanged on both pods)
- weights → `/root/hf_cache`
- uv wheel cache → `/dev/shm/uv-cache`, deleted after setup

`/workspace` holds only the scripts and `benchmark_results/`.

Also note `HF_HUB_DISABLE_XET=1` in `env.sh`: HuggingFace's Xet transport does
chunk-reconstruction writes that fail on the MooseFS-backed volume. Plain HTTPS
plus `hf_transfer` is reliable.
