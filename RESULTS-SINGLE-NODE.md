# Benchmark Results: Disaggregated P/D on a Single Node (2x RTX 4090) vs. Cross-Pod TCP

**Date:** 2026-08-11
**Model:** Qwen/Qwen2.5-3B-Instruct
**Hardware:** Single node, 2x RTX 4090 (24GB), same machine, same PCIe root complex. Prefill pinned to GPU0, decode pinned to GPU1, router and both servers on `127.0.0.1` — no cross-host network involved at all.
**Method:** Identical to the original run — `benchmark_custom.py`, 30 requests/scenario, concurrency 8, streaming, same flags (`--context-length 4096 --disable-radix-cache --mem-fraction-static 0.80`). Baseline is a single monolithic `sglang.launch_server` on GPU0 with the same flags, run after tearing down the disaggregated servers.
**Raw data:** `benchmark_results/disagg_singlenode_20260811_050239.json`, `benchmark_results/baseline_singlenode_20260811_050239.json`

## Correction to the setup description first

The task that prompted this run described this node's two 4090s as "connected via NVLink." **That isn't correct, and it's worth stating plainly rather than quietly going along with it:**

- The RTX 4090 does not support NVLink at all — this is a hard hardware limitation (NVLink is Ampere/Hopper-professional-tier only), and the original [README.md](README.md) already documents this correctly (§2).
- `nvidia-smi topo -m` on this node reports the GPU0↔GPU1 link as `PHB` (PCIe Host Bridge) — ordinary PCIe through the CPU root complex, not any flavor of `NVx` NVLink.
- `nvidia-smi nvlink -s` returns nothing (no NVLink devices present).
- `torch.cuda.can_device_access_peer(0, 1)` is `False` — PCIe P2P is not even enabled between the two cards, so transfers are staged through host (pinned) memory rather than going GPU→GPU directly.
- A measured GPU0→GPU1 copy (PyTorch, steady-state, host-staged) runs at **~12 GB/s**, consistent with a single-hop-via-host PCIe path, not the 100s of GB/s a real NVLink bridge would give.

So what actually changed between the two experiments is **not** "TCP → NVLink." It's **"TCP over a ~100 Mbps cross-pod overlay network → same-node PCIe with a ~12 GB/s effective transfer channel"** — about a **1000x** increase in effective interconnect bandwidth, just via ordinary PCIe on one machine instead of two networked pods. That's still the right experiment to run for the question being asked ("does a faster interconnect fix disaggregation's problem"), it's just not the NVLink experiment. If a literal NVLink comparison matters later, it needs A100/H100/RTX 6000 Ada-class cards with an actual NVLink bridge.

## Summary

Fixing the interconnect fixed what it was supposed to fix: **the TTFT penalty attributable to disaggregation collapsed by 10-120x**, and disaggregation stopped losing catastrophically. But at this model size (3B) and concurrency (8), **the baseline monolithic server still wins on TTFT, E2E latency, and throughput on every scenario** — the bottleneck moved, it didn't disappear.

| Scenario | Metric | Disagg (single-node) | Baseline (single-node) | Winner |
|---|---|---|---|---|
| Short (128→256) | TTFT mean | 323 ms | 114 ms | baseline (+185%) |
| Short | Throughput | 2387 tok/s | 2806 tok/s | baseline (-15%) |
| Medium (1024→512) | TTFT mean | 2277 ms | 158 ms | baseline (+1340%, heavy-tailed — see below) |
| Medium | Throughput | 1079 tok/s | 2702 tok/s | baseline (-60%) |
| Long (2048→1024) | TTFT mean | 637 ms | 325 ms | baseline (+96%) |
| Long | Throughput | 2271 tok/s | 2623 tok/s | baseline (-13%) |
| All scenarios | TPOT (decode-phase per-token latency) | ~9.4-10.2 ms | ~9.5-10.5 ms | **disagg**, consistently, but by a much smaller margin than before |

Full breakdown: `python compare_results.py benchmark_results/disagg_singlenode_20260811_050239.json benchmark_results/baseline_singlenode_20260811_050239.json`

## Head-to-head: what the faster interconnect actually bought

The cleanest way to isolate disaggregation's own cost is **disagg TTFT minus baseline TTFT** in the same environment — that delta is roughly "the price of splitting prefill and decode into two processes and moving the KV cache between them," with everything else (model, flags, request shapes) held constant.

| Scenario | TCP excess TTFT (Pod1↔Pod2) | Single-node excess TTFT | Improvement |
|---|---|---|---|
| Short (4.4 MB KV/req) | 2885 − 881 = **2004 ms** | 323 − 114 = **210 ms** | ~9.6x |
| Medium (35 MB KV/req) | 18050 − 14044 = **4006 ms** | 2277 − 158 = **2119 ms** | ~1.9x (see caveat below) |
| Long (70 MB KV/req) | 38259 − 544 = **37715 ms** | 637 − 325 = **312 ms** | ~120x |

The **long** scenario is the clean confirmation of the original report's own prediction ("the gap would close on NVLink/InfiniBand-connected GPUs"): it has the largest KV cache transfer (~70 MB/request, ~560 MB across 8 concurrent requests), and that's exactly where the interconnect swap paid off most — a 120x cut in the disaggregation-specific TTFT tax. At ~12 GB/s, transferring 560 MB should take on the order of tens of ms; at ~100 Mbps it took ~45s. The measured numbers track that arithmetic.

KV cache footprint was re-derived on this hardware/software stack rather than assumed: server logs report `KV Cache is allocated. #tokens: 331444, K size: 5.69 GB, V size: 5.69 GB` on both the prefill and decode servers, i.e. **34.3 KB/token** — matching the original report's 34.4 KB/token almost exactly, so the two experiments are working from the same per-token cost.

## Why disaggregation still loses once bandwidth stops being the bottleneck

With transfer time down to tens of milliseconds, the residual TTFT/throughput gap has to come from somewhere else. The scheduler logs from this run pin down three concrete, non-bandwidth costs:

**1. One continuous-batching scheduler (baseline) vs. two independent, gated schedulers (disagg).** The baseline's log shows prefill chunks for new requests and decode steps for already-prefilled ones interleaved in the *same* scheduler iteration:

```
Prefill batch, #new-seq: 3, #new-token: 2048, ... #running-req: 1, #queue-req: 4
Prefill batch, #new-seq: 3, #new-token: 2048, ... #running-req: 3, #queue-req: 2
Prefill batch, #new-seq: 3, #new-token: 2048, ... #running-req: 5, #queue-req: 0
```

`#running-req` climbs while the queue drains — the GPU is decoding already-finished requests *while* it prefills the rest, so no request is ever blocked on "the other server." Compare the disaggregated decode server under the equivalent concurrent load:

```
Decode batch, #running-req: 1, ... #transfer-req: 7, ... gen throughput (token/s): 117.83
Decode batch, #running-req: 1, ... #transfer-req: 7, ... gen throughput (token/s): 117.56
```

Seven of eight requests sit in `#transfer-req` (prefill finished, KV not yet landed) for multiple consecutive scheduler ticks, and decode throughput craters to ~120 tok/s from its ~840 tok/s peak. This is the direct explanation for the medium scenario's heavy right-skew (mean 2277ms vs. median 232ms, P99 8.4s): medium's 1024-token prompts hit `chunked_prefill_size=2048`, so only 2 requests can be prefilled per step — more of the 8 concurrent requests end up piled up behind the transfer gate simultaneously than in the short or long scenarios, so more of them draw the multi-second tail. It's not a mysterious artifact; it's admission-control starvation, visible directly in `#transfer-req`.

**2. CUDA graphs are disabled on the prefill role, unconditionally.** Straight from the prefill log:

```
WARNING server_args.py:1851: Cuda graph is disabled for prefill server when piecewise cuda graph is not enabled.
```

This isn't a flag either report set — SGLang's own `server_args.py` forces `disable_cuda_graph=True` whenever `disaggregation_mode == "prefill"` unless piecewise CUDA graphs are explicitly enabled (neither run does). So the prefill server runs every forward pass in eager PyTorch mode — more CPU-side kernel-launch overhead and more latency variance, particularly at the small batch sizes it's actually running (`#new-seq: 1` or `2` most of the time). The baseline captures CUDA graphs up to batch size 24 and gets that speed on every decode step, including the ones it interleaves with prefill.

**3. The two-hop admission path itself.** Even with an instant transfer, a request has to fully clear two separate FCFS/chunked-prefill queues in sequence — prefill's, then decode's — gated by a real handshake (NIXL bootstrap, KV memory registration, transfer-complete notification) in between. The baseline has exactly one queue and zero cross-process handshakes; a request goes from "queued" to "generating tokens" inside a single scheduler.

All three of these are scheduling/architecture costs, not throughput costs — which is exactly why a 1000x bandwidth increase closed the *transfer-time* gap by 10-120x (see the table above) but left disaggregation still behind on every scenario. They'd still be there at 10x today's interconnect speed.

## The original baseline anomaly did not reproduce here — worth noting since it affected the original's conclusion

The original report's headline "+120% disagg win" on medium-scenario throughput rested on the baseline having a severe queuing outlier on that specific pod (explicitly flagged there as "an anomaly rather than a representative baseline number"). On this node, the baseline medium run is clean: TTFT mean 158ms, P99 338ms, no outlier, and it beats disagg by 60% on throughput instead of losing by 120%. Likewise, the original report's claim that monolithic serving produces *unstable* TPOT under prefill/decode contention (P99 spiking to 253.6ms) didn't reproduce either — this node's baseline TPOT is flat across every percentile (9.4-11.1ms) on all three scenarios. Both of those original observations were plausibly specific to that RunPod pod's hardware/software stack rather than general properties of monolithic serving, and this run's cleaner baseline is a useful correction to that part of the original conclusion.

## TPOT: still disagg's best case, but the margin shrank because baseline got better, not because disagg got worse

TPOT (per-token decode latency) is still consistently lower under disaggregation (9.4-10.2ms vs 9.5-10.5ms), reproducing the original's core theoretical claim — isolating decode's memory-bandwidth-bound work from prefill's compute-bound work does help decode-phase latency. But the margin dropped from the original's "12ms vs up to 253ms" to "9-10ms vs 9-11ms" — a few percent, not an order of magnitude — because the baseline stopped being unstable (see above), not because disaggregated decode got worse. On this hardware, TPOT alone isn't a strong enough win to justify disaggregation's other costs at this scale.

## Conclusion

The original report's central causal claim holds up under a real test: **the interconnect was the dominant bottleneck**, and replacing a ~100 Mbps cross-pod TCP overlay with a same-node PCIe path (~12 GB/s, still without NVLink or even P2P) cut disaggregation's TTFT penalty by roughly 10-120x depending on how much KV cache each request needed to move. That's the predicted result, and it's satisfying to see it land almost exactly where the original report's own back-of-envelope math said it would.

What doesn't hold up is the implicit hope that fixing the interconnect would flip the conclusion. It doesn't, at this scale: **for a 3B model at concurrency=8, prefill/decode disaggregation is still a net loss vs. a single monolithic server on every scenario for TTFT, E2E latency, and throughput**, even with the transfer channel roughly 1000x faster. The bottleneck moved from network bandwidth to the fixed per-request overhead of running two separate processes — a NIXL bootstrap handshake and cross-process orchestration for every single request — costs a monolithic server simply doesn't pay because it never leaves the process. No amount of additional bandwidth fixes a fixed-cost-per-request problem; that needs either fewer, larger transfers (batching, bigger models where the fixed cost amortizes over much more prefill compute) or a cheaper handshake path, not a faster pipe.

This is consistent with where the industry actually sees P/D disaggregation pay off: much larger models (prefill compute, not transfer, dominates TTFT), higher concurrency (where a shared GPU's decode-phase memory bandwidth becomes the real contention point baseline can't avoid), and multi-node clusters where independently scaling prefill vs. decode capacity is the point, not latency on a single pair of GPUs. Two 4090s in one box, serving a 3B model at concurrency 8, is close to the least favorable regime for this architecture regardless of interconnect — which is exactly what both experiments now show, for two different reasons (network-bound, then overhead-bound).
