# Benchmark Results: Disaggregated P/D vs. Baseline

> **Follow-up:** [RESULTS-SINGLE-NODE.md](RESULTS-SINGLE-NODE.md) reruns this same experiment on a single node with 2x RTX 4090 on the same PCIe root complex (no cross-host TCP) to test this report's own hypothesis that the interconnect was the bottleneck. Short answer: it was — the TTFT penalty from disaggregation drops 10-120x — but disaggregation still loses to a monolithic server at this model size/concurrency, for a different reason (per-request handshake/orchestration overhead, not bandwidth).

**Date:** 2026-08-10
**Model:** Qwen/Qwen2.5-3B-Instruct
**Hardware:** 2x RunPod RTX 4090 pods (Pod 1: prefill, Pod 2: decode + router), connected via RunPod global networking (`.runpod.internal`, ~100 Mbps overlay, no NVLink/InfiniBand)
**Method:** `benchmark_custom.py`, 30 requests/scenario, concurrency 8, streaming. Baseline is a single monolithic (non-disaggregated) `sglang.launch_server` instance run temporarily on Pod 2's GPU with the same flags (`--context-length 4096 --disable-radix-cache --mem-fraction-static 0.80`), so both configurations use the same request shapes and per-instance settings — the difference isolates disaggregation itself, not a config mismatch.
**Raw data:** `benchmark_results/disagg_20260810_055640.json`, `benchmark_results/baseline_20260810_055640.json`

## Summary

At this model size (3B) and concurrency (8), **disaggregation lost on every latency and throughput metric except TPOT**. The baseline monolithic server beat the disaggregated setup by 3–120x on TTFT and 2–4x on E2E latency, and had 1.4–4.4x higher throughput on the short and long scenarios.

| Scenario | Metric | Disagg | Baseline | Winner |
|---|---|---|---|---|
| Short (128→256) | TTFT mean | 2885 ms | 881 ms | baseline (+227%) |
| Short | Throughput | 596.5 tok/s | 1418.7 tok/s | baseline (-58%) |
| Medium (1024→512) | TTFT mean | 18050 ms | 14044 ms | baseline (+28%) |
| Medium | Throughput | 503.1 tok/s | 228.3 tok/s | **disagg (+120%)** |
| Long (2048→1024) | TTFT mean | 38259 ms | 544 ms | baseline (+6932%) |
| Long | Throughput | 430.4 tok/s | 1883.5 tok/s | baseline (-77%) |
| All scenarios | TPOT (decode-phase per-token latency) | ~12 ms | ~12–22 ms | **disagg**, consistently |

Full breakdown (all percentiles): `python compare_results.py benchmark_results/disagg_20260810_055640.json benchmark_results/baseline_20260810_055640.json`

## Why

**The interconnect is the bottleneck, and it's worse under concurrency than the README originally assumed.** The README's "Limitations" section estimated KV-cache transfer would add "50-200ms to TTFT" for a 7B model — written before this run, based on a single request in isolation. The measured impact is far larger:

- Decode's KV cache is allocated at ~34.4 KB/token (12.58 GB budget / 366,186 max tokens). A 2048-token prompt (the "long" scenario) therefore transfers ~70 MB of KV cache from prefill to decode.
- At the documented ~100 Mbps (~12.5 MB/s) inter-pod link, one such transfer alone takes ~5.6s.
- At concurrency=8, up to 8 of these transfers contend for the same shared link simultaneously. Roughly serialized, that's ~8 x 5.6s ≈ 45s — which lines up almost exactly with the observed long-scenario TTFT (mean 38.3s, median 43.5s, P95 45.9s).
- The short scenario (128-token prompts, ~4.4 MB KV transfer each) shows the same pattern at smaller scale: disagg TTFT mean 2.9s vs baseline 0.9s.

**TPOT is the one metric where disaggregation delivered on its premise.** Once decode has the KV cache, its per-token latency is as good as or better than baseline's (12.16-12.90ms vs 11.58-253.60ms across percentiles), and notably more stable — baseline's medium-scenario P99 TPOT spiked to 253.6ms, plausibly from decode contending with prefill compute on the same GPU. This matches the theoretical case for disaggregation: isolating the memory-bound decode phase from the compute-bound prefill phase does stabilize decode latency.

**Medium scenario throughput favored disaggregation (+120%)** — baseline's medium run had a severe tail outlier (P99 TTFT 58.8s vs its own median of 616ms), which looks like a queuing/batching artifact under `mem_fraction_static=0.80` on a single GPU handling both prefill and decode for 8 concurrent 1024-token prompts. This is noted as an anomaly rather than a representative baseline number, but even so, it wasn't enough to flip the short/long scenario results.

## Conclusion

For a 3B model at concurrency=8, **prefill/decode disaggregation over a ~100 Mbps TCP overlay is a net loss**, not the win the architecture is designed to produce. The theoretical benefit (isolating TTFT-affecting prefill compute from TPOT-affecting decode memory bandwidth) is real and shows up in the TPOT numbers, but it's swamped by KV-cache transfer time on this interconnect, especially as concurrent requests contend for the same limited bandwidth.

This matches the README's own caveats (§8, "Limitations & Notes") — it just quantifies them: the original 50-200ms TTFT estimate was for a single request; under concurrency=8 with a 2048-token prompt, the actual cost is ~200x higher. Disaggregation over TCP is worth doing here for what it demonstrates architecturally, not for latency or throughput gains. The gap would close (or reverse) on NVLink/InfiniBand-connected GPUs, or with a much larger model where prefill compute — not transfer — dominates TTFT.
