#!/usr/bin/env python3
"""
Custom benchmark script for SGLang disaggregated prefill/decode.
Measures TTFT, TPOT, and E2E latency with streaming responses.

Usage:
    python benchmark_custom.py --host 127.0.0.1 --port 8000
    python benchmark_custom.py --host 127.0.0.1 --port 8000 --num-requests 50 --concurrency 8
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field

import aiohttp


@dataclass
class RequestMetrics:
    ttft: float = 0.0         # Time to first token (seconds)
    e2e: float = 0.0          # End-to-end latency (seconds)
    output_tokens: int = 0    # Number of output tokens
    tpot: float = 0.0         # Time per output token (seconds)
    input_len: int = 0
    error: str = ""


@dataclass
class BenchmarkResult:
    scenario: str
    num_requests: int
    concurrency: int
    input_len: int
    output_len: int
    metrics: list = field(default_factory=list)

    def summary(self) -> dict:
        successful = [m for m in self.metrics if not m.error]
        failed = [m for m in self.metrics if m.error]

        if not successful:
            return {"scenario": self.scenario, "error": "All requests failed"}

        ttfts = [m.ttft * 1000 for m in successful]  # convert to ms
        tpots = [m.tpot * 1000 for m in successful]
        e2es = [m.e2e * 1000 for m in successful]

        def percentile(data, p):
            sorted_data = sorted(data)
            idx = int(len(sorted_data) * p / 100)
            return sorted_data[min(idx, len(sorted_data) - 1)]

        return {
            "scenario": self.scenario,
            "num_requests": self.num_requests,
            "successful": len(successful),
            "failed": len(failed),
            "input_len": self.input_len,
            "output_len": self.output_len,
            "ttft_ms": {
                "mean": statistics.mean(ttfts),
                "median": statistics.median(ttfts),
                "p95": percentile(ttfts, 95),
                "p99": percentile(ttfts, 99),
                "min": min(ttfts),
                "max": max(ttfts),
            },
            "tpot_ms": {
                "mean": statistics.mean(tpots),
                "median": statistics.median(tpots),
                "p95": percentile(tpots, 95),
                "p99": percentile(tpots, 99),
                "min": min(tpots),
                "max": max(tpots),
            },
            "e2e_ms": {
                "mean": statistics.mean(e2es),
                "median": statistics.median(e2es),
                "p95": percentile(e2es, 95),
                "p99": percentile(e2es, 99),
                "min": min(e2es),
                "max": max(e2es),
            },
            "throughput_tok_per_sec": sum(m.output_tokens for m in successful)
            / (max(m.e2e for m in successful)),
        }


# Generate a random-ish prompt of approximately `num_tokens` tokens
def make_prompt(num_tokens: int) -> str:
    # ~1 token per 4 chars for English text
    base = "Repeat the following passage and then write a creative continuation: "
    filler = "The quick brown fox jumps over the lazy dog. " * (num_tokens // 10 + 1)
    return (base + filler)[: num_tokens * 4]


async def send_streaming_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    input_len: int,
) -> RequestMetrics:
    metrics = RequestMetrics(input_len=input_len)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
    }

    start_time = time.perf_counter()
    first_token_time = None
    token_count = 0

    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                metrics.error = f"HTTP {resp.status}: {await resp.text()}"
                metrics.e2e = time.perf_counter() - start_time
                return metrics

            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if not decoded.startswith("data: "):
                    continue
                data_str = decoded[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    choices = data.get("choices", [])
                    if choices and choices[0].get("text", ""):
                        token_count += 1
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                except json.JSONDecodeError:
                    continue

    except Exception as e:
        metrics.error = str(e)
        metrics.e2e = time.perf_counter() - start_time
        return metrics

    end_time = time.perf_counter()
    metrics.e2e = end_time - start_time
    metrics.output_tokens = token_count

    if first_token_time is not None:
        metrics.ttft = first_token_time - start_time

    if token_count > 1 and first_token_time is not None:
        metrics.tpot = (end_time - first_token_time) / (token_count - 1)
    elif token_count == 1:
        metrics.tpot = 0.0

    return metrics


async def run_scenario(
    host: str,
    port: int,
    model: str,
    scenario_name: str,
    input_len: int,
    output_len: int,
    num_requests: int,
    concurrency: int,
) -> BenchmarkResult:
    url = f"http://{host}:{port}/v1/completions"
    result = BenchmarkResult(
        scenario=scenario_name,
        num_requests=num_requests,
        concurrency=concurrency,
        input_len=input_len,
        output_len=output_len,
    )

    sem = asyncio.Semaphore(concurrency)
    prompt = make_prompt(input_len)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300)
    ) as session:

        async def bounded_request():
            async with sem:
                return await send_streaming_request(
                    session, url, model, prompt, output_len, input_len
                )

        tasks = [bounded_request() for _ in range(num_requests)]
        result.metrics = await asyncio.gather(*tasks)

    return result


def print_summary(summary: dict):
    print(f"\n{'='*60}")
    print(f"  Scenario: {summary['scenario']}")
    print(f"  Requests: {summary.get('successful', 0)}/{summary.get('num_requests', 0)} successful")
    print(f"  Input/Output tokens: {summary.get('input_len', '?')}/{summary.get('output_len', '?')}")
    print(f"{'='*60}")

    if "error" in summary:
        print(f"  ERROR: {summary['error']}")
        return

    for metric_name, label in [
        ("ttft_ms", "TTFT (ms)"),
        ("tpot_ms", "TPOT (ms)"),
        ("e2e_ms", "E2E  (ms)"),
    ]:
        m = summary[metric_name]
        print(f"\n  {label}:")
        print(f"    Mean:   {m['mean']:>10.2f}")
        print(f"    Median: {m['median']:>10.2f}")
        print(f"    P95:    {m['p95']:>10.2f}")
        print(f"    P99:    {m['p99']:>10.2f}")
        print(f"    Min:    {m['min']:>10.2f}")
        print(f"    Max:    {m['max']:>10.2f}")

    print(f"\n  Throughput: {summary['throughput_tok_per_sec']:.1f} tokens/sec")


async def main():
    parser = argparse.ArgumentParser(description="Benchmark SGLang disaggregated P/D")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--num-requests", type=int, default=30, help="Requests per scenario")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output-file", default=None, help="Save results to JSON file")
    parser.add_argument(
        "--scenarios",
        default="all",
        choices=["all", "short", "medium", "long"],
        help="Which scenarios to run",
    )
    args = parser.parse_args()

    scenarios = {
        "short": ("Short (chatbot)", 128, 256),
        "medium": ("Medium (doc Q&A)", 1024, 512),
        "long": ("Long (heavy)", 2048, 1024),
    }

    if args.scenarios != "all":
        scenarios = {args.scenarios: scenarios[args.scenarios]}

    print(f"\nBenchmarking http://{args.host}:{args.port}")
    print(f"Model: {args.model}")
    print(f"Requests per scenario: {args.num_requests}, Concurrency: {args.concurrency}\n")

    all_summaries = []

    for key, (name, input_len, output_len) in scenarios.items():
        print(f"\n--- Running: {name} (input={input_len}, output={output_len}) ---")
        result = await run_scenario(
            args.host,
            args.port,
            args.model,
            name,
            input_len,
            output_len,
            args.num_requests,
            args.concurrency,
        )
        summary = result.summary()
        print_summary(summary)
        all_summaries.append(summary)

    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    asyncio.run(main())
