#!/usr/bin/env python3
"""
Compare two benchmark result JSON files (disaggregated vs baseline).

Usage:
    python compare_results.py disagg_results.json baseline_results.json
"""

import json
import sys


def load_results(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def compare_metric(disagg: dict, baseline: dict, metric: str) -> dict:
    d = disagg.get(metric, {})
    b = baseline.get(metric, {})
    comparison = {}
    for stat in ["mean", "median", "p95", "p99"]:
        dv = d.get(stat, 0)
        bv = b.get(stat, 0)
        if bv > 0:
            change_pct = ((dv - bv) / bv) * 100
        else:
            change_pct = 0.0
        comparison[stat] = {
            "disagg": round(dv, 2),
            "baseline": round(bv, 2),
            "change_pct": round(change_pct, 1),
            "better": "disagg" if dv < bv else ("baseline" if bv < dv else "tie"),
        }
    return comparison


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <disagg_results.json> <baseline_results.json>")
        sys.exit(1)

    disagg_results = load_results(sys.argv[1])
    baseline_results = load_results(sys.argv[2])

    # Match scenarios by name
    disagg_by_name = {r["scenario"]: r for r in disagg_results}
    baseline_by_name = {r["scenario"]: r for r in baseline_results}

    common = set(disagg_by_name.keys()) & set(baseline_by_name.keys())

    if not common:
        print("No matching scenarios found between the two result files.")
        sys.exit(1)

    print("\n" + "=" * 72)
    print("  DISAGGREGATED vs BASELINE COMPARISON")
    print("=" * 72)

    for scenario in sorted(common):
        d = disagg_by_name[scenario]
        b = baseline_by_name[scenario]

        if "error" in d or "error" in b:
            print(f"\n  {scenario}: SKIPPED (errors in one or both runs)")
            continue

        print(f"\n  Scenario: {scenario}")
        print(f"  Input/Output: {d.get('input_len', '?')}/{d.get('output_len', '?')} tokens")
        print("-" * 72)
        print(f"  {'Metric':<12} {'Stat':<8} {'Disagg (ms)':>12} {'Baseline (ms)':>14} {'Change':>10} {'Winner':>10}")
        print("-" * 72)

        for metric, label in [("ttft_ms", "TTFT"), ("tpot_ms", "TPOT"), ("e2e_ms", "E2E")]:
            comp = compare_metric(d, b, metric)
            for stat in ["mean", "median", "p95", "p99"]:
                c = comp[stat]
                sign = "+" if c["change_pct"] >= 0 else ""
                winner = c["better"]
                print(
                    f"  {label:<12} {stat:<8} {c['disagg']:>12.2f} {c['baseline']:>14.2f} "
                    f"{sign}{c['change_pct']:>8.1f}% {winner:>10}"
                )
            print()

        # Throughput comparison
        dt = d.get("throughput_tok_per_sec", 0)
        bt = b.get("throughput_tok_per_sec", 0)
        if bt > 0:
            tp_change = ((dt - bt) / bt) * 100
        else:
            tp_change = 0
        tp_winner = "disagg" if dt > bt else ("baseline" if bt > dt else "tie")
        print(
            f"  {'Throughput':<12} {'tok/s':<8} {dt:>12.1f} {bt:>14.1f} "
            f"{'+' if tp_change >= 0 else ''}{tp_change:>8.1f}% {tp_winner:>10}"
        )

    print("\n" + "=" * 72)
    print("  Note: Lower is better for TTFT/TPOT/E2E. Higher is better for throughput.")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
