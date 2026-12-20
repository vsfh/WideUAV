"""Plot measured 32-query retrieval quality against single-GPU inference cost.

All points must be complete runs on the exact same frozen query/candidate manifest.
Binary Yes/No case accuracy cannot be plotted as retrieval Recall@1.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vlm_benchmark.common import read_jsonl, sha256


FIELDS = ("model", "precision", "kind", "exact_r1", "exact_r5", "exact_r10",
          "exact_mrr", "inclusion_r1", "failure_rate", "p50_seconds", "p95_seconds",
          "online_gpu_hours_per_1000", "total_gpu_hours_32", "gpu_minutes_per_correct_r1",
          "peak_vram_gib",
          "input_tokens_per_query", "retry_attempts", "manifest_sha256", "run")


def inspect_run(path):
    path = Path(path)
    run = json.loads((path / "run.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    config = run["config"]
    hardware = run["hardware"]
    if (str(hardware.get("visible_devices")) != "1" or
            config.get("concurrency") != 4 or config.get("batch_size") != 1):
        raise ValueError(f"Frontier expects physical GPU1, concurrency=4, batch=1: {path}")
    if config.get("task", "retrieval") != "retrieval" or summary.get("task", "retrieval") != "retrieval":
        raise ValueError(f"Binary result is not retrieval accuracy: {path}")
    if (summary["status"] != "complete" or summary["planned"] != 32 or
            summary["completed"] + summary["failed"] != 32 or summary["attempted"] != 32):
        raise ValueError(f"Run must have terminal results for all 32 queries: {path}")
    if summary["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError(f"Manifest hash mismatch: {path}")
    manifest_path = Path(config["manifest"])
    if sha256(manifest_path) != config["manifest_sha256"]:
        raise ValueError(f"Frozen manifest bytes changed: {path}")
    manifest = json.loads(manifest_path.read_text())
    if len(manifest["queries"]) != 32 or len({q["location_id"] for q in manifest["queries"]}) != 32:
        raise ValueError(f"Expected one view of each of 32 locations: {path}")
    if any(len(q["candidate_ids"]) != 100 for q in manifest["queries"]):
        raise ValueError(f"Expected 100 frozen candidates for each query: {path}")
    records = read_jsonl(path / "results.jsonl")
    query_ids = {q["id"] for q in manifest["queries"]}
    if len(records) != 32 or {r["query_id"] for r in records} != query_ids:
        raise ValueError(f"Recorded queries disagree with manifest: {path}")
    if summary["accounting_incomplete"]:
        raise ValueError(f"Incomplete GPU-time accounting: {path}")
    latency = summary["online_latency_seconds"] or {}
    peak = summary["memory"].get("peak_process_bytes")
    if not peak:
        peak = summary["memory"].get("peak_device_bytes")
    tokens = [r.get("input_tokens") for r in records]
    online_hours = summary["gpu_seconds"]["online"] / 3600
    exact_correct = 32 * summary["metrics"]["exact_r1"]
    return {"model": summary["model"], "precision": summary["precision"],
            "kind": summary["kind"],
            **{key: summary["metrics"][key] for key in ("exact_r1", "exact_r5", "exact_r10", "exact_mrr", "inclusion_r1")},
            "ci95_exact_r1": summary["ci95"].get("exact_r1"),
            "failure_rate": summary["failure_rate"],
            "p50_seconds": latency.get("median"), "p95_seconds": latency.get("p95"),
            "online_gpu_hours_per_1000": online_hours / 32 * 1000,
            "total_gpu_hours_32": summary["full_run_GPU_hours"],
            "gpu_minutes_per_correct_r1": online_hours * 60 / exact_correct if exact_correct else None,
            "peak_vram_gib": peak / 2**30 if peak is not None else None,
            "input_tokens_per_query": sum(tokens) / 32 if all(x is not None for x in tokens) else None,
            "retry_attempts": summary["retry_attempts"],
            "manifest_sha256": summary["manifest_sha256"], "query_ids": query_ids,
            "gpu_name": hardware["gpu_name"],
            "run": str(path.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="PNG/SVG/CSV output stem")
    parser.add_argument("--baseline-model", default="unisag", help="Trained baseline; omit with empty string")
    parser.add_argument("--baseline-summary", type=Path,
                        help="Accuracy-only subset of an existing trained retrieval run; not a cost point")
    parser.add_argument("--hourly-rate", type=float, help="Optional user-supplied GPU rental price; must be sourced in caption")
    parser.add_argument("--currency", default="USD")
    args = parser.parse_args()
    if args.hourly_rate is not None and args.hourly_rate < 0:
        parser.error("--hourly-rate must be nonnegative")
    data = [inspect_run(run) for run in args.runs]
    hashes = {d["manifest_sha256"] for d in data}
    sets = {frozenset(d["query_ids"]) for d in data}
    if len(hashes) != 1 or len(sets) != 1 or len({d["gpu_name"] for d in data}) != 1:
        parser.error("All points need identical manifest, query IDs and GPU model")
    if len({d["model"] for d in data}) != len(data):
        parser.error("Use one run per model to keep labels unambiguous")
    if any(d["online_gpu_hours_per_1000"] is None or d["online_gpu_hours_per_1000"] <= 0 for d in data):
        parser.error("Every run needs measured positive online GPU time")
    data.sort(key=lambda d: d["online_gpu_hours_per_1000"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in FIELDS} for row in data)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    colors = plt.get_cmap("tab10")
    for i, row in enumerate(data):
        x = row["online_gpu_hours_per_1000"]
        y = 100 * row["exact_r1"]
        lo, hi = row["ci95_exact_r1"] or (row["exact_r1"], row["exact_r1"])
        marker = "D" if row["kind"] != "pairwise" else "o"
        vram = row["peak_vram_gib"]
        area = 120 if vram is None else 60 + 8 * vram
        ax.errorbar(x, y, yerr=[[y - 100*lo], [100*hi - y]], color=colors(i % 10),
                    capsize=3, linewidth=1.4, zorder=2)
        ax.scatter([x], [y], s=area, marker=marker, color=colors(i % 10),
                   edgecolors="white", linewidths=1, zorder=3)
        label = row["model"].replace("_", " ")
        ax.annotate(label, (x, y), xytext=(8, 7), textcoords="offset points", fontsize=9)
    best, frontier = -1, []
    for row in data:
        if row["exact_r1"] > best:
            frontier.append(row)
            best = row["exact_r1"]
    if len(frontier) > 1:
        ax.plot([d["online_gpu_hours_per_1000"] for d in frontier],
                [100*d["exact_r1"] for d in frontier], color="#777777", linestyle="--",
                linewidth=1, alpha=.65, zorder=1, label="Observed Pareto frontier")
    baseline = next((d for d in data if d["model"] == args.baseline_model), None)
    if args.baseline_summary is not None:
        if baseline is not None:
            parser.error("Baseline appears both as a point and accuracy-only reference")
        baseline = json.loads(args.baseline_summary.read_text())
        if baseline.get("queries") != 32 or baseline.get("manifest_sha256") != next(iter(hashes)):
            parser.error("Accuracy-only baseline does not match the frozen 32-query manifest")
    if baseline is not None:
        ax.axhline(100 * baseline["metrics"]["exact_r1"] if "metrics" in baseline else 100*baseline["exact_r1"],
                   color="#565656", linestyle="--", linewidth=1.2,
                   label=f"{args.baseline_model} R@1 = {100*(baseline['metrics']['exact_r1'] if 'metrics' in baseline else baseline['exact_r1']):.1f}%")
    ax.axhline(1, color="#999999", linestyle=":", linewidth=1, label="Random top-1 = 1%")
    ax.set_xscale("log")
    ax.set_xlabel("Online GPU-hours per 1,000 queries (100 candidates/query; lower is better)")
    ax.set_ylabel("Exact satellite Recall@1 (%)  ·  higher is better")
    ax.set_title("32 locations · one UAV view/location · identical 100-candidate retrieval")
    ax.grid(True, which="both", alpha=.18)
    ax.set_ylim(-2, min(103, max(20, max(100*d["exact_r1"] for d in data) + 17)))
    if baseline is not None or len(frontier) > 1:
        ax.legend(loc="lower right", frameon=True, fontsize=8)
    subtitle = "Error bars: 95% location bootstrap CI · area: peak VRAM"
    if args.hourly_rate is not None:
        subtitle += f" · GPU rental: {args.currency} {args.hourly_rate:g}/h supplied externally"
    fig.text(.5, .005, subtitle, ha="center", fontsize=8, color="#555555")
    fig.savefig(args.output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"runs": len(data), "manifest_sha256": next(iter(hashes)),
                      "models": [d["model"] for d in data], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
