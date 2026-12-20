"""Plot measured, complete runs sharing a manifest; no planned/placeholder points."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .summarize import load_run, summarize_run


def plot(runs, output):
    summaries, metadata = [], []
    identities = None
    protocol = None
    for path in runs:
        run, manifest, records, _ = load_run(path)
        summary = summarize_run(path)
        if summary["status"] != "complete" or summary["accounting_incomplete"]:
            raise ValueError(f"Incomplete run/accounting cannot be plotted as complete: {path}")
        if not summary["completed"] or summary["online_latency_seconds"] is None:
            raise ValueError(f"No successful query timing: {path}")
        identity = (summary["manifest_sha256"], frozenset(r["query_id"] for r in records))
        current_protocol = (run["hardware"]["gpu_name"], run["config"]["batch_size"], run["config"]["concurrency"],
                            run["config"].get("task", "retrieval"))
        if identities is not None and identity != identities:
            raise ValueError("Cannot mix manifests or query sets")
        if protocol is not None and current_protocol != protocol:
            raise ValueError("Different GPU/batch/concurrency settings require separate figures")
        identities, protocol = identity, current_protocol
        summaries.append(summary)
        metadata.append(run)
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    labels = [f"{s['model']} / {s['precision']}\n{s['kind']}" for s in summaries]
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(summaries))))
    markers = {"pairwise": "o", "embedding": "s", "trained_embedding": "^"}
    binary = protocol[3] == "binary"
    primary_metric = "case_accuracy" if binary else "inclusion_r1"
    for index, (summary, color, label) in enumerate(zip(summaries, colors, labels)):
        memory = summary["memory"].get("peak_process_bytes") or summary["memory"]["peak_allocated_bytes"]
        x = summary["online_latency_seconds"]["median"]
        y = summary["metrics"][primary_metric]
        lo, hi = summary["ci95"][primary_metric]
        axes[0].scatter(x, y, s=max(35, (memory or 0) / 1024**3 * 12), marker=markers.get(summary["kind"], "s"), color=color, label=label)
        axes[0].errorbar(x, y, yerr=[[max(0, y - lo)], [max(0, hi - y)]], color=color, fmt="none", capsize=3)
        online = summary["online_GPU_hours_per_1000"]
        offline = summary["offline_amortized_GPU_hours_per_1000"]
        axes[1].bar(index, online, color=color)
        axes[1].bar(index, offline, bottom=online, color=color, hatch="///", alpha=.45)
        metrics = [("case_accuracy", "Case: all 100 correct"), ("pair_accuracy", "Pair accuracy")] if binary else [
            (f"inclusion_r{k}", f"R@{k}") for k in (1, 5, 10)]
        for k_index, (metric, title) in enumerate(metrics):
            axes[2].bar(index + (k_index - (len(metrics) - 1) / 2) * .24, summary["metrics"][metric], width=.24,
                        color=color, alpha=(.45, .7, 1)[k_index], label=title if index == 0 else None)
    axes[0].set(xscale="log", xlabel="Median complete-query online latency (s)",
                ylabel="Case accuracy (all 100 correct)" if binary else "Inclusion-aware R@1", ylim=(0, 1.03))
    axes[0].legend(fontsize=7)
    axes[1].set(ylabel="GPU-hours / 1,000 complete queries", xticks=range(len(labels)), xticklabels=labels)
    axes[1].set_title("Online + offline amortization (hatched)")
    axes[2].set(ylim=(0, 1.03), ylabel="Binary accuracy" if binary else "Inclusion-aware recall",
                xticks=range(len(labels)), xticklabels=labels)
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
        axis.tick_params(axis="x", labelsize=7)
    first = summaries[0]
    figure.suptitle(f"{first['planned']} queries, {manifest['protocol']['candidate_size']} candidates; {protocol[0]}, batch={protocol[1]}\n"
                   f"manifest {first['manifest_sha256'][:12]}; 95% location-cluster CI; offline amortized over {first['planned']} queries", fontsize=10)
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"benchmark.{suffix}", dpi=220)
    plt.close(figure)
    (output / "figure_sources.json").write_text(json.dumps({"runs": [str(p.resolve()) for p in runs], "summaries": summaries}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.runs, args.output)


if __name__ == "__main__":
    main()
