"""Compute joint failure quadrants, shortlist headroom, and target-cluster bootstrap CIs."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


METRICS = (
    "R1_percent",
    "R5_percent",
    "R10_percent",
    "oracle_mIoU_percent",
    "oracle_Acc50_percent",
    "uIoU_percent",
    "uAcc25_percent",
    "uAcc50_percent",
)


def analyze_report(report_path, iou_threshold=0.5):
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    records = payload["query_records"]
    labels = sorted({row["gt_label"] for row in records})
    lookup = {label: i for i, label in enumerate(labels)}
    counts = np.zeros(len(labels), dtype=np.float64)
    per_target = np.zeros((len(labels), len(METRICS)), dtype=np.float64)
    quadrants = {
        "hit_grounded": 0,
        "hit_not_grounded": 0,
        "miss_grounded": 0,
        "miss_not_grounded": 0,
    }
    shortlist = {k: np.zeros(3, dtype=np.float64) for k in (1, 5, 10)}
    cond_hit, cond_miss = [], []

    for row in records:
        label = row["gt_label"]
        hit1 = bool(row["top1_correct"])
        hit5 = bool(row.get("top5_correct", False))
        hit10 = bool(row.get("top10_correct", False))
        iou = float(row["iou"])
        if not math.isfinite(iou):
            continue
        unified = iou if hit1 else 0.0
        idx = lookup[label]
        counts[idx] += 1.0
        per_target[idx] += np.array(
            [
                hit1,
                hit5,
                hit10,
                iou,
                iou > iou_threshold,
                unified,
                unified > 0.25,
                unified > 0.5,
            ],
            dtype=np.float64,
        )
        key = ("hit_" if hit1 else "miss_") + (
            "grounded" if iou > iou_threshold else "not_grounded"
        )
        quadrants[key] += 1
        (cond_hit if hit1 else cond_miss).append(iou)
        for k, accepted in ((1, hit1), (5, hit5), (10, hit10)):
            if accepted:
                shortlist[k] += np.array([1.0, iou, float(iou > iou_threshold)])

    per_target = (per_target / np.maximum(counts[:, None], 1.0)) * 100.0
    n = len(records)
    return {
        "labels": labels,
        "per_target": per_target,
        "failure_quadrants_percent": {k: v / n * 100.0 for k, v in quadrants.items()},
        "conditional_grounding": {
            "accepted_top1_mIoU_percent": float(np.mean(cond_hit) * 100.0) if cond_hit else None,
            "accepted_top1_Acc50_percent": float(np.mean(np.array(cond_hit) > iou_threshold) * 100.0) if cond_hit else None,
            "rejected_top1_mIoU_percent": float(np.mean(cond_miss) * 100.0) if cond_miss else None,
            "rejected_top1_Acc50_percent": float(np.mean(np.array(cond_miss) > iou_threshold) * 100.0) if cond_miss else None,
        },
        "ideal_shortlist_percent": {
            str(k): {
                "recall": float(v[0] / n * 100.0),
                "gated_oracle_IoU": float(v[1] / n * 100.0),
                "gated_oracle_Acc50": float(v[2] / n * 100.0),
            }
            for k, v in shortlist.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more evaluation JSON reports (e.g., across training seeds).",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=43)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [analyze_report(path, args.iou_threshold) for path in args.inputs]
    labels = results[0]["labels"]
    for item in results[1:]:
        if item["labels"] != labels:
            raise ValueError("All input reports must share the exact same target ID set.")
    matrix = np.stack([item["per_target"] for item in results])
    target_means = matrix.mean(axis=0)
    points = target_means.mean(axis=0)
    seed_points = matrix.mean(axis=1)

    rng = np.random.default_rng(args.bootstrap_seed)
    n_targets = len(labels)
    replicates = np.empty((args.replicates, len(METRICS)), dtype=np.float64)
    for start in range(0, args.replicates, 200):
        step = min(200, args.replicates - start)
        indices = rng.integers(0, n_targets, size=(step, n_targets))
        replicates[start : start + step] = target_means[indices].mean(axis=1)
    bounds = np.quantile(replicates, (0.025, 0.975), axis=0)

    ci_rows = [
        {
            "metric": metric,
            "estimate_percent": float(points[i]),
            "ci95_lower_percent": float(bounds[0, i]),
            "ci95_upper_percent": float(bounds[1, i]),
            "across_run_std_percent": (
                float(seed_points[:, i].std(ddof=1)) if len(results) > 1 else 0.0
            ),
        }
        for i, metric in enumerate(METRICS)
    ]
    with (args.output_dir / "target_cluster_ci.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ci_rows[0]))
        writer.writeheader()
        writer.writerows(ci_rows)

    summary = {
        "inputs": [str(Path(p).resolve()) for p in args.inputs],
        "num_runs": len(results),
        "num_targets": n_targets,
        "iou_threshold": args.iou_threshold,
        "bootstrap_replicates": args.replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "target_cluster_ci": ci_rows,
        "failure_quadrants_mean_percent": {
            key: float(np.mean([r["failure_quadrants_percent"][key] for r in results]))
            for key in results[0]["failure_quadrants_percent"]
        },
        "conditional_grounding_mean": {
            key: float(np.mean([r["conditional_grounding"][key] for r in results]))
            for key in results[0]["conditional_grounding"]
            if all(r["conditional_grounding"][key] is not None for r in results)
        },
        "ideal_shortlist_mean_percent": {
            k: {
                m: float(np.mean([r["ideal_shortlist_percent"][k][m] for r in results]))
                for m in results[0]["ideal_shortlist_percent"][k]
            }
            for k in ("1", "5", "10")
        },
    }
    (args.output_dir / "failure_and_shortlist.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["failure_quadrants_mean_percent"], indent=2))


if __name__ == "__main__":
    main()
