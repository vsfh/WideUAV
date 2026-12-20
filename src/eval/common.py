"""Shared configuration, feature-loading, and reporting helpers for evaluation scripts."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import model as model_module
import test as core_eval


PATH_KEYS = (
    ("cache_dir", "CACHE_DIR", "data/cache/huggingface"),
    ("train_satellite_root", "TRAIN_SATELLITE_ROOT", "data/wideuav/satellite/train"),
    ("test_satellite_root", "TEST_SATELLITE_ROOT", "data/wideuav/satellite/test"),
    ("drone_image_root", "DRONE_IMAGE_ROOT", "data/wideuav/drone"),
    ("bbox_file", "BBOX_FILE", "data/wideuav/annotations/bboxes.json"),
    ("train_split_file", "TRAIN_SPLIT_FILE", "data/wideuav/splits/train.txt"),
    ("val_split_file", "VAL_SPLIT_FILE", "data/wideuav/splits/val.txt"),
    ("test_split_file", "TEST_SPLIT_FILE", "data/wideuav/splits/test.txt"),
    ("include_file", "INCLUDE_FILE", "data/wideuav/annotations/include.json"),
)


def resolve_path(value, root=PROJECT_ROOT):
    path = Path(value)
    return path if path.is_absolute() else (Path(root) / path).resolve()


def load_config(path):
    """Load a YAML or JSON configuration file."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def apply_config_to_args(args, payload, root=PROJECT_ROOT):
    """Populate evaluation namespace fields from a WideUAV config file."""
    config = payload["config"]
    args.exp_name = payload.get("exp_name", "wideuav_unisag")
    args.encoder_type = "ada"
    args.model_name = config.get("MODEL_NAME", core_eval.MODEL_NAME)
    args.use_ap = payload.get("use_ap", True)
    args.use_angle = config.get("USE_ANGLE_INPUT", True)
    args.use_heatmap = config.get("USE_HEATMAP_LOSS", True)
    args.heatmap_confidence_weight = config.get("HEATMAP_CONFIDENCE_WEIGHT", 0.5)
    for attr, key, default in PATH_KEYS:
        cli_value = getattr(args, attr, None)
        chosen = cli_value if cli_value is not None else config.get(key, default)
        setattr(args, attr, resolve_path(chosen, root))
    model_module.CACHE_DIR = str(args.cache_dir)
    return payload


def query_key(record, label=None):
    label = record["gt_label"] if label is None else label
    return (
        core_eval.normalize_label(label),
        int(record["height"]),
        int(record["angle"]),
    )


def apply_protocol(records, protocol, include_map):
    result = []
    for record in records:
        gt = core_eval.normalize_label(record["gt_label"])
        predicted = core_eval.normalize_label(record["pred_label"])
        positives = {gt}
        if protocol == "inclusion_oracle":
            positives.update(include_map.get(gt, set()))
        hit = predicted in positives
        row = dict(
            record,
            gt_label=gt,
            pred_label=predicted,
            top1_correct=hit,
            uIoU=record["iou"] if hit else 0.0,
        )
        for k in (5, 10):
            if "top_labels" in record:
                row[f"top{k}_correct"] = any(
                    core_eval.normalize_label(label) in positives
                    for label in record["top_labels"][:k]
                )
            elif protocol == "inclusion_oracle":
                row[f"top{k}_correct"] = record.get(f"top{k}_correct")
            else:
                row[f"top{k}_correct"] = None
        result.append(row)
    return result


def summarize(records, sat_size, footprint):
    available = {
        k: all(row[f"top{k}_correct"] is not None for row in records)
        for k in (5, 10)
    }
    rows = [
        dict(
            row,
            top5_correct=bool(row["top5_correct"]),
            top10_correct=bool(row["top10_correct"]),
        )
        for row in records
    ]
    metrics = core_eval.summarize(rows)
    for k, present in available.items():
        if not present:
            metrics[f"top{k}_hits"] = None
            metrics[f"recall@{k}"] = None
    scale = math.sqrt(
        (footprint[0] / sat_size["width"]) * (footprint[1] / sat_size["height"])
    )
    metrics.update(
        num_targets=len({row["gt_label"] for row in records}),
        ratio_uIoU_gt_0_5=sum(row["uIoU"] > 0.5 for row in rows) / len(rows),
        CDE_px=metrics["mean_center_distance"],
        uCDE_px=metrics["uCDE"],
        CDE_m=metrics["mean_center_distance"] * scale,
        uCDE_m=None if metrics["uCDE"] is None else metrics["uCDE"] * scale,
        uCDE_num_samples=metrics["top1_hits"],
        meters_per_pixel=scale,
    )
    return metrics


def group_summaries(records, keys, sat_size, footprint):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in keys)].append(row)
    return [
        dict(zip(keys, values), **summarize(rows, sat_size, footprint))
        for values, rows in sorted(groups.items())
    ]


def make_report(records, metadata, include_map, footprint):
    protocols = {}
    for protocol in ("exact_pair", "inclusion_oracle"):
        rows = apply_protocol(records, protocol, include_map)
        protocols[protocol] = {
            "overall": summarize(rows, metadata["sat_size"], footprint),
            "per_height": group_summaries(
                rows, ["height"], metadata["sat_size"], footprint
            ),
            "per_angle": group_summaries(
                rows, ["angle"], metadata["sat_size"], footprint
            ),
            "per_subset": group_summaries(
                rows, ["height", "angle"], metadata["sat_size"], footprint
            ),
        }
    exact_rows = apply_protocol(records, "exact_pair", include_map)
    return {
        **metadata,
        "primary_protocol": "exact_pair",
        "metric_definition": {
            "exact_pair": "Paired-tile IoU iff top-1 is the exact paired tile; otherwise zero.",
            "inclusion_oracle": "Accepted top-1 (including covering tiles) gates paired-tile oracle IoU.",
            "uCDE": "Mean paired-tile center error conditional on the protocol's top-1 hit.",
            "units": "Recall, IoU, and accuracy are fractions; CDE_px and CDE_m are explicit.",
            "thresholds": "Strict IoU > 0.25 / 0.5.",
            "missing_ranks": "null indicates ranked tile IDs were not saved.",
        },
        "footprint_m": list(footprint),
        "overall": protocols["exact_pair"]["overall"],
        "protocols": protocols,
        "query_records": exact_rows,
    }


def save_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def write_summary(reports, path):
    rows = []
    for name, report in reports:
        for protocol, results in report["protocols"].items():
            metrics = results["overall"]
            row = {
                "experiment": name,
                "protocol": protocol,
                "queries": metrics["num_samples"],
                "targets": metrics["num_targets"],
                "gallery_size": report["num_gallery"],
                "candidate_size": report["candidate_size"],
            }
            if "candidate_pool_policy" in report:
                row["candidate_pool_policy"] = report["candidate_pool_policy"]
                row["include_file_sha256"] = report.get("include_file_sha256")
            for column, key in (
                ("R1_percent", "recall@1"),
                ("R5_percent", "recall@5"),
                ("R10_percent", "recall@10"),
                ("oracle_mIoU_percent", "mean_iou"),
                ("uIoU_percent", "uIoU"),
                ("uAcc25_percent", "ratio_uIoU_gt_0_25"),
                ("uAcc50_percent", "ratio_uIoU_gt_0_5"),
            ):
                row[column] = None if metrics[key] is None else 100 * metrics[key]
            row.update(CDE_m=metrics["CDE_m"], uCDE_m=metrics["uCDE_m"])
            rows.append(row)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
