"""Evaluate fixed within-city galleries, selective prediction, and box error decomposition."""

import argparse
import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from eval.common import (
    core_eval,
    group_summaries,
    make_report,
    save_report,
)
from eval.gallery_scaling import ranked_record


NOMINAL_EXTENT_PX = {150: 66.0, 200: 82.8, 250: 105.6, 300: 135.6}
DEFAULT_FOOTPRINT = [1183.0, 660.0]


def build_city_manifest(kml_dir, city_csv, satellite_dir, features):
    """Map satellite tile IDs to city names via coordinate join."""
    with Path(city_csv).open(encoding="utf-8") as stream:
        coord_to_city = {
            (round(float(row[2]), 7), round(float(row[3]), 7)): row[1]
            for row in csv.reader(stream)
            if len(row) == 4
        }
    gallery = []
    for path in sorted(Path(kml_dir).glob("*.kml")):
        look = ET.parse(path).find(".//{*}LookAt")
        lon = float(look.find("{*}longitude").text)
        lat = float(look.find("{*}latitude").text)
        label = path.stem.replace("_shifted", "")
        gallery.append(
            {
                "label": label,
                "city": coord_to_city[(round(lon, 7), round(lat, 7))],
                "longitude": lon,
                "latitude": lat,
                "satellite_path": str(Path(satellite_dir) / f"{label}.png"),
            }
        )
    label_city = {item["label"]: item["city"] for item in gallery}
    query_counts = Counter(
        label_city[label] for label in features["query_labels"] if label in label_city
    )
    gallery_counts = Counter(item["city"] for item in gallery)
    return {
        "gallery": gallery,
        "per_city": [
            {"city": city, "gallery": gallery_counts[city], "queries": query_counts[city]}
            for city in sorted(gallery_counts)
        ],
        "num_gallery": len(gallery),
        "num_queries": sum(query_counts.values()),
    }


def selective_prediction_table(records, fractions=(1.0, 0.5, 0.25, 0.1)):
    """Rank queries by top-1 minus top-2 similarity margin and score retained subsets."""
    scored = []
    for row in records:
        top_scores = row.get("top_scores", [])
        if len(top_scores) < 2:
            raise ValueError("Records must include at least top-2 scores for margin ranking.")
        margin = float(top_scores[0] - top_scores[1])
        scored.append((margin, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    n = len(scored)
    table = []
    for frac in fractions:
        keep = max(1, round(n * frac))
        subset = [row for _, row in scored[:keep]]
        hits = np.array([row["top1_correct"] for row in subset], dtype=bool)
        ious = np.array([row["iou"] for row in subset], dtype=np.float64)
        uiou = hits * ious
        table.append(
            {
                "retained_fraction": frac,
                "queries": keep,
                "R1_percent": float(hits.mean() * 100),
                "uIoU_percent": float(uiou.mean() * 100),
                "uAcc50_percent": float(((uiou > 0.5)).mean() * 100),
                "min_margin": float(scored[keep - 1][0]),
            }
        )
    return table


def _box_iou_np(pred, gt):
    inter_wh = np.maximum(np.minimum(pred[:, 2:], gt[:, 2:]) - np.maximum(pred[:, :2], gt[:, :2]), 0.0)
    inter = inter_wh[:, 0] * inter_wh[:, 1]
    area_p = np.maximum(pred[:, 2] - pred[:, 0], 0.0) * np.maximum(pred[:, 3] - pred[:, 1], 0.0)
    area_g = np.maximum(gt[:, 2] - gt[:, 0], 0.0) * np.maximum(gt[:, 3] - gt[:, 1], 0.0)
    return inter / (area_p + area_g - inter + 1e-12)


def box_center_size_diagnostics(records):
    """Decompose grounding errors into center localization vs. box extent estimation."""
    pred = np.array([row["pred_bbox"] for row in records], dtype=np.float64)
    gt = np.array([row["gt_bbox"] for row in records], dtype=np.float64)
    hits = np.array([bool(row["top1_correct"]) for row in records], dtype=bool)
    p_cx = (pred[:, 0] + pred[:, 2]) / 2.0
    p_cy = (pred[:, 1] + pred[:, 3]) / 2.0
    p_w = pred[:, 2] - pred[:, 0]
    p_h = pred[:, 3] - pred[:, 1]
    g_cx = (gt[:, 0] + gt[:, 2]) / 2.0
    g_cy = (gt[:, 1] + gt[:, 3]) / 2.0
    g_w = gt[:, 2] - gt[:, 0]
    g_h = gt[:, 3] - gt[:, 1]
    nom = np.array([NOMINAL_EXTENT_PX[int(row["height"])] for row in records], dtype=np.float64)

    def make_boxes(cx, cy, w, h):
        return np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)

    controls = {
        "learned_center_and_size": pred,
        "learned_center_nominal_extent": make_boxes(p_cx, p_cy, nom, nom),
        "learned_center_oracle_size": make_boxes(p_cx, p_cy, g_w, g_h),
        "oracle_center_learned_size": make_boxes(g_cx, g_cy, p_w, p_h),
    }
    rows = []
    for name, boxes in controls.items():
        ious = _box_iou_np(boxes, gt)
        uiou = hits * ious
        rows.append(
            {
                "box_construction": name,
                "conditional_iou_percent": float(ious[hits].mean() * 100) if hits.any() else None,
                "uIoU_percent": float(uiou.mean() * 100),
                "uAcc50_percent": float((uiou > 0.5).mean() * 100),
            }
        )
    return rows


@torch.inference_mode()
def evaluate(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features = torch.load(args.features, map_location="cpu", weights_only=False)
    manifest = build_city_manifest(
        args.kml_dir, args.city_csv, args.satellite_dir, features
    )
    save_report(manifest, args.output_dir / "city_manifest.json")
    include_map = core_eval.load_include_map(args.include_file) if args.include_file else {}
    gallery_lookup = {label: i for i, label in enumerate(features["gallery_labels"])}
    device = torch.device(args.device)
    records = []
    for city in sorted({row["city"] for row in manifest["gallery"]}):
        city_labels = [
            row["label"]
            for row in manifest["gallery"]
            if row["city"] == city and row["label"] in gallery_lookup
        ]
        city_set = set(city_labels)
        query_indices = [
            i for i, label in enumerate(features["query_labels"]) if label in city_set
        ]
        if not query_indices or not city_labels:
            continue
        gallery_indices = [gallery_lookup[label] for label in city_labels]
        local = {
            "query_labels": [features["query_labels"][i] for i in query_indices],
            "query_data": [features["query_data"][i] for i in query_indices],
            "gallery_labels": city_labels,
            "gallery_paths": [features["gallery_paths"][i] for i in gallery_indices],
        }
        gallery = features["gallery_features"][gallery_indices].float().to(device)
        queries = features["query_features"][query_indices].float()
        flat_gallery = gallery.flatten(0, 1).T
        for offset in range(0, len(queries), args.score_batch_size):
            block = queries[offset : offset + args.score_batch_size].to(device)
            scores = (
                (block @ flat_gallery)
                .view(len(block), len(city_labels), gallery.shape[1])
                .amax(2)
                .cpu()
            )
            for batch_index, values in enumerate(scores):
                index = offset + batch_index
                row = ranked_record(local, index, values, range(len(city_labels)))
                row.update(city=city, candidate_size=len(city_labels))
                records.append(row)
        print(f"{city}: {len(query_indices)} queries / {len(city_labels)} candidates")

    metadata = {
        **features["metadata"],
        "condition": "fixed_city_galleries",
        "num_samples": len(records),
        "num_gallery": manifest["num_gallery"],
        "candidate_size": "per_city",
    }
    report = make_report(records, metadata, include_map, args.footprint)
    per_city = group_summaries(
        report["query_records"], ["city"], metadata["sat_size"], args.footprint
    )
    macro_keys = ("recall@1", "recall@5", "recall@10", "uIoU", "ratio_uIoU_gt_0_25", "ratio_uIoU_gt_0_5")
    report["per_city"] = per_city
    report["macro"] = {key: statistics.mean(row[key] for row in per_city) for key in macro_keys}
    report["selective_prediction"] = selective_prediction_table(report["query_records"])
    report["box_error_decomposition"] = box_center_size_diagnostics(report["query_records"])
    save_report(report, args.output_dir / "fixed_city_report.json")
    print(
        f"Micro R@1={100 * report['overall']['recall@1']:.2f}%, "
        f"uIoU={100 * report['overall']['uIoU']:.2f}% | "
        f"Macro R@1={100 * report['macro']['recall@1']:.2f}%, "
        f"uIoU={100 * report['macro']['uIoU']:.2f}%"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--kml-dir", required=True, type=Path)
    parser.add_argument("--city-csv", required=True, type=Path)
    parser.add_argument("--satellite-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--include-file", default=None, type=Path)
    parser.add_argument("--footprint", nargs=2, type=float, default=DEFAULT_FOOTPRINT)
    parser.add_argument("--score-batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
