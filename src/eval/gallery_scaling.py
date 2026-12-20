"""Extract features once, then score nested random, neighboring, and full galleries."""

import argparse
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from eval.common import (
    apply_config_to_args,
    core_eval,
    load_config,
    make_report,
    save_report,
    write_summary,
)


def nested_candidates(gallery_size, gt_index, query_index, seed, sizes):
    """Sample deterministic nested random candidate galleries per query."""
    negatives = [index for index in range(gallery_size) if index != gt_index]
    rng = random.Random(seed + query_index)
    sampled_sizes = sorted(size for size in set(sizes) if size < gallery_size)
    result = {gallery_size: list(range(gallery_size))}
    if not sampled_sizes:
        return result
    first = rng.sample(negatives, sampled_sizes[0] - 1)
    used = set(first)
    remaining = [index for index in negatives if index not in used]
    extra = rng.sample(remaining, sampled_sizes[-1] - sampled_sizes[0])
    for size in sampled_sizes:
        result[size] = first + [gt_index] + extra[: size - sampled_sizes[0]]
    return result


def neighboring_candidates(labels, kml_dir, size):
    """Select the closest gallery tiles by haversine distance to camera center."""
    if not 1 <= size <= len(labels):
        raise ValueError(f"Neighbor size must be between 1 and {len(labels)}.")
    coordinates = []
    for label in labels:
        root = ET.parse(Path(kml_dir) / f"{label}_shifted.kml").getroot()
        look = root.find(".//{*}LookAt")
        coordinates.append(
            [float(look.find("{*}latitude").text), float(look.find("{*}longitude").text)]
        )
    lat_lon = np.radians(coordinates)
    lat, lon = lat_lon[:, 0], lat_lon[:, 1]
    haversine = (
        np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
        + np.cos(lat[:, None])
        * np.cos(lat[None, :])
        * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
    )
    np.fill_diagonal(haversine, -1)
    ordered = np.argsort(haversine, axis=1, kind="stable")
    return ordered[:, :size].tolist()


def ranked_record(features, query_index, scores, candidates):
    candidates_tensor = torch.tensor(candidates, dtype=torch.long)
    k = min(10, candidates_tensor.numel())
    local = torch.argsort(scores[candidates_tensor], descending=True, stable=True)[:k]
    indices = candidates_tensor[local].tolist()
    labels = features["gallery_labels"]
    return {
        **features["query_data"][query_index],
        "query_index": query_index,
        "gt_label": features["query_labels"][query_index],
        "pred_label": labels[indices[0]],
        "pred_satellite_path": features["gallery_paths"][indices[0]],
        "top_labels": [labels[index] for index in indices],
        "top_scores": scores[indices].tolist(),
    }


@torch.inference_mode()
def extract(args):
    payload = load_config(args.config)
    apply_config_to_args(args, payload)
    args.test_crop_ratio = 1.0
    args.data_parallel_gpus = 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    loader = core_eval.create_loader(args)
    if args.limit_targets:
        target_ids = list(
            dict.fromkeys(sample["satellite_id"] for sample in loader.dataset.samples)
        )
        selected = set(target_ids[: args.limit_targets])
        loader.dataset.samples = [
            sample
            for sample in loader.dataset.samples
            if sample["satellite_id"] in selected
        ]
    model = core_eval.load_model(args, device)
    anchors = core_eval.parse_anchors(device)
    queries, labels, records = [], [], []
    gallery, gallery_paths = {}, {}
    start = time.perf_counter()
    for batch in tqdm(loader, desc="Extract features and oracle boxes"):
        query = batch["target_pixel_values"].to(device)
        satellite = batch["search_pixel_values"].to(device)
        gt = batch["bbox"].to(device)
        geo = core_eval.build_geo_features(batch, device) if args.use_angle else None
        pred, _, _, query_features, regions, refine, heatmap = model(
            query, satellite, angle=geo
        )
        queries.append(F.normalize(query_features, dim=1).cpu())
        regions = F.normalize(regions, dim=2).cpu()
        batch_labels = [
            core_eval.normalize_label(Path(p).stem) for p in batch["satellite_path"]
        ]
        labels.extend(batch_labels)
        pred = pred.view(pred.shape[0], 9, 5, pred.shape[-2], pred.shape[-1])
        if args.use_heatmap:
            pred = core_eval.add_heatmap_to_confidence(
                pred, heatmap, args.heatmap_confidence_weight
            )
        image_wh = (args.sat_size[1], args.sat_size[0])
        _, best = core_eval.build_target(
            gt, anchors, image_wh, (pred.shape[-1], pred.shape[-2])
        )
        _, _, _, _, boxes, target = core_eval.eval_iou_acc(
            pred,
            gt,
            anchors,
            best[:, 1],
            best[:, 2],
            image_wh,
            iou_threshold_list=[0.5, 0.25],
        )
        if "bbox" in refine:
            boxes, target = refine["bbox"].to(gt), gt
        ious = core_eval.bbox_iou(boxes, target, x1y1x2y2=True)
        for i, label in enumerate(batch_labels):
            if label not in gallery:
                gallery[label] = regions[i].clone()
                gallery_paths[label] = batch["satellite_path"][i]
            records.append(
                {
                    "gt_label": label,
                    "height": int(batch["height"][i]),
                    "angle": int(batch["angle"][i]),
                    "iou": float(ious[i]),
                    "center_distance": core_eval.center_distance(boxes[i], target[i]),
                    "drone_path": batch["drone_path"][i],
                    "satellite_path": batch["satellite_path"][i],
                    "pred_bbox": boxes[i].cpu().tolist(),
                    "gt_bbox": target[i].cpu().tolist(),
                }
            )
    gallery_labels = sorted(gallery)
    features = {
        "query_features": torch.cat(queries),
        "query_labels": labels,
        "query_data": records,
        "gallery_labels": gallery_labels,
        "gallery_paths": [gallery_paths[label] for label in gallery_labels],
        "gallery_features": torch.stack([gallery[label] for label in gallery_labels]),
        "metadata": {
            "model_type": args.encoder_type,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "config": str(Path(args.config).resolve()),
            "exp_name": args.exp_name,
            "sat_size": {"height": args.sat_size[0], "width": args.sat_size[1]},
            "test_crop_ratio": 1.0,
            "extraction_seed": args.seed,
            "num_gallery": len(gallery_labels),
            "num_samples": len(records),
            "training_seed": payload.get("seed"),
            "extraction_seconds": time.perf_counter() - start,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(features, output)
    print(f"Saved {len(records)} queries and {len(gallery_labels)} gallery tiles to {output}")


@torch.inference_mode()
def score(args):
    features = torch.load(args.features, map_location="cpu", weights_only=False)
    labels = features["gallery_labels"]
    gallery_size = len(labels)
    sizes = sorted(
        {gallery_size if value == "full" else int(value) for value in args.candidate_sizes}
    )
    if not args.skip_full_gallery:
        sizes = sorted(set(sizes + [gallery_size]))
    if not sizes or any(not 1 <= size <= gallery_size for size in sizes):
        raise ValueError(f"Candidate sizes must be between 1 and {gallery_size}.")
    output = Path(args.output_dir)
    if (output / "summary.csv").exists() and not args.overwrite_results:
        raise FileExistsError(
            f"{output} already contains results; pass --overwrite-results or choose a new directory."
        )
    include_map = core_eval.load_include_map(args.include_file) if args.include_file else {}
    conditions = {
        (f"random_{size}" if size < gallery_size else f"full_{size}"): []
        for size in sizes
    }
    neighbors = None
    if args.neighbor_size:
        if not args.kml_dir:
            raise ValueError("--kml-dir is required when --neighbor-size > 0.")
        neighbors = neighboring_candidates(labels, args.kml_dir, args.neighbor_size)
        conditions[f"neighbor_{args.neighbor_size}"] = []
    lookup = {label: index for index, label in enumerate(labels)}
    device = torch.device(args.device)
    gallery = features["gallery_features"].float().to(device)
    if gallery.ndim == 2:
        gallery = gallery.unsqueeze(1)
    query_features = features["query_features"].float()
    flat_gallery = gallery.flatten(0, 1).T
    for offset in tqdm(
        range(0, len(query_features), args.score_batch_size), desc="Score galleries"
    ):
        query = query_features[offset : offset + args.score_batch_size].to(device)
        scores = (
            (query @ flat_gallery)
            .view(len(query), gallery_size, gallery.shape[1])
            .amax(2)
            .cpu()
        )
        for local, values in enumerate(scores):
            index = offset + local
            gt = lookup[features["query_labels"][index]]
            candidate_sets = nested_candidates(gallery_size, gt, index, args.seed, sizes)
            for size in sizes:
                name = f"random_{size}" if size < gallery_size else f"full_{size}"
                conditions[name].append(
                    ranked_record(features, index, values, candidate_sets[size])
                )
            if neighbors is not None:
                nname = f"neighbor_{args.neighbor_size}"
                conditions[nname].append(ranked_record(features, index, values, neighbors[gt]))
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, records in conditions.items():
        size = int(name.rsplit("_", 1)[1])
        metadata = {
            **features["metadata"],
            "condition": name,
            "candidate_size": size,
            "num_gallery": gallery_size,
            "seed": args.seed,
            "features_file": str(Path(args.features).resolve()),
        }
        report = make_report(records, metadata, include_map, args.footprint)
        save_report(report, output / f"{name}.json")
        reports.append((name, report))
        overall = report["overall"]
        print(
            f"{name}: R@1={100 * overall['recall@1']:.2f}%, "
            f"uIoU={100 * overall['uIoU']:.2f}%, "
            f"uAcc@25={100 * overall['ratio_uIoU_gt_0_25']:.2f}%"
        )
    write_summary(reports, output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser("extract", help="Extract query/gallery features and oracle boxes.")
    ext.add_argument("--config", required=True)
    ext.add_argument("--checkpoint", required=True)
    ext.add_argument("--output", required=True)
    ext.add_argument("--drone-image-root", default=None)
    ext.add_argument("--batch-size", type=int, default=8)
    ext.add_argument("--num-workers", type=int, default=4)
    ext.add_argument("--sat-size", type=int, nargs=2, default=[432, 768])
    ext.add_argument(
        "--subset-heights", type=int, nargs="*", default=core_eval.DEFAULT_SUBSET_HEIGHTS
    )
    ext.add_argument(
        "--subset-angles", type=int, nargs="*", default=core_eval.DEFAULT_SUBSET_ANGLES
    )
    ext.add_argument("--limit-targets", type=int, default=0)
    ext.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    ext.add_argument("--seed", type=int, default=43)

    sc = sub.add_parser("score", help="Score cached features across gallery sizes.")
    sc.add_argument("--features", required=True)
    sc.add_argument("--output-dir", required=True)
    sc.add_argument("--include-file", default=str(core_eval.INCLUDE_FILE))
    sc.add_argument(
        "--candidate-sizes", nargs="+", default=["100", "200", "400", "600", "1000", "full"]
    )
    sc.add_argument("--skip-full-gallery", action="store_true")
    sc.add_argument("--neighbor-size", type=int, default=0)
    sc.add_argument("--kml-dir", default=None)
    sc.add_argument("--score-batch-size", type=int, default=64)
    sc.add_argument("--footprint", nargs=2, type=float, default=[1183.0, 660.0])
    sc.add_argument("--overwrite-results", action="store_true")
    sc.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    sc.add_argument("--seed", type=int, default=43)

    args = parser.parse_args()
    (extract if args.command == "extract" else score)(args)


if __name__ == "__main__":
    main()
