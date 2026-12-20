"""Evaluate zero-shot transfer from WideUAV checkpoints to real SUES-200 UAV queries."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval.common import (
    apply_config_to_args,
    core_eval,
    load_config,
    make_report,
    save_report,
    write_summary,
)


def _satellite_pixels(dataset, sample):
    with Image.open(sample["satellite_path"]) as img:
        sat_img = img.convert("RGB")
    target_h, target_w = dataset.sat_target_size
    sat_img = sat_img.resize((target_w, target_h), Image.BILINEAR)
    processed = dataset.processor_sat(
        images=sat_img,
        return_tensors="pt",
        do_resize=True,
        size={"height": target_h, "width": target_w},
    )
    return processed["pixel_values"].squeeze(0)


@torch.inference_mode()
def _satellite_regions(model, pixel_values, device):
    dummy_drone = torch.zeros(1, 3, 224, 224, device=device)
    sat = pixel_values.unsqueeze(0).to(device)
    _, _, _, _, regions, _, _ = model(dummy_drone, sat, angle=None)
    return F.normalize(regions, dim=2).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sues-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--heading-file", type=Path, default=None)
    parser.add_argument("--sat-size", type=int, nargs=2, default=[432, 768])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.sues_root / "manifest.json").read_text(encoding="utf-8"))
    headings = (
        json.loads(args.heading_file.read_text(encoding="utf-8"))
        if args.heading_file
        else None
    )
    heading_lookup = (
        {row["id"]: row["heading_45_deg"] for row in headings["samples"]}
        if headings
        else {}
    )
    payload = load_config(args.config)
    apply_config_to_args(args, payload)
    args.use_angle = headings is not None
    args.num_workers = 0
    args.test_crop_ratio = 1.0
    args.subset_heights = core_eval.DEFAULT_SUBSET_HEIGHTS
    args.subset_angles = core_eval.DEFAULT_SUBSET_ANGLES
    args.candidate_size = 100
    args.data_parallel_gpus = 1
    args.include_file = str(output / "include_map.json")
    Path(args.include_file).write_text("{}\n", encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    base = core_eval.create_loader(args).dataset
    base.samples = [
        {
            "satellite_path": str(args.sues_root / row["satellite_path"]),
            "drone_path": str(args.sues_root / row["query_path"]),
            "satellite_id": int(row["scene_id"]),
            "height": int(row["height"]),
            "angle": heading_lookup[row["id"]] if headings else -1,
            "bbox": row["bbox_xyxy"],
            "text_options": [""],
        }
        for row in manifest["queries"]
    ]
    loader = DataLoader(base, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = core_eval.load_model(args, device)
    anchors = core_eval.parse_anchors(device)

    queries, labels, records = [], [], []
    gallery, gallery_paths = {}, {}
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Evaluate SUES-200 queries"):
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
                pred, gt, anchors, best[:, 1], best[:, 2], image_wh, iou_threshold_list=[0.5, 0.25]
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
                        "angle": int(batch["angle"][i]) if headings else None,
                        "iou": float(ious[i]),
                        "center_distance": core_eval.center_distance(boxes[i], target[i]),
                        "drone_path": batch["drone_path"][i],
                        "satellite_path": batch["satellite_path"][i],
                        "pred_bbox": boxes[i].cpu().tolist(),
                        "gt_bbox": target[i].cpu().tolist(),
                    }
                )

    pool = {f"wideuav_{row['id']}": row for row in manifest["wideuav_pool"]}
    used_wide = sorted(
        {
            label
            for item in manifest["candidates"]
            for label in item["candidate_labels"]
            if label.startswith("wideuav_")
        }
    )
    negative_features = []
    for label in tqdm(used_wide, desc="Encode WideUAV negative tiles"):
        sample = {"satellite_path": pool[label]["satellite_path"], "bbox": [0, 0, 1, 1]}
        negative_features.append(
            _satellite_regions(model, _satellite_pixels(base, sample), device)[0]
        )

    sues_labels = list(gallery.keys())
    gallery_labels = sues_labels + used_wide
    gallery_paths_list = [gallery_paths[k] for k in sues_labels] + [
        pool[k]["satellite_path"] for k in used_wide
    ]
    gallery_features = torch.cat(
        [torch.stack([gallery[k] for k in sues_labels])]
        + ([torch.stack(negative_features)] if negative_features else [])
    )
    lookup = {label: i for i, label in enumerate(gallery_labels)}
    query_tensor = torch.cat(queries)

    scored_records = []
    for index, candidate in enumerate(manifest["candidates"]):
        cand_labels = candidate["candidate_labels"]
        cand_indices = [lookup[label] for label in cand_labels]
        scores = torch.einsum(
            "d,knd->kn", query_tensor[index], gallery_features[cand_indices]
        ).max(dim=1).values
        order = torch.argsort(scores, descending=True, stable=True).tolist()
        top1_label = cand_labels[order[0]]
        gt_label = candidate["query_id"]
        hit1 = top1_label == gt_label
        hit5 = gt_label in [cand_labels[i] for i in order[:5]]
        hit10 = gt_label in [cand_labels[i] for i in order[:10]]
        row = dict(records[index])
        row.update(
            {
                "sample_id": gt_label,
                "gt_label": gt_label,
                "pred_label": top1_label,
                "top1_correct": hit1,
                "top5_correct": hit5,
                "top10_correct": hit10,
                "uIoU": row["iou"] if hit1 else 0.0,
                "top_labels": [cand_labels[i] for i in order[:10]],
                "top_scores": scores[order[:10]].tolist(),
            }
        )
        scored_records.append(row)

    condition = "estimated_heading45" if headings else "no_geo"
    metadata = {
        "exp_name": f"{args.exp_name}_sues200_{condition}",
        "model_type": args.encoder_type,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "sat_size": {"height": args.sat_size[0], "width": args.sat_size[1]},
        "candidate_size": 100,
        "num_gallery": 100,
        "test_crop_ratio": 1.0,
    }
    footprint = manifest.get("footprint_m", [1183.0, 660.0])
    report = make_report(scored_records, metadata, {}, footprint)
    save_report(report, output / f"sues200_{condition}.json")
    write_summary([(metadata["exp_name"], report)], output / "summary.csv")
    fields = [
        "sample_id",
        "height",
        "angle",
        "pred_label",
        "top1_correct",
        "top5_correct",
        "top10_correct",
        "iou",
        "uIoU",
        "center_distance",
    ]
    with (output / "per_query.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scored_records)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
