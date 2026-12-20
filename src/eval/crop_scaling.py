"""Evaluate oracle grounding across satellite crop ratios vs. the center prior."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from eval.common import apply_config_to_args, core_eval, load_config, save_report


NOMINAL_EXTENT_PX = {150: 66.0, 200: 82.8, 250: 105.6, 300: 135.6}


def center_prior_metrics(records, width, height):
    """Score a nominal altitude-conditioned box placed at the tile/crop center."""
    ious, cdes, acc50, disps = [], [], [], []
    for row in records:
        gx1, gy1, gx2, gy2 = row["gt_bbox"]
        g_cx = (gx1 + gx2) / 2.0
        g_cy = (gy1 + gy2) / 2.0
        side = NOMINAL_EXTENT_PX[int(row["height"])]
        px1, py1 = (width - side) / 2.0, (height - side) / 2.0
        px2, py2 = (width + side) / 2.0, (height + side) / 2.0
        ix = max(0.0, min(px2, gx2) - max(px1, gx1))
        iy = max(0.0, min(py2, gy2) - max(py1, gy1))
        inter = ix * iy
        union = side * side + max(gx2 - gx1, 0.0) * max(gy2 - gy1, 0.0) - inter
        iou = inter / (union + 1e-12)
        ious.append(iou)
        acc50.append(iou > 0.5)
        cdes.append(math.hypot(g_cx - width / 2.0, g_cy - height / 2.0))
        disps.append(math.hypot((g_cx - width / 2.0) / width, (g_cy - height / 2.0) / height))
    return {
        "mean_normalized_displacement": float(np.mean(disps)),
        "prior_mIoU_percent": float(np.mean(ious) * 100.0),
        "prior_Acc50_percent": float(np.mean(acc50) * 100.0),
        "prior_CDE_px": float(np.mean(cdes)),
    }


@torch.inference_mode()
def evaluate_ratio(args, model, anchors, ratio, device):
    args.test_crop_ratio = ratio
    loader = core_eval.create_loader(args)
    if args.limit_targets:
        target_ids = list(
            dict.fromkeys(sample["satellite_id"] for sample in loader.dataset.samples)
        )
        selected = set(target_ids[: args.limit_targets])
        loader.dataset.samples = [
            s for s in loader.dataset.samples if s["satellite_id"] in selected
        ]
    image_wh = (args.sat_size[1], args.sat_size[0])
    scale = math.sqrt(
        (args.footprint[0] * ratio / image_wh[0])
        * (args.footprint[1] * ratio / image_wh[1])
    )
    records = []
    for batch in tqdm(loader, desc=f"Crop ratio {ratio}"):
        query = batch["target_pixel_values"].to(device)
        satellite = batch["search_pixel_values"].to(device)
        gt = batch["bbox"].to(device)
        geo = core_eval.build_geo_features(batch, device) if args.use_angle else None
        pred, _, _, _, _, refine, heatmap = model(query, satellite, angle=geo)
        pred = pred.view(pred.shape[0], 9, 5, pred.shape[-2], pred.shape[-1])
        if args.use_heatmap:
            pred = core_eval.add_heatmap_to_confidence(
                pred, heatmap, args.heatmap_confidence_weight
            )
        _, best = core_eval.build_target(
            gt, anchors, image_wh, (pred.shape[-1], pred.shape[-2])
        )
        _, _, _, _, boxes, target = core_eval.eval_iou_acc(
            pred, gt, anchors, best[:, 1], best[:, 2], image_wh, iou_threshold_list=[0.5, 0.25]
        )
        if "bbox" in refine:
            boxes, target = refine["bbox"].to(gt), gt
        ious = core_eval.bbox_iou(boxes, target, x1y1x2y2=True)
        for i in range(len(batch["height"])):
            records.append(
                {
                    "height": int(batch["height"][i]),
                    "angle": int(batch["angle"][i]),
                    "iou": float(ious[i]),
                    "center_distance_px": core_eval.center_distance(boxes[i], target[i]),
                    "gt_bbox": target[i].cpu().tolist(),
                }
            )
    ious_arr = np.array([r["iou"] for r in records], dtype=np.float64)
    cdes_arr = np.array([r["center_distance_px"] for r in records], dtype=np.float64)
    return {
        "crop_ratio": ratio,
        "footprint_m": [args.footprint[0] * ratio, args.footprint[1] * ratio],
        "queries": len(records),
        "learned_mIoU_percent": float(ious_arr.mean() * 100.0),
        "learned_Acc25_percent": float((ious_arr > 0.25).mean() * 100.0),
        "learned_Acc50_percent": float((ious_arr > 0.5).mean() * 100.0),
        "learned_CDE_m": float(cdes_arr.mean() * scale),
        **center_prior_metrics(records, image_wh[0], image_wh[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--footprint", nargs=2, type=float, default=[1183.0, 660.0])
    parser.add_argument("--sat-size", type=int, nargs=2, default=[432, 768])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit-targets", type=int, default=0)
    parser.add_argument(
        "--subset-heights", type=int, nargs="*", default=core_eval.DEFAULT_SUBSET_HEIGHTS
    )
    parser.add_argument(
        "--subset-angles", type=int, nargs="*", default=core_eval.DEFAULT_SUBSET_ANGLES
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    payload = load_config(args.config)
    apply_config_to_args(args, payload)
    args.data_parallel_gpus = 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = core_eval.load_model(args, device)
    anchors = core_eval.parse_anchors(device)
    rows = [evaluate_ratio(args, model, anchors, ratio, device) for ratio in args.ratios]
    save_report({"rows": rows}, args.output_dir / "crop_scaling.json")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
