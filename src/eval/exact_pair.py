"""Re-score saved per-query predictions under exact-pair vs. inclusion-aware rules."""

import argparse
import json
from pathlib import Path

from eval.common import core_eval, make_report, save_report, write_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more JSON result files produced by src/test.py.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--include-file", default=str(core_eval.INCLUDE_FILE))
    parser.add_argument(
        "--footprint",
        nargs=2,
        type=float,
        default=[1183.0, 660.0],
        metavar=("WIDTH_M", "HEIGHT_M"),
        help="Full satellite evaluation tile footprint in meters.",
    )
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    include_map = core_eval.load_include_map(args.include_file)
    reports = []
    for source in args.inputs:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
        metadata = {
            key: payload[key]
            for key in (
                "model_type",
                "checkpoint",
                "sat_size",
                "candidate_size",
                "num_gallery",
                "test_crop_ratio",
                "seed",
                "exp_name",
            )
            if key in payload
        }
        metadata.update(
            source_result=str(Path(source).resolve()),
            include_file=str(Path(args.include_file).resolve()),
        )
        crop_ratio = payload.get("test_crop_ratio", 1.0)
        footprint = [side * crop_ratio for side in args.footprint]
        report = make_report(payload["query_records"], metadata, include_map, footprint)
        prefix = payload.get("exp_name", Path(source).parent.name)
        name = f"{prefix}_{Path(source).stem}"
        save_report(report, output / f"{name}_exact_pair.json")
        reports.append((name, report))
        metrics = report["overall"]
        print(
            f"{name}: exact R@1={metrics['recall@1']:.6f}, "
            f"uIoU={metrics['uIoU']:.6f}, queries={metrics['num_samples']}"
        )
    write_summary(reports, output / "summary.csv")


if __name__ == "__main__":
    main()
