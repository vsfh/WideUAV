"""Generate weather/season/illumination variants for the full WideUAV test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from weather.effects import DEFAULT_SCENARIOS, SCENARIOS, apply_weather
from weather.generate import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    load_test_samples,
    read_rgb,
    stable_seed,
)

DEFAULT_OUTPUT = REPO_ROOT / "runs" / "weather_query"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def copy_descriptions(samples, source_root, output, scenarios):
    """Preserve any sidecar JSON files alongside transformed drone PNGs."""
    count = 0
    for relative_dir in sorted({str(Path(s["relative_path"]).parent) for s in samples}):
        for source in sorted((source_root / relative_dir).glob("*.json")):
            content = source.read_bytes()
            for scenario in scenarios:
                atomic_write(output / scenario / relative_dir / source.name, content)
                count += 1
    return count


def write_sample(sample, args):
    original = read_rgb(sample["drone_path"])
    source_hash = hashlib.sha256(Path(sample["drone_path"]).read_bytes()).hexdigest()
    records = []
    for scenario in args.scenarios:
        seed = stable_seed(args.seed, sample["relative_path"], scenario)
        result = apply_weather(original, scenario, args.strength, seed)
        path = args.output / scenario / sample["relative_path"]
        reused = False
        if path.exists():
            try:
                reused = np.array_equal(read_rgb(path), result)
            except (OSError, ValueError):
                pass
        if not reused:
            ok, encoded = cv2.imencode(
                ".png",
                cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_PNG_COMPRESSION, args.png_compression],
            )
            if not ok:
                raise OSError(f"Failed to encode {path}")
            atomic_write(path, encoded.tobytes())
            if not np.array_equal(read_rgb(path), result):
                raise RuntimeError(f"Output verification failed: {path}")
        records.append(
            {
                "source": sample["drone_path"],
                "source_sha256": source_hash,
                "output": str(path.relative_to(args.output)),
                "scenario": scenario,
                "seed": seed,
                "strength": args.strength,
                "reused": reused,
                "satellite_id": sample["satellite_id"],
                "height": sample["height"],
                "angle": sample["angle"],
                "bbox": sample.get("bbox"),
                "width": original.shape[1],
                "height_pixels": original.shape[0],
            }
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--drone-root", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--strength", type=float, default=0.65)
    parser.add_argument("--png-compression", type=int, choices=range(10), default=3)
    parser.add_argument("--limit", type=int, default=0, help="0 = full test split.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0 or not np.isfinite(args.strength) or not 0 <= args.strength <= 1:
        parser.error("Require workers >= 1, limit >= 0, and finite strength in [0, 1].")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Duplicate scenarios are not allowed.")
    args.output = args.output.resolve()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    samples, metadata = load_test_samples(args.drone_root, args.config)
    if args.limit:
        samples = samples[: args.limit]
    source_root = Path(metadata["drone_root"])
    if args.output == source_root or source_root in args.output.parents or args.output in source_root.parents:
        parser.error("Output and source drone root must be separate directories.")
    print(
        f"Test queries: {metadata['unique_drone_count']}; selected: {len(samples)}; "
        f"outputs: {len(samples) * len(args.scenarios)}",
        flush=True,
    )
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    sidecars = copy_descriptions(samples, source_root, args.output, args.scenarios)
    processed = reused = 0
    tmp_manifest = args.output / "manifest.jsonl.tmp"
    with tmp_manifest.open("w", encoding="utf-8") as manifest:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0, len(samples), 128):
                for records in pool.map(
                    lambda sample: write_sample(sample, args), samples[offset : offset + 128]
                ):
                    for record in records:
                        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                        reused += int(record["reused"])
                        processed += 1
                manifest.flush()
                print(
                    f"Verified {processed}/{len(samples) * len(args.scenarios)} outputs "
                    f"({reused} reused), elapsed {time.perf_counter() - start:.1f}s",
                    flush=True,
                )
    os.replace(tmp_manifest, args.output / "manifest.jsonl")
    report = {
        "state": "complete",
        "source_count": len(samples),
        "output_count": processed,
        "reused_outputs": reused,
        "copied_json_count": sidecars,
        "elapsed_seconds": time.perf_counter() - start,
        "gpu_memory_mib": 0,
        "workers": args.workers,
        "png_compression": args.png_compression,
    }
    atomic_write(args.output / "status.json", json.dumps(report, indent=2).encode())
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
