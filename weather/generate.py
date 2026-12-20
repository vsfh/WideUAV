"""Generate a preview subset of weather/season/illumination variants for WideUAV."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from weather.effects import DEFAULT_SCENARIOS, SCENARIOS, apply_weather

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "weather" / "outputs" / "preview_subset"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _resolve(value):
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_test_samples(drone_root=None, config_path=DEFAULT_CONFIG):
    """Instantiate WideUAV's test split from src/dataset.py without loading models."""
    dataset_path = REPO_ROOT / "src" / "dataset.py"
    spec = importlib.util.spec_from_file_location("wideuav_weather_dataset", dataset_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["config"]
    dataset = module.ShiftedSatelliteDroneDataset(
        processor=None,
        processor_sat=None,
        tokenizer=None,
        split="test",
        train_satellite_root=str(_resolve(cfg["TRAIN_SATELLITE_ROOT"])),
        test_satellite_root=str(_resolve(cfg["TEST_SATELLITE_ROOT"])),
        drone_image_root=str(_resolve(drone_root or cfg["DRONE_IMAGE_ROOT"])),
        bbox_file=str(_resolve(cfg["BBOX_FILE"])),
        train_split_file=str(_resolve(cfg["TRAIN_SPLIT_FILE"])),
        val_split_file=str(_resolve(cfg["VAL_SPLIT_FILE"])),
        test_split_file=str(_resolve(cfg["TEST_SPLIT_FILE"])),
    )
    root = Path(dataset.drone_image_root).resolve()
    samples = []
    seen = set()
    for sample in dataset.samples:
        key = str(Path(sample["drone_path"]).resolve().relative_to(root))
        if key not in seen:
            samples.append({**sample, "relative_path": key})
            seen.add(key)
    return samples, {
        "dataset_source": str(dataset_path),
        "dataset_source_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "test_split_file": str(dataset.test_split_file),
        "drone_root": str(root),
        "dataset_sample_count": len(dataset.samples),
        "unique_drone_count": len(samples),
    }


def stable_seed(seed, relative_path, scenario):
    value = f"{seed}:{relative_path}:{scenario}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def quality_metrics(source, output):
    gray_a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradients = []
    for gray in (gray_a, gray_b):
        gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
        gradients.append(
            np.concatenate(
                [
                    cv2.Sobel(gray, cv2.CV_32F, 1, 0).ravel(),
                    cv2.Sobel(gray, cv2.CV_32F, 0, 1).ravel(),
                ]
            )
        )
    denom = np.linalg.norm(gradients[0]) * np.linalg.norm(gradients[1])
    correlation = float(np.dot(*gradients) / denom) if denom > 0 else None
    return {
        "gradient_cosine": correlation,
        "mean_absolute_change": float(np.abs(source.astype(np.float32) - output).mean()),
        "source_luminance": float(gray_a.mean()),
        "output_luminance": float(gray_b.mean()),
        "same_shape": source.shape == output.shape,
    }


def generate_sample(sample, args):
    original = read_rgb(sample["drone_path"])
    source_hash = hashlib.sha256(Path(sample["drone_path"]).read_bytes()).hexdigest()
    records = []
    for scenario in args.scenarios:
        seed = stable_seed(args.seed, sample["relative_path"], scenario)
        result = apply_weather(original, scenario, args.strength, seed)
        path = args.output / scenario / sample["relative_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(
            ".png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        if not ok:
            raise OSError(f"Failed to encode {path}")
        with path.open("xb") as stream:
            stream.write(encoded.tobytes())
        decoded = read_rgb(path)
        if not np.array_equal(decoded, result):
            raise RuntimeError(f"Lossless output verification failed: {path}")
        records.append(
            {
                "source": sample["drone_path"],
                "source_sha256": source_hash,
                "output": str(path.relative_to(args.output)),
                "scenario": scenario,
                "seed": seed,
                "strength": args.strength,
                "satellite_id": sample["satellite_id"],
                "height": sample["height"],
                "angle": sample["angle"],
                "bbox": sample.get("bbox"),
                "width": original.shape[1],
                "height_pixels": original.shape[0],
                **quality_metrics(original, decoded),
            }
        )
    return records


def make_preview(samples, args):
    preview = args.output / "preview"
    preview.mkdir(exist_ok=True)
    indices = np.linspace(0, len(samples) - 1, min(8, len(samples)), dtype=int)
    thumb, label = 256, 28
    scenarios = ("original", *args.scenarios)
    sheet = Image.new("RGB", (thumb * len(scenarios), (thumb + label) * len(indices)), "#151922")
    draw = ImageDraw.Draw(sheet)
    for row, index in enumerate(indices):
        sample = samples[index]
        for col, scenario in enumerate(scenarios):
            path = (
                Path(sample["drone_path"])
                if scenario == "original"
                else args.output / scenario / sample["relative_path"]
            )
            with Image.open(path) as image:
                tile = image.convert("RGB")
                tile.thumbnail((thumb, thumb))
                sheet.paste(tile, (col * thumb, row * (thumb + label) + label))
            draw.text(
                (col * thumb + 7, row * (thumb + label) + 7),
                f"{scenario} | {Path(sample['relative_path']).parent}",
                fill="white",
            )
    sheet.save(preview / "contact_sheet.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--drone-root", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--strength", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.limit < 0 or args.workers < 1 or not np.isfinite(args.strength) or not 0 <= args.strength <= 1:
        parser.error("Require limit >= 0, workers >= 1, and finite strength in [0, 1].")
    args.output = args.output.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"Output directory must be empty: {args.output}")
    cv2.setNumThreads(1)
    samples, metadata = load_test_samples(args.drone_root, args.config)
    if args.limit and args.limit < len(samples):
        indices = np.random.default_rng(args.seed).choice(len(samples), args.limit, replace=False)
        samples = [samples[index] for index in sorted(indices)]
    args.output.mkdir(parents=True, exist_ok=True)
    generated = []
    start = time.perf_counter()
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for records in pool.map(lambda s: generate_sample(s, args), samples):
                generated.extend(records)
                for record in records:
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
    make_preview(samples, args)
    report = {
        "metadata": metadata,
        "count": len(generated),
        "elapsed_seconds": time.perf_counter() - start,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Generated {len(generated)} images in {args.output}")


if __name__ == "__main__":
    main()
