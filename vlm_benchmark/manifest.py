"""Export the real dataset and freeze common candidates before any evaluation."""

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random

from .common import ROOT, atomic_json, sha256


def normalize(label):
    return str(label).strip().split(".")[0]


def candidate_ids(gallery_ids, paired, original_index, seed, count, display_seed):
    if count > len(gallery_ids) or count < 1:
        raise ValueError("Candidate size must fit the full gallery")
    negatives = [value for value in gallery_ids if value != paired]
    selected = random.Random(seed + original_index).sample(negatives, count - 1) + [paired]
    random.Random(display_seed + original_index).shuffle(selected)
    return selected


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "file_size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def validate(data, check_files=True):
    if data["schema_version"] != 1:
        raise ValueError("Unsupported manifest schema")
    protocol = data["protocol"]
    if protocol["test_crop_ratio"] != 1.0 or protocol["query_crop_box"] is not None:
        raise ValueError("Only full-field-of-view protocol is supported")
    gallery = [row["id"] for row in data["gallery"]]
    if len(gallery) != len(set(gallery)) or gallery != sorted(gallery):
        raise ValueError("Gallery IDs must be unique and lexicographically sorted")
    lookup = set(gallery)
    query_ids, indices, paths = set(), set(), set()
    for query in data["queries"]:
        if query["id"] in query_ids or query["original_index"] in indices or query["path"] in paths:
            raise ValueError("Duplicate query ID, ordinal or path")
        query_ids.add(query["id"])
        indices.add(query["original_index"])
        paths.add(query["path"])
        paired, candidates = query["paired_gallery_id"], query["candidate_ids"]
        if paired not in lookup or not set(query["positive_gallery_ids"]).issubset(lookup):
            raise ValueError("Unknown positive/gallery label")
        if paired not in query["positive_gallery_ids"]:
            raise ValueError("Paired tile must be positive")
        if len(candidates) != protocol["candidate_size"] or len(set(candidates)) != len(candidates):
            raise ValueError("Wrong candidate count or duplicate candidates")
        expected = candidate_ids(gallery, paired, query["original_index"], protocol["seed"],
                                 protocol["candidate_size"], protocol["display_seed"])
        if candidates != expected:
            raise ValueError("Candidate membership/order does not match original ordinal")
    if not data["queries"]:
        raise ValueError("No queries")
    if check_files:
        for row in [*data["gallery"], *data["queries"]]:
            path = Path(row["path"])
            if not path.is_file():
                raise FileNotFoundError(path)
            stat = path.stat()
            if stat.st_size != row["file_size"] or stat.st_mtime_ns != row["mtime_ns"]:
                raise ValueError(f"Source image changed since export: {path}")
    return data


def export_dataset(args):
    source = ROOT / "exp/dataset.py"
    spec = importlib.util.spec_from_file_location("vlm_original_dataset", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.ShiftedSatelliteDroneDataset(None, None, None, split=args.split)
    include = {normalize(k): {normalize(v) for v in values}
               for k, values in json.loads(args.include_file.read_text()).items()}
    gallery_paths = {}
    for sample in dataset.samples:
        label = normalize(Path(sample["satellite_path"]).stem)
        path = str(Path(sample["satellite_path"]).resolve())
        if label in gallery_paths and gallery_paths[label] != path:
            raise ValueError(f"Ambiguous gallery ID: {label}")
        gallery_paths[label] = path
    gallery_ids = sorted(gallery_paths)
    queries = []
    city_map = json.loads(args.city_map.read_text()) if args.city_map else None
    for index, sample in enumerate(dataset.samples):
        paired = normalize(Path(sample["satellite_path"]).stem)
        # Full inclusion relation can reference train/non-test tiles; only the
        # intersection can appear in this source gallery. Keep both for audit.
        positives = include.get(paired, set()) | {paired}
        relative = str(Path(sample["drone_path"]).relative_to(dataset.drone_image_root))
        row = {"id": relative, "original_index": index, **file_identity(sample["drone_path"]),
               "paired_gallery_id": paired, "positive_gallery_ids": sorted(positives & set(gallery_ids)),
               "positive_ids_outside_gallery": sorted(positives - set(gallery_ids)),
               "candidate_ids": candidate_ids(gallery_ids, paired, index, args.seed, args.candidates, args.display_seed),
               "location_id": str(sample["satellite_id"]), "height": sample["height"], "angle": sample["angle"]}
        if city_map is not None:
            row["city"] = city_map[row["location_id"]]
        queries.append(row)
    split_file = dataset.test_split_file if args.split == "test" else dataset.train_split_file
    source_files = [source, split_file, args.include_file, Path(module.BBOX_FILE)]
    if args.city_map:
        source_files.append(args.city_map)
    data = {"schema_version": 1,
            "protocol": {"name": "common_candidates_v1", "split": args.split, "seed": args.seed,
                         "display_seed": args.display_seed, "candidate_size": args.candidates,
                         "test_crop_ratio": 1.0, "query_crop_box": None,
                         "resize": {"max_edge": args.max_edge, "max_pixels": args.max_pixels,
                                    "preserve_aspect_ratio": True, "upscale": False, "resample": "bicubic"},
                         "gallery_order": "lexicographic normalized path stem, matching exp/test.py",
                         "pilot_selection": None, "tie_break": "frozen candidate display order"},
            "source_provenance": {"files": {str(p): sha256(p) for p in source_files},
                                  "source_query_count": len(queries), "source_gallery_count": len(gallery_ids),
                                  "sample_filter": "exp.dataset.ShiftedSatelliteDroneDataset.samples"},
            "gallery": [{"id": label, **file_identity(gallery_paths[label])} for label in gallery_ids],
            "queries": queries}
    validate(data)
    return data


def select_pilot(data, count=32, seed=20260923):
    data = copy.deepcopy(data)
    groups = {}
    location_cities = {}
    for query in data["queries"]:
        city = query.get("city", "all")
        location = query["location_id"]
        if location in location_cities and location_cities[location] != city:
            raise ValueError("A location has conflicting cities")
        location_cities[location] = city
        groups.setdefault(city, set()).add(location)
    locations = set(location_cities)
    if not 0 < count <= len(locations):
        raise ValueError("Pilot location count is outside source bounds")
    rng = random.Random(seed)
    pools = {city: rng.sample(sorted(values), len(values)) for city, values in sorted(groups.items())}
    selected = []
    while len(selected) < count:
        for pool in pools.values():
            if pool and len(selected) < count:
                selected.append(pool.pop())
    data["queries"] = [q for q in data["queries"] if q["location_id"] in set(selected)]
    data["protocol"]["pilot_selection"] = {"seed": seed, "locations": sorted(selected),
        "rule": "random locations; city-stratified round robin if city mapping supplied; all heights/angles"}
    validate(data, check_files=False)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "pilot", "validate"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--include-file", type=Path, default=Path("data/wideuav/annotations/include.json"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--display-seed", type=int, default=9173)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--locations", type=int, default=32)
    parser.add_argument("--pilot-seed", type=int, default=20260923)
    parser.add_argument("--max-edge", type=int, default=768)
    parser.add_argument("--max-pixels", type=int, default=393216)
    parser.add_argument("--city-map", type=Path)
    args = parser.parse_args()
    if args.action != "export" and args.source is None:
        parser.error("--source required")
    if args.action == "validate":
        data = validate(json.loads(args.source.read_text()))
        print(f"Valid: {len(data['queries'])} queries, {len(data['gallery'])} gallery; SHA256={sha256(args.source)}")
        return
    if args.output is None:
        parser.error("--output required")
    if args.output.exists():
        raise FileExistsError(f"Frozen manifest already exists: {args.output}")
    if args.action == "export":
        data = export_dataset(args)
    else:
        data = select_pilot(validate(json.loads(args.source.read_text())), args.locations, args.pilot_seed)
        data["source_provenance"]["parent_manifest_sha256"] = sha256(args.source)
    atomic_json(args.output, data)
    print(f"Wrote {len(data['queries'])} queries / {len(data['gallery'])} gallery; SHA256={sha256(args.output)}")


if __name__ == "__main__":
    main()
