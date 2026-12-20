"""One downloaded GGUF VLM: binary decisions or scored 100-way retrieval."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from tqdm import tqdm

from .common import OUTPUT, atomic_json, sha256
from .download_models import gguf_registry, verify_snapshot
from .gguf_backend import GGUFWorker
from .manifest import validate
from .run import dependencies, preflight, run
from .summarize import summarize_run

DEFAULT_SERVER = OUTPUT / "runtime/bin/llama-server"


def verified_entry(name, lock):
    entry = json.loads(Path(lock).read_text())["models"].get(name)
    if not entry or not entry.get("complete") or entry.get("format") != "gguf":
        raise ValueError(f"{name}: no completed GGUF download in {lock}")
    verify_snapshot(entry["local_path"], entry["files"])
    spec = gguf_registry()[name]
    for field in ("repo_id", "quantization", "model_files", "vision_files"):
        if entry[field] != spec[field]:
            raise ValueError(f"{name}: lock disagrees with configured {field}")
    inventory = {row["name"]: row["size"] for row in entry["files"]}
    for filename in entry["model_files"] + entry["vision_files"]:
        path = Path(entry["local_path"]) / filename
        if filename not in inventory or not path.is_file() or path.stat().st_size != inventory[filename]:
            raise ValueError(f"{name}: missing/incomplete model or projector: {path}")
    return {**entry, "kind": "pairwise", "adapter": "llama_cpp"}


def runtime_identity(server):
    result = subprocess.run([str(server), "--version"], capture_output=True, text=True, check=True, timeout=30)
    directory = server.resolve().parent
    # Recent servers emit timestamped startup logs even for --version. Those are
    # not runtime identity and otherwise make every unchanged resume fail.
    version = "\n".join(line.strip() for line in (result.stdout + result.stderr).splitlines()
                        if line.strip().startswith(("version:", "built with")))
    if not version:
        raise ValueError("Cannot identify llama-server version")
    return {"version": version, "binary_sha256": sha256(server),
            "shared_libraries": {p.name: sha256(p) for p in sorted(directory.glob("*.so"))}}


def terminate(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=gguf_registry())
    parser.add_argument("--task", choices=["binary", "retrieval"], default="binary")
    parser.add_argument("--lock", type=Path, default=OUTPUT / "model_lock.json")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--warmup-manifest", type=Path, default=OUTPUT / "manifests/dev.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--parallel", type=int, default=1,
                        help="Concurrent image-pair requests and llama-server slots on the one visible GPU")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--warmup-count", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--query-timeout", type=float, default=3600)
    parser.add_argument("--pair-timeout", type=float, default=180)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--minimum-free-gib", type=float, default=24)
    parser.add_argument("--allow-other-gpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Only load and run development warmup pairs")
    args = parser.parse_args()
    for name in ("ctx_size", "parallel", "cpu_threads", "warmup_count", "startup_timeout", "query_timeout", "pair_timeout"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_retries < 0 or args.minimum_free_gib < 0:
        parser.error("Retry/memory limits cannot be negative")
    if args.ctx_size < args.parallel * 2048:
        parser.error("--ctx-size must provide at least 2048 tokens per parallel server slot")
    if not args.server.is_file():
        parser.error("Missing llama-server; run bash vlm_benchmark/setup_gguf.sh")
    signal.signal(signal.SIGTERM, terminate)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    entry = verified_entry(args.model, args.lock)
    manifest = validate(json.loads(args.manifest.read_text()))
    warmup = validate(json.loads(args.warmup_manifest.read_text()))
    if manifest["protocol"]["candidate_size"] != 100:
        raise ValueError("Exactly 100 candidates are required")
    if warmup["protocol"]["split"] != "train":
        raise ValueError("Warmup/smoke must use train/development images")
    hardware = preflight(args.allow_other_gpu, args.minimum_free_gib)
    config = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"model_lock": entry, "precision": entry["quantization"], "task": args.task,
                   "backend": "llama.cpp", "batch_size": 1, "concurrency": args.parallel,
                   "manifest_sha256": sha256(args.manifest), "warmup_sha256": sha256(args.warmup_manifest),
                   "seed": manifest["protocol"]["seed"], "dependencies": dependencies(),
                   "runtime": runtime_identity(args.server),
                   "code_hashes": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "run.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old["config"] != config or old["hardware"]["gpu_name"] != hardware["gpu_name"]:
                raise ValueError("Immutable configuration changed; use a new --output directory")
        else:
            atomic_json(path, {"schema_version": 1, "config": config, "hardware": hardware,
                               "created_time": time.time(), "protocol": manifest["protocol"],
                               "planned_queries": len(manifest["queries"])})
        if args.smoke:
            with tqdm(total=0, desc=args.model) as progress:
                worker = GGUFWorker(config, manifest, warmup, args.output, progress)
                try:
                    atomic_json(args.output / "smoke.json", {
                        "model": args.model, "status": "completed", "hardware": hardware,
                        "answers": worker.warmup_answers,
                        "note": "Execution check only; invalid answers remain invalid, no accuracy claim"})
                finally:
                    worker.close()
        else:
            try:
                run(config, manifest, warmup, args.output, worker_factory=GGUFWorker)
            finally:
                summarize_run(args.output)


if __name__ == "__main__":
    main()
