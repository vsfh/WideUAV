"""Sequential one-click benchmark of completed large GGUF vision models."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

from .common import OUTPUT, atomic_json
from .download_models import gguf_registry
from .gguf_run import DEFAULT_SERVER, verified_entry
from .suite import execute, prepare


def select_models(lock, requested=None):
    selected, skipped = [], {}
    for name in requested or gguf_registry():
        try:
            verified_entry(name, lock)
            selected.append(name)
        except (ValueError, OSError, KeyError) as error:
            if requested:
                raise ValueError(f"Explicitly selected model is incomplete: {name}: {error}") from error
            skipped[name] = str(error)
    return selected, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=gguf_registry(), help="Default: all verified complete GGUF models")
    parser.add_argument("--stage", choices=["smoke", "pilot", "full"], default="pilot")
    parser.add_argument("--gpu", default="0", help="One physical GPU index or UUID")
    parser.add_argument("--lock", type=Path, default=OUTPUT / "model_lock.json")
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--manifests", type=Path, default=OUTPUT / "manifests")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--query-timeout", type=float, default=3600)
    parser.add_argument("--pair-timeout", type=float, default=180)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--minimum-free-gib", type=float, default=24)
    parser.add_argument("--allow-other-gpu", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true", help="Verify and list complete models; no GPU use")
    args = parser.parse_args()
    if not args.gpu or "," in args.gpu:
        parser.error("Choose exactly one GPU")
    if args.models and len(set(args.models)) != len(args.models):
        parser.error("Duplicate models")
    for name in ("ctx_size", "cpu_threads", "startup_timeout", "query_timeout", "pair_timeout"):
        if getattr(args, name) <= 0:
            parser.error(f"Invalid {name}")
    if args.max_retries < 0 or args.minimum_free_gib < 0:
        parser.error("Invalid retry/memory settings")
    names, skipped = select_models(args.lock, args.models)
    for name in names:
        print(f"READY {name}: {gguf_registry()[name]['quantization']}", flush=True)
    for name, reason in skipped.items():
        print(f"SKIP {name}: {reason}", flush=True)
    if args.list:
        return
    if not names:
        parser.error("No complete GGUF models and matching projectors; run download.sh first")
    args.output = args.output or OUTPUT / "suites" / f"gguf_binary_{'pilot32' if args.stage == 'pilot' else args.stage}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu, "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    if not args.server.is_file():
        if args.server != DEFAULT_SERVER:
            parser.error(f"Custom server does not exist: {args.server}")
        execute(["bash", "vlm_benchmark/setup_gguf.sh"], env, args.dry_run)
    manifest, dev = prepare(args, env)
    outcomes, successful = [], []
    for name in names:
        output = args.output / f"{name}_{gguf_registry()[name]['quantization']}"
        command = [sys.executable, "-m", "vlm_benchmark.gguf_run", "--model", name,
                   "--lock", args.lock, "--server", args.server, "--manifest", dev if args.stage == "smoke" else manifest,
                   "--warmup-manifest", dev, "--output", output]
        for option in ("ctx_size", "cpu_threads", "startup_timeout", "query_timeout", "pair_timeout", "max_retries", "minimum_free_gib"):
            command.extend(["--" + option.replace("_", "-"), str(getattr(args, option))])
        if args.allow_other_gpu:
            command.append("--allow-other-gpu")
        if args.stage == "smoke":
            command.append("--smoke")
        started = time.time()
        try:
            execute(command, env, args.dry_run)
            if not args.dry_run and args.stage != "smoke":
                summary = json.loads((output / "summary.json").read_text())
                if summary["completed"] != summary["planned"]:
                    raise RuntimeError(f"Execution failures remain; see {output / 'summary.json'}")
                if summary["accounting_incomplete"]:
                    print(f"[{name}] Accuracy complete; interrupted timing ledger excluded from cost figures", flush=True)
                else:
                    successful.append(output)
            outcomes.append({"model": name, "status": "planned" if args.dry_run else "completed", "output": str(output)})
        except Exception as error:
            outcomes.append({"model": name, "status": "failed", "output": str(output), "error": str(error)})
            print(f"[{name}] FAILED: {error}", file=sys.stderr, flush=True)
        outcomes[-1]["wall_seconds"] = time.time() - started
        if not args.dry_run:
            atomic_json(args.output / "suite_status.json", {"stage": args.stage, "models": outcomes, "skipped": skipped})
    if successful and not args.no_plot:
        execute([sys.executable, "-m", "vlm_benchmark.plot_benchmark", *successful,
                 "--output", args.output / "figures"], env, args.dry_run)
    if any(row["status"] == "failed" for row in outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
