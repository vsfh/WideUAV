"""Retrieval metrics, location-cluster confidence intervals and session accounting."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from .common import atomic_json, read_jsonl, sha256
from .binary import evaluate_case

METRICS = ("inclusion_r1", "inclusion_r5", "inclusion_r10", "exact_r1", "exact_r5", "exact_r10", "inclusion_mrr", "exact_mrr")
BINARY_METRICS = ("case_accuracy", "pair_accuracy")


def metric_names(run):
    return BINARY_METRICS if run["config"].get("task", "retrieval") == "binary" else METRICS


def binary_metrics(query, result):
    evaluation = evaluate_case(query, result.get("decisions", []), result["status"] == "completed")
    return {"case_accuracy": float(evaluation["case_pass"]),
            "pair_accuracy": evaluation["correct_pairs"] / evaluation["candidate_count"]}


def retrieval_metrics(query, result):
    if result["status"] != "completed":
        return dict.fromkeys(METRICS, 0.)
    ranking = result["ranking"]
    if len(ranking) != len(query["candidate_ids"]) or set(ranking) != set(query["candidate_ids"]):
        raise ValueError("Completed query does not rank every candidate exactly once")
    scores = result["scores"]
    if set(scores) != set(query["candidate_ids"]) or not all(np.isfinite(x) for x in scores.values()):
        raise ValueError("Missing/invalid score in completed query")
    expected = sorted(query["candidate_ids"], key=lambda label: (-scores[label], query["candidate_ids"].index(label)))
    if ranking != expected:
        raise ValueError("Ranking does not obey frozen tie-breaking order")
    positives = set(query["positive_gallery_ids"])
    inc = min((i + 1 for i, label in enumerate(ranking) if label in positives), default=float("inf"))
    exact = ranking.index(query["paired_gallery_id"]) + 1
    return {**{f"inclusion_r{k}": float(inc <= k) for k in (1, 5, 10)},
            **{f"exact_r{k}": float(exact <= k) for k in (1, 5, 10)},
            "inclusion_mrr": 1 / inc, "exact_mrr": 1 / exact}


def cluster_ci(values, locations, replicates=2000, seed=43):
    values = np.asarray(values, dtype=float)
    locations = np.asarray(locations)
    unique = np.unique(locations)
    if not len(unique):
        return None
    totals = np.stack([values[locations == loc].sum(axis=0) for loc in unique])
    counts = np.array([(locations == loc).sum() for loc in unique])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(replicates, len(unique)))
    boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.quantile(boot, [.025, .975], axis=0).T.tolist()


def load_run(output):
    run = json.loads((output / "run.json").read_text())
    path = Path(run["config"]["manifest"])
    if sha256(path) != run["config"]["manifest_sha256"]:
        raise ValueError("Frozen manifest bytes changed")
    manifest = json.loads(path.read_text())
    records = read_jsonl(output / "results.jsonl")
    query_map = {q["id"]: q for q in manifest["queries"]}
    if len({r["query_id"] for r in records}) != len(records):
        raise ValueError("Duplicate terminal query record")
    evaluator = binary_metrics if run["config"].get("task", "retrieval") == "binary" else retrieval_metrics
    values = [evaluator(query_map[r["query_id"]], r) for r in records]
    return run, manifest, records, values


def duration_summary(values):
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "p95": float(np.quantile(values, .95))} if values else None


def summarize_run(output, replicates=2000, bootstrap_seed=43, hourly_rate=None, currency=None, price_source=None, price_date=None):
    output = Path(output)
    run, manifest, records, values = load_run(output)
    names = metric_names(run)
    query_map = {q["id"]: q for q in manifest["queries"]}
    completed = sum(r["status"] == "completed" for r in records)
    failed = len(records) - completed
    attempts = read_jsonl(output / "attempts.jsonl")
    sessions = read_jsonl(output / "sessions.jsonl")
    attempted_ids = {r["query_id"] for r in attempts if r["event"] == "start"}
    metrics = {m: float(np.mean([v[m] for v in values])) if values else None for m in names}
    locations = [query_map[r["query_id"]]["location_id"] for r in records]
    intervals = cluster_ci([[v[m] for m in names] for v in values], locations, replicates, bootstrap_seed) if values else None
    confidence = dict(zip(names, intervals)) if intervals is not None else {}
    strata = {}
    for field in ("height", "angle", "city"):
        if not all(field in query_map[r["query_id"]] for r in records) or not records:
            continue
        groups = {}
        for result, value in zip(records, values):
            query = query_map[result["query_id"]]
            groups.setdefault(str(query[field]), []).append((query, value))
        strata[field] = {name: {"queries": len(group), "locations": len({q["location_id"] for q, _ in group}),
                              **{m: float(np.mean([v[m] for _, v in group])) for m in names}}
                         for name, group in groups.items()}
    terminal_ids = {r["query_id"] for r in records}
    online = sum(r["online_seconds"] for r in records)
    # Include costs of attempted queries whose process was interrupted before a terminal record.
    online += sum(a["online_seconds"] for a in attempts if a["event"] == "end" and a["query_id"] not in terminal_ids)
    session_ids = {s["session_id"] for s in sessions}
    total_seconds, incomplete_sessions = 0., []
    for session_id in session_ids:
        events = [s for s in sessions if s["session_id"] == session_id]
        ended = [s for s in events if s["event"] == "end"]
        total_seconds += ended[-1]["elapsed_seconds"] if ended else max(s["elapsed_seconds"] for s in events)
        if not ended:
            incomplete_sessions.append(session_id)
    phases = {phase: sum(s["seconds"] for s in sessions if s["event"] == "phase" and s["phase"] == phase)
              for phase in ("load", "warmup", "offline")}
    peaks = {name: max((r[name] for r in records if r.get(name) is not None), default=None)
             for name in ("peak_allocated_bytes", "peak_reserved_bytes")}
    nvml = [s["nvml"] for s in sessions if s["event"] == "end" and "nvml" in s]
    peaks.update({name: max((n[name] for n in nvml if n.get(name) is not None), default=None)
                  for name in ("peak_device_bytes", "peak_process_bytes")})
    hours = online / completed * 1000 / 3600 if completed and online else None
    if hourly_rate is not None and (hourly_rate < 0 or not all((currency, price_source, price_date))):
        raise ValueError("Price requires nonnegative hourly rate, currency, source and date")
    summary = {"schema_version": 1, "status": "complete" if len(records) == len(manifest["queries"]) else "partial",
               "model": run["config"]["model"], "kind": run["config"]["model_lock"]["kind"],
               "task": run["config"].get("task", "retrieval"),
               "precision": run["config"]["precision"], "manifest_sha256": run["config"]["manifest_sha256"],
               "planned": len(manifest["queries"]), "attempted": len(attempted_ids), "completed": completed,
               "failed": failed, "unfinished_attempted": len(attempted_ids - terminal_ids),
               "unattempted": len(manifest["queries"]) - len(attempted_ids),
               "metrics_denominator": "terminal attempted queries, including failures as zero; partial is not full-set accuracy",
               "metrics": metrics, "ci95": confidence, "bootstrap_replicates": replicates,
               "bootstrap_seed": bootstrap_seed, "cluster": "location_id", "num_locations": len(set(locations)),
               "strata": strata, "failure_rate": failed / len(records) if records else None,
               "retry_attempts": sum(a.get("attempt_number", 1) > 1 for a in attempts if a["event"] == "start"),
               "error_counts": {kind: sum(a.get("error", {}).get("type") == kind for a in attempts if a["event"] == "end" and a.get("error"))
                                for kind in {a["error"]["type"] for a in attempts if a["event"] == "end" and a.get("error")}},
               "tie_fraction": float(np.mean([r["tie_fraction"] for r in records if r.get("tie_fraction") is not None])) if any(r.get("tie_fraction") is not None for r in records) else None,
               "online_latency_seconds": duration_summary([r["online_seconds"] for r in records if r["status"] == "completed"]),
               "all_attempted_latency_seconds": duration_summary([r["online_seconds"] for r in records]),
               "inference_seconds": duration_summary([r["scoring_seconds"] for r in records if r.get("scoring_seconds") is not None]),
               "preprocess_seconds": duration_summary([r["preprocess_seconds"] for r in records if r.get("preprocess_seconds") is not None]),
               "sort_seconds": duration_summary([r["sort_seconds"] for r in records if r.get("sort_seconds") is not None]),
               "queries_per_second": completed / online if online else None,
               "pairs_per_second": completed * manifest["protocol"]["candidate_size"] / online if online and run["config"]["model_lock"]["kind"] == "pairwise" else None,
               "memory": peaks, "gpu_seconds": {**phases, "online": online, "total_occupied": total_seconds},
               "online_GPU_hours_per_1000": hours, "full_run_GPU_hours": total_seconds / 3600,
               "offline_amortized_GPU_hours_per_1000": phases["offline"] / len(manifest["queries"]) * 1000 / 3600,
               "amortization_query_count": len(manifest["queries"]),
               "accounting_incomplete": bool(incomplete_sessions) or any(r.get("timing_incomplete") for r in records),
               "incomplete_sessions": incomplete_sessions,
               "price": {"hourly_rate": hourly_rate, "currency": currency, "source": price_source, "date": price_date} if hourly_rate is not None else None,
               "online_cost_per_1000": hours * hourly_rate if hours is not None and hourly_rate is not None else None}
    if summary["task"] == "binary":
        evaluations = [(r, evaluate_case(query_map[r["query_id"]], r.get("decisions", []), r["status"] == "completed"))
                       for r in records]
        passed = sum(e["case_pass"] for _, e in evaluations)
        counts = {key: sum(e["counts"][key] for _, e in evaluations)
                  for key in ("true_positive", "true_negative", "false_positive", "false_negative", "invalid", "missing")}
        summary.update({"passed_cases": passed, "failed_cases": len(records) - passed,
                        "case_failure_rate": 1 - passed / len(records) if records else None,
                        "pair_counts": counts,
                        "case_rule": "All 100 generated answers must match inclusion labels; invalid/missing answers fail the case",
                        "metrics_denominator": "terminal cases including execution failures; unprocessed cases excluded; partial is not full-set accuracy"})
        summary.pop("tie_fraction", None)
        summary.pop("sort_seconds", None)
        with (output / "pair_decisions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["query_id", "case_pass", "candidate_id", "expected", "prediction", "raw_answer", "outcome", "correct"])
            writer.writeheader()
            for record, evaluation in evaluations:
                for pair in evaluation["pairs"]:
                    writer.writerow({"query_id": record["query_id"], "case_pass": evaluation["case_pass"], **pair})
    atomic_json(output / "summary.json", summary)
    flat = {"model": summary["model"], "kind": summary["kind"], "precision": summary["precision"],
            "status": summary["status"], "planned": summary["planned"], "completed": completed, "failed": failed,
            **metrics, "online_GPU_hours_per_1000": hours, **peaks}
    if summary["task"] == "binary":
        flat.update({key: summary[key] for key in ("passed_cases", "failed_cases", "case_failure_rate")})
        flat.update(summary["pair_counts"])
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(flat))
    writer.writeheader()
    writer.writerow(flat)
    (output / "summary.csv").write_text(stream.getvalue())
    return summary


def paired_comparison(first, second, replicates=2000, seed=43):
    a, _, ar, av = load_run(Path(first))
    b, _, br, bv = load_run(Path(second))
    if metric_names(a) != metric_names(b):
        raise ValueError("Cannot compare binary and retrieval tasks")
    names = metric_names(a)
    if a["config"]["manifest_sha256"] != b["config"]["manifest_sha256"]:
        raise ValueError("Paired comparison requires identical manifest bytes")
    if {r["query_id"] for r in ar} != {r["query_id"] for r in br} or len(ar) != a["planned_queries"]:
        raise ValueError("Paired comparison requires complete identical query sets")
    right = {r["query_id"]: v for r, v in zip(br, bv)}
    delta = np.array([[right[r["query_id"]][m] - v[m] for m in names] for r, v in zip(ar, av)])
    ci = cluster_ci(delta, [r["location_id"] for r in ar], replicates, seed)
    sa, sb = summarize_run(first), summarize_run(second)
    def memory_delta(key):
        left, right = sa["memory"].get(key), sb["memory"].get(key)
        return right - left if left is not None and right is not None else None

    return {"direction": "second - first", "manifest_sha256": a["config"]["manifest_sha256"],
            "delta_metrics": dict(zip(names, delta.mean(0).tolist())), "paired_ci95": dict(zip(names, ci)),
            "delta_p95_seconds": sb["online_latency_seconds"]["p95"] - sa["online_latency_seconds"]["p95"],
            "delta_peak_allocated_bytes": memory_delta("peak_allocated_bytes"),
            "delta_peak_process_bytes": memory_delta("peak_process_bytes"),
            "GPU_hours_ratio": sb["online_GPU_hours_per_1000"] / sa["online_GPU_hours_per_1000"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--paired-with", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--currency")
    parser.add_argument("--price-source")
    parser.add_argument("--price-date")
    args = parser.parse_args()
    result = summarize_run(args.run, args.bootstrap, hourly_rate=args.hourly_rate, currency=args.currency,
                           price_source=args.price_source, price_date=args.price_date)
    if args.paired_with:
        result = paired_comparison(args.run, args.paired_with, args.bootstrap)
        atomic_json(args.run / "paired_comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
