"""Local llama.cpp multimodal generation, sharing the small-model binary protocol."""

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

from PIL import Image
import requests

from .adapters import PROMPT, resize_image
from .binary import evaluate_case, parse_answer
from .common import append_jsonl, atomic_json
from .run import MemorySampler


def image_url(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def request_body(query, candidate, seed):
    # Images are lossless, in UAV/satellite order. No labels, IDs, or history reach the model.
    return {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": query if isinstance(query, str) else image_url(query)}},
        {"type": "image_url", "image_url": {"url": image_url(candidate)}},
        {"type": "text", "text": PROMPT}]}],
        "temperature": 0, "max_tokens": 16, "seed": seed, "stream": False,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}


def read_image(path, budget):
    with Image.open(path) as image:
        return resize_image(image.convert("RGB"), budget)


def server_command(config, port):
    entry = config["model_lock"]
    root = Path(entry["local_path"])
    if len(entry["model_files"]) != 1 or len(entry["vision_files"]) != 1:
        raise ValueError("Expected one main GGUF and one matching vision projector")
    return [config["server"], "--model", str(root / entry["model_files"][0]),
            "--mmproj", str(root / entry["vision_files"][0]),
            "--host", "127.0.0.1", "--port", str(port), "--parallel", str(config["parallel"]),
            "--ctx-size", str(config["ctx_size"]), "--n-gpu-layers", "999",
            "--threads", str(config["cpu_threads"]), "--flash-attn", "on",
            "--cache-type-k", "f16", "--cache-type-v", "f16", "--cache-ram", "0",
            "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
            "--reasoning-budget", "0", "--no-webui"]


class GGUFWorker:
    """ResidentWorker interface used by the shared retry/resume/cost-accounting loop.

    HTTP requests are synchronous and bounded by the remaining per-case deadline.
    Failed requests cause the shared loop to terminate and recreate this server.
    """

    def __init__(self, config, manifest, warmup, output, progress):
        self.config, self.output, self.progress = config, Path(output), progress
        self.gallery = {row["id"]: row for row in manifest["gallery"]}
        self.budget = manifest["protocol"]["resize"]
        self.session_id = uuid.uuid4().hex
        self.started = time.perf_counter()
        self.process = self.sampler = self.log = None
        self.closed = False
        self.pipe = self
        self.http = requests.Session()
        self.http.trust_env = False  # localhost must not go through a configured network proxy
        self.thread_local = threading.local()
        self.thread_sessions = []
        self.event("start")
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.url = f"http://127.0.0.1:{port}"
            self.log_path = self.output / f"server-{self.session_id}.log"
            self.log = self.log_path.open("w")
            command = server_command(config, port)
            self.process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("gguf_exec.py")), *command],
                                            stdout=self.log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            self.sampler = MemorySampler(self.process.pid)
            self.sampler.start()
            deadline = time.perf_counter() + config["startup_timeout"]
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited ({self.process.returncode}); see {self.log_path}")
                if time.perf_counter() >= deadline:
                    raise TimeoutError(f"Server startup timed out; see {self.log_path}")
                try:
                    response = self.http.get(self.url + "/health", timeout=2)
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.25)
            self.event("phase", phase="load", seconds=time.perf_counter() - self.started)
            props = self.http.get(self.url + "/props", timeout=10)
            props.raise_for_status()
            properties = props.json()
            if not properties.get("modalities", {}).get("vision", False):
                raise RuntimeError("Server did not advertise vision support; refusing a text-only benchmark")
            atomic_json(self.output / "model_metadata.json", {
                "backend": "llama.cpp", "command": command, "server_properties": properties,
                "prompt": PROMPT, "task": config["task"],
                "max_new_tokens": 1 if config["task"] == "retrieval" else 16,
                "do_sample": False, "prompt_cache": False, "speculative_decoding": False,
                "resize": self.budget, "precision": config["precision"],
                "timing_note": "End-to-end local HTTP includes lossless image encoding and transport",
                "forward_calls_note": "Unavailable in llama.cpp; HTTP requests are recorded separately"})
            self.answer_token_ids = None
            if config["task"] == "retrieval":
                self.answer_token_ids = {}
                for answer in ("Yes", "No"):
                    tokenized = self.http.post(self.url + "/tokenize",
                                               json={"content": answer, "add_special": False}, timeout=10)
                    tokenized.raise_for_status()
                    ids = tokenized.json()["tokens"]
                    if len(ids) != 1 or not isinstance(ids[0], int):
                        raise RuntimeError(f"{answer!r} is not a single tokenizer token: {ids}")
                    self.answer_token_ids[answer] = ids[0]
                if len(set(self.answer_token_ids.values())) != 2:
                    raise RuntimeError("Yes and No have the same tokenizer token")
                atomic_json(self.output / "score_protocol.json", {
                    "task": "retrieval", "score": "log P(Yes) - log P(No) at first answer token",
                    "answer_token_ids": self.answer_token_ids,
                    "top_logprobs_attempts": [32, 512, 2048],
                    "note": "Unmodified model logits. If a target token is absent from top-N, only that image pair is retried with larger N.",
                    "single_generated_token": True, "max_new_tokens": 1})
            start = time.perf_counter()
            warm_gallery = {row["id"]: row for row in warmup["gallery"]}
            self.warmup_answers = []
            for query in warmup["queries"][:config["warmup_count"]]:
                q_image = read_image(query["path"], self.budget)
                candidate = read_image(warm_gallery[query["candidate_ids"][0]]["path"], self.budget)
                self.warmup_answers.append(self.predict_pair(q_image, candidate, config["pair_timeout"]))
            self.event("phase", phase="warmup", seconds=time.perf_counter() - start)
        except BaseException:
            self.close("startup_failed")
            raise

    def event(self, event, **kwargs):
        append_jsonl(self.output / "sessions.jsonl", {
            "event": event, "session_id": self.session_id, "time": time.time(),
            "elapsed_seconds": time.perf_counter() - self.started, **kwargs})

    def session(self):
        if threading.current_thread() is threading.main_thread():
            return self.http
        if not hasattr(self.thread_local, "http"):
            self.thread_local.http = requests.Session()
            self.thread_local.http.trust_env = False
            self.thread_sessions.append(self.thread_local.http)
        return self.thread_local.http

    def predict_pair(self, query, candidate, timeout, query_size=None):
        start = time.perf_counter()
        body = request_body(query, candidate, self.config["seed"])
        if self.config["task"] == "retrieval":
            body.update({"max_tokens": 1, "logprobs": True})
        preprocess = time.perf_counter() - start
        remaining = timeout - preprocess
        if remaining <= 0:
            raise TimeoutError("Pair deadline expired during preprocessing")
        start = time.perf_counter()
        attempts = (32, 512, 2048) if self.config["task"] == "retrieval" else (0,)
        total_input_tokens = 0
        for n_probs in attempts:
            if n_probs:
                body["top_logprobs"] = n_probs
            remaining = timeout - preprocess - (time.perf_counter() - start)
            if remaining <= 0:
                raise TimeoutError("Pair deadline expired while obtaining Yes/No logprobs")
            response = self.session().post(self.url + "/v1/chat/completions", json=body, timeout=remaining)
            response.raise_for_status()
            result = response.json()
            choice = result["choices"][0]
            total_input_tokens += result.get("usage", {}).get("prompt_tokens", 0)
            if not n_probs:
                break
            tokens = (choice.get("logprobs") or {}).get("content") or []
            if len(tokens) != 1:
                raise ValueError(f"Expected one generated token with logprobs, got {len(tokens)}")
            top = {item["id"]: item["logprob"] for item in tokens[0].get("top_logprobs", [])}
            if not (set(self.answer_token_ids.values()) - set(top)):
                break
        else:
            raise ValueError("Yes/No absent from top 2048 token logprobs")
        answer = choice["message"].get("content") or ""
        if not isinstance(answer, str):
            raise ValueError("Server returned non-text content")
        score_info = {}
        if self.config["task"] == "retrieval":
            yes, no = (top[self.answer_token_ids[key]] for key in ("Yes", "No"))
            score = float(yes - no)
            if not math.isfinite(score):
                raise ValueError("Non-finite Yes/No log-odds")
            score_info = {"score": score, "positive_logprob": yes, "negative_logprob": no,
                          "top_logprobs_used": n_probs}
        return {"raw_answer": answer, "prediction": parse_answer(answer), **score_info,
                "finish_reason": choice.get("finish_reason"), "usage": result.get("usage", {}),
                "input_tokens": total_input_tokens, "http_requests": 1 + attempts.index(n_probs),
                "reasoning_content": choice["message"].get("reasoning_content"),
                "preprocess_seconds": preprocess, "scoring_seconds": time.perf_counter() - start,
                "visual_layout": {"query_size": list(query_size if query_size is not None else query.size),
                                  "candidate_size": list(candidate.size)}}

    def send(self, query):
        self.query = query

    def wait_for(self, expected, timeout):
        if expected != "result":
            raise ValueError(expected)
        query = self.query
        start = time.perf_counter()
        decisions, preprocess, scoring = [], 0., 0.
        status, error = "completed", None
        try:
            tick = time.perf_counter()
            image = read_image(query["path"], self.budget)
            query_url = image_url(image)
            preprocess += time.perf_counter() - tick
            def score_one(label):
                tick = time.perf_counter()
                candidate = read_image(self.gallery[label]["path"], self.budget)
                image_seconds = time.perf_counter() - tick
                remaining = timeout - (time.perf_counter() - start)
                if remaining <= 0:
                    raise TimeoutError("100-candidate query deadline expired")
                info = self.predict_pair(query_url, candidate, min(remaining, self.config["pair_timeout"]), image.size)
                return label, info, image_seconds
            def save_decision(label, info, image_seconds):
                nonlocal preprocess, scoring
                decisions.append({"candidate_id": label, **info})
                preprocess += image_seconds + info["preprocess_seconds"]
                scoring += info["scoring_seconds"]
                # Durable partial answers survive a crash; terminal accuracy uses the final attempt only.
                self.event("pair_progress", query_id=query["id"], completed=len(decisions), decision=decisions[-1])
                self.progress.set_postfix(pair=f"{len(decisions)}/100", refresh=False)
            if self.config["parallel"] == 1:
                for label in query["candidate_ids"]:
                    save_decision(*score_one(label))
            else:
                pool = ThreadPoolExecutor(max_workers=self.config["parallel"])
                futures = [pool.submit(score_one, label) for label in query["candidate_ids"]]
                try:
                    for future in as_completed(futures, timeout=max(1., timeout - (time.perf_counter() - start))):
                        save_decision(*future.result())
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
                ordered = {d["candidate_id"]: d for d in decisions}
                decisions = [ordered[label] for label in query["candidate_ids"] if label in ordered]
            if time.perf_counter() - start > timeout:
                raise TimeoutError("100-candidate query deadline expired")
        except Exception as exception:
            status = "failed"
            error = {"type": type(exception).__name__, "message": str(exception)}
        result = {
            "status": status, "error": error, "decisions": decisions,
            "preprocess_seconds": preprocess, "scoring_seconds": scoring,
            "forward_calls": None, "visual_tokens": None,
            "input_tokens": sum(d["input_tokens"] for d in decisions),
            "http_requests_completed": sum(d["http_requests"] for d in decisions),
            "peak_allocated_bytes": None, "peak_reserved_bytes": None}
        if self.config["task"] == "retrieval":
            scores = {d["candidate_id"]: d["score"] for d in decisions}
            result.update({"scores": scores,
                           "ranking": sorted(query["candidate_ids"],
                                             key=lambda label: (-scores[label], query["candidate_ids"].index(label)))
                           if status == "completed" else [],
                           "tie_fraction": (len(scores) - len(set(scores.values()))) / len(scores) if scores else None,
                           "sort_seconds": 0.0})
        else:
            result["evaluation"] = evaluate_case(query, decisions, status == "completed")
        return {"event": "result", "result": result}

    def close(self, reason="normal"):
        if self.closed:
            return
        self.closed = True
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=10)
            except ProcessLookupError:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=10)
        memory = self.sampler.finish() if self.sampler is not None else {}
        self.http.close()
        for session in self.thread_sessions:
            session.close()
        if self.log is not None:
            self.log.close()
        self.event("end", reason=reason, nvml=memory,
                   worker_exitcode=self.process.returncode if self.process is not None else None)
