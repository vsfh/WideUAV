#!/usr/bin/env bash
# One manual command: download/reuse MiMo, evaluate it, then update frontier32.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/outputs/vlm_benchmark"
SUITE="$OUT/suites/frontier32_gpu1_20260924"
MANIFEST="$OUT/manifests/pilot_32query_balanced_20260924.json"
WARMUP="$OUT/manifests/dev.json"
SERVER="$OUT/runtime/bin/llama-server"
PYTHON="${PYTHON:-python}"
MIMO=mimo26_distill_qwen9b
mkdir -p "$SUITE"

if (( $# != 0 )); then
  echo 'Usage: bash vlm_benchmark/run_mimo_frontier32.sh' >&2
  exit 2
fi

# Reuse the locked MiMo snapshot; download only missing files.
echo '[1/3] Downloading/reusing MiMo Q4_K_M and its vision projector'
PYTHON="$PYTHON" bash vlm_benchmark/download.sh "$MIMO"

export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec {suite_lock}>"$SUITE/.gpu1.lock"
flock -n "$suite_lock" || { echo 'A frontier32 suite already owns GPU1' >&2; exit 1; }

wait_for_idle_gpu() {
  local used_mib
  for (( attempt=0; attempt<15; attempt++ )); do
    used_mib="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -cd '0-9')"
    if (( used_mib <= 2048 )); then return 0; fi
    sleep 2
  done
  echo "GPU1 still uses ${used_mib} MiB; refusing to confound a benchmark run." >&2
  return 1
}

valid_run() {
  "$PYTHON" - "$1" <<'PY' >/dev/null 2>&1
import json, sys
from pathlib import Path
from vlm_benchmark.common import sha256
from vlm_benchmark.plot_frontier import inspect_run
path = Path(sys.argv[1])
inspect_run(path)
s = json.loads((path / 'summary.json').read_text())
assert s['completed'] == 32 and s['failed'] == 0
config = json.loads((path / 'run.json').read_text())['config']
assert config['backend'] == 'llama.cpp'
hashes = config['code_hashes']
folder = Path('vlm_benchmark')
assert {p.name for p in folder.glob('*.py')} == set(hashes)
assert all(sha256(folder / name) == digest for name, digest in hashes.items())
PY
}

choose_output() {
  local key="$1"
  local canonical="$OUT/runs/frontier32_${key}_p4_20260924"
  local candidate completed='' stamp
  for candidate in "$canonical" "${canonical}_rerun"*; do
    if [[ -d "$candidate" ]] && valid_run "$candidate"; then
      completed="$candidate"
    fi
  done
  if [[ -n "$completed" ]]; then
    printf '%s\n' "$completed"
  elif [[ ! -e "$canonical" ]]; then
    printf '%s\n' "$canonical"
  else
    stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
    printf '%s\n' "${canonical}_rerun${stamp}"
  fi
}

report_run() {
  "$PYTHON" - "$1" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); s = json.loads((p / 'summary.json').read_text())
print(f"{s['model']}: {s['completed']}/32 successful, {s['failed']} failed; "
      f"exact R@1={s['metrics']['exact_r1']:.3f}; "
      f"online GPU-h/1000={s['online_GPU_hours_per_1000']:.3f}; "
      f"run={p}", flush=True)
PY
}

run_or_fail() {
  local key="$1" maximum="$2" run_dir="$3"
  shift 3
  local log_file status
  local -a pipeline_status
  if valid_run "$run_dir"; then
    echo "Reusing completed 32-query result: $run_dir"
    report_run "$run_dir"
    return 0
  fi
  wait_for_idle_gpu
  log_file="$SUITE/${key}_$(basename "$run_dir").log"
  echo "Running $key: 32 locations x one view x 100 candidates"
  echo "Log: $log_file"
  set +e
  timeout --signal=TERM --kill-after=30s "${maximum}s" "$@" 2>&1 | tee "$log_file"
  pipeline_status=("${PIPESTATUS[@]}")
  status="${pipeline_status[0]}"
  if (( status == 0 && pipeline_status[1] != 0 )); then
    status="${pipeline_status[1]}"
  fi
  set -e
  if (( status != 0 )); then
    echo "$key exited with status $status. Last 60 log lines:" >&2
    tail -n 60 "$log_file" >&2
    return "$status"
  fi
  if ! valid_run "$run_dir"; then
    echo "$key has missing/failed cases or incomplete cost accounting: $run_dir" >&2
    tail -n 60 "$log_file" >&2
    return 1
  fi
  report_run "$run_dir"
}

echo '[2/3] Evaluating MiMo on physical GPU1'
MIMO_RUN="$(choose_output "$MIMO")"
run_or_fail "$MIMO" "${MIMO_MODEL_MAX_SECONDS:-21600}" "$MIMO_RUN" \
  "$PYTHON" -m vlm_benchmark.gguf_run \
  --model "$MIMO" --task retrieval --lock "$OUT/model_lock.json" \
  --server "$SERVER" --manifest "$MANIFEST" --warmup-manifest "$WARMUP" \
  --output "$MIMO_RUN" --ctx-size 32768 --parallel 4 --cpu-threads 8 \
  --startup-timeout 900 --query-timeout 600 --pair-timeout 180 \
  --max-retries 0 --minimum-free-gib 24

echo '[3/3] Drawing the measured score-cost frontier'
bash vlm_benchmark/plot_frontier32_existing.sh \
  gemma4_31b qwen38_27b internvl35_30b_a3b mistral_small32_24b \
  qwen3vl_32b gemma4_26b_a4b "$MIMO"
echo "Figure and CSV: $SUITE/frontier32.{png,svg,csv}"
