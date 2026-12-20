#!/usr/bin/env bash
# 32 locations x one UAV view x the same 100 satellite candidates on physical GPU 1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs/vlm_benchmark"
PYTHON="${PYTHON:-python}"
SERVER="$OUT/runtime/bin/llama-server"
MANIFEST="$OUT/manifests/pilot_32query_balanced_20260924.json"
WARMUP="$OUT/manifests/dev.json"
BASELINE="$OUT/runs/unisag_fp32_pilot32/balanced32_subset_accuracy.json"
SUITE="$OUT/suites/frontier32_gpu1_20260924"
mkdir -p "$SUITE"

if (( $# )); then
  MODELS=("$@")
else
  MODELS=(gemma4_31b qwen38_27b internvl35_30b_a3b)
fi

export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec {suite_lock}>"$SUITE/.gpu1.lock"
flock -n "$suite_lock" || { echo 'A frontier32 suite already owns GPU1' >&2; exit 1; }

# A full multi-model batch needs a larger shared budget than the first pilot.
# Set FRONTIER32_MAX_SECONDS explicitly when a shorter deadline is desired.
deadline=$(( $(date +%s) + ${FRONTIER32_MAX_SECONDS:-86400} ))
for model in "${MODELS[@]}"; do
  remaining=$(( deadline - $(date +%s) ))
  if (( remaining <= 0 )); then
    echo 'Suite time budget reached before the next model.' >&2
    break
  fi
  used_mib="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -cd '0-9')"
  if (( used_mib > 2048 )); then
    echo "GPU1 already uses ${used_mib} MiB; refusing a confounded model run." >&2
    exit 1
  fi
  run="$OUT/runs/frontier32_${model}_p4_20260924"
  if [[ -f "$run/summary.json" ]]; then
    previous_state="$("$PYTHON" - "$run/summary.json" <<'PY'
import json
import sys
s = json.load(open(sys.argv[1]))
if s.get("status") == "complete":
    print("complete")
elif s.get("unfinished_attempted", 0):
    print("interrupted")
else:
    print("resumable")
PY
)"
    if [[ "$previous_state" == "complete" ]]; then
      echo "SKIP $model: terminal summary already exists; use a clean rerun for a new measurement."
      continue
    elif [[ "$previous_state" == "interrupted" ]]; then
      echo "SKIP $model: interrupted attempt cannot be safely resumed with max-retries=0; use rerun_frontier32_clean.sh." >&2
      continue
    fi
  fi
  echo "RUN $model on GPU1, at most ${remaining}s remain; output: $run"
  set +e
  timeout --signal=TERM --kill-after=30s "${remaining}s" "$PYTHON" -m vlm_benchmark.gguf_run \
    --model "$model" --task retrieval --lock "$OUT/model_lock.json" \
    --server "$SERVER" --manifest "$MANIFEST" --warmup-manifest "$WARMUP" \
    --output "$run" --ctx-size 32768 --parallel 4 --cpu-threads 8 \
    --startup-timeout 900 --query-timeout 600 --pair-timeout 180 \
    --max-retries 0 --minimum-free-gib 24 >"$SUITE/${model}.log" 2>&1
  result=$?
  set -e
  if (( result != 0 )); then
    echo "$model exited with status $result; see $SUITE/${model}.log" >&2
    if (( result == 124 || result == 137 )); then break; fi
  fi
done

bash "$ROOT/vlm_benchmark/plot_frontier32_existing.sh" "${MODELS[@]}"
