#!/usr/bin/env bash
# Run manually. Existing HF blobs and incomplete downloads are reused.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
Usage: bash vlm_benchmark/download.sh [--dry-run] [MODEL ...]
Default: qwen38_27b gemma4_31b internvl35_30b_a3b mistral_small32_24b qwen3vl_32b mimo26_distill_qwen9b gemma4_26b_a4b
Downloads one selected GGUF quantization plus its matching vision mmproj per model.
Environment: PYTHON, HF_ENDPOINT (default https://hf-mirror.com),
  HF_FALLBACK_ENDPOINT (default https://huggingface.co; empty disables fallback),
  DOWNLOAD_ATTEMPTS (per endpoint, default 2), DOWNLOAD_WORKERS (default 4),
  MODEL_CACHE, MODEL_LOCK. Ctrl-C stops without deleting partial files.
Offline verification: python -m vlm_benchmark.download_models --offline-check --models MODEL
EOF
  exit 0
fi
extra_args=()
if [[ "${1:-}" == --dry-run ]]; then extra_args+=(--dry-run); shift; fi
models=("$@")
if [[ ${#models[@]} == 0 ]]; then models=(qwen38_27b gemma4_31b internvl35_30b_a3b mistral_small32_24b qwen3vl_32b mimo26_distill_qwen9b gemma4_26b_a4b); fi
python_bin="${PYTHON:-python}"
cache="${MODEL_CACHE:-outputs/vlm_benchmark/cache/hub}"
lock="${MODEL_LOCK:-outputs/vlm_benchmark/model_lock.json}"
attempts="${DOWNLOAD_ATTEMPTS:-2}"
[[ "$attempts" =~ ^[1-9][0-9]*$ ]] || { echo 'DOWNLOAD_ATTEMPTS must be positive' >&2; exit 2; }
endpoints=("${HF_ENDPOINT:-https://hf-mirror.com}")
fallback="${HF_FALLBACK_ENDPOINT-https://huggingface.co}"
if [[ -n "$fallback" && "$fallback" != "${endpoints[0]}" ]]; then endpoints+=("$fallback"); fi
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export PYTHONUNBUFFERED=1
trap 'exit 130' INT
trap 'exit 143' TERM
failed=()
for model in "${models[@]}"; do
  complete=0
  for endpoint in "${endpoints[@]}"; do
    for ((attempt=1; attempt<=attempts; attempt++)); do
      echo "[$model] endpoint=$endpoint attempt=$attempt/$attempts"
      if HF_ENDPOINT="$endpoint" "$python_bin" -m vlm_benchmark.download_models \
          --models "$model" --cache "$cache" --lock "$lock" --endpoint "$endpoint" \
          --max-workers "${DOWNLOAD_WORKERS:-4}" "${extra_args[@]}"; then
        complete=1
        break 2
      else
        status=$?
        if [[ "$status" == 130 || "$status" == 143 ]]; then exit "$status"; fi
        if [[ "$status" == 78 ]]; then
          echo "[$model] Mirror metadata incompatible; skipping further retries on this mirror." >&2
          break
        fi
      fi
    done
  done
  if [[ "$complete" == 0 ]]; then failed+=("$model"); fi
done
if [[ ${#failed[@]} != 0 ]]; then
  echo "Incomplete models: ${failed[*]}. Rerun this command to resume." >&2
  exit 1
fi
if [[ ${#extra_args[@]} != 0 ]]; then
  echo 'Download plan checked; no weights downloaded.'
else
  echo "All selected snapshots verified. Lock: $lock"
fi
