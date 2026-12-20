#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/test.py --config configs/default.yaml "$@"
