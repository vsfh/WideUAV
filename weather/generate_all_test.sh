#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m weather.generate_test_set "$@"
