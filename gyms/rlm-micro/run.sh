#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/python:$ROOT/gyms/rlm-micro${PYTHONPATH:+:$PYTHONPATH}"
exec python3 "$ROOT/gyms/rlm-micro/rlm_gym/train.py" "$@"
