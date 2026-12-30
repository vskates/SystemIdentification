#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/group4" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
PY4="${MERIT4_PY:-$PWD/../.venv/bin/python}"
[[ -x "$PY4" ]] || PY4=python3
exec "$PY4" -u group4/train.py "$@"
