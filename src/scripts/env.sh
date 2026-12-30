export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/src/group4:$PWD/src/upstream/trajid:$PWD/src/upstream/sa:$PWD/src/models/rv2sq"
export MERIT4_PY="$PWD/.venv/bin/python"
