export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1
if [[ -z ${SYSID_ENV:-} ]]; then
    SYSID_ENV="$PWD/src/.deps/venv"
    if [[ -L $SYSID_ENV ]]; then
        SYSID_ENV=$(realpath -m "$SYSID_ENV")
    elif [[ -s .venv/profile ]]; then
        SYSID_ENV="$PWD/.venv"
    fi
fi
export PATH="$SYSID_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/src/group4:$PWD/src/upstream/trajid:$PWD/src/upstream/sa:$PWD/src/models/rv2sq"
export MERIT4_PY="$SYSID_ENV/bin/python"
