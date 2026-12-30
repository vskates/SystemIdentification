#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/group4" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=3
py="${MERIT4_PY:-$PWD/.venv/bin/python}"
[[ -x "$py" ]] || py=python3
dest="${TUDOR_SIM_OUT:-runs/tudor_sim5}"
sim=group4/simulation
mode=$1
shift
methods=(4.4 4.3 4.1 4.2 4.5)
test_args=()
if [[ $mode == 4.5 ]]; then methods=(4.5); test_args=(--only 4.5); fi
generate(){
    if [[ ! -s "$dest/data/protocol.json" ]]; then
        "$py" -Bu "$sim/generate.py" "$dest/data"
    fi
}
fit(){
    local m pid ret=0 pids=()
    generate
    for m in "${methods[@]}"; do
        if [[ -e "$dest/$m/frozen.json" ]]; then
            echo "Saved $m at $dest. Set TUDOR_SIM_OUT to an empty directory for a new fit." >&2
            return 2
        fi
    done
    for m in "${methods[@]}"; do
        "$py" -Bu "$sim/study.py" "$dest" "$m" >"$dest/$m.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    for m in "${methods[@]}"; do tail -n 4 "$dest/$m.log"; done
    return "$ret"
}
evaluate(){
    "$py" -Bu "$sim/evaluate.py" "$dest" "${test_args[@]}"
}
case "${1:---help}" in
  --data) generate ;;
  --fit) fit ;;
  --checks) generate; "$py" -Bu "$sim/checks.py" "$dest" ;;
  --test) evaluate ;;
  --verify) "$py" -Bu "$sim/verify.py" "$dest" "${test_args[@]}" ;;
  --all) generate; "$py" -Bu "$sim/checks.py" "$dest"; fit; evaluate; "$py" -Bu "$sim/verify.py" "$dest" "${test_args[@]}" ;;
  --help|-h) echo "TUDOR simulation: ./launch $mode --data | --fit | --test | --checks | --verify | --all"
         echo "TUDOR_SIM_OUT=$dest   MERIT4_PY=$py" ;;
  *) exit 2 ;;
esac
