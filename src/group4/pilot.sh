#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${GROUP4_OUT:-runs/merit4_200g}"
mkdir -p "$dest"
run(){
    local m="$1" label="$2"
    shift 2
    bash group4/run.sh "$m" --out "$dest/$m/$label" "$@" > "$dest/$m/$label.log" 2>&1
}
fit(){
    local m=$1
    mkdir -p "$dest/$m"
    run "$m" A --seed 43
    case "$m" in
       4.1) run "$m" B --seed 43 --weight .1;;
       4.2) run "$m" B --seed 43 --weight 1.;;
       4.3) run "$m" B --seed 43 --weight 1.;;
       4.4) run "$m" B --seed 43 --pem-horizon 33 --lr .001;;
    esac
    python3 group4/choose.py "$dest/$m" select
    for seed in 42 44; do
        read -r lr w n < <(python3 group4/choose.py "$dest/$m" config)
        run "$m" "s$seed" --seed "$seed" --lr "$lr" --weight "$w" --pem-horizon "$n"
    done
    python3 group4/choose.py "$dest/$m" freeze
}
if [[ ${1:-} == --fit ]]; then
    pids=()
    for m in ${GROUP4_METHODS:-4.4 4.3 4.2 4.1}; do fit "$m" & pids+=("$!"); done
    ret=0
    for pid in "${pids[@]}"; do wait "$pid" || ret=1; done
    exit "$ret"
elif [[ ${1:-} == --test ]]; then
    for m in ${GROUP4_METHODS:-4.1 4.2 4.3 4.4}; do python3 group4/choose.py "$dest/$m" verify; done
    bash group4/run.sh 3.1 --out "$dest/3.1" --test
    for m in ${GROUP4_METHODS:-4.1 4.2 4.3 4.4}; do
        for label in "$(cat "$dest/$m/winner")" s42 s44; do
            bash group4/run.sh "$m" --out "$dest/$m/$label" --test
        done
    done
    python3 group4/report.py "$dest" ${GROUP4_METHODS:-}
else
    echo "./launch group4 --fit | --test"
fi
