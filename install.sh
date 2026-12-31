#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=auto
system=0
check=0
existing=
while (( $# )); do
    case "$1" in
        --cpu|--cuda) mode=${1#--} ;;
        --system) system=1 ;;
        --check) check=1 ;;
        --env)
            [[ -n ${2:-} ]] || { echo "Укажите путь к готовой среде после --env"; exit 2; }
            existing=$(realpath -e -- "$2")
            shift ;;
        -h|--help) echo "./install.sh [--cpu | --cuda] [--system] [--env PATH] [--check]"; exit 0 ;;
        *) echo "Неизвестный аргумент $1" >&2; exit 2 ;;
    esac
    shift
done
[[ $(uname -s) == Linux ]] || { echo "Для запуска нужен Linux"; exit 2; }
if ((system && !check)); then
    command -v apt-get >/dev/null || { echo "Автоустановка пакетов ОС поддерживает Debian и Ubuntu."; exit 2; }
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends git git-lfs build-essential python3-venv python3-dev libgl1 libegl1
fi
for bin in gcc g++ git; do
    command -v "$bin" >/dev/null || { echo "Нет $bin. В Debian/Ubuntu выполните ./install.sh --system"; exit 1; }
done
if ! git lfs version >/dev/null 2>&1; then
    echo "Для выборочной загрузки данных нужен git-lfs. В Debian/Ubuntu выполните ./install.sh --system" >&2
fi
if [[ $mode == auto ]]; then
    mode=cpu
    if [[ -f src/.deps/profile ]]; then
        mode=$(<src/.deps/profile)
    elif command -v nvidia-smi >/dev/null && [[ $(uname -m) == x86_64 ]]; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
        if [[ "$driver" =~ ^[0-9]+\. ]] && (( ${driver%%.*} >= 570 )); then mode=cuda; fi
    fi
fi
echo "Linux $(uname -m), профиль $mode"

verify() (
    export SYSID_ENV="$1"
    [[ -x "$SYSID_ENV/bin/python" ]] || { echo "Не найден $SYSID_ENV/bin/python"; exit 1; }
    source src/scripts/env.sh
    cd src
    echo "Проверка $SYSID_ENV"
    "$MERIT4_PY" scripts/doctor.py --require "$mode"
)

if (( check )); then
    source src/scripts/env.sh
    [[ -f src/.deps/compat/RV2SQ.m ]] || { echo "Сначала выполните ./install.sh"; exit 1; }
    verify "${existing:-$SYSID_ENV}"
    exit
fi

if [[ -n "$existing" ]]; then
    verify "$existing"
else
    candidates=(src/.deps/venv)
    if [[ $mode == cuda ]]; then candidates+=(.venv-cu128); fi
    candidates+=(.venv ".venv-$mode")
    declare -A seen=()
    for dir in "${candidates[@]}"; do
        [[ -x "$dir/bin/python" ]] || continue
        dir=$(realpath -e -- "$dir")
        [[ ! ${seen[$dir]:-} ]] || continue
        seen[$dir]=1
        if verify "$dir"; then existing="$dir"; break; fi
        echo "Среда $dir не прошла проверку."
    done
fi

if [[ -n "$existing" ]]; then
    env_dir="$existing"
    echo "Используется готовая среда $env_dir"
else
    env_dir=
    for dir in "$PWD/.venv" "$PWD/.venv-$mode"; do
        if [[ ! -L $dir && ( ! -e $dir || -f $dir/.installing-$mode ) ]]; then
            env_dir="$dir"
            break
        fi
    done
    if [[ -z "$env_dir" ]]; then
        echo "Обе папки .venv и .venv-$mode заняты. Проверьте среды или укажите ./install.sh --env PATH."
        exit 1
    fi
    interpreter=""
    for exe in "${PYTHON:-}" python3.11 python3.12 python3.10 python3; do
        if [[ -n "$exe" ]] && command -v "$exe" >/dev/null && "$exe" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12)' &>/dev/null; then
            interpreter=$exe; break
        fi
    done
    [[ -n "$interpreter" ]] || { echo "Укажите Python 3.10–3.12 через PYTHON=/путь/к/python ./install.sh"; exit 1; }
    echo "Установка в $env_dir"
    mkdir -p "$env_dir"
    touch "$env_dir/.installing-$mode"
    if "$interpreter" -c 'import ensurepip' &>/dev/null; then
        "$interpreter" -m venv "$env_dir"
    elif "$interpreter" -c 'import virtualenv' &>/dev/null; then
        "$interpreter" -m virtualenv "$env_dir"
    else
        echo "Не найден venv. В Debian/Ubuntu выполните ./install.sh --system"; exit 1
    fi
    py="$env_dir/bin/python"
    export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=${PIP_DEFAULT_TIMEOUT:-120} PIP_RETRIES=${PIP_RETRIES:-5}
    if [[ $mode == cuda ]]; then
        "$py" -m pip install -r src/requirements.txt 'torch==2.8.0' 'jax[cuda12]==0.6.2' \
            'nvidia-cuda-nvcc-cu12==12.8.93' 'nvidia-nvshmem-cu12==3.2.5'
    else
        "$py" -m pip install -r src/requirements.txt
        "$py" -m pip install 'torch==2.7.0+cpu' --index-url https://download.pytorch.org/whl/cpu
    fi
    "$py" -m pip check
    verify "$env_dir"
    printf '%s\n' "$mode" > "$env_dir/profile"
    rm -- "$env_dir/.installing-$mode"
fi
(cd src && "$env_dir/bin/python" prepare.py)
ln -sfnT -- "$env_dir" src/.deps/venv
printf '%s\n' "$mode" > src/.deps/profile
echo 'Готово. ./launch --reference для таблиц. ./fetch-data all для загрузки данных.'
