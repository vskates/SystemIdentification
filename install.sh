#!/usr/bin/env bash
# Install in the checkout. The default does not install system packages or datasets.
set -euo pipefail
cd "$(dirname "$0")"
mode=auto
system=0
for opt in "$@"; do
    case "$opt" in
        --cpu|--cuda) mode=${opt#--} ;;
        --system) system=1 ;;
        --check) exec ./doctor ;;
        -h|--help) echo "./install.sh [--cpu | --cuda] [--system] [--check]"; exit 0 ;;
        *) echo "Неизвестный аргумент $opt" >&2; exit 2 ;;
    esac
done
[[ $(uname -s) == Linux ]] || { echo "Для запуска нужен Linux"; exit 2; }
if ((system)); then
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
if [[ ! -x .venv/bin/python ]]; then
    interpreter=""
    for exe in "${PYTHON:-}" python3.11 python3.12 python3.10 python3; do
        if [[ -n "$exe" ]] && command -v "$exe" >/dev/null && "$exe" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12)' &>/dev/null; then
            interpreter=$exe; break
        fi
    done
    [[ -n "$interpreter" ]] || { echo "Укажите Python 3.10–3.12 через PYTHON=/путь/к/python ./install.sh"; exit 1; }
    if "$interpreter" -c 'import ensurepip' &>/dev/null; then
        "$interpreter" -m venv .venv
    elif "$interpreter" -c 'import virtualenv' &>/dev/null; then
        "$interpreter" -m virtualenv .venv
    else
        echo "Не найден venv. В Debian/Ubuntu выполните ./install.sh --system"; exit 1
    fi
fi
py="$PWD/.venv/bin/python"
"$py" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12),sys.version'
if ! "$py" -m pip --version >/dev/null 2>&1; then echo "В .venv нет pip. Создайте окружение с venv или virtualenv."; exit 1; fi
if [[ "$mode" == auto ]]; then
    mode=cpu
    if command -v nvidia-smi >/dev/null && [[ $(uname -m) == x86_64 ]]; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
        if [[ "$driver" =~ ^[0-9]+\. ]] && (( ${driver%%.*} >= 570 )); then mode=cuda; fi
    fi
fi
echo "Linux $(uname -m), $("$py" -V), профиль $mode"
if [[ -f .venv/profile ]] && [[ "$(<.venv/profile)" != "$mode" ]]; then
    echo "Для смены профиля сохраните старую .venv под другим именем и повторите установку."; exit 2
fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$py" -m pip install -q -r requirements.txt
if [[ "$mode" == cuda ]]; then
    "$py" -m pip install -q 'torch==2.7.0+cu128' --index-url https://download.pytorch.org/whl/cu128
    "$py" -m pip install -q 'jax[cuda12]==0.6.2' 'torch==2.7.0' -c requirements.txt
else
    "$py" -m pip install -q 'torch==2.7.0' --index-url https://download.pytorch.org/whl/cpu
fi
"$py" -m pip check
source scripts/env.sh
"$py" prepare.py
"$py" scripts/doctor.py --require "$mode"
printf '%s\n' "$mode" >.venv/profile
echo 'Готово. ./launch --reference для таблиц. ./fetch-data all для загрузки данных.'
