# Загрузка данных

[На главную](../) · [Состав датасетов](../datasets/) · [Запуск методов](RUN.md)

Команды выполняются из корня проекта после `./install.sh`. Выберите один источник.

## 1. Готовые данные из GitHub

```bash
./fetch-data all
```

Для отдельного эксперимента достаточно одной строки.

| Методы | Команда | Каталог |
|---|---|---|
| 1.1–2.3 | `./fetch-data birdy` | [datasets/birdy](../datasets/birdy/) |
| 3.1, 4.1–4.4 на роботе | `./fetch-data merit` | [datasets/merit](../datasets/merit/) |
| 4.1–4.5 в симуляции | `./fetch-data tudor-sim` | [datasets/tudor-sim](../datasets/tudor-sim/) → `data/sim/` |

Чтобы при последующих `git pull` файлы LFS загружались только по запросу, выполните `git lfs install --local --skip-smudge` один раз.

Для проверки без сети выполните `./fetch-data --check all` или замените `all` именем датасета.

## 2. Исходные данные с сайтов авторов

| Источник | Команда | Исходные файлы |
|---|---|---|
| [BIRDy · Zenodo](https://zenodo.org/records/4728085) | `./fetch-data --source authors birdy` | `data/raw/birdy/` · 2 MAT |
| [MERIt · TU Dortmund](https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip) | `./fetch-data --source authors merit` | `data/raw/merit/` · 5 MAT |

Из архивов скачиваются только нужные MAT. Скрипт проверяет [SHA-256 исходников](../datasets/RAW_SHA256SUMS), собирает NPZ и сверяет [SHA-256 готовых данных](../datasets/SHA256SUMS). После этого команды `./launch` те же.

## 3. Собственная симуляция TUDOR

После загрузки MERIt из любого источника

```bash
./generate-data
./launch group4 --dataset sim --sim-data data/generated
```

Для повторной генерации укажите новый каталог, например `./generate-data data/generated-2`. Для запуска всех методов с собственной симуляцией используйте `./launch all --sim-data data/generated`.

[Исходные файлы BIRDy](../data/birdy_inputs.py) · [Подготовка MERIt](../data/merit_inputs.py) · [Генератор TUDOR](../group4/simulation/generate.py)
