# Структура проекта

[На главную](../) · [Данные](DATA.md) · [Команды](RUN.md)

## Как проходит запуск

```text
./fetch-data → datasets/ → data/
                             ↓
./launch → scripts/launch.py → обучение → тест → scripts/tables.py → runs/
./launch --reference          → reference/      → scripts/tables.py → runs/
```

Например, `./launch 2.3` выбирает PHY + ANN в [launch.py](../scripts/launch.py). Скрипт [hybrid_runs.py](../experiments/hybrid_runs.py) обучает модель из [hybrid.py](../adapters/hybrid.py). Затем [tables.py](../scripts/tables.py) выводит строку 2.3 и рассчитывает чувствительность по [архиву](../reference/spans/).

## Где что лежит

| Каталог | Назначение |
|---|---|
| [datasets/](../datasets/) | Датасеты Git LFS, обозначения сигналов и контрольные суммы |
| [data/](../data/) | Подготовка массивов BIRDy и MERIt, ссылки на данные, распакованная симуляция |
| [models/](../models/) | Динамика [RV-2SQ](../models/rv2sq/) и [TUDOR](../models/tudor/) |
| [adapters/](../adapters/) | Связь методов с моделями роботов и форматом измерений |
| [experiments/](../experiments/) | Обучение и тест групп 1–3, разбиения, настройки и анализ чувствительности |
| [group4/](../group4/) | Методы 4.1–4.5, общая механика и [симуляция](../group4/simulation/) |
| [scripts/](../scripts/) | Загрузка исходных данных, выбор методов, запуск и вывод таблиц |
| [upstream/](../upstream/) и [group4/vendor/](../group4/vendor/) | Код авторов и лицензии |
| [patches/](../patches/) | Изменения интерфейсов TrajID и SIMPLER |
| [reference/](../reference/) | Архив оценок, ошибок и калибровки 3.1 для группы 4 |
| [docs/](./) | Описание методов, эксперименты, PDF и TeX |
| [tests/](../tests/) | Сверка таблиц и генерации данных |
| `.venv/`, `.deps/` | Локальное окружение и скомпилированные библиотеки |
| `runs/` | Результаты новых запусков |

## Точки входа

| Команда | Что выполняется |
|---|---|
| [install.sh](../install.sh) | [Зависимости](../requirements.txt) → [проверка кода авторов](../prepare.py) → [диагностика](../scripts/doctor.py) |
| [fetch-data](../fetch-data) | Git LFS или [загрузка с сайтов авторов](../scripts/sources.py) → проверка SHA-256 |
| [generate-data](../generate-data) | MERIt → [генератор](../group4/simulation/generate.py) → `data/generated/` |
| [launch](../launch) | [Окружение](../scripts/env.sh) → [методы](../scripts/methods.py) → [запуск](../scripts/launch.py) → [таблицы](../scripts/tables.py) |

## Где меняется эксперимент

| Методы | Запуск и настройки | Реализация |
|---|---|---|
| 1.1, 1.3 | [Запуски](../experiments/birdy_repeats.py) · [разбиение](../experiments/group1_split.json) | [TrajID](../adapters/trajid.py) · [SIMPLER](../adapters/simpler.py) |
| 1.2 | [Запуск](../scripts/run_birdy.py) | [C и SciPy](../experiments/initial_sensitivity/didim.py) · [Octave](../adapters/didim.m) |
| 2.1–2.3 | [Обучение](../experiments/hybrid_runs.py) · [настройки](../experiments/group2_defaults.json) | [Модели](../adapters/hybrid.py) · [PHY + ANN](../adapters/roblue_core.py) |
| 1.1–2.3, чувствительность | [Запуск](../scripts/sensitivity.py) | [Группа 1](../experiments/initial_sensitivity/) · [группа 2](../experiments/sensitivity2/) |
| 3.1 | [Запуск](../experiments/merit_load_cli.py) · [тест](../experiments/merit_load_report.py) | [Калибровка](../experiments/merit_calibrate.py) · [обучение](../experiments/merit_loaded.py) · [масштабы времени](../adapters/merit_scales.py) |
| 4.1–4.4, MERIt | [Запуск](../group4/pilot.sh) · [выбор модели](../group4/choose.py) | [Механика](../group4/mechanics.py) · [обучение](../group4/train.py) · [оценка состояния](../group4/estimation.py) |
| 4.1–4.5, симуляция | [Запуск](../group4/simulation/study.py) · [тест](../group4/simulation/evaluate.py) | [RHONN](../group4/simulation/zheng.py) · [проверка](../group4/simulation/verify.py) |

[run.py](../run.py) обслуживает отдельные прогоны группы 1, включая режим Octave. Для общего сравнения используется `./launch`.
