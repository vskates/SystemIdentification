# Структура кода

```text
./fetch-data → datasets/
./launch     → scripts/launch.py → обучение → прогноз → scripts/tables.py → runs/
```

| Каталог | Назначение |
|---|---|
| `scripts/` | Команды, выбор методов, расчёт метрик и вывод таблиц |
| `data/` | Чтение и подготовка сигналов BIRDy и MERIt |
| `models/` | Модели RV-2SQ и TUDOR |
| `adapters/` | Интерфейсы методов к данным и моделям |
| `experiments/` | Обучение и прогноз для групп 1–3, анализ чувствительности |
| `group4/` | Обучение поправок на MERIt и в симуляции |
| `upstream/` | Код авторов, используемый в экспериментах |
| `reference.zip` | Оценки параметров и ошибки для `--reference` и расчёта чувствительности |

## Где искать реализацию

| Метод | Запуск | Основной код |
|---|---|---|
| 1.1 TrajID-Param | `./launch 1.1` | `adapters/trajid.py` |
| 1.2 DIDIM | `./launch 1.2` | `experiments/initial_sensitivity/didim.py` |
| 1.3 SIMPLER | `./launch 1.3` | `adapters/simpler.py` |
| 2.1 NNODEs | `./launch 2.1` | `adapters/hybrid.py` |
| 2.2 NNAP | `./launch 2.2` | `adapters/hybrid.py` |
| 2.3 PHY + ANN | `./launch 2.3` | `adapters/roblue_core.py` |
| 3.1 Углы и спектры деформаций | `./launch 3.1` | `experiments/merit_loaded.py` |
| 4.1 Ортогональная регуляризация | `./launch 4.1` | `group4/train.py` |
| 4.2 WP-NODE | `./launch 4.2` | `group4/train.py` |
| 4.3 GRS | `./launch 4.3` | `group4/estimation.py` |
| 4.4 PEM–MHE | `./launch 4.4` | `group4/estimation.py` |
| 4.5 RHONN | `./launch 4.5` | `group4/simulation/zheng.py` |

Группа 4 использует фиксированную калибровку 3.1 из `models/tudor/`. Для 4.1–4.4 по умолчанию выполняются оба эксперимента. Для 4.5 нужно полное состояние, доступное только в симуляции.

## Настройки

| Задача | Файл |
|---|---|
| Загрузка исходных MAT | `scripts/sources.py` |
| Разбиение BIRDy | `experiments/group1_split.json` |
| Настройки группы 2 | `experiments/group2_defaults.json` |
| Чувствительность к инициализации | `scripts/sensitivity.py` |
| Обучение и перенос на другие нагрузки | `experiments/merit_load_cli.py` |
| Выбор модели на MERIt | `group4/choose.py` |
| Генерация TUDOR | `group4/simulation/generate.py` |
| Обучение на симуляции | `group4/simulation/study.py` |

Для авторской реализации DIDIM доступна команда `./launch 1.2 --octave` с GNU Octave и пакетом signal. По умолчанию используется реализация на C и SciPy.

## Проверка результатов

Команда `./launch 1.2 --reference` пересчитывает таблицы по сохранённым запускам. Команда `./launch 1.2` обучает модель заново. Для сравнения используйте `1.csv` и `1-R.csv` в каталогах запусков.
