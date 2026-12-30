# SystemIdentification

[Методы · PDF](docs/main.pdf) · [Результаты · PDF](docs/results.pdf) · [Данные и обозначения](datasets/) · [Исходники TeX](docs/)

## Linux

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/vskates/SystemIdentification.git
cd SystemIdentification
./install.sh
./fetch-data all
./launch 1.2 2.3
```

Установка создаёт локальную `.venv`. Нужны Python 3.10–3.12, Git LFS, GCC и G++. Для установки системных пакетов на Debian/Ubuntu предусмотрена команда `./install.sh --system`. Для запуска без GPU используйте `./install.sh --cpu`. Команда `./doctor` проверяет окружение и шаг MJX без графического интерфейса.

## Запуск

| Команда | Результат |
|---|---|
| `./launch --reference` | Все таблицы из сохранённых экспериментов, без загрузки данных и повторного обучения |
| `./launch 1.1 1.3` | TrajID-Param и SIMPLER |
| `./launch group2` | NNODEs, NNAP и PHY + ANN |
| `./launch 3.1` | Идентификация TUDOR и перенос на четыре другие нагрузки |
| `./launch 4.2 --dataset merit` | WP-NODE на измерениях |
| `./launch 4.5` | RHONN на симуляции |
| `./launch all` | Все 12 методов в порядке таблиц |
| `./launch all --sensitivity train` | То же с повторным обучением для всех 7800 запусков чувствительности |

Без `--reference` методы обучаются заново. Для групп 1 и 2 размахи R по умолчанию пересчитываются по архиву 52 × 25 запусков каждого метода. Для полного пересчёта укажите `--sensitivity train`, для пропуска — `--sensitivity skip`. Полная серия на CPU может занять несколько дней.

По умолчанию 4.1–4.4 проверяются на MERIt и в симуляции. Для выбора одного эксперимента укажите `--dataset merit` или `--dataset sim`. В 4.5 требуется полное состояние. Для группы 4 зафиксирована [калибровка 3.1](reference/merit/selection.json), использованная при подготовке симуляции.

Таблицы выводятся в терминал и в `runs/<дата-время>/` как TXT, CSV и JSON. Путь задаётся через `--out`. Параметры, модели и журналы сохраняются рядом. Числа после повторного обучения могут отличаться из-за точности вычислений и аппаратной платформы.

## Данные

Скачивание только по команде. [Состав, размер и обозначения](datasets/README.md).

```bash
./fetch-data birdy            # 1.1–2.3
./fetch-data merit            # 3.1, 4.1–4.4
./fetch-data tudor-sim        # 4.1–4.5
./fetch-data --check all      # SHA-256, без сети
```

Повторная генерация симуляции из MERIt с исходным разбиением и фиксированным шумом

```bash
./fetch-data merit
./generate-data
./launch 4.5 --sim-data data/generated
```

[Реализации и лицензии](SOURCES.md) · [Проверка воспроизводимости](tests/)
