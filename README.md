# SystemIdentification

[Методы](docs/main.pdf) · [Результаты](docs/results.pdf) · [Данные](datasets/) · [Все команды](src/README.md#где-искать-реализацию) · [Структура проекта](src/) · [Источники](SOURCES.md)

## Первый запуск на Linux

Нужны Git, Python 3.10–3.12, Git LFS, GCC и G++. На Ubuntu и Debian недостающие системные пакеты устанавливаются командой `./install.sh --system`.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/vskates/SystemIdentification.git
cd SystemIdentification
./install.sh
./fetch-data birdy
./launch 1.2
```

Так запускается DIDIM на BIRDy. Таблицы выводятся в терминал и сохраняются в `runs/`.

При повторной установке `./install.sh` проверяет выбранную среду, затем локальные `.venv-cu128` (для CUDA) и `.venv`. Если среда подходит, её пакеты сохраняются. Активировать среду вручную не нужно.

| Задача | Команда |
|---|---|
| Подключить готовую среду из другой копии проекта | `./install.sh --env /путь/к/среде` |
| Проверить установку без скачивания пакетов | `./install.sh --check` |
| Выбрать CPU или CUDA | `./install.sh --cpu` или `./install.sh --cuda` |

## Данные

| Задача | Команда |
|---|---|
| Скачать все три датасета из GitHub LFS · 71,8 МБ | `./fetch-data all` |
| Скачать исходные MAT с сайтов авторов и собрать BIRDy и MERIt | `./fetch-data --source authors birdy merit` |
| Сгенерировать симуляцию TUDOR из MERIt | `./generate-data` |

[Файлы, сигналы и разбиение](datasets/) · [Выбор источника](datasets/README.md#исходные-mat)

## Запуск методов

`./launch --list` показывает все методы и нужные для них датасеты.

| Задача | Команда |
|---|---|
| Несколько методов на BIRDy | `./launch 1.2 2.3` |
| Вся группа 2 | `./launch group2` |
| Группа 4 на реальных записях | `./launch group4 --dataset merit` |
| Все методы на данных из GitHub | `./launch all` |
| Таблицы из архива без обучения и скачивания датасетов | `./launch --reference` |

По умолчанию модели обучаются заново, а чувствительность к инициализации рассчитывается по архиву. Для повторного обучения во всех 7 800 запусках чувствительности используется `./launch all --sensitivity train`.

[Команды для каждого из 12 методов](src/README.md#где-искать-реализацию) · [Проверка результатов](src/README.md#проверка-результатов)
