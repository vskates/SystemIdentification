# Проверка воспроизводимости

Из корня проекта после [установки](../README.md)

| Команда | Что проверяется |
|---|---|
| `./doctor` | Зависимости и один шаг MJX |
| `.venv/bin/python tests/check_tables.py` | 11 таблиц, 40 строк и выбор методов по [results.tex](../docs/results.tex) |
| `./fetch-data --check all` | Контрольные суммы скачанных датасетов |
| `./fetch-data --source authors birdy merit` | Сборка из MAT и совпадение SHA-256 с Git LFS |
| `./launch 1.2 2.3` | Обучение и тест двух методов с общим отчётом |
| `./generate-data` | Генерация симуляции из MERIt |
| `.venv/bin/python tests/check_sim.py` | Сравнение генерации с архивом TUDOR по всем массивам |

Для двух последних команд нужны `./fetch-data merit tudor-sim` и новый каталог `data/generated/`.
