# Данные экспериментов

Данные хранятся в Git LFS. Для загрузки выбранной части выполните из корня проекта `./fetch-data birdy`, `./fetch-data merit` или `./fetch-data tudor-sim`. Команда `./fetch-data all` загружает 71,8 МБ и распаковывает симуляцию. Контрольные суммы находятся в [SHA256SUMS](SHA256SUMS).

| Каталог | Объём | Состав |
|---|---:|---|
| [birdy](birdy) | 23,6 МБ | Mitsubishi RV-2SQ, 52 реализации шума одной симуляционной траектории, 1401 отсчёт на запись. В NPZ также сохранены команды на сетке управления и индексы синхронизации. |
| [merit](merit) | 38,7 МБ | Реальный TUDOR. В TUD01 по 10 записей по 8000 отсчётов для каждой нагрузки 0, 100, 200, 300 и 400 г. Подготовленный NPZ соответствует 200 г. Прочие нагрузки нужны для таблицы 5. |
| [tudor-sim](tudor-sim) | 9,4 МБ | 800 синтетических участков по 100 состояний. Из MERIt взяты начальные углы, скорости и токи. Точные состояния и поправки на тесте хранятся отдельно в reference.npz. |

**Источники**

* Q. Leboutet et al., [BIRDy Experiment Data MDPI](https://doi.org/10.5281/zenodo.4728085), CC BY 4.0. Сигналы синхронизированы и перепакованы, добавлены ориентации и маска допустимых моментов. [Начальные оценки DIDIM](https://doi.org/10.5281/zenodo.4679467) приведены в experiments/initial_sensitivity/starts.npz.
* J. Malzahn, T. Bertram, [MERIt — A Multi-Elastic-Link Robot Identification Dataset](https://rst.etit.tu-dortmund.de/forschung/robotik/leichtbau/details-tudor/), Institute of Control Theory and Systems Engineering, TU Dortmund, Germany. Серия TUD01, дата обращения 30.12.2026. [Архив авторов](https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip), [описание и схема](https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Media_Forschung/Robotik/Leichtbau/Downloads/MERIt_Documentation.pdf#page=3). При использовании данных в публикациях сошлитесь на авторов.
* TUDOR-sim подготовлен для таблицы 7 этого проекта. Параметры, масштабы и состав выборок находятся в protocol.json внутри ZIP. Для повторной генерации нужны MERIt и команда `./generate-data`.

В каталоге data лежат только адаптеры и относительные ссылки. Результаты экспериментов находятся отдельно от входных данных.
