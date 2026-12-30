# Группа 4 · MERIt

[Данные](../datasets/merit/) · [Таблица 6](../docs/results.pdf) · [Симуляция](simulation/) · [Источники](../SOURCES.md)

```bash
./fetch-data merit
./launch group4 --dataset merit
```

$$
(q,\dot q,s,u)\in\mathbb R^{10}
\longrightarrow 24\ (\tanh)
\longrightarrow (Q_\eta,Q_q)\in\mathbb R^6.
$$

| Метод | Настройка | A | B | Выбор |
|---|---|---|---|---|
| 4.1 | Вес проекции | 1 | 0,1 | A |
| 4.2 | Вес интегральной невязки | 0,3 | 1 | A |
| 4.3 | Штраф за изменение начального состояния | 0,1 | 1 | A |
| 4.4 | Переходы, шаг Adam | 9 · 0,004 | 33 · 0,001 | B |

A и B сравниваются на валидации при `seed=43`. Выбранная настройка повторяется при `seed=42,44`.

[Механика](mechanics.py) · [Оценка состояния](estimation.py) · [Обучение](train.py) · [Выбор модели](choose.py) · [Проверка](verify.py) · [Код авторов](vendor/)
