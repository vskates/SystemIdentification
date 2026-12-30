# Mitsubishi RV-2SQ

[Модель BIRDy](https://github.com/TUM-ICS/BIRDy/blob/main/Utils/SymbolicModelData/RobotDescriptionFiles/RV2SQ.m) · [Данные](../../datasets/birdy/) · [Лицензия](LICENSE-BIRDy.txt)

| Файл | Назначение |
|---|---|
| [rv2sq.xml](rv2sq.xml) | Манипулятор с шестью суставами, параметры приводов и ПД-регулятор MuJoCo |
| [rv2sq.py](rv2sq.py) | Шаг MJX с трением BIRDy и насыщением моментов |
| [rv2_eval.c](rv2_eval.c) | Расчёт динамики для идентификации |
| [check_trajectory.py](check_trajectory.py) | Проверка прогноза по 52 записям |

$$
u=(q^*,\dot q^*),\qquad \tau_{\mathrm{fr}}=b\odot\dot q+\tau_c\odot\tanh(100\dot q),\qquad \Delta t=0{,}0002\ \mathrm{с}.
$$

В XML используется интегратор Euler. При воспроизведении BIRDy шаг RK4 выполняется с постоянными моментами и трением.

Проверка из корня репозитория

```bash
./fetch-data birdy
.venv/bin/python models/rv2sq/check_trajectory.py
```
