# BIRDy · RV-2SQ

[Данные](../) · [Zenodo](https://zenodo.org/records/4728085) · [Подготовка](../../data/birdy_inputs.py) · [Разбиение](../../experiments/group1_split.json)

`./fetch-data birdy` → `rv2sq_standard.npz`

| Поля NPZ | Обозначение | Размер каждого массива | Единицы |
|---|---|---|---|
| `t_ctrl` | $t_k$ | $50001$ | с |
| `q_ref`, `dq_ref`, `ddq_ref` | $q_k^*,\dot q_k^*,\ddot q_k^*$ | $50001\times6$ | рад, рад/с, рад/с² |
| `t`, `sample_idx` | $t_i,k_i$ | $1401$ | с, индекс |
| `q`, `dq`, `tau` | $q_{i,j},\dot q_{i,j},\tau_{i,j}$ | $52\times1401\times6$ | рад, рад/с, Н·м |
| `r` | $r_{i,j}$ | $52\times1401\times3$ | м |
| `R` | $R_{i,j}$ | $52\times1401\times3\times3$ | — |

`sample_idx[i]` связывает измерение с командой. `tau_valid[0] = False` означает, что при $i=0$ момент отсутствует.

$$
k_i=\min\{k:t_k^{\mathrm{ctrl}}\ge t_i\},\qquad
(r_{i,j},R_{i,j})=\mathrm{FK}(q_{i,j}).
$$

Индексы записей в Python начинаются с нуля. Для DIDIM обучение проводится на записи 0, тест — на 2–51. Запись 1 отложена.
