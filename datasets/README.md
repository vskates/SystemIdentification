# Данные

| Датасет | Методы | Записи × отсчёты | Git LFS |
|---|---|---:|---:|
| BIRDy · RV-2SQ | 1.1–2.3 | $52\times1401$ | 23,6 МБ |
| MERIt · TUDOR | 3.1, 4.1–4.4 | $5\times10\times8000$ | 38,7 МБ |
| TUDOR · симуляция | 4.1–4.5 | $800\times100$ | 9,4 МБ |

## BIRDy

`./fetch-data birdy` → `birdy/rv2sq_standard.npz`

Одна заданная траектория, 52 реализации шума. $T=10$ с, $q\in\mathbb R^6$.

$$
\mathcal D_j=\big\{(q_i^*,\dot q_i^*,\ddot q_i^*,q_{i,j},\dot q_{i,j},\tau_{i,j},r_{i,j},R_{i,j})\big\}_{i=0}^{1400}.
$$

| Поля NPZ | Обозначение | Размер каждого массива |
|---|---|---|
| `q_ref`, `dq_ref`, `ddq_ref` | $q^*,\dot q^*,\ddot q^*$ | $50001\times6$ |
| `q`, `dq`, `tau` | $q,\dot q,\tau$ | $52\times1401\times6$ |
| `r`, `R` | Положение и ориентация захвата | $52\times1401\times3$, $52\times1401\times3\times3$ |

Команда для отсчёта $i$ берётся по индексу `sample_idx[i]`. При $i=0$ момент отсутствует.

| Методы | train | val | test |
|---|---|---|---|
| 1.1, 1.3, 2.1–2.3 | 0, 2–4 | 1, 5–7 | 44–51 |
| 1.2 | 0 | — | 2–51 |

## MERIt

`./fetch-data merit` → `merit/TUD01/` и `merit/MERIt_TUD01_200g_offline.npz`

$$
m\in\{0,100,200,300,400\}\ \text{г},\qquad \Delta t=0{,}01\ \text{с},\qquad q_1^*=0.
$$

MAT содержат все пять нагрузок, NPZ — записи для 200 г.

| Поля NPZ | Обозначение | Размер каждого массива |
|---|---|---|
| `q_ref`, `q`, `dq`, `current_A` | $q^*,q,\dot q,I$ | $10\times8000\times3$ |
| `strain_um_per_m` | $s_{21},s_{22},s_{31},s_{32}$ | $10\times8000\times4$ |

Для суставов 2 и 3 выбираются каналы `[..., 1:3]`. Моменты вычисляются по токам.

$$
u=(230\cdot0{,}0448\,I_2,\ 246\cdot0{,}0129\,I_3)^\top.
$$

При 200 г записи 001–006 используются для обучения, 007–008 для выбора модели, 009–010 для теста. Остальные нагрузки используются для проверки переноса.

## TUDOR · симуляция

`./fetch-data tudor-sim` → `data/sim/`. Повторная генерация из MERIt командой `./generate-data` → `data/generated/`.

$$
\eta=(w_2,\psi_2,w_3,\psi_3),\quad X=(\eta,q,\dot\eta,\dot q),\quad
Q^*=(F_2,M_2,F_3,M_3,Q_{q,2},Q_{q,3}).
$$

| Файлы NPZ | Поля | Один участок |
|---|---|---|
| train, validation, test | `x`, `u` — зашумлённое состояние и управление | $100\times12$, $99\times2$ |
| reference · только тест | `x`, `r` — точное состояние и поправки | $100\times12$, $99\times6$ |

Масштабы компонент хранятся в `protocol.json`. Разбиение MERIt сохранено, $480/160/160$ участков.

## Исходные MAT

| Источник | Команда | Каталог |
|---|---|---|
| [BIRDy · Zenodo](https://zenodo.org/records/4728085) | `./fetch-data --source authors birdy` | `data/raw/birdy/` |
| [MERIt · TU Dortmund](https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip) | `./fetch-data --source authors merit` | `data/raw/merit/` |

Загружаются только нужные MAT. Сборка NPZ и проверка SHA-256 выполняются автоматически.
