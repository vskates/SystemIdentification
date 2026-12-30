# Данные

| Датасет | Методы | Записи × отсчёты | Объём |
|---|---|---:|---:|
| [BIRDy · RV-2SQ](birdy) | 1.1–2.3 | $52\times1401$ | 23,6 МБ |
| [MERIt · TUDOR](merit) | 3.1, 4.1–4.4 | $5\times10\times8000$ | 38,7 МБ |
| [TUDOR · симуляция](tudor-sim) | 4.1–4.5 | $800\times100$ | 9,4 МБ |

`./fetch-data birdy` · `./fetch-data merit` · `./fetch-data tudor-sim` · `./fetch-data all`

$j$ — запись, $i$ — отсчёт, $*$ — задание, $\mathrm{изм}$ — измерение.

## 1. BIRDy

Одна траектория, 52 реализации шума. $T=10$ с, $q\in\mathbb R^6$.

$$
\mathcal D_j=\big\{q_i^*,\dot q_i^*,\ddot q_i^*,q_{i,j}^{\mathrm{изм}},\dot q_{i,j}^{\mathrm{изм}},\tau_{i,j}^{\mathrm{изм}},r_{i,j},R_{i,j}\big\}_{i=0}^{1400}.
$$

| Метод | Данные | train / val / test |
|---|---|---|
| 1.1 | $q^*,\dot q^*,q,\dot q$ | 4 / 4 / 8 |
| 1.3 | $q^*,\dot q^*,r,R$ | 4 / 4 / 8 |
| 1.2 | $q^*,\dot q^*,\ddot q^*,\tau$ | 1 / 0 / 50 |
| 2.1–2.3 | $\tau,q,\dot q$ при $i\ge1$ | 4 / 4 / 8 |

$r,R$ — положение и ориентация захвата. Для DIDIM запись 1 зарезервирована. [Индексы разбиения](../experiments/group1_split.json) начинаются с нуля.

## 2. MERIt

[Схема TUDOR](https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Media_Forschung/Robotik/Leichtbau/Downloads/MERIt_Documentation.pdf#page=3) · $q_1^*=0$, $q=(q_2,q_3)^\top$, $\Delta t=0{,}01$ с.

$$
\mathcal D_j=\big\{q^*_{i,j},q_{i,j},\dot q_{i,j},I_{i,j},s_{i,j}\big\}_{i=0}^{7999},\qquad
u_\ell=n_\ell k_{\tau,\ell}I_\ell,\quad \ell\in\{2,3\}.
$$

$I$ — токи приводов, $u$ — моменты, $s=(s_{21},s_{22},s_{31},s_{32})^\top$ — деформации звеньев.

| Масса, г | Записи | Участки по 100 отсчётов |
|---|---|---:|
| 200 · train | 001–006 | 480 |
| 200 · val | 007–008 | 160 |
| 200 · test | 009–010 | 160 |
| 0, 100, 300, 400 · перенос | 001–010 для каждой массы | $4\times800$ |

## 3. TUDOR · симуляция

Из MERIt при 200 г взяты $q_0,\dot q_0$ и токи приводов. Разбиение сохранено.

$$
X_0=(q_0,\dot q_0,\eta_{\mathrm{ст}}(q_0),0),\qquad
X_{i+1}=\mathcal F_{\hat p}(X_i,u_i,Q_\eta^*(X_i),Q_q^*(X_i)).
$$

$$
\widetilde X_{i,k}=X_{i,k}+\xi_{i,k},\qquad
\xi_{i,k}\sim\mathcal N(0,\sigma_k^2),\qquad
\sigma_k=0{,}005\,\mathrm{std}_{\mathrm{train}}(X_k).
$$

| Файлы | Данные одного участка | Размерность |
|---|---|---|
| train, validation, test | $\widetilde X,\ u$ | $100\times12,\ 99\times2$ |
| reference · только тест | $X,\ (Q_\eta^*,Q_q^*)$ | $100\times12,\ 99\times6$ |

$\eta$ — прогибы и углы поворота сечений. $Q^*$ — заданные поправки. [Генератор](../group4/simulation/generate.py) · [Масштабы и порядок каналов](tudor-sim/README.md) · [SHA-256](SHA256SUMS).

### Источники

* Q. Leboutet et al. [BIRDy, CC BY 4.0](https://doi.org/10.5281/zenodo.4728085) · [Инициализации DIDIM](https://doi.org/10.5281/zenodo.4679467). Данные синхронизированы, добавлены ориентации и маска моментов.
* J. Malzahn, T. Bertram. [MERIt — A Multi-Elastic-Link Robot Identification Dataset](https://rst.etit.tu-dortmund.de/forschung/robotik/leichtbau/details-tudor/), TU Dortmund, TUD01, 30.12.2026. [Архив авторов](https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip).
