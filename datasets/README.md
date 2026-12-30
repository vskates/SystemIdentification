# Данные

[Как скачать](../docs/DATA.md) · [Как запустить](../docs/RUN.md) · [Источники](../SOURCES.md) · [SHA-256](SHA256SUMS)

| Датасет | Робот | Методы | Записи × отсчёты | Объём |
|---|---|---|---:|---:|
| [BIRDy](birdy/) | RV-2SQ · симуляция | 1.1–2.3 | $52\times1401$ | 23,6 МБ |
| [MERIt](merit/) | TUDOR · измерения | 3.1, 4.1–4.4 | $5\times10\times8000$ | 38,7 МБ |
| [TUDOR](tudor-sim/) | TUDOR · симуляция | 4.1–4.5 | $800\times100$ | 9,4 МБ |

$i$ — отсчёт, $j$ — запись, $q^*$ — задание, $q$ — измеренные углы.

## [BIRDy](birdy/)

Одна заданная траектория, 52 реализации шума. $T=10$ с, $q\in\mathbb R^6$.

$$
\mathcal D_j=\big\{(q_i^*,\dot q_i^*,\ddot q_i^*,q_{i,j},\dot q_{i,j},\tau_{i,j},r_{i,j},R_{i,j})\big\}_{i=0}^{1400}.
$$

| Метод | Входы при обучении | train / val / test |
|---|---|---|
| 1.1 | $q^*,\dot q^*,q,\dot q$ | 4 / 4 / 8 |
| 1.2 | $q^*,\dot q^*,\tau$ | 1 / 0 / 50 |
| 1.3 | $q^*,\dot q^*,r,R$ | 4 / 4 / 8 |
| 2.1–2.3 | $\tau,q,\dot q$, $i\ge1$ | 4 / 4 / 8 |

## [MERIt](merit/)

$q_1^*=0$, $q=(q_2,q_3)^\top$, $s=(s_{21},s_{22},s_{31},s_{32})^\top$, $\Delta t=0{,}01$ с.

$$
\mathcal D_j=\big\{(q^*_{i,j},q_{i,j},\dot q_{i,j},I_{i,j},s_{i,j})\big\}_{i=0}^{7999},
\qquad u_\ell=n_\ell k_{\tau,\ell}I_\ell,\quad \ell\in\{2,3\}.
$$

| Выборка | Груз, г | Записи | Участки по 100 отсчётов |
|---|---|---|---:|
| train | 200 | 001–006 | 480 |
| val | 200 | 007–008 | 160 |
| test | 200 | 009–010 | 160 |
| Перенос 3.1 | 0, 100, 300, 400 | 001–010 для каждой массы | $4\times800$ |

## [TUDOR · симуляция](tudor-sim/)

Из MERIt при 200 г взяты $q_0,\dot q_0,I_i$ и разбиение $480/160/160$.

$$
X_0=(\eta_{\mathrm{ст}}(q_0),q_0,0,\dot q_0),\qquad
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

[Каналы и единицы](tudor-sim/) · [Генератор](../group4/simulation/generate.py)
