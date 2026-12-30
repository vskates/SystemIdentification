# MERIt · TUDOR

[Данные](../) · [Архив](https://intern.rst.etit.tu-dortmund.de/Typo3/MERIt.zip) · [Схема манипулятора](https://rst.etit.tu-dortmund.de/storages/rst-etit/r/Media_Forschung/Robotik/Leichtbau/Downloads/MERIt_Documentation.pdf#page=3) · [Подготовка](../../data/merit_inputs.py)

`./fetch-data merit` → [TUD01/](TUD01/) и `MERIt_TUD01_200g_offline.npz`

$$
m\in\{0,100,200,300,400\}\ \text{г},\qquad T=80\ \text{с},\qquad \Delta t=0{,}01\ \text{с}.
$$

Файлы MAT содержат пять нагрузок. В NPZ собраны десять записей для $m=200$ г.

| Поля NPZ | Обозначение | Размер каждого массива | Единицы |
|---|---|---|---|
| `q_ref`, `q` | $q^*,q$ | $10\times8000\times3$ | рад |
| `dq`, `ddq_noisy` | $\dot q,\ddot q$ | $10\times8000\times3$ | рад/с, рад/с² |
| `current_A` | $I$ | $10\times8000\times3$ | А |
| `strain_um_per_m` | $s_{21},s_{22},s_{31},s_{32}$ | $10\times8000\times4$ | мкм/м |
| `rep_id`, `split` | Номер записи, выборка | $10$ | — |

Для суставов 2 и 3 выбираются каналы `[..., 1:3]`. Моменты вычисляются по токам.

$$
u=\begin{pmatrix}230\cdot0{,}0448\,I_2\\246\cdot0{,}0129\,I_3\end{pmatrix},\qquad
y=(q_2,q_3,\dot q_2,\dot q_3,s_{21},s_{22},s_{31},s_{32})^\top.
$$
