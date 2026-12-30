# TUDOR · порядок каналов в NPZ

[Данные](../) · [Генератор](../../group4/simulation/generate.py) · [Методы](../../group4/simulation/)

`./fetch-data tudor-sim` → `data/sim/`

$w_\ell$ — прогиб, $\psi_\ell$ — поворот сечения, $q_\ell$ — угол сустава.

$$
a=(w_2,\psi_2,w_3,\psi_3,q_2,q_3),\quad X=(a,\dot a),\quad
Q=(F_2,M_2,F_3,M_3,Q_{q,2},Q_{q,3}).
$$

В NPZ координаты сгруппированы по положению и скорости. Масштабы хранятся в `protocol.json`.

```python
import json, numpy as np
from pathlib import Path
D = Path('data/sim')
c = json.loads((D/'protocol.json').read_text())
a = np.load(D/'test.npz')
b = np.load(D/'reference.npz')
X_meas = a['x'] * c['SX']
u = a['u'] * c['p'][16:18]
X = b['x'] * c['SX']
Q = b['r'] * c['SR']
y = a['x'] @ np.array(c['H']).T
```

$y=(q_2,q_3,\dot q_2,\dot q_3,s_{21},s_{22},s_{31},s_{32})$. Деформации $s$ выражены в мкм/м.
