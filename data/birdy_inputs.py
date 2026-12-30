"""Данные для шести методов. Загрузка требует только NumPy.

from birdy_inputs import inputs
d = inputs("trajid", run=0)   # "didim", "simpler" или "test"

Для повторной выгрузки из архива Zenodo нужен также h5py.
python birdy_inputs.py /path/to/data_RV2SQ_sim_standardNoise.mat /path/to/trajectoryData_RV2SQ.mat

Индексы в Python начинаются с нуля. Сигналы q_ref, dq_ref даны на сетке
t_ctrl. Массив sample_idx связывает измерения с шагами управления.
q_ref[sample_idx] и dq_ref[sample_idx] воспроизводят Qd и Qpd.
В MATLAB для индексации нужно прибавить 1. Для DIDIM возвращается также
заданное ускорение ddq_ref, входящее в формат [Qpp; Qp; Q] BIRDy. t обозначает метки BIRDy,
t_ctrl[sample_idx] даёт фактические моменты отбора в цикле симуляции.
В нулевом отсчёте Taum инициализируется нулём. В маске tau_valid это
учтено. q в рад, dq в рад/с, tau в Н·м, r в м, t в с.
Ориентация R относится к шестой системе координат модели RV2SQ.
Это подготовка данных. Вызов симуляторов, подгонка параметров и перенос
контроллера в другой симулятор в этот модуль не входят.
"""
from pathlib import Path
import numpy as np

DATA = Path(__file__).with_name("rv2sq_standard.npz")
CREDIT = (
    "Q. Leboutet, J. Roux, A. Janot, J. R. Guadarrama Olvera, G. Cheng. "
    "BIRDy_Experiment_Data_MDPI, v1, 2021. https://doi.org/10.5281/zenodo.4728085 "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . "
    "RV2SQ simulated standardNoise subset. Repacked and time-aligned. "
    "Added flange orientation from modified DH forward kinematics, sample indices and torque mask."
)


def pose(q):
    """Прямая кинематика из параметров BIRDy RV2SQ.m, proximal DH."""
    q = np.asarray(q, dtype=float)
    if q.shape[-1] != 6:
        raise ValueError("Ожидается 6 суставов RV2SQ")
    h = np.pi / 2
    angles = q + np.array([0, -h, h, 0, 0, 0])
    R = np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3))
    r = np.zeros(q.shape[:-1] + (3,))
    for i, (alpha, a, d) in enumerate(((0, 0, .295), (-h, 0, 0), (0, .23, 0),
                                       (h, -.05, .27), (-h, 0, 0), (h, 0, .07))):
        ca, sa = np.cos(alpha), np.sin(alpha)
        r += R @ np.array([a, -sa*d, ca*d])
        c, s = np.cos(angles[..., i]), np.sin(angles[..., i])
        A = np.empty_like(R)
        A[..., 0, 0], A[..., 0, 1], A[..., 0, 2] = c, -s, 0
        A[..., 1, 0], A[..., 1, 1], A[..., 1, 2] = ca*s, ca*c, -sa
        A[..., 2, 0], A[..., 2, 1], A[..., 2, 2] = sa*s, sa*c, ca
        R = R @ A
    return r, R


def inputs(method, run=0, path=DATA):
    """Выдать одну запись. Для адаптированных TrajID и SIMPLER сохранён вход ПД-регулятора BIRDy."""
    fields = {
        "trajid": ("q", "dq"),
        "didim": ("q", "tau"),
        "simpler": ("r", "R"),
        **{m: ("q", "dq", "tau") for m in ("nnodes", "nnap", "phyann")},
        "test": ("q", "dq", "tau", "r", "R"),
    }
    if method not in fields:
        raise ValueError(f"Выберите один из {tuple(fields)}")
    with np.load(path, allow_pickle=False) as data:
        if not isinstance(run, (int, np.integer)) or not 0 <= run < int(data["n_runs"]):
            raise IndexError("Номер прогона вне диапазона")
        result = {k: data[k] for k in ("t", "t_ctrl", "sample_idx", "q_ref", "dq_ref")}
        result.update({k: data[k][run] for k in fields[method]})
        if method == "didim":
            result["ddq_ref"] = data["ddq_ref"]
        if "tau" in result:
            result["tau_valid"] = data["tau_valid"]
        # В исходной симуляции каждое начальное состояние совпадает с заданным.
        result["q0"] = result["q_ref"][0].copy()
        result["dq0"] = result["dq_ref"][0].copy()
        return result


def hybrid_records(path,ids):
    # Load the same fields and discard only Taum[0], the generator's placeholder.
    with np.load(path,allow_pickle=False) as d:
        valid=d['tau_valid']
        dt=np.diff(d['t'])
        if not (len(valid)==1401 and not valid[0] and valid[1:].all() and
                np.allclose(dt,1/140) and len(ids)>0):
            raise ValueError('Expected RV-2SQ standardNoise on the 140 Hz measurement grid')
        return tuple(d[name][ids][:,valid].copy() for name in ('q','dq','tau'))


def export(experiment, trajectory, path=DATA):
    import h5py
    with h5py.File(experiment, "r") as f, h5py.File(trajectory, "r") as g:
        e, ref = f["experimentData"], g["trajectoryData"]
        t, tc = e["time"][:].ravel(), ref["t"][:].ravel()
        idx = np.searchsorted(tc, t)
        qref, dqref, ddqref = ref["Q"][:], ref["Qp"][:], ref["Qpp"][:]
        q, dq, tau = e["Qm"][:], e["Qpm"][:], e["Taum"][:]
        assert q.shape == dq.shape == tau.shape == (52, 1401, 6)
        assert np.all(np.diff(idx) > 0) and idx[-1] == len(tc)-1
        for key, arr in (("Qd", qref), ("Qpd", dqref), ("Qppd", ddqref)):
            np.testing.assert_array_equal(e[key][:], np.broadcast_to(arr[idx], q.shape))
        assert np.all(q[:, 0] == qref[0]) and np.all(dq[:, 0] == dqref[0])
        assert np.all(tau[:, 0] == 0)
        r, R = pose(q)
        residual = np.max(np.abs(r - e["Xm"][:]))
        assert residual < 1e-12, residual
        assert np.max(np.abs(R.swapaxes(-1,-2) @ R - np.eye(3))) < 1e-12
        assert np.max(np.abs(np.linalg.det(R) - 1)) < 1e-12
        assert all(np.isfinite(v).all() for v in (q, dq, tau, qref, dqref))
        np.savez_compressed(path, t=t, t_ctrl=tc, sample_idx=idx, q_ref=qref, dq_ref=dqref, ddq_ref=ddqref,
                            q=q, dq=dq, tau=tau, r=e["Xm"][:], R=R, tau_valid=np.arange(len(t))>0,
                            n_runs=len(q), source=CREDIT)
        print(f"{len(q)} runs, {len(t)} samples, {len(tc)} control steps. Max |FK(q)-Xm| = {residual:.3g} m")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        export(*sys.argv[1:])
    elif len(sys.argv) != 1:
        raise SystemExit(__doc__)
    for name in ("trajid", "didim", "simpler", "test"):
        print(name, {k: v.shape for k, v in inputs(name).items()})
