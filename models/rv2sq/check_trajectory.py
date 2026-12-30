"""Проверка модели на CPU по полной траектории RV2SQ из BIRDy, без подгонки."""
from pathlib import Path
import argparse

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent


def replay(q, dq, dt, params=None):
    model = mj.MjModel.from_xml_path(str(HERE / "rv2sq.xml"))
    if not np.isclose(model.opt.timestep, dt, rtol=1e-10, atol=1e-14):
        raise ValueError("Шаг управления отличается от шага модели")
    kp, kd, kt = (model.numeric(k).data for k in ("Kp", "Kd", "Ktau"))
    if params is not None:
        kp, kd = params[:6], params[6:12]
        if len(params) == 18:
            model.dof_armature[:] = params[12:]
    slope = model.numeric("friction_slope").data[0]
    fv, fc = model.dof_damping.copy(), model.dof_frictionloss.copy()
    # На каждом шаге удерживаются постоянными момент привода и момент трения.
    model.dof_frictionloss[:] = 0
    model.dof_damping[:] = 0
    model.jnt_limited[:] = False
    model.opt.disableflags |= (int(mj.mjtDisableBit.mjDSBL_ACTUATION)
                               | int(mj.mjtDisableBit.mjDSBL_CONSTRAINT))
    model.opt.integrator = mj.mjtIntegrator.mjINT_RK4
    d = mj.MjData(model)
    qlo, qhi = model.jnt_range.T
    vlo, vhi = model.actuator_ctrlrange[6:].T
    tlo, thi = model.jnt_actfrcrange.T
    y = np.empty_like(q)
    d.qpos[:] = y[0] = q[0]
    d.qvel[:] = vm = dq[0]
    targets = np.clip(q, qlo, qhi)
    speeds = np.clip(dq, vlo, vhi)
    for j in range(1, len(q)):
        tau = kt * (kp * (targets[j] - y[j-1]) + kd * (speeds[j] - vm))
        friction = fv * d.qvel + fc * np.tanh(slope * d.qvel)
        d.qfrc_applied[:] = np.clip(tau, tlo, thi) - friction
        mj.mj_step(model, d)
        np.clip(d.qpos, qlo, qhi, out=d.qpos)
        np.clip(d.qvel, vlo, vhi, out=d.qvel)
        y[j] = d.qpos
        # В генераторе BIRDy регулятор получает разностную оценку скорости.
        vm = (y[j] - y[j-1]) / dt
    if not np.isfinite(y).all() or any(w.number for w in d.warning):
        raise RuntimeError("При интегрировании возникло предупреждение MuJoCo")
    return y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=HERE.parents[1] / "data" / "rv2sq_standard.npz")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as x:
        times = x["t_ctrl"]
        dt = (times[-1] - times[0]) / (len(times) - 1)
        np.testing.assert_allclose(np.diff(times), dt, atol=1e-13)
        qsim = replay(x["q_ref"], x["dq_ref"], dt)[x["sample_idx"]]
        measured = x["q"]
    rmse = np.sqrt(np.mean((measured - qsim[None, :, :])**2))
    print(f"Шагов {len(times)-1}, записей {len(measured)}, отсчётов в каждой {len(qsim)}")
    print(f"RMSE углов по всем записям и суставам = {rmse:.8g} рад")
