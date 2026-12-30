import numpy as np
import mujoco
from rv2sq import XML

def replay(q, dq, dt, params=None):
    model = mujoco.MjModel.from_xml_path(str(XML))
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
    model.opt.disableflags |= (int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
                               | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT))
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    d = mujoco.MjData(model)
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
        mujoco.mj_step(model, d)
        np.clip(d.qpos, qlo, qhi, out=d.qpos)
        np.clip(d.qvel, vlo, vhi, out=d.qvel)
        y[j] = d.qpos
        # В генераторе BIRDy регулятор получает разностную оценку скорости.
        vm = (y[j] - y[j-1]) / dt
    if not np.isfinite(y).all() or any(w.number for w in d.warning):
        raise RuntimeError("При интегрировании возникло предупреждение MuJoCo")
    return y

def nominal(armature=False):
    m=mujoco.MjModel.from_xml_path(str(XML))
    pd=np.r_[m.numeric("Kp").data,m.numeric("Kd").data]
    return np.r_[pd,m.dof_armature] if armature else pd

def simulate(record, params):
    dt=record["t_ctrl"][1]-record["t_ctrl"][0]
    return replay(record["q_ref"],record["dq_ref"],dt,params)[record["sample_idx"]]

def score(train,truth,initial,estimate,**extra):
    return dict(truth=truth, initial=initial,estimate=estimate,
                q_before=simulate(train,initial),q_after=simulate(train,estimate),**extra)
