"""Явный шаг модели BIRDy RV2SQ для MuJoCo MJX. Все величины в СИ."""
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

XML = Path(__file__).with_name("rv2sq.xml")


class Params(NamedTuple):
    kp: jax.Array
    kd: jax.Array
    ktau: jax.Array
    fv: jax.Array
    fc: jax.Array
    slope: jax.Array
    amax: jax.Array


def load(path=XML):
    """Вернуть модель MJX, шаблон данных и коэффициенты из MJCF."""
    model = mujoco.MjModel.from_xml_path(str(path))
    def numeric(name):
        return jnp.asarray(model.numeric(name).data.copy())
    p = Params(numeric("Kp"), numeric("Kd"), numeric("Ktau"),
               jnp.asarray(model.dof_damping.copy()), jnp.asarray(model.dof_frictionloss.copy()),
               numeric("friction_slope")[0], numeric("acceleration_clip")[0])
    # В BIRDy сила трения и момент фиксируются на весь шаг RK4.
    # Их передаём ровно один раз, через qfrc_applied. Пределы учитываем явно.
    model.dof_damping[:] = 0
    model.dof_frictionloss[:] = 0
    model.jnt_limited[:] = False
    model.opt.disableflags |= (int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
                               | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT))
    m = mjx.put_model(model)
    return m, mjx.make_data(m), p


def _clip(x, limits):
    return jnp.clip(x, limits[:, 0], limits[:, 1])


def pd(m, p, q_meas, dq_meas, q_ref, dq_ref):
    """Моменты привода с учётом ограничений на команды и суммарный момент."""
    e = _clip(q_ref, m.actuator_ctrlrange[:6]) - q_meas
    de = _clip(dq_ref, m.actuator_ctrlrange[6:]) - dq_meas
    return _clip(p.ktau * (p.kp * e + p.kd * de), m.jnt_actfrcrange)


def friction(p, dq):
    return p.fv * dq + p.fc * jnp.tanh(p.slope * dq)


def _acc(m, data, p, q, dq, force):
    d = data.replace(qpos=q, qvel=dq, qfrc_applied=force)
    return jnp.clip(mjx.forward(m, d).qacc, -p.amax, p.amax)


def acceleration(m, data, p, q, dq, tau):
    """Прямая динамика по приложенному суставному моменту."""
    return _acc(m, data, p, q, dq, tau - friction(p, dq))


def advance(m, data, p, q, dq, tau, method="rk4"):
    """Шаг с известным приложенным моментом. method фиксируется до JIT."""
    h = m.opt.timestep
    force = tau - friction(p, dq)
    if method == "rk1":
        q1 = q + h * dq
        v1 = dq + h * _acc(m, data, p, q, dq, force)
    elif method == "rk4":
        # На промежуточных стадиях RK4 меняются только положение и скорость.
        def stage(prev, scale):
            u, a = prev
            qi, vi = q + h * scale * u, dq + h * scale * a
            k = (vi, _acc(m, data, p, qi, vi, force))
            return k, k
        zero = jnp.zeros_like(q)
        _, (v, a) = jax.lax.scan(stage, (zero, zero), jnp.array([0., .5, .5, 1.], dtype=q.dtype))
        weights = jnp.array([1., 2., 2., 1.], dtype=q.dtype) / 6
        q1, v1 = q + h * (weights @ v), dq + h * (weights @ a)
    else:
        raise ValueError("method должен быть rk1 или rk4")
    return _clip(q1, m.jnt_range), _clip(v1, m.actuator_ctrlrange[6:])


def step(m, data, p, q, dq, q_ref, dq_ref, *, feedback=None, method="rk4"):
    """Вернуть q_next, dq_next, tau. Без feedback регулятор использует точное состояние."""
    qm, vm = (q, dq) if feedback is None else feedback
    tau = pd(m, p, qm, vm, q_ref, dq_ref)
    q1, v1 = advance(m, data, p, q, dq, tau, method)
    return q1, v1, tau


def tcp(m, data, q):
    """Положение и ориентация шестой системы координат RV2SQ."""
    d = mjx.kinematics(m, data.replace(qpos=q))
    return d.xpos[6], d.xmat[6]


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    model, data, params = load()
    q0 = jnp.array([0., 0., jnp.pi / 4, 0., 0., 0.])
    v0 = jnp.zeros_like(q0)
    target = q0.at[0].add(0.001)
    run = jax.jit(step, static_argnames=("method",))
    q1, v1, tau = run(model, data, params, q0, v0, target, v0, method="rk4")
    print("q_next =", q1, "dq_next =", v1, "tau =", tau, "device =", q1.device)
