"""Composable action, friction, and MuJoCo plant-changer model components."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from jax import Array
from mujoco import mjx

from sysidmjx.distributions import Distribution
from sysidmjx.variables import GainBindings, Variable

ModelFactory = Callable[[Array], tuple[Callable, dict[str, Any]]]
FrictionFactory = Callable[[Array], tuple[Callable, dict[str, Any]]]
ChangerFactory = Callable[[Array], tuple[Callable, dict[str, Any]]]
InitSpec = Distribution | float | Sequence[float]


@dataclass(frozen=True)
class ResolvedJointLayout:
    qpos_ids: tuple[int, ...]
    dof_ids: tuple[int, ...]
    actuator_ids: tuple[int, ...]


def resolve_joint_layout(model: mujoco.MjModel, layout: Any) -> ResolvedJointLayout:
    def ids(kind, names, field):
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{field} requires unique names")
        result = []
        for name in names:
            index = mujoco.mj_name2id(model, kind, name)
            if index < 0:
                raise ValueError(f"Unknown {field} entry {name!r}")
            result.append(index)
        return result

    joints = ids(mujoco.mjtObj.mjOBJ_JOINT, layout.observed_joints, "observed_joints")
    for j in joints:
        if int(model.jnt_type[j]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            raise ValueError(f"Expected hinge or slide for {model.joint(j).name}")
    return ResolvedJointLayout(
        tuple(int(model.jnt_qposadr[j]) for j in joints),
        tuple(int(model.jnt_dofadr[j]) for j in joints),
        tuple(ids(mujoco.mjtObj.mjOBJ_ACTUATOR, layout.actuator_names, "actuator_names")),
    )


class ModelState(NamedTuple):
    qpos_hist: Array
    qvel_hist: Array
    qact_hist: Array
    time_index: Array
    control: dict[str, Array]


def _sample_init(
    spec: InitSpec,
    seed: Array,
    *,
    shape: tuple[int, ...] = (),
) -> Array:
    """Sample initial parameter values from a scalar, sequence, Uniform, or Normal spec."""
    min_val = getattr(spec, "min", None)
    max_val = getattr(spec, "max", None)
    mean_val = getattr(spec, "mean", None)
    std_val = getattr(spec, "std", None)

    if min_val is not None and max_val is not None:
        return jax.random.uniform(seed, minval=float(min_val), maxval=float(max_val), shape=shape)
    if mean_val is not None and std_val is not None:
        return jax.random.normal(seed, shape=shape) * float(std_val) + float(mean_val)
    if isinstance(spec, (int, float)):
        return jnp.full(shape, float(spec)) if shape else jnp.asarray(float(spec))
    if isinstance(spec, Sequence):
        values = jnp.asarray(spec, dtype=float)
        return jnp.broadcast_to(values, shape) if shape else values
    raise ValueError("Unsupported init spec. Use scalar, sequence, Uniform(min,max), or Normal(mean,std).")


def init_mlp_params(layer_sizes: list[int], key: Array) -> list[dict[str, Array]]:
    """Xavier-initialised weights for a fully-connected ReLU MLP."""
    keys = jax.random.split(key, len(layer_sizes) - 1)
    params: list[dict[str, Array]] = []
    for k, (in_f, out_f) in zip(keys, zip(layer_sizes[:-1], layer_sizes[1:])):
        w = jax.random.normal(k, (in_f, out_f)) * jnp.sqrt(1.0 / in_f)
        b = jnp.zeros(out_f)
        params.append({"w": w, "b": b})
    return params


def mlp_forward(params: list[dict[str, Array]], x: Array) -> Array:
    """Forward pass supporting 1-D (returns ``(out_dim,)``) or batched ``(B, in_dim)`` inputs."""
    was_1d = x.ndim == 1
    x = jnp.atleast_2d(x)
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
    x = x @ params[-1]["w"] + params[-1]["b"]
    return x[0] if was_1d else x


# -----------------------------------------------------------------------------
# Action models
# -----------------------------------------------------------------------------


def get_model_action_passthrough() -> ModelFactory:
    """Apply logged ``qact`` directly as actuator torque/force."""

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        del seed

        @jax.jit
        def model(params: dict[str, Any], data: mjx.Data, state: ModelState) -> ModelState:
            del params, data
            return state

        return model, {}

    return factory


def _actuator_addresses(
    model: mujoco.MjModel,
    layout: ResolvedJointLayout | None,
) -> tuple[Array, Array, Array]:
    actuator_ids = tuple(range(model.nu)) if layout is None else tuple(layout.actuator_ids)
    joint_ids = [int(model.actuator_trnid[aid, 0]) for aid in actuator_ids]
    q_addrs = jnp.asarray([int(model.jnt_qposadr[jid]) for jid in joint_ids], dtype=jnp.int32)
    v_addrs = jnp.asarray([int(model.jnt_dofadr[jid]) for jid in joint_ids], dtype=jnp.int32)
    act_ids = jnp.asarray(actuator_ids, dtype=jnp.int32)
    return act_ids, q_addrs, v_addrs


def get_model_pd_control(
    target_qpos_field: str = "target_qpos",
    target_qvel_field: str = "target_qvel",
    kp_field: str = "kp",
    kd_field: str = "kd",
    tau_ff_field: str = "tau_ff",
    *,
    model: mujoco.MjModel | None = None,
    layout: ResolvedJointLayout | None = None,
) -> ModelFactory:
    """Dataset-driven PD torque from logged targets and gains (supports 1-DoF, N-DoF, and floating-base)."""
    addrs = _actuator_addresses(model, layout) if model is not None else None
    lower = jnp.asarray(model.actuator_ctrlrange[:, 0]) if model is not None else None
    upper = jnp.asarray(model.actuator_ctrlrange[:, 1]) if model is not None else None
    limited = jnp.asarray(model.actuator_ctrllimited, dtype=bool) if model is not None else None

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        del seed

        @jax.jit
        def fn(params: dict[str, Any], data: mjx.Data, state: ModelState) -> ModelState:
            del params
            c = state.control
            target_qpos = c[target_qpos_field]
            target_qvel = c[target_qvel_field]
            kp = c[kp_field]
            kd = c[kd_field]
            tau_ff = c.get(tau_ff_field, 0.0)
            if addrs is not None:
                act_ids, q_addrs, v_addrs = addrs
                tau_pd = (
                    kp * (target_qpos - data.qpos[q_addrs])
                    + kd * (target_qvel - data.qvel[v_addrs])
                    + tau_ff
                )
                u = jnp.zeros_like(data.ctrl).at[act_ids].set(tau_pd)
                u = jnp.where(limited, jnp.clip(u, lower, upper), u)
            else:
                u = kp * (target_qpos - data.qpos) + kd * (target_qvel - data.qvel) + tau_ff
            return state._replace(qact_hist=state.qact_hist.at[-1].set(u))

        return fn, {}

    return factory


def get_model_joint_pd(
    model: mujoco.MjModel,
    layout: ResolvedJointLayout | None,
    *,
    gains: dict[str, Any],
    width_pd_actuators: dict[str, tuple[str, float]] | None = None,
    gravity_scale: float | Variable | None = None,
    absolute_gravity_scale: bool = False,
    delay_steps: int | Variable | None = None,
    command_table: dict[str, Array] | None = None,
    max_command_delay_steps: int = 0,
    log_space: bool = False,
) -> ModelFactory:
    """General 1-DoF / N-DoF PD controller with fixed or shared ``Variable`` gains.

    Each actuator's transmitted joint must be declared in ``gains`` as ``(kp, kd)`` or a
    paired ``Variable``. Optional ``width_pd_actuators`` maps
    ``{joint_name: (follower_joint_name, force_limit)}`` for opposing-jaw grippers.
    """
    actuator_ids = tuple(range(model.nu)) if layout is None else tuple(layout.actuator_ids)
    joint_ids = [int(model.actuator_trnid[aid, 0]) for aid in actuator_ids]
    joint_names = [model.joint(jid).name for jid in joint_ids]
    q_addrs = jnp.asarray([int(model.jnt_qposadr[jid]) for jid in joint_ids], dtype=jnp.int32)
    v_addrs = jnp.asarray([int(model.jnt_dofadr[jid]) for jid in joint_ids], dtype=jnp.int32)
    act_ids = jnp.asarray(actuator_ids, dtype=jnp.int32)

    lower, upper = jnp.asarray(model.actuator_ctrlrange).T
    limited = jnp.asarray(model.actuator_ctrllimited, dtype=bool)

    bindings = GainBindings(gains)
    expected = set(joint_names)
    if set(gains) != expected:
        raise ValueError(
            f"Joint PD gains must match controlled joints: missing {sorted(expected - gains.keys())}, "
            f"unexpected {sorted(gains.keys() - expected)}"
        )

    width_specs: list[tuple[int, int, int, int, int, float]] = []
    for joint_name, (follower_name, force_limit) in (width_pd_actuators or {}).items():
        if joint_name not in joint_names:
            raise ValueError(f"width_pd_actuators entry {joint_name!r} is not a controlled joint")
        if not np.isfinite(force_limit) or force_limit <= 0:
            raise ValueError("Width PD force limit must be finite and positive")
        ch = joint_names.index(joint_name)
        primary = model.joint(joint_name)
        follower = model.joint(follower_name)
        width_specs.append((
            ch,
            int(primary.qposadr[0]),
            int(primary.dofadr[0]),
            int(follower.qposadr[0]),
            int(follower.dofadr[0]),
            float(force_limit),
        ))

    def factory(seed: Array):
        del seed

        def controller(params: dict[str, Any], data: mjx.Data, state: ModelState) -> ModelState:
            c = state.control
            if delay_steps is not None:
                lag = params["delay_steps"] if isinstance(delay_steps, Variable) else delay_steps
                index = c["command_index"][0].astype(jnp.int32) - lag
                c = {**c, **{key: table[index] for key, table in command_table.items()}}
            elif max_command_delay_steps:
                lag = params["delay_steps"].astype(jnp.int32)
                c = {
                    key: (
                        value
                        if key == "gravity_nm"
                        else value.reshape(max_command_delay_steps + 1, -1)[lag]
                    )
                    for key, value in c.items()
                }

            var_values = (
                {k: jnp.exp(v) for k, v in params.get("variables", {}).items()}
                if log_space
                else params.get("variables", {})
            )
            pairs = [bindings.resolve(name, var_values) for name in joint_names]
            kp, kd = jnp.asarray(pairs).T

            target_qpos = c["target_qpos"]
            target_qvel = c.get("target_qvel", jnp.zeros_like(target_qpos))
            tau_ff = c.get("tau_ff", jnp.zeros_like(target_qpos))
            tau = (
                kp * (target_qpos - data.qpos[q_addrs])
                + kd * (target_qvel - data.qvel[v_addrs])
                + tau_ff
            )

            if gravity_scale is not None:
                scale = params["gravity_scale"] if isinstance(gravity_scale, Variable) else gravity_scale
                if absolute_gravity_scale:
                    scale = jnp.abs(scale)
                tau = tau + scale * c["gravity_nm"]

            for ch, pq, pv, fq, fv, force_limit in width_specs:
                width = data.qpos[pq] - data.qpos[fq]
                width_rate = data.qvel[pv] - data.qvel[fv]
                target_rate = c["target_width_rate"][ch] if "target_width_rate" in c else 0.0
                force = kp[ch] * (2.0 * target_qpos[ch] - width) + kd[ch] * (target_rate - width_rate)
                tau = tau.at[ch].set(jnp.clip(force, -force_limit, force_limit))

            u = jnp.zeros_like(data.ctrl).at[act_ids].set(tau)
            u = jnp.where(limited, jnp.clip(u, lower, upper), u)
            return state._replace(qact_hist=state.qact_hist.at[-1].set(u))

        init_params: dict[str, Any] = {
            "variables": {
                key: jnp.asarray(np.log(v) if log_space else v)
                for key, v in bindings.initial.items()
            }
        }
        if isinstance(gravity_scale, Variable):
            init_params["gravity_scale"] = jnp.asarray(gravity_scale.initial)
        if isinstance(delay_steps, Variable):
            init_params["delay_steps"] = jnp.asarray(delay_steps.initial, dtype=jnp.int32)
        elif max_command_delay_steps:
            init_params["delay_steps"] = jnp.asarray(0, dtype=jnp.int32)
        return controller, init_params

    return factory


def get_model_nn(
    hidden_dims: list[int],
    history_len: int,
    torque_dim: int = 1,
    state_dim: int | None = None,
) -> ModelFactory:
    """Pure neural-network actuator mapping ``(qpos, qvel, qact)`` history to torque."""
    s_dim = torque_dim if state_dim is None else state_dim
    dims = [(2 * s_dim + torque_dim) * history_len, *hidden_dims, torque_dim]

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        init_params = {"mlp": init_mlp_params(dims, seed)}

        @jax.jit
        def model(params: dict[str, Any], data: mjx.Data, state: ModelState) -> ModelState:
            del data
            nn_in = jnp.concatenate([
                jnp.ravel(state.qpos_hist[-history_len:]),
                jnp.ravel(state.qvel_hist[-history_len:]),
                jnp.ravel(state.qact_hist[-history_len:]),
            ])
            qact = mlp_forward(params["mlp"], nn_in)
            return state._replace(qact_hist=state.qact_hist.at[-1].set(qact))

        return model, init_params

    return factory


def get_model_pd_residual(
    hidden_dims: list[int],
    input_signals: tuple[str, ...] = ("tau_cmd", "qpos", "qvel"),
    history_len: int = 1,
    torque_dim: int = 1,
    *,
    odd_symmetric: bool = False,
    target_qpos_field: str = "target_qpos",
    target_qvel_field: str = "target_qvel",
    kp_field: str = "kp",
    kd_field: str = "kd",
    model: mujoco.MjModel | None = None,
    layout: ResolvedJointLayout | None = None,
) -> ModelFactory:
    """Dataset-driven PD torque plus zero-initialized learned MLP residual.

    Supports 1-DoF, N-DoF, and floating-base models. Set ``odd_symmetric=True`` to
    enforce antisymmetry ``g(x) = f(x) - f(-x)``.
    """
    addrs = _actuator_addresses(model, layout) if model is not None else None
    lower = jnp.asarray(model.actuator_ctrlrange[:, 0]) if model is not None else None
    upper = jnp.asarray(model.actuator_ctrlrange[:, 1]) if model is not None else None
    limited = jnp.asarray(model.actuator_ctrllimited, dtype=bool) if model is not None else None
    eff_torque_dim = int(len(addrs[0])) if addrs is not None else torque_dim
    dims = [len(input_signals) * history_len * eff_torque_dim, *hidden_dims, eff_torque_dim]

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        mlp_params = init_mlp_params(dims, seed)
        mlp_params[-1] = {
            "w": jnp.zeros_like(mlp_params[-1]["w"]),
            "b": jnp.zeros_like(mlp_params[-1]["b"]),
        }
        init_params = {"mlp": mlp_params}

        @jax.jit
        def fn(params: dict[str, Any], data: mjx.Data, state: ModelState) -> ModelState:
            target_qpos = state.control[target_qpos_field]
            target_qvel = state.control[target_qvel_field]
            kp = state.control[kp_field]
            kd = state.control[kd_field]
            if addrs is not None:
                act_ids, q_addrs, v_addrs = addrs
                q_cur = data.qpos[q_addrs]
                v_cur = data.qvel[v_addrs]
                q_hist = state.qpos_hist[-history_len:, q_addrs]
                v_hist = state.qvel_hist[-history_len:, v_addrs]
            else:
                q_cur = data.qpos
                v_cur = data.qvel
                q_hist = state.qpos_hist[-history_len:]
                v_hist = state.qvel_hist[-history_len:]

            tau_pd = kp * (target_qpos - q_cur) + kd * (target_qvel - v_cur)
            tau_pd_hist = kp * (target_qpos - q_hist) + kd * (target_qvel - v_hist)

            features = []
            for signal in input_signals:
                if signal in ("tau_cmd", "tau_pd"):
                    features.append(tau_pd_hist)
                elif signal == "logged_tau_cmd":
                    features.append(jnp.broadcast_to(state.control["tau_cmd"], tau_pd_hist.shape))
                elif signal == "qpos":
                    features.append(q_hist)
                elif signal == "qvel":
                    features.append(v_hist)
                elif signal == "target_qpos":
                    features.append(jnp.broadcast_to(target_qpos, tau_pd_hist.shape))
                elif signal == "target_qvel":
                    features.append(jnp.broadcast_to(target_qvel, tau_pd_hist.shape))
                else:
                    features.append(jnp.broadcast_to(state.control[signal], tau_pd_hist.shape))

            nn_in = jnp.concatenate([jnp.ravel(feature) for feature in features])
            if odd_symmetric:
                delta_tau = mlp_forward(params["mlp"], nn_in) - mlp_forward(params["mlp"], -nn_in)
            else:
                delta_tau = mlp_forward(params["mlp"], nn_in)
            tau = tau_pd + delta_tau
            if addrs is not None:
                u = jnp.zeros_like(data.ctrl).at[act_ids].set(tau)
                u = jnp.where(limited, jnp.clip(u, lower, upper), u)
            else:
                u = tau
            return state._replace(qact_hist=state.qact_hist.at[-1].set(u))

        return fn, init_params

    return factory


# -----------------------------------------------------------------------------
# Friction models
# -----------------------------------------------------------------------------


def make_friction_karnopp_stribeck(
    coulomb_init: InitSpec,
    static_init: InitSpec,
    stribeck_vel_init: InitSpec,
    *,
    smooth: bool = False,
    smooth_gain: float = 10.0,
    model: mujoco.MjModel | None = None,
    layout: ResolvedJointLayout | None = None,
) -> FrictionFactory:
    """Karnopp-Stribeck friction opposing actuated joint velocity (1-DoF, N-DoF, or floating-base)."""
    addrs = _actuator_addresses(model, layout) if model is not None else None

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        keys = jax.random.split(seed, 3)
        init_params = {
            "frictionCoulomb": _sample_init(coulomb_init, keys[0], shape=(1,)),
            "frictionStatic": _sample_init(static_init, keys[1], shape=(1,)),
            "frictionStribeckVel": _sample_init(stribeck_vel_init, keys[2], shape=(1,)),
        }

        @jax.jit
        def friction(params: dict[str, Any], data: mjx.Data, tau: Array, state: ModelState) -> Array:
            del state
            v = data.qvel[addrs[2]] if addrs is not None else data.qvel
            fc = jnp.abs(params["frictionCoulomb"])
            fs = jnp.abs(params["frictionStatic"])
            vs = jnp.maximum(jnp.abs(params["frictionStribeckVel"]), 1e-6)
            stribeck = fc + (fs - fc) * jnp.exp(-jnp.abs(v) / vs)
            if smooth:
                fric = jnp.tanh(float(smooth_gain) * v) * stribeck
            else:
                fric = jnp.where(jnp.abs(v) < 1e-3, 0.0, jnp.sign(v) * stribeck)
            if addrs is not None:
                return jnp.zeros_like(tau).at[addrs[0]].set(fric)
            return fric

        return friction, init_params

    return factory


def make_friction_nn(dims: list[int]) -> FrictionFactory:
    """Learned neural friction term taking ``[qpos, tau, qvel, qfrc_bias]``."""
    if len(dims) < 2:
        raise ValueError("dims must have at least 2 elements [input_dim, output_dim]")

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        init_params = {"mlp": init_mlp_params(dims, seed)}

        @jax.jit
        def friction(params: dict[str, Any], data: mjx.Data, tau: Array, state: ModelState) -> Array:
            del state
            nn_in = jnp.concatenate([data.qpos, tau, data.qvel, data.qfrc_bias])
            return mlp_forward(params["mlp"], nn_in)

        return friction, init_params

    return factory


# -----------------------------------------------------------------------------
# MuJoCo plant changers (uniformly 1-DoF and multi-joint)
# -----------------------------------------------------------------------------


def _dof_changer(name: str, initial: InitSpec, dof_ids: tuple[int, ...] | None) -> ChangerFactory:
    field = f"dof_{name}"
    if dof_ids is None:
        def shared_factory(seed: Array):
            @jax.jit
            def change(params: dict[str, Any], model: mjx.Model) -> mjx.Model:
                values = jnp.broadcast_to(jnp.abs(params[name]), getattr(model, field).shape)
                return model.replace(**{field: values})

            return change, {name: _sample_init(initial, seed, shape=(1,))}

        return shared_factory

    if not dof_ids or len(set(dof_ids)) != len(dof_ids) or min(dof_ids) < 0:
        raise ValueError("dof_ids must contain distinct nonnegative indices")
    ids = jnp.asarray(dof_ids, dtype=jnp.int32)

    def indexed_factory(seed: Array):
        nominal = _sample_init(initial, seed, shape=(len(dof_ids),))
        value = jnp.where(nominal > 0, nominal, 1e-3)
        raw = value + jnp.log(-jnp.expm1(-value))  # inverse softplus

        def change(params: dict[str, Any], model: mjx.Model) -> mjx.Model:
            original = getattr(model, field)
            if max(dof_ids) >= original.shape[0]:
                raise ValueError(f"{field} has no DOF {max(dof_ids)}")
            return model.replace(**{field: original.at[ids].set(jax.nn.softplus(params[field]))})

        return change, {field: raw}

    return indexed_factory


def make_changer_armature(
    armature_init: InitSpec,
    dof_ids: tuple[int, ...] | None = None,
) -> ChangerFactory:
    return _dof_changer("armature", armature_init, dof_ids)


def make_changer_damping(
    damping_init: InitSpec,
    dof_ids: tuple[int, ...] | None = None,
) -> ChangerFactory:
    return _dof_changer("damping", damping_init, dof_ids)


def make_changer_frictionloss(
    frictionloss_init: InitSpec,
    dof_ids: tuple[int, ...] | None = None,
) -> ChangerFactory:
    return _dof_changer("frictionloss", frictionloss_init, dof_ids)


def _valid_solimp(values: Array) -> Array:
    return jnp.stack(
        (
            jnp.clip(jnp.abs(values[..., 0]), 1e-4, 0.9999),
            jnp.clip(jnp.abs(values[..., 1]), 1e-4, 0.9999),
            jnp.maximum(jnp.abs(values[..., 2]), 1e-9),
            jnp.clip(jnp.abs(values[..., 3]), 1e-4, 0.9999),
            jnp.maximum(jnp.abs(values[..., 4]), 1.0),
        ),
        axis=-1,
    )


def _valid_solreffriction(values: Array, min_timeconst: float) -> Array:
    values = jnp.abs(values)
    return jnp.stack(
        (
            jnp.maximum(values[..., 0], min_timeconst),
            jnp.maximum(values[..., 1], 1e-9),
        ),
        axis=-1,
    )


def make_changer_solreffriction(
    solreffriction_init: InitSpec,
    min_timeconst: float = 0.002,
    dof_ids: tuple[int, ...] | None = None,
    dof_id: int | None = None,
) -> ChangerFactory:
    ids = dof_ids if dof_ids is not None else ((dof_id,) if dof_id is not None else (0,))
    idx = jnp.asarray(ids, dtype=jnp.int32)

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        shape = (len(ids), 2) if len(ids) > 1 else (2,)
        init = {"solreffriction": _sample_init(solreffriction_init, seed, shape=shape)}

        @jax.jit
        def change_model(params: dict[str, Any], old_model: mjx.Model) -> mjx.Model:
            vals = _valid_solreffriction(jnp.atleast_2d(params["solreffriction"]), min_timeconst)
            return old_model.replace(dof_solref=old_model.dof_solref.at[idx].set(vals))

        return change_model, init

    return factory


def make_changer_solimpfriction(
    solimpfriction_init: InitSpec,
    dof_ids: tuple[int, ...] | None = None,
    dof_id: int | None = None,
) -> ChangerFactory:
    ids = dof_ids if dof_ids is not None else ((dof_id,) if dof_id is not None else (0,))
    idx = jnp.asarray(ids, dtype=jnp.int32)

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        shape = (len(ids), 5) if len(ids) > 1 else (5,)
        init = {"solimpfriction": _sample_init(solimpfriction_init, seed, shape=shape)}

        @jax.jit
        def change_model(params: dict[str, Any], old_model: mjx.Model) -> mjx.Model:
            vals = _valid_solimp(jnp.atleast_2d(params["solimpfriction"]))
            return old_model.replace(dof_solimp=old_model.dof_solimp.at[idx].set(vals))

        return change_model, init

    return factory


def make_changer_actuator_filter_timeconst(
    timeconst_init: InitSpec,
    actuator_ids: tuple[int, ...] | None = None,
    actuator_id: int | None = None,
) -> ChangerFactory:
    ids = actuator_ids if actuator_ids is not None else ((actuator_id,) if actuator_id is not None else (0,))
    idx = jnp.asarray(ids, dtype=jnp.int32)

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        init = {"actuator_filter_timeconst": _sample_init(timeconst_init, seed, shape=(len(ids),))}

        @jax.jit
        def change_model(params: dict[str, Any], old_model: mjx.Model) -> mjx.Model:
            tc = jnp.ravel(jnp.abs(params["actuator_filter_timeconst"]))
            return old_model.replace(actuator_dynprm=old_model.actuator_dynprm.at[idx, 0].set(tc))

        return change_model, init

    return factory


def make_changer_actuator_gain(
    gain_init: InitSpec,
    actuator_ids: tuple[int, ...] | None = None,
    actuator_id: int | None = None,
) -> ChangerFactory:
    ids = actuator_ids if actuator_ids is not None else ((actuator_id,) if actuator_id is not None else (0,))
    idx = jnp.asarray(ids, dtype=jnp.int32)

    def factory(seed: Array) -> tuple[Callable, dict[str, Any]]:
        init = {"actuator_gain": _sample_init(gain_init, seed, shape=(len(ids),))}

        @jax.jit
        def change_model(params: dict[str, Any], old_model: mjx.Model) -> mjx.Model:
            gain = jnp.ravel(jnp.abs(params["actuator_gain"]))
            return old_model.replace(actuator_gainprm=old_model.actuator_gainprm.at[idx, 0].set(gain))

        return change_model, init

    return factory


# -----------------------------------------------------------------------------
# Composition
# -----------------------------------------------------------------------------


def compose_action_model(
    models: list[ModelFactory],
    frictions: list[FrictionFactory],
    changers: list[ChangerFactory],
    seed: Array,
    model_names: list[str] | None = None,
    friction_names: list[str] | None = None,
    changer_names: list[str] | None = None,
) -> tuple[Callable, Callable, dict[str, Any]]:
    """Compose action models, friction models, and MuJoCo plant changers."""
    n_keys = len(models) + len(frictions) + len(changers)
    keys = jax.random.split(seed, max(1, n_keys))

    model_makes, model_params = [], []
    for fac, k in zip(models, keys[: len(models)]):
        make_i, p_i = fac(k)
        model_makes.append(make_i)
        model_params.append(p_i)

    friction_makes, friction_params = [], []
    fric_start = len(models)
    for fac, k in zip(frictions, keys[fric_start : fric_start + len(frictions)]):
        make_i, p_i = fac(k)
        friction_makes.append(make_i)
        friction_params.append(p_i)

    changer_makes, changer_params = [], []
    chg_start = fric_start + len(frictions)
    for fac, k in zip(changers, keys[chg_start:]):
        make_i, p_i = fac(k)
        changer_makes.append(make_i)
        changer_params.append(p_i)

    model_names = model_names or [f"model_{i}" for i in range(len(models))]
    friction_names = friction_names or [f"fric_{i}" for i in range(len(frictions))]
    changer_names = changer_names or [f"chg_{i}" for i in range(len(changers))]

    init_params = {
        "models": dict(zip(model_names, model_params)),
        "frictions": dict(zip(friction_names, friction_params)),
        "changers": dict(zip(changer_names, changer_params)),
    }

    @jax.jit
    def make_action(params: dict[str, Any], data: mjx.Data, state: ModelState) -> Array:
        for name, make in zip(model_names, model_makes):
            state = make(params["models"][name], data, state)

        tau = state.qact_hist[-1]
        fric_total = jnp.zeros_like(tau)
        for name, make in zip(friction_names, friction_makes):
            fric_total = fric_total + make(params["frictions"][name], data, tau, state)
        return tau - fric_total

    @jax.jit
    def change_model(params: dict[str, Any], old_model: mjx.Model) -> mjx.Model:
        model = old_model
        for name, change in zip(changer_names, changer_makes):
            model = change(params["changers"][name], model)
        return model

    return make_action, change_model, init_params
