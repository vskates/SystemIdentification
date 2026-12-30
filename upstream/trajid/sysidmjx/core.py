from typing import Callable, Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
import numpy as np
from jax import Array

from sysidmjx.models import ModelState


def _model_qpos_scale(model, observed_qpos_ids):
    """Read optional per-coordinate loss scales from the MJCF custom numeric."""
    index = mjx.name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, "loss_qpos_scale")
    if index < 0:
        return 1.0
    start = model.numeric_adr[index]
    end = model.numeric_adr[index + 1] if index + 1 < model.nnumeric else len(model.numeric_data)
    scales = np.asarray(model.numeric_data[start:end])
    if scales.shape != (model.nq,):
        raise ValueError("MJCF loss_qpos_scale requires one value per qpos coordinate")
    return scales if observed_qpos_ids is None else scales[list(observed_qpos_ids)]


def batch_rollouts(function, *, coupled):
    """Batch independent windows with shared parameters."""
    if coupled and jax.default_backend() == "cpu":
        # A CPU vmap batches the dense MuJoCo solver and its conditional branches.
        # Keeping each small solve scalar is substantially faster on articulated models.
        @jax.jit
        def mapped(params, *windows):
            return jax.lax.map(lambda window: function(params, *window), windows)
        return mapped

    @jax.jit
    def vectorized(params, *windows):
        return jax.vmap(lambda *window: function(params, *window))(*windows)
    return vectorized


def make_rollout_chunk(mjx_model, change_model, make_action, substeps):
    """Advance a continuous rollout, retaining solver state and controller history."""
    @jax.jit
    def advance(params, carry, qact_ctrl, next_qact_ctrl, control, time_index):
        sim_model = change_model(params, mjx_model)

        def append_history(hist: Array, value: Array) -> Array:
            return jnp.concatenate([hist[1:], value[None, :]], axis=0)

        def body(
            carry: Tuple[mjx.Data, Array, Array, Array],
            inputs: Tuple[Array, Array, Dict[str, Array], Array],
        ):
            carry_data, carry_qpos_hist, carry_qvel_hist, carry_qact_hist = carry
            qact_t, next_qact_t, control_t, t_idx = inputs
            # ``qact_t`` has shape (nu,). Guard against 0-D edge-cases.
            if qact_t.ndim == 0:
                qact_t = qact_t[None]
            if next_qact_t.ndim == 0:
                next_qact_t = next_qact_t[None]

            state = ModelState(
                qpos_hist=carry_qpos_hist,
                qvel_hist=carry_qvel_hist,
                qact_hist=carry_qact_hist,
                time_index=t_idx,
                control=control_t,
            )

            def physics_step(_, data):
                if getattr(make_action, "birdy", False):
                    return make_action(params, data, state, sim_model)
                u = make_action(params, data, state)
                return mjx.step(sim_model, data.replace(ctrl=u))

            d = (
                physics_step(0, carry_data)
                if substeps == 1
                else jax.lax.fori_loop(0, substeps, physics_step, carry_data)
            )
            next_carry = (
                d,
                append_history(carry_qpos_hist, d.qpos),
                append_history(carry_qvel_hist, d.qvel),
                append_history(carry_qact_hist, next_qact_t),
            )
            return next_carry, jnp.hstack([d.qpos, d.qvel])  # (nq+nv,)

        return jax.lax.scan(body, carry, (qact_ctrl, next_qact_ctrl, control, time_index))

    return advance


def generate_loss_train_functions(
    mjx_model: mjx.Model,
    mjx_data: mjx.Data,
    change_model: Callable[[Dict, mjx.Model], mjx.Model],
    make_action: Callable[[Dict, mjx.Data, ModelState], Array],
    w_qpos: float = 1.0,
    w_qvel: float = 0.0,
    qpos_scale: float | tuple[float, ...] | None = None,
    qvel_scale: float | tuple[float, ...] = 1.0,
    huber_delta: float | None = None,
    *,
    observed_qpos_ids: tuple[int, ...] | None = None,
    observed_dof_ids: tuple[int, ...] | None = None,
    substeps: int = 1,
) -> Tuple[Callable, Callable, Callable]:
    """Generate JIT-compiled loss, predictor, and loss-component helpers.

    The resulting functions do not impose static-argnums restrictions
    (``params`` can be a ``dict`` PyTree) and handle both ``qact_ctrl``
    shapes ``(T,)`` and ``(T, nu)``.
    """

    # --------------------------------------------------
    # 1.  Simulation helper (predict_next)
    # --------------------------------------------------
    nq, nu = mjx_model.nq, mjx_model.nu  # DOF counts

    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if qpos_scale is None:
        qpos_scale = _model_qpos_scale(mjx_model, observed_qpos_ids)
    for scale, ids, width in (
        (qpos_scale, observed_qpos_ids, nq),
        (qvel_scale, observed_dof_ids, mjx_model.nv),
    ):
        values = np.asarray(scale)
        size = width if ids is None else len(ids)
        if (
            values.shape not in ((), (size,))
            or not np.isfinite(values).all()
            or (values <= 0).any()
        ):
            raise ValueError(f"Expected a positive scalar or {size} positive loss scales")

    def _ensure_2d(vec: Array, width: int) -> Array:
        vec = jnp.asarray(vec)
        if vec.ndim == 1:
            vec = vec[:, None]
        if vec.ndim != 2 or vec.shape[1] != width:
            raise ValueError(f"Expected (time, {width}) array, got {vec.shape}")
        return vec

    @jax.jit
    def _pointwise_loss(error: Array) -> Array:
        if huber_delta is None:
            return jnp.square(error)
        delta = jnp.asarray(huber_delta, dtype=error.dtype)
        scaled = error / delta
        return jnp.square(delta) * (jnp.sqrt(1.0 + jnp.square(scaled)) - 1.0)

    advance = make_rollout_chunk(mjx_model, change_model, make_action, substeps)

    @jax.jit
    def predict_next(
        params: Dict,
        qpos_hist: Array,
        qvel_hist: Array,
        qact_hist: Array,
        qact_ctrl: Array,  # (T,) or (T, nu)
        control: Dict[str, Array],
        time_index: Array,  # (T,) source-state time indices
    ) -> Array:
        """Roll out a trajectory and return stacked ``qpos‖qvel`` history."""

        qact_ctrl = _ensure_2d(qact_ctrl, nu)
        qpos0 = qpos_hist[-1]
        qvel0 = qvel_hist[-1]
        next_qact_ctrl = jnp.concatenate([qact_ctrl[1:], qact_ctrl[-1:]], axis=0)

        data0 = mjx_data.replace(qpos=qpos0, qvel=qvel0)

        initial_carry = (data0, qpos_hist, qvel_hist, qact_hist)
        _, q_hist = advance(
            params, initial_carry, qact_ctrl, next_qact_ctrl, control, time_index,
        )
        return q_hist  # (T, nq+nv)

    # --------------------------------------------------
    # 2.  Losses
    # --------------------------------------------------
    @jax.jit
    def single_loss(
        params: Dict,
        qpos_hist: Array,
        qvel_hist: Array,
        qact_hist: Array,
        qact_ctrl: Array,
        control: Dict[str, Array],
        qpos_target: Array,  # (T, nq) or (T,)
        qvel_target: Array,  # (T, nv) or (T,)
        time_index: Array,
    ) -> Tuple[Array, Array]:
        traj = predict_next(
            params,
            qpos_hist,
            qvel_hist,
            qact_hist,
            qact_ctrl,
            control,
            time_index,
        )
        qpos_pred = traj[:, :nq]
        qvel_pred = traj[:, nq:]
        if observed_qpos_ids is not None:
            qpos_pred = qpos_pred[:, observed_qpos_ids]
        if observed_dof_ids is not None:
            qvel_pred = qvel_pred[:, observed_dof_ids]
        qpos_target = _ensure_2d(qpos_target, qpos_pred.shape[-1])
        qvel_target = _ensure_2d(qvel_target, qvel_pred.shape[-1])
        qpos_error = (qpos_pred - qpos_target) / jnp.asarray(qpos_scale, qpos_pred.dtype)
        qvel_error = (qvel_pred - qvel_target) / jnp.asarray(qvel_scale, qvel_pred.dtype)
        loss_qpos = jnp.mean(_pointwise_loss(qpos_error))
        loss_qvel = jnp.mean(_pointwise_loss(qvel_error))
        return loss_qpos, loss_qvel

    loss_batch = batch_rollouts(single_loss, coupled=mjx_model.nv > 1)

    @jax.jit
    def _loss_components(
        params,
        qpos_hist,
        qvel_hist,
        qact_hist,
        qact_ctrl,
        control,
        qpos_target,
        qvel_target,
        time_index,
    ):
        loss_qpos_b, loss_qvel_b = loss_batch(
            params,
            qpos_hist,
            qvel_hist,
            qact_hist,
            qact_ctrl,
            control,
            qpos_target,
            qvel_target,
            time_index,
        )
        loss_qpos = jnp.mean(loss_qpos_b)
        loss_qvel = jnp.mean(loss_qvel_b)
        total = w_qpos * loss_qpos + w_qvel * loss_qvel
        return total, loss_qpos, loss_qvel

    @jax.jit
    def total_loss(
        params,
        qpos_hist,
        qvel_hist,
        qact_hist,
        qact_ctrl,
        control,
        qpos_target,
        qvel_target,
        time_index,
    ):
        total, _, _ = _loss_components(
            params,
            qpos_hist,
            qvel_hist,
            qact_hist,
            qact_ctrl,
            control,
            qpos_target,
            qvel_target,
            time_index,
        )
        return total

    return total_loss, predict_next, _loss_components
