"""Gradient-based Adam solver using JAX autodiff and Optax."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from sysidmjx.runner import params_log_entries, physical_parameters
from sysidmjx.variables import GainBindings


def _tree_l2_norm_array(tree: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0)
    sq_sum = sum(jnp.sum(jnp.square(x)) for x in leaves)
    return jnp.sqrt(sq_sum)


def _learning_rate(cfg: Any):
    lr0 = cfg.train.learning_rate
    lr_final = cfg.train.learning_rate_final
    if lr_final is None:
        return optax.constant_schedule(lr0)
    return optax.exponential_decay(
        init_value=lr0,
        transition_steps=cfg.train.max_iter,
        decay_rate=lr_final / lr0,
        end_value=lr_final,
    )


def fit_adam(
    *,
    cfg,
    loader,
    init_params,
    loss_for_batch,
    split_loss,
    train_eval,
    log_validation,
    run_dir: Path,
    logger,
    task_name: str,
    layout,
    change_model,
    mjx_model,
    device,
) -> tuple[Any, dict[str, Any]]:
    dataset = loader.full
    learning_rate = _learning_rate(cfg)
    if cfg.train.grad_clip_norm is not None:
        tx = optax.chain(
            optax.clip_by_global_norm(cfg.train.grad_clip_norm),
            optax.adam(learning_rate),
        )
    else:
        tx = optax.adam(learning_rate)
    params = init_params
    opt_state = tx.init(params)

    value_and_grad = jax.value_and_grad(loss_for_batch, argnums=0)

    @jax.jit
    def train_step(current_params, current_opt_state, batch: dict[str, Any]):
        loss_batch, grads = value_and_grad(current_params, batch)
        updates, next_opt_state = tx.update(grads, current_opt_state, current_params)
        next_params = optax.apply_updates(current_params, updates)
        return next_params, next_opt_state, loss_batch, _tree_l2_norm_array(grads)

    rng = jax.random.PRNGKey(cfg.train.seed)
    patience = cfg.train.early_stop_patience
    min_delta = cfg.train.early_stop_min_delta

    best_loss = float("inf")
    best_params = params
    no_improve = 0
    loss_hist: list[float] = []
    grad_norm_hist: list[float] = []
    last_logged_loss = float("nan")
    last_logged_grad_norm = float("nan")
    last_epoch = -1
    best_path = run_dir / "best_params.pkl"
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def save_params(path: Path, value: Any) -> None:
        with path.open("wb") as file:
            pickle.dump(jax.device_get(value), file)

    gain_bindings = None
    gain_log_space = False
    if cfg.experiment.models:
        model0_cfg = cfg.experiment.models[0].params
        if "gains" in model0_cfg and "variables" in init_params.get("models", {}).get("model_0", {}):
            gain_bindings = GainBindings(model0_cfg["gains"])
            gain_log_space = bool(model0_cfg.get("log_space", False))

    def _resolved_gain_values(current_params: dict[str, Any]) -> dict[str, float]:
        raw = current_params["models"]["model_0"]["variables"]
        return {
            key: float(np.exp(float(val)) if gain_log_space else float(val))
            for key, val in raw.items()
        }

    print(
        "Starting Adam optimization | "
        f"device={device.platform}/{device.device_kind} "
        f"task={task_name} samples={dataset['qpos_hist'].shape[0]} "
        f"max_iter={cfg.train.max_iter} batch_size={cfg.train.batch_size} "
        f"lr={cfg.train.learning_rate} log_every={cfg.logging.log_every} "
        f"checkpoint_every={cfg.logging.checkpoint_every}",
        flush=True,
    )

    for epoch in range(cfg.train.max_iter):
        last_epoch = epoch
        rng, batch_seed = jax.random.split(rng)
        batch = loader.sample_train_batch(batch_seed, cfg.train.batch_size)
        params, opt_state, loss_batch, grad_norm = train_step(params, opt_state, batch)

        final_robot_step = layout is not None and epoch == cfg.train.max_iter - 1
        should_log = epoch % cfg.logging.log_every == 0 or final_robot_step
        if should_log:
            loss, loss_qpos, loss_qvel = split_loss(params, train_eval)
            loss_val = float(loss)
            grad_norm_val = float(grad_norm)
            batch_loss_val = float(loss_batch)
            val_loss = log_validation(params, epoch)

            loss_hist.append(loss_val)
            grad_norm_hist.append(grad_norm_val)
            last_logged_loss = loss_val
            last_logged_grad_norm = grad_norm_val

            logger.add_scalar("train/loss", loss_val, epoch)
            logger.add_scalar("train/loss_qpos", float(loss_qpos), epoch)
            logger.add_scalar("train/loss_qvel", float(loss_qvel), epoch)
            logger.add_scalar("train/grad_norm", grad_norm_val, epoch)
            logger.add_scalar("train/batch_loss", batch_loss_val, epoch)
            logger.add_scalar("train/learning_rate", float(learning_rate(epoch)), epoch)
            for key_path, value in params_log_entries(params, prefix="params"):
                logger.add_scalar(key_path, value, epoch)
            if gain_bindings is not None:
                for key, value in _resolved_gain_values(params).items():
                    logger.add_scalar(f"gains/{key}", value, epoch)

            if layout is not None:
                values = physical_parameters(
                    change_model(params, mjx_model),
                    cfg.sim.layout.observed_joints,
                    layout.dof_ids,
                )
                for joint, fields in values.items():
                    for field, value in fields.items():
                        logger.add_scalar(f"physical/{joint}/{field}", value, epoch)

            improved = val_loss < (best_loss - min_delta)
            if improved:
                best_loss = val_loss
                best_params = params
                save_params(best_path, best_params)
                no_improve = 0
            else:
                no_improve += cfg.logging.log_every

            print(
                f"[epoch {epoch:06d}] loss={loss_val:.6f} best_val={best_loss:.6f} "
                f"val={val_loss:.6f} grad_norm={grad_norm_val:.6f} "
                f"batch={batch_loss_val:.6f} no_improve={no_improve}/{patience}",
                flush=True,
            )

        if epoch % cfg.logging.checkpoint_every == 0:
            save_params(checkpoints_dir / f"epoch_{epoch:06d}.pkl", params)
            print(f"[epoch {epoch:06d}] checkpoint saved", flush=True)

        if patience is not None and no_improve >= patience:
            print(
                f"Early stop at epoch={epoch}: no_improve={no_improve} "
                f"(patience={patience}, min_delta={min_delta}) best_val={best_loss:.6f}",
                flush=True,
            )
            break

    np.save(run_dir / "loss_history.npy", np.asarray(loss_hist, dtype=np.float64))
    np.save(run_dir / "grad_norm_history.npy", np.asarray(grad_norm_hist, dtype=np.float64))
    save_params(best_path, best_params)
    print(
        "Optimization done | "
        f"epochs_ran={last_epoch + 1} best_val={best_loss:.6f} "
        f"final_loss={last_logged_loss:.6f}",
        flush=True,
    )

    gain_result: dict[str, Any] = {}
    if gain_bindings is not None:
        resolved = _resolved_gain_values(best_params)
        gain_result["variables"] = resolved
        gain_result["joint_gains"] = {
            joint: {
                "kp": float(gain_bindings.resolve(joint, resolved)[0]),
                "kd": float(gain_bindings.resolve(joint, resolved)[1]),
            }
            for joint in gain_bindings.joints
        }

    return best_params, {
        "optimizer": "Adam",
        "last_epoch": last_epoch,
        "epochs_ran": last_epoch + 1,
        "best_loss": best_loss if loss_hist else None,
        "final_loss": last_logged_loss if loss_hist else None,
        "final_grad_norm": last_logged_grad_norm if grad_norm_hist else None,
        **gain_result,
    }
