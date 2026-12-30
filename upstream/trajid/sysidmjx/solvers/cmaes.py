"""Derivative-free CMA-ES solver supporting GainBindings and arbitrary parameter PyTrees."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from sysidmjx.runner import evaluation_windows, params_log_entries
from sysidmjx.variables import GainBindings


def _has_gain_variables(cfg: Any, init_params: dict[str, Any]) -> bool:
    if not cfg.experiment.models:
        return False
    model0 = init_params.get("models", {}).get("model_0", {})
    return (
        isinstance(model0, dict)
        and "variables" in model0
        and "gains" in cfg.experiment.models[0].params
    )


def fit_cmaes(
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
    device,
    **_,
) -> tuple[Any, dict[str, Any]]:
    from cmaes import CMA

    if _has_gain_variables(cfg, init_params):
        return _fit_gain_variables_cmaes(
            CMA=CMA,
            cfg=cfg,
            loader=loader,
            init_params=init_params,
            loss_for_batch=loss_for_batch,
            split_loss=split_loss,
            train_eval=train_eval,
            log_validation=log_validation,
            run_dir=run_dir,
            logger=logger,
            device=device,
        )
    return _fit_pytree_cmaes(
        CMA=CMA,
        cfg=cfg,
        loader=loader,
        init_params=init_params,
        loss_for_batch=loss_for_batch,
        split_loss=split_loss,
        train_eval=train_eval,
        log_validation=log_validation,
        run_dir=run_dir,
        logger=logger,
        device=device,
    )


def _fit_pytree_cmaes(
    *,
    CMA,
    cfg,
    loader,
    init_params,
    loss_for_batch,
    split_loss,
    train_eval,
    log_validation,
    run_dir: Path,
    logger,
    device,
) -> tuple[Any, dict[str, Any]]:
    """Optimize arbitrary numeric parameter PyTrees (e.g. changers, friction, PD) with CMA-ES."""
    train = cfg.train
    flat0, unravel = ravel_pytree(init_params)
    coordinates = np.asarray(flat0, dtype=np.float64)
    if coordinates.size == 0:
        raise ValueError("CMA-ES requires at least one trainable parameter")

    search_bounds = None
    if train.param_bounds is not None:
        low, high = train.param_bounds
        search_bounds = np.tile(np.array([low, high], dtype=np.float64), (len(coordinates), 1))

    search = CMA(
        mean=coordinates,
        sigma=train.sigma,
        bounds=search_bounds,
        population_size=train.population_size,
        seed=train.seed,
    )
    batch = loader.sample_train_batch(jax.random.PRNGKey(train.seed), train.batch_size)

    @jax.jit
    def population_loss(vectors, windows):
        return jax.vmap(lambda vec: loss_for_batch(unravel(vec), windows))(vectors)

    best = init_params
    best_val = log_validation(best, 0)
    best_step = 0
    best_path = run_dir / "best_params.pkl"
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    def save(path: Path, params: Any) -> None:
        with path.open("wb") as stream:
            pickle.dump(jax.device_get(params), stream)

    save(best_path, best)
    for tag, value in params_log_entries(best):
        logger.add_scalar(tag, value, 0)
    logger.add_scalar("train/loss", float(loss_for_batch(best, batch)), 0)
    logger.flush()
    print(
        f"CMA-ES (PyTree, {len(coordinates)} params) on {device.device_kind}: "
        f"{train.population_size} candidates per generation",
        flush=True,
    )

    step = 0
    for step in range(1, train.max_iter + 1):
        candidates = np.stack([search.ask() for _ in range(search.population_size)])
        losses = np.asarray(population_loss(jnp.asarray(candidates), batch))
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite CMA-ES candidate loss in generation {step}")
        search.tell(list(zip(candidates, map(float, losses))))
        winner = int(np.argmin(losses))
        params = unravel(jnp.asarray(candidates[winner]))
        val = log_validation(params, step)
        for tag, value in params_log_entries(params):
            logger.add_scalar(tag, value, step)
        logger.add_scalar("train/loss", float(losses[winner]), step)
        logger.add_scalar("train/population_mean_loss", float(losses.mean()), step)
        if val < best_val - train.early_stop_min_delta:
            best, best_val, best_step = params, val, step
            save(best_path, best)
        logger.add_scalar("val/best_loss", best_val, step)
        if step % cfg.logging.checkpoint_every == 0:
            save(checkpoints / f"generation_{step:06}.pkl", best)
        if step % cfg.logging.log_every == 0:
            logger.flush()
            print(f"[generation {step}] best_val={best_val:.6g} val={val:.6g}", flush=True)
        if search.should_stop() or (
            train.early_stop_patience is not None and step - best_step >= train.early_stop_patience
        ):
            break

    return best, {
        "optimizer": "CMA-ES",
        "generations_ran": step,
        "best_generation": best_step,
        "best_loss": best_val,
        "train_loss": float(split_loss(best, train_eval)[0]),
    }


def _fit_gain_variables_cmaes(
    *,
    CMA,
    cfg,
    loader,
    init_params,
    loss_for_batch,
    split_loss,
    train_eval,
    log_validation,
    run_dir: Path,
    logger,
    device,
) -> tuple[Any, dict[str, Any]]:
    """Log-space CMA-ES for GainBindings PD controllers (+ optional gravity scale & command delay)."""
    extra_leaves = jax.tree_util.tree_leaves(
        {"changers": init_params.get("changers", {}), "frictions": init_params.get("frictions", {})}
    )
    if extra_leaves:
        raise ValueError(
            "CMAConfig with GainBindings PD variables cannot jointly optimize plant changers or "
            "friction models in log-gain mode. Use TrainConfig (Adam) for joint optimization, or "
            "fit PD gains and plant changers in separate stages."
        )
    train = cfg.train
    initial = init_params["models"]["model_0"]
    with_gravity = "gravity_scale" in initial
    with_delay = "delay_steps" in initial
    options = cfg.experiment.models[0].params
    bindings = GainBindings(options["gains"])
    keys = list(bindings.initial)
    tags = [f"gains/{key}" for key in keys]
    mean = np.array([bindings.initial[key] for key in keys], dtype=np.float64)
    bounds = np.array(
        [train.kp_bounds if bindings.roles[key] == "kp" else train.kd_bounds for key in keys],
        dtype=np.float64,
    ).reshape(-1, 2)
    for key, value, limits in zip(keys, mean, bounds):
        print(f"{key} = {value:g}, bounds {limits.tolist()}, joints {', '.join(bindings.users[key])}")
    n_gains = len(mean)
    extra_keys = [key for key in ("gravity_scale", "delay_steps") if key in initial]

    def log_parameters(params, step):
        controller = params["models"]["model_0"]
        gains = controller["variables"]
        parts = [gains[key] for key in keys] + [controller[key] for key in extra_keys]
        values = np.concatenate([np.atleast_1d(part) for part in parts]) if parts else np.array([])
        for tag, value in zip(tags, values, strict=True):
            logger.add_scalar(tag, value, step)
        if with_delay:
            for tag, value in params_log_entries(params):
                logger.add_scalar(tag, value, step)
        return values

    if n_gains and not np.all(
        (0 < bounds[:, 0])
        & (bounds[:, 0] <= mean)
        & (mean <= bounds[:, 1])
        & (bounds[:, 0] < bounds[:, 1])
    ):
        raise ValueError("Gain bounds must be positive and contain the initial gains")

    coordinates = np.log(mean) if n_gains else np.empty((0,), dtype=np.float64)
    search_bounds = np.log(bounds) if n_gains else np.empty((0, 2), dtype=np.float64)
    if with_gravity:
        tags.append("gains/gravity_scale")
        minimum = 0.0 if options.get("absolute_gravity_scale") else -2.0
        coordinates = np.append(coordinates, float(initial["gravity_scale"]))
        search_bounds = np.vstack([search_bounds, [minimum, 2.0]])
    if with_delay:
        tags.append("gains/delay_steps")
        max_delay = cfg.data.dataset.max_command_delay_steps
        delay_unit = max(1.0, max_delay / 3.0)
        coordinates = np.append(coordinates, float(initial["delay_steps"]) / delay_unit)
        delay_counts = np.zeros(max_delay + 1, dtype=int)
        search_bounds = np.vstack(
            [search_bounds, np.array([-0.499, max_delay + 0.499]) / delay_unit]
        )

    search = (
        CMA(
            mean=coordinates,
            sigma=train.sigma,
            bounds=search_bounds,
            population_size=train.population_size,
            seed=train.seed,
        )
        if len(coordinates)
        else None
    )
    batch = loader.sample_train_batch(jax.random.PRNGKey(train.seed), train.batch_size)

    def parameters(log_gains):
        gains = jnp.exp(log_gains[:n_gains])
        controller = {"variables": dict(zip(keys, gains))}
        if with_gravity:
            controller["gravity_scale"] = log_gains[n_gains]
        if with_delay:
            controller["delay_steps"] = jnp.rint(log_gains[-1] * delay_unit).astype(jnp.int32)
        return {**init_params, "models": {"model_0": controller}}

    @jax.jit
    def population_loss(log_gains, windows):
        return jax.vmap(lambda pair: loss_for_batch(parameters(pair), windows))(log_gains)

    best = init_params
    best_val = log_validation(best, 0)
    best_step = 0
    best_path = run_dir / "best_params.pkl"
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    def save(path: Path, params: Any) -> None:
        with path.open("wb") as stream:
            pickle.dump(jax.device_get(params), stream)

    save(best_path, best)
    log_parameters(best, 0)
    logger.add_scalar("train/loss", float(loss_for_batch(best, batch)), 0)
    logger.flush()
    print(f"CMA-ES on {device.device_kind}: {train.population_size} candidates per generation", flush=True)

    step = 0
    for step in range(1, train.max_iter + 1 if search is not None else 1):
        candidates = np.stack([search.ask() for _ in range(search.population_size)])
        losses = np.asarray(population_loss(jnp.asarray(candidates), batch))
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite CMA-ES candidate loss in generation {step}")
        if with_delay:
            tested = np.rint(candidates[:, -1] * delay_unit).astype(int)
            delay_counts += np.bincount(tested, minlength=max_delay + 1)
            logger.add_histogram(
                "delay/candidates", tested, step, bins=np.arange(max_delay + 2) - 0.5
            )
        search.tell(list(zip(candidates, map(float, losses))))
        winner = int(np.argmin(losses))
        params = parameters(candidates[winner])
        val = log_validation(params, step)
        gains = log_parameters(params, step)
        logger.add_scalar("train/loss", float(losses[winner]), step)
        logger.add_scalar("train/population_mean_loss", float(losses.mean()), step)
        if val < best_val - train.early_stop_min_delta:
            best, best_val, best_step = params, val, step
            save(best_path, best)
        logger.add_scalar("val/best_loss", best_val, step)
        if step % cfg.logging.checkpoint_every == 0:
            save(checkpoints / f"generation_{step:06}.pkl", best)
        if step % cfg.logging.log_every == 0:
            logger.flush()
            print(
                f"[generation {step}] params={np.array2string(gains, precision=4)} val={val:.6g}",
                flush=True,
            )
        if search.should_stop() or (
            train.early_stop_patience is not None and step - best_step >= train.early_stop_patience
        ):
            break

    selected = best["models"]["model_0"]
    values = selected["variables"]
    gain_result: dict[str, Any] = {
        "variables": {key: float(v) for key, v in values.items()},
        "joint_gains": {},
    }
    grouped: dict[Any, list[str]] = {}
    for joint, pair in bindings.joints.items():
        grouped.setdefault(pair, []).append(joint)
        kp, kd = bindings.resolve(joint, values)
        gain_result["joint_gains"][joint] = {"kp": float(kp), "kd": float(kd)}
    gain_result["grouped_gains"] = [
        {"joints": joints, **gain_result["joint_gains"][joints[0]]} for joints in grouped.values()
    ]
    if with_gravity:
        gain_result["gravity_scale"] = float(selected["gravity_scale"])
    if with_delay:
        gain_result["training_candidate_counts_by_delay_steps"] = delay_counts.tolist()
        lag = int(selected["delay_steps"])
        gain_result.update(delay_steps=lag, delay_ms=1000 * cfg.data.dt * lag)
        profile = {}
        val_windows = evaluation_windows(loader.val.data, train.eval_overlapping_windows)
        for delay in range(max_delay + 1):
            candidate = {**selected, "delay_steps": jnp.asarray(delay, dtype=jnp.int32)}
            params = {**best, "models": {"model_0": candidate}}
            profile[str(delay)] = float(split_loss(params, val_windows)[0])
        gain_result["validation_loss_by_delay_steps"] = profile

    return best, {
        "optimizer": "CMA-ES",
        "generations_ran": step,
        "best_generation": best_step,
        "best_loss": best_val,
        "train_loss": float(split_loss(best, train_eval)[0]),
        **gain_result,
    }
