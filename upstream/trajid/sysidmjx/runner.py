"""Unified system-identification runner for 1-DoF motors and N-DoF robots."""

from __future__ import annotations

import inspect
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from sysidmjx import models
from sysidmjx.config.base import CMAConfig, JointLayout, RunConfig
from sysidmjx.core import batch_rollouts, generate_loss_train_functions
from sysidmjx.data import TrajectoryDataLoader
from sysidmjx.models import compose_action_model

_MAX_TENSORBOARD_PARAM_LEAF_SIZE = 16


def _resolve_path(path_value: str | Path) -> Path:
    return Path(path_value).resolve()


def apply_jax_config_defaults() -> None:
    jax.config.update("jax_debug_nans", True)
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "high")


def params_log_entries(params: dict[str, Any], prefix: str = "params") -> list[tuple[str, float]]:
    """Flatten scalar and small-array params to TensorBoard scalar entries."""
    out: list[tuple[str, float]] = []

    def visit(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                visit(v, f"{path}/{k}" if path else k)
        elif hasattr(obj, "shape") and hasattr(obj, "size"):
            arr = np.asarray(obj)
            if arr.size == 1:
                out.append((path, float(arr.reshape(-1).item())))
            elif arr.size <= _MAX_TENSORBOARD_PARAM_LEAF_SIZE:
                out.extend((f"{path}/{i}", float(value)) for i, value in enumerate(arr.reshape(-1)))
        elif isinstance(obj, (int, float)):
            out.append((path, float(obj)))

    visit(params, prefix)
    return out


def physical_parameters(
    model: Any,
    names: tuple[str, ...],
    dof_ids: tuple[int, ...],
) -> dict[str, dict[str, float]]:
    fields = {
        name: np.asarray(getattr(model, name))
        for name in ("dof_damping", "dof_frictionloss", "dof_armature")
    }
    return {
        joint: {field: float(values[dof]) for field, values in fields.items()}
        for joint, dof in zip(names, dof_ids)
    }


def evaluation_windows(data: dict[str, Any], overlapping: bool) -> dict[str, Any]:
    """Cover each run with consecutive horizons, including a final tail window."""
    if overlapping:
        return data
    runs = np.asarray(data["run_id"])
    starts: list[int] = []
    horizon = data["qpos_next"].shape[1]
    for run in np.unique(runs):
        rows = np.flatnonzero(runs == run)
        chosen = rows[::horizon]
        starts.extend(int(r) for r in chosen)
        if chosen[-1] != rows[-1]:
            starts.append(int(rows[-1]))
    indices = jnp.asarray(starts)
    return jax.tree.map(lambda x: x[indices], data)


def load_sim_model(model_xml_path: str | Path, sim: Any, dt: float) -> mujoco.MjModel:
    mj_model = mujoco.MjModel.from_xml_path(str(model_xml_path))
    if not isinstance(sim.substeps, int) or sim.substeps < 1:
        raise ValueError("substeps must be a positive integer")
    mj_model.opt.timestep = dt / sim.substeps
    mj_model.opt.integrator = sim.integrator
    mj_model.opt.iterations = sim.iterations
    if not sim.geom_contacts:
        mj_model.geom_contype[:] = 0
        mj_model.geom_conaffinity[:] = 0
        mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        # With no contact cones, skip the MJX elliptic cone solver path.
        mj_model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    return mj_model


def _build_component_factory(
    component_cfg: Any,
    dataset: dict[str, Any],
    model: mujoco.MjModel | None = None,
    layout: Any = None,
    command_table: dict[str, jax.Array] | None = None,
):
    params = dict(component_cfg.params)
    sig_params = inspect.signature(component_cfg.func).parameters
    needs_model = component_cfg.bind_model or (
        model is not None and "model" in sig_params and "layout" in sig_params
    )
    if needs_model:
        if model is None:
            raise ValueError(f"{component_cfg.func.__name__} requires a compiled host model")
        params.setdefault("model", model)
        params.setdefault("layout", layout)
    if params.get("max_command_delay_steps") and command_table is not None:
        params.setdefault("delay_steps", 0)
    if params.get("delay_steps") is not None:
        params["command_table"] = command_table

    dof_changers = {
        models.make_changer_damping: "damping",
        models.make_changer_frictionloss: "frictionloss",
        models.make_changer_armature: "armature",
        models.make_changer_solreffriction: None,
        models.make_changer_solimpfriction: None,
    }
    if component_cfg.func in dof_changers and "joint_names" in params:
        joint_names = params.pop("joint_names")
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("joint_names must contain unique selected joints")
        dofs = []
        for name in joint_names:
            joint = model.joint(name)
            if int(joint.type[0]) not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise ValueError(f"{name} must be a hinge or slide joint")
            dofs.append(int(joint.dofadr[0]))
        params["dof_ids"] = tuple(dofs)
        field = dof_changers[component_cfg.func]
        if field is not None:
            params.setdefault(f"{field}_init", getattr(model, f"dof_{field}")[dofs].tolist())

    actuator_changers = (
        models.make_changer_actuator_gain,
        models.make_changer_actuator_filter_timeconst,
    )
    if component_cfg.func in actuator_changers and "actuator_names" in params:
        actuator_names = params.pop("actuator_names")
        if not actuator_names or len(set(actuator_names)) != len(actuator_names):
            raise ValueError("actuator_names must contain unique selected actuators")
        params["actuator_ids"] = tuple(int(model.actuator(name).id) for name in actuator_names)

    checkpoint = params.pop("checkpoint", None)
    factory = component_cfg.func(**params)
    if checkpoint is None:
        return factory

    def factory_from_checkpoint(seed: jax.Array):
        make_model, _ = factory(seed)
        checkpoint_path = _resolve_path(str(checkpoint))
        with checkpoint_path.open("rb") as file:
            checkpoint_params = pickle.load(file)

        if "models" in checkpoint_params:
            model_params = checkpoint_params["models"]
            if len(model_params) != 1:
                raise ValueError(
                    f"Checkpoint {checkpoint_path} must contain exactly one model "
                    "when used as a component checkpoint."
                )
            loaded_params = next(iter(model_params.values()))
        else:
            loaded_params = checkpoint_params

        @jax.jit
        def frozen_model(loaded_model_params, data, state):
            frozen_params = jax.tree_util.tree_map(jax.lax.stop_gradient, loaded_model_params)
            return make_model(frozen_params, data, state)

        return frozen_model, loaded_params

    return factory_from_checkpoint


def build_task_components(
    cfg: RunConfig,
    dataset: dict[str, Any],
    mj_model: mujoco.MjModel,
    layout: Any,
    command_table: dict[str, jax.Array] | None,
):
    model_factories = [
        _build_component_factory(component, dataset, mj_model, layout, command_table)
        for component in cfg.experiment.models
    ]
    friction_factories = [
        _build_component_factory(component, dataset, mj_model, layout)
        for component in cfg.experiment.frictions
    ]
    changer_factories = [
        _build_component_factory(component, dataset, mj_model, layout)
        for component in cfg.experiment.changers
    ]
    return compose_action_model(
        models=model_factories,
        frictions=friction_factories,
        changers=changer_factories,
        seed=jax.random.PRNGKey(cfg.train.seed),
    )


def build_mjx_models(cfg: RunConfig, mj_model: mujoco.MjModel) -> tuple[mjx.Model, mjx.Model]:
    nominal_model = mjx.put_model(mj_model)
    mjx_model = nominal_model
    # MJX determines which friction constraints exist during host-model conversion.
    # A selected DOF with zero XML friction needs a row in the training model.
    for component in cfg.experiment.changers:
        if component.func is models.make_changer_frictionloss:
            names = component.params.get("joint_names", ())
            ids = [int(mj_model.joint(name).dofadr[0]) for name in names]
            if ids and np.any(mj_model.dof_frictionloss[ids] == 0):
                mj_model.dof_frictionloss[ids] = np.maximum(mj_model.dof_frictionloss[ids], 1e-12)
                mjx_model = mjx.put_model(mj_model)
    return nominal_model, mjx_model


def _test_metrics(
    predict,
    params,
    data,
    layout,
    names,
    units,
    nq,
    batch_size,
    dt,
    train_horizon,
    overlapping,
):
    keys = ("qpos_hist", "qvel_hist", "qact_hist", "qact_ctrl", "control", "time_index")
    batched = batch_rollouts(predict, coupled=len(names) > 1)
    horizon = data["qpos_next"].shape[1]
    horizons = sorted({min(train_horizon, horizon), horizon})

    def squared(traj, q, v):
        return np.stack(
            (
                (np.asarray(traj[..., layout.qpos_ids]) - q) ** 2,
                (np.asarray(traj[..., tuple(nq + i for i in layout.dof_ids)]) - v) ** 2,
            )
        )

    def metrics(errors):
        return {
            name: {f"qpos_{unit}": float(q), f"qvel_{unit}_s": float(v)}
            for name, unit, q, v in zip(names, units, *np.sqrt(errors))
        }

    windows = evaluation_windows(data, overlapping)
    count = len(windows["run_id"])
    totals = np.zeros((len(horizons), 2, len(names)))
    for start in range(0, count, batch_size):
        batch = jax.tree.map(lambda x, s=start: x[s : s + batch_size], windows)
        traj = batched(params, *(batch[k] for k in keys))
        for i, h in enumerate(horizons):
            errors = squared(
                traj[:, h - 1], batch["qpos_next"][:, h - 1], batch["qvel_next"][:, h - 1]
            )
            totals[i] += errors.sum(axis=1)
    result = {f"{h * dt:g}s": metrics(total / count) for h, total in zip(horizons, totals)}

    continuous = np.zeros((2, len(names)))
    steps = 0
    for run in np.unique(data["run_id"]):
        idx = np.flatnonzero(np.asarray(data["run_id"]) == run)

        def series(x, rows=idx):
            return jnp.concatenate((x[rows, 0], x[rows[-1], 1:]), axis=0)

        histories = [data[k][idx[0]] for k in keys[:3]]
        inputs = [jax.tree.map(series, data[k]) for k in keys[3:]]
        traj = predict(params, *histories, *inputs)
        continuous += squared(traj, series(data["qpos_next"]), series(data["qvel_next"])).sum(
            axis=1
        )
        steps += len(traj)
    result["continuous"] = metrics(continuous / steps)
    return result


def run_identification(
    cfg: RunConfig,
    run_dir: Path,
    logger: Any,
    task_name: str,
    *,
    fit: Callable[..., tuple[Any, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run system identification using the configured solver (Adam or CMA-ES)."""
    from sysidmjx.solvers import fit_adam, fit_cmaes

    if fit is None:
        fit = fit_cmaes if isinstance(cfg.train, CMAConfig) else fit_adam

    apply_jax_config_defaults()
    device = jax.devices()[0]
    logger.add_text("runtime/device", f"{device.platform}: {device.device_kind}", 0)

    model_xml_path = _resolve_path(cfg.sim.model_xml)
    if not model_xml_path.exists():
        raise FileNotFoundError(f"Missing required model XML: {model_xml_path}")

    logger.add_text("paths/model_xml", str(model_xml_path), 0)
    mj_model = load_sim_model(model_xml_path, cfg.sim, cfg.data.dt)
    layout = models.resolve_joint_layout(mj_model, cfg.sim.layout) if cfg.sim.layout else None

    loader = TrajectoryDataLoader.from_spec(
        spec=cfg.data.dataset,
        model=mj_model,
        layout=layout,
        dt=cfg.data.dt,
        history_len=cfg.data.history_len,
        prediction_horizon=cfg.data.prediction_horizon,
        val_prediction_horizon=cfg.data.val_prediction_horizon,
        series_adapter=cfg.data.series_adapter,
        sample_by_source=cfg.data.sample_by_source,
        require_disjoint_splits=cfg.data.require_disjoint_splits,
        dtype=jnp.float64,
        repo_root=Path.cwd(),
    )
    dataset = loader.full

    logger.add_scalar("data/num_samples", float(dataset["qpos_hist"].shape[0]), 0)
    logger.add_scalar("data/history_len", float(dataset["qpos_hist"].shape[1]), 0)
    logger.add_scalar("data/prediction_horizon", float(dataset["qpos_next"].shape[1]), 0)
    logger.add_scalar(
        "data/val_prediction_horizon",
        float(loader.val.data["qpos_next"].shape[1]),
        0,
    )

    make_action, change_model, init_params = build_task_components(
        cfg, dataset, mj_model, layout, loader.command_table
    )
    nominal_model, mjx_model = build_mjx_models(cfg, mj_model)
    mjx_data = mjx.make_data(mjx_model)
    rollout_options = dict(
        mjx_model=mjx_model,
        mjx_data=mjx_data,
        make_action=make_action,
        w_qpos=cfg.train.loss_w_qpos,
        w_qvel=cfg.train.loss_w_qvel,
        qpos_scale=cfg.train.loss_qpos_scale,
        qvel_scale=cfg.train.loss_qvel_scale,
        huber_delta=cfg.train.loss_huber_delta,
        observed_qpos_ids=layout.qpos_ids if layout else None,
        observed_dof_ids=layout.dof_ids if layout else None,
        substeps=cfg.sim.substeps,
    )

    total_loss, predict, loss_components = generate_loss_train_functions(
        change_model=change_model, **rollout_options
    )

    def loss_for_batch(params, batch: dict[str, Any]):
        return total_loss(
            params,
            qpos_hist=batch["qpos_hist"],
            qvel_hist=batch["qvel_hist"],
            qact_hist=batch["qact_hist"],
            qact_ctrl=batch["qact_ctrl"],
            control=batch["control"],
            qpos_target=batch["qpos_next"],
            qvel_target=batch["qvel_next"],
            time_index=batch["time_index"],
        )

    def loss_components_for_batch(params, batch: dict[str, Any]):
        return loss_components(
            params,
            qpos_hist=batch["qpos_hist"],
            qvel_hist=batch["qvel_hist"],
            qact_hist=batch["qact_hist"],
            qact_ctrl=batch["qact_ctrl"],
            control=batch["control"],
            qpos_target=batch["qpos_next"],
            qvel_target=batch["qvel_next"],
            time_index=batch["time_index"],
        )

    def split_loss(params, data):
        size = cfg.train.eval_batch_size
        if size is None:
            return loss_components_for_batch(params, data)
        if size < 1:
            raise ValueError("eval_batch_size must be positive")
        count = len(data["run_id"])
        total = np.zeros(3)
        for start in range(0, count, size):
            batch = jax.tree.map(lambda x, s=start: x[s : s + size], data)
            total += np.asarray(loss_components_for_batch(params, batch)) * len(batch["run_id"])
        return total / count

    train_eval = evaluation_windows(loader.train.data, cfg.train.eval_overlapping_windows)
    val_eval = evaluation_windows(loader.val.data, cfg.train.eval_overlapping_windows)

    def log_validation(params, step: int) -> float:
        total, qpos, qvel = split_loss(params, val_eval)
        logger.add_scalar("val/loss", float(total), step)
        logger.add_scalar("val/loss_qpos", float(qpos), step)
        logger.add_scalar("val/loss_qvel", float(qvel), step)
        return float(total)

    best_params, training_metrics = fit(
        cfg=cfg,
        loader=loader,
        init_params=init_params,
        loss_for_batch=loss_for_batch,
        split_loss=split_loss,
        train_eval=train_eval,
        log_validation=log_validation,
        run_dir=run_dir,
        logger=logger,
        task_name=task_name,
        layout=layout,
        change_model=change_model,
        mjx_model=mjx_model,
        device=device,
    )
    best_path = run_dir / "best_params.pkl"

    assessment: dict[str, Any] = {}
    if cfg.data.dataset.test_runs and loader.test is not None:
        with best_path.open("rb") as stream:
            fitted = pickle.load(stream)
        baseline_options = {
            **rollout_options,
            "mjx_model": nominal_model,
            "mjx_data": mjx.make_data(nominal_model),
        }
        _, nominal_predict, _ = generate_loss_train_functions(
            change_model=lambda params, model: model, **baseline_options
        )

        test = loader.test.data
        metric_layout = cfg.sim.layout or JointLayout(
            tuple(mj_model.joint(i).name for i in range(mj_model.njnt)),
            tuple(mj_model.actuator(i).name for i in range(mj_model.nu)),
        )
        observed = layout or models.resolve_joint_layout(mj_model, metric_layout)
        names = metric_layout.observed_joints
        units = [
            "m" if int(mj_model.joint(name).type[0]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else "rad"
            for name in names
        ]

        def assess(fn, params):
            return _test_metrics(
                fn,
                params,
                test,
                observed,
                names,
                units,
                mj_model.nq,
                cfg.train.eval_batch_size or 256,
                cfg.data.dt,
                cfg.data.prediction_horizon,
                cfg.train.eval_overlapping_windows,
            )

        identified = change_model(fitted, mjx_model)
        assessment = {
            "test_rmse": {
                "baseline": assess(nominal_predict, init_params),
                "fitted": assess(predict, fitted),
            },
            "physical_parameters": physical_parameters(identified, names, observed.dof_ids),
        }
    elif layout is not None:
        assessment["physical_parameters"] = physical_parameters(
            change_model(best_params, mjx_model), cfg.sim.layout.observed_joints, layout.dof_ids
        )

    runner_fn = cfg.runner or run_identification
    return {
        **assessment,
        "status": "ok",
        "device": {"platform": device.platform, "kind": device.device_kind},
        "runner": getattr(runner_fn, "__name__", str(runner_fn)),
        "samples": int(dataset["qpos_hist"].shape[0]),
        **training_metrics,
    }
