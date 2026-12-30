"""Unified N-DoF trajectory dataloader for MuJoCo MJX system identification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
import warnings

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from sysidmjx.config.base import DatasetSpec

DatasetDict = dict[str, Any]
SeriesAdapter = Callable[[Path, mujoco.MjModel, Any, Any], "RecordingSeries"]


@dataclass(frozen=True)
class DatasetSplit:
    data: DatasetDict
    indices: jax.Array


@dataclass(frozen=True)
class RecordingSeries:
    """Synchronized full-model state and control arrays for one continuous recording."""

    qpos: np.ndarray  # (N, model.nq)
    qvel: np.ndarray  # (N, model.nv)
    qact: np.ndarray  # (N, model.nu)
    control: dict[str, np.ndarray]  # each (N, C)
    time_offset: int = 0


def source_run_key(path: Path) -> Path:
    """Group gap-split segment files (`*_segment001.csv`) under their source recording."""
    stem, marker, number = path.stem.rpartition("_segment")
    return path.resolve().with_name(stem if marker and number.isdigit() else path.stem)


def _resolve_path(path_value: str | Path, root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (root / path).resolve()


def _populate_freejoints(
    frame: pd.DataFrame,
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    path: Path,
) -> None:
    """Optionally populate any MuJoCo <freejoint> base pose/velocity columns from CSV.

    If a floating-base XML is used on a fixed stand (columns absent), ``model.qpos0`` and
    zero base velocity are kept automatically.
    """
    pos_cols = ("base_pos_x", "base_pos_y", "base_pos_z")
    quat_cols = ("base_quat_w", "base_quat_x", "base_quat_y", "base_quat_z")
    linvel_cols = ("base_linvel_x", "base_linvel_y", "base_linvel_z")
    angvel_cols = ("base_angvel_x", "base_angvel_y", "base_angvel_z")

    free_jids = [
        i for i in range(model.njnt) if int(model.jnt_type[i]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if not free_jids:
        return
    jid = free_jids[0]
    qadr = int(model.jnt_qposadr[jid])
    vadr = int(model.jnt_dofadr[jid])
    jname = model.joint(jid).name

    if all(c in frame.columns for c in (*pos_cols, *quat_cols)):
        vals = frame[list((*pos_cols, *quat_cols))].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{path}: nonfinite floating-base pose columns")
        qpos[:, qadr : qadr + 7] = vals
    elif jname and all(f"{jname}_qpos_{k}" in frame.columns for k in range(7)):
        vals = frame[[f"{jname}_qpos_{k}" for k in range(7)]].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{path}: nonfinite {jname} pose columns")
        qpos[:, qadr : qadr + 7] = vals

    if all(c in frame.columns for c in (*linvel_cols, *angvel_cols)):
        vals = frame[list((*linvel_cols, *angvel_cols))].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{path}: nonfinite floating-base velocity columns")
        qvel[:, vadr : vadr + 6] = vals
    elif jname and all(f"{jname}_qvel_{k}" in frame.columns for k in range(6)):
        vals = frame[[f"{jname}_qvel_{k}" for k in range(6)]].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{path}: nonfinite {jname} velocity columns")
        qvel[:, vadr : vadr + 6] = vals


def default_joint_names(model: mujoco.MjModel, layout: Any) -> tuple[str, ...]:
    if layout is not None:
        return tuple(model.joint(int(model.dof_jntid[d])).name for d in layout.dof_ids)
    return tuple(
        model.joint(i).name
        for i in range(model.njnt)
        if int(model.jnt_type[i]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    )


def default_actuator_names(model: mujoco.MjModel, layout: Any) -> tuple[str, ...]:
    if layout is not None:
        return tuple(model.actuator(a).name for a in layout.actuator_ids)
    return tuple(model.actuator(i).name for i in range(model.nu))


def load_csv_series(
    path: Path,
    model: mujoco.MjModel,
    layout: Any,
    *,
    dt: float,
    rollout_fields: dict[str, str] | None = None,
    validate_dt: bool = False,
) -> RecordingSeries:
    """Read a 1-DoF or multi-joint CSV into full MuJoCo state/action/control arrays.

    Supports two column conventions automatically:
    1. Multi-joint named columns: ``<joint>_qpos``, ``<joint>_qvel``, ``<actuator>_qact``
       (plus optional per-joint ``target_qvel``, ``qtorque_cmd``, ``kp``, ``kd``, ``gravity_nm``).
    2. Single-joint bare columns: ``qpos``, ``qvel``, ``qact`` (with optional ``rollout_fields``).
    """
    frame = pd.read_csv(path)
    joint_names = default_joint_names(model, layout)
    actuator_names = default_actuator_names(model, layout)
    rollout_fields = rollout_fields or {}

    if "time_s" not in frame.columns:
        raise ValueError(f"Run CSV {path} is missing required column 'time_s'")

    named_qpos = [f"{name}_qpos" for name in joint_names]
    uses_named = all(col in frame.columns for col in named_qpos)

    if uses_named:
        t = frame["time_s"].to_numpy(dtype=np.float64)
        if len(t) > 1:
            diffs = np.diff(t)
            if validate_dt:
                if not np.allclose(diffs, dt, atol=1e-9, rtol=0):
                    raise ValueError(f"{path}: expected a uniform {dt}s grid")
            elif float(np.max(np.abs(diffs - dt))) > 0.05 * dt:
                warnings.warn(
                    f"{path.name}: timestamps deviate from dt={dt}s by more than 5% "
                    "(consider running `uv run sysid prep resample`).",
                    UserWarning,
                    stacklevel=2,
                )

        n = len(frame)
        qpos = np.tile(model.qpos0, (n, 1))
        qvel = np.zeros((n, model.nv), dtype=np.float64)
        qact = np.zeros((n, model.nu), dtype=np.float64)
        _populate_freejoints(frame, model, qpos, qvel, path)

        for name in joint_names:
            jnt = model.joint(name)
            q_col, v_col = f"{name}_qpos", f"{name}_qvel"
            if v_col not in frame.columns:
                raise ValueError(f"Run CSV {path} is missing column {v_col!r}")
            q_vals = frame[q_col].to_numpy(dtype=np.float64)
            v_vals = frame[v_col].to_numpy(dtype=np.float64)
            if not (np.isfinite(q_vals).all() and np.isfinite(v_vals).all()):
                raise ValueError(f"{path}: nonfinite state values for {name}")
            qpos[:, int(jnt.qposadr[0])] = q_vals
            qvel[:, int(jnt.dofadr[0])] = v_vals

        act_joint_names = [
            model.joint(int(model.actuator_trnid[model.actuator(a).id, 0])).name
            for a in actuator_names
        ]
        for a_name, j_name in zip(actuator_names, act_joint_names):
            col = f"{a_name}_qact" if f"{a_name}_qact" in frame.columns else f"{j_name}_qact"
            if col not in frame.columns:
                raise ValueError(f"Run CSV {path} is missing action column for actuator {a_name!r}")
            vals = frame[col].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"{path}: nonfinite action values for {a_name}")
            qact[:, model.actuator(a_name).id] = vals

        control: dict[str, np.ndarray] = {}
        standard_control = (
            ("target_qpos", "qact"),
            ("target_qvel", "target_qvel"),
            ("tau_ff", "qtorque_cmd"),
            ("kp", "kp"),
            ("kd", "kd"),
            ("gravity_nm", "gravity_nm"),
        )
        for key, suffix in standard_control:
            cols = [f"{name}_{suffix}" for name in act_joint_names]
            if all(col in frame.columns for col in cols):
                arr = frame[cols].to_numpy(dtype=np.float64)
                if not np.isfinite(arr).all():
                    raise ValueError(f"{path}: nonfinite control field {key}")
                control[key] = arr

        for key, spec_col in rollout_fields.items():
            if "{joint}" in spec_col:
                cols = [spec_col.format(joint=name) for name in act_joint_names]
                missing = [c for c in cols if c not in frame.columns]
                if missing:
                    raise ValueError(f"Run CSV {path} is missing rollout fields: {missing}")
                control[key] = frame[cols].to_numpy(dtype=np.float64)
            else:
                if spec_col not in frame.columns:
                    raise ValueError(f"Run CSV {path} is missing rollout field: {spec_col!r}")
                control[key] = frame[[spec_col]].to_numpy(dtype=np.float64)

        return RecordingSeries(qpos=qpos, qvel=qvel, qact=qact, control=control, time_offset=0)

    # Single-DoF legacy bare columns: time_s, qpos, qvel, qact
    frame = frame.dropna().reset_index(drop=True)
    required = {"time_s", "qpos", "qvel", "qact"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Run CSV {path} is missing columns: {sorted(missing)}")
    missing_fields = set(rollout_fields.values()).difference(frame.columns)
    if missing_fields:
        raise ValueError(f"Run CSV {path} is missing rollout fields: {sorted(missing_fields)}")
    if len(joint_names) != 1 or len(actuator_names) != 1:
        raise ValueError(
            f"Bare qpos/qvel/qact columns in {path} require a 1-DoF model; "
            f"use '<joint>_qpos' columns for multi-joint models."
        )

    n = len(frame)
    qpos = np.tile(model.qpos0, (n, 1))
    qvel = np.zeros((n, model.nv), dtype=np.float64)
    qact = np.zeros((n, model.nu), dtype=np.float64)
    jnt = model.joint(joint_names[0])
    act = model.actuator(actuator_names[0])
    qpos[:, int(jnt.qposadr[0])] = frame["qpos"].to_numpy(dtype=np.float64)
    qvel[:, int(jnt.dofadr[0])] = frame["qvel"].to_numpy(dtype=np.float64)
    qact[:, int(act.id)] = frame["qact"].to_numpy(dtype=np.float64)
    control = {
        name: frame[[column]].to_numpy(dtype=np.float64)
        for name, column in rollout_fields.items()
    }
    return RecordingSeries(qpos=qpos, qvel=qvel, qact=qact, control=control, time_offset=0)


def load_recording(
    path: Path,
    model: mujoco.MjModel,
    layout: Any,
    cfg: Any,
) -> RecordingSeries:
    """Load one continuous recording using the task's configured adapter or default CSV reader."""
    if cfg.data.series_adapter is not None:
        return cfg.data.series_adapter(path, model, layout, cfg)
    return load_csv_series(
        path,
        model,
        layout,
        dt=cfg.data.dt,
        rollout_fields=cfg.data.dataset.rollout_fields,
    )


def make_windows_from_arrays(
    qpos: np.ndarray,
    qvel: np.ndarray,
    qact: np.ndarray,
    control: dict[str, np.ndarray],
    qpos_target: np.ndarray,
    qvel_target: np.ndarray,
    run_id: int,
    history_len: int,
    prediction_horizon: int,
    dtype: Any,
) -> DatasetDict:
    if min(history_len, prediction_horizon) < 1:
        raise ValueError("History and prediction horizon must be positive")
    n = qpos.shape[0]
    sample_count = n - history_len - prediction_horizon + 1
    if sample_count <= 0:
        raise ValueError(
            "Run is too short for requested history_len and prediction_horizon: "
            f"rows={n}, history_len={history_len}, prediction_horizon={prediction_horizon}"
        )

    starts = jnp.arange(sample_count)
    history_offsets = jnp.arange(history_len)
    control_offsets = history_len - 1 + jnp.arange(prediction_horizon)
    target_offsets = history_len + jnp.arange(prediction_horizon)
    hist_idx = starts[:, None] + history_offsets[None, :]
    control_idx = starts[:, None] + control_offsets[None, :]
    target_idx = starts[:, None] + target_offsets[None, :]
    time_index = control_idx.astype(jnp.int32)

    def gather(values: np.ndarray, indices: jax.Array) -> jax.Array:
        if values.ndim != 2 or values.shape[0] != n:
            raise ValueError(f"Expected {n} rows with a channel axis, got {values.shape}")
        return jnp.asarray(values, dtype=dtype)[indices]

    window_control = {name: gather(value, control_idx) for name, value in control.items()}
    return {
        "qpos_hist": gather(qpos, hist_idx),
        "qvel_hist": gather(qvel, hist_idx),
        "qact_hist": gather(qact, hist_idx),
        "qact_ctrl": gather(qact, control_idx),
        "qpos_next": gather(qpos_target, target_idx),
        "qvel_next": gather(qvel_target, target_idx),
        "time_index": time_index,
        "control": window_control,
        "run_id": jnp.full((sample_count,), run_id, dtype=jnp.int32),
    }


def _concat_datasets(datasets: list[DatasetDict]) -> DatasetDict:
    if not datasets:
        raise ValueError("DatasetSpec must contain at least one run.")
    return _concat_values(datasets)


def _concat_values(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, dict):
        return {key: _concat_values([value[key] for value in values]) for key in first}
    return jnp.concatenate(values, axis=0)


def _take(dataset: DatasetDict, indices: jax.Array) -> DatasetDict:
    return {key: _take_value(value, indices) for key, value in dataset.items()}


def _take_value(value: Any, indices: jax.Array) -> Any:
    if isinstance(value, dict):
        return {key: _take_value(child, indices) for key, child in value.items()}
    return value[indices]


@dataclass(frozen=True)
class TrajectoryDataLoader:
    """Unified trajectory window loader for 1-DoF motors and N-DoF robots."""

    train: DatasetSplit
    val: DatasetSplit
    test: DatasetSplit | None = None
    run_offsets: jax.Array | None = None
    run_sizes: jax.Array | None = None
    sample_by_source: bool = False
    command_table: dict[str, jax.Array] | None = None

    @property
    def full(self) -> DatasetDict:
        return self.train.data

    @classmethod
    def from_spec(
        cls,
        *,
        spec: DatasetSpec,
        model: mujoco.MjModel,
        layout: Any,
        dt: float,
        history_len: int,
        prediction_horizon: int,
        val_prediction_horizon: int | None = None,
        series_adapter: SeriesAdapter | None = None,
        sample_by_source: bool = False,
        require_disjoint_splits: bool = False,
        dtype: Any = jnp.float64,
        repo_root: Path | None = None,
    ) -> TrajectoryDataLoader:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Observation interval dt must be positive and finite")
        max_delay = spec.max_command_delay_steps
        if not isinstance(max_delay, int) or max_delay < 0:
            raise ValueError("max_command_delay_steps must be a nonnegative integer")

        root = Path.cwd() if repo_root is None else Path(repo_root)
        for split_files in (spec.runs, spec.val_runs, spec.test_runs):
            for entry in split_files:
                file_path = _resolve_path(entry, root)
                if not file_path.exists():
                    hint = ""
                    if file_path.parent.name.endswith("_sg"):
                        raw_dir = file_path.parent.with_name(file_path.parent.name[:-3])
                        if raw_dir.is_dir():
                            hint = f"\nHint: generate filtered CSVs first:\n  uv run sysid prep filter {raw_dir}"
                    raise FileNotFoundError(f"Run CSV does not exist: {file_path}{hint}")

        if require_disjoint_splits:
            def sources(files: tuple[str, ...]) -> set[Path]:
                return {source_run_key(_resolve_path(p, root)) for p in files}

            tr_s, va_s, te_s = map(sources, (spec.runs, spec.val_runs, spec.test_runs))
            if tr_s & va_s or te_s & (tr_s | va_s):
                raise ValueError("Dataset splits must contain disjoint source runs")

        qpos_ids = layout.qpos_ids if layout is not None else tuple(range(model.nq))
        dof_ids = layout.dof_ids if layout is not None else tuple(range(model.nv))

        # Minimal shim object for series adapters expecting cfg.data.dt & cfg.data.dataset
        class _AdapterCfg:
            class data:
                pass

            class sim:
                pass

        _AdapterCfg.data.dt = dt
        _AdapterCfg.data.dataset = spec
        _AdapterCfg.sim.layout = layout

        command_blocks: list[dict[str, np.ndarray]] = []
        command_offset = 0

        def load_split(files: tuple[str, ...], horizon: int, *, skip_short: bool):
            nonlocal command_offset
            windows: list[DatasetDict] = []
            source_sizes: dict[Path, int] = {}
            ordered_files = (
                sorted(files, key=lambda p: source_run_key(_resolve_path(p, root)))
                if sample_by_source
                else list(files)
            )
            for run_id, entry in enumerate(ordered_files):
                file_path = _resolve_path(entry, root)
                if series_adapter is not None:
                    series = series_adapter(file_path, model, layout, _AdapterCfg)
                else:
                    series = load_csv_series(
                        file_path,
                        model,
                        layout,
                        dt=dt,
                        rollout_fields=spec.rollout_fields,
                    )
                q, v, action, control = series.qpos, series.qvel, series.qact, dict(series.control)
                if len(q) - max_delay < history_len + horizon:
                    if skip_short:
                        continue
                    raise ValueError(
                        f"Run {file_path} is too short for history_len={history_len}, "
                        f"horizon={horizon}, max_delay={max_delay} (rows={len(q)})"
                    )
                if max_delay:
                    command_blocks.append({k: val for k, val in control.items() if k != "gravity_nm"})
                    control = {k: val[max_delay:] for k, val in control.items()}
                    control["command_index"] = (command_offset + np.arange(max_delay, len(q)))[:, None]
                    q, v, action = q[max_delay:], v[max_delay:], action[max_delay:]
                    command_offset += len(command_blocks[-1][next(iter(command_blocks[-1]))])

                window = make_windows_from_arrays(
                    q,
                    v,
                    action,
                    control,
                    q[:, qpos_ids],
                    v[:, dof_ids],
                    run_id,
                    history_len,
                    horizon,
                    dtype,
                )
                if series.time_offset or max_delay:
                    window["time_index"] = window["time_index"] + series.time_offset + max_delay
                src = source_run_key(file_path)
                source_sizes[src] = source_sizes.get(src, 0) + len(window["run_id"])
                windows.append(window)

            if not windows:
                raise ValueError(
                    f"No usable windows with history {history_len} and horizon {horizon} in {files}"
                )
            data = _concat_datasets(windows)
            sizes = np.array(list(source_sizes.values()), dtype=np.int64)
            return DatasetSplit(data=data, indices=jnp.arange(int(sizes.sum()))), sizes

        val_horizon = prediction_horizon if val_prediction_horizon is None else val_prediction_horizon
        skip_short = sample_by_source or series_adapter is not None
        training, sizes = load_split(spec.runs, prediction_horizon, skip_short=skip_short)
        validation, _ = load_split(spec.val_runs, val_horizon, skip_short=skip_short)
        held_out = (
            load_split(spec.test_runs, val_horizon, skip_short=skip_short)[0]
            if spec.test_runs
            else None
        )

        command_table = (
            {
                key: jnp.asarray(np.concatenate([block[key] for block in command_blocks]), dtype=dtype)
                for key in command_blocks[0]
            }
            if command_blocks
            else None
        )

        return cls(
            train=training,
            val=validation,
            test=held_out,
            run_offsets=jnp.asarray(np.cumsum(sizes) - sizes),
            run_sizes=jnp.asarray(sizes),
            sample_by_source=sample_by_source,
            command_table=command_table,
        )

    def sample_train_batch(self, seed: jax.Array, batch_size: int) -> DatasetDict:
        if self.sample_by_source and self.run_sizes is not None and self.run_offsets is not None:
            run_key, window_key = jax.random.split(seed)
            runs = jax.random.randint(run_key, (batch_size,), 0, len(self.run_sizes))
            local = jax.random.randint(window_key, (batch_size,), 0, self.run_sizes[runs])
            return _take(self.train.data, self.run_offsets[runs] + local)

        n = self.train.indices.shape[0]
        batch_indices = jax.random.choice(
            seed,
            n,
            shape=(batch_size,),
            replace=batch_size > n,
        )
        return _take(self.train.data, batch_indices)
