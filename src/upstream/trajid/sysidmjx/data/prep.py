"""General dataset preprocessing utilities (resample, Savitzky-Golay filter, inverse dynamics)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

_HOLD_SUFFIXES = ("_qact", "_target_qvel", "_qtorque_cmd", "_kp", "_kd")
_HOLD_EXACT = {"qact", "target_qvel", "qtorque_cmd", "kp", "kd"}


def _is_hold_column(name: str, explicit_hold: set[str] | None) -> bool:
    if explicit_hold is not None:
        return name in explicit_hold
    return (
        name in _HOLD_EXACT
        or name.endswith(_HOLD_SUFFIXES)
        or "target" in name.lower()
    )


def resample_frame(
    frame: pd.DataFrame,
    dt: float = 0.005,
    max_gap: float | None = None,
    *,
    hold_columns: Sequence[str] | None = None,
) -> list[pd.DataFrame]:
    """Resample any trajectory DataFrame onto a uniform ``dt`` grid, splitting across gaps.

    Measured columns are linearly interpolated; command/target/gain columns use zero-order hold.
    """
    max_gap = 3.0 * dt if max_gap is None else max_gap
    if not all(np.isfinite(v) and v > 0 for v in (dt, max_gap)):
        raise ValueError("dt and max_gap must be positive finite seconds")
    if "time_s" not in frame.columns:
        raise ValueError("Input CSV is missing required 'time_s' column")
    times = frame["time_s"].to_numpy(dtype=np.float64)
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("time_s must be finite and strictly increasing")

    explicit_hold = set(hold_columns) if hold_columns is not None else None
    stamps = np.rint(times * 1e9).astype(np.int64)
    step = round(dt * 1e9)
    if step < 1 or (np.diff(stamps) <= 0).any():
        raise ValueError("timestamps and dt require nanosecond resolution")
    breaks = np.flatnonzero(np.diff(stamps) > round(max_gap * 1e9)) + 1

    segments: list[pd.DataFrame] = []
    for rows in np.split(np.arange(len(times)), breaks):
        ns = stamps[rows]
        grid = np.arange(ns[0], ns[-1] + 1, step)
        previous = np.searchsorted(ns, grid, side="right") - 1
        values: dict[str, np.ndarray] = {"time_s": grid / 1e9}
        for field in frame.columns.drop("time_s"):
            source = frame[field].to_numpy()[rows]
            if _is_hold_column(field, explicit_hold):
                values[field] = source[previous]
            else:
                values[field] = np.interp(grid, ns, source)
        segments.append(pd.DataFrame(values, columns=frame.columns))
    return segments


def resample_folder(
    input_dir: Path,
    output_dir: Path,
    dt: float = 0.005,
    max_gap: float | None = None,
    *,
    hold_columns: Sequence[str] | None = None,
) -> list[Path]:
    """Resample every CSV in ``input_dir`` into a new ``output_dir``."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    files = sorted(input_dir.glob("*.csv"))
    if not files:
        raise ValueError(f"No trajectory CSVs in {input_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        staged = Path(tmp) / "resampled"
        staged.mkdir()
        for path in files:
            parts = resample_frame(pd.read_csv(path), dt, max_gap, hold_columns=hold_columns)
            for i, part in enumerate(parts, 1):
                name = path.name if len(parts) == 1 else f"{path.stem}_segment{i:03}.csv"
                part.to_csv(staged / name, index=False, mode="x")
                names.append(name)
        staged.rename(output_dir)
    return [output_dir / name for name in names]


def _collect_csvs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".csv":
            raise ValueError(f"Input file must be a CSV: {input_path}")
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.glob("*.csv") if p.is_file())
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def filter_csv(
    csv_path: Path,
    output_csv: Path,
    *,
    window: int = 111,
    polyorder: int = 3,
    joints: Sequence[str] | None = None,
) -> Path:
    """Apply Savitzky-Golay smoothing to position and derive velocity for 1-DoF or multi-joint CSVs."""
    df = pd.read_csv(csv_path)
    if "time_s" not in df.columns:
        raise ValueError(f"{csv_path} is missing required column 'time_s'")
    if window % 2 == 0 or window <= polyorder or window > len(df):
        raise ValueError(
            f"Invalid SG params: window={window}, polyorder={polyorder}, rows={len(df)}"
        )

    time_s = df["time_s"].to_numpy(dtype=np.float64)
    dt = float(np.median(np.diff(time_s)))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{csv_path} has invalid time_s spacing")

    if joints is not None:
        pairs = [(f"{j}_qpos", f"{j}_qvel") for j in joints]
    elif "qpos" in df.columns:
        pairs = [("qpos", "qvel")]
    else:
        qpos_cols = [c for c in df.columns if c.endswith("_qpos")]
        if not qpos_cols:
            raise ValueError(f"{csv_path} has neither 'qpos' nor '<joint>_qpos' columns")
        pairs = [(c, c.removesuffix("_qpos") + "_qvel") for c in qpos_cols]

    out = df.copy()
    for q_col, v_col in pairs:
        if q_col not in df.columns:
            raise ValueError(f"{csv_path} is missing column {q_col!r}")
        q_raw = df[q_col].to_numpy(dtype=np.float64)
        out[q_col] = savgol_filter(q_raw, window_length=window, polyorder=polyorder, mode="interp")
        out[v_col] = savgol_filter(
            q_raw, window_length=window, polyorder=polyorder, deriv=1, delta=dt, mode="interp"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return output_csv


def compute_inverse_dynamics(
    csv_path: Path,
    output_csv: Path,
    *,
    model_xml: Path,
    joints: Sequence[str] | None = None,
    gravity_only: bool = False,
) -> Path:
    """Append MuJoCo inverse-dynamics torque (or zero-velocity gravity torque) to a CSV."""
    model = mujoco.MjModel.from_xml_path(str(model_xml))
    data = mujoco.MjData(model)
    df = pd.read_csv(csv_path)
    if "time_s" not in df.columns:
        raise ValueError(f"{csv_path} is missing required column 'time_s'")

    single_bare = joints is None and "qpos" in df.columns and model.njnt == 1
    if single_bare:
        joint_names = [model.joint(0).name]
        q_cols = ["qpos"]
        v_cols = ["qvel"]
        out_cols = ["gravity_nm" if gravity_only else "torque"]
    else:
        if joints is not None:
            joint_names = list(joints)
        else:
            joint_names = [
                model.joint(i).name
                for i in range(model.njnt)
                if f"{model.joint(i).name}_qpos" in df.columns
            ]
        if not joint_names:
            raise ValueError(f"No matching '<joint>_qpos' columns found in {csv_path}")
        q_cols = [f"{j}_qpos" for j in joint_names]
        v_cols = [f"{j}_qvel" for j in joint_names]
        suffix = "gravity_nm" if gravity_only else "torque"
        out_cols = [f"{j}_{suffix}" for j in joint_names]

    qids = [int(model.joint(j).qposadr[0]) for j in joint_names]
    dofs = [int(model.joint(j).dofadr[0]) for j in joint_names]
    time_s = df["time_s"].to_numpy(dtype=np.float64)
    q_mat = df[q_cols].to_numpy(dtype=np.float64)
    v_mat = None if gravity_only else df[v_cols].to_numpy(dtype=np.float64)
    a_mat = None if gravity_only else np.gradient(v_mat, time_s, axis=0)

    torques = np.empty((len(df), len(joint_names)), dtype=np.float64)
    for i in range(len(df)):
        mujoco.mj_resetData(model, data)
        data.qpos[qids] = q_mat[i]
        if gravity_only:
            mujoco.mj_forward(model, data)
            torques[i] = data.qfrc_bias[dofs]
        else:
            data.qvel[dofs] = v_mat[i]
            data.qacc[dofs] = a_mat[i]
            mujoco.mj_inverse(model, data)
            torques[i] = data.qfrc_inverse[dofs]
        if not np.isfinite(torques[i]).all():
            raise ValueError(f"Nonfinite inverse-dynamics torque in {csv_path} at row {i}")

    out = df.copy()
    for idx, col in enumerate(out_cols):
        out[col] = torques[:, idx]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return output_csv


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sysid prep", description="General trajectory CSV preprocessing.")
    sub = parser.add_subparsers(dest="action", required=True)

    p_res = sub.add_parser("resample", help="Resample CSV folder onto a uniform dt grid and split gaps.")
    p_res.add_argument("input_dir", type=Path)
    p_res.add_argument("--output-dir", required=True, type=Path)
    p_res.add_argument("--dt", type=float, default=0.005)
    p_res.add_argument("--max-gap", type=float, help="Split gaps longer than this many seconds.")
    p_res.add_argument("--hold", nargs="+", help="Explicit column names using zero-order hold.")

    p_flt = sub.add_parser("filter", help="Savitzky-Golay position smoothing and velocity differentiation.")
    p_flt.add_argument("input", type=Path, help="Input CSV file or directory.")
    p_flt.add_argument("--output", type=Path, help="Output directory (defaults to '<input>_sg').")
    p_flt.add_argument("--window", type=int, default=111)
    p_flt.add_argument("--polyorder", type=int, default=3)
    p_flt.add_argument("--joints", nargs="+", help="Joint names to filter (auto-detected if omitted).")

    p_id = sub.add_parser("inverse-dynamics", help="Append MuJoCo inverse-dynamics or gravity torques.")
    p_id.add_argument("input", type=Path, help="Input CSV file or directory.")
    p_id.add_argument("--model-xml", required=True, type=Path)
    p_id.add_argument("--output", type=Path, help="Output directory (defaults to '<input>_id').")
    p_id.add_argument("--joints", nargs="+", help="Joint names (auto-detected if omitted).")
    p_id.add_argument("--gravity-only", action="store_true", help="Compute zero-velocity gravity torques.")

    args = parser.parse_args(argv)
    if args.action == "resample":
        for path in resample_folder(
            args.input_dir, args.output_dir, dt=args.dt, max_gap=args.max_gap, hold_columns=args.hold
        ):
            print(path)
        return 0

    if args.action == "filter":
        inp = args.input.resolve()
        out_dir = args.output.resolve() if args.output else inp.with_name(f"{inp.stem}_sg")
        for csv_path in _collect_csvs(inp):
            dst = filter_csv(
                csv_path,
                out_dir / csv_path.name,
                window=args.window,
                polyorder=args.polyorder,
                joints=args.joints,
            )
            print(f"{csv_path} -> {dst}")
        return 0

    inp = args.input.resolve()
    out_dir = args.output.resolve() if args.output else inp.with_name(f"{inp.stem}_id")
    for csv_path in _collect_csvs(inp):
        dst = compute_inverse_dynamics(
            csv_path,
            out_dir / csv_path.name,
            model_xml=args.model_xml.resolve(),
            joints=args.joints,
            gravity_only=args.gravity_only,
        )
        print(f"{csv_path} -> {dst}")
    return 0
