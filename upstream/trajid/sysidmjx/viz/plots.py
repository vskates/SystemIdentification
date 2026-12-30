"""Universal multi-joint trajectory evaluation plots and summary metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from sysidmjx.config.registry import available_tasks, resolve_task_config
from sysidmjx.playback import InsufficientSamples, Playback
from sysidmjx.viz.scene import JointChannel, observed_channels, resolve_checkpoint


def run_dir_for(checkpoint: Path) -> Path:
    return checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def save_run_figure(
    *,
    figure_path: Path,
    title: str,
    dt: float,
    channels: list[JointChannel],
    measured: np.ndarray,
    fitted: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    t = np.arange(len(fitted), dtype=np.float64) * dt
    n_ch = len(channels)
    fig, axes = plt.subplots(n_ch, 2, figsize=(13, max(4.2, 2.5 * n_ch)), sharex=True, squeeze=False)
    fig.suptitle(title)

    for row, ch in enumerate(channels):
        gt = ch.to_display(measured[:, ch.qpos_adr])
        sim = ch.to_display(fitted[:, ch.qpos_adr])
        err = sim - gt

        ax_pos, ax_err = axes[row, 0], axes[row, 1]
        ax_pos.plot(t, gt, label="recorded", linewidth=1.4)
        ax_pos.plot(t, sim, label="simulated", linewidth=1.1, linestyle="--")
        ax_pos.set_ylabel(f"{ch.name} [{ch.unit}]")
        ax_pos.grid(True, alpha=0.35)
        if row == 0:
            ax_pos.set_title("Trajectory")
            ax_pos.legend(loc="upper right")

        ax_err.plot(t, err, label=f"RMSE={_rmse(err):.3f} {ch.unit}", color="tab:red", linewidth=1.0)
        ax_err.axhline(0.0, color="black", linewidth=0.8)
        ax_err.set_ylabel(f"err [{ch.unit}]")
        ax_err.grid(True, alpha=0.35)
        ax_err.legend(loc="upper right")
        if row == 0:
            ax_err.set_title("Error (sim − recorded)")

    axes[-1, 0].set_xlabel("time [s]")
    axes[-1, 1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def save_summary_figure(
    *,
    metrics: pd.DataFrame,
    channels: list[JointChannel],
    figure_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    df = metrics.sort_values("mean_rmse", ascending=True).reset_index(drop=True)
    n_runs = len(df)
    fig = plt.figure(figsize=(13, max(6.5, 0.36 * n_runs + 3.2)), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, max(2.0, 0.14 * n_runs)])
    ax_overall = fig.add_subplot(grid[0, 0])
    ax_joints = fig.add_subplot(grid[0, 1])
    ax_runs = fig.add_subplot(grid[1, :])

    overall_vals = [
        float(df["mean_rmse"].mean()),
        float(df["mean_mae"].mean()),
        float(df["max_abs"].mean()),
    ]
    bars = ax_overall.bar(["RMSE", "MAE", "max |err|"], overall_vals, color=["tab:red", "tab:blue", "tab:purple"], alpha=0.85)
    ax_overall.set_title("Mean over evaluated runs")
    ax_overall.grid(True, axis="y", alpha=0.3)
    ax_overall.bar_label(bars, fmt="%.3f", padding=3)
    ax_overall.set_ylim(0.0, max(overall_vals) * 1.25 + 1e-6)

    joint_names = [ch.name for ch in channels]
    joint_rmses = [float(df[f"{ch.name}_rmse_{ch.unit}"].mean()) for ch in channels]
    jbars = ax_joints.bar(joint_names, joint_rmses, color="tab:cyan", alpha=0.85)
    ax_joints.set_title("Mean RMSE per joint")
    ax_joints.grid(True, axis="y", alpha=0.3)
    ax_joints.tick_params(axis="x", rotation=25)
    ax_joints.bar_label(jbars, fmt="%.3f", padding=3)

    labels = [f"{int(r):02d}  {Path(f).stem}" for r, f in zip(df["run_index"], df["file"])]
    mean_rmse = float(df["mean_rmse"].mean())
    ax_runs.barh(labels, df["mean_rmse"], color="tab:orange", alpha=0.85)
    ax_runs.axvline(mean_rmse, color="black", linestyle="--", linewidth=1.0, label=f"mean {mean_rmse:.3f}")
    ax_runs.set_xlabel("Mean RMSE (joint display units)")
    ax_runs.set_title("Mean RMSE per trajectory")
    ax_runs.grid(True, axis="x", alpha=0.3)
    ax_runs.tick_params(axis="y", labelsize=8)
    ax_runs.legend(loc="lower right", fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def evaluate_and_plot(
    *,
    cfg,
    task_name: str,
    checkpoint: Path,
    root: Path,
    split: str = "all",
    output_dir: Path | None = None,
) -> Path:
    output = output_dir or (run_dir_for(checkpoint) / "playback_figures")
    output.mkdir(parents=True, exist_ok=True)

    dataset = cfg.data.dataset
    if split == "train":
        run_specs = list(dataset.runs)
    elif split == "val":
        run_specs = list(dataset.val_runs)
    elif split == "test":
        run_specs = list(dataset.test_runs)
    else:
        run_specs = list(dict.fromkeys((*dataset.runs, *dataset.val_runs, *dataset.test_runs)))

    runner = Playback(cfg, checkpoint, root)
    channels = observed_channels(runner.model, runner.layout)
    dt = float(cfg.data.dt)

    rows = []
    for run_index, run_spec in enumerate(run_specs):
        csv_path = Path(run_spec)
        if not csv_path.is_absolute():
            csv_path = (root / csv_path).resolve()
        try:
            measured, fitted = runner.recording(csv_path)
        except InsufficientSamples as exc:
            print(f"Skipping {exc}")
            continue

        figure_path = output / f"{run_index:02d}_{csv_path.stem}.png"
        save_run_figure(
            figure_path=figure_path,
            title=f"run {run_index}: {csv_path.name}",
            dt=dt,
            channels=channels,
            measured=measured,
            fitted=fitted,
        )

        row: dict[str, object] = {
            "run_index": run_index,
            "file": run_spec,
            "trajectory_len": len(fitted),
            "figure": figure_path.name,
        }
        rmses, maes, maxes = [], [], []
        for ch in channels:
            err = ch.to_display(fitted[:, ch.qpos_adr]) - ch.to_display(measured[:, ch.qpos_adr])
            r_val = _rmse(err)
            m_val = float(np.mean(np.abs(err)))
            x_val = float(np.max(np.abs(err)))
            row[f"{ch.name}_rmse_{ch.unit}"] = r_val
            row[f"{ch.name}_mae_{ch.unit}"] = m_val
            row[f"{ch.name}_max_{ch.unit}"] = x_val
            rmses.append(r_val)
            maes.append(m_val)
            maxes.append(x_val)
        row["mean_rmse"] = float(np.mean(rmses))
        row["mean_mae"] = float(np.mean(maes))
        row["max_abs"] = float(np.max(maxes))
        rows.append(row)

    if not rows:
        raise ValueError(f"No usable trajectories found for split={split!r}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    save_summary_figure(
        metrics=metrics,
        channels=channels,
        figure_path=output / "summary.png",
        title=f"{task_name} ({split})",
    )
    print(f"Saved figures, metrics.csv, and summary.png to {output}")
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sysid plot", description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--task", choices=available_tasks(), help="Registered task key.")
    src.add_argument("--config", type=Path, help="Path to user Python config file.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint .pkl path (defaults to latest).")
    parser.add_argument(
        "--split",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Which dataset split to plot.",
    )
    parser.add_argument("--output", type=Path, help="Optional output directory.")
    args = parser.parse_args(argv)

    root = Path.cwd()
    task_name, cfg = resolve_task_config(args.task, args.config)
    checkpoint = resolve_checkpoint(cfg, task_name, args.checkpoint, root)
    evaluate_and_plot(
        cfg=cfg,
        task_name=task_name,
        checkpoint=checkpoint,
        root=root,
        split=args.split,
        output_dir=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
