"""Universal interactive MuJoCo viewer for dataset inspection and fitted rollout replay."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Sequence

import mujoco
import mujoco.viewer
import numpy as np

from sysidmjx.config.registry import available_tasks, resolve_task_config
from sysidmjx.data import load_recording
from sysidmjx.models import resolve_joint_layout
from sysidmjx.playback import InsufficientSamples, Playback
from sysidmjx.runner import load_sim_model
from sysidmjx.viz.scene import (
    build_playlist,
    compute_auto_camera,
    default_recording_paths,
    draw_ghost,
    resolve_checkpoint,
    visual_scene_options,
)


def _next_requested(keys: SimpleQueue) -> bool:
    while True:
        try:
            if keys.get_nowait() == 32:  # Space
                return True
        except Empty:
            return False


def _apply_camera(viewer, camera: mujoco.MjvCamera, options: mujoco.MjvOption) -> None:
    with viewer.lock():
        viewer.cam.lookat[:] = camera.lookat
        viewer.cam.distance = camera.distance
        viewer.cam.azimuth = camera.azimuth
        viewer.cam.elevation = camera.elevation
        viewer.opt.geomgroup[:] = options.geomgroup
        viewer.opt.sitegroup[:] = options.sitegroup


def run_dataset_viewer(cfg, recordings: list[list[Path]], root: Path) -> None:
    """Replay recorded dataset trajectories directly in MuJoCo without simulation."""
    xml_path = Path(cfg.sim.model_xml)
    if not xml_path.is_absolute():
        xml_path = root / xml_path
    model = load_sim_model(xml_path, cfg.sim, cfg.data.dt)
    layout = resolve_joint_layout(model, cfg.sim.layout) if cfg.sim.layout else None
    sim = mujoco.MjData(model)
    options = visual_scene_options(model)
    keys: SimpleQueue = SimpleQueue()
    dt = float(cfg.data.dt)
    frame_period = max(dt, 1.0 / 60.0)
    cache: dict[Path, np.ndarray] = {}
    camera_initialized = False
    dataset_idx = 0

    with mujoco.viewer.launch_passive(model, sim, key_callback=keys.put) as viewer:
        while viewer.is_running():
            advance = played = False
            for path in recordings[dataset_idx]:
                if path not in cache:
                    series = load_recording(path, model, layout, cfg)
                    cache[path] = series.qpos
                measured = cache[path]
                if len(measured) == 0:
                    continue
                if not camera_initialized:
                    _apply_camera(viewer, compute_auto_camera(model, [measured]), options)
                    camera_initialized = True
                played = True
                print(f"Playing dataset {path.name}", flush=True)
                viewer.set_texts(
                    (None, None, path.stem, "Recorded dataset only   |   Space: next recording")
                )
                start = time.monotonic()
                while viewer.is_running():
                    if _next_requested(keys):
                        advance = True
                        break
                    elapsed = time.monotonic() - start
                    i = min(round(elapsed / dt), len(measured) - 1)
                    with viewer.lock():
                        sim.qpos[:] = measured[i]
                        mujoco.mj_forward(model, sim)
                    viewer.sync()
                    if i == len(measured) - 1:
                        break
                    frame = int(elapsed / frame_period) + 1
                    time.sleep(max(0.0, start + frame * frame_period - time.monotonic()))
                if not viewer.is_running():
                    return
                if advance:
                    break
            if advance:
                dataset_idx = (dataset_idx + 1) % len(recordings)
            elif not played:
                raise ValueError(f"No usable samples in {recordings[dataset_idx]}")


def run_replay_viewer(replay: Playback, recordings: list[list[Path]]) -> None:
    """Overlay solid simulated rollout and translucent cyan recorded ghost in MuJoCo."""
    model = replay.model
    sim, ghost = mujoco.MjData(model), mujoco.MjData(model)
    options = visual_scene_options(model)
    perturb = mujoco.MjvPerturb()
    keys: SimpleQueue = SimpleQueue()
    dt = float(replay.cfg.data.dt)
    frame_period = max(dt, 1.0 / 60.0)
    cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    camera_initialized = False
    dataset_idx = 0

    with mujoco.viewer.launch_passive(model, sim, key_callback=keys.put) as viewer:
        while viewer.is_running():
            advance = played = False
            for path in recordings[dataset_idx]:
                if path not in cache:
                    print(f"Preparing {path.name}", flush=True)
                    viewer.set_texts(
                        (None, None, path.stem, "Preparing rollout   |   Space: next recording")
                    )
                    viewer.sync()
                    chunks = []
                    try:
                        for chunk in replay.chunks(path, 256):
                            if not viewer.is_running():
                                return
                            if _next_requested(keys):
                                advance = True
                                break
                            chunks.append(chunk)
                    except InsufficientSamples as exc:
                        print(exc, flush=True)
                        continue
                    if advance:
                        break
                    cache[path] = tuple(map(np.concatenate, zip(*chunks)))

                measured, fitted = cache[path]
                if not camera_initialized:
                    _apply_camera(viewer, compute_auto_camera(model, [measured, fitted]), options)
                    camera_initialized = True
                print(f"Playing {path.name}", flush=True)
                viewer.set_texts(
                    (
                        None,
                        None,
                        path.stem,
                        "Cyan: recorded   |   Solid: fitted   |   Space: next recording",
                    )
                )
                played = True
                start = time.monotonic()
                while viewer.is_running():
                    if _next_requested(keys):
                        advance = True
                        break
                    elapsed = time.monotonic() - start
                    i = min(round(elapsed / dt), len(fitted) - 1)
                    with viewer.lock():
                        sim.qpos[:] = fitted[i]
                        ghost.qpos[:] = measured[i]
                        mujoco.mj_forward(model, sim)
                        mujoco.mj_forward(model, ghost)
                        draw_ghost(
                            viewer.user_scn,
                            model,
                            ghost,
                            options,
                            perturb,
                            rgba=(0.12, 0.92, 0.95, 0.42),
                            clear=True,
                        )
                    viewer.sync()
                    if i == len(fitted) - 1:
                        break
                    frame = int(elapsed / frame_period) + 1
                    time.sleep(max(0.0, start + frame * frame_period - time.monotonic()))
                if not viewer.is_running():
                    return
                if advance:
                    break
            if advance:
                dataset_idx = (dataset_idx + 1) % len(recordings)
            elif not played:
                raise ValueError(f"No usable samples in {recordings[dataset_idx]}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sysid view", description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--task", choices=available_tasks(), help="Registered task key.")
    src.add_argument("--config", type=Path, help="Path to user Python config file.")
    parser.add_argument("--list-tasks", action="store_true", help="List registered tasks and exit.")
    parser.add_argument(
        "--mode",
        choices=("replay", "dataset"),
        default="replay",
        help="'replay' overlays fitted sim + recorded ghost; 'dataset' replays raw recordings only.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint .pkl path (replay mode only).")
    parser.add_argument("--csv", nargs="+", type=Path, help="Override the recording playlist.")
    parser.add_argument(
        "--include-train",
        action="store_true",
        help="Include training trajectories in the default playlist.",
    )
    args = parser.parse_args(argv)

    if args.list_tasks:
        for key in available_tasks():
            print(key)
        return 0
    if not args.task and not args.config:
        parser.error("Missing required --task or --config (or use --list-tasks).")

    root = Path.cwd()
    task_name, cfg = resolve_task_config(args.task, args.config)
    paths = (
        [p if p.is_absolute() else (root / p) for p in args.csv]
        if args.csv
        else default_recording_paths(cfg, root, include_train=args.include_train or args.mode == "dataset")
    )
    if not paths:
        parser.error("No recordings configured. Pass --csv FILE [FILE ...].")
    recordings = build_playlist(paths)

    if args.mode == "dataset":
        run_dataset_viewer(cfg, recordings, root)
        return 0

    checkpoint = resolve_checkpoint(cfg, task_name, args.checkpoint, root)
    print(f"Checkpoint: {checkpoint}", flush=True)
    run_replay_viewer(Playback(cfg, checkpoint, root), recordings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
