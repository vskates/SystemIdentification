"""Run system identification from a registered task or user Python config."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from tensorboardX import SummaryWriter

from sysidmjx.config.base import RunConfig
from sysidmjx.config.registry import available_tasks, resolve_task_config
from sysidmjx.runner import run_identification


def _make_run_dir(
    task_name: str,
    runs_root: str,
    run_group: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{timestamp}-{task_name}" if run_group else timestamp
    run_dir = Path(runs_root) / (run_group or task_name) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _run_task(cfg: RunConfig, run_dir: Path, logger: Any, task_name: str) -> dict[str, Any]:
    runner = cfg.runner or run_identification
    return runner(cfg=cfg, run_dir=run_dir, logger=logger, task_name=task_name)


def _apply_overrides(cfg: RunConfig, args: argparse.Namespace) -> RunConfig:
    train_updates: dict[str, Any] = {}
    if args.max_iter is not None:
        train_updates["max_iter"] = args.max_iter
    if args.seed is not None:
        train_updates["seed"] = args.seed
    if args.lr is not None:
        train_updates["learning_rate"] = args.lr
    if train_updates:
        cfg = replace(cfg, train=replace(cfg.train, **train_updates))
    return cfg


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sysid fit",
        description="Run system identification on a built-in task or custom Python config.",
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--task", type=str, help="Registered task key, e.g. encos8112.pd_then_changers")
    src.add_argument("--config", type=Path, help="Path to user Python config defining build_config() or CONFIG.")
    parser.add_argument("--list-tasks", action="store_true", help="List registered task keys and exit.")
    parser.add_argument("--max-iter", type=int, help="Override train.max_iter.")
    parser.add_argument("--seed", type=int, help="Override train.seed.")
    parser.add_argument("--lr", type=float, help="Override train.learning_rate.")
    parser.add_argument("--output", type=Path, help="Explicit output directory for this run.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.list_tasks:
        for task_key in available_tasks():
            print(task_key)
        return 0

    task_name, cfg = resolve_task_config(args.task, args.config)
    cfg = _apply_overrides(cfg, args)
    run_dir = _make_run_dir(task_name, cfg.logging.runs_root, cfg.logging.run_group, args.output)

    logger = SummaryWriter(log_dir=str(run_dir))
    try:
        resolved_cfg = cfg.to_dict()
        (run_dir / "config.json").write_text(json.dumps(resolved_cfg, indent=2), encoding="utf-8")
        logger.add_text("config/resolved", json.dumps(resolved_cfg, indent=2), 0)

        result = _run_task(cfg=cfg, run_dir=run_dir, logger=logger, task_name=task_name)
        (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.add_text("run/result", json.dumps(result, indent=2), 0)
        logger.flush()

        print(f"Run directory: {run_dir}")
        print(json.dumps(result, indent=2))
        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
