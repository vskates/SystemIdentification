from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

from sysidmjx.config.base import RunConfig
from sysidmjx.config.tasks import encos8112, piper

TaskFactory = Callable[[], RunConfig]


TASK_REGISTRY: dict[str, TaskFactory] = {
    "piper.pd_adam": piper.pd_adam,
    "piper.pd_cmaes": piper.pd_cmaes,
    "piper.pd_gravity_cmaes": piper.pd_gravity_cmaes,
    "piper.pd_delay_cmaes": piper.pd_delay_cmaes,
    "encos8112.pd_then_changers": encos8112.pd_then_changers,
    "encos8112.pd_then_changers_friction_solver": encos8112.pd_then_changers_friction_solver,
    "encos8112.pd_then_karnopp_stribeck": encos8112.pd_then_karnopp_stribeck,
    "encos8112.pd_then_isotropic_nn_frictionloss": encos8112.pd_then_isotropic_nn_frictionloss,
    "encos8112.pd_then_isotropic_nn": encos8112.pd_then_isotropic_nn,
    "encos8112.pd_then_nn": encos8112.pd_then_nn,
}


def available_tasks() -> list[str]:
    return sorted(TASK_REGISTRY.keys())


def get_task_config(task_key: str) -> RunConfig:
    try:
        return TASK_REGISTRY[task_key]()
    except KeyError as exc:
        choices = ", ".join(available_tasks())
        raise KeyError(f"Unknown task '{task_key}'. Available tasks: {choices}") from exc


def load_config_file(config_path: str | Path) -> RunConfig:
    """Load a RunConfig from a user Python file defining ``build_config()`` or ``CONFIG``."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")
    spec = importlib.util.spec_from_file_location("_sysidmjx_user_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "build_config") and callable(module.build_config):
        cfg = module.build_config()
    elif hasattr(module, "CONFIG"):
        cfg = module.CONFIG
    else:
        raise ValueError(f"{path} must define a `build_config() -> RunConfig` function or `CONFIG` variable")
    if not isinstance(cfg, RunConfig):
        raise TypeError(f"{path} returned {type(cfg).__name__}, expected RunConfig")
    return cfg


def resolve_task_config(
    task: str | None = None,
    config_path: str | Path | None = None,
) -> tuple[str, RunConfig]:
    """Resolve either a registered task key or an external user config file."""
    if bool(task) == bool(config_path):
        raise ValueError("Specify exactly one of --task or --config.")
    if config_path is not None:
        path = Path(config_path)
        return path.stem, load_config_file(path)
    return task, get_task_config(task)
