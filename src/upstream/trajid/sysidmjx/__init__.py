"""MJX System Identification."""

from __future__ import annotations

import importlib
import os
import sys

if (
    sys.platform == "linux"
    and "MUJOCO_GL" not in os.environ
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
):
    os.environ["MUJOCO_GL"] = "egl"

__version__ = "0.2.0"

_CONFIG_EXPORTS = {
    "CMAConfig",
    "ComponentConfig",
    "DataConfig",
    "DatasetSpec",
    "Distribution",
    "ExperimentConfig",
    "JointLayout",
    "LoggingConfig",
    "Normal",
    "RunConfig",
    "SimConfig",
    "TrainConfig",
    "Uniform",
    "available_tasks",
    "get_task_config",
    "load_config_file",
    "resolve_task_config",
}

__all__ = sorted(
    _CONFIG_EXPORTS
    | {"GainBindings", "Variable", "__version__", "models", "run_identification"}
)


def __getattr__(name: str):
    if name in _CONFIG_EXPORTS:
        return getattr(importlib.import_module("sysidmjx.config"), name)
    if name in ("GainBindings", "Variable"):
        return getattr(importlib.import_module("sysidmjx.variables"), name)
    if name == "run_identification":
        return importlib.import_module("sysidmjx.runner").run_identification
    if name == "models":
        return importlib.import_module("sysidmjx.models")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
