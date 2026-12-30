"""Identification tasks for the coupled 6-DoF + gripper PiPER manipulator."""

from pathlib import Path

from sysidmjx.config.base import (
    CMAConfig,
    ComponentConfig,
    DataConfig,
    DatasetSpec,
    ExperimentConfig,
    JointLayout,
    LoggingConfig,
    RunConfig,
    SimConfig,
    TrainConfig,
)
from sysidmjx.data.piper import piper_series_adapter
from sysidmjx.models import get_model_joint_pd
from sysidmjx.runner import run_identification
from sysidmjx.variables import Variable

_REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL = str(_REPO_ROOT / "assets/robots/piper/mjcf/piper.xml")
DATA = _REPO_ROOT / "assets/datasets/piper_200hz"
ARMS = tuple(f"joint{i}" for i in range(1, 7))
GRIPPER = "joint7"
ACTUATORS = (*ARMS, GRIPPER)


def _independent_wrist_gains() -> dict[str, Variable]:
    arm = Variable("arm", initial=(279.68, 31.417))
    return {
        "joint1": arm,
        "joint2": arm,
        "joint3": arm,
        "joint4": Variable("wrist_4", initial=(14.54, 0.706)),
        "joint5": Variable("wrist_5", initial=(14.54, 0.706)),
        "joint6": Variable("wrist_6", initial=(14.54, 0.706)),
        "joint7": Variable("gripper", initial=(3.76, 5.410)),
    }


def _arm_and_gripper_gains() -> dict[str, Variable]:
    arm = Variable("arm", (289.31, 31.95))
    wrist = Variable("wrist", (14.35, 0.819))
    return {
        "joint1": arm,
        "joint2": arm,
        "joint3": arm,
        "joint4": wrist,
        "joint5": wrist,
        "joint6": wrist,
        "joint7": Variable("gripper", (20.0, 2.5)),
    }


def _base_dataset(max_delay: int = 0) -> DatasetSpec:
    return DatasetSpec(
        runs=(
            _runs("01_calibration_trajectory")
            + _runs("02_coordinated_calibration")
            + _runs("05_forward_back")
        ),
        val_runs=_runs("03_coordinated_calibration"),
        test_runs=_runs("04_coordinated_calibration"),
        max_command_delay_steps=max_delay,
    )


def _base_data(horizon: int, val_horizon: int, max_delay: int = 0) -> DataConfig:
    return DataConfig(
        dataset=_base_dataset(max_delay=max_delay),
        dt=0.005,
        prediction_horizon=horizon,
        val_prediction_horizon=val_horizon,
        series_adapter=piper_series_adapter,
        sample_by_source=True,
        require_disjoint_splits=True,
        playback_runs=tuple(map(str, sorted(DATA.glob("*validation*.csv")))),
    )


def pd_adam() -> RunConfig:
    """Identify arm, independent wrist, and gripper PD gains with MJX gradients (Adam)."""
    pd = ComponentConfig(
        get_model_joint_pd,
        {
            "gains": _independent_wrist_gains(),
            "width_pd_actuators": {"joint7": ("joint8", 1.0)},
            "log_space": True,
        },
        bind_model=True,
    )
    return RunConfig(
        runner=run_identification,
        data=_base_data(horizon=64, val_horizon=256),
        sim=SimConfig(MODEL, layout=JointLayout(ACTUATORS, ACTUATORS), substeps=5, geom_contacts=False),
        train=TrainConfig(
            seed=0,
            max_iter=150,
            batch_size=64,
            learning_rate=2e-2,
            learning_rate_final=2e-3,
            grad_clip_norm=10.0,
            early_stop_patience=50,
            eval_batch_size=256,
            eval_overlapping_windows=False,
        ),
        experiment=ExperimentConfig(name="PiPER independent wrist PD gains (Adam)", models=(pd,)),
        logging=LoggingConfig(log_every=10, checkpoint_every=50),
    )


def pd_cmaes() -> RunConfig:
    """Identify arm, independent wrist, and gripper PD gains with CMA-ES."""
    return _cmaes_task(
        "PiPER independent wrist PD gains (CMA-ES)",
        gains=_independent_wrist_gains(),
        horizon=64,
        val_horizon=256,
        sigma=0.2,
    )


def pd_gravity_cmaes() -> RunConfig:
    """Identify arm/gripper PD gains and gravity compensation scale with CMA-ES."""
    return _cmaes_task(
        "PiPER PD gains and gravity scale (CMA-ES)",
        gains=_arm_and_gripper_gains(),
        horizon=32,
        val_horizon=40,
        gravity_scale=Variable("gravity_scale", 0.0),
        absolute_gravity_scale=True,
    )


def pd_delay_cmaes() -> RunConfig:
    """Identify arm/gripper PD gains and integer command delay with CMA-ES."""
    return _cmaes_task(
        "PiPER PD gains and command delay (CMA-ES)",
        gains=_arm_and_gripper_gains(),
        horizon=32,
        val_horizon=40,
        delay_steps=Variable("delay_steps", 10),
    )


def _cmaes_task(
    name: str,
    *,
    gains: dict[str, Variable],
    horizon: int,
    val_horizon: int,
    sigma: float = 1.0,
    **controller_options,
) -> RunConfig:
    max_delay = horizon if "delay_steps" in controller_options else 0
    pd = ComponentConfig(
        get_model_joint_pd,
        {"gains": gains, "width_pd_actuators": {"joint7": ("joint8", 1.0)}, **controller_options},
        bind_model=True,
    )
    return RunConfig(
        runner=run_identification,
        data=_base_data(horizon=horizon, val_horizon=val_horizon, max_delay=max_delay),
        sim=SimConfig(MODEL, layout=JointLayout(ACTUATORS, ACTUATORS), substeps=5, geom_contacts=False),
        train=CMAConfig(
            max_iter=40,
            batch_size=96,
            eval_batch_size=256,
            eval_overlapping_windows=False,
            sigma=sigma,
        ),
        experiment=ExperimentConfig(name=name, models=(pd,)),
        logging=LoggingConfig(log_every=1, checkpoint_every=10),
    )


def _runs(stem: str) -> tuple[str, ...]:
    segments = sorted(DATA.glob(f"{stem}_segment*.csv"))
    return tuple(map(str, segments or [DATA / f"{stem}.csv"]))
