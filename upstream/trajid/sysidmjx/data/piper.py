"""PiPER-specific CSV reader and series adapter for ROS-exported trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pandas as pd

from sysidmjx.data.loader import RecordingSeries

ARM_NAMES = tuple(f"joint{i}" for i in range(1, 7))


def load_piper_run(path: str | Path) -> dict[str, np.ndarray]:
    """Return time and gripper vectors and arm arrays ordered joint1 through joint6."""
    frame = pd.read_csv(path)
    signals = {
        name: frame[name].to_numpy(dtype=np.float64)
        for name in ("time_s", "gripper_half_opening_m", "gripper_target_half_opening_m")
    }
    for field in ("qpos", "qvel", "qact", "target_qvel", "qtorque_cmd", "kp", "kd", "effort"):
        columns = [f"joint{joint}_{field}" for joint in range(1, 7)]
        signals[field] = frame[columns].to_numpy(dtype=np.float64)
    gravity = [f"joint{i}_gravity_nm" for i in range(1, 7)]
    if any(field in frame for field in gravity):
        signals["gravity_nm"] = frame[gravity].to_numpy(dtype=np.float64)
    return signals


def piper_series_adapter(
    path: Path,
    model: mujoco.MjModel,
    layout: Any,
    cfg: Any,
) -> RecordingSeries:
    """Adapt a PiPER CSV (6 arm joints + 1-channel symmetric gripper) to RecordingSeries.

    Control vectors are aligned with ``layout.actuator_ids`` order (7 actuators),
    so the generic multi-joint PD controller works without PiPER-specific branching.
    """
    dt = cfg.data.dt
    signals = load_piper_run(path)
    t = signals["time_s"]
    if not np.allclose(np.diff(t), dt, atol=1e-9, rtol=0):
        raise ValueError(f"{path}: expected a uniform {dt}s grid")
    for name, signal in signals.items():
        if name != "effort" and not np.isfinite(signal).all():
            raise ValueError(f"{path}: nonfinite {name}")

    n = len(t) - 1
    qpos = np.tile(model.qpos0, (n, 1))
    qvel = np.zeros((n, model.nv), dtype=np.float64)
    qact = np.zeros((n, model.nu), dtype=np.float64)

    for i, name in enumerate(ARM_NAMES):
        jnt = model.joint(name)
        qpos[:, int(jnt.qposadr[0])] = signals["qpos"][1:, i]
        qvel[:, int(jnt.dofadr[0])] = signals["qvel"][1:, i]
        qact[:, model.actuator(name).id] = signals["qact"][1:, i]

    opening = signals["gripper_half_opening_m"]
    for joint, sign in (("joint7", 1.0), ("joint8", -1.0)):
        finger = model.joint(joint)
        qpos[:, int(finger.qposadr[0])] = sign * opening[1:]
        qvel[:, int(finger.dofadr[0])] = sign * np.diff(opening) / dt

    grip_target = signals["gripper_target_half_opening_m"][1:]
    qact[:, model.actuator("joint7").id] = grip_target

    # Build actuator-ordered control vectors matching layout.actuator_ids
    actuator_ids = layout.actuator_ids if layout is not None else tuple(range(model.nu))
    act_joint_names = [model.joint(int(model.actuator_trnid[aid, 0])).name for aid in actuator_ids]

    def pack_control(arm_array: np.ndarray, grip_values: np.ndarray | None = None) -> np.ndarray:
        cols = []
        zeros = np.zeros(n, dtype=np.float64)
        for j_name in act_joint_names:
            if j_name in ARM_NAMES:
                cols.append(arm_array[:, ARM_NAMES.index(j_name)])
            elif j_name == "joint7" and grip_values is not None:
                cols.append(grip_values)
            else:
                cols.append(zeros)
        return np.column_stack(cols)

    target_width = 2.0 * signals["gripper_target_half_opening_m"]
    grip_width_rate = np.diff(target_width) / dt

    control: dict[str, np.ndarray] = {
        "target_qpos": pack_control(signals["qact"][1:], grip_target),
        "target_qvel": pack_control(signals["target_qvel"][1:], None),
        "tau_ff": pack_control(signals["qtorque_cmd"][1:], None),
        "kp": pack_control(signals["kp"][1:], None),
        "kd": pack_control(signals["kd"][1:], None),
        "target_width_rate": pack_control(np.zeros((n, 6), dtype=np.float64), grip_width_rate),
    }
    if "gravity_nm" in signals:
        control["gravity_nm"] = pack_control(signals["gravity_nm"][1:], None)

    return RecordingSeries(qpos=qpos, qvel=qvel, qact=qact, control=control, time_offset=1)
