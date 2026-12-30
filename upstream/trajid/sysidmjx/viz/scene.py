"""Shared robot-agnostic MuJoCo scene, camera, ghost, and playlist helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

from sysidmjx.data.loader import source_run_key


@dataclass(frozen=True)
class JointChannel:
    """Display metadata for one observed hinge or slide joint."""

    name: str
    qpos_adr: int
    dof_adr: int
    is_slide: bool

    @property
    def unit(self) -> str:
        return "mm" if self.is_slide else "deg"

    @property
    def scale(self) -> float:
        return 1000.0 if self.is_slide else (180.0 / math.pi)

    def to_display(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale


def observed_channels(model: mujoco.MjModel, layout: Any) -> list[JointChannel]:
    """Return display metadata for all observed joints (or all model joints if layout is None)."""
    if layout is not None:
        joint_ids = [int(model.dof_jntid[d]) for d in layout.dof_ids]
    else:
        joint_ids = [
            i
            for i in range(model.njnt)
            if int(model.jnt_type[i])
            in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        ]
    channels: list[JointChannel] = []
    for jid in joint_ids:
        jnt = model.joint(jid)
        is_slide = int(jnt.type[0]) == int(mujoco.mjtJoint.mjJNT_SLIDE)
        channels.append(
            JointChannel(
                name=jnt.name,
                qpos_adr=int(jnt.qposadr[0]),
                dof_adr=int(jnt.dofadr[0]),
                is_slide=is_slide,
            )
        )
    return channels


def build_playlist(paths: Sequence[Path]) -> list[list[Path]]:
    """Group gap-split segment CSVs under their source recording."""
    recordings: dict[Path, list[Path]] = {}
    for path in paths:
        key = source_run_key(path)
        recordings.setdefault(key, []).append(path)
    return [sorted(set(parts)) for parts in recordings.values()]


def resolve_checkpoint(
    cfg: Any,
    task_name: str,
    checkpoint: Path | None,
    root: Path,
) -> Path:
    """Resolve an explicit checkpoint or locate the latest best_params.pkl for a task."""
    if checkpoint is not None:
        resolved = checkpoint if checkpoint.is_absolute() else (root / checkpoint).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {resolved}")
        return resolved

    folder = root / cfg.logging.runs_root / (cfg.logging.run_group or task_name)
    pattern = f"*-{task_name}" if cfg.logging.run_group else "*"
    choices = sorted(folder.glob(f"{pattern}/best_params.pkl"))
    if not choices and cfg.logging.run_group == task_name:
        for path in sorted(folder.glob("*/best_params.pkl")):
            config_file = path.parent / "config.json"
            if (
                config_file.exists()
                and json.loads(config_file.read_text(encoding="utf-8"))["experiment"]["name"]
                == cfg.experiment.name
            ):
                choices.append(path)
    if not choices:
        raise FileNotFoundError(
            f"No fitted checkpoint for {task_name} in {folder}. Pass --checkpoint PATH."
        )
    return choices[-1]


def default_recording_paths(
    cfg: Any,
    root: Path,
    *,
    include_train: bool = False,
) -> list[Path]:
    """Collect default CSV paths for playback/inspection from a RunConfig."""
    files = cfg.data.dataset
    ordered: list[str] = []
    if include_train:
        ordered.extend(files.runs)
    ordered.extend(files.val_runs)
    ordered.extend(files.test_runs)
    ordered.extend(cfg.data.playback_runs)
    if not ordered:
        ordered.extend(files.runs)
    seen: set[Path] = set()
    result: list[Path] = []
    for entry in ordered:
        path = Path(entry)
        resolved = path if path.is_absolute() else (root / path)
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def visual_scene_options(model: mujoco.MjModel) -> mujoco.MjvOption:
    """Configure MjvOption to show visual geoms while hiding collision-only groups when present."""
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    has_group2 = bool(np.any((model.geom_group == 2) & (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)))
    if has_group2:
        options.geomgroup[:] = 0
        options.geomgroup[2] = 1
    else:
        options.geomgroup[:] = 1
        options.geomgroup[3] = 0
    return options


def compute_scene_bounds(
    model: mujoco.MjModel,
    trajectories: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space AABB of visible non-plane geoms over sampled poses."""
    data = mujoco.MjData(model)
    options = visual_scene_options(model)
    active_groups = np.flatnonzero(options.geomgroup)
    mask = np.isin(model.geom_group, active_groups) & (
        model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
    )
    if not np.any(mask):
        mask = model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
    if not np.any(mask):
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 0.5])

    radius = model.geom_rbound[mask, None]
    lower = np.full(3, np.inf, dtype=np.float64)
    upper = np.full(3, -np.inf, dtype=np.float64)
    for series in trajectories:
        if len(series) == 0:
            continue
        stride = max(1, len(series) // 80)
        for pose in series[::stride]:
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            centers = data.geom_xpos[mask]
            lower = np.minimum(lower, (centers - radius).min(axis=0))
            upper = np.maximum(upper, (centers + radius).max(axis=0))
    if not np.isfinite(lower).all():
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 0.5])
    return lower, upper


def compute_auto_camera(
    model: mujoco.MjModel,
    trajectories: Sequence[np.ndarray],
    *,
    azimuth: float = 105.0,
    elevation: float = -16.0,
    distance_scale: float = 1.45,
) -> mujoco.MjvCamera:
    """Automatically frame any robot model across one or more trajectories."""
    lower, upper = compute_scene_bounds(model, trajectories)
    span = float(np.max(upper - lower))
    camera = mujoco.MjvCamera()
    camera.lookat[:] = 0.5 * (lower + upper)
    camera.distance = max(0.35, distance_scale * max(span, 0.25))
    camera.azimuth = float(azimuth)
    camera.elevation = float(elevation)
    return camera


_THEMES: dict[str, dict[str, Any]] = {
    "real": {
        "fog": [0.89, 0.91, 0.94, 1.0],
        "sky": ([0.93, 0.94, 0.97], [0.89, 0.91, 0.94]),
        "floor": ([0.89, 0.90, 0.92], [0.86, 0.88, 0.90], None),
        "mat": dict(reflectance=0.02, shininess=0.08, specular=0.05),
        "lights": [
            ([0.7, -0.9, 1.9], [-0.35, 0.45, -1.0], [0.68, 0.67, 0.66], [0.18, 0.18, 0.18], True),
            ([-0.9, 0.6, 1.4], [0.5, -0.35, -0.8], [0.34, 0.37, 0.41], [0.06, 0.06, 0.08], False),
        ],
    },
    "sim": {
        "fog": [0.06, 0.10, 0.18, 1.0],
        "sky": ([0.04, 0.07, 0.13], [0.06, 0.10, 0.18]),
        "floor": ([0.08, 0.13, 0.23], [0.11, 0.18, 0.31], [0.24, 0.46, 0.74]),
        "mat": dict(reflectance=0.08, shininess=0.30, specular=0.20),
        "lights": [
            ([0.7, -0.9, 1.9], [-0.35, 0.45, -1.0], [0.78, 0.80, 0.85], [0.28, 0.30, 0.36], True),
            ([-0.9, 0.7, 1.2], [0.6, -0.5, -0.6], [0.28, 0.38, 0.55], [0.12, 0.18, 0.28], False),
        ],
    },
    "overlay": {
        "fog": [0.10, 0.12, 0.16, 1.0],
        "sky": ([0.08, 0.10, 0.14], [0.10, 0.12, 0.16]),
        "floor": ([0.12, 0.14, 0.19], [0.15, 0.18, 0.23], [0.22, 0.27, 0.35]),
        "mat": dict(reflectance=0.05, shininess=0.20, specular=0.14),
        "lights": [
            ([0.7, -0.9, 1.9], [-0.35, 0.45, -1.0], [0.76, 0.78, 0.80], [0.25, 0.25, 0.25], True),
            ([-0.8, 0.6, 1.3], [0.5, -0.4, -0.8], [0.30, 0.35, 0.40], [0.10, 0.10, 0.12], False),
        ],
    },
}


def build_styled_model(xml_path: Path, theme: str) -> mujoco.MjModel:
    """Create a visually themed MuJoCo model for rendering without mutating the source XML."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    cfg = _THEMES.get(theme, _THEMES["overlay"])

    spec.visual.global_.offwidth = max(1024, int(spec.visual.global_.offwidth))
    spec.visual.global_.offheight = max(1024, int(spec.visual.global_.offheight))
    spec.visual.headlight.ambient = [0.24, 0.24, 0.26]
    spec.visual.headlight.diffuse = [0.42, 0.42, 0.44]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.01
    spec.visual.map.fogstart = 2.0
    spec.visual.map.fogend = 6.0
    spec.visual.rgba.fog = cfg["fog"]
    spec.visual.rgba.haze = cfg["fog"]

    base_model = mujoco.MjModel.from_xml_path(str(xml_path))
    has_group2 = bool(
        np.any((base_model.geom_group == 2) & (base_model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))
    )
    floor_group = 2 if has_group2 else 0

    for geom in list(spec.worldbody.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)

    sky1, sky2 = cfg["sky"]
    spec.add_texture(
        name="_viz_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=sky1,
        rgb2=sky2,
        width=512,
        height=512,
    )
    fl1, fl2, edge_rgb = cfg["floor"]
    tex_kwargs: dict[str, Any] = dict(
        name="_viz_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=fl1,
        rgb2=fl2,
        width=512,
        height=512,
    )
    if edge_rgb is not None:
        tex_kwargs["mark"] = mujoco.mjtMark.mjMARK_EDGE
        tex_kwargs["markrgb"] = edge_rgb
    spec.add_texture(**tex_kwargs)

    mat = spec.add_material(name="_viz_floor_mat", texrepeat=[4, 4], texuniform=True, **cfg["mat"])
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "_viz_floor_tex"
    for pos, direction, diffuse, specular, shadow in cfg["lights"]:
        spec.worldbody.add_light(
            pos=pos, dir=direction, diffuse=diffuse, specular=specular, castshadow=shadow
        )

    spec.worldbody.add_geom(
        name="_viz_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, -0.002],
        size=[0, 0, 0.05],
        material="_viz_floor_mat",
        contype=0,
        conaffinity=0,
        group=floor_group,
    )
    return spec.compile()


def draw_ghost(
    scene: mujoco.MjvScene,
    model: mujoco.MjModel,
    ghost_data: mujoco.MjData,
    options: mujoco.MjvOption,
    perturb: mujoco.MjvPerturb,
    *,
    rgba: tuple[float, float, float, float] = (0.14, 0.86, 1.0, 0.40),
    clear: bool = False,
    inflate: float = 1.015,
) -> None:
    """Append translucent ghost geoms of dynamic bodies into an MjvScene."""
    if clear:
        scene.ngeom = 0
    n0 = scene.ngeom
    mujoco.mjv_addGeoms(
        model,
        ghost_data,
        options,
        perturb,
        mujoco.mjtCatBit.mjCAT_DYNAMIC,
        scene,
    )
    for k in range(n0, scene.ngeom):
        geom = scene.geoms[k]
        geom.matid = -1
        geom.rgba[:] = rgba
        geom.transparent = 1
        if inflate != 1.0:
            geom.size[:] *= inflate


def add_world_triad(
    scene: mujoco.MjvScene,
    origin: Sequence[float] = (0.15, 0.15, 0.005),
    length: float = 0.10,
) -> None:
    """Draw an XYZ coordinate triad on the simulation floor."""
    p0 = np.asarray(origin, dtype=np.float64)
    axes = [
        (np.array([length, 0.0, 0.0]), (0.95, 0.30, 0.30, 0.90)),
        (np.array([0.0, length, 0.0]), (0.30, 0.90, 0.45, 0.90)),
        (np.array([0.0, 0.0, length]), (0.30, 0.65, 1.00, 0.90)),
    ]
    radius = max(0.0025, 0.035 * length)
    for vec, rgba in axes:
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, radius, p0, p0 + vec)
        scene.ngeom += 1
