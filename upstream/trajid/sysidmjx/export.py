"""Export identified physical parameters to MuJoCo XML and portable actuator parameter bundles."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sysidmjx.config.registry import resolve_task_config
from sysidmjx.models import resolve_joint_layout
from sysidmjx.runner import (
    apply_jax_config_defaults,
    build_mjx_models,
    build_task_components,
    load_sim_model,
)
from sysidmjx.variables import GainBindings
from sysidmjx.viz.scene import resolve_checkpoint


def _flatten_params(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten_params(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            out.update(_flatten_params(v, f"{prefix}/{i}" if prefix else str(i)))
    elif tree is not None:
        arr = np.asarray(tree)
        if arr.size > 0:
            out[prefix] = arr
    return out


def _fmt_vec(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)


def export_identified_model(
    *,
    cfg: Any,
    task_name: str,
    checkpoint: Path,
    output_dir: Path,
    root: Path,
) -> dict[str, Any]:
    """Export identified MuJoCo XML plus portable NumPy actuator parameters (when present)."""
    apply_jax_config_defaults()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    xml_path = Path(cfg.sim.model_xml)
    if not xml_path.is_absolute():
        xml_path = (root / xml_path).resolve()

    mj_model = load_sim_model(xml_path, cfg.sim, cfg.data.dt)
    layout = resolve_joint_layout(mj_model, cfg.sim.layout) if cfg.sim.layout else None
    nominal_mjx, mjx_model = build_mjx_models(cfg, mj_model)

    with Path(checkpoint).open("rb") as stream:
        params = pickle.load(stream)

    dummy_dataset = {
        "qpos_hist": np.zeros((1, 1, mj_model.nq)),
        "time_index": np.zeros((1, 1), dtype=np.int32),
    }
    _, change_model, _ = build_task_components(cfg, dummy_dataset, mj_model, layout, None)
    identified = change_model(params, mjx_model)

    tree = ET.parse(xml_path)
    xml_root = tree.getroot()

    # Keep relative meshdir / assetdir valid from output_dir
    compiler = xml_root.find("compiler")
    if compiler is not None:
        for attr in ("meshdir", "texturedir", "assetdir"):
            rel_val = compiler.get(attr)
            if rel_val and not Path(rel_val).is_absolute():
                src_dir = (xml_path.parent / rel_val).resolve()
                if src_dir.exists():
                    compiler.set(attr, os.path.relpath(src_dir, output_dir))

    joint_elems = {
        elem.get("name"): elem
        for elem in xml_root.iter("joint")
        if elem.get("name")
    }
    updated_joints: dict[str, dict[str, Any]] = {}
    for jid in range(mj_model.njnt):
        if int(mj_model.jnt_type[jid]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            continue
        name = mj_model.joint(jid).name
        elem = joint_elems.get(name)
        if elem is None:
            continue
        dof = int(mj_model.jnt_dofadr[jid])
        changes: dict[str, Any] = {}

        for attr, field in (
            ("damping", "dof_damping"),
            ("frictionloss", "dof_frictionloss"),
            ("armature", "dof_armature"),
        ):
            new_val = float(np.asarray(getattr(identified, field))[dof])
            old_val = float(np.asarray(getattr(nominal_mjx, field))[dof])
            if not np.isclose(new_val, old_val, rtol=1e-9, atol=1e-12):
                elem.set(attr, f"{new_val:.10g}")
                changes[attr] = new_val

        new_solref = np.asarray(identified.dof_solref[dof], dtype=np.float64)
        old_solref = np.asarray(nominal_mjx.dof_solref[dof], dtype=np.float64)
        if not np.allclose(new_solref, old_solref, rtol=1e-9, atol=1e-12):
            elem.set("solreffriction", _fmt_vec(new_solref))
            changes["solreffriction"] = new_solref.tolist()

        new_solimp = np.asarray(identified.dof_solimp[dof], dtype=np.float64)
        old_solimp = np.asarray(nominal_mjx.dof_solimp[dof], dtype=np.float64)
        if not np.allclose(new_solimp, old_solimp, rtol=1e-9, atol=1e-12):
            elem.set("solimpfriction", _fmt_vec(new_solimp))
            changes["solimpfriction"] = new_solimp.tolist()

        if changes:
            updated_joints[name] = changes

    actuator_root = xml_root.find("actuator")
    actuator_elems = (
        {child.get("name"): child for child in actuator_root if child.get("name")}
        if actuator_root is not None
        else {}
    )
    updated_actuators: dict[str, dict[str, Any]] = {}
    for aid in range(mj_model.nu):
        name = mj_model.actuator(aid).name
        elem = actuator_elems.get(name)
        if elem is None:
            continue
        changes = {}
        new_gain = float(np.asarray(identified.actuator_gainprm[aid, 0]))
        old_gain = float(np.asarray(nominal_mjx.actuator_gainprm[aid, 0]))
        if not np.isclose(new_gain, old_gain, rtol=1e-9, atol=1e-12):
            elem.set("gainprm", _fmt_vec(np.asarray(identified.actuator_gainprm[aid])))
            changes["gainprm0"] = new_gain

        new_dyn = float(np.asarray(identified.actuator_dynprm[aid, 0]))
        old_dyn = float(np.asarray(nominal_mjx.actuator_dynprm[aid, 0]))
        if not np.isclose(new_dyn, old_dyn, rtol=1e-9, atol=1e-12):
            elem.set("dynprm", _fmt_vec(np.asarray(identified.actuator_dynprm[aid])))
            changes["dynprm0"] = new_dyn

        if changes:
            updated_actuators[name] = changes

    xml_out = output_dir / "identified.xml"
    tree.write(xml_out, encoding="unicode", xml_declaration=False)
    # Verify exported XML compiles cleanly with MuJoCo.
    mujoco.MjModel.from_xml_path(str(xml_out))

    # Export any non-XML learned actuator / friction parameters (PD gains, NN weights, Stribeck, etc.)
    resolved_gains: dict[str, dict[str, float]] = {}
    export_models = dict(params.get("models", {}))
    if cfg.experiment.models:
        model0_cfg = cfg.experiment.models[0].params
        if "gains" in model0_cfg and "variables" in export_models.get("model_0", {}):
            bindings = GainBindings(model0_cfg["gains"])
            log_space = bool(model0_cfg.get("log_space", False))
            raw_vars = export_models["model_0"]["variables"]
            var_vals = {
                k: float(np.exp(float(v)) if log_space else float(v))
                for k, v in raw_vars.items()
            }
            if log_space:
                # Store physical (exponentiated) gains in actuator_params.npz to avoid scale confusion.
                export_models["model_0"] = {
                    **export_models["model_0"],
                    "variables": {k: np.asarray(v, dtype=np.float64) for k, v in var_vals.items()},
                }
            for joint in bindings.joints:
                kp, kd = bindings.resolve(joint, var_vals)
                resolved_gains[joint] = {"kp": float(kp), "kd": float(kd)}

    non_xml_tree: dict[str, Any] = {}
    if _flatten_params(export_models):
        non_xml_tree["models"] = export_models
    if "frictions" in params and _flatten_params(params["frictions"]):
        non_xml_tree["frictions"] = params["frictions"]
    flat_non_xml = _flatten_params(non_xml_tree)
    actuator_npz_name = None
    if flat_non_xml:
        actuator_npz_name = "actuator_params.npz"
        np.savez(output_dir / actuator_npz_name, **flat_non_xml)

    manifest: dict[str, Any] = {
        "task": task_name,
        "experiment": cfg.experiment.name,
        "source_xml": str(xml_path),
        "checkpoint": str(Path(checkpoint).resolve()),
        "files": {
            "xml": xml_out.name,
            **({"actuator_params": actuator_npz_name} if actuator_npz_name else {}),
        },
        "xml_updates": {
            "joints": updated_joints,
            "actuators": updated_actuators,
        },
        "actuator_parameters": {
            key: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            for key, arr in flat_non_xml.items()
        },
    }
    if resolved_gains:
        manifest["resolved_pd_gains"] = resolved_gains

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sysid export",
        description="Export identified MuJoCo XML and portable actuator parameters.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--task", type=str, help="Registered task key.")
    src.add_argument("--config", type=Path, help="Path to user Python config file.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint .pkl path (defaults to latest).")
    parser.add_argument("--output", type=Path, help="Output directory (defaults to <run_dir>/export).")
    args = parser.parse_args(argv)

    root = Path.cwd()
    task_name, cfg = resolve_task_config(args.task, args.config)
    checkpoint = resolve_checkpoint(cfg, task_name, args.checkpoint, root)
    out_dir = args.output or (checkpoint.parent / "export")
    manifest = export_identified_model(
        cfg=cfg,
        task_name=task_name,
        checkpoint=checkpoint,
        output_dir=out_dir,
        root=root,
    )
    print(f"Exported to: {out_dir}")
    print(json.dumps(manifest, indent=2))
    return 0
