"""Continuous recording replay using the evaluation rollout kernel."""

from __future__ import annotations

import pickle
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from sysidmjx.core import make_rollout_chunk
from sysidmjx.data import load_recording
from sysidmjx.models import resolve_joint_layout
from sysidmjx.runner import (
    apply_jax_config_defaults,
    build_mjx_models,
    build_task_components,
    load_sim_model,
)


class InsufficientSamples(ValueError):
    pass


class Playback:
    def __init__(self, cfg, checkpoint: Path, root: Path):
        apply_jax_config_defaults()
        self.cfg = cfg
        xml_path = Path(cfg.sim.model_xml)
        if not xml_path.is_absolute():
            xml_path = root / xml_path
        self.model = load_sim_model(xml_path, cfg.sim, cfg.data.dt)
        self.layout = resolve_joint_layout(self.model, cfg.sim.layout) if cfg.sim.layout else None
        _, self.mjx_model = build_mjx_models(cfg, self.model)
        self.data = mjx.make_data(self.mjx_model)
        with Path(checkpoint).open("rb") as stream:
            self.params = pickle.load(stream)
        self.advance = None

    def chunks(self, path: Path, chunk_size: int):
        cfg = self.cfg
        series = load_recording(path, self.model, self.layout, cfg)
        q, v, action, controls, offset = (
            series.qpos,
            series.qvel,
            series.qact,
            dict(series.control),
            series.time_offset,
        )
        delay = cfg.data.dataset.max_command_delay_steps
        start = delay + cfg.data.history_len - 1
        if start + 1 >= len(q):
            raise InsufficientSamples(f"{path.name} has too few samples for playback")
        yield q[start : start + 1], q[start : start + 1]
        indices = np.arange(start, len(q) - 1, dtype=np.int32)
        table = None
        if delay:
            table = {k: jnp.asarray(x) for k, x in controls.items() if k != "gravity_nm"}
            controls["command_index"] = np.arange(len(q), dtype=q.dtype)[:, None]
        if self.advance is None or delay:
            data = {"qpos_hist": q[None], "time_index": indices + offset}
            act, change, _ = build_task_components(cfg, data, self.model, self.layout, table)
            self.advance = make_rollout_chunk(self.mjx_model, change, act, cfg.sim.substeps)
        advance = self.advance
        initial_data = self.data.replace(qpos=jnp.asarray(q[start]), qvel=jnp.asarray(v[start]))
        history = slice(delay, start + 1)
        carry = (initial_data, q[history], v[history], action[history])
        for first in range(0, len(indices), chunk_size):
            idx = indices[first : first + chunk_size]
            following = np.minimum(idx + 1, indices[-1])
            carry, predicted = advance(
                self.params,
                carry,
                action[idx],
                action[following],
                {k: x[idx] for k, x in controls.items()},
                idx + offset,
            )
            yield q[idx + 1], np.asarray(predicted)[:, : self.model.nq]

    def recording(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        measured, fitted = zip(*self.chunks(path, 256))
        return np.concatenate(measured), np.concatenate(fitted)
