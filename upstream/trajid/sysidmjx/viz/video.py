"""Universal video renderer comparing recorded trajectories vs. MuJoCo simulation.

Works for any 1-DoF motor or N-DoF robot using purely generalizable joint-space telemetry:
- ``--style report`` (1920x1080): 3D Real / Sim / Overlay panels + synchronized joint plots
  + aggregate joint error curve + live per-joint error bars (multi-joint).
- ``--style simple``: compact 2-panel side-by-side comparison with per-joint error footer.
"""

from __future__ import annotations

import argparse
import io
import os
import warnings
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLBACKEND", "Agg")

import imageio_ffmpeg
import jax
import matplotlib
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sysidmjx.config.registry import available_tasks, resolve_task_config
from sysidmjx.playback import InsufficientSamples, Playback
from sysidmjx.viz.scene import (
    JointChannel,
    add_world_triad,
    build_styled_model,
    compute_auto_camera,
    compute_scene_bounds,
    default_recording_paths,
    draw_ghost,
    observed_channels,
    resolve_checkpoint,
    visual_scene_options,
)

# Dark presentation palette
BG_CANVAS = "#090E1A"
BG_HEADER = "#0F172A"
BG_CARD = "#111827"
BORDER_SUBTLE = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

COLOR_REAL = "#38BDF8"
COLOR_REAL_DARK = "#0284C7"
COLOR_SIM = "#FB923C"
COLOR_SIM_DARK = "#EA580C"
COLOR_OVERLAY = "#34D399"
COLOR_OVERLAY_DARK = "#059669"

FONT_PATHS = {
    "bold": [
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "medium": [
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "regular": [
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
}


def load_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_PATHS[style]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font,
    bg_color,
    text_color: str = "#FFFFFF",
    pad_x: int = 11,
    pad_y: int = 4,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w = tw + 2 * pad_x
    h = th + 2 * pad_y + 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=bg_color)
    draw.text((x + pad_x, y + pad_y - bbox[1] + 1), text, font=font, fill=text_color)
    return w, h


def _draw_viewport_chip(
    img: Image.Image,
    text: str,
    font,
    corner: str = "bl",
    bg=(15, 23, 42, 200),
    text_color: str = "#F1F5F9",
    border_color=None,
) -> Image.Image:
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 10, 5
    w, h = tw + 2 * pad_x, th + 2 * pad_y + 1
    margin = 12
    x = margin if corner.endswith("l") else img.width - w - margin
    y = margin if corner.startswith("t") else img.height - h - margin
    draw.rounded_rectangle(
        [x, y, x + w, y + h],
        radius=6,
        fill=bg,
        outline=border_color,
        width=1 if border_color else 0,
    )
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=text_color)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def select_plot_channels(
    channels: list[JointChannel],
    recorded: np.ndarray,
    requested_names: Sequence[str] | None = None,
    max_plots: int = 3,
) -> list[JointChannel]:
    """Choose up to ``max_plots`` channels for the trajectory panel."""
    if requested_names:
        by_name = {ch.name: ch for ch in channels}
        selected = []
        for name in requested_names:
            if name not in by_name:
                raise ValueError(f"Unknown joint {name!r}; available: {sorted(by_name)}")
            selected.append(by_name[name])
        return selected[:max_plots]
    if len(channels) <= max_plots:
        return list(channels)
    # Pick the channels with the largest motion range (preserving channel order)
    spans = [float(np.ptp(ch.to_display(recorded[:, ch.qpos_adr]))) for ch in channels]
    top_indices = sorted(np.argsort(spans)[-max_plots:])
    return [channels[i] for i in top_indices]


def compute_joint_telemetry(
    channels: list[JointChannel],
    recorded: np.ndarray,
    fitted: np.ndarray,
) -> dict:
    """Compute generalizable per-joint and aggregate joint-space error telemetry."""
    real_disp = [ch.to_display(recorded[:, ch.qpos_adr]) for ch in channels]
    sim_disp = [ch.to_display(fitted[:, ch.qpos_adr]) for ch in channels]
    err_disp = [s - r for r, s in zip(real_disp, sim_disp)]
    rmses = [float(np.sqrt(np.mean(e[1:] ** 2))) if len(e) > 1 else 0.0 for e in err_disp]

    # Aggregate error series over primary unit group (hinge deg if any hinge exists, else slide mm)
    hinge_idx = [i for i, ch in enumerate(channels) if not ch.is_slide]
    primary_idx = hinge_idx if hinge_idx else list(range(len(channels)))
    primary_unit = "deg" if hinge_idx else "mm"
    if len(channels) == 1:
        agg_series = err_disp[0]
        agg_signed = True
        agg_title = f"TRACKING ERROR (SIM − REAL, {primary_unit.upper()})"
    else:
        stacked = np.stack([np.abs(err_disp[i]) for i in primary_idx], axis=1)
        agg_series = np.mean(stacked, axis=1)
        agg_signed = False
        agg_title = f"MEAN ABSOLUTE JOINT ERROR ({primary_unit.upper()})"

    agg_rmse = (
        float(np.sqrt(np.mean(agg_series[1:] ** 2)))
        if len(agg_series) > 1
        else 0.0
    )
    agg_mean = float(np.mean(np.abs(agg_series[1:]))) if len(agg_series) > 1 else 0.0
    agg_max = float(np.max(np.abs(agg_series[1:]))) if len(agg_series) > 1 else 0.0

    return {
        "real_disp": real_disp,
        "sim_disp": sim_disp,
        "err_disp": err_disp,
        "rmses": rmses,
        "primary_unit": primary_unit,
        "agg_series": agg_series,
        "agg_signed": agg_signed,
        "agg_title": agg_title,
        "agg_rmse": agg_rmse,
        "agg_mean": agg_mean,
        "agg_max": agg_max,
    }


def _prerender_joint_plot(
    times: np.ndarray,
    plot_channels: list[JointChannel],
    recorded: np.ndarray,
    fitted: np.ndarray,
    width: int,
    height: int,
):
    t0, t1 = float(times[0]), float(times[-1])
    imgs = []
    box = None
    single = len(plot_channels) == 1
    for bright in (False, True):
        fig, axes = plt.subplots(
            len(plot_channels),
            1,
            figsize=(width / 100, height / 100),
            dpi=100,
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        fig.patch.set_facecolor(BG_CARD)
        max_name = max(len(ch.name) for ch in plot_channels)
        left_margin = 0.075 if single else min(0.22, max(0.125, 0.065 + 0.011 * max_name))
        fig.subplots_adjust(
            left=left_margin,
            right=0.978,
            top=0.83,
            bottom=0.16,
            hspace=0.22,
        )
        alpha = 0.96 if bright else 0.24
        for ax, ch in zip(axes, plot_channels):
            ax.set_facecolor("#0D1422")
            yr = ch.to_display(recorded[:, ch.qpos_adr])
            ys = ch.to_display(fitted[:, ch.qpos_adr])
            ax.plot(times, yr, color=COLOR_REAL, lw=2.2 if single else 1.9, alpha=alpha)
            ax.plot(times, ys, color=COLOR_SIM, lw=1.9 if single else 1.6, ls="--", alpha=alpha)
            ymin = min(float(yr.min()), float(ys.min()))
            ymax = max(float(yr.max()), float(ys.max()))
            pad = max(1.0, 0.14 * (ymax - ymin))
            ax.set_xlim(t0, t1)
            ax.set_ylim(ymin - pad, ymax + pad)
            ylabel = f"{ch.name} ({ch.unit})" if single else f"{ch.name}"
            ax.set_ylabel(
                ylabel,
                color="#CBD5E1",
                fontsize=9.5,
                fontweight="bold",
                rotation=90 if single else 0,
                ha="center" if single else "right",
                va="center",
                labelpad=6 if single else 8,
            )
            ax.grid(True, color="#1E293B", lw=0.75, alpha=0.88)
            ax.tick_params(colors="#94A3B8", labelsize=8.5)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4 if single else 3))
            for spine in ax.spines.values():
                spine.set_color("#1E293B")
                spine.set_linewidth(0.9)

        axes[-1].set_xlabel("Time (s)", color="#94A3B8", fontsize=9.0, labelpad=3)
        units = sorted({ch.unit.upper() for ch in plot_channels})
        header = f"JOINT TRAJECTORIES ({'/'.join(units)})"
        fig.text(0.025, 0.915, header, color=TEXT_PRIMARY, fontsize=11.0, fontweight="bold", va="center")
        fig.lines.append(
            matplotlib.lines.Line2D([0.62, 0.66], [0.915, 0.915], color=COLOR_REAL, lw=2.4, transform=fig.transFigure)
        )
        fig.text(0.67, 0.915, "Real Data", color=COLOR_REAL, fontsize=9.5, fontweight="bold", va="center")
        fig.lines.append(
            matplotlib.lines.Line2D(
                [0.80, 0.84], [0.915, 0.915], color=COLOR_SIM, lw=2.2, ls="--", transform=fig.transFigure
            )
        )
        fig.text(0.85, 0.915, "MuJoCo Sim", color=COLOR_SIM, fontsize=9.5, fontweight="bold", va="center")

        if box is None:
            fig.canvas.draw()
            bbox0 = axes[0].get_position()
            bbox1 = axes[-1].get_position()
            box = (
                int(round(bbox0.x0 * width)),
                int(round(bbox0.x1 * width)),
                int(round((1.0 - bbox0.y1) * height)),
                int(round((1.0 - bbox1.y0) * height)),
            )
        imgs.append(_fig_to_pil(fig))
    return imgs[0], imgs[1], box


def _prerender_error_plot(
    times: np.ndarray,
    telemetry: dict,
    width: int,
    height: int,
    err_color: str,
):
    t0, t1 = float(times[0]), float(times[-1])
    series = telemetry["agg_series"]
    signed = telemetry["agg_signed"]
    unit = telemetry["primary_unit"]
    peak = float(np.max(np.abs(series))) if len(series) else 1.0
    ymax = max(1.0, float(np.ceil(peak * 1.25 * 2.0) / 2.0))
    ymin = -ymax if signed else 0.0

    imgs = []
    box = None
    for bright in (False, True):
        fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        fig.patch.set_facecolor(BG_CARD)
        fig.subplots_adjust(left=0.115, right=0.965, top=0.80, bottom=0.18)
        ax.set_facecolor("#0D1422")

        if signed:
            ax.axhline(0.0, color="#475569", lw=1.0, alpha=0.9)
        else:
            ax.axhline(telemetry["agg_mean"], color="#94A3B8", lw=1.1, ls=":", alpha=0.85)
        ax.fill_between(times, 0.0, series, color=err_color, alpha=0.24 if bright else 0.06)
        ax.plot(times, series, color=err_color, lw=2.0, alpha=0.96 if bright else 0.24)

        ax.set_xlim(t0, t1)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel(f"Error ({unit})", color="#CBD5E1", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=9.0, labelpad=2)
        ax.grid(True, color="#1E293B", lw=0.75, alpha=0.9)
        ax.tick_params(colors="#94A3B8", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#1E293B")
            spine.set_linewidth(0.9)

        fig.text(0.03, 0.91, telemetry["agg_title"], color=TEXT_PRIMARY, fontsize=10.8, fontweight="bold", va="center")
        summary = (
            f"RMSE: {telemetry['agg_rmse']:.2f} {unit}   ·   "
            f"Mean |err|: {telemetry['agg_mean']:.2f} {unit}   ·   "
            f"Max: {telemetry['agg_max']:.2f} {unit}"
        )
        fig.text(0.03, 0.845, summary, color=TEXT_SECONDARY, fontsize=8.5, va="center")

        if box is None:
            fig.canvas.draw()
            bbox = ax.get_position()
            box = (
                int(round(bbox.x0 * width)),
                int(round(bbox.x1 * width)),
                int(round((1.0 - bbox.y1) * height)),
                int(round((1.0 - bbox.y0) * height)),
                ymin,
                ymax,
            )
        imgs.append(_fig_to_pil(fig))
    return imgs[0], imgs[1], box


def render_simple_video(
    output: Path,
    xml_path: Path,
    channels: list[JointChannel],
    recorded: np.ndarray,
    fitted: np.ndarray,
    dt: float,
    fps: int = 25,
    azimuth: float = 105.0,
    elevation: float = -16.0,
    preview_path: Path | None = None,
    preview_frac: float = 0.35,
) -> None:
    """Fast 2-panel side-by-side MP4 (Recorded vs. Fitted) with general joint error footer."""
    width, height = 512, 384
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    options = visual_scene_options(model)
    camera = compute_auto_camera(model, [recorded, fitted], azimuth=azimuth, elevation=elevation)
    model.vis.headlight.ambient[:] = 0.5
    model.vis.headlight.diffuse[:] = 0.85
    font = load_font("medium", 16)
    telemetry = compute_joint_telemetry(channels, recorded, fitted)

    n_samples = len(fitted)
    n_frames = int(np.ceil((n_samples - 1) * dt * fps)) + 1
    frame_indices = (
        [min(n_frames - 1, int(preview_frac * n_frames))]
        if preview_path is not None
        else list(range(n_frames))
    )

    writer = None
    if preview_path is None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"os\.fork\(\) was called", category=RuntimeWarning)
            writer = imageio_ffmpeg.write_frames(
                str(output),
                (width * 2, height + 80),
                fps=fps,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )
            writer.send(None)

    shown_channels = channels[:6]
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for frame in frame_indices:
                i = min(round(frame / (fps * dt)), n_samples - 1)
                canvas = Image.new("RGB", (2 * width, height + 80), "#182028")
                draw = ImageDraw.Draw(canvas)
                for side, (series, label) in enumerate(((recorded, "Recorded"), (fitted, "Fitted model"))):
                    data.qpos[:] = series[i]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    canvas.paste(Image.fromarray(renderer.render()), (side * width, 36))
                    draw.text((side * width + 14, 8), label, font=font, fill="white")
                err_parts = [
                    f"{ch.name} {telemetry['err_disp'][idx][i]:+.2f}{ch.unit}"
                    for idx, ch in enumerate(shown_channels)
                ]
                footer = f"{i * dt:5.2f} s   |   " + "   ".join(err_parts)
                draw.text((14, height + 48), footer, font=font, fill="white")
                if preview_path is not None:
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    canvas.save(preview_path)
                else:
                    writer.send(np.asarray(canvas))
    finally:
        if writer is not None:
            writer.close()


def render_report_video(
    output: Path,
    xml_path: Path,
    channels: list[JointChannel],
    recorded: np.ndarray,
    fitted: np.ndarray,
    dt: float,
    *,
    fps: int = 30,
    title: str = "MJX System Identification",
    clip_label: str = "",
    sim_subtitle: str = "Identified MJX dynamics",
    unidentified: bool = False,
    plot_joint_names: Sequence[str] | None = None,
    azimuth: float = 105.0,
    elevation: float = -16.0,
    preview_path: Path | None = None,
    preview_frac: float = 0.35,
) -> None:
    """Render a 1920x1080 3-panel slide video with universal joint-space telemetry."""
    W, H = 1920, 1080
    panel_w, panel_h = 620, 664
    vp_header_h = 52
    vp_w, vp_h = 616, panel_h - vp_header_h - 4
    panel_y = 74
    panel_xs = [16, 16 + panel_w + 14, 16 + 2 * (panel_w + 14)]

    bot_y, bot_h = 752, 312
    multi_joint = len(channels) > 1
    if multi_joint:
        card1_x, card1_w = 16, 760
        card2_x, card2_w = 790, 614
        card3_x, card3_w = 1418, 486
    else:
        card1_x, card1_w = 16, 1226
        card2_x, card2_w = 1256, 648
        card3_x, card3_w = 0, 0

    err_color = "#F43F5E" if unidentified else COLOR_OVERLAY
    err_pill_bg = "#881337" if unidentified else "#065F46"
    err_pill_txt = "#FFE4E6" if unidentified else "#D1FAE5"
    err_chip_bg = (136, 19, 55, 225) if unidentified else (6, 78, 59, 225)
    err_chip_border = (244, 63, 94, 220) if unidentified else (52, 211, 153, 210)
    ov_accent = "#F43F5E" if unidentified else COLOR_OVERLAY
    ov_pill_bg = "#BE123C" if unidentified else COLOR_OVERLAY_DARK

    m_real = build_styled_model(xml_path, "real")
    m_sim = build_styled_model(xml_path, "sim")
    m_ov = build_styled_model(xml_path, "overlay")
    d_real = mujoco.MjData(m_real)
    d_sim = mujoco.MjData(m_sim)
    d_ov_sim = mujoco.MjData(m_ov)
    d_ov_real = mujoco.MjData(m_ov)

    n_samples = len(fitted)
    times = np.arange(n_samples, dtype=np.float64) * dt
    total_s = float(times[-1]) if n_samples else 0.0
    hz = round(1.0 / dt) if dt > 0 else 0

    telemetry = compute_joint_telemetry(channels, recorded, fitted)
    plot_channels = select_plot_channels(channels, recorded, plot_joint_names, max_plots=3)
    camera = compute_auto_camera(m_real, [recorded, fitted], azimuth=azimuth, elevation=elevation)
    lower, upper = compute_scene_bounds(m_real, [recorded, fitted])
    triad_len = max(0.06, 0.14 * float(np.max(upper - lower)))
    triad_origin = (float(upper[0]) + 0.05 * triad_len, float(upper[1]) + 0.05 * triad_len, 0.005)
    options = visual_scene_options(m_real)
    perturb = mujoco.MjvPerturb()

    jplot_dim, jplot_bright, jplot_box = _prerender_joint_plot(
        times, plot_channels, recorded, fitted, card1_w - 4, bot_h - 4
    )
    eplot_dim, eplot_bright, eplot_box = _prerender_error_plot(
        times, telemetry, card2_w - 4, bot_h - 4, err_color=err_color
    )

    f_title = load_font("bold", 24)
    f_badge = load_font("bold", 14)
    f_sub = load_font("medium", 14)
    f_chip = load_font("medium", 13)
    f_mono_lg = load_font("mono", 17)
    f_mono_sm = load_font("mono", 14)
    f_card_hdr = load_font("bold", 15)
    f_label = load_font("medium", 13)
    f_tiny = load_font("regular", 12)

    n_frames = int(np.ceil(total_s * fps)) + 1
    frame_indices = (
        [min(n_frames - 1, int(preview_frac * n_frames))]
        if preview_path is not None
        else list(range(n_frames))
    )

    writer = None
    if preview_path is None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"os\.fork\(\) was called", category=RuntimeWarning)
            writer = imageio_ffmpeg.write_frames(
                str(output),
                (W, H),
                fps=fps,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )
            writer.send(None)

    unit = telemetry["primary_unit"]
    agg_series = telemetry["agg_series"]
    bar_channels = channels[:10]
    bar_scales = [
        max(1.5, float(np.percentile(np.abs(telemetry["err_disp"][idx]), 99)) * 1.25)
        for idx in range(len(bar_channels))
    ]

    try:
        with (
            mujoco.Renderer(m_real, height=vp_h, width=vp_w) as r_real,
            mujoco.Renderer(m_sim, height=vp_h, width=vp_w) as r_sim,
            mujoco.Renderer(m_ov, height=vp_h, width=vp_w) as r_ov,
        ):
            for frame_idx in frame_indices:
                i = min(round(frame_idx / (fps * dt)), n_samples - 1)
                t_now = i * dt
                frac = t_now / total_s if total_s > 0 else 0.0

                # Panel 1: Real Data
                d_real.qpos[:] = recorded[i]
                mujoco.mj_forward(m_real, d_real)
                r_real.update_scene(d_real, camera=camera, scene_option=options)
                img_real = _draw_viewport_chip(
                    Image.fromarray(r_real.render()),
                    f"Recorded Encoder Replay ({hz} Hz)",
                    f_chip,
                    corner="bl",
                    bg=(15, 23, 42, 200),
                    border_color=(56, 189, 248, 165),
                )

                # Panel 2: MuJoCo Simulation
                d_sim.qpos[:] = fitted[i]
                mujoco.mj_forward(m_sim, d_sim)
                r_sim.update_scene(d_sim, camera=camera, scene_option=options)
                add_world_triad(r_sim.scene, origin=triad_origin, length=triad_len)
                img_sim = _draw_viewport_chip(
                    Image.fromarray(r_sim.render()),
                    "MJX Physics · Continuous Open-Loop",
                    f_chip,
                    corner="bl",
                    bg=(15, 23, 42, 210),
                    border_color=(251, 146, 60, 175),
                )

                # Panel 3: Direct 3D Ghost Overlay
                d_ov_sim.qpos[:] = fitted[i]
                d_ov_real.qpos[:] = recorded[i]
                mujoco.mj_forward(m_ov, d_ov_sim)
                mujoco.mj_forward(m_ov, d_ov_real)
                r_ov.update_scene(d_ov_sim, camera=camera, scene_option=options)
                draw_ghost(r_ov.scene, m_ov, d_ov_real, options, perturb, rgba=(0.14, 0.86, 1.0, 0.40))
                img_ov = _draw_viewport_chip(
                    Image.fromarray(r_ov.render()),
                    "Solid: Simulation  |  Cyan Ghost: Real",
                    f_chip,
                    corner="bl",
                    bg=(15, 23, 42, 210),
                    border_color=err_chip_border,
                )
                err_chip_txt = (
                    f"Δ = {agg_series[i]:+.2f} {unit}"
                    if telemetry["agg_signed"]
                    else f"MAE = {agg_series[i]:.2f} {unit}"
                )
                img_ov = _draw_viewport_chip(
                    img_ov,
                    err_chip_txt,
                    f_mono_sm,
                    corner="br",
                    bg=err_chip_bg,
                    text_color=err_pill_txt,
                    border_color=err_chip_border,
                )

                # Compose 1920x1080 frame
                canvas = Image.new("RGB", (W, H), BG_CANVAS)
                draw = ImageDraw.Draw(canvas)

                # Top bar
                draw.rectangle([0, 0, W, 62], fill=BG_HEADER)
                draw.line([0, 62, W, 62], fill=BORDER_SUBTLE, width=2)
                draw.text((24, 16), title, font=f_title, fill=TEXT_PRIMARY)

                clock_str = f"t = {t_now:5.2f} / {total_s:5.2f} s"
                clock_w = draw.textbbox((0, 0), clock_str, font=f_mono_lg)[2]
                draw.text((W - 24 - clock_w, 21), clock_str, font=f_mono_lg, fill="#E2E8F0")

                clip_tag = f"Trajectory: {clip_label}" if clip_label else ""
                clip_w = draw.textbbox((0, 0), clip_tag, font=f_sub)[2] if clip_tag else 0
                if clip_tag:
                    draw.text((W - 24 - clock_w - 28 - clip_w, 23), clip_tag, font=f_sub, fill=TEXT_SECONDARY)

                badge_txt = "OPEN-LOOP ROLLOUT · NO STATE RESETS"
                badge_w = draw.textbbox((0, 0), badge_txt, font=f_chip)[2] + 22
                bx = W - 24 - clock_w - (28 + clip_w if clip_tag else 0) - 22 - badge_w
                _draw_pill(draw, bx, 19, badge_txt, f_chip, bg_color="#1E293B", text_color="#CBD5E1")

                # 3 Panels
                panels_meta = [
                    (panel_xs[0], "REAL DATA", f"Measured {hz} Hz encoders", COLOR_REAL, COLOR_REAL_DARK, img_real),
                    (panel_xs[1], "MUJOCO SIMULATION", sim_subtitle, COLOR_SIM, COLOR_SIM_DARK, img_sim),
                    (panel_xs[2], "3D DIRECT OVERLAY", "Spatial alignment check", ov_accent, ov_pill_bg, img_ov),
                ]
                for px, badge, subtitle, accent, pill_bg, vp_img in panels_meta:
                    draw.rounded_rectangle(
                        [px, panel_y, px + panel_w, panel_y + panel_h],
                        radius=10,
                        fill=BG_CARD,
                        outline=accent,
                        width=2,
                    )
                    draw.rectangle([px + 2, panel_y + 2, px + panel_w - 2, panel_y + 5], fill=accent)
                    _draw_pill(draw, px + 14, panel_y + 15, badge, f_badge, bg_color=pill_bg)
                    sub_w = draw.textbbox((0, 0), subtitle, font=f_sub)[2]
                    draw.text((px + panel_w - 14 - sub_w, panel_y + 19), subtitle, font=f_sub, fill=TEXT_SECONDARY)
                    canvas.paste(vp_img, (px + 2, panel_y + vp_header_h + 2))

                # Bottom Card 1: Synchronized Joint Trajectories
                draw.rounded_rectangle(
                    [card1_x, bot_y, card1_x + card1_w, bot_y + bot_h],
                    radius=10,
                    fill=BG_CARD,
                    outline=BORDER_SUBTLE,
                    width=2,
                )
                jx0, jx1, jy0, jy1 = jplot_box
                j_cursor = int(round(jx0 + frac * (jx1 - jx0)))
                jplot_comp = jplot_dim.copy()
                if j_cursor > 0:
                    jplot_comp.paste(jplot_bright.crop((0, 0, j_cursor, jplot_bright.height)), (0, 0))
                jd = ImageDraw.Draw(jplot_comp)
                jd.line([j_cursor, jy0, j_cursor, jy1], fill="#F8FAFC", width=2)
                canvas.paste(jplot_comp, (card1_x + 2, bot_y + 2))

                # Bottom Card 2: Aggregate Joint Tracking Error
                draw.rounded_rectangle(
                    [card2_x, bot_y, card2_x + card2_w, bot_y + bot_h],
                    radius=10,
                    fill=BG_CARD,
                    outline=BORDER_SUBTLE,
                    width=2,
                )
                ex0, ex1, ey0, ey1, ey_min, ey_max = eplot_box
                e_cursor = int(round(ex0 + frac * (ex1 - ex0)))
                eplot_comp = eplot_dim.copy()
                if e_cursor > 0:
                    eplot_comp.paste(eplot_bright.crop((0, 0, e_cursor, eplot_bright.height)), (0, 0))
                ed = ImageDraw.Draw(eplot_comp)
                ed.line([e_cursor, ey0, e_cursor, ey1], fill="#F8FAFC", width=2)
                val_norm = (agg_series[i] - ey_min) / max(ey_max - ey_min, 1e-9)
                dot_y = int(round(ey1 - val_norm * (ey1 - ey0)))
                ed.ellipse(
                    [e_cursor - 5, dot_y - 5, e_cursor + 5, dot_y + 5],
                    fill=err_color,
                    outline="#FFFFFF",
                    width=2,
                )
                live_txt = (
                    f"Live: {agg_series[i]:+.2f} {unit}"
                    if telemetry["agg_signed"]
                    else f"Live: {agg_series[i]:.2f} {unit}"
                )
                lw = ed.textbbox((0, 0), live_txt, font=f_mono_sm)[2] + 18
                _draw_pill(
                    ed,
                    eplot_comp.width - lw - 16,
                    12,
                    live_txt,
                    f_mono_sm,
                    bg_color=err_pill_bg,
                    text_color=err_pill_txt,
                    pad_x=9,
                    pad_y=4,
                )
                canvas.paste(eplot_comp, (card2_x + 2, bot_y + 2))

                # Bottom Card 3 (Multi-joint): Live Per-Joint Error Bars
                if multi_joint:
                    draw.rounded_rectangle(
                        [card3_x, bot_y, card3_x + card3_w, bot_y + bot_h],
                        radius=10,
                        fill=BG_CARD,
                        outline=BORDER_SUBTLE,
                        width=2,
                    )
                    draw.text((card3_x + 18, bot_y + 14), "LIVE JOINT ERROR (SIM − REAL)", font=f_card_hdr, fill=TEXT_PRIMARY)
                    row_top = bot_y + 48
                    avail_h = bot_h - 68
                    row_step = min(34, max(22, avail_h // max(len(bar_channels), 1)))
                    bar_left = card3_x + 132
                    bar_right = card3_x + card3_w - 118
                    bar_mid = (bar_left + bar_right) // 2
                    half_w = (bar_right - bar_left) // 2
                    for idx, ch in enumerate(bar_channels):
                        ry = row_top + idx * row_step
                        val = float(telemetry["err_disp"][idx][i])
                        scale = bar_scales[idx]
                        draw.text((card3_x + 18, ry + 2), ch.name[:14], font=f_label, fill="#CBD5E1")
                        draw.rounded_rectangle(
                            [bar_left, ry + 5, bar_right, ry + 15],
                            radius=4,
                            fill="#1E293B",
                        )
                        draw.line([bar_mid, ry + 2, bar_mid, ry + 18], fill="#64748B", width=1)
                        clamped = max(-1.0, min(1.0, val / scale))
                        px_len = int(round(clamped * half_w))
                        if px_len >= 0:
                            draw.rounded_rectangle(
                                [bar_mid, ry + 5, bar_mid + max(2, px_len), ry + 15],
                                radius=3,
                                fill=COLOR_SIM if not unidentified else "#F43F5E",
                            )
                        else:
                            draw.rounded_rectangle(
                                [bar_mid + min(-2, px_len), ry + 5, bar_mid, ry + 15],
                                radius=3,
                                fill=COLOR_REAL if not unidentified else "#F43F5E",
                            )
                        val_str = f"{val:+6.2f} {ch.unit}"
                        draw.text((bar_right + 10, ry + 2), val_str, font=f_tiny, fill=TEXT_PRIMARY)

                if preview_path is not None:
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    canvas.save(preview_path)
                    print(f"Saved preview frame -> {preview_path}", flush=True)
                else:
                    writer.send(np.asarray(canvas))
                    if frame_idx % (fps * 2) == 0 or frame_idx == n_frames - 1:
                        print(f"Rendered frame {frame_idx + 1}/{n_frames} ({t_now:.1f}s / {total_s:.1f}s)", flush=True)
    finally:
        if writer is not None:
            writer.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sysid render", description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--task", choices=available_tasks(), help="Registered task key.")
    src.add_argument("--config", type=Path, help="Path to user Python config file.")
    parser.add_argument("--list-tasks", action="store_true", help="List registered tasks and exit.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to latest fitted checkpoint for the task.")
    parser.add_argument(
        "--style",
        choices=("report", "simple"),
        default="report",
        help="'report' renders 1080p 3-panel + telemetry video; 'simple' renders fast 2-panel side-by-side.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--all", action="store_true", help="Render every recording in train/val/test splits.")
    source.add_argument("--csv", type=Path, help="Render a specific trajectory CSV.")
    parser.add_argument("--output", type=Path, help="Output MP4 path, or output directory with --all.")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds.")
    parser.add_argument("--duration", type=float, default=None, help="Optional clip duration in seconds.")
    parser.add_argument("--joints", nargs="+", help="Joint names to show in the trajectory plot card.")
    parser.add_argument("--azimuth", type=float, default=105.0)
    parser.add_argument("--elevation", type=float, default=-16.0)
    parser.add_argument("--title", type=str, help="Header title for report style.")
    parser.add_argument("--sim-subtitle", type=str, default="Identified MJX dynamics")
    parser.add_argument("--unidentified", action="store_true", help="Use red accent styling for pre-SysID runs.")
    parser.add_argument("--preview", type=Path, help="Render a single preview PNG instead of an MP4.")
    parser.add_argument("--preview-frac", type=float, default=0.35, help="Normalized time for preview frame.")
    args = parser.parse_args(argv)

    if args.list_tasks:
        for key in available_tasks():
            print(key)
        return 0
    if not args.task and not args.config:
        parser.error("Missing required --task or --config (or use --list-tasks).")

    root = Path.cwd()
    task_name, cfg = resolve_task_config(args.task, args.config)
    checkpoint = resolve_checkpoint(cfg, task_name, args.checkpoint, root)
    xml_path = Path(cfg.sim.model_xml)
    if not xml_path.is_absolute():
        xml_path = root / xml_path

    if args.all:
        if args.output and args.output.suffix.lower() == ".mp4":
            parser.error("--all requires an output directory")
        out_dir = args.output or (checkpoint.parent / "playback")
        paths = default_recording_paths(cfg, root, include_train=True)
    else:
        out_dir = checkpoint.parent
        if args.csv is not None:
            paths = [args.csv if args.csv.is_absolute() else (root / args.csv)]
        else:
            defaults = default_recording_paths(cfg, root, include_train=False)
            if not defaults:
                parser.error("No recording configured; pass --csv FILE.")
            paths = [defaults[0]]

    print(f"Checkpoint: {checkpoint}", flush=True)
    replay = Playback(cfg, checkpoint, root)
    channels = observed_channels(replay.model, replay.layout)
    dt = float(cfg.data.dt)
    title = args.title or cfg.experiment.name

    for csv_path in paths:
        output = (
            args.output
            if (not args.all and args.output is not None)
            else out_dir / f"{csv_path.stem}_{args.style}.mp4"
        )
        try:
            measured, simulated = replay.recording(csv_path)
        except InsufficientSamples as exc:
            if not args.all:
                raise
            print(f"Skipping {exc}", flush=True)
            continue

        start_idx = max(0, int(round(args.start / dt)))
        end_idx = (
            min(len(simulated), start_idx + int(round(args.duration / dt)))
            if args.duration is not None
            else len(simulated)
        )
        measured_slice = measured[start_idx:end_idx]
        simulated_slice = simulated[start_idx:end_idx]

        telemetry = compute_joint_telemetry(channels, measured_slice, simulated_slice)
        for ch, rmse_val in zip(channels, telemetry["rmses"]):
            print(f"{ch.name} continuous RMSE: {rmse_val:.3f} {ch.unit}")

        if args.style == "simple":
            render_simple_video(
                output=output,
                xml_path=xml_path,
                channels=channels,
                recorded=measured_slice,
                fitted=simulated_slice,
                dt=dt,
                fps=args.fps,
                azimuth=args.azimuth,
                elevation=args.elevation,
                preview_path=args.preview,
                preview_frac=args.preview_frac,
            )
        else:
            render_report_video(
                output=output,
                xml_path=xml_path,
                channels=channels,
                recorded=measured_slice,
                fitted=simulated_slice,
                dt=dt,
                fps=args.fps,
                title=title,
                clip_label=csv_path.stem,
                sim_subtitle=args.sim_subtitle,
                unidentified=args.unidentified,
                plot_joint_names=args.joints,
                azimuth=args.azimuth,
                elevation=args.elevation,
                preview_path=args.preview,
                preview_frac=args.preview_frac,
            )
        print(args.preview or output, flush=True)
        if args.all:
            jax.clear_caches()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
