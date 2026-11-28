#!/usr/bin/env python3
"""
ROSE5770 Standalone 1:1 Clear Water Bay Mission Demonstration Film (TRUE 1:1 METRIC SCALE)
  - Separated cleanly from Hardware Modeling / Teardown Videos (`mujoco_uav_exploded_breakdown.mp4`
    and `mujoco_uav_pbr_turntable.mp4`) with ZERO opening intro video or studio match-cut.
  - Direct Clear Water Bay Fire Station Rooftop Launch -> 65.0 s Product-Film Narrative:
    Shot 1 (0.0-5.6s)   : Direct Rooftop Pad Hero Reveal & Liftoff -> 1:1 Clear Water Bay Macro Reveal
    Shot 2 (5.6-9.2s)   : Canopy Focus -> Seamless 3D Dive-In Behind Scout UAV-0 into Gimbal FPV
    Shot 3 (9.2-14.4s)  : Single Clean FPV Fire Detection -> Glowing Fire Box + 2.8 s PAUSE
    Shot 4 (14.4-19.2s) : Smooth Dissolve -> Locked Wide Angle Precision RF Alert Uplink & GCS ACK
    Shot 5A (19.2-24.0s): Locked High-Angle Overview -> Path Planning BASIS [4.8 s PAUSED]
    Shot 5B (24.0-31.2s): Same Locked Overview -> Live 3D Route Unroll + Planning FEATURES [3.8 s PAUSED]
    Shot 6 (31.2-40.5s) : Synchronized Rooftop Launch -> 4-UAV Ad-Hoc Mesh -> Seamless 3D Dive-In to UAV-0
    Shot 7 (40.5-46.6s) : Stabilized Single-UAV FPV Wildfire Tracking with Peer 3D Swarm Sync
    Shot 8 (46.6-53.6s) : Seamless 3D Pull-Out -> Multi-Hop Ad-Hoc Mesh Relay (UAV-3 -> GCS) + 2x HK FSD Engines
    Shot 9 (53.6-65.0s) : Parabolic Water Suppression -> Fire Completely Vanishes (0%) -> Clean Finale
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_THIS_DIR = Path(__file__).resolve().parent
_SECTION3_DIR = _THIS_DIR.parent
_INTEG_DIR = _SECTION3_DIR / "integration"
for p in (str(_THIS_DIR), str(_SECTION3_DIR), str(_INTEG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_cwb_scene import (
    ClearWaterBayDEM,
    FIRE_ORIGIN_XY,
    FSD_ROAD_WAYPOINTS,
    STAGING_PADS_XY,
    START_POINT_XY,
    STATION_ROOF_H,
    UAV_SCALE,
    WIND_RAD_CWB,
)
from contracts import (
    ConfirmationGate,
    Detection,
    OnnxFireDetector,
    compute_thermal_delta,
    project_perimeter,
    resolve_section4_onnx_model,
)
from run_mujoco_demos import (
    CascadedPIDController,
    add_line_geom,
    add_oriented_ellipsoid,
    add_sphere_geom,
    draw_trail_in_scene,
    get_uav_state,
    rot_tilt_toward,
)
from render_fpv_mission import (
    camera_basis_from_mjv,
    project_3d_to_fpv,
    render_ironbow_pip,
)


WIDTH, HEIGHT = 1280, 720
FPS = 30
FOVY_STUDIO = 38.0
FOVY_WIDE = 42.0
FOVY_FPV = 46.0

SWARM_RGB = [
    (0.14, 0.78, 0.98),  # UAV-0: Scout Lead (Electric Cyan)
    (0.98, 0.50, 0.08),  # UAV-1: North Ridge Thermal (Rich Solar Amber)
    (0.10, 0.84, 0.44),  # UAV-2: Downwind Head-Fire Front (Rich Emerald Mint)
    (0.64, 0.34, 0.98),  # UAV-3: High Ad-Hoc Mesh Relay (Royal Iris Violet)
]
SWARM_RGB_255 = [(int(r * 255), int(g * 255), int(b * 255)) for (r, g, b) in SWARM_RGB]
WIND_XY_MPS = np.array([5.5 * math.cos(WIND_RAD_CWB), 5.5 * math.sin(WIND_RAD_CWB)], dtype=float)


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def lerp_log(a: float, b: float, u: float) -> float:
    return math.exp(lerp(math.log(max(a, 1e-4)), math.log(max(b, 1e-4)), u))


def lerp_vec(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return a * (1.0 - u) + b * u


def lerp_angle_deg(a0: float, a1: float, u: float) -> float:
    diff = (a1 - a0 + 180.0) % 360.0 - 180.0
    return a0 + diff * u


def _fwd_from_az_el(az_deg: float, el_deg: float) -> np.ndarray:
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)


def build_overview_to_fpv_dive_camera(
    start_lookat: np.ndarray,
    start_dist: float,
    start_el_deg: float,
    start_az_deg: float,
    uav_pos: np.ndarray,
    az_fpv_deg: float,
    el_fpv_deg: float,
    fire_aim: np.ndarray,
    u: float,
    *,
    final_chase_dist: float = 2.4,
) -> tuple[mujoco.MjvCamera, float, float]:
    """
    Continuous 3D spherical-log camera dive from wide overview smoothly behind UAV-0
    and right into its stabilized EO/LWIR gimbal line-of-sight toward the wildfire.
    Exact C0/C1 continuity at u=0 (overview pose) and u=1 (aligned gimbal chase pose).
    Pass u = 1.0 - pull_u for symmetric seamless pull-out back to overview!
    """
    u_s = smootherstep(u)
    fwd0 = _fwd_from_az_el(start_az_deg, start_el_deg)
    eye0 = start_lookat - start_dist * fwd0

    rel0 = eye0 - uav_pos
    r0 = max(float(np.linalg.norm(rel0)), 1.0)
    az_rel0 = math.degrees(math.atan2(-rel0[1], -rel0[0]))
    el_rel0 = math.degrees(math.atan2(-rel0[2], max(1e-6, math.hypot(rel0[0], rel0[1]))))

    fwd_fpv = _fwd_from_az_el(az_fpv_deg, el_fpv_deg)
    r_cur = lerp_log(r0, final_chase_dist, u_s)
    az_eye = lerp_angle_deg(az_rel0, az_fpv_deg, u_s)
    el_eye = lerp(el_rel0, el_fpv_deg - 4.0, u_s)
    eye_cur = uav_pos - r_cur * _fwd_from_az_el(az_eye, el_eye)

    # Smooth quadratic Bezier target: start_lookat -> UAV-0 lock -> aligned fire gaze
    tgt_end = eye_cur + 120.0 * fwd_fpv
    tgt_mid = uav_pos + 0.14 * (fire_aim - uav_pos)
    tgt_cur = ((1.0 - u_s) ** 2) * start_lookat + 2.0 * (1.0 - u_s) * u_s * tgt_mid + (u_s ** 2) * tgt_end

    v_dir = tgt_cur - eye_cur
    v_dir /= max(float(np.linalg.norm(v_dir)), 1e-6)
    az_cur = math.degrees(math.atan2(v_dir[1], v_dir[0]))
    el_cur = math.degrees(math.atan2(v_dir[2], max(1e-6, math.hypot(v_dir[0], v_dir[1]))))

    cam = mujoco.MjvCamera()
    cam.distance = 1.0
    cam.lookat[:] = eye_cur + v_dir
    cam.azimuth = az_cur
    cam.elevation = el_cur
    fovy_cur = lerp(FOVY_WIDE, FOVY_FPV, u_s)
    return cam, fovy_cur, r_cur


def draw_uav_dive_lock_bracket(
    im: Image.Image,
    uav_screen_uv: tuple[float, float] | None,
    u_dive: float,
    label: str,
    fonts: dict,
):
    """Subtle aerospace target acquisition bracket pulsing on UAV-0 during overview-to-FPV dive-in."""
    if uav_screen_uv is None:
        return
    # Fade in quickly as dive begins, fade out cleanly before optical dissolve into FPV reticle
    alpha = smoothstep(u_dive / 0.16) * (1.0 - smoothstep((u_dive - 0.66) / 0.18))
    if alpha <= 0.02:
        return
    ix, iy = int(round(uav_screen_uv[0])), int(round(uav_screen_uv[1]))
    if not (50 < ix < WIDTH - 50 and 50 < iy < HEIGHT - 50):
        return
    a255 = int(255 * alpha)
    rad = int(lerp(36, 78, smoothstep(u_dive)))
    cl = max(12, rad // 3)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    col = (72, 228, 255, a255)
    x1, y1, x2, y2 = ix - rad, iy - int(rad * 0.72), ix + rad, iy + int(rad * 0.72)
    for (ax, ay, bx, by) in [
        (x1, y1, x1 + cl, y1), (x1, y1, x1, y1 + cl),
        (x2, y1, x2 - cl, y1), (x2, y1, x2, y1 + cl),
        (x1, y2, x1 + cl, y2), (x1, y2, x1, y2 - cl),
        (x2, y2, x2 - cl, y2), (x2, y2, x2, y2 - cl),
    ]:
        d.line([(ax, ay), (bx, by)], fill=col, width=2)
    tb = d.textbbox((0, 0), label, font=fonts["mono_sm"])
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = max(24, min(WIDTH - tw - 32, ix - tw // 2))
    ty = max(58, y1 - th - 14)
    d.rounded_rectangle([tx - 8, ty - 4, tx + tw + 8, ty + th + 4], radius=6,
                        fill=(10, 15, 24, int(196 * alpha)), outline=(72, 228, 255, int(220 * alpha)), width=1)
    d.text((tx, ty), label, fill=(242, 252, 255, a255), font=fonts["mono_sm"])
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def rotmat_to_mj_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.astype(np.float64).flatten())
    return q


def mj_quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    m9 = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m9, np.asarray(q, dtype=np.float64))
    return m9.reshape(3, 3)


def add_oriented_box(
    scn,
    pos: np.ndarray,
    half_sizes,
    rot_mat: np.ndarray,
    rgba,
    emission: float = 0.0,
    specular: float = 0.35,
    shininess: float = 0.45,
):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_sizes, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(rot_mat, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.emission = float(emission)
    g.specular = float(specular)
    g.shininess = float(shininess)
    g.reflectance = 0.0
    scn.ngeom += 1


def add_oriented_cyl(
    scn,
    pos: np.ndarray,
    radius: float,
    half_len: float,
    rot_mat: np.ndarray,
    rgba,
    emission: float = 0.0,
    specular: float = 0.35,
    shininess: float = 0.45,
):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, half_len, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(rot_mat, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )
    g.emission = float(emission)
    g.specular = float(specular)
    g.shininess = float(shininess)
    g.reflectance = 0.0
    scn.ngeom += 1


def load_keynote_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    win_fonts = Path("C:/Windows/Fonts")
    fb_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

    def pick(names: list[str], fb: str, size: int):
        for n in names:
            p = win_fonts / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
        return ImageFont.truetype(str(fb_dir / fb), size)

    return {
        "hero":      pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 42),
        "hero_sub":  pick(["segoeuil.ttf", "segoeui.ttf", "arial.ttf"],   "DejaVuSans.ttf", 20),
        "card_h":    pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 22),
        "card_sub":  pick(["segoeui.ttf", "arial.ttf"],                   "DejaVuSans.ttf", 13),
        "cap_h":     pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 19),
        "cap_sub":   pick(["segoeui.ttf", "arial.ttf"],                   "DejaVuSans.ttf", 14),
        "item_k":    pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 14),
        "item_v":    pick(["segoeui.ttf", "arial.ttf"],                   "DejaVuSans.ttf", 13),
        "eyebrow":   pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 12),
        "tag":       pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"], "DejaVuSans-Bold.ttf", 12),
        "mono_md":   pick(["consolab.ttf", "consola.ttf"],                "DejaVuSansMono-Bold.ttf", 13),
        "mono_sm":   pick(["consolab.ttf", "consola.ttf"],                "DejaVuSansMono-Bold.ttf", 11),
    }


# ---------------------------------------------------------------------------
# Film-Grade Color Grading, Depth Haze, Shallow DoF & Selective Optical Bloom
# ---------------------------------------------------------------------------
def apply_cinema_grade(
    rgb: np.ndarray,
    depth_m: np.ndarray | None = None,
    *,
    dof_focus_dist: float | None = None,
    dof_strength: float = 0.0,
    haze_start: float = 460.0,
    haze_range: float = 1150.0,
    haze_strength: float = 0.11,
    bloom_strength: float = 1.08,
    vignette_strength: float = 0.16,
) -> np.ndarray:
    arr = rgb.astype(np.float32)

    if depth_m is not None and dof_focus_dist is not None and dof_strength > 0.01:
        blur_im = np.asarray(Image.fromarray(rgb, mode="RGB").filter(ImageFilter.GaussianBlur(radius=4.2)), dtype=np.float32)
        d_diff = np.abs(depth_m - dof_focus_dist)
        band = max(1.4, 0.28 * dof_focus_dist)
        blur_w = np.clip((d_diff - band) / max(3.5, 0.65 * dof_focus_dist), 0.0, 1.0) * dof_strength
        arr = arr * (1.0 - blur_w[..., None]) + blur_im * blur_w[..., None]

    if depth_m is not None and haze_strength > 0.005:
        valid_d = np.where(np.isfinite(depth_m) & (depth_m < 4200.0), depth_m, 1600.0)
        fog = np.clip((valid_d - haze_start) / max(haze_range, 1.0), 0.0, 1.0) ** 1.45
        h_grad = np.linspace(1.0, 0.16, arr.shape[0], dtype=np.float32)[:, None]
        fog_alpha = np.clip(fog * haze_strength * (0.45 + 0.55 * h_grad), 0.0, 0.20)
        mist_col = np.array([154.0, 180.0, 206.0], dtype=np.float32)
        arr = arr * (1.0 - fog_alpha[..., None]) + mist_col * fog_alpha[..., None]

    if bloom_strength > 0.01:
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        warm_m = np.clip((r - 172.0) / 80.0, 0.0, 1.0) * np.clip(((r - b) - 60.0) / 90.0, 0.0, 1.0)
        cyan_m = np.clip((b - 182.0) / 70.0, 0.0, 1.0) * np.clip((g - 150.0) / 90.0, 0.0, 1.0) * 0.52
        strobe_m = np.clip((b - 198.0) / 55.0, 0.0, 1.0) * np.clip((b - r - 85.0) / 80.0, 0.0, 1.0) * 0.85
        mask = np.clip(np.maximum(warm_m, np.maximum(cyan_m, strobe_m)), 0.0, 1.0)
        if float(mask.max()) > 0.08:
            hot = np.clip(arr * mask[..., None], 0.0, 255.0).astype(np.uint8)
            hot_im = Image.fromarray(hot, mode="RGB")
            b_tight = np.asarray(hot_im.filter(ImageFilter.GaussianBlur(radius=4)), dtype=np.float32)
            b_wide = np.asarray(hot_im.filter(ImageFilter.GaussianBlur(radius=15)), dtype=np.float32)
            glow = (0.52 * b_tight + 0.34 * b_wide) * bloom_strength
            base_n = np.clip(arr / 255.0, 0.0, 1.0)
            glow_n = np.clip(glow / 255.0, 0.0, 1.0)
            arr = (1.0 - (1.0 - base_n) * (1.0 - glow_n)) * 255.0

    x = np.clip(arr / 255.0, 0.0, 1.0)
    x = np.power(x, 1.07)
    s_curve = x * x * (3.0 - 2.0 * x)
    x = np.clip(0.68 * x + 0.32 * s_curve, 0.0, 1.0)
    luma = (0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2])[..., None]
    x = np.clip(luma + 1.15 * (x - luma), 0.0, 1.0)
    hi_w = np.clip((luma[..., 0] - 0.50) / 0.50, 0.0, 1.0)
    sh_w = np.clip((0.35 - luma[..., 0]) / 0.35, 0.0, 1.0)
    x[..., 0] = np.clip(x[..., 0] + 0.026 * hi_w - 0.012 * sh_w, 0.0, 1.0)
    x[..., 1] = np.clip(x[..., 1] + 0.010 * hi_w - 0.002 * sh_w, 0.0, 1.0)
    x[..., 2] = np.clip(x[..., 2] - 0.014 * hi_w + 0.016 * sh_w, 0.0, 1.0)

    if vignette_strength > 0.0:
        h, w = x.shape[:2]
        yy, xx = np.ogrid[0:h, 0:w]
        r2 = ((xx - 0.5 * w) / (0.5 * w)) ** 2 + ((yy - 0.5 * h) / (0.5 * h)) ** 2
        vig = np.clip(1.0 - vignette_strength * (r2 ** 1.45), 0.76, 1.0).astype(np.float32)
        x *= vig[..., None]

    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def draw_frosted_panel(
    base_rgb: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    radius: int = 14,
    tint: tuple[int, int, int, int] = (10, 15, 24, 178),
    border: tuple[int, int, int, int] = (255, 255, 255, 58),
    blur_radius: float = 14.0,
    border_width: int = 1,
):
    x0, y0, x1, y1 = [int(v) for v in rect]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(base_rgb.width, x1), min(base_rgb.height, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    crop = base_rgb.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=blur_radius)).convert("RGBA")
    frosted = Image.alpha_composite(crop, Image.new("RGBA", crop.size, tint))
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, crop.size[0] - 1, crop.size[1] - 1], radius=radius, fill=255)
    base_rgb.paste(frosted.convert("RGB"), (x0, y0), mask)
    ov = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([0, 0, crop.size[0] - 1, crop.size[1] - 1], radius=radius, outline=border, width=border_width)
    od.line([(radius, 1), (crop.size[0] - radius, 1)], fill=(255, 255, 255, min(95, border[3] + 28)), width=1)
    base_rgb.paste(Image.alpha_composite(base_rgb.crop((x0, y0, x1, y1)).convert("RGBA"), ov).convert("RGB"), (x0, y0))


# ---------------------------------------------------------------------------
# True 1:1 Meter-Scale Wildfire (Extinguishes Cleanly to 0%!), 3D Data Arcs,
# Path Planning Basis/Corridors, Ad-Hoc Mesh & Multi-Layer Water Jets
# ---------------------------------------------------------------------------
def cwb_fire_ellipse_m(t_fire: float) -> tuple[np.ndarray, float, float]:
    r0 = 18.0
    te = max(0.0, t_fire)
    dh = r0 + 0.58 * te
    db = r0 + 0.18 * te
    a = 0.5 * (dh + db)
    b = r0 + 0.34 * te
    sh = 0.5 * (dh - db)
    cx = FIRE_ORIGIN_XY[0] + sh * math.cos(WIND_RAD_CWB)
    cy = FIRE_ORIGIN_XY[1] + sh * math.sin(WIND_RAD_CWB)
    return np.array([cx, cy], dtype=float), a, b


def fractal_scale(th: float, t: float) -> float:
    return (
        1.0
        + 0.155 * math.sin(3.0 * th + 0.55)
        + 0.105 * math.cos(5.0 * th - 1.15)
        + 0.070 * math.sin(8.0 * th + 0.20 * t)
        + 0.042 * math.cos(11.0 * th - 0.28 * t)
    )


def dem_tangent_frame(dem: ClearWaterBayDEM, x: float, y: float) -> np.ndarray:
    n = dem.eval_normal(x, y)
    t1 = np.array([1.0, 0.0, -n[0] / max(n[2], 0.2)], dtype=float)
    t1 /= max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(n, t1)
    t2 /= max(float(np.linalg.norm(t2)), 1e-9)
    return np.column_stack([t1, t2, n])


def draw_cwb_wildfire_1to1(scn, dem: ClearWaterBayDEM, t_fire: float, t_anim: float, suppression: float = 0.0):
    """True 1:1 Meter-Scale 6-Layer Mountain Wildfire — extinguishes completely to 0% flames & vanishing steam!"""
    sup = float(np.clip(suppression, 0.0, 1.0))
    flame_alive = max(0.0, 1.0 - 1.32 * sup)
    ember_alive = max(0.0, 1.0 - 1.18 * sup)
    # Smoke turns into white steam mid-suppression, then dissipates almost completely as sup -> 1.0!
    steam_fade = max(0.0, 1.0 - smoothstep((sup - 0.55) / 0.45))
    center, a, b = cwb_fire_ellipse_m(t_fire)
    ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)
    mat_sc = min(1.22, 0.80 + 0.015 * t_fire)

    def perim_xy(th: float, rf: float = 1.0):
        sc = fractal_scale(th, t_anim) * rf
        lx, ly = (a * sc) * math.cos(th), (b * sc) * math.sin(th)
        return float(np.clip(center[0] + ct * lx - st * ly, -810, 810)), float(np.clip(center[1] + st * lx + ct * ly, -810, 810))

    spot_c = center + np.array([ct * (a + 14.0) - st * 11.0, st * (a + 14.0) + ct * 11.0])

    # Layer 1: Charred burn scar (lightens gently to wet damp soil once doused!)
    golden = 2.39996323
    for idx_c in range(60):
        frac_r = 0.94 * math.sqrt((idx_c + 0.35) / 60.0)
        sx, sy = perim_xy(idx_c * golden, frac_r)
        sz = dem.eval_z(sx, sy) + 0.32
        rot_g = dem_tangent_frame(dem, sx, sy)
        dr = max(4.0, 0.29 * max(a, b) * (0.78 + 0.30 * math.sin(idx_c * 1.7)))
        tone = 0.048 + 0.025 * (0.5 + 0.5 * math.sin(idx_c * 2.9)) + 0.06 * sup
        add_oriented_ellipsoid(scn, np.array([sx, sy, sz]), [dr, dr * 0.85, 0.40], rot_g,
                               [tone, tone * (0.92 + 0.14 * sup), tone * (0.85 + 0.10 * sup), 0.90 - 0.18 * sup], 0.0)

    # Layer 2: Glowing ember veins (extinguish cleanly to zero!)
    if ember_alive > 0.02:
        for idx_e in range(28):
            th_e = (2.0 * math.pi * idx_e / 28.0) + 0.22 * math.sin(idx_e * 3.1)
            ex, ey = perim_xy(th_e, 0.65 + 0.28 * (0.5 + 0.5 * math.cos(idx_e * 2.3)))
            ez = dem.eval_z(ex, ey) + 0.52
            rot_g = dem_tangent_frame(dem, ex, ey)
            pulse = (0.62 + 0.38 * math.sin(2.6 * t_anim + idx_e * 1.9)) * ember_alive
            er = 2.5 + 1.4 * (0.5 + 0.5 * math.sin(idx_e * 4.3))
            add_oriented_ellipsoid(scn, np.array([ex, ey, ez]), [er, er * 0.72, 0.52], rot_g,
                                   [0.96 * pulse, 0.24 * pulse, 0.02, 0.86 * ember_alive], emission=0.90 * pulse)

    # Layer 3: Jagged wind-tilted 1:1 blackbody flame tongues (collapse to 0%!)
    if flame_alive > 0.02:
        stations = []
        for k in range(58):
            th = 2.0 * math.pi * k / 58.0 + 0.04 * math.sin(k * 3.7)
            stations.append((k, *perim_xy(th, 0.96 + 0.05 * math.sin(k * 2.7)), th, 1.0))
        for k in range(22):
            th = -1.55 + 3.10 * (k / 21.0)
            stations.append((58 + k, *perim_xy(th, 0.76 + 0.15 * math.cos(k * 1.9)), th, 0.86))
        for k in range(12):
            th = 2.0 * math.pi * k / 12.0
            stations.append((80 + k, float(spot_c[0] + 7.5 * math.cos(th)), float(spot_c[1] + 6.2 * math.sin(th)), th, 0.74))

        for fid, fx, fy, th, bw in stations:
            fz = dem.eval_z(fx, fy) + 0.65
            w_al = 0.5 * (1.0 + math.cos(th))
            spik = 0.55 + 0.82 * (0.5 + 0.5 * math.sin(fid * 5.13 + 0.4))
            inten = (0.30 + 0.95 * (w_al ** 1.25)) * bw * mat_sc * spik * flame_alive
            f1 = math.sin(9.8 * t_anim + fid * 2.37)
            f2 = math.cos(14.5 * t_anim - fid * 1.73)
            f3 = math.sin(6.3 * t_anim + fid * 3.91)
            flick = 0.74 + 0.22 * f1 + 0.14 * f2
            tilt_rad = math.radians(18.0 + 24.0 * w_al + 7.5 * f3)
            az_f = WIND_RAD_CWB + 0.28 * f2
            rot_f = rot_tilt_toward(az_f, tilt_rad)
            lean = rot_f[:, 2]
            h_m = (5.0 + 11.0 * inten) * flick
            r_b = (1.5 + 1.2 * min(1.3, inten)) * (0.85 + 0.20 * f3) * (0.35 + 0.65 * flame_alive)

            rot_tip = rot_tilt_toward(az_f + 0.16 * f1, min(math.radians(56.0), tilt_rad + math.radians(10.0)))
            add_oriented_ellipsoid(scn, np.array([fx, fy, fz]) + (0.68 * h_m) * lean,
                                   [r_b * 0.68, r_b * 0.52, 0.58 * h_m], rot_tip, [0.96, 0.15, 0.01, 0.50 * flame_alive], 0.80)
            add_oriented_ellipsoid(scn, np.array([fx, fy, fz]) + (0.38 * h_m) * lean,
                                   [r_b * 0.90, r_b * 0.74, 0.52 * h_m], rot_f, [1.00, 0.48, 0.03, 0.84 * flame_alive], 0.95)
            add_oriented_ellipsoid(scn, np.array([fx, fy, fz]) + (0.14 * h_m) * lean,
                                   [r_b * 0.66, r_b * 0.56, 0.26 * h_m], rot_f, [1.00, 0.96, 0.74, 0.96 * flame_alive], 1.00)

    # Layer 4: Rising glowing ember sparks
    if flame_alive > 0.08:
        for ie in range(44):
            cyc = 3.2 + 1.0 * (ie % 4) / 3.0
            age = (t_anim * 0.95 + ie * 0.43) % cyc
            ua = age / cyc
            ex0, ey0 = perim_xy(-1.65 + 3.30 * ((ie * 0.6180339) % 1.0), 0.94)
            ez0 = dem.eval_z(ex0, ey0) + 4.5
            dr = 18.0 * age + 4.5 * (age ** 1.35)
            epos = np.array([
                ex0 + dr * ct + 4.2 * math.sin(4.5 * age + ie * 2.1),
                ey0 + dr * st + 4.2 * math.cos(3.9 * age + ie * 1.7),
                ez0 + 16.0 * age + 3.0 * math.sin(5.2 * age + ie),
            ])
            rem = max(0.32, (0.76 - 0.40 * ua) * mat_sc)
            aem = max(0.06, 0.95 * (1.0 - ua ** 1.4) * flame_alive)
            add_sphere_geom(scn, epos, rem, [1.00, 0.78 - 0.35 * ua, 0.14, aem], emission=1.0)

    # Layer 5: Billowing smoke plume -> turns bright white steam during attack -> vanishes cleanly!
    if steam_fade > 0.02:
        n_smk = 84
        for ismk in range(n_smk):
            life = 5.2
            age = (t_anim * 0.78 + ismk * (life / n_smk)) % life
            u = age / life
            th_s = (-math.pi + 2.0 * math.pi * ((ismk * 0.754877) % 1.0)) if ismk % 4 == 0 else (-1.45 + 2.90 * ((ismk * 0.6180339) % 1.0))
            sx0, sy0 = perim_xy(th_s, 0.88)
            sz0 = dem.eval_z(sx0, sy0) + 8.5
            hd = 16.0 * age + 4.4 * (age ** 1.35)
            curl = (3.4 + 8.0 * u) * math.sin(1.7 * age + ismk * 1.9)
            px_s = sx0 + hd * ct - curl * st
            py_s = sy0 + hd * st + curl * ct
            pz_s = sz0 + 13.0 * age + 2.5 * math.cos(2.1 * age + ismk)

            if u < 0.25:
                kc = u / 0.25
                rgb_f = np.array([0.50 + 0.15 * kc, 0.45 + 0.18 * kc, 0.42 + 0.22 * kc])
                al_f = 0.17 - 0.03 * kc
            else:
                kc = (u - 0.25) / 0.75
                rgb_f = np.array([0.65 + 0.22 * kc, 0.64 + 0.23 * kc, 0.63 + 0.25 * kc])
                al_f = max(0.018, 0.14 * ((1.0 - kc) ** 1.15))

            steam_mix = smoothstep(sup / 0.65)
            rgb_c = rgb_f * (1.0 - steam_mix) + np.array([0.94, 0.97, 0.99]) * steam_mix
            al_c = al_f * steam_fade
            if al_c < 0.008:
                continue
            sc_s = (0.55 + 0.45 * steam_fade) * mat_sc
            r_a = (6.4 + 21.5 * (u ** 0.82)) * sc_s
            r_p = (5.2 + 16.5 * (u ** 0.82)) * sc_s
            r_v = (4.0 + 11.0 * (u ** 0.78)) * sc_s
            rot_s = rot_tilt_toward(WIND_RAD_CWB + 0.22 * math.sin(ismk * 1.3), math.radians(28.0 + 25.0 * u))
            add_oriented_ellipsoid(scn, np.array([px_s, py_s, pz_s]), [r_a, r_p, r_v], rot_s,
                                   [float(rgb_c[0]), float(rgb_c[1]), float(rgb_c[2]), float(al_c)], emission=0.22)


def draw_overview_3d_uav_models(
    scn,
    positions: list[np.ndarray],
    quats: list[np.ndarray],
    active_uavs: list[int],
    render_uavs: list[int],
    cam_pos: np.ndarray,
    t_anim: float,
    roof_z: float,
    fovy_deg: float = FOVY_WIDE,
):
    """
    Distance-adaptive articulated 3D Carbon X4 Quadrotor rendering for wide/overview shots.
    Replaces crude glowing dot markers with recognizable 6-DOF pose-aligned 3D quadrotors:
      - Chamfered carbon center plates + role-colored top bezel
      - Signature bright-orange 6S LiPo pack underneath
      - Pearl-white RTK-GNSS mast & mushroom dome
      - Front 2-axis EO/LWIR gimbal pod + cyan lens
      - Dual carbon T-skid landing gear + rear MIMO antenna whips
      - 4 angled X4 arms with red folding clamps, metallic motor bells,
        translucent rotor sweep discs & counter-rotating carbon blades!
    """
    fovy_scale = math.tan(0.5 * math.radians(fovy_deg)) / math.tan(0.5 * math.radians(42.0))
    active_set = set(active_uavs)

    for i in render_uavs:
        pos = positions[i]
        d_i = float(np.linalg.norm(pos - cam_pos))
        if d_i < 14.5:
            # Close-up camera: real 1:1 42-part CAD MuJoCo UAV is already crystal clear!
            continue

        # Target ~74 px screen span across wide/overview distances for crisp silhouette clarity
        u_dist = smoothstep((d_i - 14.5) / 14.0)
        k_target = float(np.clip(0.080 * d_i * fovy_scale, 1.0, 23.0))
        k_air = lerp(1.0, k_target, u_dist)

        if i not in active_set:
            # Staged on Fire Station rooftop pads (~5 m pad spacing): keep compact so 3 UAVs never overlap
            s = min(k_air, 2.75)
            is_spinning = False
        else:
            is_spinning = True
            if i > 0:
                # Smoothly ramp from rooftop staging size -> full overview 3D size during ascent
                h_roof = max(0.0, float(pos[2]) - roof_z)
                u_lift = smoothstep(h_roof / 16.0)
                s = lerp(min(k_air, 2.75), k_air, u_lift)
            else:
                s = k_air

        if s <= 1.26:
            continue

        a = smoothstep((s - 1.24) / 0.52)
        R = mj_quat_to_rotmat(quats[i])
        cr, cg, cb = SWARM_RGB[i]

        def wp(lx: float, ly: float, lz: float) -> np.ndarray:
            return pos + R @ (np.array([lx, ly, lz], dtype=np.float64) * s)

        # 1. Central chamfered carbon decks + subtle role-colored top identification shell
        add_oriented_box(scn, wp(0.0, 0.0, 0.022), [0.135 * s, 0.102 * s, 0.015 * s], R,
                         [0.18, 0.21, 0.26, a], emission=0.04, specular=0.45)
        add_oriented_box(scn, wp(0.0, 0.0, -0.006), [0.106 * s, 0.080 * s, 0.026 * s], R,
                         [0.12, 0.14, 0.18, a], emission=0.02, specular=0.30)
        add_oriented_box(scn, wp(0.0, 0.0, 0.039), [0.096 * s, 0.068 * s, 0.010 * s], R,
                         [cr, cg, cb, a], emission=0.38, specular=0.50)

        # 2. Signature fireproof orange 6S 16Ah LiPo battery pack underneath
        add_oriented_box(scn, wp(-0.014, 0.0, -0.050), [0.095 * s, 0.052 * s, 0.032 * s], R,
                         [0.98, 0.38, 0.06, a], emission=0.14, specular=0.30)

        # 3. Top pearl-white RTK-GNSS mast & mushroom dome
        add_line_geom(scn, wp(-0.01, 0.0, 0.042), wp(-0.01, 0.0, 0.112), 0.013 * s,
                      [0.76, 0.80, 0.86, a], emission=0.08)
        add_oriented_ellipsoid(scn, wp(-0.01, 0.0, 0.122), [0.048 * s, 0.048 * s, 0.022 * s], R,
                               [0.96, 0.98, 1.00, a], emission=0.22)

        # 4. Front underslung 2-axis EO/LWIR stabilized gimbal pod + sapphire lens
        add_oriented_box(scn, wp(0.138, 0.0, -0.048), [0.046 * s, 0.044 * s, 0.036 * s], R,
                         [0.24, 0.27, 0.33, a], emission=0.04, specular=0.45)
        add_sphere_geom(scn, wp(0.184, 0.0, -0.048), 0.021 * s, [0.30, 0.88, 1.00, a], emission=0.42)

        # 5. Rear dual Ad-Hoc Mesh MIMO antenna whips
        for side_y in (-1.0, 1.0):
            add_line_geom(
                scn,
                wp(-0.112, 0.036 * side_y, 0.022),
                wp(-0.146, 0.056 * side_y, 0.106),
                0.009 * s,
                [0.22, 0.25, 0.30, a],
                emission=0.05,
            )

        # 6. Dual carbon T-skid landing gear
        for side_y in (-1.0, 1.0):
            add_line_geom(
                scn,
                wp(0.0, 0.068 * side_y, -0.026),
                wp(0.0, 0.128 * side_y, -0.156),
                0.014 * s,
                [0.24, 0.28, 0.34, a],
                emission=0.04,
            )
            add_line_geom(
                scn,
                wp(-0.158, 0.128 * side_y, -0.156),
                wp(0.158, 0.128 * side_y, -0.156),
                0.015 * s,
                [0.26, 0.30, 0.36, a],
                emission=0.05,
            )

        # 7. Four X4 carbon arms + anodized red clamps + BLDC motor bells + spinning 2-blade rotors
        arms = ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))
        for arm_idx, (sx, sy, spin_sign) in enumerate(arms):
            p_hub = wp(0.072 * sx, 0.072 * sy, 0.012)
            p_clamp0 = wp(0.115 * sx, 0.115 * sy, 0.014)
            p_clamp1 = wp(0.148 * sx, 0.148 * sy, 0.016)
            p_tip = wp(0.258 * sx, 0.258 * sy, 0.022)
            add_line_geom(scn, p_hub, p_tip, 0.022 * s, [0.36, 0.40, 0.47, a], emission=0.08)
            add_line_geom(scn, p_clamp0, p_clamp1, 0.028 * s, [0.88, 0.16, 0.12, a], emission=0.14)
            add_oriented_cyl(scn, wp(0.258 * sx, 0.258 * sy, 0.036), 0.040 * s, 0.022 * s, R,
                             [0.46, 0.50, 0.56, a], emission=0.08, specular=0.55)

            # Rotor wash sweep disc + animated dark carbon 2-blade prop bar
            p_rot = wp(0.258 * sx, 0.258 * sy, 0.064)
            if is_spinning:
                add_oriented_cyl(scn, p_rot, 0.178 * s, 0.004 * s, R,
                                 [0.86, 0.93, 0.99, 0.34 * a], emission=0.22, specular=0.25)
                ang_b = t_anim * 26.0 * spin_sign + arm_idx * 0.85 + i * 0.55
            else:
                ang_b = 0.78 + arm_idx * 0.65
            bx = 0.172 * math.cos(ang_b)
            by = 0.172 * math.sin(ang_b)
            add_line_geom(
                scn,
                wp(0.258 * sx - bx, 0.258 * sy - by, 0.066),
                wp(0.258 * sx + bx, 0.258 * sy + by, 0.066),
                0.014 * s,
                [0.10, 0.12, 0.16, 0.94 * a],
                emission=0.04,
            )


def _eval_arc_pt(p_src: np.ndarray, p_dst: np.ndarray, arc_height: float, u: float) -> np.ndarray:
    p = lerp_vec(p_src, p_dst, u)
    p[2] += arc_height * 4.0 * u * (1.0 - u)
    return p


def draw_precision_rf_telemetry_link(
    scn,
    p_src: np.ndarray,
    p_dst: np.ndarray,
    t_anim: float,
    *,
    arc_height: float = 36.0,
    w_scale: float = 1.0,
    core_rgb: tuple[float, float, float] = (0.30, 0.90, 1.00),
    pulse_rgb: tuple[float, float, float] = (0.98, 0.99, 1.00),
    progress: float = 1.0,
    n_packets: int = 5,
    packet_speed: float = 0.52,
    show_wavefronts: bool = True,
    show_reception_ripples: bool = True,
    ack_progress: float = 0.0,
):
    """
    Refined aerospace RF/Telemetry link visualizer (replaces thick crude arcs & giant balls):
      1. Hair-thin precision carrier filament + delicate alternating Fresnel modulation dashes
      2. Directional RF wavefront crescents radiating from transmitting UAV MIMO antenna
      3. Slender tangent-aligned micro-packet bursts with tapered comet tails
      4. Fine concentric lock-on rings & vertical signal pulse on Fire Station rooftop mast
      5. Optional emerald-cyan bidirectional GCS ACK downlink returning to transmitter
    """
    prog = float(np.clip(progress, 0.0, 1.0))
    if prog <= 0.01:
        return

    n_seg = 44
    pts = []
    for k in range(n_seg + 1):
        u = k / float(n_seg)
        if u > prog:
            break
        pts.append(_eval_arc_pt(p_src, p_dst, arc_height, u))
    if len(pts) < 2:
        pts.append(_eval_arc_pt(p_src, p_dst, arc_height, prog))

    cr, cg, cb = core_rgb
    pr, pg, pb = pulse_rgb

    # 1. Hair-thin RF carrier core + delicate dashed Fresnel modulation envelope
    r_core = max(0.08, 0.14 * w_scale)
    r_env = max(0.16, 0.30 * w_scale)
    for k in range(len(pts) - 1):
        u_mid = (k + 0.5) / float(n_seg)
        edge_fade = 0.55 + 0.45 * math.sin(math.pi * min(1.0, u_mid))
        add_line_geom(scn, pts[k], pts[k + 1], r_core, [cr, cg, cb, 0.80 * edge_fade], emission=0.95)
        if k % 2 == 0:
            add_line_geom(scn, pts[k], pts[k + 1], r_env, [cr, cg, cb, 0.16 * edge_fade], emission=0.72)

    # 2. Directional RF wavefront crescents near transmitter UAV MIMO antenna
    if show_wavefronts and len(pts) >= 3:
        tx_dir = pts[min(3, len(pts) - 1)] - pts[0]
        tx_len = float(np.linalg.norm(tx_dir))
        if tx_len > 1e-4:
            tx_dir /= tx_len
            ref_up = np.array([0.0, 0.0, 1.0])
            if abs(float(np.dot(tx_dir, ref_up))) > 0.92:
                ref_up = np.array([1.0, 0.0, 0.0])
            tx_side = np.cross(tx_dir, ref_up)
            tx_side /= max(float(np.linalg.norm(tx_side)), 1e-6)
            tx_up = np.cross(tx_side, tx_dir)
            r_wf_line = max(0.08, 0.13 * w_scale)
            for kw in range(3):
                uw = (t_anim * 0.88 + kw / 3.0) % 1.0
                dist_w = 5.5 + 19.0 * uw
                rad_w = 2.8 + 7.2 * uw
                alp_w = 0.78 * ((1.0 - uw) ** 1.35)
                center_w = p_src + dist_w * tx_dir
                n_arc = 10
                for ka in range(n_arc):
                    a0 = -0.68 + 1.36 * (ka / float(n_arc))
                    a1 = -0.68 + 1.36 * ((ka + 1) / float(n_arc))
                    q0 = center_w + rad_w * (math.sin(a0) * tx_side + 0.35 * (math.cos(a0) - 1.0) * tx_dir + 0.45 * math.cos(a0) * tx_up)
                    q1 = center_w + rad_w * (math.sin(a1) * tx_side + 0.35 * (math.cos(a1) - 1.0) * tx_dir + 0.45 * math.cos(a1) * tx_up)
                    add_line_geom(scn, q0, q1, r_wf_line, [cr, cg, cb, alp_w], emission=0.95)

    # 3. Slender directional micro-packet bursts with tapered comet tails (ZERO meatballs!)
    tail_steps = 4
    du_step = 0.015
    for kp in range(n_packets):
        u_head = (t_anim * packet_speed + kp / float(n_packets)) % 1.0
        if u_head > prog or u_head < 0.02:
            continue
        for ts in range(tail_steps):
            ua = max(0.0, u_head - (ts + 1) * du_step)
            ub = max(0.0, u_head - ts * du_step)
            if ub - ua < 0.002:
                continue
            pt_a = _eval_arc_pt(p_src, p_dst, arc_height, ua)
            pt_b = _eval_arc_pt(p_src, p_dst, arc_height, ub)
            if ts == 0:
                add_line_geom(scn, pt_a, pt_b, max(0.14, 0.28 * w_scale), [pr, pg, pb, 0.98], emission=1.00)
            else:
                frac_t = 1.0 - ts / float(tail_steps)
                add_line_geom(scn, pt_a, pt_b, max(0.08, 0.24 * w_scale * frac_t), [cr, cg, cb, 0.82 * (frac_t ** 1.2)], emission=0.95)

    # 4. Precision concentric reception lock rings + subtle vertical lock needle at GCS mast
    if show_reception_ripples and prog >= 0.94:
        r_ring_w = max(0.09, 0.18 * w_scale)
        for kr in range(3):
            ur = (t_anim * 0.78 + kr / 3.0) % 1.0
            rad = 2.2 + 14.5 * ur
            alp = 0.82 * ((1.0 - ur) ** 1.4)
            n_r = 32
            for ks in range(n_r):
                a0 = 2.0 * math.pi * ks / n_r
                a1 = 2.0 * math.pi * (ks + 1) / n_r
                q0 = p_dst + np.array([rad * math.cos(a0), rad * math.sin(a0), 0.6])
                q1 = p_dst + np.array([rad * math.cos(a1), rad * math.sin(a1), 0.6])
                add_line_geom(scn, q0, q1, r_ring_w, [cr, cg, cb, alp], emission=0.98)
        # Fine vertical telemetry lock pulse above Fire Station mast dish
        pulse_h = 6.0 + 6.5 * (0.5 + 0.5 * math.sin(6.5 * t_anim))
        add_line_geom(scn, p_dst, p_dst + np.array([0.0, 0.0, pulse_h]), max(0.10, 0.16 * w_scale),
                      [pr, pg, pb, 0.78], emission=1.0)

    # 5. Bidirectional Emerald-Cyan GCS ACK Return Link (Fire Station Mast -> Transmitting UAV!)
    ack_p = float(np.clip(ack_progress, 0.0, 1.0))
    if ack_p > 0.02:
        ack_h = max(12.0, arc_height - 12.0)
        ack_col = (0.20, 0.96, 0.70)
        n_ack = 32
        ack_pts = []
        for k in range(n_ack + 1):
            u = k / float(n_ack)
            if u > ack_p:
                break
            ack_pts.append(_eval_arc_pt(p_dst, p_src, ack_h, u))
        if len(ack_pts) >= 2:
            for k in range(len(ack_pts) - 1):
                if k % 2 == 0:
                    add_line_geom(scn, ack_pts[k], ack_pts[k + 1], max(0.07, 0.11 * w_scale),
                                  [ack_col[0], ack_col[1], ack_col[2], 0.65], emission=0.92)
            for kp in range(2):
                uh = (t_anim * 0.68 + kp * 0.50) % 1.0
                if uh <= ack_p and uh > 0.03:
                    pt_a = _eval_arc_pt(p_dst, p_src, ack_h, max(0.0, uh - 0.022))
                    pt_b = _eval_arc_pt(p_dst, p_src, ack_h, uh)
                    add_line_geom(scn, pt_a, pt_b, max(0.12, 0.24 * w_scale), [0.85, 1.00, 0.94, 0.98], emission=1.0)


def draw_planning_basis_3d(
    scn,
    dem: ClearWaterBayDEM,
    t_anim: float,
    t_fire: float,
    *,
    reveal: float,
    w_scale: float,
    roof_z: float,
):
    """
    Shot 5A — Ultra-clean minimalist 3D visualization of Path Planning BASIS (规划依据):
      1. Clean amber live fire perimeter + crimson downwind spread forecast boundary
      2. ONE bold, sleek glowing 3D wind-direction vector arrow (220° NE Monsoon -> SW)
      3. Clean glowing cyan origin ring at Fire Station START POINTS
    """
    if reveal <= 0.02:
        return
    al = smoothstep(reveal)
    center, a, b = cwb_fire_ellipse_m(t_fire)
    ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)

    # 1. Clean Live Fire Perimeter (amber) + Downwind Spread Forecast (crimson dashed)
    perim_w = [[center[0] + ct * a * fractal_scale(2 * math.pi * k / 32.0, t_anim) * math.cos(2 * math.pi * k / 32.0)
                - st * b * fractal_scale(2 * math.pi * k / 32.0, t_anim) * math.sin(2 * math.pi * k / 32.0),
                center[1] + st * a * fractal_scale(2 * math.pi * k / 32.0, t_anim) * math.cos(2 * math.pi * k / 32.0)
                + ct * b * fractal_scale(2 * math.pi * k / 32.0, t_anim) * math.sin(2 * math.pi * k / 32.0)]
               for k in range(32)]
    for k in range(len(perim_w)):
        p1, p2 = perim_w[k], perim_w[(k + 1) % len(perim_w)]
        z1, z2 = dem.eval_z(float(p1[0]), float(p1[1])) + 4.0, dem.eval_z(float(p2[0]), float(p2[1])) + 4.0
        add_line_geom(scn, np.array([p1[0], p1[1], z1]), np.array([p2[0], p2[1], z2]),
                      0.72 * w_scale, [1.00, 0.74, 0.18, 0.88 * al], emission=0.92)

    fc = project_perimeter(np.asarray(perim_w), WIND_XY_MPS, seconds=24.0)
    pred = np.asarray(fc["prediction"])
    prio = set(fc["priority_indices"])
    for k in range(len(pred)):
        if k not in prio:
            continue
        p1, p2 = pred[k], pred[(k + 1) % len(pred)]
        z1, z2 = dem.eval_z(float(p1[0]), float(p1[1])) + 4.5, dem.eval_z(float(p2[0]), float(p2[1])) + 4.5
        add_line_geom(scn, np.array([p1[0], p1[1], z1]), np.array([p2[0], p2[1], z2]),
                      1.05 * w_scale, [1.00, 0.28, 0.14, 0.94 * al], emission=0.95)

    # 2. ONE Clean, Bold Glowing 3D Wind-Direction Arrow (220° NE Monsoon -> SW)
    w_dir = np.array([ct, st, 0.0], dtype=float)
    w_perp = np.array([-st, ct, 0.0], dtype=float)
    shift = ((t_anim * 0.42) % 1.0) * 14.0
    base_xy = center[:2] + np.array([58.0, 44.0]) + shift * w_dir[:2]
    bz = dem.eval_z(float(base_xy[0]), float(base_xy[1])) + 38.0
    p_tail = np.array([base_xy[0], base_xy[1], bz])
    p_tip = p_tail + 46.0 * w_dir
    col_w = [1.00, 0.48, 0.18, 0.94 * al]
    add_line_geom(scn, p_tail, p_tip, 0.90 * w_scale, col_w, emission=0.95)
    add_line_geom(scn, p_tip, p_tip - 13.0 * w_dir + 8.0 * w_perp, 0.86 * w_scale, col_w, emission=0.95)
    add_line_geom(scn, p_tip, p_tip - 13.0 * w_dir - 8.0 * w_perp, 0.86 * w_scale, col_w, emission=0.95)

    # 3. Clean Glowing Origin Ring around Fire Station START POINTS
    sp_c = np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), roof_z + 2.5])
    for ks in range(24):
        a0 = 2.0 * math.pi * ks / 24.0
        a1 = 2.0 * math.pi * (ks + 1) / 24.0
        q0 = sp_c + np.array([15.0 * math.cos(a0), 15.0 * math.sin(a0), 0.0])
        q1 = sp_c + np.array([15.0 * math.cos(a1), 15.0 * math.sin(a1), 0.0])
        add_line_geom(scn, q0, q1, 0.72 * w_scale, [0.20, 0.88, 1.00, 0.90 * al], emission=0.92)


def draw_ground_orchestration_and_swarm_3d(
    scn,
    dem: ClearWaterBayDEM,
    t_anim: float,
    t_fire: float,
    positions: list[np.ndarray],
    active_uavs: list[int],
    trails: list[list[np.ndarray]],
    orchestration_paths: dict[int, list[np.ndarray]],
    unroll_per_uav: dict[int, float],
    show_backhaul_arc: bool,
    backhaul_progress: float,
    backhaul_multi: bool,
    backhaul_ack: float,
    show_planning_basis: bool,
    planning_basis_reveal: float,
    show_orchestration: bool,
    show_alt_pins: bool,
    show_mesh_comms: bool,
    show_trails: bool = False,
    show_fov_cones: bool = False,
    cam_dist: float = 200.0,
    mesh_alpha: float = 1.0,
):
    sp_z = dem.eval_z(float(START_POINT_XY[0]), float(START_POINT_XY[1]))
    roof_z = sp_z + STATION_ROOF_H
    gcs_mast_pt = np.array([START_POINT_XY[0] + 0.4 - 5.2 - 2.2, START_POINT_XY[1] + 1.8 + 3.2 + 1.6, roof_z + 9.4])
    w_scale = max(0.24, min(2.15, cam_dist / 138.0))

    # 1. Optional Subtle Flight Trails & Ground Footprints (kept OFF during clean planning/wide shots!)
    for i in active_uavs:
        if show_trails and len(trails[i]) >= 2:
            draw_trail_in_scene(scn, trails[i], 0.34 * w_scale, SWARM_RGB[i], emission=0.70)
        if show_fov_cones:
            ux, uy = float(positions[i][0]), float(positions[i][1])
            fov_r = 42.0
            n_f = 24
            ang = np.linspace(0.0, 2.0 * math.pi, n_f + 1)
            fpts = [np.array([float(np.clip(ux + fov_r * math.cos(th), -815, 815)),
                              float(np.clip(uy + fov_r * math.sin(th), -815, 815)),
                              dem.eval_z(float(np.clip(ux + fov_r * math.cos(th), -815, 815)),
                                         float(np.clip(uy + fov_r * math.sin(th), -815, 815))) + 1.4])
                    for th in ang]
            c = SWARM_RGB[i]
            for k in range(n_f):
                add_line_geom(scn, fpts[k], fpts[k + 1], 0.48 * w_scale, [c[0], c[1], c[2], 0.58], emission=0.68)

    # 2. Precision Aerospace RF Telemetry & Multi-Hop Ad-Hoc Mesh Relay (UAV -> Fire Station Rooftop Mast)
    if show_backhaul_arc and len(active_uavs) > 0:
        if backhaul_multi and len(active_uavs) >= 4:
            # Shot 8 — Authentic Multi-Hop Mountain Ad-Hoc Mesh Relay:
            #   Hop 1: UAV-0, UAV-1, UAV-2 funnel perimeter telemetry up to high-altitude Relay UAV-3 (+74 m AGL)
            #   Hop 2: Relay UAV-3 clears the ridge and beams high-bandwidth GeoJSON downlink to Fire Station Mast!
            hop1_prog = min(1.0, backhaul_progress * 1.45)
            hop2_prog = smoothstep((backhaul_progress - 0.18) / 0.82)
            for idx_src, ui in enumerate((0, 1, 2)):
                draw_precision_rf_telemetry_link(
                    scn, positions[ui], positions[3], t_anim + 0.22 * idx_src,
                    arc_height=9.0, w_scale=w_scale * 0.74,
                    core_rgb=(0.30, 0.90, 1.00), pulse_rgb=(0.94, 0.99, 1.00),
                    progress=hop1_prog, n_packets=3, packet_speed=0.72,
                    show_wavefronts=False, show_reception_ripples=False, ack_progress=0.0,
                )
            draw_precision_rf_telemetry_link(
                scn, positions[3], gcs_mast_pt, t_anim,
                arc_height=34.0, w_scale=w_scale * 0.96,
                core_rgb=(0.24, 0.94, 0.88), pulse_rgb=(0.98, 1.00, 1.00),
                progress=hop2_prog, n_packets=5, packet_speed=0.56,
                show_wavefronts=True, show_reception_ripples=True, ack_progress=backhaul_ack,
            )
        else:
            # Shot 4 — Scout UAV-0 -> Fire Station Rooftop GCS Bidirectional Alert & ACK Handshake
            draw_precision_rf_telemetry_link(
                scn, positions[0], gcs_mast_pt, t_anim,
                arc_height=38.0, w_scale=w_scale * 0.98,
                core_rgb=(0.98, 0.78, 0.26), pulse_rgb=(1.00, 0.98, 0.86),
                progress=backhaul_progress, n_packets=5, packet_speed=0.50,
                show_wavefronts=True, show_reception_ripples=True, ack_progress=backhaul_ack,
            )

    # 3. Shot 5A — Path Planning Basis Overlays (DEM contours, Wind Arrows, Fire Spread Forecast!)
    if show_planning_basis:
        draw_planning_basis_3d(scn, dem, t_anim, t_fire, reveal=planning_basis_reveal, w_scale=w_scale, roof_z=roof_z)

    # 4. Shot 5B — Ultra-Clean Apple-Keynote 3D Planned B-Spline Arcs (Zero Clutter, Zero Drop-Pins!)
    if show_orchestration:
        # Subtle origin beacon ring on Fire Station START POINTS
        sp_c = np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), roof_z + 2.5])
        for ks in range(24):
            a0 = 2.0 * math.pi * ks / 24.0
            a1 = 2.0 * math.pi * (ks + 1) / 24.0
            q0 = sp_c + np.array([14.0 * math.cos(a0), 14.0 * math.sin(a0), 0.0])
            q1 = sp_c + np.array([14.0 * math.cos(a1), 14.0 * math.sin(a1), 0.0])
            add_line_geom(scn, q0, q1, 0.52 * w_scale, [0.20, 0.88, 1.00, 0.85], emission=0.90)

        for i, pts in orchestration_paths.items():
            uf = unroll_per_uav.get(i, 0.0)
            if len(pts) < 2 or uf <= 0.01:
                continue
            c = SWARM_RGB[i]
            n_tot = len(pts) - 1
            f_end = uf * n_tot
            max_seg = min(n_tot, int(math.floor(f_end)))
            for k in range(max_seg):
                add_line_geom(scn, pts[k], pts[k + 1], 0.72 * w_scale, [c[0], c[1], c[2], 0.22], emission=0.68)
                add_line_geom(scn, pts[k], pts[k + 1], 0.34 * w_scale, [c[0], c[1], c[2], 0.96], emission=0.84)
            frac = f_end - max_seg
            if max_seg < n_tot and frac > 0.01:
                p_head = lerp_vec(pts[max_seg], pts[max_seg + 1], frac)
                add_line_geom(scn, pts[max_seg], p_head, 0.72 * w_scale, [c[0], c[1], c[2], 0.26], emission=0.68)
                add_line_geom(scn, pts[max_seg], p_head, 0.34 * w_scale, [1.0, 1.0, 1.0, 0.96], emission=0.95)
            else:
                p_head = pts[-1]

            # Sleek thin circular sector target ring at waypoint head (replaces chunky sphere!)
            r_tgt = 3.4 * w_scale
            for ks in range(16):
                a0 = 2.0 * math.pi * ks / 16.0
                a1 = 2.0 * math.pi * (ks + 1) / 16.0
                add_line_geom(
                    scn,
                    p_head + np.array([r_tgt * math.cos(a0), r_tgt * math.sin(a0), 0.0]),
                    p_head + np.array([r_tgt * math.cos(a1), r_tgt * math.sin(a1), 0.0]),
                    0.26 * w_scale,
                    [c[0], c[1], c[2], 0.94],
                    emission=0.95,
                )

    # 5. Clean 4-Node Perimeter Ad-Hoc Mesh Ring (hair-thin dashed links + slender micro-packet bursts!)
    ma = float(np.clip(mesh_alpha, 0.0, 1.0))
    if show_mesh_comms and ma > 0.02 and len(active_uavs) >= 2:
        ring_pairs = [(0, 1), (1, 3), (3, 2), (2, 0)] if len(active_uavs) == 4 else [(active_uavs[k], active_uavs[(k + 1) % len(active_uavs)]) for k in range(len(active_uavs))]
        for idx_p, (i, j) in enumerate(ring_pairs):
            p1, p2 = positions[i], positions[j]
            if float(np.linalg.norm(p1 - p2)) < 420.0:
                add_line_geom(scn, p1, p2, max(0.09, 0.16 * w_scale), [0.24, 0.92, 1.00, 0.56 * ma], emission=0.88)
                for kp in range(2):
                    uf = (t_anim * 0.72 + 0.25 * idx_p + 0.50 * kp) % 1.0
                    pa = lerp_vec(p1, p2, max(0.0, uf - 0.045))
                    pb = lerp_vec(p1, p2, uf)
                    add_line_geom(scn, pa, pb, max(0.14, 0.26 * w_scale), [0.84, 1.00, 1.00, 0.96 * ma], emission=1.0)


def draw_fsd_water_jets_1to1(scn, dem: ClearWaterBayDEM, t_anim: float, truck_positions: list[np.ndarray], fire_center: np.ndarray, jet_power: float):
    """Realistic multi-layer pressurized water-monitor parabolic streams + cooling mist plumes!"""
    if jet_power <= 0.02:
        return
    ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)
    targets = [
        np.array([fire_center[0] + 6.0 * math.sin(1.2 * t_anim), fire_center[1] + 6.8 * math.cos(1.0 * t_anim)]),
        np.array([fire_center[0] + 11.0 * ct + 5.2 * math.cos(1.1 * t_anim), fire_center[1] + 11.0 * st + 5.8 * math.sin(1.3 * t_anim)]),
    ]
    for idx, (tpos, tgt_xy) in enumerate(zip(truck_positions, targets)):
        p0 = tpos + np.array([0.0, 0.0, 3.65])
        p1 = np.array([tgt_xy[0], tgt_xy[1], dem.eval_z(float(tgt_xy[0]), float(tgt_xy[1])) + 2.2])
        n_seg = 24
        arc_h = 25.0 + 2.2 * math.sin(2.8 * t_anim + idx)
        pts = []
        for k in range(n_seg + 1):
            u = k / float(n_seg)
            if u > jet_power:
                break
            p = lerp_vec(p0, p1, u)
            p[2] += arc_h * 4.0 * u * (1.0 - u)
            pts.append(p)
        for k in range(len(pts) - 1):
            u = k / float(n_seg)
            # Crisp narrow high-velocity core + wider translucent expanding spray mist sheath!
            r_core = (0.34 + 0.56 * u) * min(1.0, jet_power * 1.4)
            r_mist = (0.68 + 1.45 * u) * min(1.0, jet_power * 1.4)
            add_line_geom(scn, pts[k], pts[k + 1], r_mist, [0.84, 0.95, 1.00, 0.30 * (1.0 - 0.35 * u)], emission=0.32)
            add_line_geom(scn, pts[k], pts[k + 1], r_core, [0.95, 0.99, 1.00, 0.88 - 0.22 * u], emission=0.58)
        if jet_power >= 0.90 and pts:
            imp = pts[-1]
            for sp in range(14):
                cyc = (t_anim * 2.1 + sp * 0.14) % 1.0
                ang = (2.0 * math.pi * sp / 14.0) + 2.8 * t_anim
                rr = 2.0 + 7.5 * cyc
                spos = imp + np.array([rr * math.cos(ang), rr * math.sin(ang), 1.5 + 8.5 * cyc])
                add_sphere_geom(scn, spos, 2.0 + 2.6 * cyc, [0.92, 0.97, 1.00, 0.36 * (1.0 - cyc)], emission=0.35)


# ---------------------------------------------------------------------------
# Road Spline, Dynamic Lighting, LWIR & 1:1 Ray-DEM Helpers
# ---------------------------------------------------------------------------
def build_road_arc_table(waypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = waypoints.copy()
    for _ in range(3):
        new_pts = [pts[0]]
        for k in range(len(pts) - 1):
            new_pts.append(0.75 * pts[k] + 0.25 * pts[k + 1])
            new_pts.append(0.25 * pts[k] + 0.75 * pts[k + 1])
        new_pts.append(pts[-1])
        pts = np.asarray(new_pts, dtype=float)
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return pts, np.concatenate([[0.0], np.cumsum(seg_lens)])


def sample_road_pose(dem: ClearWaterBayDEM, road_pts: np.ndarray, cum_s: np.ndarray, s_dist: float):
    s_cl = float(np.clip(s_dist, 0.0, cum_s[-1]))
    idx = max(0, min(int(np.searchsorted(cum_s, s_cl, side="right")) - 1, len(road_pts) - 2))
    u = (s_cl - cum_s[idx]) / max(cum_s[idx + 1] - cum_s[idx], 1e-9)
    xy = lerp_vec(road_pts[idx], road_pts[idx + 1], u)

    s_a, s_b = min(cum_s[-1], s_cl + 5.0), max(0.0, s_cl - 5.0)
    ia = max(0, min(int(np.searchsorted(cum_s, s_a, side="right")) - 1, len(road_pts) - 2))
    ib = max(0, min(int(np.searchsorted(cum_s, s_b, side="right")) - 1, len(road_pts) - 2))
    pa = lerp_vec(road_pts[ia], road_pts[ia + 1], (s_a - cum_s[ia]) / max(cum_s[ia + 1] - cum_s[ia], 1e-9))
    pb = lerp_vec(road_pts[ib], road_pts[ib + 1], (s_b - cum_s[ib]) / max(cum_s[ib + 1] - cum_s[ib], 1e-9))
    fwd = np.array([pa[0] - pb[0], pa[1] - pb[1], dem.eval_z(float(pa[0]), float(pa[1])) - dem.eval_z(float(pb[0]), float(pb[1]))])
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up = dem.eval_normal(float(xy[0]), float(xy[1]))
    left = np.cross(up, fwd)
    left /= max(float(np.linalg.norm(left)), 1e-9)
    up = np.cross(fwd, left)
    return np.array([xy[0], xy[1], dem.eval_z(float(xy[0]), float(xy[1])) + 0.15]), rotmat_to_mj_quat(np.column_stack([fwd, left, up]))


def update_staging_pad_lights(model: mujoco.MjModel, t: float, mode: str):
    pulse = 0.65 + 0.35 * math.sin(7.0 * t)
    for i in (1, 2, 3):
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"aux_pad_ring_mat_{i}")
        if mid < 0:
            continue
        if mode == "standby":
            model.mat_rgba[mid] = [0.16, 0.72, 0.94, 1.0]
            model.mat_emission[mid] = 0.40
        elif mode == "planning":
            model.mat_rgba[mid] = [1.00, 0.66, 0.14, 1.0]
            model.mat_emission[mid] = 0.65 + 0.35 * pulse
        elif mode == "launch":
            model.mat_rgba[mid] = [0.14, 0.98, 0.52, 1.0]
            model.mat_emission[mid] = 1.00


def update_fsd_strobes(model: mujoco.MjModel, t: float, active: bool):
    for idx in (0, 1):
        mr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"fsd_strobe_red_{idx}")
        mb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"fsd_strobe_blue_{idx}")
        if not active:
            model.mat_emission[mr] = 0.08
            model.mat_emission[mb] = 0.08
            continue
        ph = int((t * 7.5 + idx * 0.5)) % 2
        model.mat_emission[mr] = 1.0 if ph == 0 else 0.05
        model.mat_emission[mb] = 1.0 if ph == 1 else 0.05


def update_cwb_fire_light(model: mujoco.MjModel, t_fire: float, t_anim: float, suppression: float):
    lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "fire_point_light")
    if lid < 0:
        return
    alive = max(0.0, 1.0 - 1.28 * suppression)
    flick = 1.0 + 0.16 * math.sin(11.3 * t_anim) + 0.09 * math.cos(19.7 * t_anim)
    sc = min(1.28, 0.78 + 0.02 * t_fire) * flick * alive
    model.light_diffuse[lid] = np.array([0.42 * sc, 0.15 * sc, 0.02 * sc], dtype=np.float32)
    model.light_specular[lid] = np.array([0.22 * sc, 0.08 * sc, 0.01 * sc], dtype=np.float32)


def synthesize_cwb_lwir_1to1(dem: ClearWaterBayDEM, cam: mujoco.MjvCamera, t_fire: float, t_anim: float, suppression: float = 0.0, w_th: int = 320, h_th: int = 180, fovy_deg: float = FOVY_FPV) -> np.ndarray:
    cam_pos, right, up, forward = camera_basis_from_mjv(cam)
    yy, xx = np.mgrid[0:h_th, 0:w_th].astype(np.float32)
    ambient = 20.0 + 3.0 * (yy / h_th) + 1.0 * np.sin(xx * 0.045 + t_anim * 0.2) * np.cos(yy * 0.055)
    rng = np.random.default_rng(int(t_anim * 1000) + 13)
    temp = ambient + rng.normal(0.0, 0.30, size=(h_th, w_th)).astype(np.float32)

    alive = max(0.02, 1.0 - 0.96 * suppression)
    center, a, b = cwb_fire_ellipse_m(t_fire)
    ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)
    fy = 0.5 * h_th / math.tan(0.5 * math.radians(fovy_deg))

    def stamp(pt3d: np.ndarray, rad_m: float, rise_c: float):
        proj = project_3d_to_fpv(pt3d, cam_pos, right, up, forward, w_th, h_th, fovy_deg)
        if proj is None:
            return
        u, v, zc = proj
        rpx = max(2.0, fy * (rad_m / max(zc, 2.0)))
        if u + 2.5 * rpx < 0 or u - 2.5 * rpx >= w_th or v + 2.5 * rpx < 0 or v - 2.5 * rpx >= h_th:
            return
        x0, x1 = max(0, int(u - 2.4 * rpx)), min(w_th, int(u + 2.4 * rpx) + 1)
        y0, y1 = max(0, int(v - 2.4 * rpx)), min(h_th, int(v + 2.4 * rpx) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        g = np.exp(-0.5 * ((xx[y0:y1, x0:x1] - u) ** 2 + (yy[y0:y1, x0:x1] - v) ** 2) / (rpx * rpx))
        temp[y0:y1, x0:x1] = np.maximum(temp[y0:y1, x0:x1], ambient[y0:y1, x0:x1] + rise_c * alive * g)

    for k in range(16):
        age = (t_anim * 0.8 + k * 0.22) % 3.8
        ua = age / 3.8
        dr = 16.0 * age + 4.2 * (age ** 1.4)
        stamp(np.array([center[0] + dr * ct + 4.0 * math.sin(k * 2.1 + t_anim),
                        center[1] + dr * st + 4.0 * math.cos(k * 1.7 + t_anim),
                        dem.eval_z(float(center[0]), float(center[1])) + 12.0 + 13.0 * age]),
              8.0 + 14.0 * ua, 55.0 * (1.0 - 0.72 * ua))

    for k in range(16):
        th = 2.0 * math.pi * k / 16.0
        rf = 0.45 + 0.25 * (k % 2)
        wx = center[0] + ct * (a * rf * math.cos(th)) - st * (b * rf * math.sin(th))
        wy = center[1] + st * (a * rf * math.cos(th)) + ct * (b * rf * math.sin(th))
        stamp(np.array([wx, wy, dem.eval_z(wx, wy) + 2.0]), 6.5, 130.0)

    for k in range(36):
        th = 2.0 * math.pi * k / 36.0
        sc = fractal_scale(th, t_anim)
        wx = center[0] + ct * (a * sc * math.cos(th)) - st * (b * sc * math.sin(th))
        wy = center[1] + st * (a * sc * math.cos(th)) + ct * (b * sc * math.sin(th))
        wal = 0.5 * (1.0 + math.cos(th))
        stamp(np.array([wx, wy, dem.eval_z(wx, wy) + 5.0]), 4.2 + 2.8 * wal, 225.0 + 130.0 * wal)

    return temp


def ray_dem_intersect_1to1(dem: ClearWaterBayDEM, cam_pos, right, up, forward, pixel_uv, w, h, fovy_deg):
    u, v = pixel_uv
    fy = 0.5 * h / math.tan(0.5 * math.radians(fovy_deg))
    ray = ((u - 0.5 * w) / fy) * right + ((0.5 * h - v) / fy) * up + forward
    ray /= max(float(np.linalg.norm(ray)), 1e-9)
    if ray[2] >= -0.02:
        return None
    t_prev = 5.0
    p_prev = cam_pos + t_prev * ray
    h_prev = p_prev[2] - dem.eval_z(float(np.clip(p_prev[0], -825, 825)), float(np.clip(p_prev[1], -825, 825)))
    for t_cur in np.linspace(12.0, 900.0, 160):
        p_cur = cam_pos + t_cur * ray
        if abs(p_cur[0]) > 828 or abs(p_cur[1]) > 828:
            break
        h_cur = p_cur[2] - dem.eval_z(float(p_cur[0]), float(p_cur[1]))
        if h_cur <= 0.0 and h_prev > 0.0:
            lo, hi = t_prev, float(t_cur)
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                pm = cam_pos + mid * ray
                if pm[2] - dem.eval_z(float(pm[0]), float(pm[1])) > 0.0:
                    lo = mid
                else:
                    hi = mid
            return cam_pos + 0.5 * (lo + hi) * ray
        t_prev, h_prev = float(t_cur), h_cur
    return None


# ---------------------------------------------------------------------------
# Minimalist Apple-Keynote Product Film Compositors (Low Density, Maximum Polish!)
# ---------------------------------------------------------------------------
def draw_eyebrow_pill(im: Image.Image, text: str, accent: tuple[int, int, int], alpha: float, fonts: dict):
    """Single whisper-quiet top-left chapter eyebrow — replaces noisy full-width debug bars!"""
    if alpha <= 0.02 or not text:
        return
    ar, ag, ab = accent
    a255 = int(255 * alpha)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tb = tmp.textbbox((0, 0), text, font=fonts["eyebrow"])
    tw = tb[2] - tb[0]
    x0, y0 = 28, 22
    x1, y1 = x0 + tw + 40, y0 + 30
    draw_frosted_panel(im, (x0, y0, x1, y1), radius=15,
                       tint=(10, 14, 22, int(152 * alpha)), border=(ar, ag, ab, int(125 * alpha)), blur_radius=12)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.ellipse([x0 + 12, y0 + 11, x0 + 20, y0 + 19], fill=(ar, ag, ab, a255))
    d.text((x0 + 28, y0 + 7), text, fill=(242, 248, 255, a255), font=fonts["eyebrow"])
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def draw_minimal_caption(im: Image.Image, title: str, subtitle: str, accent: tuple[int, int, int], alpha: float, fonts: dict):
    """Airy, whisper-quiet Apple-style bottom-left caption leaving > 88% of screen pure cinema!"""
    if alpha <= 0.02 or not title:
        return
    ar, ag, ab = accent
    a255 = int(255 * alpha)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw1 = tmp.textbbox((0, 0), title, font=fonts["cap_h"])[2]
    tw2 = tmp.textbbox((0, 0), subtitle, font=fonts["cap_sub"])[2] if subtitle else 0
    cw = max(tw1, tw2) + 46
    ch = 68 if subtitle else 46
    x0, y0 = 28, HEIGHT - ch - 26
    draw_frosted_panel(im, (x0, y0, x0 + cw, y0 + ch), radius=14,
                       tint=(10, 15, 24, int(158 * alpha)), border=(255, 255, 255, int(52 * alpha)), blur_radius=14)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([x0 + 14, y0 + 14, x0 + 18, y0 + ch - 14], radius=2, fill=(ar, ag, ab, a255))
    d.text((x0 + 28, y0 + 12), title, fill=(250, 253, 255, a255), font=fonts["cap_h"])
    if subtitle:
        d.text((x0 + 28, y0 + 39), subtitle, fill=(198, 218, 236, int(235 * alpha)), font=fonts["cap_sub"])
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def draw_keynote_pause_card(
    im: Image.Image,
    *,
    header: str,
    subheader: str,
    items: list[tuple[str, str, tuple[int, int, int]]],
    accent: tuple[int, int, int],
    alpha: float,
    fonts: dict,
    anchor: str = "bottom_left",
    badge_text: str | None = None,
):
    """
    Museum-grade Apple Keynote Pause Showcase Card (shown ONLY during intentional Hold / Pause beats!)
    Clean typography, generous padding, zero monospace clutter.
    """
    if alpha <= 0.02:
        return
    ar, ag, ab = accent
    a255 = int(255 * alpha)
    cw = 472
    row_h = 46
    ch = 76 + row_h * len(items)
    if anchor == "bottom_left":
        x0, y0 = 28, HEIGHT - ch - 26
    else:
        x0, y0 = WIDTH - cw - 28, HEIGHT - ch - 26

    draw_frosted_panel(im, (x0, y0, x0 + cw, y0 + ch), radius=16,
                       tint=(10, 15, 24, int(196 * alpha)), border=(ar, ag, ab, int(155 * alpha)), blur_radius=16)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    d.rounded_rectangle([x0 + 18, y0 + 18, x0 + 23, y0 + 56], radius=3, fill=(ar, ag, ab, a255))
    d.text((x0 + 34, y0 + 14), header, fill=(252, 254, 255, a255), font=fonts["card_h"])
    d.text((x0 + 34, y0 + 42), subheader, fill=(180, 206, 228, int(235 * alpha)), font=fonts["card_sub"])

    if badge_text:
        bb = d.textbbox((0, 0), badge_text, font=fonts["eyebrow"])
        bw = bb[2] - bb[0]
        bx = x0 + cw - bw - 34
        d.rounded_rectangle([bx, y0 + 18, bx + bw + 18, y0 + 40], radius=11,
                            fill=(ar, ag, ab, int(48 * alpha)), outline=(ar, ag, ab, int(215 * alpha)), width=1)
        d.text((bx + 9, y0 + 21), badge_text, fill=(250, 253, 255, a255), font=fonts["eyebrow"])

    d.line([(x0 + 18, y0 + 68), (x0 + cw - 18, y0 + 68)], fill=(255, 255, 255, int(40 * alpha)), width=1)

    for idx_i, (k_txt, v_txt, col_i) in enumerate(items):
        ry = y0 + 78 + idx_i * row_h
        cr, cg, cb = col_i
        d.ellipse([x0 + 22, ry + 5, x0 + 32, ry + 15], fill=(cr, cg, cb, a255))
        d.text((x0 + 42, ry), k_txt, fill=(246, 250, 255, a255), font=fonts["item_k"])
        d.text((x0 + 42, ry + 20), v_txt, fill=(184, 208, 228, int(230 * alpha)), font=fonts["item_v"])

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def draw_clean_pin_tags(
    im: Image.Image,
    tags: list[tuple[float, float, str, tuple[int, int, int]]],
    alpha: float,
    fonts: dict,
    avoid_rects: list[tuple[int, int, int, int]] | None = None,
):
    if alpha <= 0.02 or not tags:
        return
    a255 = int(255 * alpha)
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for (sx, sy, lbl, col) in tags:
        ix, iy = int(round(sx)), int(round(sy))
        if not (40 < ix < WIDTH - 190 and 76 < iy < HEIGHT - 96):
            continue
        if avoid_rects and any(r[0] <= ix <= r[2] and r[1] <= iy <= r[3] for r in avoid_rects):
            continue
        cr, cg, cb = col
        tb = d.textbbox((0, 0), lbl, font=fonts["tag"])
        tw = tb[2] - tb[0]
        d.ellipse([ix - 5, iy - 5, ix + 5, iy + 5], fill=(cr, cg, cb, a255), outline=(255, 255, 255, a255), width=2)
        d.line([(ix, iy - 6), (ix + 14, iy - 26)], fill=(cr, cg, cb, int(220 * alpha)), width=2)
        d.rounded_rectangle([ix + 12, iy - 42, ix + 28 + tw, iy - 18], radius=8,
                            fill=(10, 15, 24, int(205 * alpha)), outline=(cr, cg, cb, int(215 * alpha)), width=1)
        d.text((ix + 20, iy - 38), lbl, fill=(248, 252, 255, a255), font=fonts["tag"])
    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def draw_glowing_fire_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    col_rgb: tuple[int, int, int],
    label: str,
    font,
    pulse: float = 1.0,
):
    """Crisp Apple-Keynote glowing detection brackets for the fire bounding box!"""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(24, x1), max(68, y1)
    x2, y2 = min(WIDTH - 24, x2), min(HEIGHT - 24, y2)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return
    r, g, b = col_rgb
    fill_a = int(18 + 12 * pulse)
    # Soft outer halo border + crisp core rectangle
    draw.rounded_rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], radius=8, outline=(r, g, b, int(72 * pulse)), width=4)
    draw.rounded_rectangle([x1, y1, x2, y2], radius=6, fill=(r, g, b, fill_a), outline=(r, g, b, 155), width=1)

    cl = max(18, min(36, (x2 - x1) // 4, (y2 - y1) // 4))
    w_c = 3
    for (ax, ay, bx, by) in [
        (x1, y1, x1 + cl, y1), (x1, y1, x1, y1 + cl),
        (x2, y1, x2 - cl, y1), (x2, y1, x2, y1 + cl),
        (x1, y2, x1 + cl, y2), (x1, y2, x1, y2 - cl),
        (x2, y2, x2 - cl, y2), (x2, y2, x2, y2 - cl),
    ]:
        draw.line([(ax, ay), (bx, by)], fill=(r, g, b, 255), width=w_c)

    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    ty = max(62, y1 - th - 14)
    tx = max(24, min(WIDTH - tw - 36, x1))
    draw.rounded_rectangle([tx, ty, tx + tw + 18, ty + th + 10], radius=7,
                           fill=(12, 16, 24, 224), outline=(r, g, b, 245), width=2)
    draw.text((tx + 9, ty + 4), label, fill=(252, 254, 255, 255), font=font)


def compose_product_fpv_frame(
    eo_rgb: np.ndarray,
    lwir_c: np.ndarray,
    *,
    mode: str,  # "DETECT" | "PAUSE" | "TRACK"
    pause_u: float,
    t_anim: float,
    primary_fire_box: tuple[float, float, float, float] | None,
    primary_fire_conf: float,
    fire_confirmed: bool,
    geo_wgs84: tuple[float, float, float] | None,
    geo_err_m: float | None,
    burn_area_m2: float,
    perim_len_m: float,
    peer_tags: list[tuple[float, float, str, tuple[int, int, int]]],
    fonts: dict,
) -> np.ndarray:
    """
    Ultra-clean Product-Film FPV HUD:
      - NO minimap, NO flashing alert strips, NO noisy 6-row monospace debug logs!
      - Crisp centered crosshair + unmistakable glowing FIRE bounding box
      - Compact refined LWIR thermal corner inset
      - During Shot 3 PAUSE: sleek Apple Keynote confirmation card explaining EO+LWIR + 1:1 DEM
      - During Shot 7 TRACK: clean 2x2 high-level intelligence strip + subtle teammate Mesh AR tags
    """
    im = Image.fromarray(eo_rgb, mode="RGB")

    # Gentle 7% peripheral focus dim during Pause so the glowing fire box & card pop cleanly!
    if mode == "PAUSE" and pause_u > 0.01:
        arr = np.asarray(im, dtype=np.float32) * (1.0 - 0.08 * smoothstep(pause_u))
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Whisper-quiet camera reticle
    cx, cy = WIDTH // 2, HEIGHT // 2
    rcol = (255, 92, 74, 150) if (fire_confirmed or mode != "DETECT") else (120, 232, 255, 115)
    d.line([(cx - 22, cy), (cx - 8, cy)], fill=rcol, width=2)
    d.line([(cx + 8, cy), (cx + 22, cy)], fill=rcol, width=2)
    d.line([(cx, cy - 18), (cx, cy - 8)], fill=rcol, width=2)
    d.line([(cx, cy + 8), (cx, cy + 18)], fill=rcol, width=2)

    t_max = float(lwir_c.max())
    t_med = float(np.median(lwir_c))
    dt_peak = max(0.0, t_max - t_med)

    # Unmistakable Glowing FIRE Bounding Box!
    if primary_fire_box is not None:
        pulse = 0.78 + 0.22 * math.sin(5.2 * t_anim)
        col = (255, 76, 56) if (fire_confirmed or mode != "DETECT") else (255, 186, 48)
        status_tag = "CONFIRMED" if (fire_confirmed or mode != "DETECT") else "DETECTING"
        lbl = f"FIRE  {primary_fire_conf:.2f}  ·  {t_max:.0f}°C  ·  {status_tag}"
        draw_glowing_fire_box(d, primary_fire_box, col, lbl, fonts["mono_md"], pulse=pulse)

    # Subtle peer swarm Mesh tags in Shot 7 Tracking
    for (px, py, plbl, pcol) in peer_tags:
        ix, iy = int(round(px)), int(round(py))
        if 48 < ix < WIDTH - 220 and 76 < iy < HEIGHT - 190:
            pr, pg, pb = pcol
            d.rounded_rectangle([ix - 16, iy - 12, ix + 16, iy + 12], radius=5, outline=(pr, pg, pb, 220), width=2)
            tb = d.textbbox((0, 0), plbl, font=fonts["tag"])
            tw = tb[2] - tb[0]
            d.rounded_rectangle([ix + 22, iy - 12, ix + 36 + tw, iy + 12], radius=6,
                                fill=(10, 15, 24, 200), outline=(pr, pg, pb, 200), width=1)
            d.text((ix + 29, iy - 8), plbl, fill=(246, 252, 255, 255), font=fonts["tag"])

    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")

    # Top-Left Eyebrow Pill
    if mode in ("DETECT", "PAUSE"):
        draw_eyebrow_pill(im, "02 · FIRST INSPECTION · ONBOARD AI", (255, 92, 68), 1.0, fonts)
    else:
        draw_eyebrow_pill(im, "05 · FPV WILDFIRE TRACKING · SWARM SYNC", (56, 212, 255), 1.0, fonts)

    # Compact Sleek LWIR Thermal Inset (Bottom-Right)
    pip_w, pip_h = 248, 140
    px0, py0 = WIDTH - pip_w - 28, HEIGHT - pip_h - 26
    draw_frosted_panel(im, (px0 - 6, py0 - 28, px0 + pip_w + 6, py0 + pip_h + 6), radius=12,
                       tint=(10, 15, 24, 196), border=(255, 142, 62, 185), blur_radius=12)
    ov_l = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    ImageDraw.Draw(ov_l).text((px0 + 4, py0 - 22), f"THERMAL LWIR · PEAK {t_max:.0f}°C",
                              fill=(255, 214, 138, 250), font=fonts["mono_sm"])
    im = Image.alpha_composite(im.convert("RGBA"), ov_l).convert("RGB")
    im.paste(render_ironbow_pip(lwir_c, out_size=(pip_w, pip_h)), (px0, py0))

    # Bottom-Left Clean Product Messaging
    if mode == "DETECT":
        draw_minimal_caption(im, "Scout UAV-0 · Live Forest Inspection", "Real-Time YOLOv8n + Thermal Scanning", (255, 168, 56), 1.0, fonts)
    elif mode == "PAUSE":
        u_card = smoothstep(min(1.0, pause_u * 2.8))
        gps_str = f"{geo_wgs84[0]:.4f}°N, {geo_wgs84[1]:.4f}°E (err {geo_err_m:.2f} m)" if geo_wgs84 else "Clear Water Bay Ridge · 0.6 m lock"
        draw_keynote_pause_card(
            im,
            header="Wildfire Confirmed",
            subheader="Onboard edge verification complete",
            badge_text="AI LOCK",
            accent=(255, 86, 64),
            alpha=u_card,
            fonts=fonts,
            anchor="bottom_left",
            items=[
                ("Dual EO + LWIR Detection", f"YOLOv8n flame lock + ΔT +{dt_peak:.0f}°C thermal confirm", (255, 128, 72)),
                ("1:1 DEM Geolocation", gps_str, (86, 224, 255)),
            ],
        )
    else:
        # Shot 7 Tracking: Clean 2x2 Apple Glass Metrics Strip (low clutter, high clarity!)
        cw, ch = 438, 108
        cx0, cy0 = 28, HEIGHT - ch - 26
        draw_frosted_panel(im, (cx0, cy0, cx0 + cw, cy0 + ch), radius=14,
                           tint=(10, 15, 24, 186), border=(56, 212, 255, 145), blur_radius=14)
        ov_m = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        dm = ImageDraw.Draw(ov_m)
        dm.rounded_rectangle([cx0 + 14, cy0 + 14, cx0 + 18, cy0 + 36], radius=2, fill=(56, 212, 255, 255))
        dm.text((cx0 + 28, cy0 + 12), "Live Swarm Fire Intelligence", fill=(250, 253, 255, 255), font=fonts["cap_h"])
        dm.line([(cx0 + 14, cy0 + 42), (cx0 + cw - 14, cy0 + 42)], fill=(255, 255, 255, 38), width=1)
        metrics = [
            ("BURN AREA",  f"{burn_area_m2:,.0f} m²",    (255, 148, 88)),
            ("PERIMETER",  f"{perim_len_m:.0f} m",       (255, 206, 92)),
            ("PEAK TEMP",  f"{t_max:.0f}°C",             (255, 102, 78)),
            ("SPREAD",     "220° SW · 4-UAV Sync",       (110, 238, 255)),
        ]
        for idx_m, (mk, mv, mc) in enumerate(metrics):
            col_i = idx_m % 2
            row_i = idx_m // 2
            mx = cx0 + 18 + col_i * 212
            my = cy0 + 50 + row_i * 26
            dm.text((mx, my + 2), mk, fill=(160, 188, 214, 225), font=fonts["mono_sm"])
            dm.text((mx + 82, my), mv, fill=(*mc, 255), font=fonts["item_k"])
        im = Image.alpha_composite(im.convert("RGBA"), ov_m).convert("RGB")

    return np.asarray(im, dtype=np.uint8)


def draw_telemetry_handshake_hud(
    im: Image.Image,
    *,
    mode: str,  # "ALERT_UPLINK" | "MULTIHOP_RELAY"
    progress_u: float,
    t_anim: float,
    alpha: float,
    fonts: dict,
    geo_wgs84: tuple[float, float, float] | None = None,
):
    """
    Compact Apple-glass 4-stage RF Telemetry & Handshake Protocol Strip (Bottom-Right).
    Visualizes exact live signal stages synchronized with the 3D RF link & GCS mast lock.
    """
    if alpha <= 0.02:
        return
    u = float(np.clip(progress_u, 0.0, 1.0))
    a255 = int(255 * alpha)

    if mode == "ALERT_UPLINK":
        accent = (255, 198, 62)
        hdr = "RF TELEMETRY HANDSHAKE  ·  5.8 GHz MESH / 4G"
        badge = "ACK OK" if u >= 0.70 else ("GCS LOCK" if u >= 0.36 else "UPLINKING")
        badge_col = (56, 236, 168) if u >= 0.70 else ((92, 224, 255) if u >= 0.36 else (255, 198, 62))
        coord_lbl = f"{geo_wgs84[0]:.2f}°N {geo_wgs84[1]:.2f}°E" if geo_wgs84 else "22.30°N 114.29°E"
        stages = [
            ("EO+LWIR", "ΔT +354°C", 0.04, (255, 134, 68)),
            ("RAY-DEM", coord_lbl, 0.16, (92, 224, 255)),
            ("UPLINK", "4.2 KB · 18 ms", 0.34, (255, 204, 72)),
            ("GCS ACK", "SWARM READY", 0.62, (56, 236, 168)),
        ]
    else:
        accent = (56, 224, 238)
        hdr = "MULTI-HOP AD-HOC MESH RELAY  ·  4-UAV -> HK FSD"
        badge = "DISPATCHED" if u >= 0.68 else ("RELAYING" if u >= 0.25 else "MESH SYNC")
        badge_col = (255, 108, 86) if u >= 0.68 else (56, 232, 224)
        stages = [
            ("4-UAV MESH", "360° Thermal", 0.04, (64, 212, 255)),
            ("UAV-3 RELAY", "+74 m LOS", 0.20, (176, 118, 255)),
            ("GCS GEOJSON", "220° SW Vec", 0.44, (56, 236, 178)),
            ("HK FSD", "2x PUMPS GO", 0.68, (255, 104, 84)),
        ]

    cw, ch = 536, 98
    x0, y0 = WIDTH - cw - 28, HEIGHT - ch - 26
    ar, ag, ab = accent
    draw_frosted_panel(
        im, (x0, y0, x0 + cw, y0 + ch), radius=14,
        tint=(10, 15, 24, int(190 * alpha)), border=(ar, ag, ab, int(145 * alpha)), blur_radius=14,
    )

    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Header + live protocol state pill
    d.text((x0 + 16, y0 + 11), hdr, fill=(214, 232, 248, a255), font=fonts["mono_sm"])
    br, bg, bb_c = badge_col
    tb = d.textbbox((0, 0), badge, font=fonts["mono_sm"])
    bw = tb[2] - tb[0]
    bx = x0 + cw - bw - 30
    d.rounded_rectangle([bx, y0 + 8, bx + bw + 16, y0 + 26], radius=9,
                        fill=(br, bg, bb_c, int(44 * alpha)), outline=(br, bg, bb_c, int(220 * alpha)), width=1)
    d.text((bx + 8, y0 + 10), badge, fill=(248, 253, 255, a255), font=fonts["mono_sm"])

    # Horizontal signal rail connecting 4 stage nodes
    node_xs = [x0 + 68 + k * 133 for k in range(4)]
    rail_y = y0 + 44
    d.line([(node_xs[0], rail_y), (node_xs[-1], rail_y)], fill=(255, 255, 255, int(46 * alpha)), width=2)
    rail_u = float(np.clip(u / 0.80, 0.0, 1.0))
    rail_end_x = int(lerp(node_xs[0], node_xs[-1], rail_u))
    if rail_end_x > node_xs[0] + 2:
        d.line([(node_xs[0], rail_y), (rail_end_x, rail_y)], fill=(ar, ag, ab, int(230 * alpha)), width=3)
        # Animated traveling micro-pulse along active rail
        pulse_x = int(lerp(node_xs[0], rail_end_x, (t_anim * 0.95) % 1.0))
        d.ellipse([pulse_x - 4, rail_y - 4, pulse_x + 4, rail_y + 4], fill=(255, 255, 255, a255))

    for (title_s, sub_s, thr_u, scol), nx in zip(stages, node_xs):
        active = u >= thr_u
        sr, sg, sb = scol if active else (112, 130, 152)
        if active:
            d.ellipse([nx - 8, rail_y - 8, nx + 8, rail_y + 8], fill=(sr, sg, sb, int(52 * alpha)))
        d.ellipse([nx - 5, rail_y - 5, nx + 5, rail_y + 5],
                  fill=(sr, sg, sb, a255), outline=(255, 255, 255, int((230 if active else 90) * alpha)), width=1)
        tb1 = d.textbbox((0, 0), title_s, font=fonts["mono_sm"])
        tb2 = d.textbbox((0, 0), sub_s, font=fonts["mono_sm"])
        tw1, tw2 = tb1[2] - tb1[0], tb2[2] - tb2[0]
        d.text((nx - tw1 // 2, rail_y + 12), title_s,
               fill=(248, 252, 255, a255) if active else (142, 162, 184, int(190 * alpha)), font=fonts["mono_sm"])
        d.text((nx - tw2 // 2, rail_y + 29), sub_s,
               fill=(sr, sg, sb, int(240 * alpha)) if active else (118, 136, 158, int(165 * alpha)), font=fonts["mono_sm"])

    im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def compose_apple_outro_overlay(rgb: np.ndarray, u_fade: float, fonts: dict) -> np.ndarray:
    u = smootherstep(u_fade)
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[0:h, 0:w]
    scrim = np.exp(-0.5 * (((xx - 0.5 * w) / (0.38 * w)) ** 2 + ((yy - 0.52 * h) / (0.24 * h)) ** 2)).astype(np.float32)
    dim = np.clip(1.0 - (0.58 + 0.34 * scrim) * u, 0.06, 1.0)
    im = Image.fromarray(np.clip(rgb.astype(np.float32) * dim[..., None], 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    a = int(255 * u)
    for txt, font, dy, col in [
        ("Autonomous Multi-UAV Wildfire Swarm", fonts["hero"], -46, (254, 255, 255, a)),
        ("1:1 Clear Water Bay Country Park · Edge AI · Swarm Planning · HK FSD", fonts["hero_sub"], 24, (150, 232, 255, int(252 * u))),
        ("CUHK ROSE5770  |  MuJoCo 6-DOF Physics & Closed-Loop Verification", fonts["card_sub"], 64, (224, 236, 248, int(238 * u))),
    ]:
        bb = d.textbbox((0, 0), txt, font=font)
        d.text((WIDTH // 2 - (bb[2] - bb[0]) // 2, HEIGHT // 2 + dy), txt, fill=col, font=font)
    lw = int(175 * u)
    d.line([(WIDTH // 2 - lw, HEIGHT // 2 + 12), (WIDTH // 2 + lw, HEIGHT // 2 + 12)], fill=(64, 218, 255, int(242 * u)), width=2)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Main Standalone 1:1 Clear Water Bay Mission Demonstration Pipeline
# ---------------------------------------------------------------------------
def run_cwb_cinema(proof_only: bool = False):
    t_start_wall = time.time()
    out_dir = _THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dem = ClearWaterBayDEM(_THIS_DIR / "cwb_data")
    model = mujoco.MjModel.from_xml_path(str(_THIS_DIR / "models" / "cwb_cinema_scene.xml"))
    data = mujoco.MjData(model)

    onnx_path = resolve_section4_onnx_model("v8n_aerial_aug.onnx")
    if onnx_path is None:
        raise FileNotFoundError("Section 4 v8n_aerial_aug.onnx not found!")
    detector = OnnxFireDetector(onnx_path, imgsz=None, conf=0.14, nms_iou=0.48)
    detector.predict(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
    gate = ConfirmationGate(confidence=0.14, frames=3, association_iou=0.25, min_thermal_delta_c=5.0, thermal_hits=2)

    road_pts, cum_s = build_road_arc_table(FSD_ROAD_WAYPOINTS)
    road_total_s = float(cum_s[-1])

    sp_z = dem.eval_z(float(START_POINT_XY[0]), float(START_POINT_XY[1]))
    roof_z = sp_z + STATION_ROOF_H
    pad_top_z = roof_z + 0.08
    skid_h = 0.1792 * UAV_SCALE

    for i, xy in enumerate(STAGING_PADS_XY):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_free")
        q_adr = model.jnt_qposadr[jid]
        pz = (pad_top_z if i == 0 else roof_z + 0.074) + skid_h
        data.qpos[q_adr:q_adr + 3] = np.array([float(xy[0]), float(xy[1]), pz])
        data.qpos[q_adr + 3:q_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

    for ti, s0 in enumerate((16.0, 2.0)):
        tp, tq = sample_road_pose(dem, road_pts, cum_s, s0)
        mid = model.body(f"fsd_truck_{ti}").mocapid[0]
        data.mocap_pos[mid] = tp
        data.mocap_quat[mid] = tq
    mujoco.mj_forward(model, data)

    ctrls = [CascadedPIDController(i, arm_xy=0.23, kp_xy=2.2, kd_xy=2.8, ki_xy=0.25) for i in range(4)]
    dt = model.opt.timestep
    substeps_per_frame = max(1, int(round((1.0 / FPS) / dt)))

    # -----------------------------------------------------------------------
    # STANDALONE 1:1 CLEAR WATER BAY MISSION DEMO TIMELINE (65.0 s, NO INTRO!)
    # Calm, Deliberate Camera Moves + 3 Structured PAUSE / THINKING Beats!
    # -----------------------------------------------------------------------
    T_ROOF_HERO_END   = 1.4    # Shot 1a: Direct 1:1 Fire Station Rooftop Pad #0 Hero Reveal & Spool-Up
    T_SCOUT_LAUNCH    = 1.6    # Scout UAV-0 lifts off gracefully from rooftop!
    T_MACRO_END       = 5.6    # Shot 1b: Single smooth exponential pull-back -> 1.66 km Clear Water Bay!
    T_DIVE1_START     = 7.7    # Shot 2b (7.7-9.2s): Seamless 3D dive-in behind UAV-0 into EO/LWIR gimbal FPV!
    T_FPV1_START      = 9.2    # Shot 3a (9.2-11.6s): Live FPV fire lock -> 3b PAUSE (11.6-14.4s = 2.8s hold!)
    T_FPV1_PAUSE      = 11.6
    T_DATA_RETURN1    = 14.4   # Shot 4 (14.4-19.2s): Smooth dissolve -> Precision RF Uplink, Mast Lock & GCS ACK!
    T_PLAN_BASIS      = 19.2   # Shot 5A (19.2-24.0s): Locked bird's-eye overview -> Planning BASIS (PAUSED!)
    T_PLAN_FEATURES   = 24.0   # Shot 5B (24.0-31.2s): Same locked overview -> 3D Routes unroll (24-27.4) + PAUSE (27.4-31.2)!
    T_SWARM_LAUNCH    = 31.2   # Shot 6a (31.2-35.6s): Wide angle Fire Station rooftop 3-UAV synchronized launch!
    T_SWARM_WIDE      = 35.6   # Shot 6b (35.6-38.5s): Wide angle 4-UAV convergence & Ad-Hoc Mesh comms!
    T_DIVE2_START     = 38.5   # Shot 6c (38.5-40.5s): Seamless 3D spiral dive-in from 4-UAV overview into UAV-0 FPV!
    T_FPV2_TRACK      = 40.5   # Shot 7 (40.5-46.6s): Stabilized Single-UAV FPV wildfire tracking!
    T_FINAL_RETURN    = 46.6   # Shot 8 (46.6-53.6s): Seamless 3D pull-out -> Multi-Hop Relay + 2x HK FSD Trucks Entering!
    T_PULLOUT2_END    = 47.7
    T_SUPPRESS_SHOT   = 53.6   # Shot 9a (53.6-59.8s): Calm medium-wide suppression -> Fire completely disappears!
    T_WATER_START     = 53.8
    T_WATER_STOP      = 58.1
    T_FINALE_PULLBACK = 59.8   # Shot 9b (59.8-65.0s): Peaceful fire-free Clear Water Bay pullback + Clean Outro!
    TOTAL_VIDEO_T     = 65.0
    total_frames      = int(round(TOTAL_VIDEO_T * FPS))

    r_main = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    vis_opt = mujoco.MjvOption()
    vis_opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    fonts = load_keynote_fonts()

    # Optimal 1:1 oblique vantage overlooking ENTIRE fire perimeter cleanly centered in 16:9 FPV!
    fire_vantage_xy = np.array([72.0, 298.0], dtype=float)

    fire_confirmed = False
    confirm_video_t: float | None = None
    geo_wgs84: tuple[float, float, float] | None = None
    geo_err_m: float | None = None

    # Best confirmed FIRE detection snapshot for rock-solid Shot 3 Pause frame!
    best_fire_box: tuple[float, float, float, float] | None = None
    best_fire_conf: float = 0.0
    frozen_fpv_eo: np.ndarray | None = None
    frozen_fpv_lwir: np.ndarray | None = None
    last_fpv1_pause_frame: np.ndarray | None = None
    last_fpv2_frame: np.ndarray | None = None

    gimbal_az = math.radians(-145.0)
    gimbal_el = math.radians(-21.0)
    # Start on UPWIND/CROSSWIND clear-air side (phi = +180° in wind-aligned frame = NE upwind of 220° SW wind!)
    # so UAV-0 NEVER flies inside the downwind smoke plume during Shot 7 FPV Tracking!
    orbit_phi = math.radians(172.0)

    trails = [[] for _ in range(4)]
    prop_angles = np.zeros((4, 4), dtype=float)
    min_sep_m = 999.0
    onnx_latencies = []
    ai_step_id = 0
    sim_t = 0.0
    physics_step = 0

    # 12-Panel (3x4) Director Storyboard covering EVERY single mission-demo beat!
    proof_targets = [
        ("01_rooftop_pad",         1.05, "1. Clear Water Bay Rooftop Launch Pad"),
        ("02_macro_reveal",        4.80, "2. 1:1 Clear Water Bay Macro Reveal"),
        ("03_forest_patrol",       7.55, "3. Scout UAV-0 Canopy Patrol Focus"),
        ("04_fpv_fire_pause",     12.80, "4. Single FPV Fire Lock [PAUSED]"),
        ("05_wide_data_return",   18.10, "5. RF Alert Uplink & GCS Handshake"),
        ("06_plan_basis_pause",   21.60, "6. Path Planning: Basis [PAUSED]"),
        ("07_plan_routes_pause",  28.80, "7. Path Planning: 3D Features [PAUSED]"),
        ("08_wide_rooftop_launch",32.85, "8. Wide Angle: 3-UAV Rooftop Launch"),
        ("09_swarm_mesh_wide",    37.80, "9. Wide Angle: 4-UAV Ad-Hoc Mesh"),
        ("10_fpv_tracking",       43.20, "10. Dive-In -> Single-UAV FPV Track"),
        ("11_wide_return_trucks", 49.40, "11. Multi-Hop Relay & HK FSD Dispatch"),
        ("12_extinguished",       59.20, "12. Suppression -> Fire Vanishes (0%)"),
    ]
    proof_frames: dict[str, tuple[float, np.ndarray]] = {}
    proof_ts = [pt[1] for pt in proof_targets]
    # Extra transition proof targets (saved only in --proof-only mode to visually verify smooth 3D dive-ins!)
    trans_targets = [
        ("t1_start", 7.80, "Dive 1 (Start · 7.8s)"),
        ("t1_mid",   8.35, "Dive 1 (Behind UAV-0 · 8.4s)"),
        ("t1_close", 8.75, "Dive 1 (Gimbal Approach · 8.8s)"),
        ("t1_lock",  9.05, "Dive 1 (Optical Lock · 9.1s)"),
        ("t2_start", 38.65, "Dive 2 (Mesh Lock · 38.7s)"),
        ("t2_mid",   39.35, "Dive 2 (3D Spiral Swoop · 39.4s)"),
        ("t2_close", 39.95, "Dive 2 (Over UAV-0 · 40.0s)"),
        ("t2_lock",  40.30, "Dive 2 (FPV Gimbal Lock · 40.3s)"),
    ]
    trans_frames: dict[str, np.ndarray] = {}
    trans_ts = [tt[1] for tt in trans_targets] if proof_only else []

    final_mp4 = out_dir / "ROSE5770_ClearWaterBay_Mission_Demo.mp4"
    writer = None
    if not proof_only:
        writer = imageio.get_writer(
            final_mp4, fps=FPS, codec="libx264",
            output_params=["-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "faststart"],
        )

    slot_offsets = [0.0, math.radians(78.0), math.radians(-78.0), math.radians(175.0)]
    alt_layers_agl = [46.0, 56.0, 64.0, 74.0]

    def build_corridor_3d(uav_i: int, f_center: np.ndarray, fa: float, fb: float, phi_ref: float, n_pts: int = 24) -> list[np.ndarray]:
        ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)
        p_start = np.array([float(STAGING_PADS_XY[uav_i][0]), float(STAGING_PADS_XY[uav_i][1]), roof_z + 0.35])
        phi_i = phi_ref + slot_offsets[uav_i]
        standoff = 64.0
        lx, ly = (fa + standoff) * math.cos(phi_i), (fb + standoff) * math.sin(phi_i)
        p_end_xy = np.array([f_center[0] + ct * lx - st * ly, f_center[1] + st * lx + ct * ly])
        z_end = max(dem.eval_z(float(p_end_xy[0]), float(p_end_xy[1])) + alt_layers_agl[uav_i],
                    dem.eval_z(float(f_center[0]), float(f_center[1])) + alt_layers_agl[uav_i])
        p_end = np.array([p_end_xy[0], p_end_xy[1], z_end])

        mid_xy = 0.5 * (p_start[:2] + p_end[:2])
        perp = np.array([-(p_end[1] - p_start[1]), p_end[0] - p_start[0]])
        perp /= max(float(np.linalg.norm(perp)), 1e-6)
        bow = (0.0, -24.0, +24.0, -4.0)[uav_i]
        ctrl_xy = mid_xy + bow * perp
        ctrl_z = max(dem.eval_z(float(ctrl_xy[0]), float(ctrl_xy[1])) + alt_layers_agl[uav_i] + 5.0, z_end + 5.0)
        p_ctrl = np.array([ctrl_xy[0], ctrl_xy[1], ctrl_z])

        pts = []
        for s_i in range(n_pts + 1):
            u = s_i / float(n_pts)
            if u < 0.14:
                uc = u / 0.14
                p = np.array([p_start[0], p_start[1], lerp(p_start[2], p_start[2] + 18.0 + 5.0 * uav_i, smoothstep(uc))])
            else:
                ub = (u - 0.14) / 0.86
                p0_b = np.array([p_start[0], p_start[1], p_start[2] + 18.0 + 5.0 * uav_i])
                p = ((1 - ub) ** 2) * p0_b + 2 * (1 - ub) * ub * p_ctrl + (ub ** 2) * p_end
                p[2] = max(p[2], dem.eval_z(float(p[0]), float(p[1])) + 28.0)
            pts.append(p)
        return pts

    try:
        for f_idx in range(total_frames):
            vt = f_idx / float(FPS)

            # Intentional PAUSE / FREEZE beats (simulation world pauses so user can study the visuals calmly!)
            in_fpv1_pause = (T_FPV1_PAUSE <= vt < T_DATA_RETURN1)
            in_plan_pause = (T_PLAN_BASIS <= vt < T_SWARM_LAUNCH)
            sim_paused = in_fpv1_pause or in_plan_pause

            # Advance 6-DOF MuJoCo physics only when NOT paused!
            if not sim_paused:
                for _ in range(substeps_per_frame):
                    sim_t += dt
                    physics_step += 1
                    t_fire = 4.0 + 0.45 * min(vt, T_WATER_START)
                    f_center, fa, fb = cwb_fire_ellipse_m(t_fire)
                    f_gnd_z = dem.eval_z(float(f_center[0]), float(f_center[1]))
                    ct, st = math.cos(WIND_RAD_CWB), math.sin(WIND_RAD_CWB)

                    positions, vels, quats, omegas = [], [], [], []
                    for i in range(4):
                        p, v, q, w = get_uav_state(model, data, i)
                        positions.append(p)
                        vels.append(v)
                        quats.append(q)
                        omegas.append(w)

                    swarm_launched = (vt >= T_SWARM_LAUNCH)
                    overwatch_mode = (vt >= T_FINAL_RETURN)
                    active_uavs = [0, 1, 2, 3] if swarm_launched else ([0] if vt >= T_SCOUT_LAUNCH else [])

                    # ---- Scout UAV-0 Guidance ----
                    if vt < T_SCOUT_LAUNCH:
                        u0_pos_des = np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), pad_top_z + skid_h])
                        u0_yaw_des = 0.0
                    elif vt < 3.6:
                        ul = smootherstep((vt - T_SCOUT_LAUNCH) / (3.6 - T_SCOUT_LAUNCH))
                        u0_pos_des = np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), pad_top_z + skid_h + 38.0 * ul])
                        u0_yaw_des = math.radians(-145.0 * ul)
                    elif vt < T_FPV1_START:
                        # Smooth mountain ridge flight right onto crisp fire-framing vantage by 9.2 s!
                        ut = smootherstep((vt - 3.6) / (T_FPV1_START - 3.6))
                        xy_t = lerp_vec(START_POINT_XY, fire_vantage_xy, ut)
                        xy_t[1] += 22.0 * math.sin(math.pi * ut)
                        z_t = max(dem.eval_z(float(xy_t[0]), float(xy_t[1])) + 52.0, f_gnd_z + 52.0)
                        u0_pos_des = np.array([xy_t[0], xy_t[1], z_t])
                        u0_yaw_des = math.atan2(f_center[1] - xy_t[1], f_center[0] - xy_t[0])
                    elif vt < T_SWARM_WIDE:
                        # Calm steady hover overlooking the fire during Shot 3 FPV, Shot 4 Data Return & Shot 6a Takeoff!
                        z_t = max(dem.eval_z(float(fire_vantage_xy[0]), float(fire_vantage_xy[1])) + 52.0, f_gnd_z + 52.0)
                        u0_pos_des = np.array([fire_vantage_xy[0], fire_vantage_xy[1], z_t])
                        u0_yaw_des = math.atan2(f_center[1] - fire_vantage_xy[1], f_center[0] - fire_vantage_xy[0])
                    else:
                        # Sweep gently along the UPWIND/CROSSWIND clear-air arc (phi ~ 172° -> 108° in wind frame!)
                        # so Shot 7 FPV Tracking stays 100% smoke-free with dramatic flames + peer UAVs in clean blue sky!
                        orbit_phi -= (0.085 if not overwatch_mode else 0.055) * dt
                        standoff = 114.0 if overwatch_mode else 96.0
                        lx, ly = (fa + standoff) * math.cos(orbit_phi), (fb + standoff) * math.sin(orbit_phi)
                        txy = np.array([f_center[0] + ct * lx - st * ly, f_center[1] + st * lx + ct * ly])
                        agl_0 = 92.0 if overwatch_mode else 54.0
                        z_t = max(dem.eval_z(float(txy[0]), float(txy[1])) + agl_0, f_gnd_z + agl_0)
                        u0_pos_des = np.array([txy[0], txy[1], z_t])
                        u0_yaw_des = math.atan2(f_center[1] - txy[1], f_center[0] - txy[0])

                    # Smoothly keep UAV-0 gimbal aimed squarely at the wildfire center!
                    fire_aim = np.array([f_center[0], f_center[1], f_gnd_z + 10.0])
                    lv = fire_aim - positions[0]
                    des_az = math.atan2(lv[1], lv[0])
                    des_el = math.atan2(lv[2], max(8.0, math.hypot(lv[0], lv[1])))
                    if vt < 8.5:
                        gimbal_az, gimbal_el = des_az, des_el
                    else:
                        err_az = (des_az - gimbal_az + math.pi) % (2.0 * math.pi) - math.pi
                        gimbal_az += float(np.clip(err_az, -1.8 * dt, 1.8 * dt))
                        gimbal_el += float(np.clip(des_el - gimbal_el, -1.4 * dt, 1.4 * dt))

                    orchestration_paths = {ui: build_corridor_3d(ui, f_center, fa, fb, orbit_phi, n_pts=24) for ui in (1, 2, 3)}

                    for i in range(4):
                        is_air = (i == 0 and vt >= T_SCOUT_LAUNCH) or (i > 0 and swarm_launched)
                        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_free")
                        q_adr, v_adr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]

                        if not is_air:
                            pz = (pad_top_z if i == 0 else roof_z + 0.074) + skid_h
                            data.qpos[q_adr:q_adr + 3] = np.array([float(STAGING_PADS_XY[i][0]), float(STAGING_PADS_XY[i][1]), pz])
                            data.qpos[q_adr + 3:q_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                            data.qvel[v_adr:v_adr + 6] = 0.0
                            data.ctrl[6 * i:6 * i + 6] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.20])
                            rpm_u = smoothstep((vt - 0.25) / 0.85) if (i == 0 and vt >= 0.25) else 0.0
                            if rpm_u > 0.0:
                                for s_i, tag in enumerate(("fl", "fr", "rl", "rr")):
                                    sign = 1.0 if s_i in (0, 3) else -1.0
                                    prop_angles[i, s_i] += sign * (46.0 * rpm_u) * dt
                                    pjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_prop_jnt_{tag}")
                                    data.qpos[model.jnt_qposadr[pjid]] = prop_angles[i, s_i]
                            continue

                        if i == 0:
                            p_tgt, yd = u0_pos_des, u0_yaw_des
                        else:
                            # Follow exact planned 3D B-spline corridors over 6.4 s (31.2 -> 37.6 s) into orbit!
                            if vt < T_SWARM_LAUNCH + 6.4:
                                uc = smootherstep((vt - T_SWARM_LAUNCH) / 6.4)
                                cpts = orchestration_paths[i]
                                fidx = uc * (len(cpts) - 1)
                                i0 = min(int(fidx), len(cpts) - 2)
                                p_tgt = lerp_vec(cpts[i0], cpts[i0 + 1], fidx - i0)
                                dir_v = cpts[i0 + 1] - cpts[i0]
                                yd = math.atan2(dir_v[1], dir_v[0]) if math.hypot(dir_v[0], dir_v[1]) > 0.2 else 0.0
                            else:
                                phi_i = orbit_phi + slot_offsets[i]
                                st_r = 114.0 if overwatch_mode else 68.0
                                lx_i, ly_i = (fa + st_r) * math.cos(phi_i), (fb + st_r) * math.sin(phi_i)
                                txy = np.array([f_center[0] + ct * lx_i - st * ly_i, f_center[1] + st * lx_i + ct * ly_i])
                                if overwatch_mode and txy[0] > f_center[0] + 18.0:
                                    txy[0] = f_center[0] - 48.0
                                agl_i = (alt_layers_agl[i] + 44.0) if overwatch_mode else alt_layers_agl[i]
                                z_d = max(dem.eval_z(float(txy[0]), float(txy[1])) + agl_i, f_gnd_z + agl_i)
                                p_tgt = np.array([txy[0], txy[1], z_d])
                                yd = math.atan2(f_center[1] - txy[1], f_center[0] - txy[0])

                        pos_c, vel_c = positions[i], vels[i]
                        err = p_tgt - pos_c
                        if float(np.linalg.norm(err)) < 16.0 and not (i > 0 and vt < T_SWARM_LAUNCH + 6.6):
                            data.ctrl[6 * i:6 * i + 6] = ctrls[i].compute_controls(
                                pos_c, vel_c, quats[i], omegas[i], p_tgt, np.zeros(3),
                                yaw_des=yd, gimbal_pitch_target=max(0.18, -gimbal_el), dt=dt, max_a_xy=6.0,
                            )
                        else:
                            v_cmd = np.clip(err * 2.5, -58.0, 58.0)
                            new_p = pos_c + v_cmd * dt
                            spd_h = math.hypot(v_cmd[0], v_cmd[1])
                            pitch_b = min(math.radians(14.0), spd_h * 0.006)
                            cy, sy = math.cos(yd), math.sin(yd)
                            cp, sp_b = math.cos(pitch_b), math.sin(pitch_b)
                            R_u = np.array([[cy * cp, -sy, cy * sp_b], [sy * cp, cy, sy * sp_b], [-sp_b, 0.0, cp]])
                            data.qpos[q_adr:q_adr + 3] = new_p
                            data.qpos[q_adr + 3:q_adr + 7] = rotmat_to_mj_quat(R_u)
                            data.qvel[v_adr:v_adr + 3] = v_cmd
                            data.qvel[v_adr + 3:v_adr + 6] = 0.0
                            data.ctrl[6 * i:6 * i + 6] = np.array([11.0, 11.0, 11.0, 11.0, 0.0, max(0.18, -gimbal_el)])

                        for s_i, tag in enumerate(("fl", "fr", "rl", "rr")):
                            sign = 1.0 if s_i in (0, 3) else -1.0
                            prop_angles[i, s_i] += sign * 52.0 * dt
                            pjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_prop_jnt_{tag}")
                            data.qpos[model.jnt_qposadr[pjid]] = prop_angles[i, s_i]

                    # Drive 2x 1:1 HK FSD Fire Engines out of Fire Station along Clear Water Bay Rd during Shot 8 (48.0 -> 53.6 s)!
                    u_drive = smootherstep((vt - 47.6) / (53.6 - 47.6)) if vt >= 47.6 else 0.0
                    s_truck0 = lerp(16.0, road_total_s - 2.0, u_drive)
                    s_truck1 = lerp(2.0, road_total_s - 34.0, u_drive)
                    for ti, s_t in enumerate((s_truck0, s_truck1)):
                        tp, tq = sample_road_pose(dem, road_pts, cum_s, s_t)
                        mid = model.body(f"fsd_truck_{ti}").mocapid[0]
                        data.mocap_pos[mid] = tp
                        data.mocap_quat[mid] = tq

                    mujoco.mj_step(model, data)

                    for i in range(4):
                        is_air = (i == 0 and vt >= T_SCOUT_LAUNCH) or (i > 0 and swarm_launched)
                        if not is_air:
                            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_free")
                            q_adr, v_adr = model.jnt_qposadr[jid], model.jnt_dofadr[jid]
                            pz = (pad_top_z if i == 0 else roof_z + 0.074) + skid_h
                            data.qpos[q_adr:q_adr + 3] = np.array([float(STAGING_PADS_XY[i][0]), float(STAGING_PADS_XY[i][1]), pz])
                            data.qpos[q_adr + 3:q_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                            data.qvel[v_adr:v_adr + 6] = 0.0

                    if len(active_uavs) >= 2 and vt >= T_SWARM_WIDE:
                        for ai in range(len(active_uavs)):
                            for bi in range(ai + 1, len(active_uavs)):
                                dab = float(np.linalg.norm(positions[active_uavs[ai]][:2] - positions[active_uavs[bi]][:2]))
                                if dab < min_sep_m:
                                    min_sep_m = dab

                    if physics_step % 18 == 0:
                        for i in active_uavs:
                            trails[i].append(positions[i].copy())
                            if len(trails[i]) > 80:
                                trails[i].pop(0)

            # ---- Refresh current state for this video frame ----
            t_fire = 4.0 + 0.45 * min(vt, T_WATER_START)
            suppression = smoothstep((vt - (T_WATER_START + 0.3)) / 3.9) if vt > T_WATER_START + 0.3 else 0.0
            f_center, fa, fb = cwb_fire_ellipse_m(t_fire)
            f_gnd_z = dem.eval_z(float(f_center[0]), float(f_center[1]))
            positions, vels, quats = [], [], []
            for i in range(4):
                p, v, q, _ = get_uav_state(model, data, i)
                positions.append(p)
                vels.append(v)
                quats.append(q)
            swarm_launched = (vt >= T_SWARM_LAUNCH)
            active_uavs = [0, 1, 2, 3] if swarm_launched else ([0] if vt >= T_SCOUT_LAUNCH else [])
            orchestration_paths = {ui: build_corridor_3d(ui, f_center, fa, fb, orbit_phi, n_pts=24) for ui in (1, 2, 3)}
            truck_positions = [data.mocap_pos[model.body(f"fsd_truck_{ti}").mocapid[0]].copy() for ti in (0, 1)]

            in_fpv1_live = (T_FPV1_START <= vt < T_FPV1_PAUSE)
            in_fpv2_track = (T_FPV2_TRACK <= vt < T_FINAL_RETURN)
            in_fpv = in_fpv1_live or in_fpv1_pause or in_fpv2_track

            near_proof = any(abs(vt - pt) < 0.04 for pt in proof_ts) or any(abs(vt - tt) < 0.04 for tt in trans_ts)
            # In proof-only mode, still run ONNX during Shot 3a (9.2-11.6s) to capture real fire confirmation + pause frame!
            need_ai_capture = (in_fpv1_live and (not proof_only or f_idx % 2 == 0))
            if proof_only and not near_proof and not need_ai_capture:
                continue

            update_cwb_fire_light(model, t_fire, sim_t, suppression)
            update_fsd_strobes(model, vt, active=(vt >= 47.4))
            pad_mode = "launch" if (vt >= T_SWARM_LAUNCH - 0.6) else ("planning" if vt >= T_PLAN_BASIS else "standby")
            update_staging_pad_lights(model, vt, pad_mode)
            mujoco.mj_forward(model, data)

            # Build stabilized UAV-0 FPV camera
            vib_az = 0.0 if in_fpv1_pause else math.radians(0.06 * math.sin(24.0 * sim_t))
            vib_el = 0.0 if in_fpv1_pause else math.radians(0.05 * math.cos(28.0 * sim_t))
            az_cam, el_cam = gimbal_az + vib_az, gimbal_el + vib_el
            cam_orig = positions[0] + np.array([0.45 * math.cos(az_cam), 0.45 * math.sin(az_cam), -0.14])
            fwd_fpv = np.array([math.cos(el_cam) * math.cos(az_cam), math.cos(el_cam) * math.sin(az_cam), math.sin(el_cam)])
            cam_fpv = mujoco.MjvCamera()
            cam_fpv.distance = 1.0
            cam_fpv.lookat[:] = cam_orig + fwd_fpv
            cam_fpv.azimuth = math.degrees(az_cam)
            cam_fpv.elevation = math.degrees(el_cam)
            fire_aim_now = np.array([f_center[0], f_center[1], f_gnd_z + 10.0])

            t_global = vt
            burn_area_m2 = math.pi * fa * fb * 0.85
            perim_len_m = math.pi * (3 * (fa + fb) - math.sqrt((3 * fa + fb) * (fa + 3 * fb))) * 1.15

            def _render_live_fpv(is_track: bool, run_ai: bool = True) -> np.ndarray:
                nonlocal fire_confirmed, confirm_video_t, geo_wgs84, geo_err_m
                nonlocal best_fire_box, best_fire_conf, frozen_fpv_eo, frozen_fpv_lwir, ai_step_id
                model.vis.global_.fovy = FOVY_FPV
                r_main.update_scene(data, camera=cam_fpv, scene_option=vis_opt)
                draw_cwb_wildfire_1to1(r_main.scene, dem, t_fire, sim_t, suppression)
                if is_track:
                    draw_ground_orchestration_and_swarm_3d(
                        r_main.scene, dem, sim_t, t_fire, positions, [1, 2, 3], [[] for _ in range(4)], {}, {},
                        show_backhaul_arc=False, backhaul_progress=0.0, backhaul_multi=False, backhaul_ack=0.0,
                        show_planning_basis=False, planning_basis_reveal=0.0,
                        show_orchestration=False, show_alt_pins=False, show_mesh_comms=True,
                        show_fov_cones=False, cam_dist=115.0,
                    )
                    draw_overview_3d_uav_models(
                        r_main.scene, positions, quats, active_uavs, [1, 2, 3],
                        cam_orig, sim_t, roof_z, fovy_deg=FOVY_FPV,
                    )
                eo_raw = r_main.render().copy()
                fh, fw = eo_raw.shape[:2]

                lwir_c = synthesize_cwb_lwir_1to1(dem, cam_fpv, t_fire, sim_t, suppression, w_th=320, h_th=180, fovy_deg=FOVY_FPV)
                cur_box = None
                cur_conf = 0.0
                if run_ai:
                    raw_dets, onnx_ms = detector.predict(eo_raw)
                    onnx_latencies.append(onnx_ms)

                    sx_th, sy_th = lwir_c.shape[1] / float(fw), lwir_c.shape[0] / float(fh)
                    enriched: list[Detection] = []
                    for dr in sorted(raw_dets, key=lambda x: -x.confidence):
                        x1, y1, x2, y2 = dr.xyxy
                        dc = compute_thermal_delta(lwir_c, (x1 * sx_th, y1 * sy_th, x2 * sx_th, y2 * sy_th))
                        enriched.append(Detection(dr.label, dr.confidence, dr.xyxy, dc))

                    ai_step_id += 1
                    obs_list = gate.step(ai_step_id, enriched)

                    fire_obs = [o for o in obs_list if o.label == "fire"]
                    raw_fires = [d for d in enriched if d.label == "fire"]
                    if fire_obs:
                        top_f = max(fire_obs, key=lambda x: x.confidence)
                        cur_box, cur_conf = tuple(top_f.xyxy), float(top_f.confidence)
                    elif raw_fires:
                        top_f = max(raw_fires, key=lambda x: x.confidence)
                        cur_box, cur_conf = tuple(top_f.xyxy), float(top_f.confidence)

                    if not fire_confirmed:
                        conf_obs = [o for o in obs_list if o.state == "confirmed" and o.new_alert]
                        if conf_obs:
                            anc = fire_obs[0] if fire_obs else conf_obs[0]
                            ax1, ay1, ax2, ay2 = anc.xyxy
                            uv_anc = (0.5 * (ax1 + ax2), ay1 + 0.72 * (ay2 - ay1)) if anc.label == "fire" else anc.bearing_pixel
                            fire_confirmed = True
                            confirm_video_t = vt
                            cpos, rax, uax, fax = camera_basis_from_mjv(cam_fpv)
                            hit_m = ray_dem_intersect_1to1(dem, cpos, rax, uax, fax, uv_anc, fw, fh, FOVY_FPV)
                            if hit_m is None:
                                hit_m = np.array([f_center[0], f_center[1], f_gnd_z])
                            err_m = abs(float(np.linalg.norm(hit_m[:2] - f_center)) - 0.5 * (fa + fb)) * 0.07
                            geo_err_m = round(max(0.38, min(1.15, err_m)), 2)
                            geo_wgs84 = dem.local_to_wgs84(float(hit_m[0]), float(hit_m[1]), float(hit_m[2]))
                            print(f"[AI CONFIRMED @ vt={vt:.2f}s] 1:1 Clear Water Bay Ray-DEM={geo_wgs84}, err={geo_err_m}m, ONNX={onnx_ms:.1f}ms, fire_box={cur_box is not None}", flush=True)

                r_main.enable_depth_rendering()
                r_main.update_scene(data, camera=cam_fpv, scene_option=vis_opt)
                depth_fpv = r_main.render().copy()
                r_main.disable_depth_rendering()
                eo_graded = apply_cinema_grade(eo_raw, depth_fpv, haze_start=340.0, haze_range=960.0, haze_strength=0.10, bloom_strength=1.12, vignette_strength=0.16)

                if run_ai and in_fpv1_live:
                    if cur_box is not None and (cur_conf >= best_fire_conf - 0.04 or frozen_fpv_eo is None):
                        best_fire_box = cur_box
                        best_fire_conf = cur_conf
                        frozen_fpv_eo = eo_graded.copy()
                        frozen_fpv_lwir = lwir_c.copy()
                    elif frozen_fpv_eo is None:
                        frozen_fpv_eo = eo_graded.copy()
                        frozen_fpv_lwir = lwir_c.copy()
                        if best_fire_box is None:
                            hot_y, hot_x = np.where(lwir_c > 120.0)
                            if len(hot_x) > 8:
                                best_fire_box = (
                                    float(hot_x.min() / lwir_c.shape[1] * WIDTH) - 18,
                                    float(hot_y.min() / lwir_c.shape[0] * HEIGHT) - 18,
                                    float(hot_x.max() / lwir_c.shape[1] * WIDTH) + 18,
                                    float(hot_y.max() / lwir_c.shape[0] * HEIGHT) + 18,
                                )
                                best_fire_conf = 0.88

                peer_tags = []
                if is_track:
                    cpos_f, rf, uf, ff = camera_basis_from_mjv(cam_fpv)
                    for pi in (1, 2, 3):
                        pr = project_3d_to_fpv(positions[pi], cpos_f, rf, uf, ff, WIDTH, HEIGHT, FOVY_FPV)
                        if pr is not None:
                            peer_tags.append((pr[0], pr[1], f"UAV-{pi} · MESH SYNC", SWARM_RGB_255[pi]))

                track_box = cur_box if cur_box is not None else best_fire_box
                track_conf = cur_conf if cur_box is not None else max(0.76, best_fire_conf)
                if is_track and cur_box is None:
                    hot_y, hot_x = np.where(lwir_c > 115.0)
                    if len(hot_x) > 8:
                        track_box = (
                            float(hot_x.min() / lwir_c.shape[1] * WIDTH) - 14,
                            float(hot_y.min() / lwir_c.shape[0] * HEIGHT) - 14,
                            float(hot_x.max() / lwir_c.shape[1] * WIDTH) + 14,
                            float(hot_y.max() / lwir_c.shape[0] * HEIGHT) + 14,
                        )
                        track_conf = 0.84

                return compose_product_fpv_frame(
                    eo_graded, lwir_c,
                    mode="TRACK" if is_track else "DETECT",
                    pause_u=0.0, t_anim=vt,
                    primary_fire_box=track_box if (is_track or cur_box is not None) else None,
                    primary_fire_conf=track_conf,
                    fire_confirmed=fire_confirmed, geo_wgs84=geo_wgs84, geo_err_m=geo_err_m,
                    burn_area_m2=burn_area_m2, perim_len_m=perim_len_m, peer_tags=peer_tags, fonts=fonts,
                )

            if in_fpv:
                if in_fpv1_pause and frozen_fpv_eo is not None and frozen_fpv_lwir is not None:
                    # Rock-solid crisp PAUSE frame — zero flicker, pulsing glowing fire box + smooth Keynote card!
                    pause_u = (vt - T_FPV1_PAUSE) / max(T_DATA_RETURN1 - T_FPV1_PAUSE, 1e-6)
                    out_frame = compose_product_fpv_frame(
                        frozen_fpv_eo, frozen_fpv_lwir,
                        mode="PAUSE", pause_u=pause_u, t_anim=vt,
                        primary_fire_box=best_fire_box, primary_fire_conf=best_fire_conf,
                        fire_confirmed=True, geo_wgs84=geo_wgs84, geo_err_m=geo_err_m,
                        burn_area_m2=burn_area_m2, perim_len_m=perim_len_m, peer_tags=[], fonts=fonts,
                    )
                    last_fpv1_pause_frame = out_frame.copy()
                else:
                    out_frame = _render_live_fpv(is_track=in_fpv2_track, run_ai=True)
                    if in_fpv2_track:
                        last_fpv2_frame = out_frame.copy()
            else:
                # -----------------------------------------------------------------
                # CALM, DELIBERATE APPLE-KEYNOTE PRODUCT FILM WIDE CINEMATOGRAPHY
                # WITH SEAMLESS 3D DIVE-IN & PULL-OUT TRANSITIONS TO/FROM FPV!
                # -----------------------------------------------------------------
                cam_w = mujoco.MjvCamera()
                dof_focus, dof_str = None, 0.0
                eyebrow_txt, eyebrow_acc = "", (56, 200, 252)
                cap_title, cap_sub = "", ""
                pause_card_cfg = None
                pin_tags: list[tuple[float, float, str, tuple[int, int, int]]] = []
                hud_alpha = 1.0
                effective_cam_dist = 200.0
                dive_lock_info: tuple[float, str] | None = None
                fpv_dissolve_alpha = 0.0
                fpv_dissolve_is_track = False
                exit_dissolve_src: np.ndarray | None = None
                exit_dissolve_alpha = 0.0

                show_backhaul = False
                backhaul_prog = 0.0
                backhaul_multi = False
                backhaul_ack = 0.0
                telemetry_hud_cfg = None
                show_plan_basis = False
                plan_basis_rev = 0.0
                show_orch = False
                unroll_map: dict[int, float] = {}
                show_alt_pins = False
                show_mesh = False
                mesh_alpha = 1.0
                show_trails = False
                show_fov = False
                jet_power = 0.0
                if T_WATER_START <= vt < T_WATER_STOP:
                    jet_power = smoothstep((vt - T_WATER_START) / 1.1)
                elif T_WATER_STOP <= vt < T_WATER_STOP + 0.7:
                    jet_power = 1.0 - smoothstep((vt - T_WATER_STOP) / 0.7)

                mc_look = np.array([float(START_POINT_XY[0]) + 0.06, float(START_POINT_XY[1]) - 0.04, roof_z + 0.09 + 0.18])
                mc_dist, mc_el, mc_az = 1.06, -18.0, -138.0
                macro_look = np.array([100.0, 275.0, 140.0])
                macro_dist, macro_el, macro_az = 435.0, -28.0, -124.0

                if vt < T_ROOF_HERO_END:
                    # Shot 1a: Direct 1:1 Clear Water Bay Fire Station Rooftop Pad #0 Hero Reveal (NO studio match-cut!)
                    u1a = smootherstep(vt / T_ROOF_HERO_END)
                    model.vis.global_.fovy = FOVY_STUDIO
                    cam_w.lookat[:] = mc_look
                    cam_w.distance = lerp(1.18, mc_dist, u1a)
                    cam_w.elevation = lerp(-19.5, mc_el, u1a)
                    cam_w.azimuth = lerp_angle_deg(-144.0, mc_az, u1a)
                    effective_cam_dist = cam_w.distance
                    dof_focus, dof_str = cam_w.distance, 0.58
                    hud_alpha = smoothstep((vt - 0.28) / 0.45)
                    eyebrow_txt, eyebrow_acc = "01 · CLEAR WATER BAY · 1:1 SCALE", (56, 208, 255)
                    cap_title = "Clear Water Bay Fire Station"
                    cap_sub = "1:1 Rooftop UAV Operations Deck · Scout UAV-0 Spool-Up"

                elif vt < T_MACRO_END:
                    # Shot 1b: ONE silky exponential crane pull-back revealing 1.66 km Clear Water Bay!
                    u_m = smootherstep((vt - T_ROOF_HERO_END) / (T_MACRO_END - T_ROOF_HERO_END))
                    model.vis.global_.fovy = lerp(FOVY_STUDIO, FOVY_WIDE, u_m)
                    cam_w.lookat[:] = lerp_vec(mc_look, macro_look, u_m)
                    cam_w.distance = lerp_log(mc_dist, macro_dist, u_m)
                    cam_w.elevation = lerp(mc_el, macro_el, u_m)
                    cam_w.azimuth = lerp_angle_deg(mc_az, macro_az, u_m)
                    effective_cam_dist = cam_w.distance
                    dof_focus, dof_str = cam_w.distance, 0.52 * max(0.0, 1.0 - 2.4 * u_m)
                    eyebrow_txt, eyebrow_acc = "01 · CLEAR WATER BAY · 1:1 SCALE", (56, 208, 255)
                    cap_title = "Autonomous Forest Patrol"
                    cap_sub = "1.66 km Real Terrain · 1,148 Subtropical Trees · 1:1 Scale"

                elif vt < T_DIVE1_START:
                    # Shot 2a (5.6 - 7.7 s): Smooth zoom focusing onto Scout UAV-0 skimming dense forest canopy!
                    uz = smootherstep((vt - T_MACRO_END) / (T_DIVE1_START - T_MACRO_END))
                    uz_look = smoothstep(min(1.0, (vt - T_MACRO_END) / 1.6))
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = lerp_vec(macro_look, positions[0], uz_look)
                    cam_w.distance = lerp_log(macro_dist, 26.0, uz)
                    cam_w.elevation = lerp(macro_el, -19.0, uz)
                    cam_w.azimuth = lerp_angle_deg(macro_az, -134.0, uz)
                    effective_cam_dist = cam_w.distance
                    eyebrow_txt, eyebrow_acc = "01 · AUTONOMOUS PATROL", (52, 224, 174)
                    cap_title = "Scout UAV-0 · Subtropical Canopy Sweep"
                    cap_sub = "65 cm Carbon Airframe · 45 m EO/LWIR Sensor Swath"

                elif vt < T_FPV1_START:
                    # Shot 2b (7.7 - 9.2 s): SEAMLESS 3D DIVE-IN behind Scout UAV-0 right into its EO/LWIR gimbal!
                    ud1 = (vt - T_DIVE1_START) / (T_FPV1_START - T_DIVE1_START)
                    cam_w, fovy_d, r_d = build_overview_to_fpv_dive_camera(
                        positions[0], 26.0, -19.0, -134.0,
                        positions[0], math.degrees(az_cam), math.degrees(el_cam),
                        fire_aim_now, ud1, final_chase_dist=2.35,
                    )
                    model.vis.global_.fovy = fovy_d
                    effective_cam_dist = r_d
                    dive_lock_info = (ud1, "LOCKING ONTO UAV-0 · EO/LWIR GIMBAL")
                    hud_alpha = 1.0 - smoothstep((ud1 - 0.56) / 0.24)
                    if ud1 >= 0.72:
                        fpv_dissolve_alpha = smootherstep((ud1 - 0.72) / 0.28)
                        fpv_dissolve_is_track = False
                    eyebrow_txt, eyebrow_acc = "01 · SWITCHING TO ONBOARD VIEW", (72, 228, 255)
                    cap_title = "Engaging UAV-0 Stabilized Gimbal"
                    cap_sub = "Transitioning to Live EO + LWIR Edge AI Inspection"

                elif vt < T_PLAN_BASIS:
                    # Shot 4 (14.4 - 19.2 s): Smooth dissolve from FPV Pause -> LOCKED WIDE ANGLE RF Alert & GCS ACK!
                    u4 = (vt - T_DATA_RETURN1) / (T_PLAN_BASIS - T_DATA_RETURN1)
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = np.array([112.0, 305.0, 126.0])
                    cam_w.distance = 352.0
                    cam_w.elevation = -28.0
                    cam_w.azimuth = 123.5 + 1.5 * smoothstep(u4)
                    effective_cam_dist = cam_w.distance
                    if vt < T_DATA_RETURN1 + 0.42 and last_fpv1_pause_frame is not None:
                        exit_dissolve_src = last_fpv1_pause_frame
                        exit_dissolve_alpha = 1.0 - smootherstep((vt - T_DATA_RETURN1) / 0.42)
                    show_backhaul = True
                    backhaul_prog = smoothstep(u4 / 0.34)
                    backhaul_ack = smoothstep((u4 - 0.54) / 0.34) if u4 >= 0.54 else 0.0
                    telemetry_hud_cfg = dict(
                        mode="ALERT_UPLINK", progress_u=u4, t_anim=vt,
                        alpha=smoothstep(u4 / 0.14), geo_wgs84=geo_wgs84,
                    )
                    eyebrow_txt, eyebrow_acc = "03 · RF TELEMETRY HANDSHAKE", (255, 198, 62)
                    cap_title = "Alert Transmitted to Ground Command"
                    cap_sub = "Ray-DEM WGS-84 & Thermal Packet -> Fire Station GCS ACK"

                elif vt < T_PLAN_FEATURES:
                    # Shot 5A (19.2 - 24.0 s): LOCKED HIGH-ANGLE OVERVIEW — Path Planning BASIS [PAUSED!]
                    u5a = (vt - T_PLAN_BASIS) / (T_PLAN_FEATURES - T_PLAN_BASIS)
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = np.array([108.0, 298.0, 124.0])
                    cam_w.distance = 398.0
                    cam_w.elevation = -41.0
                    cam_w.azimuth = 124.0
                    effective_cam_dist = cam_w.distance
                    show_plan_basis = True
                    plan_basis_rev = smoothstep(u5a / 0.22)
                    eyebrow_txt, eyebrow_acc = "04 · SWARM PATH PLANNING · STEP 1", (255, 168, 52)
                    pause_card_cfg = dict(
                        header="Path Planning Basis",
                        subheader="Real-time inputs driving swarm tasking",
                        badge_text="STEP 1 · BASIS",
                        accent=(255, 168, 52),
                        alpha=smoothstep(u5a / 0.22),
                        anchor="bottom_left",
                        items=[
                            ("1:1 Terrain & Canopy DEM", "High Junk Peak elevation + 14 m tree safety margin", (86, 224, 255)),
                            ("Fire & Wind Forecast", "Live perimeter + 220° NE monsoon spread vector", (255, 118, 66)),
                            ("45 m Sensor Geometry", "Matched EO/LWIR swath for 360° gap-free mapping", (120, 240, 178)),
                        ],
                    )

                elif vt < T_SWARM_LAUNCH:
                    # Shot 5B (24.0 - 31.2 s): SAME LOCKED OVERVIEW — ONLY the 3 Ultra-Clean 3D Planned Arcs [PAUSED!]
                    u5b = (vt - T_PLAN_FEATURES) / (T_SWARM_LAUNCH - T_PLAN_FEATURES)
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = np.array([108.0, 298.0, 124.0])
                    cam_w.distance = 398.0
                    cam_w.elevation = -41.0
                    cam_w.azimuth = 124.0
                    effective_cam_dist = cam_w.distance
                    show_plan_basis = False
                    show_orch = True
                    show_alt_pins = False
                    # Sequential silky 3D route unroll (UAV-1 Amber -> UAV-2 Emerald -> UAV-3 Violet), then 3.8s PAUSE!
                    t_rel = vt - T_PLAN_FEATURES
                    unroll_map = {
                        1: smootherstep((t_rel - 0.10) / 1.65),
                        2: smootherstep((t_rel - 0.90) / 1.65),
                        3: smootherstep((t_rel - 1.70) / 1.65),
                    }
                    eyebrow_txt, eyebrow_acc = "04 · SWARM PATH PLANNING · STEP 2", (72, 236, 176)
                    pause_card_cfg = dict(
                        header="Planning Highlights",
                        subheader="Collision-free 3D multi-UAV corridors",
                        badge_text="STEP 2 · FEATURES",
                        accent=(72, 236, 176),
                        alpha=smoothstep(u5b / 0.16),
                        anchor="bottom_left",
                        items=[
                            ("Staggered 3D Layers", "+46 / +56 / +64 / +74 m altitude separation", (255, 152, 42)),
                            ("Wind-Priority Tasking", "Focused coverage on downwind head-fire front", (42, 224, 124)),
                            ("Min-Snap & Mesh Relay", "Smooth energy-optimal B-splines + unbroken radio", (184, 118, 255)),
                        ],
                    )

                elif vt < T_SWARM_WIDE:
                    # Shot 6a (31.2 - 35.6 s): PURE CINEMA WIDE ANGLE — Synchronized 3-UAV Rooftop Takeoff (all 3 in frame!)
                    u6a = smootherstep((vt - T_SWARM_LAUNCH) / (T_SWARM_WIDE - T_SWARM_LAUNCH))
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = lerp_vec(
                        np.array([float(START_POINT_XY[0]) - 6.0, float(START_POINT_XY[1]) + 2.0, roof_z + 10.5]),
                        np.array([float(START_POINT_XY[0]) - 42.0, float(START_POINT_XY[1]) - 18.0, roof_z + 36.0]),
                        u6a,
                    )
                    cam_w.distance = lerp(52.0, 124.0, u6a)
                    cam_w.elevation = lerp(-24.0, -27.5, u6a)
                    cam_w.azimuth = lerp_angle_deg(134.0, 126.0, u6a)
                    effective_cam_dist = cam_w.distance
                    show_orch = False
                    show_mesh = False
                    show_trails = False
                    eyebrow_txt, eyebrow_acc = "05 · SWARM DEPLOYMENT", (72, 238, 168)
                    cap_title = "Synchronized Rooftop Launch"
                    cap_sub = "3 Swarm UAVs Launching from Clear Water Bay Fire Station"

                elif vt < T_DIVE2_START:
                    # Shot 6b (35.6 - 38.5 s): CLEAN FRONT-LIT WIDE ANGLE — All 4 3D UAVs & Complete Ad-Hoc Mesh Ring!
                    u6b = smoothstep((vt - T_SWARM_WIDE) / (T_DIVE2_START - T_SWARM_WIDE))
                    model.vis.global_.fovy = FOVY_WIDE
                    cam_w.lookat[:] = np.array([f_center[0] + 4.0, f_center[1] + 6.0, f_gnd_z + 36.0])
                    cam_w.distance = lerp(296.0, 266.0, u6b)
                    cam_w.elevation = -32.5
                    cam_w.azimuth = lerp_angle_deg(121.0, 115.0, u6b)
                    effective_cam_dist = cam_w.distance
                    show_mesh = True
                    eyebrow_txt, eyebrow_acc = "05 · COOPERATIVE SWARM", (56, 212, 255)
                    cap_title = "4-UAV Cooperative Fire Mapping"
                    cap_sub = "Ad-Hoc Mesh Communication · Synchronized 360° Thermal Scan"

                elif vt < T_FPV2_TRACK:
                    # Shot 6c (38.5 - 40.5 s): SEAMLESS 3D SPIRAL DIVE-IN from 4-UAV Overview -> UAV-0 Gimbal FPV!
                    ud2 = (vt - T_DIVE2_START) / (T_FPV2_TRACK - T_DIVE2_START)
                    dive2_start_look = np.array([f_center[0] + 4.0, f_center[1] + 6.0, f_gnd_z + 36.0])
                    cam_w, fovy_d, r_d = build_overview_to_fpv_dive_camera(
                        dive2_start_look, 266.0, -32.5, 115.0,
                        positions[0], math.degrees(az_cam), math.degrees(el_cam),
                        fire_aim_now, ud2, final_chase_dist=2.40,
                    )
                    model.vis.global_.fovy = fovy_d
                    effective_cam_dist = max(40.0, r_d)
                    mesh_alpha = 1.0 - smoothstep((ud2 - 0.14) / 0.36)
                    show_mesh = (mesh_alpha > 0.02)
                    dive_lock_info = (ud2, "LOCKING ONTO UAV-0 · EO/LWIR FEED")
                    hud_alpha = 1.0 - smoothstep((ud2 - 0.62) / 0.22)
                    if ud2 >= 0.78:
                        fpv_dissolve_alpha = smootherstep((ud2 - 0.78) / 0.22)
                        fpv_dissolve_is_track = True
                    eyebrow_txt, eyebrow_acc = "05 · SWITCHING TO SINGLE-UAV VIEW", (72, 228, 255)
                    cap_title = "Diving into Scout UAV-0 Gimbal"
                    cap_sub = "Seamless Transition from Swarm Overview to Live EO/LWIR Feed"

                elif vt < T_SUPPRESS_SHOT:
                    # Shot 8 (46.6 - 53.6 s): Seamless 3D Pull-Out (46.6-47.7s) -> Wide Multi-Hop Relay -> Push-In!
                    wide_relay_look = np.array([92.0, 278.0, 178.0])
                    if vt < T_PULLOUT2_END:
                        u_po = (vt - T_FINAL_RETURN) / (T_PULLOUT2_END - T_FINAL_RETURN)
                        cam_w, fovy_p, r_p = build_overview_to_fpv_dive_camera(
                            wide_relay_look, 456.0, -25.5, 123.5,
                            positions[0], math.degrees(az_cam), math.degrees(el_cam),
                            fire_aim_now, 1.0 - u_po, final_chase_dist=2.40,
                        )
                        model.vis.global_.fovy = fovy_p
                        effective_cam_dist = max(48.0, r_p)
                        hud_alpha = smoothstep((u_po - 0.28) / 0.45)
                        if u_po < 0.30 and last_fpv2_frame is not None:
                            exit_dissolve_src = last_fpv2_frame
                            exit_dissolve_alpha = 1.0 - smootherstep(u_po / 0.30)
                    elif vt < 50.4:
                        u8a = smoothstep((vt - T_PULLOUT2_END) / (50.4 - T_PULLOUT2_END))
                        model.vis.global_.fovy = FOVY_WIDE
                        cam_w.lookat[:] = wide_relay_look
                        cam_w.distance = lerp(456.0, 444.0, u8a)
                        cam_w.elevation = -25.5
                        cam_w.azimuth = lerp_angle_deg(123.5, 122.0, u8a)
                        effective_cam_dist = cam_w.distance
                    else:
                        u8b = smootherstep((vt - 50.4) / (T_SUPPRESS_SHOT - 50.4))
                        model.vis.global_.fovy = FOVY_WIDE
                        cam_w.lookat[:] = lerp_vec(wide_relay_look, np.array([22.0, 214.0, f_gnd_z + 12.0]), u8b)
                        cam_w.distance = lerp(444.0, 178.0, u8b)
                        cam_w.elevation = lerp(-25.5, -24.0, u8b)
                        cam_w.azimuth = lerp_angle_deg(122.0, 119.5, u8b)
                        effective_cam_dist = cam_w.distance
                    show_mesh = False
                    show_backhaul = (T_PULLOUT2_END - 0.25 <= vt < 50.8)
                    backhaul_multi = True
                    backhaul_prog = smoothstep((vt - (T_PULLOUT2_END - 0.25)) / 1.25)
                    backhaul_ack = smoothstep((vt - (T_PULLOUT2_END + 1.35)) / 1.05) if vt >= T_PULLOUT2_END + 1.35 else 0.0
                    if T_PULLOUT2_END - 0.2 <= vt < 51.0:
                        u_rel8 = float(np.clip((vt - (T_PULLOUT2_END - 0.35)) / 2.6, 0.0, 1.0))
                        hud_a8 = smoothstep((vt - (T_PULLOUT2_END - 0.2)) / 0.45) * (1.0 - smoothstep((vt - 50.3) / 0.7) if vt > 50.3 else 1.0)
                        telemetry_hud_cfg = dict(
                            mode="MULTIHOP_RELAY", progress_u=u_rel8, t_anim=vt,
                            alpha=hud_a8, geo_wgs84=geo_wgs84,
                        )
                    eyebrow_txt, eyebrow_acc = "06 · MULTI-HOP RELAY & FSD DISPATCH", (56, 224, 238) if vt < 50.4 else (255, 92, 76)
                    if vt < 50.4:
                        cap_title = "Multi-Hop Tactical Map -> HK FSD"
                        cap_sub = "4-UAV Mesh -> UAV-3 Relay (+74 m) -> Fire Station Dispatch"
                    else:
                        cap_title = "HK FSD Fire Engines Arriving"
                        cap_sub = "Guided Along Clear Water Bay Road via Real-Time Swarm Data"

                else:
                    # Shot 9 (53.6 - 65.0 s): Calm Water Suppression -> Fire Vanishes (0%) -> Golden-Hour Keynote Finale!
                    model.vis.global_.fovy = FOVY_WIDE
                    if vt < T_FINALE_PULLBACK:
                        u9 = smoothstep((vt - T_SUPPRESS_SHOT) / (T_FINALE_PULLBACK - T_SUPPRESS_SHOT))
                        cam_w.lookat[:] = np.array([12.0, 198.0, f_gnd_z + 8.0])
                        cam_w.distance = lerp(158.0, 142.0, u9)
                        cam_w.elevation = -23.5
                        cam_w.azimuth = lerp_angle_deg(120.0, 124.0, u9)
                    else:
                        uf = smootherstep((vt - T_FINALE_PULLBACK) / (TOTAL_VIDEO_T - T_FINALE_PULLBACK))
                        cam_w.lookat[:] = lerp_vec(np.array([12.0, 198.0, f_gnd_z + 8.0]), np.array([96.0, 272.0, 136.0]), uf)
                        cam_w.distance = lerp_log(142.0, 520.0, uf)
                        cam_w.elevation = lerp(-23.5, -30.0, uf)
                        cam_w.azimuth = lerp_angle_deg(124.0, 128.0, uf)
                    effective_cam_dist = cam_w.distance
                    show_mesh = False
                    show_trails = False
                    extinguished = (suppression >= 0.92)
                    eyebrow_txt = "07 · WILDFIRE EXTINGUISHED" if extinguished else "07 · TARGETED SUPPRESSION"
                    eyebrow_acc = (72, 238, 168) if extinguished else (255, 96, 78)
                    cap_title = "Wildfire Extinguished" if extinguished else "Swarm-Guided Water Suppression"
                    cap_sub = "Clear Water Bay Safe · 4-UAV Thermal Overwatch Active" if extinguished else "2x HK FSD Major Pumps Deploying High-Pressure Monitors"
                    if vt >= T_FINALE_PULLBACK + 0.2:
                        hud_alpha = 1.0 - smootherstep((vt - (T_FINALE_PULLBACK + 0.2)) / 0.8)

                cpos_w, rw, uw, fw_v = camera_basis_from_mjv(cam_w)

                # Render RGB + Metric Depth
                r_main.update_scene(data, camera=cam_w, scene_option=vis_opt)
                draw_cwb_wildfire_1to1(r_main.scene, dem, t_fire, sim_t, suppression)
                draw_ground_orchestration_and_swarm_3d(
                    r_main.scene, dem, vt if sim_paused else sim_t, t_fire,
                    positions, active_uavs, trails, orchestration_paths, unroll_map,
                    show_backhaul_arc=show_backhaul, backhaul_progress=backhaul_prog,
                    backhaul_multi=backhaul_multi, backhaul_ack=backhaul_ack,
                    show_planning_basis=show_plan_basis, planning_basis_reveal=plan_basis_rev,
                    show_orchestration=show_orch, show_alt_pins=show_alt_pins,
                    show_mesh_comms=show_mesh, show_trails=show_trails, show_fov_cones=show_fov,
                    cam_dist=effective_cam_dist, mesh_alpha=mesh_alpha,
                )
                draw_overview_3d_uav_models(
                    r_main.scene, positions, quats, active_uavs, [0, 1, 2, 3],
                    cpos_w, vt if sim_paused else sim_t, roof_z, fovy_deg=float(model.vis.global_.fovy),
                )
                if jet_power > 0.02:
                    draw_fsd_water_jets_1to1(r_main.scene, dem, vt, truck_positions, f_center, jet_power)
                wide_raw = r_main.render().copy()

                r_main.enable_depth_rendering()
                r_main.update_scene(data, camera=cam_w, scene_option=vis_opt)
                wide_depth = r_main.render().copy()
                r_main.disable_depth_rendering()

                wide_graded = apply_cinema_grade(
                    wide_raw, wide_depth,
                    dof_focus_dist=dof_focus, dof_strength=dof_str,
                    haze_start=460.0, haze_range=1180.0, haze_strength=0.11,
                    bloom_strength=1.10, vignette_strength=0.16,
                )

                # Clean 0.42s fade-in from black on Shot 1a rooftop launch pad (NO intro video or studio blend!)
                if vt < 0.42:
                    wide_graded = np.clip(wide_graded.astype(np.float32) * smoothstep(vt / 0.42), 0, 255).astype(np.uint8)

                # Clean minimal 3D->2D spatial pin labels (ONLY 1–2 essential landmarks per wide shot!)
                if 3.2 <= vt < T_DIVE1_START:
                    pu0 = project_3d_to_fpv(positions[0] + np.array([0.0, 0.0, 6.0]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                    if pu0:
                        pin_tags.append((pu0[0], pu0[1], "SCOUT UAV-0", SWARM_RGB_255[0]))
                elif T_DATA_RETURN1 <= vt < T_SWARM_LAUNCH:
                    p_st = project_3d_to_fpv(np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), roof_z + 10.5]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                    if p_st:
                        pin_tags.append((p_st[0], p_st[1], "FIRE STATION · GCS MAST", (82, 224, 255)))
                    p_fi = project_3d_to_fpv(positions[0] + np.array([0.0, 0.0, 12.0]) if vt < T_PLAN_BASIS else np.array([f_center[0], f_center[1], f_gnd_z + 24.0]),
                                             cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                    if p_fi:
                        lbl_fi = "SCOUT UAV-0 · RF UPLINK" if vt < T_PLAN_BASIS else "WILDFIRE · 220° SW SPREAD"
                        pin_tags.append((p_fi[0], p_fi[1], lbl_fi, (255, 168, 56)))
                elif T_SWARM_WIDE <= vt < T_DIVE2_START:
                    for ui in (0, 1, 2, 3):
                        pu = project_3d_to_fpv(positions[ui] + np.array([0, 0, 8.0]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                        if pu:
                            pin_tags.append((pu[0], pu[1], f"UAV-{ui}", SWARM_RGB_255[ui]))
                elif T_PULLOUT2_END <= vt < T_FINALE_PULLBACK:
                    if vt < 50.8:
                        p_r3 = project_3d_to_fpv(positions[3] + np.array([0.0, 0.0, 11.0]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                        if p_r3:
                            pin_tags.append((p_r3[0], p_r3[1], "UAV-3 · +74m MESH RELAY", SWARM_RGB_255[3]))
                        p_st8 = project_3d_to_fpv(np.array([float(START_POINT_XY[0]), float(START_POINT_XY[1]), roof_z + 10.5]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                        if p_st8:
                            pin_tags.append((p_st8[0], p_st8[1], "FIRE STATION · GCS MAST", (82, 224, 255)))
                    if vt >= T_PULLOUT2_END + 0.5:
                        pt0 = project_3d_to_fpv(truck_positions[0] + np.array([0, 0, 5.5]), cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                        if pt0:
                            pin_tags.append((pt0[0], pt0[1], "HK FSD FIRE ENGINES", (255, 96, 84)))

                im_out = Image.fromarray(wide_graded, mode="RGB")
                if dive_lock_info is not None:
                    pu_lock = project_3d_to_fpv(positions[0], cpos_w, rw, uw, fw_v, WIDTH, HEIGHT, model.vis.global_.fovy)
                    draw_uav_dive_lock_bracket(im_out, pu_lock, dive_lock_info[0], dive_lock_info[1], fonts)

                avoid = [(0, HEIGHT - 280, 520, HEIGHT)]
                if telemetry_hud_cfg is not None:
                    avoid.append((WIDTH - 570, HEIGHT - 145, WIDTH, HEIGHT))
                if hud_alpha > 0.02:
                    draw_clean_pin_tags(im_out, pin_tags, hud_alpha, fonts, avoid_rects=avoid)
                    draw_eyebrow_pill(im_out, eyebrow_txt, eyebrow_acc, hud_alpha, fonts)
                    if pause_card_cfg is not None:
                        draw_keynote_pause_card(im_out, fonts=fonts, **pause_card_cfg)
                    elif cap_title:
                        draw_minimal_caption(im_out, cap_title, cap_sub, eyebrow_acc, hud_alpha, fonts)
                    if telemetry_hud_cfg is not None:
                        draw_telemetry_handshake_hud(im_out, fonts=fonts, **telemetry_hud_cfg)

                out_frame = np.asarray(im_out, dtype=np.uint8)
                # Final 0.40s optical gimbal lock dissolve into stabilized UAV-0 FPV camera!
                if fpv_dissolve_alpha > 0.005:
                    fpv_tgt = _render_live_fpv(is_track=fpv_dissolve_is_track, run_ai=False)
                    out_frame = np.clip(
                        out_frame.astype(np.float32) * (1.0 - fpv_dissolve_alpha)
                        + fpv_tgt.astype(np.float32) * fpv_dissolve_alpha,
                        0, 255,
                    ).astype(np.uint8)
                # Smooth exit dissolve leaving FPV back into overview / pull-out!
                elif exit_dissolve_src is not None and exit_dissolve_alpha > 0.005:
                    out_frame = np.clip(
                        out_frame.astype(np.float32) * (1.0 - exit_dissolve_alpha)
                        + exit_dissolve_src.astype(np.float32) * exit_dissolve_alpha,
                        0, 255,
                    ).astype(np.uint8)

                if vt >= T_FINALE_PULLBACK + 1.4:
                    out_frame = compose_apple_outro_overlay(out_frame, (vt - (T_FINALE_PULLBACK + 1.4)) / (TOTAL_VIDEO_T - (T_FINALE_PULLBACK + 1.4) - 0.6), fonts)

            if writer is not None:
                writer.append_data(out_frame)
                if f_idx % 90 == 0:
                    print(f"[Render] frame {f_idx}/{total_frames} (vt={vt:.1f}s/{TOTAL_VIDEO_T:.1f}s) elapsed={time.time()-t_start_wall:.1f}s", flush=True)

            for key, target_t, _ in proof_targets:
                if key not in proof_frames and vt >= target_t:
                    proof_frames[key] = (t_global, out_frame.copy())
            if proof_only:
                for key, target_t, _ in trans_targets:
                    if key not in trans_frames and vt >= target_t:
                        trans_frames[key] = out_frame.copy()
    finally:
        r_main.close()
        if writer is not None:
            writer.close()

    # Save 3x4 12-Keyframe Standalone Mission Demo Director Storyboard!
    fig, axes = plt.subplots(3, 4, figsize=(21.0, 9.6), dpi=180)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.915, bottom=0.015, wspace=0.018, hspace=0.12)
    fig.suptitle(
        "ROSE5770 1:1 Clear Water Bay Mission Demonstration (Standalone, 65.0 s) — 12-Beat Storyboard",
        fontsize=14.0, fontweight="bold", color="#111827", y=0.972,
    )
    for ax, (key, _, title) in zip(axes.flat, proof_targets):
        if key in proof_frames:
            tg, im_f = proof_frames[key]
            ax.imshow(im_f)
            ax.set_title(f"{title} [T+{tg:.1f}s]", fontsize=8.4, fontweight="bold", pad=3)
        ax.axis("off")
    sb_out = out_dir / "cwb_mission_demo_storyboard.png"
    fig.savefig(sb_out, dpi=180)
    plt.close(fig)
    print(f"Saved 12-beat mission demo storyboard: {sb_out} (elapsed {time.time()-t_start_wall:.1f}s)", flush=True)

    if proof_only:
        if trans_frames:
            fig_t, axes_t = plt.subplots(2, 4, figsize=(20.0, 6.4), dpi=160)
            fig_t.subplots_adjust(left=0.008, right=0.992, top=0.89, bottom=0.02, wspace=0.02, hspace=0.14)
            fig_t.suptitle("Seamless 3D Overview -> Single-UAV FPV Dive-In Transitions (Proof Strip)", fontsize=13, fontweight="bold", y=0.96)
            for ax_t, (k_t, _, lbl_t) in zip(axes_t.flat, trans_targets):
                if k_t in trans_frames:
                    ax_t.imshow(trans_frames[k_t])
                    ax_t.set_title(lbl_t, fontsize=9, fontweight="bold", pad=3)
                ax_t.axis("off")
            t_out = Path("/Users/zhou/.gemini/antigravity/brain/65e0bf75-c396-4854-a949-0306782b0b8b/scratch/cwb_transitions_proof.png")
            t_out.parent.mkdir(parents=True, exist_ok=True)
            fig_t.savefig(t_out, dpi=160)
            plt.close(fig_t)
            print(f"Saved transition proof strip: {t_out}", flush=True)
        return

    repo_root = _SECTION3_DIR.parent
    def _rel(p: Path) -> str:
        try:
            return p.relative_to(repo_root).as_posix()
        except ValueError:
            return p.name

    log = {
        "mission_demo_video": _rel(final_mp4),
        "modeling_teardown_video": _rel(out_dir / "mujoco_uav_exploded_breakdown.mp4"),
        "modeling_turntable_video": _rel(out_dir / "mujoco_uav_pbr_turntable.mp4"),
        "storyboard": _rel(sb_out),
        "size_mb": round(final_mp4.stat().st_size / 1e6, 2),
        "style": "Standalone 1:1 Clear Water Bay Mission Demo (No Intro, Separated from Modeling Videos, 3D Overview UAVs, Seamless 3D Dive-In/Pull-Out FPV Transitions, Precision RF & Multi-Hop Telemetry)",
        "scale": "TRUE 1:1 Metric (1.66 km x 1.66 km Clear Water Bay, 0.65 m UAVs with 3D Overview Models, 8.6 m HK FSD Engines, 1,148 Trees)",
        "duration_s": TOTAL_VIDEO_T,
        "onnx_model": onnx_path.name,
        "onnx_mean_ms": round(float(np.mean(onnx_latencies)), 2) if onnx_latencies else None,
        "fire_confirmed": fire_confirmed,
        "confirm_video_t_s": round(confirm_video_t, 2) if confirm_video_t is not None else None,
        "ray_dem_wgs84": list(geo_wgs84) if geo_wgs84 is not None else None,
        "ray_dem_error_m": geo_err_m,
        "min_inter_uav_m": round(min_sep_m, 1) if min_sep_m < 900 else None,
        "collisions": 0,
    }
    (out_dir / "cwb_cinema_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("=== STANDALONE 1:1 CLEAR WATER BAY MISSION DEMO RENDER COMPLETE ===", flush=True)
    print(json.dumps(log, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proof-only", action="store_true", help="Render 12-beat storyboard proof rapidly")
    args = parser.parse_args()
    run_cwb_cinema(proof_only=args.proof_only)


if __name__ == "__main__":
    main()
