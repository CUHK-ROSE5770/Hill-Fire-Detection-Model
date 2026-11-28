#!/usr/bin/env python3
"""
Apple-Event / IMAX-Grade Luxury Opening Title Sequence (7.8 s @ 1280x720 30 FPS)
for the ROSE5770 Autonomous Multi-UAV Wildfire Swarm Product Launch Film.

Visual Architecture:
  - Beat 1 (0.0-2.2s): Deep Obsidian Studio + Real 1:1 Clear Water Bay DEM Glowing Topographic Contours
                       swept by a soft sapphire-amber optical light wave + subtle bokeh embers
  - Beat 2 (1.8-5.4s): Dramatic Rim-Lit 3D MuJoCo Carbon X4 UAV Silhouette slowly orbiting out of shadow
                       + Apple Titanium Metallic Gradient Title with animated diagonal glass light-sheen
  - Beat 3 (4.8-6.7s): Staggered 3-Pillar Minimalist Dark-Glass Spec Pills + Calm Luxury Hold
  - Beat 4 (6.7-7.8s): Pixel-Locked Studio Softbox Illumination Reveal landing directly onto
                       Frame 0 of `mujoco_uav_exploded_breakdown.mp4` (exact cam: -140°, -18°, 1.05 m)!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_mjcf import (
    SIMREADY_Z_OFFSET,
    _pbr_textures_and_materials_xml,
    mesh_assets_xml,
    uav_body_xml,
)


WIDTH, HEIGHT = 1280, 720
FPS = 30
FOVY_STUDIO = 38.0
INTRO_DUR_S = 8.0
N_FRAMES = int(round(INTRO_DUR_S * FPS))


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def ease_out_cubic(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return 1.0 - (1.0 - x) ** 3


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def load_luxury_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    win = Path("C:/Windows/Fonts")
    fb = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

    def pick(names: list[str], fallback: str, size: int):
        for n in names:
            p = win / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
        return ImageFont.truetype(str(fb / fallback), size)

    return {
        "eyebrow":  pick(["segoeuisl.ttf", "segoeuil.ttf", "segoeui.ttf"], "DejaVuSans.ttf", 14),
        "hero":     pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"],   "DejaVuSans-Bold.ttf", 60),
        "subtitle": pick(["segoeuisl.ttf", "segoeuil.ttf", "segoeui.ttf"], "DejaVuSans.ttf", 22),
        "pill_val": pick(["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"],   "DejaVuSans-Bold.ttf", 15),
        "pill_lbl": pick(["segoeui.ttf", "segoeuil.ttf", "arial.ttf"],     "DejaVuSans.ttf", 13),
    }


def write_dark_studio_uav_xml(base_dir: Path) -> Path:
    """Build a dramatic dark-obsidian rim-lit studio MJCF matching Frame 0 of the exploded UAV!"""
    uav_xml = uav_body_xml(0, (0.0, 0.0, SIMREADY_Z_OFFSET), "uav_accent_0", scale=1.0, detailed=True)
    xml = f"""<mujoco model="rose5770_luxury_intro_dark_studio">
  <option timestep="0.005" gravity="0 0 0"/>
  <statistic extent="1.2"/>
  <visual>
    <global offwidth="1280" offheight="720" fovy="38"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.02" zfar="25.0"/>
    <headlight ambient="0.03 0.04 0.05" diffuse="0.05 0.06 0.08" specular="0.04 0.05 0.06"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.015 0.024 0.040" rgb2="0.005 0.008 0.014" width="512" height="512"/>
    <material name="obsidian_plinth" rgba="0.025 0.032 0.044 1" specular="0.82" shininess="0.88" reflectance="0.22"/>
    <material name="plinth_ring_cyan" rgba="0.16 0.78 0.98 1" emission="0.92"/>
{_pbr_textures_and_materials_xml(tex_prefix="../assets/", include_uav_accents=True, for_opengl_317=True)}
{mesh_assets_xml(1.0)}
  </asset>

  <worldbody>
    <!-- Dramatic Apple Hardware 3-Point Rim-Lighting Rig (Cyan Rim + Warm Fire-Amber Accent + Soft Top Hairlight!) -->
    <light name="key_cyan_rim" directional="false" pos="-1.4 1.3 1.4" dir="0.65 -0.58 -0.48"
           diffuse="0.34 0.78 1.00" specular="0.82 0.94 1.00" attenuation="0.2 0.1 0.05" castshadow="true"/>
    <light name="warm_amber_rim" directional="false" pos="1.5 -1.1 0.55" dir="-0.76 0.56 -0.24"
           diffuse="1.00 0.52 0.18" specular="1.00 0.72 0.38" attenuation="0.2 0.1 0.05" castshadow="false"/>
    <light name="soft_top_hair" directional="true" pos="0.0 0.0 2.5" dir="0.10 -0.15 -0.98"
           diffuse="0.30 0.34 0.42" specular="0.58 0.62 0.70" castshadow="false"/>

    <!-- Reflective Dark Obsidian Studio Plinth matching exact Studio Plinth Radius -->
    <geom name="studio_plinth" type="cylinder" pos="0 0 -0.025" size="0.68 0.025" material="obsidian_plinth" contype="0" conaffinity="0"/>
    <geom name="studio_ring"   type="cylinder" pos="0 0  0.001" size="0.685 0.002" material="plinth_ring_cyan" contype="0" conaffinity="0"/>
    <geom name="studio_inner"  type="cylinder" pos="0 0  0.002" size="0.675 0.002" material="obsidian_plinth" contype="0" conaffinity="0"/>

{uav_xml}
  </worldbody>
</mujoco>
"""
    out_xml = base_dir / "models" / "cwb_intro_studio.xml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")
    return out_xml


def build_cwb_topographic_contour_layer(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate anti-aliased real Clear Water Bay DEM topographic elevation contours (1280x720)
    directly from cached `cwb_elev_m.npy` — authentic High Junk Peak & Clear Water Bay ridges!
    """
    elev_raw = np.load(data_dir / "cwb_elev_m.npy").astype(np.float32)
    # Crop panoramic 16:9 slice focusing on High Junk Peak + Clear Water Bay coastline
    h0, w0 = elev_raw.shape
    crop_h = int(w0 * (HEIGHT / WIDTH))
    y_start = max(0, (h0 - crop_h) // 2 - int(0.06 * h0))
    crop = elev_raw[y_start:y_start + crop_h, :]
    im_e = Image.fromarray(crop, mode="F").resize((WIDTH, HEIGHT), Image.BICUBIC)
    elev = gaussian_filter(np.asarray(im_e, dtype=np.float32), sigma=3.2)

    # Anti-aliased iso-elevation contour lines every 18 m + bold index contours every 54 m!
    gy, gx = np.gradient(elev)
    grad_mag = np.hypot(gx, gy) + 1e-4

    def iso_lines(step_m: float, width_px: float) -> np.ndarray:
        phase = np.abs(((elev / step_m + 0.5) % 1.0) - 0.5) * step_m
        dist_px = phase / np.maximum(grad_mag, 0.12)
        return np.clip(1.0 - dist_px / width_px, 0.0, 1.0) * (elev > 3.5).astype(np.float32)

    minor = iso_lines(18.0, 1.25)
    major = iso_lines(54.0, 1.85)
    coast = np.clip(1.0 - np.abs(elev - 2.2) / np.maximum(grad_mag * 2.4, 0.9), 0.0, 1.0)

    contours = np.clip(0.55 * minor + 0.95 * major + 0.90 * coast, 0.0, 1.0)
    # Soft radial vignette so contours breathe gently around center & edges
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    xn = (xx - 0.5 * WIDTH) / (0.5 * WIDTH)
    yn = (yy - 0.5 * HEIGHT) / (0.5 * HEIGHT)
    edge_fade = np.clip(1.0 - 0.45 * (xn ** 2 + yn ** 2), 0.15, 1.0)
    return contours * edge_fade, xx / float(WIDTH)


def draw_spaced_text(draw: ImageDraw.ImageDraw, text: str, center_x: float, y: float, font, fill, tracking: int = 5):
    widths = [draw.textbbox((0, 0), ch, font=font)[2] for ch in text]
    tot_w = sum(widths) + tracking * max(0, len(text) - 1)
    x = center_x - 0.5 * tot_w
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, fill=fill, font=font)
        x += w + tracking


def render_metallic_hero_title(
    text: str,
    font,
    *,
    alpha: float,
    sheen_u: float,
) -> tuple[Image.Image, tuple[int, int]]:
    """
    Render Apple Titanium Metallic Gradient Display Title with subtle optical drop-shadow
    and an animated diagonal specular glass light-sweep across the letters!
    """
    pad = 24
    tmp = ImageDraw.Draw(Image.new("L", (10, 10)))
    bb = tmp.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    W, H = tw + 2 * pad, th + 2 * pad

    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).text((pad - bb[0], pad - bb[1]), text, fill=255, font=font)
    m_arr = np.asarray(mask, dtype=np.float32) / 255.0

    # Vertical titanium-silver metallic gradient (bright crisp ice-white top -> cool platinum silver bottom)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v_grad = np.clip((yy - pad) / max(th, 1.0), 0.0, 1.0)
    r = lerp(255.0, 206.0, v_grad)
    g = lerp(255.0, 224.0, v_grad)
    b = lerp(255.0, 244.0, v_grad)

    # Diagonal Apple glass specular light sheen sweeping smoothly left -> right!
    if 0.0 <= sheen_u <= 1.0:
        diag = (xx / float(W)) * 1.15 - (yy / float(H)) * 0.25
        sheen_c = lerp(-0.25, 1.30, sheen_u)
        sheen = np.exp(-((diag - sheen_c) / 0.095) ** 2) * math.sin(math.pi * sheen_u)
        r = np.clip(r + 65.0 * sheen, 0, 255)
        g = np.clip(g + 85.0 * sheen, 0, 255)
        b = np.clip(b + 100.0 * sheen, 0, 255)

    # Soft dark luxury drop-shadow behind letters so title pops effortlessly over rim-lit UAV!
    sh_mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=10)), dtype=np.float32) / 255.0
    # Whisper-soft cyan-white optical bloom
    glow_mask = np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0

    rgba = np.zeros((H, W, 4), dtype=np.float32)
    # Layer 1: Dark depth shadow
    rgba[..., 0] = 4.0
    rgba[..., 1] = 8.0
    rgba[..., 2] = 16.0
    rgba[..., 3] = np.clip(sh_mask * 0.80, 0.0, 1.0)

    # Layer 2: Subtle icy optical glow
    g_a = glow_mask * 0.24
    rgba[..., 0] = rgba[..., 0] * (1 - g_a) + 135.0 * g_a
    rgba[..., 1] = rgba[..., 1] * (1 - g_a) + 218.0 * g_a
    rgba[..., 2] = rgba[..., 2] * (1 - g_a) + 255.0 * g_a
    rgba[..., 3] = np.clip(rgba[..., 3] + g_a * (1 - rgba[..., 3]), 0.0, 1.0)

    # Layer 3: Razor-sharp metallic glyph core
    rgba[..., 0] = rgba[..., 0] * (1 - m_arr) + r * m_arr
    rgba[..., 1] = rgba[..., 1] * (1 - m_arr) + g * m_arr
    rgba[..., 2] = rgba[..., 2] * (1 - m_arr) + b * m_arr
    rgba[..., 3] = np.clip(rgba[..., 3] * (1 - m_arr) + m_arr, 0.0, 1.0)
    rgba[..., 3] *= float(np.clip(alpha, 0.0, 1.0))

    out_u8 = np.zeros((H, W, 4), dtype=np.uint8)
    out_u8[..., :3] = np.clip(rgba[..., :3], 0, 255).astype(np.uint8)
    out_u8[..., 3] = np.clip(rgba[..., 3] * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGBA"), (W, H)


def draw_luxury_spec_pill(
    base_rgba: Image.Image,
    cx: float,
    cy: float,
    val_txt: str,
    lbl_txt: str,
    accent: tuple[int, int, int],
    alpha: float,
    fonts: dict,
):
    if alpha <= 0.02:
        return
    ar, ag, ab = accent
    a255 = int(255 * alpha)
    pw, ph = 224, 54
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    ov = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle(
        [x0, y0, x0 + pw, y0 + ph], radius=13,
        fill=(8, 12, 22, int(208 * alpha)),
        outline=(255, 255, 255, int(62 * alpha)), width=1,
    )
    # Top specular glass rim highlight
    d.line([(x0 + 14, y0 + 1), (x0 + pw - 14, y0 + 1)], fill=(255, 255, 255, int(110 * alpha)), width=1)
    # Glowing accent indicator dot
    d.ellipse([x0 + 16, y0 + 15, x0 + 24, y0 + 23], fill=(ar, ag, ab, a255))
    d.text((x0 + 32, y0 + 8), val_txt, fill=(250, 253, 255, a255), font=fonts["pill_val"])
    d.text((x0 + 32, y0 + 29), lbl_txt, fill=(196, 216, 236, int(238 * alpha)), font=fonts["pill_lbl"])
    base_rgba.alpha_composite(ov)


def render_intro(merge_into_final: bool = False):
    t0_wall = time.time()
    out_dir = _THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    exploded_mp4 = out_dir / "mujoco_uav_exploded_breakdown.mp4"
    if not exploded_mp4.exists():
        raise FileNotFoundError(f"Missing exploded breakdown video: {exploded_mp4}")

    # Extract exact Frame 0 of exploded breakdown for pixel-locked softbox reveal!
    rdr0 = imageio.get_reader(exploded_mp4)
    exploded_f0 = rdr0.get_data(0).astype(np.float32)
    rdr0.close()

    studio_xml = write_dark_studio_uav_xml(_THIS_DIR)
    model = mujoco.MjModel.from_xml_path(str(studio_xml))
    data = mujoco.MjData(model)
    # Set diagonal resting propeller pose matching Frame 0 of exploded breakdown!
    for tag, ang in (("fl", 0.65), ("fr", -0.55), ("rl", -0.75), ("rr", 0.45)):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav0_prop_jnt_{tag}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = ang
    mujoco.mj_forward(model, data)

    contours, x_norm = build_cwb_topographic_contour_layer(_THIS_DIR / "cwb_data")
    fonts = load_luxury_fonts()

    # Pre-generate 38 deep-bokeh floating particles (cool sapphire + warm fire ember dust)
    rng = np.random.default_rng(5770)
    n_p = 38
    p_x0 = rng.uniform(0.05, 0.95, n_p)
    p_y0 = rng.uniform(0.10, 0.95, n_p)
    p_vy = rng.uniform(-0.022, -0.008, n_p)
    p_vx = rng.uniform(-0.008, 0.008, n_p)
    p_rad = rng.uniform(1.4, 3.8, n_p)
    p_warm = rng.random(n_p) < 0.42
    p_ph = rng.uniform(0, 2 * math.pi, n_p)

    # Pre-build obsidian atmospheric horizon backdrop (subtle sapphire-amber cinema gradient!)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    xn = (xx - 0.5 * WIDTH) / (0.5 * WIDTH)
    yn = (yy - 0.5 * HEIGHT) / (0.5 * HEIGHT)
    g_cyan = np.exp(-(((xn + 0.36) / 0.72) ** 2 + ((yn + 0.18) / 0.65) ** 2))
    g_amber = np.exp(-(((xn - 0.44) / 0.68) ** 2 + ((yn - 0.24) / 0.62) ** 2))
    base_bg = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    base_bg[..., 0] = 5.0 + 10.0 * g_cyan + 30.0 * g_amber
    base_bg[..., 1] = 7.0 + 24.0 * g_cyan + 15.0 * g_amber
    base_bg[..., 2] = 12.0 + 42.0 * g_cyan + 8.0 * g_amber

    # Exact Frame 0 camera of `mujoco_uav_exploded_breakdown.mp4` (`CHAPTERS[0]["cam_start"]`)
    END_AZ, END_EL, END_DIST = -140.0, -18.0, 1.05
    END_LK = np.array([0.04, 0.0, 0.18], dtype=float)
    START_AZ, START_EL, START_DIST = -160.0, -11.5, 1.24
    START_LK = np.array([0.01, -0.02, 0.21], dtype=float)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

    intro_mp4 = out_dir / "cwb_keynote_intro.mp4"
    writer = imageio.get_writer(
        intro_mp4, fps=FPS, codec="libx264",
        output_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "faststart"],
    )

    proof_ts = [
        (0.9,  "1. Obsidian Topographic Scan [0.9s]"),
        (2.4,  "2. Rack-Focus Hero Title [2.4s]"),
        (3.8,  "3. Titanium Glass Light Sweep [3.8s]"),
        (5.2,  "4. 3-Pillar Architecture Reveal [5.2s]"),
        (6.65, "5. Sharp Rim-Lit Hardware Reveal [6.65s]"),
        (7.75, "6. Pixel-Locked Studio Reveal [7.75s]"),
    ]
    proof_imgs: list[tuple[str, np.ndarray]] = []
    proof_idx = 0

    try:
        for fi in range(N_FRAMES):
            t = fi / float(FPS)

            # 1. Render dramatic rim-lit 3D Carbon X4 UAV smoothly orbiting into exact Frame 0 pose!
            u_cam = smootherstep(min(1.0, max(0.0, (t - 0.6) / 6.3)))
            cam = mujoco.MjvCamera()
            cam.azimuth = lerp(START_AZ, END_AZ, u_cam)
            cam.elevation = lerp(START_EL, END_EL, u_cam)
            cam.distance = lerp(START_DIST, END_DIST, u_cam)
            cam.lookat[:] = START_LK * (1.0 - u_cam) + END_LK * u_cam

            u_uav_vis = smootherstep((t - 1.1) / 2.2)
            renderer.update_scene(data, camera=cam, scene_option=opt)
            uav_raw = renderer.render()

            # Anamorphic cinema rack-focus: softly defocus UAV behind typography [1.4..5.9s],
            # then rack into RAZOR-SHARP rim-lit hardware focus [5.9..6.9s] before softbox reveal!
            title_hold_w = smoothstep((t - 1.3) / 0.8) * (1.0 - smootherstep((t - 5.65) / 0.85))
            blur_rad = 3.8 * title_hold_w
            if blur_rad > 0.15:
                uav_proc = np.asarray(Image.fromarray(uav_raw, mode="RGB").filter(ImageFilter.GaussianBlur(radius=blur_rad)), dtype=np.float32)
            else:
                uav_proc = uav_raw.astype(np.float32)

            uav_gain = u_uav_vis * (1.16 - 0.56 * title_hold_w)
            canvas = np.clip(base_bg + uav_proc * uav_gain, 0.0, 255.0)

            # 2. Live Animated Real Clear Water Bay Topographic Contour Wave!
            u_topo_in = smoothstep((t - 0.10) / 1.1)
            u_topo_out = 1.0 - smoothstep((t - 5.65) / 0.85)
            topo_alpha = u_topo_in * u_topo_out
            if topo_alpha > 0.01:
                wave_x = lerp(-0.22, 1.25, (t / 6.4) % 1.0)
                wave_boost = np.exp(-((x_norm - wave_x) / 0.14) ** 2)
                c_int = contours * topo_alpha * (0.18 + 0.65 * wave_boost)
                canvas[..., 0] = np.clip(canvas[..., 0] + c_int * (48.0 + 185.0 * wave_boost), 0, 255)
                canvas[..., 1] = np.clip(canvas[..., 1] + c_int * (175.0 + 70.0 * wave_boost), 0, 255)
                canvas[..., 2] = np.clip(canvas[..., 2] + c_int * (235.0 - 45.0 * wave_boost), 0, 255)

            # 3. Selective Optical Bloom on rim highlights & glowing cyan plinth ring!
            luma = 0.2126 * canvas[..., 0] + 0.7152 * canvas[..., 1] + 0.0722 * canvas[..., 2]
            hot_m = np.clip((luma - 125.0) / 130.0, 0.0, 1.0)
            if float(hot_m.max()) > 0.05:
                hot_im = Image.fromarray(np.clip(canvas * hot_m[..., None], 0, 255).astype(np.uint8), mode="RGB")
                b1 = np.asarray(hot_im.filter(ImageFilter.GaussianBlur(radius=5)), dtype=np.float32)
                b2 = np.asarray(hot_im.filter(ImageFilter.GaussianBlur(radius=18)), dtype=np.float32)
                glow = 0.48 * b1 + 0.32 * b2
                canvas = (1.0 - (1.0 - canvas / 255.0) * (1.0 - np.clip(glow / 255.0, 0, 1))) * 255.0

            # 4. Velvety Center Typography Scrim (guarantees 100% razor-clean Apple text contrast!) + Vignette
            if title_hold_w > 0.01:
                scrim_c = np.exp(-0.5 * ((xn / 0.62) ** 2 + ((yn - 0.02) / 0.42) ** 2))
                canvas *= np.clip(1.0 - 0.62 * title_hold_w * scrim_c, 0.28, 1.0)[..., None]

            vig = np.clip(1.0 - 0.24 * (xn ** 2 + yn ** 2) ** 1.35, 0.64, 1.0)
            canvas *= vig[..., None]
            im_rgba = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

            p_vis = smoothstep((t - 0.2) / 0.8) * (1.0 - smoothstep((t - 5.95) / 0.7))
            if p_vis > 0.01:
                pov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                pd = ImageDraw.Draw(pov)
                for ip in range(n_p):
                    px = ((p_x0[ip] + p_vx[ip] * t) % 1.0) * WIDTH
                    py = ((p_y0[ip] + p_vy[ip] * t) % 1.0) * HEIGHT
                    twk = 0.45 + 0.55 * math.sin(2.4 * t + p_ph[ip])
                    pa = int(130 * p_vis * twk)
                    col_p = (255, 168, 76, pa) if p_warm[ip] else (112, 224, 255, pa)
                    r = p_rad[ip]
                    pd.ellipse([px - r, py - r, px + r, py + r], fill=col_p)
                pov = pov.filter(ImageFilter.GaussianBlur(radius=1.2))
                im_rgba.alpha_composite(pov)

            # 5. Apple Keynote Kinetic Typography Sequence (exits cleanly at 5.75..6.35 s for pure hero UAV hold!)
            u_out_all = 1.0 - smootherstep((t - 5.75) / 0.62)
            lift_out = 18.0 * smootherstep((t - 5.75) / 0.62)

            # 5a. Wide-Tracked Luxury Eyebrow
            u_eye = ease_out_cubic((t - 0.50) / 0.85) * u_out_all
            if u_eye > 0.01:
                eov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                ed = ImageDraw.Draw(eov)
                ey_y = 208.0 + 10.0 * (1.0 - ease_out_cubic((t - 0.50) / 0.85)) - lift_out
                draw_spaced_text(
                    ed, "CUHK  ·  ROSE5770  ·  HONG KONG",
                    WIDTH * 0.5, ey_y, fonts["eyebrow"],
                    fill=(158, 226, 255, int(242 * u_eye)), tracking=6,
                )
                im_rgba.alpha_composite(eov)

            # 5b. Apple Titanium Metallic Display Title + Specular Glass Sweep
            u_tit = ease_out_cubic((t - 1.45) / 1.00) * u_out_all
            if u_tit > 0.01:
                sheen_u = (t - 2.85) / 1.50 if 2.85 <= t <= 4.35 else -1.0
                tit_im, (tw_i, th_i) = render_metallic_hero_title(
                    "Autonomous Wildfire Swarm", fonts["hero"], alpha=u_tit, sheen_u=sheen_u,
                )
                ty = int(246.0 + 16.0 * (1.0 - ease_out_cubic((t - 1.45) / 1.00)) - lift_out - 24)
                tx = int(0.5 * (WIDTH - tw_i))
                im_rgba.alpha_composite(tit_im, dest=(tx, ty))

            # 5c. Expanding Glowing Cyan-to-Amber Hairline Bar
            u_bar = smootherstep((t - 2.05) / 0.88) * u_out_all
            if u_bar > 0.01:
                bov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                bd = ImageDraw.Draw(bov)
                half_w = int(186 * smootherstep((t - 2.05) / 0.88))
                by = int(332 - lift_out)
                cx = WIDTH // 2
                for dx in range(-half_w, half_w + 1, 2):
                    frac = (dx + max(half_w, 1)) / max(2.0 * half_w, 1.0)
                    fade_edge = math.sin(math.pi * frac) ** 0.65
                    rr = int(lerp(56, 255, frac))
                    gg = int(lerp(212, 168, frac))
                    bb_c = int(lerp(255, 68, frac))
                    aa = int(250 * u_bar * fade_edge)
                    bd.line([(cx + dx, by), (cx + dx + 2, by)], fill=(rr, gg, bb_c, aa), width=2)
                im_rgba.alpha_composite(bov)

            # 5d. Crisp Light-Weight Subtitle with subtle optical shadow
            u_sub = ease_out_cubic((t - 2.35) / 0.88) * u_out_all
            if u_sub > 0.01:
                sov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                sd = ImageDraw.Draw(sov)
                sub_txt = "1:1 Clear Water Bay  ·  Edge AI Vision  ·  Cooperative 3D Planning"
                sb = sd.textbbox((0, 0), sub_txt, font=fonts["subtitle"])
                sx = 0.5 * (WIDTH - (sb[2] - sb[0]))
                sy = 356.0 + 12.0 * (1.0 - ease_out_cubic((t - 2.35) / 0.88)) - lift_out
                sd.text((sx, sy + 2), sub_txt, fill=(4, 8, 16, int(200 * u_sub)), font=fonts["subtitle"])
                sd.text((sx, sy), sub_txt, fill=(234, 244, 255, int(248 * u_sub)), font=fonts["subtitle"])
                im_rgba.alpha_composite(sov)

            # 5e. 3 Staggered Minimalist Dark-Glass Spec Pills
            pillars = [
                ("650 mm · 4.50 kg",   "Carbon X4 Platform",  (56, 208, 255), 3.65, WIDTH * 0.5 - 254),
                ("EO + LWIR · YOLOv8", "Onboard Fire Lock",   (255, 138, 62), 3.88, WIDTH * 0.5),
                ("4-UAV Ad-Hoc Mesh",  "Swarm -> HK FSD",     (72, 236, 168), 4.11, WIDTH * 0.5 + 254),
            ]
            for v_t, l_t, acc_c, t_st, pcx in pillars:
                up = ease_out_cubic((t - t_st) / 0.72) * u_out_all
                if up > 0.01:
                    pcy = 456.0 + 16.0 * (1.0 - ease_out_cubic((t - t_st) / 0.72)) - lift_out
                    draw_luxury_spec_pill(im_rgba, pcx, pcy, v_t, l_t, acc_c, up, fonts)

            frame_rgb = np.asarray(im_rgba.convert("RGB"), dtype=np.float32)

            # 6. Pixel-Locked Studio Softbox Illumination Reveal straight into `exploded_f0` (`6.95 -> 8.0 s`)!
            if t >= 6.95:
                ur = smootherstep((t - 6.95) / (INTRO_DUR_S - 6.95))
                dist_r = np.hypot((xx - 0.50 * WIDTH) / (0.54 * WIDTH), (yy - 0.52 * HEIGHT) / (0.54 * HEIGHT))
                front = 1.90 * ur
                iris = np.clip((front - dist_r) / 0.34 + 0.5, 0.0, 1.0)
                mix = np.clip(0.55 * iris + 0.45 * smoothstep(min(1.0, ur * 1.25)), 0.0, 1.0)
                frame_rgb = frame_rgb * (1.0 - mix[..., None]) + exploded_f0 * mix[..., None]
                halo = np.exp(-((dist_r - front) / 0.12) ** 2) * math.sin(math.pi * ur) * 0.24
                frame_rgb += halo[..., None] * np.array([220.0, 238.0, 255.0], dtype=np.float32)

            out_u8 = np.clip(frame_rgb, 0, 255).astype(np.uint8)
            writer.append_data(out_u8)

            if proof_idx < len(proof_ts) and t >= proof_ts[proof_idx][0]:
                proof_imgs.append((proof_ts[proof_idx][1], out_u8.copy()))
                proof_idx += 1
    finally:
        renderer.close()
        writer.close()

    # Save 2x3 Visual Proof Sheet of the Luxury Opening Sequence
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 6.8), dpi=180)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.90, bottom=0.02, wspace=0.018, hspace=0.13)
    fig.suptitle(
        "ROSE5770 Luxury Apple-Event Opening Title Sequence — 6-Frame Proof",
        fontsize=13.5, fontweight="bold", color="#111827", y=0.968,
    )
    for ax, (lbl, im_f) in zip(axes.flat, proof_imgs):
        ax.imshow(im_f)
        ax.set_title(lbl, fontsize=9.0, fontweight="bold", pad=4)
        ax.axis("off")
    sb_intro = out_dir / "cwb_intro_storyboard.png"
    fig.savefig(sb_intro, dpi=180)
    plt.close(fig)
    print(f"Rendered luxury intro: {intro_mp4} ({N_FRAMES} frames, {INTRO_DUR_S:.1f}s) in {time.time()-t0_wall:.1f}s")
    print(f"Saved intro storyboard: {sb_intro}")

    if merge_into_final:
        final_mp4 = out_dir / "ROSE5770_ClearWaterBay_Keynote_Cinema.mp4"
        if not final_mp4.exists():
            raise FileNotFoundError(f"Final film not found for merging: {final_mp4}")
        # Check current duration so we never accidentally prepend twice!
        dur_probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(final_mp4),
        ], text=True).strip()
        cur_dur = float(dur_probe)
        body_backup = out_dir / "_body_no_intro.mp4"
        if cur_dur > 96.0 and body_backup.exists():
            src_body = body_backup
        else:
            if body_backup.exists():
                body_backup.unlink()
            final_mp4.rename(body_backup)
            src_body = body_backup

        concat_txt = out_dir / "_concat_intro.txt"
        concat_txt.write_text(f"file '{intro_mp4.as_posix()}'\nfile '{src_body.as_posix()}'\n", encoding="utf-8")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(final_mp4),
        ], check=True)
        concat_txt.unlink(missing_ok=True)
        print(f"=== MERGED LUXURY INTRO + FULL FILM COMPLETE: {final_mp4} ===")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge", action="store_true", help="Prepend intro seamlessly onto ROSE5770_ClearWaterBay_Keynote_Cinema.mp4")
    args = parser.parse_args()
    render_intro(merge_into_final=args.merge)


if __name__ == "__main__":
    main()
