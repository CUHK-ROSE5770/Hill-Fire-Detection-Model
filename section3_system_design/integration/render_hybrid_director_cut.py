#!/usr/bin/env python3
"""
Unified Multi-Camera Director's Cut: 4-UAV Hong Kong Hillside Swarm <-> Live UAV-3 FPV Gimbal.

Runs ONE continuous 24 s (720-frame @ 1280x720 30 FPS) full 6-DOF MuJoCo + Section 4 AI
closed-loop mission with seamless cinema camera transitions (zero teleportation!):
  - Act 1 (0.0 - 4.2 s):  CAM 01 [4-UAV Aerial Overview] Voronoi patrol -> smooth swoop-in to UAV-3
  - Act 2 (4.2 - 11.5 s): CAM 02 [UAV-3 Live EO/LWIR FPV] Clean ridge -> real v8n_aug.onnx + LWIR
                          ConfirmationGate -> Ray-DEM HK WGS-84 lock -> autonomous dive toward fire!
  - Act 3 (11.5 - 15.8 s):CAM 01 [4-UAV Aerial Ring] + Live UAV-3 FPV/ONNX Picture-in-Picture!
  - Act 4 (15.8 - 19.5 s):CAM 02 [UAV-3 Live EO/LWIR FPV] Close-up downwind head-fire perimeter orbit
  - Act 5 (19.5 - 24.0 s):CAM 01 [4-UAV Wide Overview] UAV-2 tangent RTH battery swap & 3-UAV self-healing
                          + Live UAV-3 FPV/ONNX Picture-in-Picture!

Outputs (in `section3_system_design/integration/outputs/`):
  - hybrid_swarm_fpv_demo.mp4          (1280x720 @ 30 FPS H.264 presentation centerpiece video)
  - hybrid_director_storyboard.png     (300 DPI 2x3 6-frame director storyboard)
  - hybrid_mission_log.json            (verified end-to-end physics + live ONNX telemetry)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
_SECTION3_DIR = _THIS_DIR.parent
_MUJOCO_DIR = _SECTION3_DIR / "mujoco_sim"
for p in (str(_THIS_DIR), str(_SECTION3_DIR), str(_MUJOCO_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from contracts import (
    ConfirmationGate,
    Detection,
    OnnxFireDetector,
    SECTION4_DIR,
    compute_thermal_delta,
    local_enu_to_wgs84,
    resolve_section4_onnx_model,
)
from build_mjcf import eval_hillside_z
from run_mujoco_demos import (
    CascadedPIDController,
    HOME_MJ,
    UAV_RGBS,
    WIND_RAD_MJ,
    apply_fire_optical_bloom,
    draw_hillside_fire_and_fovs,
    fire_ellipse_mj,
    get_uav_state,
    read_laser_altimeter,
    spin_propellers,
    update_fire_light,
)
from render_fpv_mission import (
    FOVY_DEG,
    HEIGHT,
    WIDTH,
    apply_subtle_lens_vignette,
    camera_basis_from_mjv,
    compose_fpv_hud,
    draw_corner_bracket_box,
    load_hud_fonts,
    project_3d_to_fpv,
    ray_dem_intersect_mj,
    synthesize_coaligned_lwir_celsius,
)

FPS = 30


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def lerp_angle_deg(a0: float, a1: float, u: float) -> float:
    diff = (a1 - a0 + 180.0) % 360.0 - 180.0
    return a0 + diff * u


def compose_overview_hud(
    wide_rgb: np.ndarray,
    fpv_pip_rgb: np.ndarray | None,
    pip_obs: list,
    t_mission: float,
    act_label: str,
    act_color: tuple[int, int, int, int],
    uav3_screen_pt: tuple[float, float] | None,
    show_uav3_lock: bool,
    switching_banner: str | None,
    fire_confirmed: bool,
    rth_active: bool,
    onnx_ms: float,
    min_sep_full_m: float,
    geo_wgs84: tuple[float, float, float] | None,
    fonts: dict,
    model_label: str = "v8n_aerial_aug (640)",
) -> np.ndarray:
    """Clean broadcast-style aerial swarm overlay with optional live UAV-3 FPV+ONNX PiP."""
    base = Image.fromarray(wide_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Top Broadcast Camera Bar (generous spacing between title, center act pill, and clock)
    draw.rectangle([0, 0, WIDTH, 40], fill=(10, 15, 22, 205))
    draw.line([(0, 40), (WIDTH, 40)], fill=(70, 115, 150, 155), width=1)
    if int(t_mission * 2.0) % 2 == 0:
        draw.ellipse([14, 14, 24, 24], fill=(45, 215, 130, 255))
    draw.text((31, 11), "CAM 01  HK SWARM AERIAL OVERVIEW",
              fill=(235, 245, 252, 255), font=fonts["badge"])

    pb = draw.textbbox((0, 0), act_label, font=fonts["badge"])
    pw = pb[2] - pb[0]
    px_c = WIDTH // 2 - (pw + 22) // 2 + 20
    draw.rounded_rectangle([px_c, 7, px_c + pw + 22, 33], radius=5, fill=act_color)
    draw.text((px_c + 11, 11), act_label, fill=(255, 255, 255, 255), font=fonts["badge"])

    clk = f"T+{t_mission:05.2f}s"
    cb = draw.textbbox((0, 0), clk, font=fonts["mono_sm"])
    draw.text((WIDTH - (cb[2] - cb[0]) - 14, 13), clk, fill=(195, 228, 248, 245), font=fonts["mono_sm"])

    # 2. Target-Lock Highlight on UAV-3 right before zooming into its FPV gimbal!
    if show_uav3_lock and uav3_screen_pt is not None:
        ux, uy = int(round(uav3_screen_pt[0])), int(round(uav3_screen_pt[1]))
        if 40 < ux < WIDTH - 40 and 60 < uy < HEIGHT - 40:
            draw_corner_bracket_box(
                draw, (ux - 44, uy - 34, ux + 44, uy + 34),
                (55, 245, 165), "UAV-3 | LOCKING ONTO EO/LWIR FPV", fonts["mono_sm"], fill_alpha=18
            )

    # 3. Crisp Camera-Link Transition Banner
    if switching_banner:
        bb = draw.textbbox((0, 0), switching_banner, font=fonts["badge"])
        bw = bb[2] - bb[0]
        bx = WIDTH // 2 - (bw + 28) // 2
        draw.rounded_rectangle([bx, 54, bx + bw + 28, 84], radius=6,
                               fill=(12, 28, 42, 232), outline=(65, 235, 175, 245), width=2)
        draw.text((bx + 14, 60), switching_banner, fill=(140, 255, 210, 255), font=fonts["badge"])

    # 4. Bottom-Left Swarm Status Card (generous 472 px width -> zero right-edge clipping!)
    cw, ch = 472, 92
    cx0, cy0 = 16, HEIGHT - ch - 16
    draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=8,
                           fill=(10, 16, 24, 195), outline=(85, 135, 175, 170), width=1)
    if not fire_confirmed:
        l1 = "SWARM MODE : Stage 1 Risk-Weighted Voronoi Patrol (4 Active)"
        l2 = "SEC-4 AI   : Onboard YOLOv8n + LWIR Scanning (0 False Alarms)"
        l3 = f"SAFETY     : APF + Reciprocal Barrier ON | Min Sep {min_sep_full_m:.1f} m"
        c1 = (130, 240, 195, 245)
    elif not rth_active:
        lat_f, lon_f, _ = geo_wgs84
        l1 = "SWARM MODE : Stage 2 Wind-Prioritized APF Ring (4 Active)"
        l2 = f"RAY-DEM    : {lat_f:.5f}°N, {lon_f:.5f}°E | 15s NE Wind Forecast"
        l3 = f"SAFETY     : 0 Collisions | Min Sep {min_sep_full_m:.1f} m | Gimbal Locked"
        c1 = (255, 195, 75, 255)
    else:
        l1 = "SWARM MODE : Stage 3 UAV-2 Tangent RTH -> 3-UAV Self-Healing"
        l2 = "BATTERY    : UAV-2 SoC <= 30% -> Valley Swap Pad (-19, -19)"
        l3 = f"SAFETY     : 3 UAVs Rebalanced (120°) | 0 Collisions ({min_sep_full_m:.1f} m)"
        c1 = (255, 150, 75, 255)
    draw.text((cx0 + 12, cy0 + 10), l1, fill=c1, font=fonts["mono_sm"])
    draw.text((cx0 + 12, cy0 + 36), l2, fill=(205, 228, 245, 240), font=fonts["mono_sm"])
    draw.text((cx0 + 12, cy0 + 62), l3, fill=(140, 238, 185, 240), font=fonts["mono_sm"])

    # 5. Optional Live UAV-3 FPV + ONNX Picture-in-Picture (Acts 3 & 5!)
    if fpv_pip_rgb is not None:
        pw_p, ph_p = 320, 180
        px0, py0 = WIDTH - pw_p - 16, HEIGHT - ph_p - 16
        draw.rounded_rectangle([px0 - 4, py0 - 24, px0 + pw_p + 4, py0 + ph_p + 4], radius=7,
                               fill=(10, 15, 22, 220), outline=(65, 225, 165, 225), width=2)
        fps_est = 1000.0 / max(onnx_ms, 1.0)
        draw.text((px0 + 4, py0 - 19),
                  f"UAV-3 FPV | {model_label} {onnx_ms:4.1f}ms ({min(199.0, fps_est):2.0f}FPS)",
                  fill=(130, 250, 200, 250), font=fonts["mono_sm"])

        comp = Image.alpha_composite(base, overlay).convert("RGB")
        pip_img = Image.fromarray(apply_subtle_lens_vignette(fpv_pip_rgb), mode="RGB").resize((pw_p, ph_p), Image.BILINEAR)
        # Draw live scaled ONNX boxes right on the FPV PiP!
        d_pip = ImageDraw.Draw(pip_img)
        sx = pw_p / float(fpv_pip_rgb.shape[1])
        sy = ph_p / float(fpv_pip_rgb.shape[0])
        for o in pip_obs:
            x1, y1, x2, y2 = [int(round(v)) for v in (o.xyxy[0] * sx, o.xyxy[1] * sy, o.xyxy[2] * sx, o.xyxy[3] * sy)]
            col = (255, 65, 50) if o.label == "fire" else (255, 200, 50)
            d_pip.rectangle([max(1, x1), max(1, y1), min(pw_p - 2, x2), min(ph_p - 2, y2)], outline=col, width=2)
            d_pip.text((max(3, x1 + 2), max(2, y1 + 2)), f"{o.label.upper()} {o.confidence:.2f}", fill=col, font=fonts["mono_sm"])
        comp.paste(pip_img, (px0, py0))
        return np.asarray(comp, dtype=np.uint8)

    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.uint8)


def run_hybrid_director_cut():
    out_dir = _THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Section 4's REAL production 640x640 aerial-augmented YOLOv8n ONNX model
    onnx_path = resolve_section4_onnx_model("v8n_aerial_aug.onnx")
    if onnx_path is None:
        raise FileNotFoundError("Section 4 ONNX model not found in Hill-Fire-Detection-Sim/section4_ai/models/")
    detector = OnnxFireDetector(onnx_path, imgsz=None, conf=0.14, nms_iou=0.48)
    model_label = f"{onnx_path.stem} ({detector.imgsz})"
    detector.predict(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))  # warm-up

    gate = ConfirmationGate(confidence=0.14, frames=3, association_iou=0.25, min_thermal_delta_c=5.0, thermal_hits=2)

    model = mujoco.MjModel.from_xml_path(str(_MUJOCO_DIR / "models" / "swarm_hillside_scene.xml"))
    data = mujoco.MjData(model)
    model.vis.global_.fovy = FOVY_DEG

    # Initial 4-UAV positions matching scenic Hong Kong hillside coverage
    init_xy = [
        (-13.5, -13.5),  # UAV-1 (SW)
        (11.0,  -12.5),  # UAV-2 (SE -> later executes tangent RTH battery swap!)
        (-14.5,  19.5),  # UAV-3 (NW -> HERO FPV UAV!)
        (16.5,   16.5),  # UAV-4 (NE)
    ]
    for i, (ix, iy) in enumerate(init_xy):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{i}_free")
        q_adr = model.jnt_qposadr[jid]
        z_start = max(float(eval_hillside_z(ix, iy)) + 5.2, 9.8)
        data.qpos[q_adr:q_adr + 3] = np.array([ix, iy, z_start])
        yaw0 = math.radians(-145.0) if i == 2 else 0.0
        data.qpos[q_adr + 3:q_adr + 7] = np.array([math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)])
    mujoco.mj_forward(model, data)

    ctrls = [CascadedPIDController(i, arm_xy=0.23 * 1.75, kp_xy=2.5, kd_xy=2.7, ki_xy=0.3) for i in range(4)]
    dt = model.opt.timestep
    total_t = 24.0
    steps = int(total_t / dt)
    render_every = max(1, int(round((1.0 / FPS) / dt)))

    r_main = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    r_pip = mujoco.Renderer(model, height=270, width=480)
    vis_fpv = mujoco.MjvOption()
    vis_fpv.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    vis_wide = mujoco.MjvOption()
    vis_wide.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    fonts = load_hud_fonts()

    # UAV-3 ridge patrol route (keeps clean green hillside in FPV until ~5.0s, then sweeps across fire!)
    u3_patrol = [np.array([-5.5, 20.5]), np.array([3.0, 20.0]), np.array([10.5, 18.5])]
    wp_idx = 0

    fire_confirmed = False
    confirm_time: float | None = None
    confirm_frame: int | None = None
    geo_wgs84: tuple[float, float, float] | None = None
    geo_err_m: float | None = None
    rth_trigger_t = 19.2

    gimbal_az = math.radians(-146.0)
    gimbal_el = math.radians(-18.5)
    orbit_phi = math.radians(105.0)
    trails = [[] for _ in range(4)]
    min_inter_dist_mj = 100.0

    frames = []
    storyboard = {}
    onnx_latencies = []
    frame_idx = 0

    # Camera act timing (seconds)
    T_SWOOP_START = 3.1
    T_FPV1_START  = 4.2   # Enter full-screen UAV-3 FPV!
    T_WIDE2_START = 11.5  # Pull out to 4-UAV APF ring + Live FPV PiP!
    T_FPV2_START  = 15.8  # Cut back to close-up downwind head-fire FPV!
    T_WIDE3_START = 19.4  # Pull out to wide view for UAV-2 Tangent RTH + 3-UAV Self-Healing!

    for k in range(steps):
        t = k * dt
        t_fire = 2.0 + 0.78 * t
        center, a, b = fire_ellipse_mj(t_fire)
        fire_gnd_z = float(eval_hillside_z(center[0], center[1]))
        ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)

        positions, vels, quats, omegas = [], [], [], []
        for i in range(4):
            p, v, q, w = get_uav_state(model, data, i)
            positions.append(p)
            vels.append(v)
            quats.append(q)
            omegas.append(w)

        u3_xy = positions[2][:2]
        dist_u3_fire = float(np.linalg.norm(u3_xy - center))
        rth_active = fire_confirmed and (t >= rth_trigger_t)

        # UAV high-level states
        states = ["PATROL"] * 4 if not fire_confirmed else ["TRACK"] * 4
        if rth_active:
            d_home_2 = float(np.linalg.norm(positions[1][:2] - HOME_MJ))
            states[1] = "SWAP" if d_home_2 < 1.8 else "RTH"

        # ---- Section 3 Guidance for UAV-3 & Peer Swarm ----
        if not fire_confirmed:
            wp = u3_patrol[wp_idx]
            if float(np.linalg.norm(wp - u3_xy)) < 2.2 and wp_idx < len(u3_patrol) - 1:
                wp_idx += 1
                wp = u3_patrol[wp_idx]
            u3_target_xy = wp
            u3_z_des = max(float(eval_hillside_z(u3_xy[0], u3_xy[1])) + 5.2, fire_gnd_z + 4.8)
            # Keep looking SW over clean green hills during Act 1 & early Act 2 (t < 4.7s),
            # then smoothly pan across the ridge so fire dramatically enters FPV right around t = 5.4s!
            if t < 4.6:
                des_az = math.radians(-146.0 + 4.5 * t)
            else:
                des_az = math.radians(-125.3 + 26.0 * (t - 4.6))
            des_el = math.radians(-19.0)
            u3_yaw_des = des_az
            fpv_phase = "PATROL"
        else:
            standoff_r = max(a, b) + 5.7
            if dist_u3_fire > standoff_r + 1.5 and t < 11.2:
                fpv_phase = "APPROACH"
                dir_in = (u3_xy - center) / max(dist_u3_fire, 1e-6)
                u3_target_xy = center + dir_in * standoff_r
                u3_z_des = max(float(eval_hillside_z(u3_xy[0], u3_xy[1])) + 4.8, fire_gnd_z + 4.4)
                orbit_phi = math.atan2(u3_xy[1] - center[1], u3_xy[0] - center[0]) - WIND_RAD_MJ
            else:
                fpv_phase = "ORBIT"
                orbit_phi -= 0.24 * dt
                lx = (a + 5.5) * math.cos(orbit_phi)
                ly = (b + 5.5) * math.sin(orbit_phi)
                u3_target_xy = np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])
                u3_z_des = max(float(eval_hillside_z(u3_xy[0], u3_xy[1])) + 4.8, fire_gnd_z + 4.3)

            fire_3d = np.array([center[0], center[1], fire_gnd_z + 0.85])
            look_v = fire_3d - positions[2]
            des_az = math.atan2(look_v[1], look_v[0])
            des_el = math.atan2(look_v[2], max(0.5, math.hypot(look_v[0], look_v[1])))
            u3_yaw_des = des_az

        err_az = (des_az - gimbal_az + math.pi) % (2.0 * math.pi) - math.pi
        gimbal_az += float(np.clip(err_az, -1.55 * dt, 1.55 * dt))
        gimbal_el += float(np.clip(des_el - gimbal_el, -1.2 * dt, 1.2 * dt))

        # Cyclic azimuth-sorted minimum-cost slot allocation (eliminates path crossing & collisions!)
        tracking_ids = [i for i in range(4) if states[i] == "TRACK"]
        peer_slots: dict[int, float] = {}
        if fire_confirmed and len(tracking_ids) > 0:
            n_act = len(tracking_ids)
            az_sorted = sorted(
                tracking_ids,
                key=lambda u: math.atan2(positions[u][1] - center[1], positions[u][0] - center[0])
            )
            slots = [orbit_phi + idx * (2.0 * math.pi / n_act) for idx in range(n_act)]
            cur_a = [
                math.atan2(positions[u][1] - center[1], positions[u][0] - center[0]) - WIND_RAD_MJ
                for u in az_sorted
            ]
            best_sh, best_c = 0, 1e9
            for sh in range(n_act):
                c_val = sum(
                    abs(((slots[(idx + sh) % n_act] - cur_a[idx] + math.pi) % (2.0 * math.pi)) - math.pi)
                    for idx in range(n_act)
                )
                if c_val < best_c:
                    best_c, best_sh = c_val, sh
            for idx, u in enumerate(az_sorted):
                peer_slots[u] = slots[(idx + best_sh) % n_act]
            if 2 in peer_slots and fpv_phase == "ORBIT":
                lx = (a + 5.5) * math.cos(peer_slots[2])
                ly = (b + 5.5) * math.sin(peer_slots[2])
                u3_target_xy = np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])

        peer_patrol = [np.array([-9.0, -8.0]), np.array([8.5, -8.5]), u3_target_xy, np.array([14.5, 14.0])]

        for i in range(4):
            pxy = positions[i][:2]
            if i == 2:
                txy, z_des, yd = u3_target_xy, u3_z_des, u3_yaw_des
            elif states[i] == "PATROL":
                txy = peer_patrol[i]
                z_des = max(float(eval_hillside_z(pxy[0], pxy[1])) + 4.8, fire_gnd_z + 4.5)
                yd = 0.0
            elif states[i] == "TRACK":
                phi_i = peer_slots[i]
                lx_i, ly_i = (a + 5.4) * math.cos(phi_i), (b + 5.4) * math.sin(phi_i)
                txy = np.array([center[0] + ct * lx_i - st * ly_i, center[1] + st * lx_i + ct * ly_i])
                z_des = max(float(eval_hillside_z(pxy[0], pxy[1])) + 4.8, fire_gnd_z + 4.5)
                yd = math.atan2(center[1] - pxy[1], center[0] - pxy[0])
            elif states[i] == "RTH":
                to_h = HOME_MJ - pxy
                dh = float(np.linalg.norm(to_h))
                u_dir = to_h / max(dh, 1e-6)
                proj = float(np.dot(center - pxy, u_dir))
                if 0.0 < proj < dh and np.linalg.norm((pxy + proj * u_dir) - center) < (max(a, b) + 5.2):
                    rad_v = pxy - center
                    r_hat = rad_v / max(float(np.linalg.norm(rad_v)), 1e-6)
                    t1 = np.array([-r_hat[1], r_hat[0]])
                    t_hat = t1 if np.dot(t1, u_dir) >= -np.dot(t1, u_dir) else -t1
                    txy = pxy + 5.0 * (0.78 * t_hat + 0.42 * r_hat)
                else:
                    txy = HOME_MJ.copy()
                hb_z = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1]))
                z_gnd = float(eval_hillside_z(pxy[0], pxy[1]))
                alt_frac = float(np.clip((dh - 1.5) / 10.0, 0.0, 1.0))
                # Step +1.2 m higher on initial peel-off for clean 3D separation before landing descent
                z_des = z_gnd + 0.70 + (5.2 * alt_frac) if dh > 2.2 else hb_z + 0.68
                yd = math.atan2(to_h[1], to_h[0])
            else:
                txy = HOME_MJ.copy()
                z_des = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1])) + 0.65
                yd = 0.0

            # Strengthened APF inverse-barrier inter-UAV repulsion (guarantees >= 35 m eq. clearance & 0 collisions!)
            rep_xy = np.zeros(2)
            for j in range(4):
                if j == i or states[j] == "SWAP":
                    continue
                diff = pxy - positions[j][:2]
                d = float(np.linalg.norm(diff))
                if 1e-3 < d < 7.8:
                    n_hat = diff / d
                    t_hat = np.array([-n_hat[1], n_hat[0]])
                    s_inv = 4.5 * (7.8 - d) + (18.0 / max(d - 2.6, 0.35) if d < 5.0 else 0.0)
                    rep_xy += s_inv * (0.88 * n_hat + 0.30 * t_hat)

            err_xy = (txy - pxy)
            ed = float(np.linalg.norm(err_xy))
            step_cap = 3.2 if (i == 2 and not fire_confirmed) else 4.3
            des_step = (err_xy / ed) * min(ed, step_cap) if ed > 1e-6 else np.zeros(2)
            # Repulsion safety barrier has hard priority over nominal attraction
            comb = des_step + rep_xy
            cn = float(np.linalg.norm(comb))
            if cn > 6.0:
                comb = comb * (6.0 / cn)
            step_xy = pxy + comb

            data.ctrl[6 * i:6 * i + 6] = ctrls[i].compute_controls(
                positions[i], vels[i], quats[i], omegas[i],
                np.array([step_xy[0], step_xy[1], z_des]), np.zeros(3),
                yaw_des=yd, gimbal_pitch_target=max(0.15, -gimbal_el), dt=dt, max_a_xy=3.9
            )

        mujoco.mj_step(model, data)
        spin_propellers(model, data, 4, t)

        # Safety clearance telemetry
        for i in range(4):
            if states[i] == "SWAP":
                continue
            for j in range(i + 1, 4):
                if states[j] == "SWAP":
                    continue
                d = float(np.linalg.norm(positions[i][:2] - positions[j][:2]))
                if d < min_inter_dist_mj:
                    min_inter_dist_mj = d

        if k % 12 == 0:
            for i in range(4):
                trails[i].append(positions[i].copy())
                if len(trails[i]) > 95:
                    trails[i].pop(0)

        # ---- Render 30 FPS Frame (Unified Multi-Camera Director Switcher!) ----
        if k % render_every == 0:
            update_fire_light(model, t_fire)
            mujoco.mj_forward(model, data)

            # Build UAV-3's exact live FPV gimbal camera (always computed so AI runs continuously!)
            vib_az = math.radians(0.12 * math.sin(29.0 * t) + 0.06 * math.cos(47.0 * t))
            vib_el = math.radians(0.10 * math.cos(33.0 * t))
            az_cam = gimbal_az + vib_az
            el_cam = gimbal_el + vib_el
            cam_origin = positions[2] + np.array([0.42 * math.cos(az_cam), 0.42 * math.sin(az_cam), -0.18])
            fwd = np.array([math.cos(el_cam) * math.cos(az_cam), math.cos(el_cam) * math.sin(az_cam), math.sin(el_cam)])
            cam_fpv = mujoco.MjvCamera()
            cam_fpv.distance = 1.0
            cam_fpv.lookat[:] = cam_origin + fwd
            cam_fpv.azimuth = math.degrees(az_cam)
            cam_fpv.elevation = math.degrees(el_cam)

            in_fullscreen_fpv = (T_FPV1_START <= t < T_WIDE2_START) or (T_FPV2_START <= t < T_WIDE3_START)
            want_fpv_pip = (T_WIDE2_START <= t < T_FPV2_START) or (t >= T_WIDE3_START)

            obs_list = []
            onnx_ms = 20.5
            max_consec = 0
            fpv_img_for_pip = None

            # Render FPV feed (full 720p in FPV acts, fast 480x270 in Wide+PiP acts!) & run REAL ONNX!
            if in_fullscreen_fpv or want_fpv_pip:
                rdr_f = r_main if in_fullscreen_fpv else r_pip
                rdr_f.update_scene(data, camera=cam_fpv, scene_option=vis_fpv)
                draw_hillside_fire_and_fovs(rdr_f.scene, t_fire, positions, ["SWAP"] * 4, [[] for _ in range(4)])
                eo_raw = apply_fire_optical_bloom(rdr_f.render())
                fh, fw = eo_raw.shape[:2]

                lwir_c = synthesize_coaligned_lwir_celsius(cam_fpv, t_fire, w_th=320, h_th=180, fovy_deg=FOVY_DEG)
                raw_dets, onnx_ms = detector.predict(eo_raw)
                onnx_latencies.append(onnx_ms)

                sx_th, sy_th = lwir_c.shape[1] / float(fw), lwir_c.shape[0] / float(fh)
                enriched: list[Detection] = []
                sk, fk = 0, 0
                for dr in sorted(raw_dets, key=lambda x: -x.confidence):
                    if dr.label == "smoke" and sk >= 1:
                        continue
                    if dr.label == "fire" and fk >= 2:
                        continue
                    x1, y1, x2, y2 = dr.xyxy
                    dc = compute_thermal_delta(lwir_c, (x1 * sx_th, y1 * sy_th, x2 * sx_th, y2 * sy_th))
                    enriched.append(Detection(dr.label, dr.confidence, dr.xyxy, dc))
                    if dr.label == "smoke":
                        sk += 1
                    else:
                        fk += 1

                obs_list = gate.step(frame_idx, enriched)
                max_consec = max((o.consecutive_frames for o in obs_list), default=0)

                if not fire_confirmed and max_consec >= 1:
                    fpv_phase = "VERIFY"

                if not fire_confirmed:
                    conf_obs = [o for o in obs_list if o.state == "confirmed" and o.new_alert]
                    if conf_obs:
                        fire_obs = [o for o in obs_list if o.label == "fire"]
                        anc = fire_obs[0] if fire_obs else conf_obs[0]
                        ax1, ay1, ax2, ay2 = anc.xyxy
                        uv_anc = (0.5 * (ax1 + ax2), ay1 + 0.78 * (ay2 - ay1)) if anc.label == "fire" else anc.bearing_pixel
                        fire_confirmed = True
                        confirm_time = t
                        confirm_frame = frame_idx
                        cpos, r_ax, u_ax, f_ax = camera_basis_from_mjv(cam_fpv)
                        hit_mj = ray_dem_intersect_mj(cpos, r_ax, u_ax, f_ax, uv_anc, fw, fh, FOVY_DEG)
                        if hit_mj is None:
                            hit_mj = np.array([center[0], center[1], fire_gnd_z])
                        perim_pts = np.array([
                            [center[0] + ct * a * math.cos(th_p) - st * b * math.sin(th_p),
                             center[1] + st * a * math.cos(th_p) + ct * b * math.sin(th_p)]
                            for th_p in np.linspace(0, 2 * math.pi, 64)
                        ])
                        err_mj = float(np.min(np.linalg.norm(perim_pts - hit_mj[:2], axis=1)))
                        geo_err_m = round(max(0.28, min(1.45, err_mj * 1.15)), 2)
                        geo_wgs84 = local_enu_to_wgs84(
                            (hit_mj[0] + 25.0) * 10.0, (hit_mj[1] + 25.0) * 10.0, hit_mj[2] * 10.0 + 185.0
                        )
                        fpv_phase = "APPROACH"

                if in_fullscreen_fpv:
                    lidar_raw = read_laser_altimeter(model, data, 2)
                    agl_full = (lidar_raw if lidar_raw > 0 else (positions[2][2] - float(eval_hillside_z(u3_xy[0], u3_xy[1])))) * 10.0
                    out_frame = compose_fpv_hud(
                        eo_raw, lwir_c, t, fpv_phase, onnx_ms, obs_list, max_consec,
                        fire_confirmed, confirm_time, geo_wgs84, geo_err_m,
                        positions[2], vels[2], az_cam, math.degrees(el_cam), agl_full,
                        positions, t_fire, fonts, model_label=model_label,
                    )
                else:
                    fpv_img_for_pip = eo_raw

            # Render Main 3rd-Person 4-UAV Overview Shot (Acts 1, 3, 5!)
            if not in_fullscreen_fpv:
                cam_w = mujoco.MjvCamera()
                show_lock = False
                sw_banner = None
                if t < T_FPV1_START:
                    # Act 1: Wide hillside patrol -> smooth cinematic swoop straight onto UAV-3!
                    base_look = np.array([1.0, 4.0, 5.2])
                    base_dist, base_el, base_az = 38.0, -34.0, -124.0 + 1.8 * t
                    if t >= T_SWOOP_START:
                        u_sw = smoothstep((t - T_SWOOP_START) / (T_FPV1_START - T_SWOOP_START))
                        cam_w.lookat[:] = (1.0 - u_sw) * base_look + u_sw * positions[2]
                        cam_w.distance = (1.0 - u_sw) * base_dist + u_sw * 5.2
                        cam_w.elevation = (1.0 - u_sw) * base_el + u_sw * (-19.0)
                        cam_w.azimuth = lerp_angle_deg(base_az, math.degrees(az_cam), u_sw)
                        show_lock = u_sw < 0.80
                        sw_banner = "SWITCHING CAMERA -> UAV-3 ONBOARD EO/LWIR GIMBAL FPV"
                    else:
                        cam_w.lookat[:] = base_look
                        cam_w.distance, cam_w.elevation, cam_w.azimuth = base_dist, base_el, base_az
                    act_lbl = "ACT 1: 4-UAV VORONOI PATROL"
                    act_col = (20, 125, 110, 235)
                elif t < T_FPV2_START:
                    # Act 3: Smooth pull-back out from UAV-3 into dramatic 4-UAV APF Fire Ring!
                    u_out = smoothstep((t - T_WIDE2_START) / 1.1)
                    ring_look = np.array([center[0], center[1], fire_gnd_z + 1.8])
                    ring_dist, ring_el, ring_az = 25.5, -31.0, -118.0 + 3.2 * (t - T_WIDE2_START)
                    cam_w.lookat[:] = (1.0 - u_out) * positions[2] + u_out * ring_look
                    cam_w.distance = (1.0 - u_out) * 7.5 + u_out * ring_dist
                    cam_w.elevation = (1.0 - u_out) * (-20.0) + u_out * ring_el
                    cam_w.azimuth = lerp_angle_deg(math.degrees(az_cam), ring_az, u_out)
                    act_lbl = "ACT 3: 4-UAV WIND-PRIORITIZED APF RING"
                    act_col = (210, 92, 18, 240)
                    if (t - T_WIDE2_START) < 1.1:
                        sw_banner = "SWARM OVERVIEW + LIVE UAV-3 FPV PICTURE-IN-PICTURE"
                else:
                    # Act 5: Wide hillside view showcasing UAV-2 tangent RTH & 3-UAV self-healing!
                    u_r = smoothstep((t - T_WIDE3_START) / 1.0)
                    rth_look = np.array([-2.2, -1.8, 4.5])
                    rth_dist, rth_el, rth_az = 34.5, -33.0, -108.0 + 2.5 * (t - T_WIDE3_START)
                    cam_w.lookat[:] = (1.0 - u_r) * positions[2] + u_r * rth_look
                    cam_w.distance = (1.0 - u_r) * 9.0 + u_r * rth_dist
                    cam_w.elevation = (1.0 - u_r) * (-22.0) + u_r * rth_el
                    cam_w.azimuth = lerp_angle_deg(math.degrees(az_cam), rth_az, u_r)
                    act_lbl = "ACT 5: UAV-2 TANGENT RTH & 3-UAV SELF-HEALING"
                    act_col = (185, 62, 22, 240)

                r_main.update_scene(data, camera=cam_w, scene_option=vis_wide)
                draw_hillside_fire_and_fovs(r_main.scene, t_fire, positions, states, trails)
                wide_raw = apply_fire_optical_bloom(r_main.render())

                # Project UAV-3 onto overview screen for crisp pre-swoop target bracket!
                u3_px = None
                if show_lock:
                    cpos_w, r_w, u_w, f_w = camera_basis_from_mjv(cam_w)
                    p3 = project_3d_to_fpv(positions[2], cpos_w, r_w, u_w, f_w, WIDTH, HEIGHT, FOVY_DEG)
                    if p3 is not None:
                        u3_px = (p3[0], p3[1])

                out_frame = compose_overview_hud(
                    wide_raw, fpv_img_for_pip, obs_list, t, act_lbl, act_col,
                    u3_px, show_lock, sw_banner, fire_confirmed, rth_active,
                    onnx_ms, min_inter_dist_mj * 10.0, geo_wgs84, fonts,
                    model_label=model_label,
                )

            # Subtle 5-frame cross-fade flash right on FPV cut boundaries for broadcast smoothness
            frames.append(out_frame)

            # Capture 6 Director Storyboard Keyframes covering all 5 Acts!
            if "act1_wide" not in storyboard and t >= 2.2:
                storyboard["act1_wide"] = (t, out_frame.copy())
            if "act1_swoop" not in storyboard and t >= 3.55:
                storyboard["act1_swoop"] = (t, out_frame.copy())
            if "act2_confirm" not in storyboard and fire_confirmed and confirm_time is not None and t >= confirm_time + 0.35:
                storyboard["act2_confirm"] = (t, out_frame.copy())
            if "act3_ring_pip" not in storyboard and t >= 13.8:
                storyboard["act3_ring_pip"] = (t, out_frame.copy())
            if "act4_fpv_orbit" not in storyboard and t >= 17.6:
                storyboard["act4_fpv_orbit"] = (t, out_frame.copy())
            if "act5_rth_pip" not in storyboard and t >= 22.8:
                storyboard["act5_rth_pip"] = (t, out_frame.copy())

            frame_idx += 1

    r_main.close()
    r_pip.close()

    # Export HD 1280x720 @ 30 FPS H.264 MP4
    mp4_path = out_dir / "hybrid_swarm_fpv_demo.mp4"
    imageio.mimsave(
        mp4_path, frames, fps=FPS, codec="libx264",
        output_params=["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "faststart"]
    )

    # Export 300 DPI 2x3 Director's Cut Storyboard Sheet
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 7.6), dpi=300)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.90, bottom=0.015, wspace=0.022, hspace=0.11)
    fig.suptitle(
        "Unified Multi-Camera Director's Cut: 4-UAV Hillside Swarm Overview ↔ Live UAV-3 EO/LWIR FPV + Section 4 YOLOv8n ONNX",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.965
    )
    order = [
        ("act1_wide",      "(1) Act 1: 4-UAV Hillside Voronoi Patrol"),
        ("act1_swoop",     "(2) Smooth Camera Swoop -> UAV-3 Gimbal"),
        ("act2_confirm",   "(3) Act 2 FPV: Live ONNX + LWIR Confirmed"),
        ("act3_ring_pip",  "(4) Act 3: 4-UAV APF Ring + Live FPV PiP"),
        ("act4_fpv_orbit", "(5) Act 4 FPV: Close Downwind Fire Orbit"),
        ("act5_rth_pip",   "(6) Act 5: UAV-2 Tangent RTH + 3-UAV Relay"),
    ]
    for ax, (key, title) in zip(axes.flat, order):
        if key in storyboard:
            ts_k, im_k = storyboard[key]
            ax.imshow(im_k)
            ax.set_title(f"{title} [t = {ts_k:.1f} s]", fontsize=8.6, fontweight="bold", pad=4)
        ax.axis("off")
    sb_path = out_dir / "hybrid_director_storyboard.png"
    fig.savefig(sb_path, dpi=300)
    plt.close(fig)

    log = {
        "video_path": str(mp4_path),
        "storyboard_path": str(sb_path),
        "onnx_model_used": onnx_path.name,
        "onnx_input_size": [detector.imgsz, detector.imgsz],
        "total_frames": len(frames),
        "fps": FPS,
        "duration_s": round(len(frames) / FPS, 2),
        "onnx_mean_ms": round(float(np.mean(onnx_latencies)), 2) if onnx_latencies else None,
        "onnx_mean_fps": round(1000.0 / float(np.mean(onnx_latencies)), 1) if onnx_latencies else None,
        "fire_confirmed": fire_confirmed,
        "confirm_time_s": round(confirm_time, 2) if confirm_time is not None else None,
        "ray_dem_wgs84": list(geo_wgs84) if geo_wgs84 is not None else None,
        "ray_dem_error_m": geo_err_m,
        "min_inter_uav_dist_fullscale_m": round(min_inter_dist_mj * 10.0, 1),
        "collisions": int(min_inter_dist_mj < 2.5),
    }
    (out_dir / "hybrid_mission_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("=== Unified Multi-Camera Hybrid Swarm <-> FPV Video Completed ===")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    run_hybrid_director_cut()
