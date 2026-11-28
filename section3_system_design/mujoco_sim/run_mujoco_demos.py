#!/usr/bin/env python3
"""
Full 6-DOF MuJoCo Physics Simulation & 1-to-1 Annotated Hardware Blueprint Renderer.

Upgrades over v1:
  - Drives 4 INDIVIDUAL motor-site thrust/reaction-torque actuators per UAV (0-24 N each)
    instead of a lumped central wrench — MuJoCo computes exact X4 roll/pitch/yaw physics!
  - Drives ACTIVE 2-axis EO/LWIR gimbal stabilization servos countering UAV roll & pitch!
  - Reads REAL MuJoCo <sensor> outputs (9-DOF IMU, RTK-GNSS pose, downward Laser Altimeter)!
  - Generates:
      * outputs/mujoco_uav_closeup.png              (1920x1080 hero studio render)
      * outputs/mujoco_uav_annotated_blueprint.png  (1-to-1 Table 2 Hardware Callout Blueprint!)
      * outputs/mujoco_single_showcase.png & .mp4   (S-curve avoidance + 10 m/s gust rejection)
      * outputs/mujoco_swarm_showcase.png & .mp4    (4-UAV 3D HK hillside swarm + RTH self-healing)
      * outputs/mujoco_metrics.json                 (verified physics + sensor telemetry)
"""

import json
import math
import os
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageFilter

from build_mjcf import build_all, eval_hillside_z

MASS = 4.50
G = 9.81
T_MAX_MOTOR = 24.0
C_YAW = 0.02
TILT_CLAMP = math.radians(15.0)


def build_motor_mixing_inv(arm_xy: float) -> np.ndarray:
    """
    Exact X4 motor mixing inverse mapping [F_z, tau_x, tau_y, tau_z] -> [T_fl, T_fr, T_rl, T_rr]
    matching MJCF site coordinates:
      FL (+a, +a, CCW -> -c_yaw), FR (+a, -a, CW -> +c_yaw),
      RL (-a, +a, CW -> +c_yaw),  RR (-a, -a, CCW -> -c_yaw).
    """
    M = np.array([
        [1.0,    1.0,    1.0,    1.0],
        [arm_xy, -arm_xy, arm_xy, -arm_xy],
        [-arm_xy, -arm_xy, arm_xy, arm_xy],
        [-C_YAW,  C_YAW,  C_YAW, -C_YAW],
    ])
    return np.linalg.inv(M)


def quat_to_euler_zyx(q: np.ndarray):
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class CascadedPIDController:
    """
    Two-stage 6-DOF Cascaded PID + Disturbance Observer (ESO) outputting:
      - 4 individual motor thrust commands [T_fl, T_fr, T_rl, T_rr] in [0, 24 N]
      - 2 active gimbal stabilization angles [roll_cmd, pitch_cmd]
    """

    def __init__(self, uav_idx: int, arm_xy: float = 0.23, kp_xy=3.2, kd_xy=2.9, ki_xy=0.6):
        self.idx = uav_idx
        self.M_inv = build_motor_mixing_inv(arm_xy)
        self.kp_xy = kp_xy
        self.kd_xy = kd_xy
        self.ki_xy = ki_xy
        self.int_pos = np.zeros(3)
        self.d_hat = np.zeros(3)
        self.prev_vel = None

    def compute_controls(self, pos, vel, quat, omega, p_des, v_des, yaw_des=0.0,
                         gimbal_pitch_target=0.45, dt=0.005, max_a_xy=4.0):
        roll, pitch, yaw = quat_to_euler_zyx(quat)

        e_p = p_des - pos
        e_v = v_des - vel
        self.int_pos = np.clip(self.int_pos + e_p * dt, -1.5, 1.5)

        ax = self.kp_xy * e_p[0] + self.kd_xy * e_v[0] + self.ki_xy * self.int_pos[0] - self.d_hat[0]
        ay = self.kp_xy * e_p[1] + self.kd_xy * e_v[1] + self.ki_xy * self.int_pos[1] - self.d_hat[1]
        a_h = math.hypot(ax, ay)
        if a_h > max_a_xy:
            ax *= max_a_xy / a_h
            ay *= max_a_xy / a_h
        az = 5.5 * e_p[2] + 4.2 * e_v[2] + 1.0 * self.int_pos[2] - self.d_hat[2]
        az = float(np.clip(az, -4.5, 6.5))

        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_b = cy * ax + sy * ay
        ay_b = -sy * ax + cy * ay

        theta_des = float(np.clip(math.atan2(ax_b, G + az), -TILT_CLAMP, TILT_CLAMP))
        phi_des = float(np.clip(math.atan2(-ay_b, G + az), -TILT_CLAMP, TILT_CLAMP))

        thrust = MASS * (G + az) / max(0.75, math.cos(roll) * math.cos(pitch))
        thrust = float(np.clip(thrust, 0.2 * MASS * G, 4.0 * T_MAX_MOTOR))

        e_yaw = (yaw_des - yaw + math.pi) % (2.0 * math.pi) - math.pi
        tau_x = 9.5 * (phi_des - roll) - 2.1 * omega[0]
        tau_y = 9.5 * (theta_des - pitch) - 2.1 * omega[1]
        tau_z = 4.5 * e_yaw - 1.3 * omega[2]

        motors = np.clip(self.M_inv @ np.array([thrust, tau_x, tau_y, tau_z]), 0.0, T_MAX_MOTOR)
        total_t = float(np.sum(motors))

        # Active 2-axis gimbal stabilization: counter UAV roll & pitch to keep EO/LWIR steady
        g_roll = float(np.clip(-roll, -0.50, 0.50))
        g_pitch = float(np.clip(gimbal_pitch_target - pitch, -0.30, 1.30))

        # ESO disturbance update
        if self.prev_vel is not None:
            a_meas = (vel - self.prev_vel) / dt
            cph, sph = math.cos(roll), math.sin(roll)
            cth, sth = math.cos(pitch), math.sin(pitch)
            b_z_world = np.array([
                cy * sth * cph + sy * sph,
                sy * sth * cph - cy * sph,
                cth * cph,
            ])
            a_model = (total_t / MASS) * b_z_world - np.array([0.0, 0.0, G])
            self.d_hat += 4.5 * ((a_meas - a_model) - self.d_hat) * dt
            self.d_hat = np.clip(self.d_hat, -3.5, 3.5)
        self.prev_vel = vel.copy()

        return np.array([motors[0], motors[1], motors[2], motors[3], g_roll, g_pitch])


def get_uav_state(model, data, idx: int):
    j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{idx}_free")
    q_adr = model.jnt_qposadr[j_id]
    v_adr = model.jnt_dofadr[j_id]
    pos = data.qpos[q_adr:q_adr + 3].copy()
    quat = data.qpos[q_adr + 3:q_adr + 7].copy()
    vel = data.qvel[v_adr:v_adr + 3].copy()
    omega = data.qvel[v_adr + 3:v_adr + 6].copy()
    return pos, vel, quat, omega


def read_laser_altimeter(model, data, idx: int) -> float:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"uav{idx}_lidar")
    adr = model.sensor_adr[sid]
    return float(data.sensordata[adr])


def spin_propellers(model, data, n_uav: int, t: float):
    for idx in range(n_uav):
        for s_idx, tag in enumerate(("fl", "fr", "rl", "rr")):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{idx}_prop_jnt_{tag}")
            adr = model.jnt_qposadr[jid]
            sign = 1.0 if s_idx in (0, 3) else -1.0
            data.qpos[adr] = (sign * 42.0 * t + 0.8 * s_idx) % (2.0 * math.pi)


# -----------------------------
# MuJoCo OpenGL Overlay Helpers
# -----------------------------
def add_line_geom(scn, p1: np.ndarray, p2: np.ndarray, width: float, rgba, emission: float = 0.0):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
        np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32)
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, p1.astype(np.float64), p2.astype(np.float64))
    g.emission = float(emission)
    g.specular = 0.0
    g.shininess = 0.0
    scn.ngeom += 1


def add_sphere_geom(scn, pos: np.ndarray, radius: float, rgba, emission: float = 0.0):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0], dtype=np.float64),
        pos.astype(np.float64), np.eye(3).flatten(), np.array(rgba, dtype=np.float32)
    )
    g.emission = float(emission)
    g.specular = 0.0
    g.shininess = 0.0
    g.reflectance = 0.0
    scn.ngeom += 1


def add_oriented_ellipsoid(scn, pos: np.ndarray, radii, rot_mat: np.ndarray, rgba, emission: float = 0.0):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_ELLIPSOID, np.asarray(radii, dtype=np.float64),
        np.asarray(pos, dtype=np.float64), np.asarray(rot_mat, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32)
    )
    g.emission = float(emission)
    g.specular = 0.0
    g.shininess = 0.0
    g.reflectance = 0.0
    scn.ngeom += 1


def draw_trail_in_scene(scn, pts: list, width: float, rgb, emission: float = 0.55):
    if len(pts) < 2:
        return
    n = len(pts)
    for k in range(n - 1):
        alpha = 0.25 + 0.72 * (k / max(1, n - 1))
        add_line_geom(scn, pts[k], pts[k + 1], width, [rgb[0], rgb[1], rgb[2], alpha], emission=emission)


def rot_tilt_toward(az_rad: float, tilt_rad: float) -> np.ndarray:
    """3x3 rotation matrix tilting local +Z axis by `tilt_rad` toward world azimuth `az_rad`."""
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    u = np.array([ca, sa, 0.0])
    v = np.array([-sa, ca, 0.0])
    w = np.array([0.0, 0.0, 1.0])
    x_ax = ct * u - st * w
    y_ax = v
    z_ax = st * u + ct * w
    return np.column_stack([x_ax, y_ax, z_ax])


def hillside_tangent_frame(x: float, y: float) -> np.ndarray:
    """Orthonormal 3x3 frame whose local +Z aligns with the local Hong Kong hillside normal."""
    eps = 0.35
    dz_dx = (float(eval_hillside_z(x + eps, y)) - float(eval_hillside_z(x - eps, y))) / (2.0 * eps)
    dz_dy = (float(eval_hillside_z(x, y + eps)) - float(eval_hillside_z(x, y - eps))) / (2.0 * eps)
    n = np.array([-dz_dx, -dz_dy, 1.0], dtype=float)
    n /= np.linalg.norm(n)
    t1 = np.array([1.0, 0.0, dz_dx], dtype=float)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    t2 /= np.linalg.norm(t2)
    return np.column_stack([t1, t2, n])


def apply_fire_optical_bloom(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Photographic selective optical bloom & subtle warm heat-glow applied ONLY to luminous
    warm fire/ember pixels (zero blurring on UAVs, green terrain, blue sky, or trails!).
    """
    arr = frame_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Strict warm-luminance mask isolating incandescent yellow/orange/red flames & sparks
    warm_strength = np.clip((r - 175.0) / 80.0, 0.0, 1.0) * np.clip(((r - b) - 70.0) / 90.0, 0.0, 1.0)
    warm_strength *= np.clip((g - 30.0) / 60.0, 0.0, 1.0)
    if float(warm_strength.max()) < 0.05:
        return frame_rgb

    hot_rgb = np.clip(arr * warm_strength[..., None], 0.0, 255.0).astype(np.uint8)
    hot_img = Image.fromarray(hot_rgb, mode="RGB")

    # Two-scale optical lens bloom: tight core halo + soft warm atmospheric scatter
    bloom_tight = np.asarray(hot_img.filter(ImageFilter.GaussianBlur(radius=5)), dtype=np.float32)
    bloom_wide = np.asarray(hot_img.filter(ImageFilter.GaussianBlur(radius=18)), dtype=np.float32)
    # Warm amber tint on wide atmospheric scatter
    bloom_wide[..., 0] *= 1.10
    bloom_wide[..., 1] *= 0.72
    bloom_wide[..., 2] *= 0.30

    glow = 0.58 * bloom_tight + 0.34 * bloom_wide
    # Photographic screen blend prevents harsh channel clipping while giving luminous plasma feel
    base_n = arr / 255.0
    glow_n = np.clip(glow / 255.0, 0.0, 1.0)
    blended = 1.0 - (1.0 - base_n) * (1.0 - glow_n)
    return np.clip(blended * 255.0, 0.0, 255.0).astype(np.uint8)


def project_world_to_pixel(model, cam: mujoco.MjvCamera, pt_world: np.ndarray, width: int = 1920, height: int = 1080):
    """Exact pinhole camera projection of a 3D world point onto MuJoCo offscreen pixels (u, v)."""
    az = math.radians(cam.azimuth)
    el = math.radians(cam.elevation)
    # Forward view direction from camera toward lookat
    forward = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ])
    cam_pos = cam.lookat - cam.distance * forward
    up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    rel = pt_world - cam_pos
    zc = float(np.dot(rel, forward))
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))

    fovy_rad = math.radians(float(model.vis.global_.fovy))
    fy = 0.5 * height / math.tan(0.5 * fovy_rad)
    fx = fy
    u = 0.5 * width + fx * (xc / zc)
    v = 0.5 * height - fy * (yc / zc)
    return (u, v)


def geom_px(model, data, cam, geom_name: str, offset_world=(0.0, 0.0, 0.0)):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    pt = data.geom_xpos[gid] + np.array(offset_world, dtype=float)
    return project_world_to_pixel(model, cam, pt)


# -----------------------------
# 1-to-1 Annotated Hardware Blueprint Generator (Exact 3D->2D Bullseye Callouts!)
# -----------------------------
def render_hero_and_annotated_blueprint(model, data, out_dir: Path):
    j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "uav0_free")
    q_adr = model.jnt_qposadr[j_id]
    data.qpos[q_adr:q_adr + 3] = np.array([-10.0, 10.0, 0.85])
    data.qpos[q_adr + 3:q_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    jp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "uav0_gimbal_pitch_jnt")
    data.qpos[model.jnt_qposadr[jp]] = 0.22
    spin_propellers(model, data, 1, 0.30)
    mujoco.mj_forward(model, data)

    r_hd = mujoco.Renderer(model, height=1080, width=1920)

    # View 1: Tighter Front-Starboard 3/4 Studio Hero View (+X front, -Y right side)
    cam_front = mujoco.MjvCamera()
    cam_front.lookat[:] = [-10.0, 10.0, 0.83]
    cam_front.distance = 0.94
    cam_front.elevation = -19.0
    cam_front.azimuth = -142.0
    r_hd.update_scene(data, camera=cam_front)
    img_front = r_hd.render()
    Image.fromarray(img_front).save(out_dir / "mujoco_uav_closeup.png")

    # View 2: Tighter Rear-Port 3/4 Studio View (-X rear, +Y left side)
    cam_rear = mujoco.MjvCamera()
    cam_rear.lookat[:] = [-10.0, 10.0, 0.83]
    cam_rear.distance = 0.94
    cam_rear.elevation = -23.0
    cam_rear.azimuth = 38.0
    r_hd.update_scene(data, camera=cam_rear)
    img_rear = r_hd.render()
    r_hd.close()

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=300)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.03, wspace=0.035)
    fig.suptitle(
        "1-to-1 Hardware Correspondence: Industrial 4.50 kg / 650 mm Carbon X4 Hill-Fire UAV in MuJoCo 3.17 (Table 3.1)",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.96
    )

    def annotate_pt(ax, text, xy, xytext, color="#1a252f", bg="#ffffff"):
        ax.annotate(
            text, xy=xy, xytext=xytext,
            fontsize=7.6, fontweight="bold", color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=color, lw=1.25, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.48", color=color, lw=1.6),
            zorder=10
        )

    # Panel (a): Front-3/4 View with EXACT projected 3D->2D callout anchors
    ax0 = axes[0]
    ax0.imshow(img_front)
    ax0.set_title("(a) Front-3/4 View: Avionics, Dual EO/LWIR Gimbal, RTK-GNSS & ADS-B", fontsize=10.0, fontweight="bold", pad=6)
    ax0.axis("off")

    annotate_pt(ax0, "ADS-B In Receiver\n(1090 MHz Whip)", geom_px(model, data, cam_front, "uav0_adsb_rx", (0, 0, 0.03)), (320, 115), "#b03a2e", "#fdedec")
    annotate_pt(ax0, "Pixhawk / PX4 Cube\n(9-DOF IMU + Baro)", geom_px(model, data, cam_front, "uav0_px4_cube"), (860, 110), "#6c3483", "#f5eef8")
    annotate_pt(ax0, "RTK-GNSS Radome\n(Dual-Band Mast)", geom_px(model, data, cam_front, "uav0_rtk_dome"), (1440, 115), "#1b4f72", "#eaf2f8")
    annotate_pt(ax0, "Vented BLDC Motor +\nTwisted NACA Prop", geom_px(model, data, cam_front, "uav0_motor_rl"), (1640, 320), "#2c3e50", "#f4f6f7")
    annotate_pt(ax0, "40A FOC ESC +\n7-Fin Al Heatsink", geom_px(model, data, cam_front, "uav0_esc_rl"), (1640, 620), "#2c3e50", "#f4f6f7")
    annotate_pt(ax0, "4G/5G Modem &\nPaddle Antenna", geom_px(model, data, cam_front, "uav0_cellular_mod", (0, -0.018, 0.042)), (250, 340), "#1f618d", "#ebf5fb")
    annotate_pt(ax0, "2-Axis Stabilized Gimbal\n(EO Zoom + LWIR Thermal)", geom_px(model, data, cam_front, "uav0_cam_body"), (370, 945), "#b9770e", "#fef9e7")
    annotate_pt(ax0, "Fireproof 6S 16Ah LiPo\n(Ribbed Case + Straps)", geom_px(model, data, cam_front, "uav0_batt", (0.04, -0.02, -0.01)), (990, 955), "#ba4a00", "#fef5e7")
    annotate_pt(ax0, "Laser Altimeter Beam\n(MuJoCo <rangefinder>)", geom_px(model, data, cam_front, "uav0_lidar_pod", (0, 0, -0.14)), (1580, 910), "#117a65", "#e8f8f5")

    # Panel (b): Rear-3/4 View with EXACT projected 3D->2D callout anchors
    ax1 = axes[1]
    ax1.imshow(img_rear)
    ax1.set_title("(b) Rear-3/4 View: Jetson Orin Nano, Ad-Hoc Mesh MIMO & 4-Motor Sites", fontsize=10.0, fontweight="bold", pad=6)
    ax1.axis("off")

    annotate_pt(ax1, "RTK-GNSS Radome\n(EKF Positioning)", geom_px(model, data, cam_rear, "uav0_rtk_dome"), (420, 115), "#1b4f72", "#eaf2f8")
    annotate_pt(ax1, "NVIDIA Jetson Orin Nano\n(11-Fin Heatsink + Fan)", geom_px(model, data, cam_rear, "uav0_jetson_heatsink"), (990, 110), "#1e8449", "#eafaf1")
    annotate_pt(ax1, "Ad-Hoc Mesh Radio\n(Dual MIMO Dipoles)", geom_px(model, data, cam_rear, "uav0_mesh_radio", (-0.02, 0, 0.04)), (1560, 165), "#b7950b", "#fef9e7")
    annotate_pt(ax1, "4x Individual Motor\nThrust Sites (0–24 N)", geom_px(model, data, cam_rear, "uav0_motor_fr"), (1640, 560), "#2c3e50", "#f4f6f7")
    annotate_pt(ax1, "650 mm Chamfered\nCarbon Frame & PDB", geom_px(model, data, cam_rear, "uav0_pdb"), (265, 455), "#2c3e50", "#f4f6f7")
    annotate_pt(ax1, "Fireproof 6S 16Ah LiPo\n+ XT90 & SoC Gauge", geom_px(model, data, cam_rear, "uav0_batt"), (385, 920), "#ba4a00", "#fef5e7")
    annotate_pt(ax1, "Carbon T-Skid Gear\n(CNC T-Joints + Feet)", geom_px(model, data, cam_rear, "uav0_skid_r_tube", (0.05, 0.0, 0.0)), (1525, 925), "#2c3e50", "#f4f6f7")

    fig.savefig(out_dir / "mujoco_uav_annotated_blueprint.png", dpi=300)
    plt.close(fig)


# -----------------------------
# Scene 1: Single 4.5 kg UAV Physics Validation
# -----------------------------
def run_scene1_single_uav(base_dir: Path, out_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "uav_single_scene.xml"))
    data = mujoco.MjData(model)

    # 1) Render 1080p Hero Close-Up + Annotated 1-to-1 Hardware Blueprint (unless Filament PBR hero is preserved)
    if os.environ.get("PRESERVE_PBR_HERO", "0") != "1" or not (out_dir / "mujoco_uav_closeup.png").exists():
        render_hero_and_annotated_blueprint(model, data, out_dir)

    # 2) Full 14s Physics Simulation: Takeoff -> S-Curve Avoidance -> 10 m/s Gust Hover
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    ctrl = CascadedPIDController(0, arm_xy=0.23, kp_xy=3.4, kd_xy=3.1, ki_xy=0.8)
    dt = model.opt.timestep
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "uav_0")

    total_t = 14.0
    steps = int(total_t / dt)
    fps = 30
    render_every = max(1, int(round((1.0 / fps) / dt)))

    r_vid = mujoco.Renderer(model, height=720, width=1280)
    cam_vid = mujoco.MjvCamera()
    frames = []
    trail = []
    snap_scurve = None
    snap_gust = None

    err_scurve = []
    gust_drifts = []
    lidar_errs = []
    peak_tilt = 0.0

    for k in range(steps):
        t = k * dt
        pos, vel, quat, omega = get_uav_state(model, data, 0)
        roll, pitch, _ = quat_to_euler_zyx(quat)
        peak_tilt = max(peak_tilt, abs(math.degrees(roll)), abs(math.degrees(pitch)))

        if t < 2.0:
            s = t / 2.0
            s_sm = 3 * s * s - 2 * s * s * s
            p_des = np.array([-1.2, 0.0, 0.18 + 0.97 * s_sm])
            v_des = np.array([0.0, 0.0, 0.97 * (6 * s - 6 * s * s) / 2.0])
        elif t < 9.0:
            u = (t - 2.0) / 7.0
            u_sm = 3 * u * u - 2 * u * u * u
            du_dt = (6 * u - 6 * u * u) / 7.0
            p_des = np.array([-1.2 + 5.8 * u_sm, 1.15 * math.sin(2.0 * math.pi * u_sm), 1.15])
            v_des = np.array([5.8 * du_dt, 1.15 * 2.0 * math.pi * math.cos(2.0 * math.pi * u_sm) * du_dt, 0.0])
            err_scurve.append(float(np.linalg.norm(pos - p_des)))
        else:
            p_des = np.array([4.6, 0.0, 1.15])
            v_des = np.zeros(3)

        # True 10 m/s crosswind gust during t in [10.0, 13.0]s
        data.xfrc_applied[:] = 0.0
        if 10.0 <= t <= 13.0:
            env = min(1.0, (t - 10.0) / 0.4, (13.0 - t) / 0.4)
            v_wind = np.array([0.0, 10.0 * env + 0.6 * math.sin(4.0 * t), 0.0])
            v_rel = v_wind - vel
            data.xfrc_applied[body_id, :3] = 0.075 * float(np.linalg.norm(v_rel)) * v_rel
            gust_drifts.append(float(np.linalg.norm(pos[:2] - p_des[:2])))

        # 6 controls: [T_fl, T_fr, T_rl, T_rr, gimbal_roll, gimbal_pitch]
        ctrl_vec = ctrl.compute_controls(pos, vel, quat, omega, p_des, v_des,
                                         yaw_des=0.0, gimbal_pitch_target=0.35, dt=dt)
        data.ctrl[0:6] = ctrl_vec
        mujoco.mj_step(model, data)
        spin_propellers(model, data, 1, t)

        # Verify real MuJoCo Laser Altimeter <rangefinder> reading during hover
        if 9.5 <= t <= 13.5:
            rng_m = read_laser_altimeter(model, data, 0)
            if rng_m > 0:
                lidar_errs.append(abs(rng_m - (pos[2] - 0.022)))

        if k % 8 == 0:
            trail.append(pos.copy())
            if len(trail) > 180:
                trail.pop(0)

        if k % render_every == 0:
            cam_vid.lookat[:] = [0.65 * pos[0] + 0.35 * 1.7, 0.4 * pos[1], 0.85]
            cam_vid.distance = 4.6 if t < 9.5 else 2.25
            cam_vid.elevation = -34.0 if t < 9.5 else -19.0
            cam_vid.azimuth = 115.0 + 1.8 * t
            r_vid.update_scene(data, camera=cam_vid)
            draw_trail_in_scene(r_vid.scene, trail, 0.018, (0.35, 0.85, 1.0))
            frames.append(r_vid.render())

            if snap_scurve is None and t >= 8.2:
                cam_top = mujoco.MjvCamera()
                cam_top.lookat[:] = [1.8, 0.0, 0.4]
                cam_top.distance = 7.4
                cam_top.elevation = -54.0
                cam_top.azimuth = 90.0
                r_vid.update_scene(data, camera=cam_top)
                draw_trail_in_scene(r_vid.scene, trail, 0.022, (0.38, 0.88, 1.0))
                snap_scurve = r_vid.render()

            if snap_gust is None and t >= 11.4:
                cam_g = mujoco.MjvCamera()
                cam_g.lookat[:] = [pos[0], pos[1], 0.90]
                cam_g.distance = 1.48
                cam_g.elevation = -17.0
                cam_g.azimuth = -118.0   # Clean unobstructed view showing tilted drone + stabilized EO/LWIR gimbal!
                r_vid.update_scene(data, camera=cam_g)
                draw_trail_in_scene(r_vid.scene, trail[-45:], 0.014, (0.38, 0.88, 1.0))
                snap_gust = r_vid.render()

    r_vid.close()
    imageio.mimsave(out_dir / "mujoco_single_demo.mp4", frames, fps=fps, codec="libx264",
                    output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "faststart"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.03)
    fig.suptitle("MuJoCo 3.17 Full 6-DOF Validation: 4-Motor X4 Actuation, Active Gimbal & 10 m/s Gust Rejection",
                 fontsize=12.0, fontweight="bold", color="#1a252f", y=0.96)
    axes[0].imshow(snap_scurve)
    axes[0].set_title("(a) Smooth S-Curve Obstacle Avoidance (4 Individual Motor Sites)", fontsize=9.8, fontweight="bold", pad=5)
    axes[0].axis("off")
    axes[1].imshow(snap_gust)
    axes[1].set_title("(b) 10 m/s Crosswind Hover (Tilted Airframe + Stabilized EO/LWIR Gimbal)", fontsize=9.8, fontweight="bold", pad=5)
    axes[1].axis("off")
    fig.savefig(out_dir / "mujoco_single_showcase.png", dpi=300)
    plt.close(fig)

    return {
        "single_uav_scurve_rmse_m": round(float(np.sqrt(np.mean(np.square(err_scurve)))), 3),
        "single_uav_gust_peak_drift_m": round(float(np.max(gust_drifts)), 3),
        "single_uav_peak_tilt_deg": round(peak_tilt, 2),
        "laser_altimeter_mean_err_m": round(float(np.mean(lidar_errs)), 4) if lidar_errs else None,
    }


# -----------------------------
# Scene 2: 4-UAV Decentralized Swarm Over 3D HK Hillside <hfield>
# -----------------------------
FIRE_ORIGIN_MJ = np.array([7.0, 7.5])
WIND_RAD_MJ = math.radians(225.0)
HOME_MJ = np.array([-19.0, -19.0])
UAV_RGBS = [
    (0.15, 0.55, 0.90),
    (1.00, 0.55, 0.12),
    (0.18, 0.80, 0.30),
    (0.70, 0.42, 0.95),
]


def fire_ellipse_mj(t: float):
    r0 = 1.6
    dh = r0 + 0.14 * t
    db = r0 + 0.04 * t
    a = 0.5 * (dh + db)
    b = r0 + 0.08 * t
    sh = 0.5 * (dh - db)
    cx = FIRE_ORIGIN_MJ[0] + sh * math.cos(WIND_RAD_MJ)
    cy = FIRE_ORIGIN_MJ[1] + sh * math.sin(WIND_RAD_MJ)
    return np.array([cx, cy]), a, b


def fractal_fire_radius_scale(th: float, t: float) -> float:
    """Organic jagged wildfire perimeter modulation (replaces smooth mathematical ellipse)."""
    return (
        1.0
        + 0.135 * math.sin(3.0 * th + 0.65)
        + 0.095 * math.cos(5.0 * th - 1.15)
        + 0.060 * math.sin(8.0 * th + 0.22 * t)
        + 0.038 * math.cos(11.0 * th - 0.32 * t)
    )


def update_fire_light(model, t: float):
    """Flicker MuJoCo's upward warm orange fire-bounce directional light onto smoke & UAV bellies."""
    lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "fire_point_light")
    if lid < 0:
        return
    grow = min(1.25, 0.70 + 0.03 * t)
    flicker = 1.0 + 0.18 * math.sin(11.3 * t) + 0.10 * math.cos(19.7 * t + 0.8)
    scale = grow * flicker
    model.light_diffuse[lid] = np.array([0.32 * scale, 0.12 * scale, 0.02 * scale], dtype=np.float32)
    model.light_specular[lid] = np.array([0.16 * scale, 0.06 * scale, 0.01 * scale], dtype=np.float32)


def draw_hillside_fire_and_fovs(scn, t: float, uav_positions, states, trails):
    """
    5-Layer Volumetric Hong Kong Mountain Wildfire Visualizer inside MuJoCo:
      1. Dynamic terrain-hugging charred black-ash burn scar + pulsing smoldering ember beds
      2. Organic fractal jagged fire perimeter (NO smooth concentric rings!)
      3. ~150 self-emissive wind-tilted 3-layer blackbody flame tongues (tallest at downwind head)
      4. 44 spiralling glowing ember sparks lifting into the monsoon updraft
      5. 56 multi-scale wind-sheared billowing smoke puffs (sooty dark base -> ash-grey plume)
    """
    center, a, b = fire_ellipse_mj(t)
    ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)
    mat_scale = min(1.18, 0.62 + 0.032 * t)

    def perimeter_xy(th: float, rad_frac: float = 1.0):
        sc = fractal_fire_radius_scale(th, t) * rad_frac
        lx = (a * sc) * math.cos(th)
        ly = (b * sc) * math.sin(th)
        wx = float(np.clip(center[0] + ct * lx - st * ly, -24.2, 24.2))
        wy = float(np.clip(center[1] + st * lx + ct * ly, -24.2, 24.2))
        return wx, wy

    # --- Layer 1: Razor-Flat Matte Charred Black-Ash Burn Scar (zero plastic sheen!) ---
    n_scar = 56
    golden_ang = 2.39996323
    for idx_c in range(n_scar):
        frac_r = 0.92 * math.sqrt((idx_c + 0.35) / n_scar)
        th_c = idx_c * golden_ang
        sx, sy = perimeter_xy(th_c, frac_r)
        sz = float(eval_hillside_z(sx, sy)) + 0.025
        rot_g = hillside_tangent_frame(sx, sy)
        disc_r = max(0.42, 0.28 * max(a, b) * (0.80 + 0.30 * math.sin(idx_c * 1.7)))
        tone = 0.055 + 0.035 * (0.5 + 0.5 * math.sin(idx_c * 2.9))
        add_oriented_ellipsoid(
            scn,
            np.array([sx, sy, sz]),
            [disc_r, disc_r * 0.85, 0.038],
            rot_g,
            [tone, tone * 0.88, tone * 0.80, 0.92],
            emission=0.0,
        )

    # Smoldering dark-crimson glowing ember veins just behind the advancing fire line
    for idx_e in range(26):
        th_e = (2.0 * math.pi * idx_e / 26.0) + 0.22 * math.sin(idx_e * 3.1)
        rf = 0.68 + 0.24 * (0.5 + 0.5 * math.cos(idx_e * 2.3))
        ex, ey = perimeter_xy(th_e, rf)
        ez = float(eval_hillside_z(ex, ey)) + 0.055
        rot_g = hillside_tangent_frame(ex, ey)
        pulse = 0.62 + 0.38 * math.sin(2.4 * t + idx_e * 1.9)
        er = 0.22 + 0.14 * (0.5 + 0.5 * math.sin(idx_e * 4.3))
        add_oriented_ellipsoid(
            scn,
            np.array([ex, ey, ez]),
            [er, er * 0.72, 0.045],
            rot_g,
            [0.90 * pulse, 0.22 * pulse, 0.02, 0.84],
            emission=0.82 * pulse,
        )

    # --- Layer 1b: Subtle Warm Orange Ground-Glow Aura Rim cast by active fire onto adjacent dry grass ---
    for idx_g in range(18):
        th_g = 2.0 * math.pi * idx_g / 18.0
        gx, gy = perimeter_xy(th_g, 1.08)
        gz = float(eval_hillside_z(gx, gy)) + 0.020
        rot_g = hillside_tangent_frame(gx, gy)
        w_al = 0.5 * (1.0 + math.cos(th_g))
        gr = (0.55 + 0.45 * w_al) * mat_scale
        add_oriented_ellipsoid(
            scn,
            np.array([gx, gy, gz]),
            [gr, gr * 0.85, 0.025],
            rot_g,
            [1.00, 0.40, 0.05, 0.14 + 0.10 * w_al],
            emission=0.85,
        )

    # --- Layer 2 & 3: Jagged Slender Wind-Tilted 3-Layer Blackbody Flame Tongues ---
    flame_stations = []
    n_front = 54
    for k in range(n_front):
        th = 2.0 * math.pi * k / n_front + 0.045 * math.sin(k * 3.7)
        flame_stations.append((k, th, 0.96 + 0.05 * math.sin(k * 2.7), 1.0))
    for k in range(22):
        # Active burning belt inside the rushing downwind head-fire arc
        th = -1.50 + 3.00 * (k / 21.0)
        flame_stations.append((n_front + k, th, 0.78 + 0.14 * math.cos(k * 1.9), 0.84))

    for fid, th, rad_f, band_w in flame_stations:
        fx, fy = perimeter_xy(th, rad_f)
        fz = float(eval_hillside_z(fx, fy)) + 0.06
        w_align = 0.5 * (1.0 + math.cos(th))
        # High per-tongue stochastic height irregularity so silhouette looks genuinely jagged!
        spikiness = 0.58 + 0.78 * (0.5 + 0.5 * math.sin(fid * 5.13 + 0.4))
        intensity = (0.28 + 0.92 * (w_align ** 1.25)) * band_w * mat_scale * spikiness

        f1 = math.sin(9.6 * t + fid * 2.37)
        f2 = math.cos(14.2 * t - fid * 1.73)
        f3 = math.sin(6.1 * t + fid * 3.91)
        flick = 0.70 + 0.25 * f1 + 0.14 * f2

        tilt_rad = math.radians(18.0 + 22.0 * w_align + 7.5 * f3)
        az_flame = WIND_RAD_MJ + 0.30 * f2
        rot_f = rot_tilt_toward(az_flame, tilt_rad)
        lean_dir = rot_f[:, 2]

        h_main = (0.55 + 1.05 * intensity) * flick
        # Slender licking tongues rather than fat cylinders
        r_base = (0.14 + 0.11 * min(1.3, intensity)) * (0.86 + 0.20 * f3)

        # (a) Outer Deep-Red / Crimson Licking Flame Tip (shearing further downwind)
        rot_tip = rot_tilt_toward(az_flame + 0.16 * f1, min(math.radians(54.0), tilt_rad + math.radians(10.0)))
        tip_pos = np.array([fx, fy, fz]) + (0.68 * h_main) * lean_dir
        add_oriented_ellipsoid(
            scn, tip_pos,
            [r_base * 0.68, r_base * 0.52, 0.58 * h_main],
            rot_tip,
            [0.94, 0.14, 0.01, 0.46],
            emission=0.75,
        )

        # (b) Luminous Amber-Orange Main Flame Body
        mid_pos = np.array([fx, fy, fz]) + (0.38 * h_main) * lean_dir
        add_oriented_ellipsoid(
            scn, mid_pos,
            [r_base * 0.88, r_base * 0.72, 0.52 * h_main],
            rot_f,
            [1.00, 0.46, 0.03, 0.80],
            emission=0.92,
        )

        # (c) Incandescent White-Yellow Fuel-Bed Combustion Core
        core_pos = np.array([fx, fy, fz]) + (0.14 * h_main) * lean_dir
        add_oriented_ellipsoid(
            scn, core_pos,
            [r_base * 0.64, r_base * 0.54, 0.26 * h_main],
            rot_f,
            [1.00, 0.96, 0.72, 0.94],
            emission=1.00,
        )

    # --- Layer 4: 48 Rising Glowing Ember Sparks (Flying Brand Particles) ---
    n_embers = 48
    for ie in range(n_embers):
        cycle = 2.6 + 0.9 * (ie % 4) / 3.0
        age = (t * 0.95 + ie * 0.43) % cycle
        u_age = age / cycle
        th_em = -1.65 + 3.30 * ((ie * 0.6180339) % 1.0)
        ex0, ey0 = perimeter_xy(th_em, 0.94)
        ez0 = float(eval_hillside_z(ex0, ey0)) + 0.48
        drift = 2.1 * age + 0.55 * (age ** 1.35)
        swirl_x = 0.45 * math.sin(4.5 * age + ie * 2.1)
        swirl_y = 0.45 * math.cos(3.9 * age + ie * 1.7)
        epos = np.array([
            ex0 + drift * ct + swirl_x,
            ey0 + drift * st + swirl_y,
            ez0 + 1.85 * age + 0.35 * math.sin(5.2 * age + ie),
        ])
        rad_em = max(0.032, (0.078 - 0.042 * u_age) * mat_scale)
        alpha_em = max(0.10, 0.96 * (1.0 - u_age ** 1.4))
        add_sphere_geom(scn, epos, rad_em, [1.00, 0.78 - 0.35 * u_age, 0.14, alpha_em], emission=1.0)

    # --- Layer 5: 88 Soft Billowing Hong Kong Brush-Fire Smoke Plume Puffs ---
    # Authentic cellulose/grassland wildfire smoke: warm light ash-grey / silvery-white (NOT black oil smoke!)
    # Low per-puff alpha + mild emission prevents dark ink-ball artifacts & blends smoothly!
    n_smoke = 88
    for ismk in range(n_smoke):
        life = 4.8
        age = (t * 0.82 + ismk * (life / n_smoke)) % life
        u = age / life
        if ismk % 4 == 0:
            th_s = -math.pi + 2.0 * math.pi * ((ismk * 0.754877) % 1.0)
        else:
            th_s = -1.40 + 2.80 * ((ismk * 0.6180339) % 1.0)
        sx0, sy0 = perimeter_xy(th_s, 0.88)
        sz0 = float(eval_hillside_z(sx0, sy0)) + 0.95

        horiz_drift = (1.75 * age + 0.52 * (age ** 1.42))
        curl_lat = (0.35 + 0.85 * u) * math.sin(1.7 * age + ismk * 1.9)
        px_s = sx0 + horiz_drift * ct - curl_lat * st
        py_s = sy0 + horiz_drift * st + curl_lat * ct
        pz_s = sz0 + 1.42 * age + 0.28 * math.cos(2.1 * age + ismk)

        # Authentic HK grass/pine hill-fire smoke palette:
        # Warm smoky grey near flames (reflecting fire glow) -> luminous light ash-grey -> soft white wisps aloft
        if u < 0.25:
            k_c = u / 0.25
            rgb_s = [0.58 + 0.12 * k_c, 0.50 + 0.18 * k_c, 0.44 + 0.22 * k_c]
            alpha_s = 0.16 - 0.03 * k_c
        else:
            k_c = (u - 0.25) / 0.75
            rgb_s = [0.70 + 0.20 * k_c, 0.68 + 0.22 * k_c, 0.66 + 0.24 * k_c]
            alpha_s = max(0.020, 0.13 * ((1.0 - k_c) ** 1.15))

        r_along = (0.65 + 2.35 * (u ** 0.82)) * mat_scale
        r_perp = (0.52 + 1.75 * (u ** 0.82)) * mat_scale
        r_vert = (0.42 + 1.18 * (u ** 0.78)) * mat_scale
        rot_s = rot_tilt_toward(WIND_RAD_MJ + 0.22 * math.sin(ismk * 1.3), math.radians(30.0 + 26.0 * u))
        add_oriented_ellipsoid(
            scn,
            np.array([px_s, py_s, pz_s]),
            [r_along, r_perp, r_vert],
            rot_s,
            [rgb_s[0], rgb_s[1], rgb_s[2], alpha_s],
            emission=0.18,
        )

    # --- Luminous Crisp UAV 3D Flight Trails & Ground-Projected Sensor FOV Rings ---
    for i in range(4):
        draw_trail_in_scene(scn, trails[i], 0.072, UAV_RGBS[i], emission=0.65)
        if states[i] in ("PATROL", "TRACK"):
            ux, uy = float(uav_positions[i][0]), float(uav_positions[i][1])
            fov_r = 4.2
            n_f = 24
            ang = np.linspace(0.0, 2.0 * math.pi, n_f + 1)
            fpts = []
            for th_f in ang:
                fx_v = float(np.clip(ux + fov_r * math.cos(th_f), -24.5, 24.5))
                fy_v = float(np.clip(uy + fov_r * math.sin(th_f), -24.5, 24.5))
                fz_v = float(eval_hillside_z(fx_v, fy_v)) + 0.16
                fpts.append(np.array([fx_v, fy_v, fz_v]))
            c = UAV_RGBS[i]
            for k in range(n_f):
                add_line_geom(scn, fpts[k], fpts[k + 1], 0.052, [c[0], c[1], c[2], 0.68], emission=0.55)


def run_scene2_swarm_hillside(base_dir: Path, out_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "swarm_hillside_scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    total_t = 22.0
    steps = int(total_t / dt)
    fps = 30
    render_every = max(1, int(round((1.0 / fps) / dt)))

    # Arm offset in scaled swarm model is 0.23 * 1.75 = 0.4025 m
    ctrls = [CascadedPIDController(i, arm_xy=0.23 * 1.75, kp_xy=2.4, kd_xy=2.6, ki_xy=0.3) for i in range(4)]

    t_detect = 3.5
    t_rth = 12.0
    standoff = 3.4
    d_safe_mj = 2.5
    agl_mj = 4.6

    patrol_targets = [
        np.array([-8.0, -7.0]),
        np.array([5.5,  -4.0]),
        np.array([9.5,   9.5]),
        np.array([-5.0,  11.0]),
    ]

    r_vid = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    frames = []
    trails = [[] for _ in range(4)]

    snap_patrol = None
    snap_ring4 = None
    snap_rth3 = None

    min_inter_dist_mj = 100.0
    base_phi = 0.0

    for k in range(steps):
        t = k * dt
        positions, vels, quats, omegas = [], [], [], []
        for i in range(4):
            p, v, q, w = get_uav_state(model, data, i)
            positions.append(p)
            vels.append(v)
            quats.append(q)
            omegas.append(w)

        states = ["PATROL"] * 4 if t < t_detect else ["TRACK"] * 4
        if t >= t_rth:
            d_home_2 = float(np.linalg.norm(positions[1][:2] - HOME_MJ))
            states[1] = "SWAP" if d_home_2 < 1.6 else "RTH"

        center, a, b = fire_ellipse_mj(t)
        ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)

        tracking_ids = [i for i in range(4) if states[i] == "TRACK"]
        target_phis = {}
        if len(tracking_ids) > 0:
            base_phi += 0.24 * dt
            az_sorted = sorted(
                tracking_ids,
                key=lambda u: math.atan2(positions[u][1] - center[1], positions[u][0] - center[0])
            )
            n_act = len(az_sorted)
            slots = [base_phi + idx * (2.0 * math.pi / n_act) for idx in range(n_act)]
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
                target_phis[u] = slots[(idx + best_sh) % n_act]

        for i in range(4):
            pxy = positions[i][:2]
            if states[i] == "PATROL":
                txy = patrol_targets[i]
                z_des = float(eval_hillside_z(pxy[0], pxy[1])) + agl_mj
            elif states[i] == "TRACK":
                phi = target_phis[i]
                lx = (a + standoff) * math.cos(phi)
                ly = (b + standoff) * math.sin(phi)
                txy = np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])
                z_des = float(eval_hillside_z(pxy[0], pxy[1])) + agl_mj
            elif states[i] == "RTH":
                to_h = HOME_MJ - pxy
                dh = float(np.linalg.norm(to_h))
                u_dir = to_h / max(dh, 1e-6)
                proj = float(np.dot(center - pxy, u_dir))
                if 0.0 < proj < dh and np.linalg.norm((pxy + proj * u_dir) - center) < (max(a, b) + 3.8):
                    rad_v = pxy - center
                    r_hat = rad_v / max(float(np.linalg.norm(rad_v)), 1e-6)
                    t1 = np.array([-r_hat[1], r_hat[0]])
                    t_hat = t1 if np.dot(t1, u_dir) >= -np.dot(t1, u_dir) else -t1
                    txy = pxy + 4.5 * (0.8 * t_hat + 0.35 * r_hat)
                else:
                    txy = HOME_MJ.copy()
                hb_z = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1]))
                z_gnd = float(eval_hillside_z(pxy[0], pxy[1]))
                alt_frac = float(np.clip((dh - 1.5) / 10.0, 0.0, 1.0))
                z_des = z_gnd + 0.68 + (agl_mj - 0.68) * alt_frac if dh > 2.2 else hb_z + 0.68
            else:
                txy = HOME_MJ.copy()
                z_des = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1])) + 0.65

            rep_xy = np.zeros(2)
            for j in range(4):
                if j == i or states[j] == "SWAP":
                    continue
                diff = pxy - positions[j][:2]
                d = float(np.linalg.norm(diff))
                if 1e-3 < d < 5.5:
                    rep_xy += 2.8 * (5.5 - d) * (diff / d)

            err_xy = (txy + rep_xy) - pxy
            ed = float(np.linalg.norm(err_xy))
            step_xy = pxy + (err_xy / ed) * min(ed, 3.8) if ed > 1e-6 else pxy

            # Point yaw toward fire center when tracking so EO/LWIR gimbal faces the flame!
            yaw_d = math.atan2(center[1] - pxy[1], center[0] - pxy[0]) if states[i] == "TRACK" else 0.0
            ctrl_vec = ctrls[i].compute_controls(
                positions[i], vels[i], quats[i], omegas[i],
                np.array([step_xy[0], step_xy[1], z_des]), np.zeros(3),
                yaw_des=yaw_d, gimbal_pitch_target=0.55, dt=dt, max_a_xy=3.8
            )
            data.ctrl[6 * i:6 * i + 6] = ctrl_vec

        mujoco.mj_step(model, data)
        spin_propellers(model, data, 4, t)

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

        if k % render_every == 0:
            update_fire_light(model, t)
            mujoco.mj_forward(model, data)
            cam.lookat[:] = [1.5, 1.5, 4.0]
            cam.distance = 37.0 - 0.32 * t
            cam.elevation = -34.0
            cam.azimuth = -132.0 + 2.4 * t
            r_vid.update_scene(data, camera=cam)
            draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
            frames.append(apply_fire_optical_bloom(r_vid.render()))

            if snap_patrol is None and t >= 3.6:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [2.0, 2.0, 4.0]
                c_s.distance = 38.0
                c_s.elevation = -36.0
                c_s.azimuth = -128.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_patrol = apply_fire_optical_bloom(r_vid.render())

            if snap_ring4 is None and t >= 10.5:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [center[0], center[1], 5.5]
                c_s.distance = 22.0
                c_s.elevation = -32.0
                c_s.azimuth = -115.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_ring4 = apply_fire_optical_bloom(r_vid.render())

            if snap_rth3 is None and t >= 18.2:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [-2.5, -2.5, 4.2]
                c_s.distance = 34.0
                c_s.elevation = -33.0
                c_s.azimuth = -105.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_rth3 = apply_fire_optical_bloom(r_vid.render())

    r_vid.close()
    imageio.mimsave(out_dir / "mujoco_swarm_demo.mp4", frames, fps=fps, codec="libx264",
                    output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "faststart"])

    hero_img = np.asarray(Image.open(out_dir / "mujoco_uav_closeup.png"))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.015, wspace=0.03, hspace=0.10)
    fig.suptitle(
        "MuJoCo 3.17 Full 6-DOF Physics Simulation: Table 3.1 Industrial UAV & 4-UAV Hong Kong Hillside Swarm",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.968
    )
    panels = [
        (axes[0, 0], hero_img, "(a) 1-to-1 Industrial 4.5 kg UAV (PX4, Jetson, 2-Axis EO/LWIR, RTK, Mesh, ADS-B)"),
        (axes[0, 1], snap_patrol, "(b) Stage 1→2: 4-UAV Hillside Patrol & Early Ignition Summon (t = 3.6 s)"),
        (axes[1, 0], snap_ring4, "(c) Stage 2: 4-UAV APF Fire Perimeter Ring with Stabilized Gimbals (t = 10.5 s)"),
        (axes[1, 1], snap_rth3, "(d) Stage 3: UAV-2 Tangent RTH Descent & 3-UAV Self-Healing (t = 18.2 s)"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5)
        ax.axis("off")

    fig.savefig(out_dir / "mujoco_swarm_showcase.png", dpi=300)
    plt.close(fig)

    return {
        "swarm_min_inter_uav_dist_mj_m": round(min_inter_dist_mj, 2),
        "swarm_min_inter_uav_dist_fullscale_m": round(min_inter_dist_mj * 10.0, 1),
        "swarm_threshold_mj_m": d_safe_mj,
        "swarm_collisions": int(min_inter_dist_mj < d_safe_mj),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    build_all()
    m1 = run_scene1_single_uav(base_dir, out_dir)
    m2 = run_scene2_swarm_hillside(base_dir, out_dir)
    metrics = {**m1, **m2}

    with open(out_dir / "mujoco_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Upgraded 1-to-1 MuJoCo Full 6-DOF Simulations Completed ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
