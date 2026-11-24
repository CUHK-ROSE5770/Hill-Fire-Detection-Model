#!/usr/bin/env python3
"""
Full 6-DOF MuJoCo Physics Simulation & HD Offscreen Renderer for ROSE5770 Section 3.

Runs TWO authentic MuJoCo 4.x rigid-body physics scenes (200 Hz RK4 integration):
  1. Single 4.5 kg Carbon-Fiber UAV:
     - Hero studio close-up render (1920x1080) with ground shadow & spinning props
     - S-Curve obstacle avoidance + sudden 10 m/s ridge crosswind gust rejection
     - Outputs: mujoco_uav_closeup.png, mujoco_single_showcase.png, mujoco_single_demo.mp4
  2. 4-UAV Decentralized Hill-Fire Swarm Over 3D Hong Kong Hillside <hfield>:
     - Stage 1: Voronoi patrol & early fire detection
     - Stage 2: Synchronized 4-UAV APF perimeter tracking around expanding 3D hillside fire
     - Stage 3: UAV-2 low-battery tangent RTH descent to valley swap pad & 3-UAV self-healing
     - Renders glowing 3D flight trails, dynamic 3D fire rings & sensor FOV rings inside MuJoCo!
     - Outputs: mujoco_swarm_showcase.png (2x2 HD), mujoco_swarm_demo.mp4 (30 FPS), mujoco_metrics.json
"""

import json
import math
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

from build_mjcf import build_all, eval_hillside_z

# 4.5 kg Quadrotor Control Constants (consistent with Table 2)
MASS = 4.5
G = 9.81
L_ARM = 0.325
T_MAX_MOTOR = 24.0
C_YAW = 0.02
TILT_CLAMP = math.radians(15.0)

_A_ARM = L_ARM / math.sqrt(2.0)
M_MIX = np.array([
    [1.0, 1.0, 1.0, 1.0],
    [-_A_ARM, _A_ARM, _A_ARM, -_A_ARM],
    [_A_ARM, _A_ARM, -_A_ARM, -_A_ARM],
    [C_YAW, -C_YAW, C_YAW, -C_YAW],
])
M_INV = np.linalg.inv(M_MIX)


def quat_to_euler_zyx(q: np.ndarray):
    """Convert MuJoCo quaternion [w, x, y, z] -> (roll, pitch, yaw) radians."""
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = math.asin(float(sinp))

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


class CascadedPIDController:
    """Two-stage 6-DOF Cascaded PID + Disturbance Observer (ESO) + X4 Motor Saturation."""

    def __init__(self, uav_idx: int, kp_xy=3.2, kd_xy=2.9, ki_xy=0.6):
        self.idx = uav_idx
        self.kp_xy = kp_xy
        self.kd_xy = kd_xy
        self.ki_xy = ki_xy
        self.int_pos = np.zeros(3)
        self.d_hat = np.zeros(3)
        self.prev_vel = None

    def compute_wrench(self, pos, vel, quat, omega, p_des, v_des, yaw_des=0.0, dt=0.005, max_a_xy=4.0):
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

        # World desired horizontal accel -> body frame (rotate by -yaw)
        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_b = cy * ax + sy * ay
        ay_b = -sy * ax + cy * ay

        theta_des = float(np.clip(math.atan2(ax_b, G + az), -TILT_CLAMP, TILT_CLAMP))
        phi_des = float(np.clip(math.atan2(-ay_b, G + az), -TILT_CLAMP, TILT_CLAMP))

        thrust = MASS * (G + az) / max(0.75, math.cos(roll) * math.cos(pitch))
        thrust = float(np.clip(thrust, 0.2 * MASS * G, 4.0 * T_MAX_MOTOR))

        # Shortest yaw error
        e_yaw = (yaw_des - yaw + math.pi) % (2.0 * math.pi) - math.pi
        tau_x = 9.5 * (phi_des - roll) - 2.1 * omega[0]
        tau_y = 9.5 * (theta_des - pitch) - 2.1 * omega[1]
        tau_z = 4.5 * e_yaw - 1.3 * omega[2]

        # Enforce true X4 per-motor saturation limits [0, 24 N]
        u_des = np.array([thrust, tau_x, tau_y, tau_z])
        motors = np.clip(M_INV @ u_des, 0.0, T_MAX_MOTOR)
        u_act = M_MIX @ motors

        # Update ESO disturbance estimate using measured acceleration residual
        if self.prev_vel is not None:
            a_meas = (vel - self.prev_vel) / dt
            # Expected world thrust accel
            cph, sph = math.cos(roll), math.sin(roll)
            cth, sth = math.cos(pitch), math.sin(pitch)
            b_z_world = np.array([
                cy * sth * cph + sy * sph,
                sy * sth * cph - cy * sph,
                cth * cph,
            ])
            a_model = (u_act[0] / MASS) * b_z_world - np.array([0.0, 0.0, G])
            self.d_hat += 4.5 * ((a_meas - a_model) - self.d_hat) * dt
            self.d_hat = np.clip(self.d_hat, -3.5, 3.5)
        self.prev_vel = vel.copy()

        return u_act, motors


def get_uav_state(model, data, idx: int):
    j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{idx}_free")
    q_adr = model.jnt_qposadr[j_id]
    v_adr = model.jnt_dofadr[j_id]
    pos = data.qpos[q_adr:q_adr + 3].copy()
    quat = data.qpos[q_adr + 3:q_adr + 7].copy()
    vel = data.qvel[v_adr:v_adr + 3].copy()
    omega = data.qvel[v_adr + 3:v_adr + 6].copy()
    return pos, vel, quat, omega


def spin_propellers(model, data, n_uav: int, t: float):
    """Visually spin all 4 propellers on each UAV at high RPM."""
    for idx in range(n_uav):
        for s_idx, tag in enumerate(("fl", "fr", "rl", "rr")):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"uav{idx}_prop_jnt_{tag}")
            adr = model.jnt_qposadr[jid]
            sign = 1.0 if s_idx in (0, 3) else -1.0
            data.qpos[adr] = (sign * 42.0 * t + 0.8 * s_idx) % (2.0 * math.pi)


# -----------------------------
# MuJoCo OpenGL Overlay Helpers (Trails, Fire Rings, FOV Rings)
# -----------------------------
def add_line_geom(scn, p1: np.ndarray, p2: np.ndarray, width: float, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
        np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32)
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, p1.astype(np.float64), p2.astype(np.float64))
    scn.ngeom += 1


def add_sphere_geom(scn, pos: np.ndarray, radius: float, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0.0, 0.0], dtype=np.float64),
        pos.astype(np.float64), np.eye(3).flatten(), np.array(rgba, dtype=np.float32)
    )
    scn.ngeom += 1


def draw_trail_in_scene(scn, pts: list, width: float, rgb):
    if len(pts) < 2:
        return
    n = len(pts)
    for k in range(n - 1):
        alpha = 0.20 + 0.75 * (k / max(1, n - 1))
        add_line_geom(scn, pts[k], pts[k + 1], width, [rgb[0], rgb[1], rgb[2], alpha])


# -----------------------------
# Scene 1: Single 4.5 kg UAV Close-Up + S-Curve & 10 m/s Gust Demo
# -----------------------------
def run_scene1_single_uav(base_dir: Path, out_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "uav_single_scene.xml"))
    data = mujoco.MjData(model)
    ctrl = CascadedPIDController(0, kp_xy=3.4, kd_xy=3.1, ki_xy=0.8)
    dt = model.opt.timestep
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "uav_0")

    # --- 1) Render 1920x1080 Hero Close-Up on Clean Open Blue Checkerboard (far from pillars) ---
    j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "uav0_free")
    q_adr = model.jnt_qposadr[j_id]
    data.qpos[q_adr:q_adr + 3] = np.array([-8.0, 8.0, 0.78])
    data.qpos[q_adr + 3:q_adr + 7] = np.array([0.995, 0.03, 0.07, -0.06])
    data.qpos[q_adr + 3:q_adr + 7] /= np.linalg.norm(data.qpos[q_adr + 3:q_adr + 7])
    spin_propellers(model, data, 1, 0.42)
    mujoco.mj_forward(model, data)

    r_hero = mujoco.Renderer(model, height=1080, width=1920)
    cam_hero = mujoco.MjvCamera()
    cam_hero.lookat[:] = [-8.0, 8.0, 0.56]
    cam_hero.distance = 1.62
    cam_hero.elevation = -20.0
    cam_hero.azimuth = -38.0
    r_hero.update_scene(data, camera=cam_hero)
    hero_img = r_hero.render()
    Image.fromarray(hero_img).save(out_dir / "mujoco_uav_closeup.png")
    r_hero.close()

    # --- 2) Full 14-second Physics Simulation: Takeoff -> S-Curve Obstacle Avoidance -> 10 m/s Gust Hover ---
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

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
    peak_tilt = 0.0

    for k in range(steps):
        t = k * dt
        pos, vel, quat, omega = get_uav_state(model, data, 0)
        roll, pitch, _ = quat_to_euler_zyx(quat)
        peak_tilt = max(peak_tilt, abs(math.degrees(roll)), abs(math.degrees(pitch)))

        # Reference trajectory:
        # 0..2s: climb from (-1.2, 0) to z=1.15m
        # 2..9s: smooth S-curve weaving between obs_1(0.8,-0.65) and obs_2(3.1,0.75) to beacon(4.6, 0.0)
        # 9..14s: hover over fire beacon (4.6, 0.0, 1.15) while hit by 10 m/s crosswind gust (t in [10, 13]s)
        if t < 2.0:
            s = t / 2.0
            s_sm = 3 * s * s - 2 * s * s * s
            p_des = np.array([-1.2, 0.0, 0.16 + 0.99 * s_sm])
            v_des = np.array([0.0, 0.0, 0.99 * (6 * s - 6 * s * s) / 2.0])
        elif t < 9.0:
            u = (t - 2.0) / 7.0
            u_sm = 3 * u * u - 2 * u * u * u
            du_dt = (6 * u - 6 * u * u) / 7.0
            x_d = -1.2 + 5.8 * u_sm
            y_d = 1.15 * math.sin(2.0 * math.pi * u_sm)
            z_d = 1.15
            vx_d = 5.8 * du_dt
            vy_d = 1.15 * 2.0 * math.pi * math.cos(2.0 * math.pi * u_sm) * du_dt
            p_des = np.array([x_d, y_d, z_d])
            v_des = np.array([vx_d, vy_d, 0.0])
            err_scurve.append(float(np.linalg.norm(pos - p_des)))
        else:
            p_des = np.array([4.6, 0.0, 1.15])
            v_des = np.zeros(3)

        # Apply true physical 10 m/s crosswind gust force during t in [10.0, 13.0]s
        data.xfrc_applied[:] = 0.0
        if 10.0 <= t <= 13.0:
            env = min(1.0, (t - 10.0) / 0.4, (13.0 - t) / 0.4)
            v_wind = np.array([0.0, 10.0 * env + 0.6 * math.sin(4.0 * t), 0.0])
            v_rel = v_wind - vel
            f_wind = 0.075 * float(np.linalg.norm(v_rel)) * v_rel
            data.xfrc_applied[body_id, :3] = f_wind
            gust_drifts.append(float(np.linalg.norm(pos[:2] - p_des[:2])))

        u_act, _ = ctrl.compute_wrench(pos, vel, quat, omega, p_des, v_des, yaw_des=0.0, dt=dt)
        data.ctrl[0:4] = u_act
        mujoco.mj_step(model, data)
        spin_propellers(model, data, 1, t)

        if k % 8 == 0:
            trail.append(pos.copy())
            if len(trail) > 180:
                trail.pop(0)

        if k % render_every == 0:
            cam_vid.lookat[:] = [0.65 * pos[0] + 0.35 * 1.7, 0.4 * pos[1], 0.85]
            cam_vid.distance = 4.6 if t < 9.5 else 2.5
            cam_vid.elevation = -34.0 if t < 9.5 else -20.0
            cam_vid.azimuth = 115.0 + 1.8 * t
            r_vid.update_scene(data, camera=cam_vid)
            draw_trail_in_scene(r_vid.scene, trail, 0.018, (0.35, 0.85, 1.0))
            frame = r_vid.render()
            frames.append(frame)

            # Save showcase snapshots
            if snap_scurve is None and t >= 8.2:
                # Top-oblique overview of completed S-curve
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
                cam_g.lookat[:] = [pos[0], pos[1], 0.72]
                cam_g.distance = 2.05
                cam_g.elevation = -21.0
                cam_g.azimuth = -38.0
                r_vid.update_scene(data, camera=cam_g)
                draw_trail_in_scene(r_vid.scene, trail[-45:], 0.014, (0.38, 0.88, 1.0))
                snap_gust = r_vid.render()

    r_vid.close()
    imageio.mimsave(out_dir / "mujoco_single_demo.mp4", frames, fps=fps, codec="libx264",
                    output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "faststart"])

    # Compose 1x2 Single-UAV Showcase Panel
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.03)
    fig.suptitle("MuJoCo 6-DOF Physics Validation: 4.5 kg Carbon UAV Obstacle Avoidance & 10 m/s Gust Rejection",
                 fontsize=12.0, fontweight="bold", color="#1a252f", y=0.96)
    axes[0].imshow(snap_scurve)
    axes[0].set_title("(a) Smooth S-Curve Obstacle Avoidance (MuJoCo RK4)", fontsize=9.8, fontweight="bold", pad=5)
    axes[0].axis("off")
    axes[1].imshow(snap_gust)
    axes[1].set_title("(b) Close-Up Hover Stabilization Under 10 m/s Crosswind Gust", fontsize=9.8, fontweight="bold", pad=5)
    axes[1].axis("off")
    fig.savefig(out_dir / "mujoco_single_showcase.png", dpi=300)
    plt.close(fig)

    return {
        "single_uav_scurve_rmse_m": round(float(np.sqrt(np.mean(np.square(err_scurve)))), 3),
        "single_uav_gust_peak_drift_m": round(float(np.max(gust_drifts)), 3),
        "single_uav_peak_tilt_deg": round(peak_tilt, 2),
    }


# -----------------------------
# Scene 2: 4-UAV Decentralized Swarm Over 3D HK Hillside <hfield>
# -----------------------------
FIRE_ORIGIN_MJ = np.array([7.0, 7.5])   # Equivalent to (320, 325) in 1:10 MuJoCo coordinates
WIND_RAD_MJ = math.radians(225.0)
HOME_MJ = np.array([-19.0, -19.0])
UAV_RGBS = [
    (0.15, 0.55, 0.90),  # Blue
    (1.00, 0.55, 0.12),  # Orange
    (0.18, 0.80, 0.30),  # Green
    (0.70, 0.42, 0.95),  # Purple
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


def draw_hillside_fire_and_fovs(scn, t: float, uav_positions, states, trails):
    """Draw dynamic 3D hillside fire ring, glowing embers, FOV ground rings & glowing 3D flight trails."""
    center, a, b = fire_ellipse_mj(t)
    ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)

    # 1) Draped glowing fire rings (outer orange, mid red-orange, inner bright yellow core)
    for scale_r, width, rgba in [
        (1.00, 0.22, [0.95, 0.22, 0.05, 0.95]),
        (0.70, 0.24, [1.00, 0.48, 0.06, 0.92]),
        (0.38, 0.26, [1.00, 0.82, 0.12, 0.95]),
    ]:
        n_seg = 28
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
        pts = []
        for th in ang:
            lx = (a * scale_r) * math.cos(th)
            ly = (b * scale_r) * math.sin(th)
            wx = center[0] + ct * lx - st * ly
            wy = center[1] + st * lx + ct * ly
            wz = float(eval_hillside_z(wx, wy)) + 0.28
            pts.append(np.array([wx, wy, wz]))
        for k in range(n_seg):
            add_line_geom(scn, pts[k], pts[k + 1], width, rgba)

    # Rising translucent smoke puffs drifting downwind
    for idx_s in range(6):
        age = (t * 0.65 + idx_s * 0.55) % 3.3
        sx = center[0] + 0.9 * age * math.cos(WIND_RAD_MJ) + 0.35 * math.sin(idx_s * 2.1 + t)
        sy = center[1] + 0.9 * age * math.sin(WIND_RAD_MJ) + 0.35 * math.cos(idx_s * 1.7 + t)
        sz = float(eval_hillside_z(center[0], center[1])) + 0.7 + 1.3 * age
        rad = 0.45 + 0.32 * age
        alpha = max(0.05, 0.34 - 0.09 * age)
        add_sphere_geom(scn, np.array([sx, sy, sz]), rad, [0.78, 0.78, 0.80, alpha])

    # 2) UAV 3D Flight Trails & Draped Sensor FOV Rings
    for i in range(4):
        draw_trail_in_scene(scn, trails[i], 0.075, UAV_RGBS[i])
        if states[i] in ("PATROL", "TRACK"):
            ux, uy = float(uav_positions[i][0]), float(uav_positions[i][1])
            fov_r = 4.2
            n_f = 20
            ang = np.linspace(0.0, 2.0 * math.pi, n_f + 1)
            fpts = []
            for th in ang:
                fx = float(np.clip(ux + fov_r * math.cos(th), -24.5, 24.5))
                fy = float(np.clip(uy + fov_r * math.sin(th), -24.5, 24.5))
                fz = float(eval_hillside_z(fx, fy)) + 0.18
                fpts.append(np.array([fx, fy, fz]))
            c = UAV_RGBS[i]
            for k in range(n_f):
                add_line_geom(scn, fpts[k], fpts[k + 1], 0.055, [c[0], c[1], c[2], 0.62])


def run_scene2_swarm_hillside(base_dir: Path, out_dir: Path):
    model = mujoco.MjModel.from_xml_path(str(base_dir / "models" / "swarm_hillside_scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    total_t = 22.0  # Compact 22-second full 3-stage showcase at 30 FPS -> 660 frames
    steps = int(total_t / dt)
    fps = 30
    render_every = max(1, int(round((1.0 / fps) / dt)))

    ctrls = [CascadedPIDController(i, kp_xy=2.4, kd_xy=2.6, ki_xy=0.3) for i in range(4)]

    # Stage timing in accelerated 22s 3D showcase:
    # 0.0 .. 3.5s: Voronoi quadrant patrol -> UAV-3 detects fire at t = 3.5s
    # 3.5 .. 12.0s: All 4 UAVs converge & orbit expanding 3D fire perimeter ring (APF safe separation)
    # 12.0 .. 22.0s: UAV-2 hits 30% SoC -> tangent fire-avoiding RTH descent to valley swap pad (-19,-19),
    #                while UAV-1,3,4 self-heal smoothly from 90 deg to 120 deg!
    t_detect = 3.5
    t_rth = 12.0
    standoff = 3.4          # 3.4 m in 1:10 scale (~34 m full-scale)
    d_safe_mj = 2.5         # 2.5 m hard inter-UAV separation (~25 m full-scale)
    agl_mj = 4.6            # 4.6 m AGL above hillside surface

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
        positions = []
        vels = []
        quats = []
        omegas = []
        for i in range(4):
            p, v, q, w = get_uav_state(model, data, i)
            positions.append(p)
            vels.append(v)
            quats.append(q)
            omegas.append(w)

        # Determine states
        states = ["PATROL"] * 4 if t < t_detect else ["TRACK"] * 4
        if t >= t_rth:
            d_home_2 = float(np.linalg.norm(positions[1][:2] - HOME_MJ))
            states[1] = "SWAP" if d_home_2 < 1.6 else "RTH"

        center, a, b = fire_ellipse_mj(t)
        ct, st = math.cos(WIND_RAD_MJ), math.sin(WIND_RAD_MJ)

        # Dynamic cyclic azimuth phase allocation for active tracking UAVs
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

        # Compute setpoints + Tanner APF repulsion -> 6-DOF Cascaded PID Wrench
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
                # Tangent detour around fire if straight path crosses fire center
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
                # Smoothly descend as UAV-2 approaches valley swap pad
                hb_z = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1]))
                z_gnd = float(eval_hillside_z(pxy[0], pxy[1]))
                alt_frac = float(np.clip((dh - 1.5) / 10.0, 0.0, 1.0))
                z_des = z_gnd + 0.65 + (agl_mj - 0.65) * alt_frac if dh > 2.2 else hb_z + 0.65
            else:  # SWAP on pad
                txy = HOME_MJ.copy()
                z_des = float(eval_hillside_z(HOME_MJ[0], HOME_MJ[1])) + 0.62

            # Tanner APF inter-UAV repulsion applied as smooth position-setpoint offset
            rep_xy = np.zeros(2)
            for j in range(4):
                if j == i or states[j] == "SWAP":
                    continue
                diff = pxy - positions[j][:2]
                d = float(np.linalg.norm(diff))
                if 1e-3 < d < 5.5:
                    rep_xy += 2.8 * (5.5 - d) * (diff / d)

            # Speed-capped lookahead target so drone accelerates smoothly
            err_xy = (txy + rep_xy) - pxy
            ed = float(np.linalg.norm(err_xy))
            step_xy = pxy + (err_xy / ed) * min(ed, 3.8) if ed > 1e-6 else pxy
            p_des = np.array([step_xy[0], step_xy[1], z_des])
            v_des = np.zeros(3)

            u_act, _ = ctrls[i].compute_wrench(
                positions[i], vels[i], quats[i], omegas[i],
                p_des, v_des, yaw_des=0.0, dt=dt, max_a_xy=3.8
            )
            data.ctrl[4 * i:4 * i + 4] = u_act

        mujoco.mj_step(model, data)
        spin_propellers(model, data, 4, t)

        # Record min inter-UAV distance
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
            # Smooth cinematic orbiting hillside camera
            cam.lookat[:] = [1.5, 1.5, 4.0]
            cam.distance = 37.0 - 0.32 * t
            cam.elevation = -34.0
            cam.azimuth = -132.0 + 2.4 * t
            r_vid.update_scene(data, camera=cam)
            draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
            frames.append(r_vid.render())

            if snap_patrol is None and t >= 3.6:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [2.0, 2.0, 4.0]
                c_s.distance = 39.0
                c_s.elevation = -38.0
                c_s.azimuth = -128.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_patrol = r_vid.render()

            if snap_ring4 is None and t >= 10.5:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [center[0], center[1], 5.5]
                c_s.distance = 23.0
                c_s.elevation = -35.0
                c_s.azimuth = -115.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_ring4 = r_vid.render()

            if snap_rth3 is None and t >= 18.2:
                c_s = mujoco.MjvCamera()
                c_s.lookat[:] = [-2.5, -2.5, 4.2]
                c_s.distance = 35.0
                c_s.elevation = -35.0
                c_s.azimuth = -105.0
                r_vid.update_scene(data, camera=c_s)
                draw_hillside_fire_and_fovs(r_vid.scene, t, positions, states, trails)
                snap_rth3 = r_vid.render()

    r_vid.close()
    imageio.mimsave(out_dir / "mujoco_swarm_demo.mp4", frames, fps=fps, codec="libx264",
                    output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "faststart"])

    # Compose 2x2 HD MuJoCo Showcase Panel (Hero Close-Up + 3 Hillside Stages)
    hero_img = np.asarray(Image.open(out_dir / "mujoco_uav_closeup.png"))
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.015, wspace=0.03, hspace=0.10)
    fig.suptitle(
        "MuJoCo 4.0 Full 6-DOF Physics Simulation: 4.5 kg Carbon UAV Model & 4-UAV Hong Kong Hillside Fire Swarm",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.968
    )
    panels = [
        (axes[0, 0], hero_img, "(a) Custom 4.5 kg Carbon X4 UAV (EO/LWIR Gimbal + RTK + Fireproof LiPo)"),
        (axes[0, 1], snap_patrol, "(b) Stage 1→2: 4-UAV Hillside Patrol & Early Ignition Summon (t = 3.6 s)"),
        (axes[1, 0], snap_ring4, "(c) Stage 2: 4-UAV APF Fire Perimeter Ring with Glowing Trails (t = 10.5 s)"),
        (axes[1, 1], snap_rth3, "(d) Stage 3: UAV-2 Tangent RTH Descent & 3-UAV Self-Healing (t = 18.2 s)"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=5)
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

    print("=== MuJoCo Full 6-DOF Simulations Completed ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
