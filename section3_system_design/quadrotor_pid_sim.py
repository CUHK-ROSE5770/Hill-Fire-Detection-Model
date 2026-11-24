#!/usr/bin/env python3
"""
Upgrade 2: Single-UAV 6-DOF Cascaded PID Ridge-Gust Rejection Simulation
+ Self-Created Cascaded PID Control Block Diagram (ROSE5770 Lecture 3 / Section 3.4).

Simulates a 4.5 kg weather-resistant quadrotor hovering at 70 m AGL under a sudden
10 m/s Hong Kong mountain ridge crosswind gust (t in [5, 11] s), comparing:
  - Standard Cascaded PID (no disturbance feedforward / no anti-windup)
  - Proposed Cascaded PID + Disturbance Observer Feedforward (ESO) + ±15 deg Tilt Clamp & Anti-Windup

Outputs:
  - outputs/pid_control_metrics.json
  - outputs/figure_s2_cascaded_pid_control.png (300 DPI: Top = Block Diagram, Bottom = 3 Dynamics Plots)
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np


# 4.5 kg Quadrotor Physical Parameters (consistent with Report Table 2)
MASS = 4.5                  # kg
G = 9.81                    # m/s^2
L_ARM = 0.325               # m (650 mm wheelbase -> arm length 0.325 m)
IX, IY, IZ = 0.042, 0.042, 0.075  # kg*m^2
C_DRAG = 0.075              # Realistic aerodynamic drag 0.5*rho*Cd*A for 650mm quadrotor (N/(m/s)^2)
T_MAX_MOTOR = 24.0          # Max thrust per rotor (N) -> Total 96 N (T/W > 2.1)
C_YAW = 0.02                # Rotor drag-to-thrust torque ratio (m)
TILT_LIMIT_RAD = math.radians(15.0)


def wind_gust_profile(t: float) -> np.ndarray:
    """Sudden 10 m/s ridge crosswind gust along +X with mild turbulence & vertical updraft."""
    if 5.0 <= t <= 11.0:
        # Smooth 0.6s ramp up/down
        ramp_up = min(1.0, (t - 5.0) / 0.6)
        ramp_dn = min(1.0, (11.0 - t) / 0.6)
        env = min(ramp_up, ramp_dn)
        wx = 10.0 * env + 0.8 * env * math.sin(3.5 * t)
        wy = 2.0 * env * math.cos(2.2 * t)
        wz = 1.8 * env * math.sin(1.8 * t)  # Mild ridge updraft
        return np.array([wx, wy, wz])
    return np.array([0.8, 0.2, 0.0])  # Ambient breeze


def simulate_6dof(proposed: bool = True):
    dt = 0.005
    t_end = 18.0
    steps = int(t_end / dt)

    # State: pos (3), vel (3), att [phi, theta, psi], omega [p, q, r]
    pos = np.array([0.0, 0.0, 70.0])
    vel = np.zeros(3)
    att = np.zeros(3)
    omega = np.zeros(3)

    p_des = np.array([0.0, 0.0, 70.0])
    int_pos = np.zeros(3)
    int_att = np.zeros(3)

    # Simple first-order disturbance observer (ESO) estimate of external acceleration
    d_hat = np.zeros(3)

    # X4 motor mixing inverse (F, tau_x, tau_y, tau_z) -> [T1, T2, T3, T4]
    a_arm = L_ARM / math.sqrt(2.0)
    M_mix = np.array([
        [1.0, 1.0, 1.0, 1.0],
        [-a_arm, a_arm, a_arm, -a_arm],
        [a_arm, a_arm, -a_arm, -a_arm],
        [C_YAW, -C_YAW, C_YAW, -C_YAW],
    ])
    M_inv = np.linalg.inv(M_mix)

    t_arr = np.zeros(steps)
    pos_hist = np.zeros((steps, 3))
    att_deg_hist = np.zeros((steps, 3))
    motor_hist = np.zeros((steps, 4))

    for k in range(steps):
        t = k * dt
        t_arr[k] = t
        pos_hist[k] = pos
        att_deg_hist[k] = np.degrees(att)

        # True aerodynamic wind force F_wind = c_drag * ||v_rel|| * v_rel
        v_wind = wind_gust_profile(t)
        v_rel = v_wind - vel
        f_wind = C_DRAG * float(np.linalg.norm(v_rel)) * v_rel
        a_ext_true = f_wind / MASS

        # --- Outer Loop: Position/Velocity Cascaded PID ---
        e_pos = p_des - pos
        e_vel = -vel

        if proposed:
            # Anti-windup clamped integrator + ESO disturbance feedforward
            int_pos = np.clip(int_pos + e_pos * dt, -1.8, 1.8)
            kp_xy, ki_xy, kd_xy = 2.6, 1.1, 2.8
            kp_z, ki_z, kd_z = 4.0, 1.4, 3.2
            a_cmd = np.array([
                kp_xy * e_pos[0] + ki_xy * int_pos[0] + kd_xy * e_vel[0] - d_hat[0],
                kp_xy * e_pos[1] + ki_xy * int_pos[1] + kd_xy * e_vel[1] - d_hat[1],
                kp_z * e_pos[2] + ki_z * int_pos[2] + kd_z * e_vel[2] - d_hat[2],
            ])
        else:
            # Standard PID (no ESO feedforward, looser integrator)
            int_pos = np.clip(int_pos + e_pos * dt, -6.0, 6.0)
            kp_xy, ki_xy, kd_xy = 1.6, 0.35, 1.8
            kp_z, ki_z, kd_z = 3.0, 0.6, 2.4
            a_cmd = np.array([
                kp_xy * e_pos[0] + ki_xy * int_pos[0] + kd_xy * e_vel[0],
                kp_xy * e_pos[1] + ki_xy * int_pos[1] + kd_xy * e_vel[1],
                kp_z * e_pos[2] + ki_z * int_pos[2] + kd_z * e_vel[2],
            ])

        # Desired thrust & tilt angles (near-hover inversion, yaw = 0)
        thrust_cmd = MASS * (G + a_cmd[2]) / max(0.7, math.cos(att[0]) * math.cos(att[1]))
        thrust_cmd = float(np.clip(thrust_cmd, 0.2 * MASS * G, 4.0 * T_MAX_MOTOR))

        theta_des = math.atan2(a_cmd[0], G + a_cmd[2])
        phi_des = math.atan2(-a_cmd[1], G + a_cmd[2])
        psi_des = 0.0

        if proposed:
            # Hard ±15 deg attitude safety clamping (Report Section 3.4)
            phi_des = float(np.clip(phi_des, -TILT_LIMIT_RAD, TILT_LIMIT_RAD))
            theta_des = float(np.clip(theta_des, -TILT_LIMIT_RAD, TILT_LIMIT_RAD))
        else:
            phi_des = float(np.clip(phi_des, -math.radians(32.0), math.radians(32.0)))
            theta_des = float(np.clip(theta_des, -math.radians(32.0), math.radians(32.0)))

        # --- Inner Loop: Attitude & Angular Rate PID ---
        e_att = np.array([phi_des - att[0], theta_des - att[1], psi_des - att[2]])
        int_att = np.clip(int_att + e_att * dt, -0.15, 0.15)
        tau_cmd = np.array([
            8.5 * e_att[0] + 0.8 * int_att[0] - 1.9 * omega[0],
            8.5 * e_att[1] + 0.8 * int_att[1] - 1.9 * omega[1],
            4.0 * e_att[2] + 0.3 * int_att[2] - 1.2 * omega[2],
        ])

        # Motor mixing + actuator thrust clamping
        u_vec = np.array([thrust_cmd, tau_cmd[0], tau_cmd[1], tau_cmd[2]])
        motors = np.clip(M_inv @ u_vec, 0.0, T_MAX_MOTOR)
        motor_hist[k] = motors
        u_actual = M_mix @ motors
        T_act, tx, ty, tz = u_actual

        # --- 6-DOF Nonlinear Rigid-Body Dynamics ---
        phi, theta, psi = att
        cph, sph = math.cos(phi), math.sin(phi)
        cth, sth = math.cos(theta), math.sin(theta)
        # Body Z-axis thrust in navigation frame (ZYX Euler, psi ~ 0)
        a_thrust = (T_act / MASS) * np.array([sth * cph, -sph, cth * cph])
        acc_nav = a_thrust - np.array([0.0, 0.0, G]) + a_ext_true

        # Update Disturbance Observer (ESO bandwidth = 4.5 rad/s) using IMU acceleration residual
        a_model = a_thrust - np.array([0.0, 0.0, G])
        d_meas = acc_nav - a_model
        d_hat += 4.5 * (d_meas - d_hat) * dt

        # Rotational dynamics
        p_r, q_r, r_r = omega
        omega_dot = np.array([
            (tx + (IY - IZ) * q_r * r_r) / IX,
            (ty + (IZ - IX) * p_r * r_r) / IY,
            (tz + (IX - IY) * p_r * q_r) / IZ,
        ])

        vel = vel + acc_nav * dt
        pos = pos + vel * dt
        omega = omega + omega_dot * dt
        att = att + omega * dt

    gust_mask = (t_arr >= 5.0) & (t_arr <= 11.0)
    steady_gust = (t_arr >= 7.5) & (t_arr <= 10.8)
    lat_err = np.linalg.norm(pos_hist[:, :2], axis=1)
    alt_err = np.abs(pos_hist[:, 2] - 70.0)

    return {
        "t": t_arr,
        "pos": pos_hist,
        "att_deg": att_deg_hist,
        "motors": motor_hist,
        "lat_err": lat_err,
        "peak_lat_err_m": round(float(np.max(lat_err[gust_mask])), 3),
        "steady_gust_err_m": round(float(np.mean(lat_err[steady_gust])), 3),
        "peak_alt_err_m": round(float(np.max(alt_err[gust_mask])), 3),
        "peak_tilt_deg": round(float(np.max(np.abs(att_deg_hist[:, :2]))), 2),
        "max_motor_pct": round(100.0 * float(np.max(motor_hist)) / T_MAX_MOTOR, 1),
    }


def draw_pid_block_diagram(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=7.8, bold=True):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                           facecolor=fc, edgecolor=ec, lw=1.4, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color="#1a252f", linespacing=1.25, zorder=4)

    def arrow(p1, p2, label="", ly=0.06, color="#2c3e50", fs=7.2):
        arr = FancyArrowPatch(p1, p2, arrowstyle="-|>,head_length=5,head_width=3",
                              color=color, lw=1.4, zorder=5)
        ax.add_patch(arr)
        if label:
            ax.text(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]) + ly, label,
                    ha="center", va="center", fontsize=fs, fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.9), zorder=6)

    def sum_node(cx, cy, r=0.022):
        c = Circle((cx, cy), r, facecolor="white", edgecolor="#2c3e50", lw=1.4, zorder=4)
        ax.add_patch(c)
        ax.text(cx - 0.008, cy + 0.005, "+", fontsize=8, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(cx + 0.006, cy - 0.009, "−", fontsize=8, fontweight="bold", ha="center", va="center", zorder=5)

    ax.text(0.5, 0.95, "(a) Two-Stage Cascaded PID + Disturbance Observer (ESO) Control Architecture (PX4)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1a252f")

    # Forward path nodes
    sum_node(0.11, 0.62)
    ax.text(0.035, 0.62, "Ref Traj\n(p_d, v_d)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1b4f72")
    arrow((0.068, 0.62), (0.088, 0.62))

    box(0.16, 0.48, 0.145, 0.28, "Outer Loop:\nPosition/Vel PID\n+ Anti-Windup\n− ESO d_hat", "#ebf5fb", "#2471a3")
    arrow((0.132, 0.62), (0.16, 0.62), "e_p")

    box(0.34, 0.50, 0.115, 0.24, "Accel→Attitude\n& ±15° Tilt\nClamping", "#fef9e7", "#b7950b", fs=7.4)
    arrow((0.305, 0.62), (0.34, 0.62), "a_cmd")

    sum_node(0.495, 0.62)
    arrow((0.455, 0.62), (0.473, 0.62), "φ_d,θ_d")

    box(0.54, 0.48, 0.135, 0.28, "Inner Loop:\nAttitude & Rate\nPID Controller", "#f5eef8", "#8e44ad")
    arrow((0.517, 0.62), (0.54, 0.62), "e_att")

    box(0.71, 0.50, 0.10, 0.24, "X4 Motor\nMixing &\nSaturation", "#fef5e7", "#d35400", fs=7.4)
    arrow((0.675, 0.62), (0.71, 0.62), "T, τ")

    box(0.845, 0.48, 0.135, 0.28, "6-DOF UAV\nRigid-Body\nDynamics\n(4.5 kg)", "#eafaf1", "#229954")
    arrow((0.81, 0.62), (0.845, 0.62), "T₁..T₄")

    # Wind gust injection arrow from top
    arrow((0.912, 0.87), (0.912, 0.76), "10 m/s Gust", ly=0.01, color="#c0392b", fs=7.2)

    # ESO block below outer loop
    box(0.35, 0.13, 0.19, 0.20, "Disturbance Observer\n(ESO Feedforward d_hat)", "#fdedec", "#c0392b", fs=7.4)
    # Feedback lines
    ax.plot([0.912, 0.912, 0.11, 0.11], [0.48, 0.05, 0.05, 0.598], color="#2c3e50", lw=1.3, zorder=2)
    arrow((0.11, 0.15), (0.11, 0.598), "EKF (p, v)", ly=-0.12, color="#2c3e50", fs=7.2)

    # Inner attitude feedback
    ax.plot([0.88, 0.88, 0.495, 0.495], [0.48, 0.39, 0.39, 0.598], color="#8e44ad", lw=1.2, ls="--", zorder=2)
    arrow((0.495, 0.42), (0.495, 0.598), "", color="#8e44ad")
    ax.text(0.69, 0.355, "IMU Attitude (φ, θ, ψ) & Body Rate ω", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="#8e44ad")

    # ESO connections
    ax.plot([0.76, 0.76, 0.54], [0.50, 0.23, 0.23], color="#c0392b", lw=1.2, ls=":", zorder=2)
    arrow((0.58, 0.23), (0.54, 0.23), "", color="#c0392b")
    ax.plot([0.35, 0.232, 0.232], [0.23, 0.23, 0.48], color="#c0392b", lw=1.2, zorder=2)
    arrow((0.232, 0.42), (0.232, 0.48), "", color="#c0392b")


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    std = simulate_6dof(proposed=False)
    prop = simulate_6dof(proposed=True)

    metrics = {
        "uav_mass_kg": MASS,
        "gust_speed_ms": 10.0,
        "tilt_clamp_deg": 15.0,
        "standard_pid": {
            "peak_lateral_drift_m": std["peak_lat_err_m"],
            "steady_gust_error_m": std["steady_gust_err_m"],
            "peak_altitude_error_m": std["peak_alt_err_m"],
            "peak_tilt_deg": std["peak_tilt_deg"],
            "max_motor_utilization_pct": std["max_motor_pct"],
        },
        "proposed_pid_eso": {
            "peak_lateral_drift_m": prop["peak_lat_err_m"],
            "steady_gust_error_m": prop["steady_gust_err_m"],
            "peak_altitude_error_m": prop["peak_alt_err_m"],
            "peak_tilt_deg": prop["peak_tilt_deg"],
            "max_motor_utilization_pct": prop["max_motor_pct"],
        },
        "peak_drift_reduction_pct": round(
            100.0 * (std["peak_lat_err_m"] - prop["peak_lat_err_m"]) / std["peak_lat_err_m"], 1
        ),
    }

    with open(out_dir / "pid_control_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # --- Plot Figure S2: Top Block Diagram + Bottom 3 Dynamics Subplots ---
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(13.6, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.26,
                          left=0.055, right=0.98, top=0.93, bottom=0.08)

    fig.suptitle(
        "Single-UAV 6-DOF Cascaded PID Controller Architecture & 10 m/s Ridge Wind-Gust Rejection Verification",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.975
    )

    ax_top = fig.add_subplot(gs[0, :])
    draw_pid_block_diagram(ax_top)

    t = prop["t"]
    # (b) Lateral Position Error under 10 m/s Gust
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.axvspan(5.0, 11.0, color="#f9e79f", alpha=0.45, label="10 m/s Ridge Gust")
    ax1.plot(t, std["lat_err"], color="#7f8c8d", ls="--", lw=1.7, label=f"Standard PID (Peak {std['peak_lat_err_m']:.2f} m)")
    ax1.plot(t, prop["lat_err"], color="#1f77b4", lw=2.1, label=f"Proposed PID+ESO (Peak {prop['peak_lat_err_m']:.2f} m)")
    ax1.set_xlim(0, 18)
    ax1.set_xlabel("Time (s)", fontsize=8.8)
    ax1.set_ylabel("Horizontal Hover Drift (m)", fontsize=8.8)
    ax1.set_title("(b) Position Rejection under 10 m/s Gust", fontsize=9.6, fontweight="bold", pad=6)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax1.tick_params(labelsize=8)

    # (c) Pitch Attitude Response & ±15 deg Safety Clamping
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.axvspan(5.0, 11.0, color="#f9e79f", alpha=0.45)
    ax2.plot(t, std["att_deg"][:, 1], color="#7f8c8d", ls="--", lw=1.6, label="Standard PID Pitch θ")
    ax2.plot(t, prop["att_deg"][:, 1], color="#8e44ad", lw=2.0, label="Proposed PID+ESO Pitch θ")
    ax2.axhline(15.0, color="#c0392b", ls=":", lw=1.3, label="Safety Clamp (±15°)")
    ax2.axhline(-15.0, color="#c0392b", ls=":", lw=1.3)
    ax2.set_xlim(0, 18)
    ax2.set_ylim(-18, 18)
    ax2.set_xlabel("Time (s)", fontsize=8.8)
    ax2.set_ylabel("Pitch Angle θ (deg)", fontsize=8.8)
    ax2.set_title("(c) Attitude Stabilization & ±15° Clamping", fontsize=9.6, fontweight="bold", pad=6)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.2, framealpha=0.92)
    ax2.tick_params(labelsize=8)

    # (d) Rotor Thrust Allocation & Saturation Check
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.axvspan(5.0, 11.0, color="#f9e79f", alpha=0.45)
    colors_m = ["#1f77b4", "#e67e22", "#2ca02c", "#9467bd"]
    for idx in range(4):
        ax3.plot(t, prop["motors"][:, idx], color=colors_m[idx], lw=1.5, alpha=0.9, label=f"Motor {idx+1}")
    ax3.axhline(T_MAX_MOTOR, color="#c0392b", ls="--", lw=1.3, label=f"Saturation ({T_MAX_MOTOR:.0f} N)")
    ax3.set_xlim(0, 18)
    ax3.set_ylim(0, T_MAX_MOTOR + 3.0)
    ax3.set_xlabel("Time (s)", fontsize=8.8)
    ax3.set_ylabel("Per-Motor Thrust (N)", fontsize=8.8)
    ax3.set_title(f"(d) X4 Motor Thrust (Peak {prop['max_motor_pct']:.1f}% Cap)", fontsize=9.6, fontweight="bold", pad=6)
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=7.0, ncol=2, framealpha=0.92)
    ax3.tick_params(labelsize=8)

    out_fig = out_dir / "figure_s2_cascaded_pid_control.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)

    print("=== 6-DOF Cascaded PID Simulation Completed ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
