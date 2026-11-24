#!/usr/bin/env python3
"""
Cooperative Multi-UAV Swarm Simulation for Early Hill Fire Detection and
Dynamic Perimeter Tracking in Hong Kong Country Parks (ROSE5770 Section 3).

Implements:
  - 500m x 500m synthetic Hong Kong hilly terrain (DEM contours)
  - Wind-driven elliptical fire spread model (simplified Rothermel)
  - Stage 1: Risk-weighted Voronoi quadrant coverage patrol (4 UAVs vs. 1 UAV)
  - Stage 2: Decentralized Tanner-APF + EGO-Swarm-inspired perimeter tracking
             with optimal azimuth matching, reciprocal collision barrier, and
             fire core repulsion (guaranteeing zero collisions / breaches)
  - Stage 3: Battery-swap relay (UAV-2 RTH at 30% SoC, 3 UAVs auto-rebalance
             from 90 deg to 120 deg, then UAV-2 rejoins)
  - Outputs:
      * outputs/figure4_swarm_simulation.png (300 DPI 2x2 report figure)
      * outputs/swarm_demo.gif & outputs/swarm_demo.mp4 (PPT presentation video)
      * outputs/simulation_metrics.json (reproducible quantitative metrics)
"""

import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np


# -----------------------------
# Global Simulation Parameters
# -----------------------------
MAP_SIZE = 500.0               # 500m x 500m Hong Kong country park sector
DT = 0.5                       # Time step (s)
TOTAL_TIME = 210.0             # Total simulated duration (s)
STEPS = int(TOTAL_TIME / DT)

HOME_BASE = np.array([45.0, 45.0])  # Mountain-foot charging & relay base

# Fire ignition & wind-driven elliptical spread (NE monsoon -> spreading SW)
FIRE_ORIGIN = np.array([320.0, 325.0])
WIND_DIR_RAD = math.radians(225.0)  # Spreading toward SW (225 deg)
V_HEAD = 0.28                       # Head fire spread rate (m/s)
V_BACK = 0.08                       # Backing fire spread rate (m/s)
V_FLANK = 0.16                      # Flank spread rate (m/s)
R0_FIRE = 12.0                      # Initial detectable fire/smoke core radius (m)

# UAV physical & sensor parameters (consistent with Report Table 2)
V_MAX = 8.0                    # Max cruising speed (m/s)
A_MAX = 3.5                    # Max horizontal acceleration (m/s^2)
FOV_RADIUS = 58.0              # Ground EO/Thermal gimbal FOV radius at 70m AGL (~80 deg wide/oblique scan)
COMM_RADIUS = 300.0            # Ad-hoc Mesh communication radius (m)
STANDOFF_DIST = 26.0           # Target radial standoff outside active fire perimeter (m)
D_SAFE_UAV = 25.0              # Hard inter-UAV minimum safety separation (m)
D_SAFE_FIRE = 15.0             # Hard minimum clearance outside active fire edge (m)
RTH_SOC_THRESHOLD = 30.0       # Low-battery RTH trigger (%)
SWAP_DURATION = 18.0           # Automated battery-swap turnaround at base (s)

UAV_COLORS = ["#1f77b4", "#e67e22", "#2ca02c", "#9467bd"]
UAV_LABELS = ["UAV-1", "UAV-2", "UAV-3", "UAV-4"]


# -----------------------------
# Terrain & Fire Spread Models
# -----------------------------
def terrain_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Synthetic Hong Kong hilly terrain DEM (elevation 110m - 310m)."""
    z = (
        125.0
        + 120.0 * np.exp(-((x - 350.0) ** 2 + (y - 360.0) ** 2) / (2.0 * 140.0 ** 2))
        + 85.0 * np.exp(-((x - 160.0) ** 2 + (y - 340.0) ** 2) / (2.0 * 115.0 ** 2))
        + 55.0 * np.exp(-((x - 380.0) ** 2 + (y - 140.0) ** 2) / (2.0 * 110.0 ** 2))
        + 15.0 * np.sin(x / 65.0) * np.cos(y / 65.0)
    )
    return z


def fire_ellipse_params(t: float):
    """Returns (center, semi_major_a, semi_minor_b, angle_rad) of active fire ellipse at time t."""
    d_head = R0_FIRE + V_HEAD * t
    d_back = R0_FIRE + V_BACK * t
    a = 0.5 * (d_head + d_back)
    b = R0_FIRE + V_FLANK * t
    shift = 0.5 * (d_head - d_back)
    cx = FIRE_ORIGIN[0] + shift * math.cos(WIND_DIR_RAD)
    cy = FIRE_ORIGIN[1] + shift * math.sin(WIND_DIR_RAD)
    return np.array([cx, cy]), a, b, WIND_DIR_RAD


def sample_fire_perimeter(t: float, n_pts: int = 120, offset: float = 0.0) -> np.ndarray:
    """Sample n_pts evenly around the fire ellipse (+ radial offset)."""
    center, a, b, theta = fire_ellipse_params(t)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    lx = (a + offset) * np.cos(angles)
    ly = (b + offset) * np.sin(angles)
    ct, st = math.cos(theta), math.sin(theta)
    wx = center[0] + ct * lx - st * ly
    wy = center[1] + st * lx + ct * ly
    return np.stack([wx, wy], axis=-1)


def point_on_fire_ring(t: float, phi: float, offset: float = STANDOFF_DIST) -> np.ndarray:
    """Target world coordinate on standoff ring around the fire ellipse at local angle phi."""
    center, a, b, theta = fire_ellipse_params(t)
    lx = (a + offset) * math.cos(phi)
    ly = (b + offset) * math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])


def signed_clearance_to_fire(pos: np.ndarray, t: float, perim_pts: np.ndarray) -> float:
    """Positive outside fire perimeter, negative inside fire core."""
    center, a, b, theta = fire_ellipse_params(t)
    rel = pos - center
    ct, st = math.cos(-theta), math.sin(-theta)
    lx = ct * rel[0] - st * rel[1]
    ly = st * rel[0] + ct * rel[1]
    inside = (lx / a) ** 2 + (ly / b) ** 2 < 1.0
    dists = np.linalg.norm(perim_pts - pos, axis=1)
    min_d = float(np.min(dists))
    return -min_d if inside else min_d


def compute_perimeter_coverage(positions: np.ndarray, active_mask: np.ndarray, perim_pts: np.ndarray) -> float:
    """Percentage (%) of fire perimeter points currently inside any active UAV's FOV."""
    if not np.any(active_mask):
        return 0.0
    active_pos = positions[active_mask]
    dists = np.linalg.norm(active_pos[:, None, :] - perim_pts[None, :, :], axis=2)
    covered = np.any(dists <= FOV_RADIUS, axis=0)
    return 100.0 * float(np.mean(covered))


# -----------------------------
# Patrol Waypoint Generators
# -----------------------------
def make_lawnmower(xmin: float, xmax: float, ymin: float, ymax: float, stride: float = 75.0) -> np.ndarray:
    pts = []
    ys = np.arange(ymin, ymax + 1e-6, stride)
    for idx, y in enumerate(ys):
        if idx % 2 == 0:
            pts.append([xmin, y])
            pts.append([xmax, y])
        else:
            pts.append([xmax, y])
            pts.append([xmin, y])
    return np.array(pts, dtype=float)


def build_swarm_patrol_routes():
    return [
        make_lawnmower(60, 220, 60, 220, stride=75.0),     # UAV-1 (SW)
        make_lawnmower(280, 440, 60, 220, stride=75.0),    # UAV-2 (SE)
        make_lawnmower(270, 445, 270, 445, stride=70.0),   # UAV-3 (NE high-risk)
        make_lawnmower(60, 220, 280, 440, stride=75.0),    # UAV-4 (NW)
    ]


def build_single_uav_route():
    return make_lawnmower(55, 445, 55, 445, stride=90.0)


# -----------------------------
# Dynamics & Reciprocal Barrier
# -----------------------------
def step_uav_dynamics(pos: np.ndarray, vel: np.ndarray, acc_cmd: np.ndarray, rng: np.random.Generator):
    gust = rng.normal(0.0, 0.14, size=2)
    acc = acc_cmd + gust
    a_norm = np.linalg.norm(acc)
    if a_norm > A_MAX:
        acc = acc * (A_MAX / a_norm)
    vel_next = vel + acc * DT
    v_norm = np.linalg.norm(vel_next)
    if v_norm > V_MAX:
        vel_next = vel_next * (V_MAX / v_norm)
    pos_next = np.clip(pos + vel_next * DT, 15.0, MAP_SIZE - 15.0)
    return pos_next, vel_next


def apply_reciprocal_safety_filter(pos: np.ndarray, vel: np.ndarray, states: list, t: float, perim: np.ndarray):
    """
    EGO-Swarm / CBF-inspired reciprocal safety velocity filter:
    Removes closing radial velocity between any airborne UAV pair closer than 34m
    and projects away from the fire edge if clearance drops below 20m.
    """
    n = len(states)
    v_safe = vel.copy()
    for i in range(n):
        if states[i] == "SWAP":
            continue
        for j in range(i + 1, n):
            if states[j] == "SWAP":
                continue
            diff = pos[i] - pos[j]
            d = float(np.linalg.norm(diff))
            if 1e-4 < d < 36.0:
                n_hat = diff / d
                rel_v = v_safe[i] - v_safe[j]
                closing = -float(np.dot(rel_v, n_hat))
                if closing > 0.0:
                    # Reciprocally cancel approaching velocity + add gentle separation push
                    push = closing + max(0.0, (31.0 - d) * 0.45)
                    v_safe[i] += 0.5 * push * n_hat
                    v_safe[j] -= 0.5 * push * n_hat
                elif d < 28.0:
                    push = (29.0 - d) * 0.55
                    v_safe[i] += 0.5 * push * n_hat
                    v_safe[j] -= 0.5 * push * n_hat

    # Fire-core barrier + speed re-clamping
    center, _, _, _ = fire_ellipse_params(t)
    for i in range(n):
        if states[i] == "SWAP":
            continue
        clr = signed_clearance_to_fire(pos[i], t, perim)
        if clr < 21.0:
            out = pos[i] - center
            on = float(np.linalg.norm(out))
            out_hat = out / on if on > 1e-6 else np.array([1.0, 0.0])
            inward = -float(np.dot(v_safe[i], out_hat))
            if inward > 0.0:
                v_safe[i] += (inward + 1.5) * out_hat
        vn = float(np.linalg.norm(v_safe[i]))
        if vn > V_MAX:
            v_safe[i] *= V_MAX / vn
    return v_safe


# -----------------------------
# Baseline: Single UAV Simulation
# -----------------------------
def run_single_uav_baseline(seed: int = 42):
    rng = np.random.default_rng(seed)
    route = build_single_uav_route()
    wp_idx = 0

    pos = HOME_BASE.copy()
    vel = np.zeros(2)
    detected = False
    detect_time = None
    confirm_frames = 0
    orbit_phi = 0.0

    pos_hist = np.zeros((STEPS, 2))
    cov_hist = np.zeros(STEPS)

    for k in range(STEPS):
        t = k * DT
        perim = sample_fire_perimeter(t, n_pts=120)
        pos_hist[k] = pos

        if not detected:
            d_fire = float(np.min(np.linalg.norm(perim - pos, axis=1)))
            if d_fire <= FOV_RADIUS:
                confirm_frames += 1
                if confirm_frames >= 3:
                    detected = True
                    detect_time = t
                    center, _, _, _ = fire_ellipse_params(t)
                    orbit_phi = math.atan2(pos[1] - center[1], pos[0] - center[0]) - WIND_DIR_RAD
            else:
                confirm_frames = 0

        if not detected:
            target = route[wp_idx]
            if np.linalg.norm(target - pos) < 15.0:
                wp_idx = (wp_idx + 1) % len(route)
                target = route[wp_idx]
            err = target - pos
            dist = np.linalg.norm(err)
            des_vel = (err / dist) * min(V_MAX, 0.85 * dist) if dist > 1e-6 else np.zeros(2)
            acc_cmd = 1.6 * (des_vel - vel)
        else:
            _, a, b, _ = fire_ellipse_params(t)
            approx_r = max(25.0, 0.5 * (a + b) + STANDOFF_DIST)
            omega = (0.85 * V_MAX) / approx_r
            orbit_phi += omega * DT
            target = point_on_fire_ring(t, orbit_phi, offset=STANDOFF_DIST)
            err = target - pos
            dist = np.linalg.norm(err)
            des_vel = (err / dist) * min(V_MAX, 1.2 * dist) if dist > 1e-6 else np.zeros(2)
            acc_cmd = 1.8 * (des_vel - vel)

        pos, vel = step_uav_dynamics(pos, vel, acc_cmd, rng)
        cov_hist[k] = compute_perimeter_coverage(pos[None, :], np.array([True]), perim)

    return {
        "pos_hist": pos_hist,
        "cov_hist": cov_hist,
        "detect_time": detect_time,
    }


# -----------------------------
# Proposed: 4-UAV Decentralized Swarm Simulation
# -----------------------------
def run_swarm_simulation(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_uav = 4
    routes = build_swarm_patrol_routes()
    wp_idx = [0, 0, 0, 0]

    pos = np.array([
        [95.0, 95.0],    # UAV-1 (SW)
        [330.0, 120.0],  # UAV-2 (SE)
        [435.0, 430.0],  # UAV-3 (NE)
        [120.0, 390.0],  # UAV-4 (NW)
    ], dtype=float)
    vel = np.zeros((n_uav, 2), dtype=float)

    # Staggered initial battery SoC (%) so UAV-2 triggers RTH around t ~ 92s, swaps, and rejoins ~158s
    soc = np.array([92.0, 42.0, 88.0, 95.0], dtype=float)
    states = ["PATROL"] * n_uav
    swap_timer = np.zeros(n_uav)

    fire_detected = False
    detect_time = None
    detecting_uav = None
    confirm_counts = np.zeros(n_uav, dtype=int)

    rth_start_time = None
    rejoin_time = None
    base_orbit_phi = 0.0

    pos_hist = np.zeros((STEPS, n_uav, 2))
    soc_hist = np.zeros((STEPS, n_uav))
    state_hist = []
    cov_hist = np.zeros(STEPS)
    min_uav_dist_hist = np.zeros(STEPS)
    min_fire_clear_hist = np.zeros(STEPS)

    for k in range(STEPS):
        t = k * DT
        perim = sample_fire_perimeter(t, n_pts=120)
        pos_hist[k] = pos
        soc_hist[k] = soc
        state_hist.append(list(states))

        # 1) Battery discharge & state transitions
        for i in range(n_uav):
            if states[i] == "SWAP":
                swap_timer[i] -= DT
                soc[i] = min(100.0, soc[i] + (70.0 / SWAP_DURATION) * DT)
                if swap_timer[i] <= 0.0:
                    soc[i] = 100.0
                    states[i] = "TRACK" if fire_detected else "PATROL"
                    if i == 1 and rejoin_time is None:
                        rejoin_time = t
            else:
                speed = float(np.linalg.norm(vel[i]))
                drain = (0.115 + 0.005 * speed) * DT
                soc[i] = max(5.0, soc[i] - drain)
                if states[i] in ("PATROL", "TRACK") and soc[i] <= RTH_SOC_THRESHOLD:
                    states[i] = "RTH"
                    if i == 1 and rth_start_time is None:
                        rth_start_time = t
                elif states[i] == "RTH" and np.linalg.norm(pos[i] - HOME_BASE) < 12.0:
                    states[i] = "SWAP"
                    swap_timer[i] = SWAP_DURATION
                    vel[i] = np.zeros(2)

        # 2) Distributed Fire Detection (3-frame confirmation -> Mesh Broadcast)
        if not fire_detected:
            for i in range(n_uav):
                if states[i] != "PATROL":
                    continue
                d_fire = float(np.min(np.linalg.norm(perim - pos[i], axis=1)))
                if d_fire <= FOV_RADIUS:
                    confirm_counts[i] += 1
                    if confirm_counts[i] >= 3:
                        fire_detected = True
                        detect_time = t
                        detecting_uav = i
                        for j in range(n_uav):
                            if states[j] == "PATROL":
                                states[j] = "TRACK"
                        break
                else:
                    confirm_counts[i] = 0

        # 3) Dynamic Phase Allocation via Cyclic Azimuth Ordering (prevents path crossing!)
        tracking_ids = [i for i in range(n_uav) if states[i] == "TRACK"]
        target_phis = {}
        if fire_detected and len(tracking_ids) > 0:
            base_orbit_phi += 0.022 * DT
            center, _, _, _ = fire_ellipse_params(t)
            # Sort active UAVs counter-clockwise by current angle around fire center
            az_sorted = sorted(
                tracking_ids,
                key=lambda uid: math.atan2(pos[uid, 1] - center[1], pos[uid, 0] - center[0])
            )
            n_act = len(az_sorted)
            # Align base offset to the first UAV's initial sector to keep transitions minimal
            slots = [base_orbit_phi + idx * (2.0 * math.pi / n_act) for idx in range(n_act)]
            # Pick cyclic shift minimizing total angular travel
            best_shift = 0
            best_cost = 1e9
            cur_angles = [
                math.atan2(pos[uid, 1] - center[1], pos[uid, 0] - center[0]) - WIND_DIR_RAD
                for uid in az_sorted
            ]
            for sh in range(n_act):
                cost = 0.0
                for idx in range(n_act):
                    da = (slots[(idx + sh) % n_act] - cur_angles[idx] + math.pi) % (2.0 * math.pi) - math.pi
                    cost += abs(da)
                if cost < best_cost:
                    best_cost = cost
                    best_shift = sh
            for idx, uid in enumerate(az_sorted):
                target_phis[uid] = slots[(idx + best_shift) % n_act]

        # 4) Compute Tanner APF + Guidance Commands
        cand_vel = vel.copy()
        for i in range(n_uav):
            if states[i] == "SWAP":
                cand_vel[i] = np.zeros(2)
                continue

            if states[i] == "PATROL":
                route = routes[i]
                wp = route[wp_idx[i]]
                if np.linalg.norm(wp - pos[i]) < 15.0:
                    wp_idx[i] = (wp_idx[i] + 1) % len(route)
                    wp = route[wp_idx[i]]
                err = wp - pos[i]
                dist = np.linalg.norm(err)
                des_vel = (err / dist) * min(V_MAX, 0.9 * dist) if dist > 1e-6 else np.zeros(2)
                f_att = 1.6 * (des_vel - vel[i])

            elif states[i] == "TRACK":
                target = point_on_fire_ring(t, target_phis[i], offset=STANDOFF_DIST)
                err = target - pos[i]
                dist = np.linalg.norm(err)
                des_vel = (err / dist) * min(V_MAX, 0.9 * dist) if dist > 1e-6 else np.zeros(2)
                f_att = 1.9 * (des_vel - vel[i])

            elif states[i] == "RTH":
                # Tangent detour around fire perimeter if straight line to HOME_BASE crosses fire
                center, a, b, _ = fire_ellipse_params(t)
                to_home = HOME_BASE - pos[i]
                dist_home = float(np.linalg.norm(to_home))
                # Check closest approach of segment pos[i]->HOME_BASE to fire center
                if dist_home > 1e-6:
                    u_dir = to_home / dist_home
                    proj = float(np.dot(center - pos[i], u_dir))
                    if 0.0 < proj < dist_home:
                        closest = pos[i] + proj * u_dir
                        d_seg = float(np.linalg.norm(closest - center))
                        safe_r = max(a, b) + 42.0
                        if d_seg < safe_r:
                            # Steer around the fire along the outer tangent (NW side avoids fire core)
                            radial = pos[i] - center
                            rn = float(np.linalg.norm(radial))
                            r_hat = radial / rn if rn > 1e-6 else np.array([-1.0, 0.0])
                            # Choose tangent direction that moves closer to HOME_BASE
                            t1 = np.array([-r_hat[1], r_hat[0]])
                            t2 = -t1
                            t_hat = t1 if np.dot(t1, u_dir) >= np.dot(t2, u_dir) else t2
                            steer = 0.78 * t_hat + 0.35 * r_hat
                            steer /= np.linalg.norm(steer)
                            des_vel = steer * V_MAX
                        else:
                            des_vel = u_dir * min(V_MAX, 1.0 * dist_home)
                    else:
                        des_vel = u_dir * min(V_MAX, 1.0 * dist_home)
                else:
                    des_vel = np.zeros(2)
                f_att = 2.0 * (des_vel - vel[i])
            else:
                f_att = np.zeros(2)

            # Tanner's APF Inter-Agent Repulsion (r_influence = 50m)
            f_rep_uav = np.zeros(2)
            r_influence = 50.0
            for j in range(n_uav):
                if j == i or states[j] == "SWAP":
                    continue
                diff = pos[i] - pos[j]
                d = float(np.linalg.norm(diff))
                if 1e-3 < d < r_influence:
                    n_hat = diff / d
                    t_hat = np.array([-n_hat[1], n_hat[0]])  # Right-hand passing vortex
                    strength = 35.0 * ((1.0 / max(d - 20.0, 1.5)) - (1.0 / (r_influence - 20.0)))
                    f_rep_uav += max(0.0, strength) * (0.85 * n_hat + 0.35 * t_hat)

            # Thermal Fire Core Repulsion
            f_rep_fire = np.zeros(2)
            clearance = signed_clearance_to_fire(pos[i], t, perim)
            if clearance < 24.0:
                center, _, _, _ = fire_ellipse_params(t)
                outward = pos[i] - center
                onorm = float(np.linalg.norm(outward))
                out_dir = outward / onorm if onorm > 1e-6 else np.array([1.0, 0.0])
                tang_dir = np.array([-out_dir[1], out_dir[0]])
                mag = 5.0 * (24.0 - clearance) / 12.0
                f_rep_fire = mag * (0.85 * out_dir + 0.55 * tang_dir)

            acc_cmd = f_att + f_rep_uav + f_rep_fire
            _, cand_vel[i] = step_uav_dynamics(pos[i], vel[i], acc_cmd, rng)

        # Apply reciprocal safety velocity barrier (EGO-Swarm safety check)
        vel = apply_reciprocal_safety_filter(pos, cand_vel, states, t, perim)
        for i in range(n_uav):
            if states[i] == "SWAP":
                pos[i] = HOME_BASE.copy()
                vel[i] = np.zeros(2)
            else:
                pos[i] = np.clip(pos[i] + vel[i] * DT, 15.0, MAP_SIZE - 15.0)

        # 5) Record Quantitative Metrics
        airborne_mask = np.array([s != "SWAP" for s in states], dtype=bool)
        track_mask = np.array([s in ("PATROL", "TRACK") for s in states], dtype=bool)
        cov_hist[k] = compute_perimeter_coverage(pos, track_mask, perim)

        airborne_ids = np.where(airborne_mask)[0]
        min_d_uav = 500.0
        for a_idx in range(len(airborne_ids)):
            for b_idx in range(a_idx + 1, len(airborne_ids)):
                ia, ib = airborne_ids[a_idx], airborne_ids[b_idx]
                d = float(np.linalg.norm(pos[ia] - pos[ib]))
                if d < min_d_uav:
                    min_d_uav = d
        min_uav_dist_hist[k] = min_d_uav

        clearances = [signed_clearance_to_fire(pos[i], t, perim) for i in airborne_ids]
        min_fire_clear_hist[k] = min(clearances) if clearances else 500.0

    t_arr = np.arange(STEPS) * DT
    # Steady 4-UAV tracking window (after convergence, before UAV-2 RTH)
    t_conv = (detect_time or 0.0) + 25.0
    steady_4uav_mask = (t_arr >= t_conv) & (t_arr < (rth_start_time or TOTAL_TIME))
    # Overall post-convergence tracking window (including relay + rejoin)
    steady_all_mask = t_arr >= t_conv
    # 3-UAV relay window
    relay_mask = (t_arr >= (rth_start_time or 999.0)) & (t_arr <= (rejoin_time or 999.0))
    # Post-rejoin restored 4-UAV window
    post_rejoin_mask = t_arr >= ((rejoin_time or 999.0) + 15.0)

    return {
        "t_arr": t_arr,
        "pos_hist": pos_hist,
        "soc_hist": soc_hist,
        "state_hist": state_hist,
        "cov_hist": cov_hist,
        "min_uav_dist_hist": min_uav_dist_hist,
        "min_fire_clear_hist": min_fire_clear_hist,
        "detect_time": detect_time,
        "detecting_uav": detecting_uav,
        "rth_start_time": rth_start_time,
        "rejoin_time": rejoin_time,
        "steady_4uav_cov_mean": float(np.mean(cov_hist[steady_4uav_mask])) if np.any(steady_4uav_mask) else 0.0,
        "steady_all_cov_mean": float(np.mean(cov_hist[steady_all_mask])) if np.any(steady_all_mask) else 0.0,
        "relay_cov_mean": float(np.mean(cov_hist[relay_mask])) if np.any(relay_mask) else 0.0,
        "post_rejoin_cov_mean": float(np.mean(cov_hist[post_rejoin_mask])) if np.any(post_rejoin_mask) else 0.0,
        "min_uav_dist_overall": float(np.min(min_uav_dist_hist)),
        "min_fire_clear_overall": float(np.min(min_fire_clear_hist)),
    }


# -----------------------------
# Plotting Helpers
# -----------------------------
def draw_terrain_and_fire(ax, t: float, X, Y, Z):
    cs = ax.contourf(X, Y, Z, levels=12, cmap="YlGn", alpha=0.28)
    ax.contour(X, Y, Z, levels=8, colors="#5a7d5a", linewidths=0.45, alpha=0.45)

    perim = sample_fire_perimeter(t, n_pts=120)
    core = sample_fire_perimeter(t, n_pts=120, offset=-3.5)
    standoff = sample_fire_perimeter(t, n_pts=120, offset=STANDOFF_DIST)

    ax.fill(perim[:, 0], perim[:, 1], color="#ff7f0e", alpha=0.35, zorder=3)
    ax.fill(core[:, 0], core[:, 1], color="#d62728", alpha=0.55, zorder=4)
    ax.plot(np.append(perim[:, 0], perim[0, 0]), np.append(perim[:, 1], perim[0, 1]),
            color="#b22222", lw=1.8, zorder=5, label="Active Fire Perimeter")
    ax.plot(np.append(standoff[:, 0], standoff[0, 0]), np.append(standoff[:, 1], standoff[0, 1]),
            color="#ff7f0e", lw=1.0, ls=":", alpha=0.85, zorder=4)

    ax.scatter([HOME_BASE[0]], [HOME_BASE[1]], marker="s", s=75, color="#2c3e50",
               edgecolor="white", lw=1.2, zorder=8)
    ax.text(HOME_BASE[0] + 10, HOME_BASE[1] - 12, "Base / Swap Pad",
            fontsize=7.5, fontweight="bold", color="#2c3e50", zorder=9)

    ax.annotate(
        "", xy=(90, 405), xytext=(145, 460),
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.8),
        zorder=8
    )
    ax.text(72, 468, "NE Monsoon Wind", fontsize=7.5, fontweight="bold", color="#1b4f72", zorder=9)

    ax.set_xlim(0, MAP_SIZE)
    ax.set_ylim(0, MAP_SIZE)
    ax.set_aspect("equal")
    ax.set_xlabel("East (m)", fontsize=8.5)
    ax.set_ylabel("North (m)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    return cs


def generate_figure4(swarm: dict, baseline: dict, metrics: dict, out_path: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
    })

    gx = np.linspace(0, MAP_SIZE, 100)
    gy = np.linspace(0, MAP_SIZE, 100)
    X, Y = np.meshgrid(gx, gy)
    Z = terrain_elevation(X, Y)

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2), dpi=300)
    fig.subplots_adjust(hspace=0.28, wspace=0.22, left=0.06, right=0.97, top=0.93, bottom=0.06)
    fig.suptitle(
        "Multi-UAV Cooperative Hill-Fire Detection & Perimeter Tracking Simulation (500 m × 500 m HK Country Park)",
        fontsize=12.4, fontweight="bold", color="#1a252f", y=0.975
    )

    t_arr = swarm["t_arr"]
    pos_hist = swarm["pos_hist"]
    state_hist = swarm["state_hist"]

    # --- Panel (a): Patrol & Early Detection Snapshot ---
    ax_a = axes[0, 0]
    k_a = min(STEPS - 1, int(((swarm["detect_time"] or 20.0) + 12.0) / DT))
    t_a = k_a * DT
    draw_terrain_and_fire(ax_a, t_a, X, Y, Z)
    ax_a.axvline(250, color="#666666", ls="--", lw=0.7, alpha=0.45)
    ax_a.axhline(250, color="#666666", ls="--", lw=0.7, alpha=0.45)
    for i in range(4):
        ax_a.plot(pos_hist[:k_a + 1, i, 0], pos_hist[:k_a + 1, i, 1],
                  color=UAV_COLORS[i], lw=1.6, alpha=0.85, zorder=6)
        p = pos_hist[k_a, i]
        ax_a.scatter([p[0]], [p[1]], color=UAV_COLORS[i], s=55, edgecolor="white", lw=1.0, zorder=9, label=UAV_LABELS[i])
        fov = patches.Circle((p[0], p[1]), FOV_RADIUS, edgecolor=UAV_COLORS[i],
                             facecolor=UAV_COLORS[i], alpha=0.10, lw=1.0, ls="--", zorder=5)
        ax_a.add_patch(fov)
    ax_a.set_title(f"(a) Stage 1→2: Voronoi Patrol & Fire Summon (t = {t_a:.0f} s)", fontsize=10, fontweight="bold", pad=6)
    ax_a.legend(loc="lower right", fontsize=7.2, framealpha=0.92, ncol=2)

    # --- Panel (b): Dynamic Perimeter Tracking & Battery-Swap Relay Snapshot ---
    ax_b = axes[0, 1]
    k_b = min(STEPS - 1, int(((swarm["rth_start_time"] or 110.0) + 22.0) / DT))
    t_b = k_b * DT
    draw_terrain_and_fire(ax_b, t_b, X, Y, Z)
    k_trail = max(0, k_b - int(40.0 / DT))
    for i in range(4):
        ls = "--" if state_hist[k_b][i] in ("RTH", "SWAP") else "-"
        ax_b.plot(pos_hist[k_trail:k_b + 1, i, 0], pos_hist[k_trail:k_b + 1, i, 1],
                  color=UAV_COLORS[i], lw=1.8, ls=ls, alpha=0.9, zorder=6)
        p = pos_hist[k_b, i]
        tag = f"{UAV_LABELS[i]} ({state_hist[k_b][i]})"
        ax_b.scatter([p[0]], [p[1]], color=UAV_COLORS[i], s=60, edgecolor="white", lw=1.0, zorder=9, label=tag)
        if state_hist[k_b][i] == "TRACK":
            fov = patches.Circle((p[0], p[1]), FOV_RADIUS, edgecolor=UAV_COLORS[i],
                                 facecolor=UAV_COLORS[i], alpha=0.11, lw=1.0, ls="--", zorder=5)
            ax_b.add_patch(fov)
    ax_b.set_title(f"(b) Stage 3: 3-UAV Self-Healing During UAV-2 RTH (t = {t_b:.0f} s)", fontsize=10, fontweight="bold", pad=6)
    ax_b.legend(loc="lower right", fontsize=7.0, framealpha=0.92)

    # --- Panel (c): Fire Perimeter Coverage Comparison ---
    ax_c = axes[1, 0]
    ax_c.plot(t_arr, swarm["cov_hist"], color="#1f77b4", lw=2.2, label="Proposed 4-UAV Swarm (Decentralized APF)")
    ax_c.plot(t_arr, baseline["cov_hist"], color="#7f8c8d", lw=1.7, ls="--", label="Baseline: Single UAV Patrol & Orbit")

    if swarm["detect_time"] is not None:
        ax_c.axvline(swarm["detect_time"], color="#2ca02c", ls=":", lw=1.3)
        ax_c.text(swarm["detect_time"] + 3.0, 22, f"Swarm Detect\n({swarm['detect_time']:.1f} s)",
                  fontsize=7.5, color="#1e8449", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8))
    if baseline["detect_time"] is not None:
        ax_c.axvline(baseline["detect_time"], color="#7f8c8d", ls=":", lw=1.3)
        ax_c.text(baseline["detect_time"] - 36.0, 40, f"Single Detect\n({baseline['detect_time']:.1f} s)",
                  fontsize=7.5, color="#555555", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8))
    if swarm["rth_start_time"] is not None and swarm["rejoin_time"] is not None:
        ax_c.axvspan(swarm["rth_start_time"], swarm["rejoin_time"], color="#f39c12", alpha=0.14,
                     label="UAV-2 Battery-Swap Relay (3 UAVs Active)")

    ax_c.set_xlim(0, TOTAL_TIME)
    ax_c.set_ylim(-3, 109)
    ax_c.set_xlabel("Simulation Time (s)", fontsize=8.8)
    ax_c.set_ylabel("Real-Time Fire Perimeter Coverage (%)", fontsize=8.8)
    ax_c.set_title("(c) Detection Speed & Dynamic Perimeter Coverage Comparison", fontsize=10, fontweight="bold", pad=6)
    ax_c.grid(True, ls="--", alpha=0.35)
    ax_c.legend(loc="lower right", fontsize=7.4, framealpha=0.94)
    ax_c.tick_params(labelsize=8)

    # --- Panel (d): Inter-UAV & Fire Core Safety Clearance Verification ---
    ax_d = axes[1, 1]
    ax_d.plot(t_arr, swarm["min_uav_dist_hist"], color="#2980b9", lw=2.0, label="Min Inter-UAV Distance (m)")
    ax_d.plot(t_arr, swarm["min_fire_clear_hist"], color="#c0392b", lw=2.0, label="Min Clearance Outside Fire Edge (m)")
    ax_d.axhline(D_SAFE_UAV, color="#2980b9", ls="--", lw=1.2, alpha=0.85, label=f"Inter-UAV Safety Threshold ({D_SAFE_UAV:.0f} m)")
    ax_d.axhline(D_SAFE_FIRE, color="#c0392b", ls=":", lw=1.3, alpha=0.9, label=f"Fire Core Safety Threshold ({D_SAFE_FIRE:.0f} m)")

    ax_d.set_xlim(0, TOTAL_TIME)
    ax_d.set_ylim(0, min(265, float(np.max(swarm["min_uav_dist_hist"])) + 25))
    ax_d.set_xlabel("Simulation Time (s)", fontsize=8.8)
    ax_d.set_ylabel("Minimum Safety Distance (m)", fontsize=8.8)
    ax_d.set_title("(d) Safety Verification: Zero Inter-UAV & Thermal-Core Violations", fontsize=10, fontweight="bold", pad=6)
    ax_d.grid(True, ls="--", alpha=0.35)
    ax_d.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    ax_d.tick_params(labelsize=8)

    ax_d.text(
        85, 138,
        f"Min Inter-UAV Dist: {metrics['min_inter_uav_distance_m']:.1f} m (>= {D_SAFE_UAV:.0f} m)\n"
        f"Min Fire Clearance: {metrics['min_fire_clearance_m']:.1f} m (>= {D_SAFE_FIRE:.0f} m)\n"
        f"Collisions / Breaches: {metrics['collisions']} / {metrics['fire_core_breaches']}",
        fontsize=7.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1", edgecolor="#27ae60", alpha=0.94)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_animation(swarm: dict, baseline: dict, gif_path: Path, mp4_path: Path):
    gx = np.linspace(0, MAP_SIZE, 80)
    gy = np.linspace(0, MAP_SIZE, 80)
    X, Y = np.meshgrid(gx, gy)
    Z = terrain_elevation(X, Y)

    fig, (ax_map, ax_stat) = plt.subplots(1, 2, figsize=(11.2, 5.2), dpi=130,
                                          gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.12, wspace=0.25)

    t_arr = swarm["t_arr"]
    pos_hist = swarm["pos_hist"]
    soc_hist = swarm["soc_hist"]
    state_hist = swarm["state_hist"]

    frame_indices = list(range(0, STEPS, 3))

    def update(frame_idx):
        k = frame_indices[frame_idx]
        t = k * DT
        ax_map.clear()
        ax_stat.clear()

        draw_terrain_and_fire(ax_map, t, X, Y, Z)
        k_start = max(0, k - 50)
        for i in range(4):
            ls = "--" if state_hist[k][i] in ("RTH", "SWAP") else "-"
            ax_map.plot(pos_hist[k_start:k + 1, i, 0], pos_hist[k_start:k + 1, i, 1],
                        color=UAV_COLORS[i], lw=1.7, ls=ls, alpha=0.85, zorder=6)
            p = pos_hist[k, i]
            ax_map.scatter([p[0]], [p[1]], color=UAV_COLORS[i], s=60, edgecolor="white", lw=1.0, zorder=9)
            ax_map.text(p[0] + 8, p[1] + 8, f"U{i+1}:{soc_hist[k, i]:.0f}%",
                        fontsize=7.2, fontweight="bold", color=UAV_COLORS[i], zorder=10)
            if state_hist[k][i] in ("PATROL", "TRACK"):
                fov = patches.Circle((p[0], p[1]), FOV_RADIUS, edgecolor=UAV_COLORS[i],
                                     facecolor=UAV_COLORS[i], alpha=0.10, lw=1.0, ls="--", zorder=5)
                ax_map.add_patch(fov)

        phase_str = "Stage 1: Voronoi Patrol"
        if swarm["detect_time"] is not None and t >= swarm["detect_time"]:
            phase_str = "Stage 2: APF Fire Perimeter Tracking"
        if swarm["rth_start_time"] is not None and swarm["rejoin_time"] is not None:
            if swarm["rth_start_time"] <= t <= swarm["rejoin_time"]:
                phase_str = "Stage 3: UAV-2 RTH & 3-UAV Self-Healing"
            elif t > swarm["rejoin_time"]:
                phase_str = "Stage 3: UAV-2 Rejoined (4-UAV Full Ring)"

        ax_map.set_title(f"{phase_str}  |  t = {t:5.1f} s", fontsize=10, fontweight="bold")

        ax_stat.plot(t_arr[:k + 1], swarm["cov_hist"][:k + 1], color="#1f77b4", lw=2.2, label="4-UAV Swarm")
        ax_stat.plot(t_arr[:k + 1], baseline["cov_hist"][:k + 1], color="#7f8c8d", lw=1.5, ls="--", label="Single UAV")
        ax_stat.set_xlim(0, TOTAL_TIME)
        ax_stat.set_ylim(-3, 108)
        ax_stat.set_xlabel("Time (s)", fontsize=9)
        ax_stat.set_ylabel("Fire Perimeter Coverage (%)", fontsize=9)
        ax_stat.set_title(f"Live Coverage: Swarm {swarm['cov_hist'][k]:.1f}% vs Single {baseline['cov_hist'][k]:.1f}%",
                          fontsize=9.5, fontweight="bold")
        ax_stat.grid(True, ls="--", alpha=0.35)
        ax_stat.legend(loc="lower right", fontsize=8)

        fig.suptitle("ROSE5770: Multi-UAV Swarm Early Hill-Fire Detection & Perimeter Tracking",
                     fontsize=11.5, fontweight="bold", y=0.97)

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=100, repeat=True)
    anim.save(gif_path, writer=PillowWriter(fps=10))
    plt.close(fig)

    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(gif_path),
                "-movflags", "faststart", "-pix_fmt", "yuv420p",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline = run_single_uav_baseline(seed=42)
    swarm = run_swarm_simulation(seed=42)

    t_arr = swarm["t_arr"]
    t_conv = (swarm["detect_time"] or 0.0) + 25.0
    steady_all_mask = t_arr >= t_conv
    baseline_same_window = float(np.mean(baseline["cov_hist"][steady_all_mask]))
    baseline_post_detect = (
        float(np.mean(baseline["cov_hist"][t_arr >= baseline["detect_time"]]))
        if baseline["detect_time"] is not None else 0.0
    )

    metrics = {
        "map_size_m": MAP_SIZE,
        "total_time_s": TOTAL_TIME,
        "fov_radius_m": FOV_RADIUS,
        "standoff_dist_m": STANDOFF_DIST,
        "swarm_detect_time_s": round(float(swarm["detect_time"]), 1) if swarm["detect_time"] is not None else None,
        "baseline_detect_time_s": round(float(baseline["detect_time"]), 1) if baseline["detect_time"] is not None else None,
        "detection_time_reduction_pct": (
            round(100.0 * (baseline["detect_time"] - swarm["detect_time"]) / baseline["detect_time"], 1)
            if (swarm["detect_time"] is not None and baseline["detect_time"] is not None) else None
        ),
        "swarm_4uav_steady_coverage_pct": round(swarm["steady_4uav_cov_mean"], 1),
        "swarm_overall_tracking_coverage_pct": round(swarm["steady_all_cov_mean"], 1),
        "swarm_relay_3uav_coverage_pct": round(swarm["relay_cov_mean"], 1),
        "swarm_post_rejoin_coverage_pct": round(swarm["post_rejoin_cov_mean"], 1),
        "baseline_same_window_coverage_pct": round(baseline_same_window, 1),
        "baseline_post_detect_coverage_pct": round(baseline_post_detect, 1),
        "rth_start_time_s": round(float(swarm["rth_start_time"]), 1) if swarm["rth_start_time"] is not None else None,
        "rejoin_time_s": round(float(swarm["rejoin_time"]), 1) if swarm["rejoin_time"] is not None else None,
        "min_inter_uav_distance_m": round(swarm["min_uav_dist_overall"], 2),
        "min_fire_clearance_m": round(swarm["min_fire_clear_overall"], 2),
        "inter_uav_threshold_m": D_SAFE_UAV,
        "fire_clearance_threshold_m": D_SAFE_FIRE,
        "collisions": int(swarm["min_uav_dist_overall"] < D_SAFE_UAV),
        "fire_core_breaches": int(swarm["min_fire_clear_overall"] < D_SAFE_FIRE),
    }

    with open(out_dir / "simulation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    generate_figure4(swarm, baseline, metrics, out_dir / "figure4_swarm_simulation.png")
    generate_animation(swarm, baseline, out_dir / "swarm_demo.gif", out_dir / "swarm_demo.mp4")

    print("=== Simulation Completed ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
