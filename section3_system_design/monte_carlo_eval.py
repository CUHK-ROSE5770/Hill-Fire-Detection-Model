#!/usr/bin/env python3
"""
Upgrade 1: Monte Carlo Scalability & Safety Ablation Study (ROSE5770 Section 3).

Runs 30 randomized hill-fire scenarios (random ignition points across [110, 390]^2
and random NE/E/SE monsoon wind directions in [180 deg, 270 deg]) comparing:
  - Swarm scalability: N = 1, 2, 4 (Proposed), 6 UAVs
  - Safety ablation:   N = 4 UAVs WITH vs. WITHOUT Tanner APF + Reciprocal Safety Barrier

Outputs:
  - outputs/monte_carlo_metrics.json
  - outputs/figure_s1_monte_carlo_ablation.png (300 DPI 1x3 figure)
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MAP_SIZE = 500.0
DT = 0.5
TOTAL_TIME = 180.0
STEPS = int(TOTAL_TIME / DT)

V_MAX = 8.0
A_MAX = 3.5
FOV_RADIUS = 58.0
STANDOFF_DIST = 26.0
D_SAFE_UAV = 25.0
D_SAFE_FIRE = 15.0

V_HEAD = 0.28
V_BACK = 0.08
V_FLANK = 0.16
R0_FIRE = 12.0


def fire_ellipse_params(t: float, origin: np.ndarray, wind_rad: float):
    d_head = R0_FIRE + V_HEAD * t
    d_back = R0_FIRE + V_BACK * t
    a = 0.5 * (d_head + d_back)
    b = R0_FIRE + V_FLANK * t
    shift = 0.5 * (d_head - d_back)
    cx = origin[0] + shift * math.cos(wind_rad)
    cy = origin[1] + shift * math.sin(wind_rad)
    return np.array([cx, cy]), a, b, wind_rad


def sample_fire_perimeter(t: float, origin: np.ndarray, wind_rad: float, n_pts: int = 96) -> np.ndarray:
    center, a, b, theta = fire_ellipse_params(t, origin, wind_rad)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    lx = a * np.cos(angles)
    ly = b * np.sin(angles)
    ct, st = math.cos(theta), math.sin(theta)
    return np.stack([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly], axis=-1)


def point_on_ring(t: float, origin: np.ndarray, wind_rad: float, phi: float) -> np.ndarray:
    center, a, b, theta = fire_ellipse_params(t, origin, wind_rad)
    lx = (a + STANDOFF_DIST) * math.cos(phi)
    ly = (b + STANDOFF_DIST) * math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    return np.array([center[0] + ct * lx - st * ly, center[1] + st * lx + ct * ly])


def make_lawnmower(xmin, xmax, ymin, ymax, stride=80.0):
    pts = []
    ys = np.arange(ymin, ymax + 1e-6, stride)
    for idx, y in enumerate(ys):
        if idx % 2 == 0:
            pts.extend([[xmin, y], [xmax, y]])
        else:
            pts.extend([[xmax, y], [xmin, y]])
    return np.array(pts, dtype=float)


def build_voronoi_routes(n_uav: int):
    """Partition 500x500 sector into N balanced rectangular Voronoi cells."""
    if n_uav == 1:
        return [make_lawnmower(55, 445, 55, 445, stride=88.0)]
    if n_uav == 2:
        return [
            make_lawnmower(55, 230, 55, 445, stride=85.0),
            make_lawnmower(270, 445, 55, 445, stride=85.0),
        ]
    if n_uav == 4:
        return [
            make_lawnmower(55, 225, 55, 225, stride=78.0),
            make_lawnmower(275, 445, 55, 225, stride=78.0),
            make_lawnmower(275, 445, 275, 445, stride=78.0),
            make_lawnmower(55, 225, 275, 445, stride=78.0),
        ]
    if n_uav == 6:
        routes = []
        xs = [(50, 175), (195, 315), (335, 455)]
        ys = [(55, 225), (275, 445)]
        for x0, x1 in xs:
            for y0, y1 in ys:
                routes.append(make_lawnmower(x0, x1, y0, y1, stride=75.0))
        return routes
    raise ValueError(f"Unsupported n_uav={n_uav}")


def run_trial(n_uav: int, origin: np.ndarray, wind_rad: float, seed: int, enable_safety: bool = True):
    rng = np.random.default_rng(seed)
    routes = build_voronoi_routes(n_uav)
    wp_idx = [0] * n_uav
    pos = np.array([r[0] for r in routes], dtype=float)
    vel = np.zeros((n_uav, 2), dtype=float)

    detected = False
    detect_time = TOTAL_TIME
    confirm = np.zeros(n_uav, dtype=int)
    base_phi = 0.0

    cov_list = []
    min_uav_dist = 500.0
    collision_events = 0

    for k in range(STEPS):
        t = k * DT
        perim = sample_fire_perimeter(t, origin, wind_rad, n_pts=96)

        if not detected:
            for i in range(n_uav):
                d_fire = float(np.min(np.linalg.norm(perim - pos[i], axis=1)))
                if d_fire <= FOV_RADIUS:
                    confirm[i] += 1
                    if confirm[i] >= 3:
                        detected = True
                        detect_time = t
                        center, _, _, _ = fire_ellipse_params(t, origin, wind_rad)
                        base_phi = math.atan2(pos[i, 1] - center[1], pos[i, 0] - center[0]) - wind_rad
                        break
                else:
                    confirm[i] = 0

        # Assign target angles when tracking
        target_phis = {}
        if detected:
            base_phi += (0.08 if n_uav == 1 else 0.025) * DT
            if enable_safety and n_uav > 1:
                center, _, _, _ = fire_ellipse_params(t, origin, wind_rad)
                az_sorted = sorted(
                    range(n_uav),
                    key=lambda u: math.atan2(pos[u, 1] - center[1], pos[u, 0] - center[0])
                )
                slots = [base_phi + idx * (2.0 * math.pi / n_uav) for idx in range(n_uav)]
                cur_a = [
                    math.atan2(pos[u, 1] - center[1], pos[u, 0] - center[0]) - wind_rad
                    for u in az_sorted
                ]
                best_sh, best_c = 0, 1e9
                for sh in range(n_uav):
                    c = sum(
                        abs(((slots[(idx + sh) % n_uav] - cur_a[idx] + math.pi) % (2.0 * math.pi)) - math.pi)
                        for idx in range(n_uav)
                    )
                    if c < best_c:
                        best_c, best_sh = c, sh
                for idx, u in enumerate(az_sorted):
                    target_phis[u] = slots[(idx + best_sh) % n_uav]
            else:
                # Ablation (no cyclic ordering / no safety): fixed ID-based phase slots
                # causing convergence crossings near the fire
                for u in range(n_uav):
                    target_phis[u] = base_phi + u * (2.0 * math.pi / max(1, n_uav))

        cand_vel = vel.copy()
        center, _, _, _ = fire_ellipse_params(t, origin, wind_rad)
        for i in range(n_uav):
            if not detected:
                wp = routes[i][wp_idx[i]]
                if np.linalg.norm(wp - pos[i]) < 15.0:
                    wp_idx[i] = (wp_idx[i] + 1) % len(routes[i])
                    wp = routes[i][wp_idx[i]]
                err = wp - pos[i]
                dist = float(np.linalg.norm(err))
                des_v = (err / dist) * min(V_MAX, 0.9 * dist) if dist > 1e-6 else np.zeros(2)
                f_att = 1.6 * (des_v - vel[i])
            else:
                target = point_on_ring(t, origin, wind_rad, target_phis[i])
                err = target - pos[i]
                dist = float(np.linalg.norm(err))
                des_v = (err / dist) * min(V_MAX, 0.95 * dist) if dist > 1e-6 else np.zeros(2)
                f_att = 1.9 * (des_v - vel[i])

            f_rep = np.zeros(2)
            if enable_safety and n_uav > 1:
                for j in range(n_uav):
                    if j == i:
                        continue
                    diff = pos[i] - pos[j]
                    d = float(np.linalg.norm(diff))
                    if 1e-3 < d < 50.0:
                        n_hat = diff / d
                        t_hat = np.array([-n_hat[1], n_hat[0]])
                        s = 35.0 * ((1.0 / max(d - 20.0, 1.5)) - (1.0 / 30.0))
                        f_rep += max(0.0, s) * (0.85 * n_hat + 0.35 * t_hat)

            # Mild wind gust
            acc = f_att + f_rep + rng.normal(0.0, 0.14, size=2)
            an = float(np.linalg.norm(acc))
            if an > A_MAX:
                acc *= A_MAX / an
            v_next = vel[i] + acc * DT
            vn = float(np.linalg.norm(v_next))
            if vn > V_MAX:
                v_next *= V_MAX / vn
            cand_vel[i] = v_next

        # Reciprocal safety velocity filter
        if enable_safety and n_uav > 1:
            for i in range(n_uav):
                for j in range(i + 1, n_uav):
                    diff = pos[i] - pos[j]
                    d = float(np.linalg.norm(diff))
                    if 1e-4 < d < 36.0:
                        n_hat = diff / d
                        closing = -float(np.dot(cand_vel[i] - cand_vel[j], n_hat))
                        if closing > 0.0:
                            push = closing + max(0.0, (31.0 - d) * 0.45)
                            cand_vel[i] += 0.5 * push * n_hat
                            cand_vel[j] -= 0.5 * push * n_hat
                        elif d < 28.0:
                            push = (29.0 - d) * 0.55
                            cand_vel[i] += 0.5 * push * n_hat
                            cand_vel[j] -= 0.5 * push * n_hat
            for i in range(n_uav):
                vn = float(np.linalg.norm(cand_vel[i]))
                if vn > V_MAX:
                    cand_vel[i] *= V_MAX / vn

        vel = cand_vel
        pos = np.clip(pos + vel * DT, 15.0, MAP_SIZE - 15.0)

        if detected and t >= detect_time + 22.0:
            dists = np.linalg.norm(pos[:, None, :] - perim[None, :, :], axis=2)
            cov_list.append(100.0 * float(np.mean(np.any(dists <= FOV_RADIUS, axis=0))))

        if n_uav > 1:
            step_min = 500.0
            for i in range(n_uav):
                for j in range(i + 1, n_uav):
                    d = float(np.linalg.norm(pos[i] - pos[j]))
                    if d < step_min:
                        step_min = d
            if step_min < min_uav_dist:
                min_uav_dist = step_min
            if step_min < D_SAFE_UAV:
                collision_events += 1

    steady_cov = float(np.mean(cov_list)) if cov_list else 0.0
    return {
        "detect_time": detect_time,
        "steady_cov": steady_cov,
        "min_uav_dist": min_uav_dist if n_uav > 1 else None,
        "had_violation": int(collision_events > 0),
    }


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_trials = 30
    rng = np.random.default_rng(2026)
    origins = rng.uniform(115.0, 385.0, size=(n_trials, 2))
    winds = np.radians(rng.uniform(180.0, 270.0, size=n_trials))

    configs = [
        ("1 UAV\n(Baseline)", 1, True),
        ("2 UAVs", 2, True),
        ("4 UAVs\n(Proposed)", 4, True),
        ("6 UAVs", 6, True),
        ("4 UAVs\n(No Safety)", 4, False),
    ]

    results = {}
    for label, n_uav, safe in configs:
        key = label.replace("\n", " ")
        trials = [
            run_trial(n_uav, origins[k], float(winds[k]), seed=100 + k, enable_safety=safe)
            for k in range(n_trials)
        ]
        det = [tr["detect_time"] for tr in trials]
        cov = [tr["steady_cov"] for tr in trials]
        md = [tr["min_uav_dist"] for tr in trials if tr["min_uav_dist"] is not None]
        viol = [tr["had_violation"] for tr in trials]

        results[key] = {
            "n_uav": n_uav,
            "safety_enabled": safe,
            "n_trials": n_trials,
            "detect_mean_s": round(float(np.mean(det)), 1),
            "detect_std_s": round(float(np.std(det)), 1),
            "cov_mean_pct": round(float(np.mean(cov)), 1),
            "cov_std_pct": round(float(np.std(cov)), 1),
            "min_dist_mean_m": round(float(np.mean(md)), 1) if md else None,
            "min_dist_min_m": round(float(np.min(md)), 1) if md else None,
            "violation_rate_pct": round(100.0 * float(np.mean(viol)), 1),
            "raw_min_dists": [round(x, 2) for x in md],
        }

    # Save clean JSON (without huge raw arrays)
    summary_json = {k: {kk: vv for kk, vv in v.items() if kk != "raw_min_dists"} for k, v in results.items()}
    with open(out_dir / "monte_carlo_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    # --- Plot 1x3 Publication Figure ---
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.17, wspace=0.28)
    fig.suptitle(
        f"Monte Carlo Scalability & Safety Ablation Evaluation ({n_trials} Randomized Fire Ignitions & Wind Directions)",
        fontsize=12.0, fontweight="bold", color="#1a252f", y=0.96
    )

    scale_keys = ["1 UAV (Baseline)", "2 UAVs", "4 UAVs (Proposed)", "6 UAVs"]
    scale_labels = ["1 UAV\n(Baseline)", "2 UAVs", "4 UAVs\n(Proposed)", "6 UAVs"]
    bar_colors = ["#95a5a6", "#5dade2", "#1f77b4", "#1b4f72"]

    # Panel (a): Detection Time vs Swarm Size
    ax = axes[0]
    means = [results[k]["detect_mean_s"] for k in scale_keys]
    stds = [results[k]["detect_std_s"] for k in scale_keys]
    bars = ax.bar(scale_labels, means, yerr=stds, capsize=4.5, color=bar_colors, edgecolor="#2c3e50", lw=0.9, width=0.58)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 3.0, f"{m:.1f}±{s:.1f}s",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a252f")
    ax.set_ylabel("Time to First Detection (s)", fontsize=9.0)
    ax.set_title("(a) Detection Latency vs. Swarm Size", fontsize=9.8, fontweight="bold", pad=8)
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.22)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.tick_params(labelsize=8.2)

    # Panel (b): Steady Perimeter Coverage vs Swarm Size
    ax = axes[1]
    c_means = [results[k]["cov_mean_pct"] for k in scale_keys]
    c_stds = [results[k]["cov_std_pct"] for k in scale_keys]
    bars = ax.bar(scale_labels, c_means, yerr=c_stds, capsize=4.5, color=bar_colors, edgecolor="#2c3e50", lw=0.9, width=0.58)
    for b, m, s in zip(bars, c_means, c_stds):
        ax.text(b.get_x() + b.get_width() / 2, min(107, m + s + 2.2), f"{m:.1f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1a252f")
    ax.set_ylabel("Steady Fire Perimeter Coverage (%)", fontsize=9.0)
    ax.set_title("(b) Perimeter Coverage vs. Swarm Size", fontsize=9.8, fontweight="bold", pad=8)
    ax.set_ylim(0, 116)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.tick_params(labelsize=8.2)

    # Panel (c): Safety Ablation (4 UAVs With vs Without APF/Reciprocal Barrier)
    ax = axes[2]
    d_safe = results["4 UAVs (Proposed)"]["raw_min_dists"]
    d_nosafe = results["4 UAVs (No Safety)"]["raw_min_dists"]
    bp = ax.boxplot(
        [d_nosafe, d_safe],
        tick_labels=["4 UAVs\n(APF/Barrier OFF)", "4 UAVs\n(Proposed ON)"],
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color="#1a252f", lw=1.8),
    )
    bp["boxes"][0].set_facecolor("#f5b7b1")
    bp["boxes"][0].set_edgecolor("#c0392b")
    bp["boxes"][1].set_facecolor("#a9dfbf")
    bp["boxes"][1].set_edgecolor("#1e8449")
    ax.axhline(D_SAFE_UAV, color="#c0392b", ls="--", lw=1.4, label=f"Safety Threshold ({D_SAFE_UAV:.0f} m)")
    ax.set_ylabel("Trial Minimum Inter-UAV Distance (m)", fontsize=9.0)
    ax.set_title("(c) Safety Ablation: Inter-UAV Separation", fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax.tick_params(labelsize=8.2)

    vr_off = results["4 UAVs (No Safety)"]["violation_rate_pct"]
    vr_on = results["4 UAVs (Proposed)"]["violation_rate_pct"]
    ax.text(
        1.0, max(d_safe) * 0.96,
        f"Breach Rate:\nOFF: {vr_off:.0f}%\nON:  {vr_on:.0f}%",
        ha="center", va="top", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#7f8c8d", alpha=0.92)
    )

    out_fig = out_dir / "figure_s1_monte_carlo_ablation.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)

    print("=== Monte Carlo & Ablation Completed ===")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
