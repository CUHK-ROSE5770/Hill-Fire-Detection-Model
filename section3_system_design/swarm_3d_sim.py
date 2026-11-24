#!/usr/bin/env python3
"""
Upgrade 4: True 3D Hong Kong Hillside Terrain-Following Multi-UAV Swarm
Visualization & Rotating 3D Animation (ROSE5770 Section 3 Bonus 3D Simulation).

Renders:
  - 3D undulating Hong Kong Country Park DEM surface
  - Draped 3D wind-driven expanding hill-fire perimeter on the sloped mountainside
  - 4 UAVs flying at 70 m AGL terrain-following altitude with 3D translucent FOV cones
  - 3D trajectories including UAV-2's tangent RTH descent to the valley swap pad

Outputs:
  - outputs/figure_s4_3d_hillside_swarm.png (300 DPI dual-perspective 3D showcase)
  - outputs/swarm_3d_demo.gif & outputs/swarm_3d_demo.mp4 (rotating 3D PPT animation)
"""

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from swarm_sim import (
    DT,
    FOV_RADIUS,
    HOME_BASE,
    MAP_SIZE,
    STEPS,
    UAV_COLORS,
    UAV_LABELS,
    run_swarm_simulation,
    sample_fire_perimeter,
    terrain_elevation,
)

AGL_ALT = 70.0  # Nominal terrain-following altitude (m AGL)


def draw_fov_cone(ax, ux: float, uy: float, uz: float, color: str, radius: float = FOV_RADIUS):
    """Draw a 3D translucent sensor FOV cone from UAV (ux, uy, uz) down to the sloped terrain."""
    n_seg = 18
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    bx = np.clip(ux + radius * np.cos(angles), 0.0, MAP_SIZE)
    by = np.clip(uy + radius * np.sin(angles), 0.0, MAP_SIZE)
    bz = terrain_elevation(bx, by) + 1.5

    apex = np.array([ux, uy, uz])
    tris = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        tris.append([apex, np.array([bx[k], by[k], bz[k]]), np.array([bx[kn], by[kn], bz[kn]])])
    cone = Poly3DCollection(tris, facecolor=color, edgecolor="none", alpha=0.10, zorder=4)
    ax.add_collection3d(cone)
    # Draw ground footprint ring
    ax.plot(np.append(bx, bx[0]), np.append(by, by[0]), np.append(bz, bz[0]),
            color=color, lw=0.9, ls="--", alpha=0.65, zorder=5)


def draw_3d_scene(ax, swarm: dict, k: int, X, Y, Z, elev: float = 32.0, azim: float = -55.0, title: str = ""):
    t = k * DT
    pos_hist = swarm["pos_hist"]
    state_hist = swarm["state_hist"]

    # 3D Terrain surface (soft translucent green so bright fire & FOV cones pop cleanly)
    ax.plot_surface(X, Y, Z, cmap="YlGn", alpha=0.52, linewidth=0.12, edgecolor="#7d9d7d",
                    rstride=2, cstride=2, antialiased=True, zorder=1)

    # Vivid draped 3D fire perimeter & burning core on mountainside
    perim = sample_fire_perimeter(t, n_pts=80)
    core = sample_fire_perimeter(t, n_pts=60, offset=-5.0)
    pz = terrain_elevation(perim[:, 0], perim[:, 1]) + 5.5
    cz = terrain_elevation(core[:, 0], core[:, 1]) + 7.5
    ax.plot(np.append(perim[:, 0], perim[0, 0]), np.append(perim[:, 1], perim[0, 1]),
            np.append(pz, pz[0]), color="#c0392b", lw=2.4, zorder=6)
    # Draw vivid flame fill via concentric rings & inner scatter glow (never occluded by 3D mesh)
    for frac, col, lw in [(0.82, "#ff6b00", 2.0), (0.58, "#ff3b00", 2.4), (0.32, "#ffae00", 2.8)]:
        ring = sample_fire_perimeter(t, n_pts=60, offset=-(1.0 - frac) * 14.0)
        rz = terrain_elevation(ring[:, 0], ring[:, 1]) + 6.5
        ax.plot(np.append(ring[:, 0], ring[0, 0]), np.append(ring[:, 1], ring[0, 1]),
                np.append(rz, rz[0]), color=col, lw=lw, alpha=0.9, zorder=6)
    cx_m, cy_m = float(np.mean(core[:, 0])), float(np.mean(core[:, 1]))
    ax.scatter([cx_m], [cy_m], [float(terrain_elevation(cx_m, cy_m)) + 8.0],
               color="#ff2200", edgecolor="#ffdd00", s=110, lw=1.5, zorder=7)

    # Home base swap pad on valley floor
    hb_z = float(terrain_elevation(HOME_BASE[0], HOME_BASE[1])) + 2.0
    ax.scatter([HOME_BASE[0]], [HOME_BASE[1]], [hb_z], marker="s", s=65, color="#1a252f",
               edgecolor="white", lw=1.0, zorder=8)
    ax.text(HOME_BASE[0] + 12, HOME_BASE[1] - 10, hb_z + 12, "Base Pad",
            fontsize=7.5, fontweight="bold", color="#1a252f")

    # UAV 3D trajectories & FOV cones
    k_trail = max(0, k - int(45.0 / DT))
    for i in range(4):
        st = state_hist[k][i]
        tx = pos_hist[k_trail:k + 1, i, 0]
        ty = pos_hist[k_trail:k + 1, i, 1]
        # Compute 3D altitude (descends smoothly to ground during SWAP/near base)
        tz = terrain_elevation(tx, ty) + AGL_ALT
        if st == "SWAP":
            tz[-1] = hb_z + 2.0
        elif st == "RTH":
            d_home = np.hypot(tx - HOME_BASE[0], ty - HOME_BASE[1])
            tz = terrain_elevation(tx, ty) + np.clip(AGL_ALT * (d_home / 85.0), 8.0, AGL_ALT)

        ls = "--" if st in ("RTH", "SWAP") else "-"
        ax.plot(tx, ty, tz, color=UAV_COLORS[i], lw=1.8, ls=ls, alpha=0.92, zorder=7)
        ux, uy, uz = float(tx[-1]), float(ty[-1]), float(tz[-1])
        ax.scatter([ux], [uy], [uz], color=UAV_COLORS[i], s=58, edgecolor="white", lw=0.9,
                   zorder=10, label=f"{UAV_LABELS[i]} ({st})")
        if st in ("PATROL", "TRACK"):
            draw_fov_cone(ax, ux, uy, uz, UAV_COLORS[i])

    ax.set_xlim(0, MAP_SIZE)
    ax.set_ylim(0, MAP_SIZE)
    ax.set_zlim(100, 395)
    ax.set_xlabel("East (m)", fontsize=8.2, labelpad=4)
    ax.set_ylabel("North (m)", fontsize=8.2, labelpad=4)
    ax.set_zlabel("Altitude (m)", fontsize=8.2, labelpad=4)
    ax.tick_params(labelsize=7.5)
    ax.view_init(elev=elev, azim=azim)
    if title:
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    swarm = run_swarm_simulation(seed=42)

    gx = np.linspace(0, MAP_SIZE, 56)
    gy = np.linspace(0, MAP_SIZE, 56)
    X, Y = np.meshgrid(gx, gy)
    Z = terrain_elevation(X, Y)

    # --- 1) High-Resolution Dual-Angle 3D Figure (Figure S4) ---
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(13.6, 5.8), dpi=300)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.06)
    fig.suptitle(
        "3D Terrain-Following Multi-UAV Swarm Visualization Over Hong Kong Hillside DEM (70 m AGL + FOV Cones)",
        fontsize=12.0, fontweight="bold", color="#1a252f", y=0.96
    )

    k1 = int(55.0 / DT)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    draw_3d_scene(ax1, swarm, k1, X, Y, Z, elev=30, azim=-58,
                  title="(a) Stage 2: 4-UAV 3D Fire Perimeter Ring (t = 55 s)")
    ax1.legend(loc="upper left", fontsize=7.2, framealpha=0.9)

    k2 = int(112.0 / DT)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    draw_3d_scene(ax2, swarm, k2, X, Y, Z, elev=34, azim=-122,
                  title="(b) Stage 3: UAV-2 RTH Descent & 3-UAV Self-Healing (t = 112 s)")
    ax2.legend(loc="upper left", fontsize=7.2, framealpha=0.9)

    out_fig = out_dir / "figure_s4_3d_hillside_swarm.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved 3D figure to {out_fig}")

    # --- 2) Rotating 3D Animation for PPT ---
    fig_a = plt.figure(figsize=(8.6, 6.2), dpi=115)
    ax_a = fig_a.add_subplot(1, 1, 1, projection="3d")
    fig_a.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.04)

    frame_ks = list(range(0, STEPS, 5))  # 84 frames -> ~10.5s at 8 fps

    def update(idx):
        ax_a.clear()
        k = frame_ks[idx]
        t = k * DT
        azim = -65.0 + 0.55 * idx  # Gentle cinematic camera pan
        draw_3d_scene(
            ax_a, swarm, k, X, Y, Z, elev=30.0, azim=azim,
            title=f"3D Terrain-Following Hill-Fire Swarm  |  t = {t:5.1f} s  |  Coverage = {swarm['cov_hist'][k]:.1f}%"
        )
        ax_a.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    gif_path = out_dir / "swarm_3d_demo.gif"
    mp4_path = out_dir / "swarm_3d_demo.mp4"
    anim = FuncAnimation(fig_a, update, frames=len(frame_ks), interval=125, repeat=True)
    anim.save(gif_path, writer=PillowWriter(fps=8))
    plt.close(fig_a)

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
    print(f"Saved 3D animations to {gif_path} and {mp4_path}")


if __name__ == "__main__":
    main()
