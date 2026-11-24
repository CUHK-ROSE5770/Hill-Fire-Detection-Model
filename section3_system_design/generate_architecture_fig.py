#!/usr/bin/env python3
"""
Generate Self-Created Figure 2: Decentralized Multi-UAV Swarm System Architecture
Mapped Directly to the ROSE5770 Autonomous Unmanned System Framework.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#1a252f", title_size=8.6, body_size=7.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3
    )
    ax.add_patch(box)
    n_title_lines = title.count("\n") + 1
    title_top = y + h - 0.014
    ax.text(
        x + w / 2.0, title_top, title,
        ha="center", va="top", fontsize=title_size, fontweight="bold",
        color=title_color, linespacing=1.18, zorder=4
    )
    if body:
        title_block_h = 0.024 * n_title_lines + 0.016
        body_center_y = y + (h - title_block_h) / 2.0
        ax.text(
            x + w / 2.0, body_center_y, body,
            ha="center", va="center", fontsize=body_size, color="#2c3e50",
            linespacing=1.30, zorder=4
        )


def draw_arrow(ax, p1, p2, label="", color="#34495e", lw=1.5, ls="-", rad=0.0, lx=0.0, ly=0.0, fontsize=7.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=6
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + lx
        my = 0.5 * (p1[1] + p2[1]) + ly
        ax.text(
            mx, my, label,
            ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=7
        )


def main():
    out_path = Path(__file__).resolve().parent / "outputs" / "figure2_system_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(13.6, 8.0), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Main Title
    ax.text(
        0.5, 0.972,
        "Decentralized Multi-UAV Swarm Architecture Mapped to the Autonomous Unmanned System Framework",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color="#1a252f"
    )

    # --- Top Band: GCS / GIS / HMI / Command ---
    top_bg = FancyBboxPatch(
        (0.02, 0.775), 0.96, 0.165,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        facecolor="#f4f6f9", edgecolor="#7f8c8d", linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(top_bg)
    ax.text(
        0.032, 0.929,
        "UPPER LAYER: COMMAND, HCI / HMI & DATA PROCESSING",
        fontsize=7.9, fontweight="bold", color="#566573", va="top", zorder=2
    )

    draw_box(
        ax, 0.038, 0.790, 0.255, 0.105,
        "Ground Control Station (GCS) & HMI",
        "Mission Area & Prior Risk Map Upload\nHuman-in-the-Loop Override & Geofence",
        fc="#eaf2f8", ec="#2980b9", title_size=8.4, body_size=7.2
    )
    draw_box(
        ax, 0.352, 0.790, 0.285, 0.105,
        "Ad-Hoc Mesh + 4G/5G Swarm Link",
        "Decentralized Peer State & Trajectory Sharing\n300 m Relay in Valley Signal Blind Spots",
        fc="#fef9e7", ec="#d4ac0d", title_size=8.4, body_size=7.2
    )
    draw_box(
        ax, 0.695, 0.790, 0.265, 0.105,
        "GIS Fire Digital Twin & Alerting",
        "Multi-UAV Fire Perimeter Fusion\nReal-Time Feed to FSD / AFCD / GFS",
        fc="#fdedec", ec="#c0392b", title_size=8.4, body_size=7.2
    )

    # --- Middle Band: Single Autonomous UAV Node (x4 Decentralized Swarm) ---
    node_bg = FancyBboxPatch(
        (0.02, 0.175), 0.935, 0.545,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        facecolor="#fbfcfc", edgecolor="#2c3e50", linewidth=1.6, zorder=1
    )
    ax.add_patch(node_bg)
    ax.text(
        0.032, 0.708,
        "AUTONOMOUS UAV NODE (×4 Homogeneous Weather-Resistant Multi-Rotors, 4.5 kg Cat A2 — Decentralized Swarm)",
        fontsize=8.2, fontweight="bold", color="#1a252f", va="top", zorder=2
    )

    # Row 1 inside UAV Node: Task Planning -> Motion Planning -> Modelling & Control -> Hardware
    draw_box(
        ax, 0.038, 0.435, 0.195, 0.235,
        "Task Planning\n(Behavior Tree)",
        "1. Risk-Map Patrol\n2. 3-Frame Verify\n3. Swarm Summon\n4. Perimeter Track\n5. Battery Relay (30%)\n6. Heli Airspace Yield",
        fc="#e8f8f5", ec="#16a085", title_size=8.4, body_size=7.1
    )

    draw_box(
        ax, 0.272, 0.435, 0.222, 0.235,
        "Two-Stage Motion Planning\n(Jetson Orin Nano)",
        "Stage 1: Weighted Voronoi\n+ Minimum-Snap Coverage\nStage 2: Tanner's APF +\nEGO-Swarm B-Spline Opt.\n(d_uav ≥ 25 m, d_fire ≥ 15 m)",
        fc="#ebf5fb", ec="#2471a3", title_size=8.4, body_size=7.1
    )

    draw_box(
        ax, 0.533, 0.435, 0.198, 0.235,
        "Modelling & Control\n(PX4 Flight Controller)",
        "6-DOF Rigid-Body Model\nCascaded PID (Pos→Att→Rate)\nWind-Gust Feedforward\n±15° Tilt & Anti-Windup\nMotor Mixing Allocation",
        fc="#f5eef8", ec="#8e44ad", title_size=8.4, body_size=7.1
    )

    draw_box(
        ax, 0.768, 0.435, 0.168, 0.235,
        "Hardware Platform\n& Actuators",
        "4.5 kg Carbon Airframe\nBLDC Motors + ESCs\n6S 16Ah LiPo (40 min)\nADS-B In Receiver\nFireproof Battery Case",
        fc="#fef5e7", ec="#d35400", title_size=8.4, body_size=7.1
    )

    # Row 2 inside UAV Node: Perception / Edge AI & Positioning / SLAM
    draw_box(
        ax, 0.038, 0.200, 0.432, 0.175,
        "Edge AI Perception Module (Jetson Orin Nano + TensorRT FP16)",
        "Dual EO / LWIR Thermal Gimbal → YOLOv8n Fire & Smoke Detector (>35 FPS)\n3-Frame Temporal + Thermal ΔT Cross-Check (Fog/Cloud False-Alarm Rejection)",
        fc="#fdedec", ec="#cb4335", title_size=8.3, body_size=7.2
    )

    draw_box(
        ax, 0.525, 0.200, 0.411, 0.175,
        "Positioning, EKF State Estimation & Ray–DEM Geolocation",
        "RTK-GNSS + 9-DOF IMU + Barometer/Laser Altimeter → EKF 3D Pose (p, R)\nCamera Intrinsics K + HK DEM Ray Intersection → 3D Fire Coords (Lat, Lon, Alt)",
        fc="#eafaf1", ec="#229954", title_size=8.3, body_size=7.2
    )

    # --- Bottom Band: Peer Swarm Nodes & Safety Compliance ---
    draw_box(
        ax, 0.02, 0.025, 0.465, 0.112,
        "Peer Swarm Nodes (UAV-2, UAV-3, UAV-4 via Decentralized Mesh)",
        "Asynchronous B-Spline Trajectory Exchange & Peer Heartbeat Sync\nSelf-Healing Sector Reallocation During Low-Battery Relay",
        fc="#fef9e7", ec="#b7950b", title_size=8.2, body_size=7.1
    )
    draw_box(
        ax, 0.515, 0.025, 0.465, 0.112,
        "Hong Kong Safety & Regulatory Safeguards (Cap. 448G & LAE Sandbox)",
        "CAD eSUA Cat A2 Registration • TLB LAE Regulatory Sandbox (BVLOS/Swarm)\nADS-B Manned Helicopter Auto-Yield • PDPO Cap. 486 Edge Anonymization",
        fc="#f2f4f4", ec="#5d6d7e", title_size=8.2, body_size=7.1
    )

    # --- Arrows ---
    # Upper layer horizontal arrows
    draw_arrow(ax, (0.293, 0.842), (0.352, 0.842), "Risk Map", color="#2980b9", ly=0.022)
    draw_arrow(ax, (0.637, 0.842), (0.695, 0.842), "Fire GeoJSON", color="#c0392b", ly=0.022)

    # Upper <-> UAV Node vertical arrows (placed neatly in inter-band gap)
    draw_arrow(ax, (0.135, 0.790), (0.135, 0.670), "Mission / Override", color="#2980b9", lx=-0.062, ly=0.015)
    draw_arrow(ax, (0.420, 0.670), (0.420, 0.790), "B-Spline & Alert", color="#b7950b", lx=-0.060, ly=0.015)
    draw_arrow(ax, (0.560, 0.790), (0.560, 0.670), "Peer States", color="#b7950b", lx=0.048, ly=0.015)

    # Clean outside-right-margin routed arrow from Ray-DEM Geolocation up to GIS Digital Twin
    ax.plot([0.936, 0.974, 0.974, 0.960], [0.288, 0.288, 0.842, 0.842],
            color="#229954", lw=1.6, ls="--", zorder=5)
    draw_arrow(ax, (0.974, 0.842), (0.960, 0.842), "", color="#229954", lw=1.6)
    ax.text(
        0.974, 0.565, "3D Fire\nCoords",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#229954",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#229954", lw=0.6, alpha=0.95),
        zorder=7
    )

    # Main horizontal pipeline inside UAV Node
    draw_arrow(ax, (0.233, 0.552), (0.272, 0.552), "Mode", color="#16a085", ly=0.022)
    draw_arrow(ax, (0.494, 0.552), (0.533, 0.552), "Ref Traj", color="#2471a3", ly=0.022)
    draw_arrow(ax, (0.731, 0.552), (0.768, 0.552), "PWM", color="#8e44ad", ly=0.022)

    # Vertical feedback arrows between Row 1 and Row 2 inside UAV Node
    draw_arrow(ax, (0.852, 0.435), (0.852, 0.375), "IMU / GNSS", color="#d35400", lx=0.046)
    draw_arrow(ax, (0.470, 0.288), (0.525, 0.288), "BBox\n(u,v)", color="#cb4335", ly=0.002, fontsize=6.8)
    draw_arrow(ax, (0.632, 0.375), (0.632, 0.435), "EKF State", color="#229954", lx=-0.045)
    draw_arrow(ax, (0.355, 0.375), (0.355, 0.435), "Fire Trigger", color="#cb4335", lx=0.048)
    draw_arrow(ax, (0.135, 0.375), (0.135, 0.435), "Alert", color="#cb4335", lx=-0.030)

    # Peer swarm bidirectional arrows at bottom
    draw_arrow(ax, (0.235, 0.137), (0.235, 0.175), "", color="#b7950b")
    draw_arrow(ax, (0.295, 0.175), (0.295, 0.137), "Mesh Sync", color="#b7950b", lx=0.048)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved polished architecture diagram to {out_path}")


if __name__ == "__main__":
    main()
