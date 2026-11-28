#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco>=4.0.1",
#   "av",
#   "numpy",
#   "Pillow",
#   "matplotlib",
#   "absl-py",
# ]
# ///
"""
Filament PBR (mjrf) Studio Hero Close-Up & 1-to-1 Annotated Blueprint Renderer (Figure 3.2).

Uses MuJoCo 4.x Filament PBR (`render_showcase_shot.render_filament_still`) with softbox IBL,
4-point studio lighting, ACES tone mapping, and SSAO on the audited SimReady UAV asset
(`assets/hk_hillfire_uav/model.xml`) to produce:
  - outputs/mujoco_uav_closeup.png              (1920x1080 Filament PBR hero Front-3/4 still)
  - outputs/mujoco_uav_annotated_blueprint.png  (300 DPI 2-panel 1-to-1 Table 3.1 hardware blueprint)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

from absl import flags
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

flags.FLAGS(["render_pbr_blueprint"])

_ROBOTICS_SHOWCASE_DIR = Path("/Users/zhou/.gemini/config/plugins/robotics/skills/mujoco-showcase-shot/scripts")
if str(_ROBOTICS_SHOWCASE_DIR) not in sys.path:
    sys.path.insert(0, str(_ROBOTICS_SHOWCASE_DIR))
import render_showcase_shot as rss  # noqa: E402


WIDTH, HEIGHT = 1920, 1080
FOVY_DEG = 40.0


def project_world_to_pixel(lookat: np.ndarray, distance: float, azimuth_deg: float, elevation_deg: float,
                           pt_world: np.ndarray, width: int = WIDTH, height: int = HEIGHT,
                           fovy_deg: float = FOVY_DEG) -> tuple[float, float]:
    """Exact pinhole projection matching MuJoCo free camera (azimuth, elevation, distance, lookat)."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    forward = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=float)
    cam_pos = np.asarray(lookat, dtype=float) - distance * forward
    up_world = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(forward, up_world)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    rel = np.asarray(pt_world, dtype=float) - cam_pos
    zc = float(np.dot(rel, forward))
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))

    fy = 0.5 * height / math.tan(0.5 * math.radians(fovy_deg))
    u = 0.5 * width + fy * (xc / zc)
    v = 0.5 * height - fy * (yc / zc)
    return (u, v)


def main():
    base_dir = Path(__file__).resolve().parent
    asset_xml = base_dir / "assets" / "hk_hillfire_uav" / "model.xml"
    out_dir = base_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dynamic showcase pose: gimbal pitched slightly downward (+0.22 rad) and rotors splayed cleanly
    qpos_pose = {
        "gimbal_roll_joint": 0.0,
        "gimbal_pitch_joint": 0.22,
        "rotor_fl_spin_joint": 0.65,
        "rotor_fr_spin_joint": -0.55,
        "rotor_rl_spin_joint": -0.75,
        "rotor_rr_spin_joint": 0.45,
    }

    # Exact studio camera views matching our 3D->2D projection math
    lookat_pt = [0.0, 0.0, 0.175]
    front_cam = {"azimuth": -142.0, "elevation": -19.0, "distance": 0.96, "lookat": lookat_pt, "qpos": qpos_pose, "mode": "visual"}
    rear_cam = {"azimuth": 38.0, "elevation": -23.0, "distance": 0.96, "lookat": lookat_pt, "qpos": qpos_pose, "mode": "visual"}

    frames = rss.render_filament_still(
        str(asset_xml),
        [front_cam, rear_cam],
        width=WIDTH,
        height=HEIGHT,
        fovy=FOVY_DEG,
        white_bg=False,
        show_plinth=True,
    )
    img_front, img_rear = frames[0], frames[1]
    Image.fromarray(img_front).save(out_dir / "mujoco_uav_closeup.png")

    # Compute exact 3D geom world positions in the identical SimReady model & qpos
    model = mujoco.MjModel.from_xml_path(str(asset_xml))
    data = mujoco.MjData(model)
    for jname, val in qpos_pose.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    def gpx(cam_cfg: dict, geom_name: str, offset=(0.0, 0.0, 0.0)):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        pt = data.geom_xpos[gid] + np.asarray(offset, dtype=float)
        return project_world_to_pixel(
            np.asarray(cam_cfg["lookat"]), cam_cfg["distance"],
            cam_cfg["azimuth"], cam_cfg["elevation"], pt,
        )

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=300)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.03, wspace=0.035)
    fig.suptitle(
        "1-to-1 Hardware Correspondence: Audited SimReady 4.50 kg / 650 mm Carbon X4 UAV (Filament PBR, Table 3.1)",
        fontsize=12.2, fontweight="bold", color="#1a252f", y=0.96,
    )

    def annotate_pt(ax, text, xy, xytext, color="#1a252f", bg="#ffffff"):
        ax.annotate(
            text, xy=xy, xytext=xytext,
            fontsize=7.6, fontweight="bold", color=color, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=color, lw=1.25, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.48", color=color, lw=1.6),
            zorder=10,
        )

    ax0 = axes[0]
    ax0.imshow(img_front)
    ax0.set_title("(a) Front-3/4 Filament PBR: Avionics, Dual EO/LWIR Gimbal, RTK-GNSS & ADS-B", fontsize=9.8, fontweight="bold", pad=6)
    ax0.axis("off")

    annotate_pt(ax0, "ADS-B In Receiver\n(1090 MHz Whip)", gpx(front_cam, "adsb_receiver_visual", (0, 0, 0.035)), (320, 115), "#b03a2e", "#fdedec")
    annotate_pt(ax0, "Pixhawk / PX4 Cube\n(9-DOF IMU + Baro)", gpx(front_cam, "px4_cube_visual"), (860, 110), "#6c3483", "#f5eef8")
    annotate_pt(ax0, "RTK-GNSS Radome\n(Dual-Band Mast)", gpx(front_cam, "rtk_dome_visual"), (1440, 115), "#1b4f72", "#eaf2f8")
    annotate_pt(ax0, "Vented BLDC Motor +\nTwisted NACA Prop", gpx(front_cam, "motor_rl_bell_visual"), (1640, 320), "#2c3e50", "#f4f6f7")
    annotate_pt(ax0, "40A FOC ESC +\n7-Fin Al Heatsink", gpx(front_cam, "arm_rl_esc_visual"), (1640, 620), "#2c3e50", "#f4f6f7")
    annotate_pt(ax0, "4G/5G Modem &\nPaddle Antenna", gpx(front_cam, "cellular_modem_visual", (0, -0.018, 0.042)), (250, 340), "#1f618d", "#ebf5fb")
    annotate_pt(ax0, "2-Axis Stabilized Gimbal\n(EO Zoom + LWIR Thermal)", gpx(front_cam, "gimbal_turret_visual"), (370, 945), "#b9770e", "#fef9e7")
    annotate_pt(ax0, "Fireproof 6S 16Ah LiPo\n(Ribbed Case + Straps)", gpx(front_cam, "battery_hardcase_visual", (0.04, -0.02, -0.01)), (990, 955), "#ba4a00", "#fef5e7")
    annotate_pt(ax0, "Laser Altimeter Pod\n(MuJoCo <rangefinder>)", gpx(front_cam, "lidar_pod_visual", (0, 0, -0.015)), (1580, 910), "#117a65", "#e8f8f5")

    ax1 = axes[1]
    ax1.imshow(img_rear)
    ax1.set_title("(b) Rear-3/4 Filament PBR: Jetson Orin Nano, Ad-Hoc Mesh MIMO & 4-Motor Sites", fontsize=9.8, fontweight="bold", pad=6)
    ax1.axis("off")

    annotate_pt(ax1, "RTK-GNSS Radome\n(EKF Positioning)", gpx(rear_cam, "rtk_dome_visual"), (420, 115), "#1b4f72", "#eaf2f8")
    annotate_pt(ax1, "NVIDIA Jetson Orin Nano\n(11-Fin Heatsink + Fan)", gpx(rear_cam, "jetson_heatsink_visual"), (990, 110), "#1e8449", "#eafaf1")
    annotate_pt(ax1, "Ad-Hoc Mesh Radio\n(Dual MIMO Dipoles)", gpx(rear_cam, "mesh_radio_visual", (-0.02, 0, 0.04)), (1560, 165), "#b7950b", "#fef9e7")
    annotate_pt(ax1, "4x Individual Motor\nThrust Sites (0–24 N)", gpx(rear_cam, "motor_fr_bell_visual"), (1640, 560), "#2c3e50", "#f4f6f7")
    annotate_pt(ax1, "650 mm Chamfered\nCarbon Frame & PDB", gpx(rear_cam, "central_pdb_visual"), (265, 455), "#2c3e50", "#f4f6f7")
    annotate_pt(ax1, "Fireproof 6S 16Ah LiPo\n+ XT90 & SoC Gauge", gpx(rear_cam, "battery_hardcase_visual"), (385, 920), "#ba4a00", "#fef5e7")
    annotate_pt(ax1, "Carbon T-Skid Gear\n(Multi-Part Colliders)", gpx(rear_cam, "skid_right_tube_visual", (0.05, 0.0, 0.0)), (1525, 925), "#2c3e50", "#f4f6f7")

    fig.savefig(out_dir / "mujoco_uav_annotated_blueprint.png", dpi=300)
    plt.close(fig)
    print("Saved Filament PBR hero close-up & 1-to-1 blueprint in:", out_dir)


if __name__ == "__main__":
    main()
