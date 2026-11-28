#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mujoco>=4.0.1",
#   "av",
#   "numpy",
#   "Pillow",
#   "matplotlib",
#   "imageio[ffmpeg]",
#   "absl-py",
# ]
# ///
"""
Filament PBR (mjrf) Staged 3D Exploded-View Disassembly & Subsystem Breakdown Video + Poster
for the ROSE5770 Section 3 Industrial 4.50 kg / 650 mm Hill-Fire UAV.

Builds a self-contained articulated exploded-view MJCF (`assets/hk_hillfire_uav_exploded/model.xml`)
where all 6 Table 3.1 hardware subsystems (15 mechanical subassemblies across 42 watertight CAD meshes
and 14 multi-layer PBR texture maps) glide smoothly along engineered 3D explosion vectors via native
MuJoCo `<joint type="slide">` + `<joint type="hinge">` kinematics, rendered in MuJoCo 4.x Filament PBR
(`mjrf`) with studio softbox IBL, ACES tone mapping, SSAO, live 3D->2D projected callout pointers,
and glassmorphic engineering spec cards.

Outputs (in `section3_system_design/mujoco_sim/outputs/`):
  - mujoco_uav_exploded_breakdown.mp4  (1280x720 @ 30 FPS ~26.5 s staged teardown + magnetic reassembly)
  - mujoco_uav_exploded_poster.png     (300 DPI 2x3 6-subsystem presentation breakdown poster)
  - mujoco_uav_exploded_preview.png    (8-frame director keyframe proof sheet)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import sys

from absl import flags
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Parse absl flags cleanly before importing render_showcase_shot
flags.FLAGS(["render_exploded_breakdown"])

_THIS_DIR = Path(__file__).resolve().parent
_ROBOTICS_SHOWCASE_DIR = Path("/Users/zhou/.gemini/config/plugins/robotics/skills/mujoco-showcase-shot/scripts")
for p in (str(_THIS_DIR), str(_ROBOTICS_SHOWCASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import render_showcase_shot as rss  # noqa: E402
from build_mjcf import MESH_NAMES, SIMREADY_Z_OFFSET, _pbr_textures_and_materials_xml  # noqa: E402


WIDTH, HEIGHT = 1280, 720
FPS = 30
FOVY_DEG = 38.0


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def smootherstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def lerp_angle_deg(a0: float, a1: float, u: float) -> float:
    diff = (a1 - a0 + 180.0) % 360.0 - 180.0
    return a0 + diff * u


def _norm_axis(ax: tuple[float, float, float]) -> str:
    v = np.asarray(ax, dtype=float)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    return f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"


# ---------------------------------------------------------------------------
# 1. Build Self-Contained Articulated Exploded-View PBR MJCF
# ---------------------------------------------------------------------------
def build_exploded_uav_asset(base_dir: Path) -> Path:
    """
    Create `assets/hk_hillfire_uav_exploded/` with 15 slide joints + 6 mechanical hinge joints
    so all 6 Table 3.1 subsystems smoothly separate in 3D space above the studio plinth.
    """
    src_dir = base_dir / "assets" / "hk_hillfire_uav"
    dst_dir = base_dir / "assets" / "hk_hillfire_uav_exploded"
    (dst_dir / "meshes").mkdir(parents=True, exist_ok=True)
    (dst_dir / "textures").mkdir(parents=True, exist_ok=True)

    for f in (src_dir / "meshes").glob("*.obj"):
        shutil.copy2(f, dst_dir / "meshes" / f.name)
    for f in (src_dir / "textures").glob("*.png"):
        shutil.copy2(f, dst_dir / "textures" / f.name)

    z0 = SIMREADY_Z_OFFSET
    arm = 0.23
    pi_rad = f"{math.pi:.6f}"
    half_pi = f"{0.5 * math.pi:.6f}"
    neg_half_pi = f"{-0.5 * math.pi:.6f}"
    dip_l_r = f"{math.radians(-22.0):.6f} {math.radians(-20.0):.6f} 0"
    dip_r_r = f"{math.radians(22.0):.6f} {math.radians(-20.0):.6f} 0"

    mesh_lines = "\n".join(
        f'    <mesh name="{name}_vis" file="{name}.obj" inertia="shell"/>'
        for name in MESH_NAMES
    )

    # Core standoffs (remain attached to bottom deck + PDB core)
    standoffs_core = []
    top_bolts = []
    for k in range(8):
        ang = math.radians(22.5 + 45.0 * k)
        sx = 0.112 * math.cos(ang)
        sy = 0.112 * math.sin(ang)
        standoffs_core.append(
            f'        <geom name="deck_standoff_{k}_visual" class="visual" type="cylinder" '
            f'pos="{sx:.4f} {sy:.4f} {0.027+z0:.4f}" size="0.0052 0.022" material="brushed_alu_mat"/>'
        )
        top_bolts.append(
            f'          <geom name="deck_bolt_{k}_visual" class="visual" type="cylinder" '
            f'pos="{sx:.4f} {sy:.4f} {0.058+z0:.4f}" size="0.0042 0.0016" material="cnc_alu"/>'
        )
    b_idx = 0
    for deg in (45.0, 135.0, -135.0, -45.0):
        rad = math.radians(deg)
        for off in (-0.016, 0.016):
            bx = 0.136 * math.cos(rad) - off * math.sin(rad)
            by = 0.136 * math.sin(rad) + off * math.cos(rad)
            top_bolts.append(
                f'          <geom name="arm_lug_bolt_{b_idx}_visual" class="visual" type="cylinder" '
                f'pos="{bx:.4f} {by:.4f} {0.058+z0:.4f}" size="0.0036 0.0014" material="cnc_alu"/>'
            )
            b_idx += 1

    # PX4 & Gimbal dampers
    px4_dampers, gimbal_dampers = [], []
    d_idx = 0
    for dx in (-1, 1):
        for dy in (-1, 1):
            px4_dampers.append(
                f'          <geom name="px4_damper_{d_idx}_visual" class="visual" type="cylinder" '
                f'pos="{0.044 + dx*0.022:.4f} {dy*0.018:.4f} {0.060+z0:.4f}" size="0.0055 0.0040" material="px4_orange"/>'
            )
            gimbal_dampers.append(
                f'          <geom name="gimbal_damper_{d_idx}_visual" class="visual" type="mesh" mesh="gimbal_damper_vis" '
                f'pos="{0.122 + dx*0.022:.4f} {dy*0.022:.4f} {-0.0105+z0:.4f}" material="rubber_black"/>'
            )
            d_idx += 1

    batt_soc_leds = [
        f'          <geom name="battery_soc_led_{bk}_visual" class="visual" type="box" '
        f'pos="-0.1065 {-0.015 + bk*0.010:.4f} {-0.036+z0:.4f}" size="0.0015 0.0032 0.0022" material="led_green"/>'
        for bk in range(4)
    ]

    # 4 Radially Explodable Arm + ESC + BLDC Motor + Lifting Propeller Groups
    arm_specs = [
        ("fl", +arm, +arm, +45.0,  "ccw", "led_green", (+1.0, +1.0, 0.0)),
        ("fr", +arm, -arm, -45.0,  "cw",  "led_red",   (+1.0, -1.0, 0.0)),
        ("rl", -arm, +arm, +135.0, "cw",  "led_blue",  (-1.0, +1.0, 0.0)),
        ("rr", -arm, -arm, -135.0, "ccw", "led_blue",  (-1.0, -1.0, 0.0)),
    ]
    arms_xml = []
    for tag, mx, my, deg, spin_tag, led_mat, dir_xyz in arm_specs:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = 0.44 * mx, 0.44 * my
        ex, ey = 0.67 * mx, 0.67 * my
        kx = cx - 0.018 * sa
        ky = cy + 0.018 * ca
        ax_str = _norm_axis(dir_xyz)
        arms_xml.append(f"""
        <!-- Arm {tag} Subassembly (slides radially outward along {deg:+.0f} deg) -->
        <body name="exp_arm_{tag}" pos="0 0 0">
          <inertial pos="{0.65*mx:.4f} {0.65*my:.4f} {0.03+z0:.4f}" mass="0.20" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_arm_{tag}" type="slide" axis="{ax_str}" range="0 0.25"/>
          <geom name="arm_{tag}_boom_visual" class="visual" type="capsule"
                fromto="{0.26*mx:.4f} {0.26*my:.4f} {0.023+z0:.4f} {0.97*mx:.4f} {0.97*my:.4f} {0.025+z0:.4f}"
                size="0.0125" material="carbon_weave"/>
          <geom name="arm_{tag}_folding_clamp_visual" class="visual" type="mesh" mesh="folding_clamp_vis"
                pos="{cx:.4f} {cy:.4f} {0.024+z0:.4f}" euler="0 0 {rad:.6f}" material="cnc_red"/>
          <geom name="arm_{tag}_clamp_knob_visual" class="visual" type="mesh" mesh="clamp_knob_vis"
                pos="{kx:.4f} {ky:.4f} {0.024+z0:.4f}" euler="0 0 {rad:.6f}" material="brushed_alu_mat"/>
          <geom name="arm_{tag}_esc_visual" class="visual" type="mesh" mesh="esc_housing_vis"
                pos="{ex:.4f} {ey:.4f} {0.024+z0:.4f}" euler="0 0 {rad:.6f}" material="esc_body"/>
          <geom name="arm_{tag}_esc_heatsink_visual" class="visual" type="mesh" mesh="esc_heatsink_vis"
                pos="{ex:.4f} {ey:.4f} {0.035+z0:.4f}" euler="0 0 {rad:.6f}" material="brushed_alu_mat"/>
          <geom name="arm_{tag}_cable_conduit_visual" class="visual" type="capsule"
                fromto="{0.44*mx:.4f} {0.44*my:.4f} {0.011+z0:.4f} {0.93*mx:.4f} {0.93*my:.4f} {0.014+z0:.4f}"
                size="0.0028" material="rubber_black"/>
          <geom name="arm_{tag}_esc_led_visual" class="visual" type="sphere"
                pos="{ex - 0.016*sa:.4f} {ey + 0.016*ca:.4f} {0.026+z0:.4f}" size="0.0028" material="led_green"/>
          <geom name="motor_{tag}_mount_visual" class="visual" type="mesh" mesh="motor_mount_base_vis"
                pos="{mx:.4f} {my:.4f} {0.025+z0:.4f}" euler="0 0 {rad:.6f}" material="carbon_weave"/>
          <geom name="motor_{tag}_stator_visual" class="visual" type="mesh" mesh="motor_stator_vis"
                pos="{mx:.4f} {my:.4f} {0.032+z0:.4f}" material="copper_coil"/>
          <geom name="motor_{tag}_bell_visual" class="visual" type="mesh" mesh="motor_bell_vis"
                pos="{mx:.4f} {my:.4f} {0.039+z0:.4f}" material="gunmetal"/>
          <geom name="motor_{tag}_spinner_visual" class="visual" type="mesh" mesh="motor_spinner_vis"
                pos="{mx:.4f} {my:.4f} {0.064+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="motor_{tag}_led_bezel_visual" class="visual" type="cylinder"
                pos="{mx:.4f} {my:.4f} {0.014+z0:.4f}" size="0.0115 0.0035" material="gunmetal"/>
          <geom name="motor_{tag}_nav_led_visual" class="visual" type="sphere"
                pos="{mx:.4f} {my:.4f} {0.010+z0:.4f}" size="0.0092" material="{led_mat}"/>

          <!-- Rotor lifts +Z above motor bell AND spins smoothly! -->
          <body name="rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.062+z0:.4f}">
            <inertial pos="0 0 0" mass="0.005" diaginertia="2e-6 2e-6 4e-6"/>
            <joint name="slide_prop_{tag}" type="slide" axis="0 0 1" range="0 0.20"/>
            <joint name="rotor_{tag}_spin_joint" type="hinge" axis="0 0 1"/>
            <geom name="rotor_{tag}_blade_visual" class="visual" type="mesh"
                  mesh="propeller_{spin_tag}_vis" material="prop_carbon"/>
            <geom name="rotor_{tag}_tip_visual" class="visual" type="mesh"
                  mesh="prop_tip_{spin_tag}_vis" material="prop_tip_yellow"/>
            <geom name="rotor_{tag}_bolt_p_visual" class="visual" type="cylinder"
                  pos="0.016 0 0.006" size="0.0030 0.0018" material="cnc_alu"/>
            <geom name="rotor_{tag}_bolt_n_visual" class="visual" type="cylinder"
                  pos="-0.016 0 0.006" size="0.0030 0.0018" material="cnc_alu"/>
          </body>
        </body>""")

    xml = f"""<mujoco model="hk_hillfire_uav_exploded">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <default>
    <default class="hk_hillfire_uav_exploded">
      <default class="visual">
        <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="0" conaffinity="0" rgba="0.20 0.75 0.35 0.45"/>
      </default>
    </default>
  </default>

  <asset>
{_pbr_textures_and_materials_xml(tex_prefix="", include_uav_accents=False, for_opengl_317=False)}

    <!-- 42 Watertight Aerospace CAD Visual Meshes -->
{mesh_lines}
  </asset>

  <worldbody>
    <body name="hk_hillfire_uav_exploded" childclass="hk_hillfire_uav_exploded">
      <inertial pos="0 0 0.18" mass="1.0" diaginertia="0.02 0.02 0.04"/>

      <!-- Main Levitation Lift Frame (lifts entire drone +0.23 m above plinth before downward parts detach!) -->
      <body name="uav_lift_core" pos="0 0 0">
        <inertial pos="0 0 0.18" mass="1.4" diaginertia="0.02 0.02 0.04"/>
        <joint name="uav_pedestal_lift" type="slide" axis="0 0 1" range="0 0.40"/>

        <!-- CORE ANCHOR: Bottom Structural Carbon Deck + Gold-Trace Central PDB + 8 CNC Standoffs -->
        <geom name="chassis_plate_bot_visual" class="visual" type="mesh" mesh="chassis_plate_bot_vis"
              pos="0 0 {0.002+z0:.4f}" material="carbon_weave"/>
        <geom name="central_pdb_visual" class="visual" type="box"
              pos="0 0 {0.015+z0:.4f}" size="0.070 0.068 0.0038" material="pcb_trace_mat"/>
{chr(10).join(standoffs_core)}

        <!-- BATCH 1a: Vented Inter-Deck Side Cowling Frame -->
        <body name="exp_side_cowls" pos="0 0 0">
          <inertial pos="0 0 {0.027+z0:.4f}" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_side_cowls" type="slide" axis="0 0 1" range="0 0.15"/>
          <geom name="fuselage_side_cowls_visual" class="visual" type="mesh" mesh="fuselage_side_cowls_vis"
                pos="0 0 {z0:.4f}" material="gunmetal"/>
        </body>

        <!-- BATCH 1b: Upper Carbon Avionics Deck + Blue Perimeter Accent Trim + Rollcage + Hex Bolts -->
        <body name="exp_top_deck" pos="0 0 0">
          <inertial pos="0 0 {0.055+z0:.4f}" mass="0.22" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_top_deck" type="slide" axis="0 0 1" range="0 0.25"/>
          <geom name="chassis_plate_top_visual" class="visual" type="mesh" mesh="chassis_plate_top_vis"
                pos="0 0 {0.052+z0:.4f}" material="carbon_weave"/>
          <geom name="chassis_accent_trim_visual" class="visual" type="mesh" mesh="chassis_accent_trim_vis"
                pos="0 0 {0.049+z0:.4f}" material="accent_blue"/>
          <geom name="avionics_rollcage_visual" class="visual" type="mesh" mesh="avionics_rollcage_vis"
                pos="0 0 {z0:.4f}" material="gunmetal"/>
{chr(10).join(top_bolts)}
        </body>

        <!-- BATCH 1c: Reinforced Carbon T-Skid Landing Gear -->
        <body name="exp_landing_gear" pos="0 0 0">
          <inertial pos="0 0 0.06" mass="0.12" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_landing_gear" type="slide" axis="0 0 -1" range="0 0.30"/>
          <geom name="skid_left_mount_rear_visual" class="visual" type="box"
                pos="-0.068 0.082 {-0.003+z0:.4f}" size="0.012 0.011 0.008" material="brushed_alu_mat"/>
          <geom name="skid_left_mount_front_visual" class="visual" type="box"
                pos="0.068 0.082 {-0.003+z0:.4f}" size="0.012 0.011 0.008" material="brushed_alu_mat"/>
          <geom name="skid_left_leg_rear_visual" class="visual" type="capsule"
                fromto="-0.068 0.082 {z0:.4f} -0.098 0.132 {-0.162+z0:.4f}" size="0.0072" material="carbon_weave"/>
          <geom name="skid_left_leg_front_visual" class="visual" type="capsule"
                fromto="0.068 0.082 {z0:.4f} 0.098 0.132 {-0.162+z0:.4f}" size="0.0072" material="carbon_weave"/>
          <geom name="skid_left_brace_visual" class="visual" type="capsule"
                fromto="-0.084 0.109 {-0.086+z0:.4f} 0.084 0.109 {-0.086+z0:.4f}" size="0.0044" material="carbon_weave"/>
          <geom name="skid_left_tube_visual" class="visual" type="capsule"
                fromto="-0.165 0.132 {-0.165+z0:.4f} 0.165 0.132 {-0.165+z0:.4f}" size="0.0092" material="carbon_weave"/>
          <geom name="skid_left_tjoint_rear_visual" class="visual" type="mesh" mesh="skid_tjoint_vis"
                pos="-0.098 0.132 {-0.165+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="skid_left_tjoint_front_visual" class="visual" type="mesh" mesh="skid_tjoint_vis"
                pos="0.098 0.132 {-0.165+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="skid_left_foot_front_visual" class="visual" type="mesh" mesh="skid_foot_vis"
                pos="0.164 0.132 {-0.165+z0:.4f}" material="rubber_black"/>
          <geom name="skid_left_foot_rear_visual" class="visual" type="mesh" mesh="skid_foot_vis"
                pos="-0.164 0.132 {-0.165+z0:.4f}" euler="0 0 {pi_rad}" material="rubber_black"/>

          <geom name="skid_right_mount_rear_visual" class="visual" type="box"
                pos="-0.068 -0.082 {-0.003+z0:.4f}" size="0.012 0.011 0.008" material="brushed_alu_mat"/>
          <geom name="skid_right_mount_front_visual" class="visual" type="box"
                pos="0.068 -0.082 {-0.003+z0:.4f}" size="0.012 0.011 0.008" material="brushed_alu_mat"/>
          <geom name="skid_right_leg_rear_visual" class="visual" type="capsule"
                fromto="-0.068 -0.082 {z0:.4f} -0.098 -0.132 {-0.162+z0:.4f}" size="0.0072" material="carbon_weave"/>
          <geom name="skid_right_leg_front_visual" class="visual" type="capsule"
                fromto="0.068 -0.082 {z0:.4f} 0.098 -0.132 {-0.162+z0:.4f}" size="0.0072" material="carbon_weave"/>
          <geom name="skid_right_brace_visual" class="visual" type="capsule"
                fromto="-0.084 -0.109 {-0.086+z0:.4f} 0.084 -0.109 {-0.086+z0:.4f}" size="0.0044" material="carbon_weave"/>
          <geom name="skid_right_tube_visual" class="visual" type="capsule"
                fromto="-0.165 -0.132 {-0.165+z0:.4f} 0.165 -0.132 {-0.165+z0:.4f}" size="0.0092" material="carbon_weave"/>
          <geom name="skid_right_tjoint_rear_visual" class="visual" type="mesh" mesh="skid_tjoint_vis"
                pos="-0.098 -0.132 {-0.165+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="skid_right_tjoint_front_visual" class="visual" type="mesh" mesh="skid_tjoint_vis"
                pos="0.098 -0.132 {-0.165+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="skid_right_foot_front_visual" class="visual" type="mesh" mesh="skid_foot_vis"
                pos="0.164 -0.132 {-0.165+z0:.4f}" material="rubber_black"/>
          <geom name="skid_right_foot_rear_visual" class="visual" type="mesh" mesh="skid_foot_vis"
                pos="-0.164 -0.132 {-0.165+z0:.4f}" euler="0 0 {pi_rad}" material="rubber_black"/>
        </body>

        <!-- BATCH 2a: 4x Arms, Folding Clamps, 40A FOC ESCs, Vented BLDC Motors & Twisted NACA Props -->
{"".join(arms_xml)}

        <!-- BATCH 2b: Rugged Fireproof 6S 16,000 mAh Smart LiPo Pack -->
        <body name="exp_battery" pos="0 0 0">
          <inertial pos="-0.02 0 {-0.046+z0:.4f}" mass="1.45" diaginertia="2e-3 2e-3 2e-3"/>
          <joint name="slide_battery" type="slide" axis="0 0 -1" range="0 0.25"/>
          <geom name="battery_tray_visual" class="visual" type="box"
                pos="-0.020 0 {-0.010+z0:.4f}" size="0.088 0.048 0.0038" material="carbon_weave"/>
          <geom name="battery_hardcase_visual" class="visual" type="mesh" mesh="battery_hardcase_vis"
                pos="-0.020 0 {-0.046+z0:.4f}" material="fireproof_case"/>
          <geom name="battery_strap_rear_visual" class="visual" type="box"
                pos="-0.054 0 {-0.046+z0:.4f}" size="0.0115 0.0478 0.0338" material="rubber_black"/>
          <geom name="battery_strap_front_visual" class="visual" type="box"
                pos="0.014 0 {-0.046+z0:.4f}" size="0.0115 0.0478 0.0338" material="rubber_black"/>
          <geom name="battery_buckle_rear_visual" class="visual" type="box"
                pos="-0.054 -0.0485 {-0.046+z0:.4f}" size="0.013 0.0025 0.011" material="brushed_alu_mat"/>
          <geom name="battery_buckle_front_visual" class="visual" type="box"
                pos="0.014 -0.0485 {-0.046+z0:.4f}" size="0.013 0.0025 0.011" material="brushed_alu_mat"/>
          <geom name="battery_latch_visual" class="visual" type="box"
                pos="-0.106 0 {-0.054+z0:.4f}" size="0.0045 0.020 0.011" material="brushed_alu_mat"/>
{chr(10).join(batt_soc_leds)}
          <geom name="battery_xt90_visual" class="visual" type="box"
                pos="-0.075 0.048 {-0.026+z0:.4f}" size="0.0095 0.0072 0.0062" material="xt90_yellow"/>
          <geom name="battery_cables_visual" class="visual" type="mesh" mesh="battery_cables_vis"
                pos="0 0 {z0:.4f}" material="rubber_black"/>
        </body>

        <!-- BATCH 3a: Flight Controller (Vibration-Damped Pixhawk / PX4 Cube) -->
        <body name="exp_px4" pos="0 0 0">
          <inertial pos="0.044 0 {0.076+z0:.4f}" mass="0.12" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_px4" type="slide" axis="{_norm_axis((0.32, 0.0, 0.95))}" range="0 0.30"/>
{chr(10).join(px4_dampers)}
          <geom name="px4_carrier_visual" class="visual" type="mesh" mesh="px4_carrier_vis"
                pos="0.044 0 {0.066+z0:.4f}" material="pcb_blue"/>
          <geom name="px4_cube_visual" class="visual" type="mesh" mesh="px4_cube_case_vis"
                pos="0.044 0 {0.080+z0:.4f}" material="px4_case"/>
          <geom name="px4_orange_collar_visual" class="visual" type="box"
                pos="0.044 0 {0.0935+z0:.4f}" size="0.012 0.012 0.0008" material="px4_orange"/>
          <geom name="px4_status_led_visual" class="visual" type="box"
                pos="0.0665 0 {0.080+z0:.4f}" size="0.0018 0.009 0.0028" material="led_green"/>
        </body>

        <!-- BATCH 3b: Edge AI Compute (NVIDIA Jetson Orin Nano + 11-Fin Heatsink + 7-Blade Fan) -->
        <body name="exp_jetson" pos="0 0 0">
          <inertial pos="-0.048 0 {0.075+z0:.4f}" mass="0.18" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_jetson" type="slide" axis="{_norm_axis((-0.36, 0.0, 0.93))}" range="0 0.30"/>
          <geom name="jetson_pcb_visual" class="visual" type="box"
                pos="-0.048 0 {0.065+z0:.4f}" size="0.041 0.033 0.0035" material="pcb_trace_mat"/>
          <geom name="jetson_heatsink_visual" class="visual" type="mesh" mesh="jetson_heatsink_vis"
                pos="-0.048 0 {0.074+z0:.4f}" material="gunmetal"/>
          <geom name="jetson_fan_blades_visual" class="visual" type="mesh" mesh="jetson_fan_blades_vis"
                pos="-0.048 0 {0.081+z0:.4f}" material="prop_carbon"/>
          <geom name="jetson_fan_ring_visual" class="visual" type="mesh" mesh="jetson_fan_ring_vis"
                pos="-0.048 0 {0.087+z0:.4f}" material="nvidia_green"/>
          <geom name="jetson_io_shield_visual" class="visual" type="box"
                pos="-0.086 0.012 {0.069+z0:.4f}" size="0.005 0.012 0.006" material="brushed_alu_mat"/>
          <geom name="jetson_standoff_fl_visual" class="visual" type="cylinder"
                pos="-0.014 0.027 {0.061+z0:.4f}" size="0.0028 0.0045" material="gold_lens"/>
          <geom name="jetson_standoff_fr_visual" class="visual" type="cylinder"
                pos="-0.014 -0.027 {0.061+z0:.4f}" size="0.0028 0.0045" material="gold_lens"/>
          <geom name="jetson_standoff_rl_visual" class="visual" type="cylinder"
                pos="-0.082 0.027 {0.061+z0:.4f}" size="0.0028 0.0045" material="gold_lens"/>
          <geom name="jetson_standoff_rr_visual" class="visual" type="cylinder"
                pos="-0.082 -0.027 {0.061+z0:.4f}" size="0.0028 0.0045" material="gold_lens"/>
        </body>

        <!-- BATCH 4: Articulated 2-Axis Dual EO Optical Zoom + LWIR Thermal Gimbal -->
        <body name="exp_gimbal" pos="0 0 0">
          <inertial pos="0.122 0 {-0.015+z0:.4f}" mass="0.03" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_gimbal" type="slide" axis="{_norm_axis((0.92, 0.0, -0.39))}" range="0 0.30"/>
          <geom name="gimbal_mount_top_visual" class="visual" type="mesh" mesh="gimbal_mount_plate_vis"
                pos="0.122 0 {-0.002+z0:.4f}" material="carbon_weave"/>
{chr(10).join(gimbal_dampers)}
          <geom name="gimbal_mount_bot_visual" class="visual" type="mesh" mesh="gimbal_mount_plate_vis"
                pos="0.122 0 {-0.019+z0:.4f}" material="carbon_weave"/>

          <body name="gimbal_roll" pos="0.122 0 {-0.036+z0:.4f}">
            <inertial pos="0 0 0" mass="0.04" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="gimbal_roll_joint" type="hinge" axis="1 0 0" range="-0.55 0.55"/>
            <geom name="gimbal_roll_motor_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
                  pos="-0.024 0 0.002" material="gunmetal"/>
            <geom name="gimbal_roll_yoke_visual" class="visual" type="mesh" mesh="gimbal_roll_yoke_vis"
                  pos="0 0 0" material="brushed_alu_mat"/>
            <geom name="gimbal_pitch_motor_left_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
                  pos="0.008 0.043 -0.024" euler="0 0 {half_pi}" material="gunmetal"/>
            <geom name="gimbal_pitch_motor_right_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
                  pos="0.008 -0.043 -0.024" euler="0 0 {neg_half_pi}" material="gunmetal"/>

            <body name="gimbal_pitch" pos="0.008 0 -0.024">
              <inertial pos="0 0 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>
              <joint name="gimbal_pitch_joint" type="hinge" axis="0 1 0" range="-0.35 1.15"/>
              <geom name="gimbal_turret_visual" class="visual" type="mesh" mesh="gimbal_pitch_turret_vis"
                    pos="0 0 0" material="gunmetal"/>
              <geom name="eo_lens_barrel_visual" class="visual" type="mesh" mesh="eo_lens_barrel_vis"
                    pos="0.031 0.0165 0" material="carbon_weave"/>
              <geom name="eo_lens_glass_visual" class="visual" type="mesh" mesh="eo_lens_glass_vis"
                    pos="0.031 0.0165 0" material="eo_sapphire"/>
              <geom name="lwir_lens_barrel_visual" class="visual" type="mesh" mesh="lwir_lens_barrel_vis"
                    pos="0.031 -0.0165 0" material="cnc_red"/>
              <geom name="lwir_lens_glass_visual" class="visual" type="mesh" mesh="lwir_lens_glass_vis"
                    pos="0.031 -0.0165 0" material="gold_lens"/>
            </body>
          </body>
        </body>

        <!-- BATCH 5a: Dual-Band RTK-GNSS Mast & Radome -->
        <body name="exp_rtk" pos="0 0 0">
          <inertial pos="0.012 0.068 {0.14+z0:.4f}" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_rtk" type="slide" axis="{_norm_axis((0.08, 0.45, 0.89))}" range="0 0.30"/>
          <geom name="rtk_mast_base_visual" class="visual" type="mesh" mesh="rtk_mast_base_vis"
                pos="0.012 0.068 {0.056+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="rtk_mast_rod_visual" class="visual" type="cylinder"
                pos="0.012 0.068 {0.118+z0:.4f}" size="0.0046 0.048" material="carbon_weave"/>
          <geom name="rtk_dome_visual" class="visual" type="mesh" mesh="rtk_dome_vis"
                pos="0.012 0.068 {0.172+z0:.4f}" material="rtk_white"/>
          <geom name="rtk_seam_ring_visual" class="visual" type="cylinder"
                pos="0.012 0.068 {0.173+z0:.4f}" size="0.0362 0.0010" material="gunmetal"/>
          <geom name="rtk_base_ring_visual" class="visual" type="cylinder"
                pos="0.012 0.068 {0.163+z0:.4f}" size="0.0335 0.0022" material="brushed_alu_mat"/>
          <geom name="rtk_led_ring_visual" class="visual" type="cylinder"
                pos="0.012 0.068 {0.166+z0:.4f}" size="0.0358 0.0014" material="led_cyan"/>
        </body>

        <!-- BATCH 5b: Downward Dual-Optic Laser Altimeter Pod -->
        <body name="exp_lidar" pos="0 0 0">
          <inertial pos="0.045 0.052 {-0.014+z0:.4f}" mass="0.04" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_lidar" type="slide" axis="{_norm_axis((0.35, 0.72, -0.60))}" range="0 0.25"/>
          <geom name="lidar_pod_visual" class="visual" type="mesh" mesh="lidar_pod_vis"
                pos="0.045 0.052 {-0.013+z0:.4f}" material="gunmetal"/>
          <geom name="lidar_tx_lens_visual" class="visual" type="cylinder"
                pos="0.045 0.046 {-0.0245+z0:.4f}" size="0.0052 0.0032" material="lidar_red_optic"/>
          <geom name="lidar_rx_lens_visual" class="visual" type="cylinder"
                pos="0.045 0.058 {-0.0245+z0:.4f}" size="0.0052 0.0032" material="eo_sapphire"/>
        </body>

        <!-- BATCH 6a: Rear Tactical Ad-Hoc Mesh Radio + Dual MIMO Dipoles -->
        <body name="exp_mesh_radio" pos="0 0 0">
          <inertial pos="-0.11 0 {0.04+z0:.4f}" mass="0.12" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_mesh_radio" type="slide" axis="{_norm_axis((-0.96, 0.0, 0.28))}" range="0 0.30"/>
          <geom name="mesh_radio_visual" class="visual" type="mesh" mesh="mesh_radio_body_vis"
                pos="-0.106 0 {0.028+z0:.4f}" material="brushed_alu_mat"/>
          <geom name="mesh_sma_left_visual" class="visual" type="cylinder"
                pos="-0.118 0.020 {0.042+z0:.4f}" size="0.0048 0.0045" material="gold_lens"/>
          <geom name="mesh_sma_right_visual" class="visual" type="cylinder"
                pos="-0.118 -0.020 {0.042+z0:.4f}" size="0.0048 0.0045" material="gold_lens"/>
          <geom name="mesh_dipole_left_visual" class="visual" type="mesh" mesh="dipole_antenna_vis"
                pos="-0.118 0.020 {0.045+z0:.4f}" euler="{dip_l_r}" material="rubber_black"/>
          <geom name="mesh_dipole_right_visual" class="visual" type="mesh" mesh="dipole_antenna_vis"
                pos="-0.118 -0.020 {0.045+z0:.4f}" euler="{dip_r_r}" material="rubber_black"/>
        </body>

        <!-- BATCH 6b: Side 4G/5G Cellular Telemetry Modem + Paddle Antenna -->
        <body name="exp_cellular" pos="0 0 0">
          <inertial pos="0.01 -0.095 {0.04+z0:.4f}" mass="0.04" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_cellular" type="slide" axis="{_norm_axis((0.0, -0.96, 0.28))}" range="0 0.30"/>
          <geom name="cellular_modem_visual" class="visual" type="mesh" mesh="lidar_pod_vis"
                pos="0.010 -0.088 {0.028+z0:.4f}" material="gunmetal"/>
          <geom name="cellular_sma_visual" class="visual" type="cylinder"
                pos="0.010 -0.105 {0.036+z0:.4f}" size="0.0045 0.005" material="gold_lens"/>
          <geom name="cellular_paddle_visual" class="visual" type="mesh" mesh="cellular_paddle_vis"
                pos="0.010 -0.105 {0.039+z0:.4f}" material="rubber_black"/>
        </body>

        <!-- BATCH 6c: Dedicated ADS-B In Receiver + 1090 MHz Whip -->
        <body name="exp_adsb" pos="0 0 0">
          <inertial pos="0.072 -0.052 {0.09+z0:.4f}" mass="0.03" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="slide_adsb" type="slide" axis="{_norm_axis((0.40, -0.58, 0.71))}" range="0 0.30"/>
          <geom name="adsb_receiver_visual" class="visual" type="mesh" mesh="adsb_module_vis"
                pos="0.072 -0.052 {0.064+z0:.4f}" material="cnc_red"/>
          <geom name="adsb_sma_visual" class="visual" type="cylinder"
                pos="0.072 -0.052 {0.074+z0:.4f}" size="0.0048 0.0040" material="gold_lens"/>
          <geom name="adsb_coil_visual" class="visual" type="cylinder"
                pos="0.072 -0.052 {0.095+z0:.4f}" size="0.0052 0.0095" material="rubber_black"/>
          <geom name="adsb_whip_visual" class="visual" type="cylinder"
                pos="0.072 -0.052 {0.118+z0:.4f}" size="0.0024 0.036" material="gold_lens"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    out_xml = dst_dir / "model.xml"
    out_xml.write_text(xml, encoding="utf-8")
    return out_xml


# ---------------------------------------------------------------------------
# 2. Staged 8-Chapter Teardown Choreography (Exact Table 3.1 Mapping!)
# ---------------------------------------------------------------------------
CHAPTERS = [
    {
        "id": "intro",
        "t0": 0.0, "t1": 2.4,
        "badge": "OVERVIEW · 4.50 kg INDUSTRIAL X4",
        "accent": (56, 189, 248),
        "title": "HK Hill-Fire Cooperative UAV",
        "subtitle": "Audited SimReady CAD Model · 42 Watertight Parts",
        "specs": [
            ("Airframe Class", "650 mm Woven Carbon X4"),
            ("Exact MTOW", "4.50 kg (HK CAD Cat A2)"),
            ("Endurance", "~40 min @ 8 m/s, 70 m AGL"),
            ("Audit Status", "7+10 MuJoCo Checks PASS"),
        ],
        "cam_start": (-140.0, -18.0, 1.05, (0.04, 0.0, 0.18)),
        "cam_end":   (-122.0, -20.0, 1.08, (0.06, 0.0, 0.24)),
        "callouts": [],
    },
    {
        "id": "batch1_airframe",
        "t0": 2.4, "t1": 6.0,
        "badge": "BATCH 1/6 · AIRFRAME & LANDING GEAR",
        "accent": (56, 189, 248),
        "title": "650 mm Carbon X4 Chassis & T-Skids",
        "subtitle": "Chamfered Decks, Central PDB & Shock Gear",
        "specs": [
            ("Frame Plates", "2x2 Twill Carbon + 8 Standoffs"),
            ("Power Bus", "Central Gold-Trace PDB"),
            ("Landing Gear", "Carbon T-Skids + CNC T-Joints"),
            ("Mass Share", "1.48 kg (32.9% MTOW)"),
        ],
        "cam_start": (-122.0, -20.0, 1.16, (0.07, 0.0, 0.34)),
        "cam_end":   (-148.0, -16.0, 1.18, (0.07, 0.0, 0.34)),
        "callouts": [
            ("chassis_plate_top_visual", (0.0, 0.0, 0.01), "Upper Carbon Deck + Rollcage", (235, 118)),
            ("central_pdb_visual",       (0.0, 0.0, 0.0),  "Central Gold-Trace PDB",       (185, 345)),
            ("skid_right_tube_visual",   (0.04, 0.0, 0.0), "Carbon T-Skids & Rubber Feet", (245, 590)),
        ],
    },
    {
        "id": "batch2_propulsion",
        "t0": 6.0, "t1": 9.8,
        "badge": "BATCH 2/6 · PROPULSION & POWER",
        "accent": (251, 146, 60),
        "title": "4x BLDC Motors, NACA Props & 6S LiPo",
        "subtitle": "Individual 0–24 N Actuators + 16,000 mAh Pack",
        "specs": [
            ("Motors & ESCs", "4x Vented BLDC + 40A FOC ESC"),
            ("Propellers", "Twisted NACA-2412 Carbon"),
            ("Battery Pack", "Fireproof 6S 16 Ah Smart LiPo"),
            ("Mass Share", "2.27 kg (50.4% MTOW)"),
        ],
        "cam_start": (-148.0, -16.0, 1.38, (0.08, 0.0, 0.38)),
        "cam_end":   (-118.0, -25.0, 1.42, (0.08, 0.0, 0.39)),
        "callouts": [
            ("rotor_fr_blade_visual",    (0.0, 0.0, 0.01),  "Twisted NACA-2412 Carbon Props", (250, 128)),
            ("motor_fr_bell_visual",     (0.0, 0.0, 0.0),   "12-Pole Vented BLDC Motor",      (215, 290)),
            ("arm_fr_esc_visual",        (0.0, 0.0, 0.01),  "40A FOC ESC + 7-Fin Heatsink",   (235, 455)),
            ("battery_hardcase_visual",  (0.0, -0.02, 0.0), "Fireproof 6S 16 Ah LiPo + XT90", (265, 605)),
        ],
    },
    {
        "id": "batch3_compute",
        "t0": 9.8, "t1": 13.4,
        "badge": "BATCH 3/6 · FLIGHT & EDGE COMPUTE",
        "accent": (74, 222, 128),
        "title": "Dual-Computer Avionics Stack",
        "subtitle": "Deterministic Flight Control + Edge AI",
        "specs": [
            ("Flight Ctrl", "Pixhawk / PX4 Cube (Damped)"),
            ("Control Law", "200 Hz Cascaded PID + ESO"),
            ("Edge AI", "NVIDIA Jetson Orin Nano"),
            ("AI Speed", "640px YOLOv8n @ 48.5 FPS"),
        ],
        "cam_start": (-118.0, -25.0, 1.18, (0.04, 0.02, 0.54)),
        "cam_end":   (-54.0,  -28.0, 1.14, (0.04, 0.02, 0.54)),
        "callouts": [
            ("px4_cube_visual",        (0.0, 0.0, 0.01), "Pixhawk / PX4 Cube (9-DOF IMU)", (215, 130)),
            ("px4_carrier_visual",     (0.0, 0.0, 0.0),  "Anti-Vibration Dampers & I/O",   (215, 232)),
            ("jetson_heatsink_visual", (0.0, 0.0, 0.01), "Jetson Orin Nano (11-Fin + Fan)", (220, 355)),
        ],
    },
    {
        "id": "batch4_gimbal",
        "t0": 13.4, "t1": 17.0,
        "badge": "BATCH 4/6 · PERCEPTION PAYLOAD",
        "accent": (250, 204, 21),
        "title": "Active 2-Axis EO + LWIR Gimbal",
        "subtitle": "Stabilized Smoke & Thermal Verification",
        "specs": [
            ("EO Camera", "Zoom Optical (Sapphire Lens)"),
            ("LWIR Imager", "Gold-Ge Thermal (ΔT ≥ 5 °C)"),
            ("Stabilization", "Active Roll/Pitch Servo Yoke"),
            ("Mass Share", "0.10 kg (2.2% MTOW)"),
        ],
        "cam_start": (-144.0, -15.0, 1.04, (0.22, -0.05, 0.30)),
        "cam_end":   (-172.0, -11.0, 1.00, (0.24, -0.04, 0.29)),
        "callouts": [
            ("gimbal_roll_yoke_visual", (0.0, 0.0, 0.01), "CNC Roll U-Yoke + 4x Dampers",    (220, 145)),
            ("eo_lens_glass_visual",    (0.0, 0.0, 0.0),  "EO Optical Zoom (Sapphire Lens)", (225, 365)),
            ("lwir_lens_glass_visual",  (0.0, 0.0, 0.0),  "LWIR Thermal (Gold Germanium)",   (225, 555)),
        ],
    },
    {
        "id": "batch5_nav",
        "t0": 17.0, "t1": 20.4,
        "badge": "BATCH 5/6 · NAVIGATION SENSORS",
        "accent": (34, 211, 238),
        "title": "RTK-GNSS & Laser Altimeter",
        "subtitle": "EKF Pose + Steep-Slope Ray-DEM Lock",
        "specs": [
            ("Positioning", "Dual-Band RTK-GNSS Radome"),
            ("Altimetry", "Downward Laser Rangefinder"),
            ("LiDAR Error", "0.040 m Mean (Under Gust)"),
            ("Ray-DEM Err", "0.79 m (-96.2% vs Flat)"),
        ],
        "cam_start": (146.0, -18.0, 1.28, (0.03, 0.09, 0.44)),
        "cam_end":   (112.0, -21.0, 1.26, (0.04, 0.09, 0.44)),
        "callouts": [
            ("rtk_dome_visual",   (0.0, 0.0, 0.01),  "Dual-Band RTK-GNSS Radome",      (220, 132)),
            ("lidar_pod_visual",  (0.0, 0.0, -0.01), "Dual-Optic Laser Altimeter Pod", (225, 558)),
        ],
    },
    {
        "id": "batch6_comms",
        "t0": 20.4, "t1": 23.8,
        "badge": "BATCH 6/6 · MOUNTAIN COMMS & SAFETY",
        "accent": (248, 113, 113),
        "title": "Ad-Hoc Mesh, 4G/5G & ADS-B",
        "subtitle": "Valley Relay & GFS Helicopter Yielding",
        "specs": [
            ("Valley Link", "Ad-Hoc Mesh (Dual MIMO, 300 m)"),
            ("GCS Uplink", "4G/5G Cellular Paddle Modem"),
            ("Airspace", "ADS-B In 1090 MHz Receiver"),
            ("Failsafe", "Auto-Yield to GFS Helicopters"),
        ],
        "cam_start": (44.0,  -20.0, 1.28, (-0.02, -0.04, 0.46)),
        "cam_end":   (-22.0, -18.0, 1.28, (-0.01, -0.06, 0.46)),
        "callouts": [
            ("mesh_radio_visual",     (-0.02, 0.0, 0.03), "Ad-Hoc Mesh Radio (Dual MIMO)",  (220, 138)),
            ("adsb_receiver_visual",  (0.0, 0.0, 0.03),   "ADS-B In (1090 MHz Whip)",       (220, 345)),
            ("cellular_modem_visual", (0.0, -0.02, 0.03), "4G/5G Cellular Modem & Paddle",  (225, 555)),
        ],
    },
    {
        "id": "finale",
        "t0": 23.8, "t1": 27.6,
        "badge": "COMPLETE SYSTEM · MAGNETIC REASSEMBLY",
        "accent": (56, 189, 248),
        "title": "All 6 Subsystems · Flight Ready",
        "subtitle": "42 CAD Parts · 37 Colliders · 4.50 kg MTOW",
        "specs": [
            ("Total Parts", "42 Watertight CAD .obj Meshes"),
            ("PBR Stack", "14 Maps (Base/Norm/Rough/Met)"),
            ("AI Pipeline", "Sec-4 640px ONNX + LWIR Gate"),
            ("Swarm Role", "4-UAV Decentralized APF Relay"),
        ],
        "cam_start": (-140.0, -24.0, 1.68, (0.10, -0.08, 0.41)),
        "cam_end":   (-138.0, -18.0, 1.06, (0.06, -0.04, 0.18)),
        "callouts": [],
    },
]

TOTAL_DURATION = CHAPTERS[-1]["t1"]


def get_chapter_at(t: float) -> tuple[int, dict]:
    for idx, ch in enumerate(CHAPTERS):
        if t < ch["t1"] or idx == len(CHAPTERS) - 1:
            return idx, ch
    return len(CHAPTERS) - 1, CHAPTERS[-1]


def compute_qpos_at(t: float) -> dict[str, float]:
    """
    Compute smooth progressive explosion & finale magnetic reassembly joint positions at time `t`.
    """
    # Global reassembly multiplier: 1.0 during teardown, smoothly snaps 1.0 -> 0.0 during t in [25.0, 26.8]
    reassemble = 1.0 - smootherstep((t - 25.0) / 1.8)

    # Pedestal levitation: lifts +0.23 m right at start of Batch 1, touches back down cleanly in finale
    lift_up = smootherstep((t - 2.0) / 0.9)
    lift_val = 0.23 * lift_up * reassemble

    # Progressive per-batch explosion ramps (each batch unfolds over 1.0 s right at its chapter start!)
    b1 = smootherstep((t - 2.5) / 1.0) * reassemble
    b2 = smootherstep((t - 6.1) / 1.05) * reassemble
    b3 = smootherstep((t - 9.9) / 1.0) * reassemble
    b4 = smootherstep((t - 13.5) / 1.0) * reassemble
    b5 = smootherstep((t - 17.1) / 1.0) * reassemble
    b6 = smootherstep((t - 20.5) / 1.0) * reassemble

    # Subtle prop spin during Batch 2 showcase (and resting diagonal splay otherwise)
    prop_spin = 0.0
    if 6.8 <= t <= 9.6:
        prop_spin = 2.6 * math.pi * smootherstep((t - 6.8) / 2.8)
    elif t > 9.6:
        prop_spin = 2.6 * math.pi

    # Active 2-axis gimbal articulation during Batch 4 showcase!
    g_roll, g_pitch = 0.0, 0.20
    if 14.1 <= t <= 16.8:
        u_g = (t - 14.1) / 2.7
        g_roll = 0.42 * math.sin(2.0 * math.pi * u_g)
        g_pitch = 0.20 + 0.58 * math.sin(math.pi * u_g)

    return {
        "uav_pedestal_lift": lift_val,
        # Batch 1: Airframe & Landing Gear
        "slide_side_cowls": 0.036 * b1,
        "slide_top_deck":   0.078 * b1,
        "slide_landing_gear": 0.175 * b1,
        # Batch 2: Propulsion & Power
        "slide_arm_fl": 0.138 * b2,
        "slide_arm_fr": 0.138 * b2,
        "slide_arm_rl": 0.138 * b2,
        "slide_arm_rr": 0.138 * b2,
        "slide_prop_fl": 0.095 * b2,
        "slide_prop_fr": 0.095 * b2,
        "slide_prop_rl": 0.095 * b2,
        "slide_prop_rr": 0.095 * b2,
        "rotor_fl_spin_joint":  0.65 + prop_spin,
        "rotor_fr_spin_joint": -0.55 - prop_spin,
        "rotor_rl_spin_joint": -0.75 - prop_spin,
        "rotor_rr_spin_joint":  0.45 + prop_spin,
        "slide_battery": 0.068 * b2,
        # Batch 3: Flight & Edge Compute
        "slide_px4":    0.170 * b3,
        "slide_jetson": 0.170 * b3,
        # Batch 4: 2-Axis EO/LWIR Gimbal
        "slide_gimbal": 0.168 * b4,
        "gimbal_roll_joint": g_roll,
        "gimbal_pitch_joint": g_pitch,
        # Batch 5: Navigation Sensors
        "slide_rtk":   0.165 * b5,
        "slide_lidar": 0.118 * b5,
        # Batch 6: Comms & Safety
        "slide_mesh_radio": 0.155 * b6,
        "slide_cellular":   0.145 * b6,
        "slide_adsb":       0.160 * b6,
    }


def compute_camera_at(t: float) -> dict:
    """Smooth camera glide inside each chapter with silky transitions at chapter boundaries."""
    idx, ch = get_chapter_at(t)
    dur = max(ch["t1"] - ch["t0"], 1e-6)
    u = smoothstep((t - ch["t0"]) / dur)
    az0, el0, d0, lk0 = ch["cam_start"]
    az1, el1, d1, lk1 = ch["cam_end"]

    # Special choreography in Finale: hold exploded panorama [23.8..25.0], then glide in with reassembly [25.0..27.2]
    if ch["id"] == "finale":
        if t < 25.0:
            u_hold = (t - 23.8) / 1.2
            return {
                "azimuth": az0 + 18.0 * u_hold,
                "elevation": el0,
                "distance": d0,
                "lookat": list(lk0),
            }
        u_in = smootherstep((t - 25.0) / 2.0)
        return {
            "azimuth": lerp_angle_deg(az0 + 18.0, az1, u_in),
            "elevation": lerp(el0, el1, u_in),
            "distance": lerp(d0, d1, u_in),
            "lookat": [lerp(lk0[i], lk1[i], u_in) for i in range(3)],
        }

    # Smooth 0.55 s blend from previous chapter's end camera to current chapter's start camera
    if idx > 0 and (t - ch["t0"]) < 0.55:
        prev = CHAPTERS[idx - 1]
        paz1, pel1, pd1, plk1 = prev["cam_end"]
        ub = smootherstep((t - ch["t0"]) / 0.55)
        return {
            "azimuth": lerp_angle_deg(paz1, az0, ub),
            "elevation": lerp(pel1, el0, ub),
            "distance": lerp(pd1, d0, ub),
            "lookat": [lerp(plk1[i], lk0[i], ub) for i in range(3)],
        }

    u_eff = smoothstep(max(0.0, (t - ch["t0"] - (0.55 if idx > 0 else 0.0))) / max(dur - (0.55 if idx > 0 else 0.0), 0.1))
    return {
        "azimuth": lerp_angle_deg(az0, az1, u_eff),
        "elevation": lerp(el0, el1, u_eff),
        "distance": lerp(d0, d1, u_eff),
        "lookat": [lerp(lk0[i], lk1[i], u_eff) for i in range(3)],
    }


# ---------------------------------------------------------------------------
# 3. 3D->2D Projection & Apple/DJI-Style Engineering HUD Compositor
# ---------------------------------------------------------------------------
def load_fonts():
    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    sans_b = font_dir / "DejaVuSans-Bold.ttf"
    sans_r = font_dir / "DejaVuSans.ttf"
    mono_b = font_dir / "DejaVuSansMono-Bold.ttf"
    return {
        "title":  ImageFont.truetype(str(sans_b), 20),
        "sub":    ImageFont.truetype(str(sans_r), 13),
        "badge":  ImageFont.truetype(str(sans_b), 12),
        "key":    ImageFont.truetype(str(sans_r), 12),
        "val":    ImageFont.truetype(str(sans_b), 12),
        "call":   ImageFont.truetype(str(sans_b), 12),
        "step":   ImageFont.truetype(str(sans_b), 11),
        "mono":   ImageFont.truetype(str(mono_b), 12),
    }


def project_3d_to_px(cam_cfg: dict, pt_world: np.ndarray, width: int = WIDTH, height: int = HEIGHT) -> tuple[float, float]:
    az = math.radians(cam_cfg["azimuth"])
    el = math.radians(cam_cfg["elevation"])
    forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    cam_pos = np.asarray(cam_cfg["lookat"], dtype=float) - cam_cfg["distance"] * forward
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, forward)

    rel = np.asarray(pt_world, dtype=float) - cam_pos
    zc = max(float(np.dot(rel, forward)), 0.05)
    xc = float(np.dot(rel, right))
    yc = float(np.dot(rel, up))
    fy = 0.5 * height / math.tan(0.5 * math.radians(FOVY_DEG))
    return (0.5 * width + fy * (xc / zc), 0.5 * height - fy * (yc / zc))


def compose_hud_frame(
    rgb: np.ndarray,
    t: float,
    ch_idx: int,
    ch: dict,
    cam_cfg: dict,
    qpos_dict: dict[str, float],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fonts: dict,
) -> np.ndarray:
    """Composite crisp aerospace engineering HUD, live 3D->2D pointer callouts, and 6-batch progress bar."""
    # Update kinematic forward state for exact 3D->2D callout anchors
    data.qpos[:] = 0.0
    for jname, val in qpos_dict.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    ar, ag, ab = ch["accent"]

    # 1. Top Header Strip (Clean Dark Frosted Glass)
    draw.rectangle([0, 0, WIDTH, 46], fill=(12, 18, 28, 212))
    draw.line([(0, 46), (WIDTH, 46)], fill=(ar, ag, ab, 175), width=2)
    draw.text((18, 14), "ROSE5770 HK HILL-FIRE UAV  |  3D EXPLODED SUBSYSTEM BREAKDOWN",
              fill=(235, 243, 252, 255), font=fonts["badge"])

    # Top-Right Chapter Badge (High-Contrast Dark Pill + Glowing Dot)
    btxt = ch["badge"]
    bb = draw.textbbox((0, 0), btxt, font=fonts["badge"])
    bw = bb[2] - bb[0]
    bx0 = WIDTH - bw - 48
    draw.rounded_rectangle([bx0, 10, WIDTH - 14, 36], radius=5,
                           fill=(18, 28, 44, 242), outline=(ar, ag, ab, 245), width=2)
    draw.ellipse([bx0 + 9, 19, bx0 + 17, 27], fill=(ar, ag, ab, 255))
    draw.text((bx0 + 23, 15), btxt, fill=(248, 252, 255, 255), font=fonts["badge"])

    # 2. Live 3D->2D Projected Callout Pointers (fade in smoothly after batch opens!)
    call_alpha_u = smoothstep((t - (ch["t0"] + 0.85)) / 0.40) * smoothstep((ch["t1"] - t) / 0.30)
    if ch["callouts"] and call_alpha_u > 0.04:
        a_line = int(230 * call_alpha_u)
        a_bg = int(218 * call_alpha_u)
        a_txt = int(255 * call_alpha_u)
        for gname, off, label, (lx, ly) in ch["callouts"]:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid < 0:
                continue
            pt3 = data.geom_xpos[gid] + np.asarray(off, dtype=float)
            px, py = project_3d_to_px(cam_cfg, pt3)
            if not (20 < px < WIDTH - 20 and 50 < py < HEIGHT - 55):
                continue

            tb = draw.textbbox((0, 0), label, font=fonts["call"])
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # Anchor pill on left margin with clean angled elbow leader line to 3D component
            pill_x0 = max(16, lx - tw // 2 - 10)
            pill_x1 = pill_x0 + tw + 20
            pill_y0 = ly - th // 2 - 6
            pill_y1 = ly + th // 2 + 6
            elbow_x = pill_x1 + 24

            # Crisp elbow leader line + target bullseye dot
            draw.line([(pill_x1, ly), (elbow_x, ly), (px, py)], fill=(ar, ag, ab, a_line), width=2)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(ar, ag, ab, a_txt), outline=(255, 255, 255, a_txt), width=1)
            draw.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=5,
                                   fill=(12, 18, 28, a_bg), outline=(ar, ag, ab, a_line), width=1)
            draw.text((pill_x0 + 10, pill_y0 + 5), label, fill=(246, 250, 255, a_txt), font=fonts["call"])

    # 3. Right-Side Glassmorphic Subsystem Specification Card (Report Table 3.1 1-to-1)
    card_w, card_h = 376, 214
    cx0 = WIDTH - card_w - 18
    cy0 = 64
    draw.rounded_rectangle([cx0, cy0, cx0 + card_w, cy0 + card_h], radius=10,
                           fill=(11, 17, 27, 224), outline=(ar, ag, ab, 205), width=2)
    # Left color accent bar inside card
    draw.rounded_rectangle([cx0 + 10, cy0 + 14, cx0 + 14, cy0 + 62], radius=2, fill=(ar, ag, ab, 255))
    title_font = fonts["title"] if draw.textbbox((0, 0), ch["title"], font=fonts["title"])[2] <= (card_w - 40) else fonts["badge"]
    draw.text((cx0 + 24, cy0 + 14), ch["title"], fill=(248, 252, 255, 255), font=title_font)
    draw.text((cx0 + 24, cy0 + 42), ch["subtitle"], fill=(175, 200, 224, 240), font=fonts["sub"])
    draw.line([(cx0 + 14, cy0 + 70), (cx0 + card_w - 14, cy0 + 70)], fill=(75, 105, 138, 150), width=1)

    for r_i, (k_txt, v_txt) in enumerate(ch["specs"]):
        ry = cy0 + 82 + r_i * 30
        draw.text((cx0 + 18, ry), k_txt, fill=(155, 182, 208, 235), font=fonts["key"])
        vb = draw.textbbox((0, 0), v_txt, font=fonts["val"])
        vw = vb[2] - vb[0]
        draw.text((cx0 + card_w - vw - 16, ry), v_txt, fill=(244, 250, 255, 255), font=fonts["val"])

    # 4. Bottom 6-Batch Staged Chapter Progress Timeline
    bar_h = 46
    by0 = HEIGHT - bar_h
    draw.rectangle([0, by0, WIDTH, HEIGHT], fill=(10, 15, 24, 220))
    draw.line([(0, by0), (WIDTH, by0)], fill=(70, 100, 130, 150), width=1)

    step_names = ["1. Airframe", "2. Propulsion", "3. Compute", "4. Gimbal", "5. Nav", "6. Comms"]
    seg_w = (WIDTH - 36) / 6.0
    for s_i, s_lbl in enumerate(step_names):
        sx0 = int(18 + s_i * seg_w)
        sx1 = int(18 + (s_i + 1) * seg_w) - 6
        ch_s = CHAPTERS[s_i + 1]
        sr, sg, sb = ch_s["accent"]
        active = (ch_idx == s_i + 1)
        done = (ch_idx > s_i + 1)
        if active:
            fill_c = (sr, sg, sb, 75)
            out_c = (sr, sg, sb, 255)
            txt_c = (255, 255, 255, 255)
            prog = float(np.clip((t - ch_s["t0"]) / max(ch_s["t1"] - ch_s["t0"], 1e-6), 0.0, 1.0))
        elif done:
            fill_c = (sr, sg, sb, 34)
            out_c = (sr, sg, sb, 140)
            txt_c = (205, 225, 240, 225)
            prog = 1.0
        else:
            fill_c = (28, 38, 54, 150)
            out_c = (65, 85, 110, 140)
            txt_c = (135, 155, 178, 210)
            prog = 0.0

        draw.rounded_rectangle([sx0, by0 + 8, sx1, by0 + 38], radius=5, fill=fill_c, outline=out_c, width=1)
        if prog > 0.01:
            px_end = sx0 + int((sx1 - sx0) * prog)
            draw.rectangle([sx0 + 2, by0 + 34, max(sx0 + 4, px_end - 2), by0 + 37], fill=(sr, sg, sb, 245))
        tb = draw.textbbox((0, 0), s_lbl, font=fonts["step"])
        tw = tb[2] - tb[0]
        draw.text((sx0 + (sx1 - sx0 - tw) // 2, by0 + 14), s_lbl, fill=txt_c, font=fonts["step"])

    comp = Image.alpha_composite(base, ov).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 4. Preview Keyframes, 6-Panel Poster & Full 720p Filament PBR Video Runner
# ---------------------------------------------------------------------------
def render_preview_and_poster(asset_xml: Path, out_dir: Path, fonts: dict):
    model = mujoco.MjModel.from_xml_path(str(asset_xml))
    data = mujoco.MjData(model)

    # Sample 1 hero timestamp right inside each of the 8 chapters (after callouts fade in!)
    sample_times = [1.0, 4.4, 8.2, 11.8, 15.4, 18.9, 22.3, 24.4]
    views, meta = [], []
    for t in sample_times:
        ch_idx, ch = get_chapter_at(t)
        qpos = compute_qpos_at(t)
        cam = compute_camera_at(t)
        views.append({**cam, "qpos": qpos, "mode": "visual"})
        meta.append((t, ch_idx, ch, cam, qpos))

    raw_frames = rss.render_filament_still(
        str(asset_xml), views, width=WIDTH, height=HEIGHT, fovy=FOVY_DEG,
        white_bg=False, show_plinth=True,
    )
    comp_frames = [
        compose_hud_frame(raw, t, ch_idx, ch, cam, qpos, model, data, fonts)
        for raw, (t, ch_idx, ch, cam, qpos) in zip(raw_frames, meta)
    ]

    # Save 2x4 8-chapter preview proof sheet
    fig, axes = plt.subplots(2, 4, figsize=(17.6, 5.4), dpi=220)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.90, bottom=0.02, wspace=0.02, hspace=0.10)
    fig.suptitle("Filament PBR Staged 3D Exploded Disassembly — 8-Chapter Keyframe Proof", fontsize=12.5, fontweight="bold")
    for ax, img, (t, _, ch, _, _) in zip(axes.flat, comp_frames, meta):
        ax.imshow(img)
        ax.set_title(f"{ch['badge']} (t={t:.1f}s)", fontsize=7.6, fontweight="bold", pad=3)
        ax.axis("off")
    fig.savefig(out_dir / "mujoco_uav_exploded_preview.png", dpi=220)
    plt.close(fig)

    # Save crisp 300 DPI 2x3 6-Subsystem Presentation Breakdown Poster (Batches 1..6!)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 7.6), dpi=300)
    fig.subplots_adjust(left=0.008, right=0.992, top=0.905, bottom=0.015, wspace=0.022, hspace=0.095)
    fig.suptitle(
        "Industrial 4.50 kg / 650 mm HK Hill-Fire UAV: Staged 3D Exploded Subsystem Teardown (Filament PBR, Table 3.1)",
        fontsize=12.6, fontweight="bold", color="#1a252f", y=0.968,
    )
    for ax, img, (_, _, ch, _, _) in zip(axes.flat, comp_frames[1:7], meta[1:7]):
        ax.imshow(img)
        ax.set_title(f"{ch['badge']}  ({ch['title']})", fontsize=8.0, fontweight="bold", pad=4)
        ax.axis("off")
    fig.savefig(out_dir / "mujoco_uav_exploded_poster.png", dpi=300)
    plt.close(fig)
    print("Saved exploded preview & 300 DPI 6-subsystem poster in:", out_dir)


def render_full_video(asset_xml: Path, out_dir: Path, fonts: dict):
    model = mujoco.MjModel.from_xml_path(str(asset_xml))
    data = mujoco.MjData(model)

    n_frames = int(round(TOTAL_DURATION * FPS))
    ts = [k / float(FPS) for k in range(n_frames)]
    mp4_path = out_dir / "mujoco_uav_exploded_breakdown.mp4"

    # Stream in memory-safe 90-frame batches directly into H.264 MP4!
    chunk_sz = 90
    writer = imageio.get_writer(
        mp4_path, fps=FPS, codec="libx264",
        output_params=["-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "faststart"],
    )
    try:
        for start in range(0, n_frames, chunk_sz):
            sub_ts = ts[start:start + chunk_sz]
            views, meta = [], []
            for t in sub_ts:
                ch_idx, ch = get_chapter_at(t)
                qpos = compute_qpos_at(t)
                cam = compute_camera_at(t)
                views.append({**cam, "qpos": qpos, "mode": "visual"})
                meta.append((t, ch_idx, ch, cam, qpos))

            raw_chunk = rss.render_filament_still(
                str(asset_xml), views, width=WIDTH, height=HEIGHT, fovy=FOVY_DEG,
                white_bg=False, show_plinth=True,
            )
            for raw, (t, ch_idx, ch, cam, qpos) in zip(raw_chunk, meta):
                hud = compose_hud_frame(raw, t, ch_idx, ch, cam, qpos, model, data, fonts)
                writer.append_data(hud)
            print(f"Rendered frames {start + len(sub_ts)}/{n_frames} ({100.0*(start+len(sub_ts))/n_frames:.0f}%)")
    finally:
        writer.close()
    print(f"Saved Filament PBR Staged Exploded Breakdown Video: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="Only render 8-chapter preview & 6-panel poster")
    args = parser.parse_args()

    out_dir = _THIS_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_xml = build_exploded_uav_asset(_THIS_DIR)
    fonts = load_fonts()

    render_preview_and_poster(asset_xml, out_dir, fonts)
    if not args.preview_only:
        render_full_video(asset_xml, out_dir, fonts)


if __name__ == "__main__":
    main()
