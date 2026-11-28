#!/usr/bin/env python3
"""
Industrial-Grade 1-to-1 SimReady PBR CAD-Mesh MJCF Model & Asset Builder for ROSE5770 Section 3.

Builds BOTH:
  1. Standalone SimReady .mjz-ready UAV Asset (`assets/hk_hillfire_uav/model.xml`):
     - Strict `mujoco_asset_standards.md` compliance:
       * `<compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>`
       * Canonical orientation (`+Z` up, `+X` forward, `-Y` right), landing feet flush at `z = 0.000 m`
       * Semantic `snake_case` root body `<body name="hk_hillfire_uav">` with zero transform & no `<freejoint/>`
       * Strict `group="2"` (`class="visual"`, `density="0" mass="0"`) vs `group="3"` (`class="collision"`,
         visible semi-transparent color-coded multi-part colliders summing to exact 4.50 kg MTOW)
         vs `group="4"` (semantic affordance & sensor `<site>`s)
       * Full multi-layer 2D PBR texture stacks (`sRGB` basecolor + `linear` normal/roughness/metallic)
         calibrated for MuJoCo Filament PBR (`mjrf`) with zero redundant visual geom `rgba` overrides
       * `inertia="shell"` on all 42 watertight visual CAD `.obj` meshes
       * Articulated 2-axis EO/LWIR gimbal & 4 rotor joints with calibrated damping, armature,
         gravity-holding frictionloss, radian limits, and adjacent-link contact exclusions
  2. Full 6-DOF Flight & Hillside Swarm Simulation Scenes:
     - `models/uav_single_scene.xml`     (Single 4.50 kg UAV S-curve + 10 m/s gust testbed)
     - `models/swarm_hillside_scene.xml` (4-UAV 3D Hong Kong Country Park `<hfield>` hillside swarm)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from generate_uav_meshes import generate_all_uav_assets, generate_hk_hillside_texture


HFIELD_HALF_XY = 25.0
HFIELD_MAX_Z = 7.2
HFIELD_BASE_Z = 0.5

# Exact vertical offset placing landing rubber skid feet flush at z = 0.0000 m in standalone model.xml
# (skid_foot center at z = -0.165 m, max rubber pad radius = 0.0142 m -> z_min = -0.1792 m)
SIMREADY_Z_OFFSET = 0.1792

MESH_NAMES = [
    "chassis_plate_bot",
    "chassis_plate_top",
    "chassis_accent_trim",
    "fuselage_side_cowls",
    "avionics_rollcage",
    "propeller_ccw",
    "propeller_cw",
    "prop_tip_ccw",
    "prop_tip_cw",
    "motor_mount_base",
    "motor_stator",
    "motor_bell",
    "motor_spinner",
    "folding_clamp",
    "clamp_knob",
    "esc_housing",
    "esc_heatsink",
    "px4_cube_case",
    "px4_carrier",
    "jetson_heatsink",
    "jetson_fan_blades",
    "jetson_fan_ring",
    "rtk_dome",
    "rtk_mast_base",
    "battery_hardcase",
    "battery_cables",
    "mesh_radio_body",
    "dipole_antenna",
    "cellular_paddle",
    "adsb_module",
    "lidar_pod",
    "gimbal_mount_plate",
    "gimbal_damper",
    "gimbal_roll_yoke",
    "gimbal_motor_drum",
    "gimbal_pitch_turret",
    "eo_lens_barrel",
    "eo_lens_glass",
    "lwir_lens_barrel",
    "lwir_lens_glass",
    "skid_tjoint",
    "skid_foot",
]


def raw_hillside_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    gx = (x + HFIELD_HALF_XY) * 10.0
    gy = (y + HFIELD_HALF_XY) * 10.0
    z_full = (
        120.0 * np.exp(-((gx - 340.0) ** 2 + (gy - 350.0) ** 2) / (2.0 * 140.0 ** 2))
        + 85.0 * np.exp(-((gx - 155.0) ** 2 + (gy - 335.0) ** 2) / (2.0 * 115.0 ** 2))
        + 55.0 * np.exp(-((gx - 375.0) ** 2 + (gy - 145.0) ** 2) / (2.0 * 110.0 ** 2))
        + 10.0 * np.sin(gx / 70.0) * np.cos(gy / 70.0)
    )
    valley_mask = 1.0 - np.exp(-((x + 19.0) ** 2 + (y + 19.0) ** 2) / (2.0 * 5.2 ** 2))
    return np.maximum(0.0, z_full * valley_mask)


def eval_hillside_z(x, y):
    xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    ys = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    XX, YY = np.meshgrid(xs, ys)
    Z_grid = raw_hillside_elevation(XX, YY)
    zmin, zmax = float(Z_grid.min()), float(Z_grid.max())
    val = raw_hillside_elevation(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    norm = np.clip((val - zmin) / max(zmax - zmin, 1e-6), 0.0, 1.0)
    return norm * HFIELD_MAX_Z


def generate_hillside_heightfield_png(out_png: Path):
    xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    ys = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    XX, YY = np.meshgrid(xs, ys)
    Z = raw_hillside_elevation(XX, YY)
    Z_norm = (Z - Z.min()) / max(float(Z.max() - Z.min()), 1e-6)
    img_arr = np.round(np.flipud(Z_norm) * 255.0).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_arr, mode="L").save(out_png)


def _pbr_textures_and_materials_xml(tex_prefix: str = "", include_uav_accents: bool = False,
                                    for_opengl_317: bool = False) -> str:
    """
    Generate Filament-PBR-compliant multi-layer `<texture>` and `<material>` declarations.
    Follows `mujoco_asset_standards.md` §4.4 for standalone Filament PBR (`for_opengl_317=False`):
      - `colorspace="sRGB"` on 8-bit basecolor maps; `colorspace="linear"` on normal/roughness/metallic maps.
      - `roughness="1.0"` / `metallic="1.0"` on `<material>` whenever a 2D roughness/metallic layer is attached.
    For MuJoCo 3.17 Classic OpenGL flight scenes (`for_opengl_317=True`), omits `colorspace="sRGB"` and
    non-color PBR layers so the OpenGL framebuffer does not double-darken sRGB textures.
    """
    p = tex_prefix
    extra_accents = ""
    if include_uav_accents:
        extra_accents = """
    <material name="uav_accent_0" rgba="0.12 0.56 0.88 1" metallic="0.55" roughness="0.30" specular="0.65" shininess="0.76"/>
    <material name="uav_accent_1" rgba="0.95 0.50 0.08 1" metallic="0.55" roughness="0.30" specular="0.65" shininess="0.76"/>
    <material name="uav_accent_2" rgba="0.17 0.72 0.28 1" metallic="0.55" roughness="0.30" specular="0.65" shininess="0.76"/>
    <material name="uav_accent_3" rgba="0.62 0.40 0.84 1" metallic="0.55" roughness="0.30" specular="0.65" shininess="0.76"/>"""

    if for_opengl_317:
        return f"""    <!-- High-Res Procedural Textures for MuJoCo 3.17 Classic OpenGL Flight Scenes -->
    <texture name="carbon_basecolor" type="2d" file="{p}carbon_basecolor.png"/>
    <texture name="alu_basecolor" type="2d" file="{p}alu_basecolor.png"/>
    <texture name="pcb_basecolor" type="2d" file="{p}pcb_basecolor.png"/>

    <material name="carbon_weave"    texture="carbon_basecolor" texrepeat="2 2" specular="0.55" shininess="0.72" reflectance="0.06"/>
    <material name="brushed_alu_mat" texture="alu_basecolor"    texrepeat="2 2" specular="0.72" shininess="0.76" reflectance="0.16"/>
    <material name="pcb_trace_mat"   texture="pcb_basecolor"    texrepeat="2 2" specular="0.42" shininess="0.58"/>
    <material name="gunmetal"        rgba="0.18 0.20 0.24 1" specular="0.72" shininess="0.80" reflectance="0.10"/>
    <material name="cnc_red"         rgba="0.76 0.12 0.13 1" specular="0.72" shininess="0.78" reflectance="0.10"/>
    <material name="px4_case"        rgba="0.14 0.15 0.18 1" specular="0.58" shininess="0.70"/>
    <material name="fireproof_case"  rgba="0.90 0.31 0.05 1" specular="0.38" shininess="0.52"/>
    <material name="rubber_black"    rgba="0.08 0.08 0.09 1" specular="0.14" shininess="0.18"/>
    <material name="prop_carbon"     rgba="0.10 0.11 0.13 1" specular="0.52" shininess="0.72" reflectance="0.05"/>
    <material name="prop_tip_yellow" rgba="0.98 0.80 0.08 1" specular="0.45" shininess="0.62"/>
    <material name="cnc_alu"         rgba="0.68 0.72 0.77 1" specular="0.78" shininess="0.82" reflectance="0.16"/>
    <material name="copper_coil"     rgba="0.84 0.46 0.18 1" specular="0.82" shininess="0.82" reflectance="0.12"/>
    <material name="esc_body"        rgba="0.12 0.14 0.18 1" specular="0.40" shininess="0.55"/>
    <material name="pcb_blue"        rgba="0.06 0.22 0.52 1" specular="0.42" shininess="0.55"/>
    <material name="rtk_white"       rgba="0.84 0.87 0.91 1" specular="0.42" shininess="0.62" reflectance="0.04"/>
    <material name="eo_sapphire"     rgba="0.08 0.42 0.92 1" specular="0.98" shininess="0.98" reflectance="0.32"/>
    <material name="gold_lens"       rgba="0.90 0.70 0.18 1" specular="0.98" shininess="0.98" reflectance="0.32"/>
    <material name="accent_blue"     rgba="0.12 0.56 0.88 1" specular="0.65" shininess="0.76"/>
    <material name="px4_orange"      rgba="0.96 0.43 0.06 1" specular="0.35" shininess="0.48"/>
    <material name="nvidia_green"    rgba="0.46 0.78 0.02 1" specular="0.55" shininess="0.68"/>
    <material name="xt90_yellow"     rgba="0.96 0.80 0.05 1" specular="0.35" shininess="0.45"/>
    <material name="led_green"       rgba="0.10 0.95 0.34 1" emission="0.45"/>
    <material name="led_red"         rgba="0.96 0.16 0.14 1" emission="0.45"/>
    <material name="led_blue"        rgba="0.16 0.64 1.00 1" emission="0.45"/>
    <material name="led_cyan"        rgba="0.06 0.88 1.00 1" emission="0.45"/>
    <material name="lidar_red_optic" rgba="0.88 0.08 0.14 1" specular="0.92" shininess="0.95"/>{extra_accents}"""

    return f"""    <!-- Multi-Layer 2D PBR Textures (sRGB basecolor + linear normal/roughness/metallic) -->
    <texture name="carbon_basecolor" type="2d" file="{p}carbon_basecolor.png" colorspace="sRGB"/>
    <texture name="carbon_normal" type="2d" file="{p}carbon_normal.png" colorspace="linear"/>
    <texture name="carbon_roughness" type="2d" file="{p}carbon_roughness.png" colorspace="linear"/>

    <texture name="alu_basecolor" type="2d" file="{p}alu_basecolor.png" colorspace="sRGB"/>
    <texture name="alu_normal" type="2d" file="{p}alu_normal.png" colorspace="linear"/>
    <texture name="alu_roughness" type="2d" file="{p}alu_roughness.png" colorspace="linear"/>
    <texture name="alu_metallic" type="2d" file="{p}alu_metallic.png" colorspace="linear"/>

    <texture name="pcb_basecolor" type="2d" file="{p}pcb_basecolor.png" colorspace="sRGB"/>
    <texture name="pcb_normal" type="2d" file="{p}pcb_normal.png" colorspace="linear"/>
    <texture name="pcb_roughness" type="2d" file="{p}pcb_roughness.png" colorspace="linear"/>
    <texture name="pcb_metallic" type="2d" file="{p}pcb_metallic.png" colorspace="linear"/>

    <texture name="beadblast_normal" type="2d" file="{p}beadblast_normal.png" colorspace="linear"/>
    <texture name="beadblast_roughness" type="2d" file="{p}beadblast_roughness.png" colorspace="linear"/>

    <texture name="matte_polymer_normal" type="2d" file="{p}matte_polymer_normal.png" colorspace="linear"/>
    <texture name="matte_polymer_roughness" type="2d" file="{p}matte_polymer_roughness.png" colorspace="linear"/>

    <!-- Multi-Layer PBR Materials -->
    <material name="carbon_weave" texrepeat="2 2" metallic="0.05" roughness="1.0" specular="0.55" shininess="0.72" reflectance="0.06">
      <layer texture="carbon_basecolor" role="rgb"/>
      <layer texture="carbon_normal" role="normal"/>
      <layer texture="carbon_roughness" role="roughness"/>
    </material>
    <material name="brushed_alu_mat" texrepeat="2 2" metallic="1.0" roughness="1.0" specular="0.72" shininess="0.76" reflectance="0.16">
      <layer texture="alu_basecolor" role="rgb"/>
      <layer texture="alu_normal" role="normal"/>
      <layer texture="alu_roughness" role="roughness"/>
      <layer texture="alu_metallic" role="metallic"/>
    </material>
    <material name="pcb_trace_mat" texrepeat="2 2" metallic="1.0" roughness="1.0" specular="0.42" shininess="0.58">
      <layer texture="pcb_basecolor" role="rgb"/>
      <layer texture="pcb_normal" role="normal"/>
      <layer texture="pcb_roughness" role="roughness"/>
      <layer texture="pcb_metallic" role="metallic"/>
    </material>
    <material name="gunmetal" rgba="0.18 0.20 0.24 1" metallic="0.82" roughness="1.0" specular="0.72" shininess="0.80" reflectance="0.10">
      <layer texture="beadblast_normal" role="normal"/>
      <layer texture="beadblast_roughness" role="roughness"/>
    </material>
    <material name="cnc_red" rgba="0.76 0.12 0.13 1" metallic="0.78" roughness="1.0" specular="0.72" shininess="0.78" reflectance="0.10">
      <layer texture="beadblast_normal" role="normal"/>
      <layer texture="beadblast_roughness" role="roughness"/>
    </material>
    <material name="px4_case" rgba="0.14 0.15 0.18 1" metallic="0.65" roughness="1.0" specular="0.58" shininess="0.70">
      <layer texture="beadblast_normal" role="normal"/>
      <layer texture="beadblast_roughness" role="roughness"/>
    </material>
    <material name="fireproof_case" rgba="0.88 0.30 0.05 1" metallic="0.04" roughness="1.0" specular="0.35" shininess="0.48">
      <layer texture="matte_polymer_normal" role="normal"/>
      <layer texture="matte_polymer_roughness" role="roughness"/>
    </material>
    <material name="rubber_black" rgba="0.08 0.08 0.09 1" metallic="0.0" roughness="1.0" specular="0.14" shininess="0.18">
      <layer texture="matte_polymer_normal" role="normal"/>
      <layer texture="matte_polymer_roughness" role="roughness"/>
    </material>

    <!-- Calibrated Scalar PBR Materials (Hardware Accents, Optics & Indicators) -->
    <material name="prop_carbon" rgba="0.10 0.11 0.13 1" metallic="0.08" roughness="0.32" specular="0.52" shininess="0.72" reflectance="0.05"/>
    <material name="prop_tip_yellow" rgba="0.96 0.78 0.08 1" metallic="0.05" roughness="0.36" specular="0.45" shininess="0.62"/>
    <material name="cnc_alu" rgba="0.68 0.72 0.77 1" metallic="0.92" roughness="0.24" specular="0.78" shininess="0.82" reflectance="0.16"/>
    <material name="copper_coil" rgba="0.84 0.46 0.18 1" metallic="0.94" roughness="0.26" specular="0.82" shininess="0.82" reflectance="0.12"/>
    <material name="esc_body" rgba="0.12 0.14 0.18 1" metallic="0.06" roughness="0.52" specular="0.40" shininess="0.55"/>
    <material name="pcb_blue" rgba="0.06 0.22 0.52 1" metallic="0.08" roughness="0.44" specular="0.42" shininess="0.55"/>
    <material name="rtk_white" rgba="0.84 0.87 0.91 1" metallic="0.02" roughness="0.36" specular="0.42" shininess="0.62" reflectance="0.04"/>
    <material name="eo_sapphire" rgba="0.08 0.42 0.92 1" metallic="0.15" roughness="0.08" specular="0.98" shininess="0.98" reflectance="0.32"/>
    <material name="gold_lens" rgba="0.90 0.70 0.18 1" metallic="0.94" roughness="0.14" specular="0.98" shininess="0.98" reflectance="0.32"/>
    <material name="accent_blue" rgba="0.12 0.56 0.88 1" metallic="0.55" roughness="0.30" specular="0.65" shininess="0.76"/>
    <material name="px4_orange" rgba="0.96 0.43 0.06 1" metallic="0.05" roughness="0.48" specular="0.35" shininess="0.48"/>
    <material name="nvidia_green" rgba="0.46 0.78 0.02 1" metallic="0.35" roughness="0.34" specular="0.55" shininess="0.68"/>
    <material name="xt90_yellow" rgba="0.95 0.79 0.06 1" metallic="0.02" roughness="0.46" specular="0.35" shininess="0.45"/>
    <material name="led_green" rgba="0.10 0.95 0.34 1" metallic="0.05" roughness="0.22" emission="0.45"/>
    <material name="led_red" rgba="0.96 0.16 0.14 1" metallic="0.05" roughness="0.22" emission="0.45"/>
    <material name="led_blue" rgba="0.16 0.64 1.00 1" metallic="0.05" roughness="0.22" emission="0.45"/>
    <material name="led_cyan" rgba="0.06 0.88 1.00 1" metallic="0.05" roughness="0.22" emission="0.45"/>
    <material name="lidar_red_optic" rgba="0.88 0.08 0.14 1" metallic="0.18" roughness="0.10" specular="0.92" shininess="0.95"/>{extra_accents}"""


def _deg2rad(deg: float) -> float:
    return math.radians(deg)


# ---------------------------------------------------------------------------
# 1. Standalone SimReady .mjz-Ready Asset (`assets/hk_hillfire_uav/model.xml`)
# ---------------------------------------------------------------------------
def write_simready_uav_asset(asset_dir: Path) -> Path:
    """
    Emit a 100% `mujoco_asset_standards.md`-compliant standalone SimReady UAV asset
    in `asset_dir/model.xml` (ready for `mujoco-audit`, `mujoco-showcase-shot`, and `.mjz` export).

    Exact MTOW = 4.50 kg distributed physically across `group="3"` collision primitives:
      - Chassis core + nose tongue + LiPo battery: 1.35 + 0.05 + 1.45 = 2.85 kg
      - Avionics/Nav/Comms (PX4, Jetson, Mesh+dipoles, RTK, LiDAR, 4G, ADS-B): 0.61 kg
      - 4× Carbon Arms + 4× BLDC Motors: 4 × (0.10 + 0.10) = 0.80 kg
      - Carbon T-Skid Landing Gear (2 skids + 4 struts): 0.12 kg
      - Articulated 2-Axis EO/LWIR Gimbal (`gimbal_roll` 0.04 + `gimbal_pitch` 0.06): 0.10 kg
      - 4× Articulated NACA-2412 Rotors (`4 × 0.005`): 0.02 kg
      Total = 4.50 kg.
    """
    z0 = SIMREADY_Z_OFFSET
    arm = 0.23

    # Visual mesh declarations with `inertia="shell"` so compile-time volume checks never fail on thin trims
    mesh_lines = "\n".join(
        f'    <mesh name="{name}_vis" file="{name}.obj" inertia="shell"/>'
        for name in MESH_NAMES
    )

    # 8 CNC standoffs + top deck hex bolts (all named, class="visual")
    standoffs_xml = []
    for k in range(8):
        ang = math.radians(22.5 + 45.0 * k)
        sx = 0.112 * math.cos(ang)
        sy = 0.112 * math.sin(ang)
        standoffs_xml.append(
            f'      <geom name="deck_standoff_{k}_visual" class="visual" type="cylinder" '
            f'pos="{sx:.4f} {sy:.4f} {0.027+z0:.4f}" size="0.0052 0.022" material="brushed_alu_mat"/>\n'
            f'      <geom name="deck_bolt_{k}_visual" class="visual" type="cylinder" '
            f'pos="{sx:.4f} {sy:.4f} {0.058+z0:.4f}" size="0.0042 0.0016" material="cnc_alu"/>'
        )
    bolt_idx = 0
    for deg in (45.0, 135.0, -135.0, -45.0):
        rad = math.radians(deg)
        for off in (-0.016, 0.016):
            bx = 0.136 * math.cos(rad) - off * math.sin(rad)
            by = 0.136 * math.sin(rad) + off * math.cos(rad)
            standoffs_xml.append(
                f'      <geom name="arm_lug_bolt_{bolt_idx}_visual" class="visual" type="cylinder" '
                f'pos="{bx:.4f} {by:.4f} {0.058+z0:.4f}" size="0.0036 0.0014" material="cnc_alu"/>'
            )
            bolt_idx += 1

    # 4 PX4 vibration dampers & 4 gimbal hourglass dampers
    px4_dampers = []
    gimbal_dampers = []
    d_idx = 0
    for dx in (-1, 1):
        for dy in (-1, 1):
            px4_dampers.append(
                f'      <geom name="px4_damper_{d_idx}_visual" class="visual" type="cylinder" '
                f'pos="{0.044 + dx*0.022:.4f} {dy*0.018:.4f} {0.060+z0:.4f}" size="0.0055 0.0040" material="px4_orange"/>'
            )
            gimbal_dampers.append(
                f'      <geom name="gimbal_damper_{d_idx}_visual" class="visual" type="mesh" mesh="gimbal_damper_vis" '
                f'pos="{0.122 + dx*0.022:.4f} {dy*0.022:.4f} {-0.0105+z0:.4f}" material="rubber_black"/>'
            )
            d_idx += 1

    # 4-bar green SoC LED strip on battery rear face
    batt_soc_leds = [
        f'      <geom name="battery_soc_led_{bk}_visual" class="visual" type="box" '
        f'pos="-0.1065 {-0.015 + bk*0.010:.4f} {-0.036+z0:.4f}" size="0.0015 0.0032 0.0022" material="led_green"/>'
        for bk in range(4)
    ]

    # 4 X-Configuration Arms + Multi-Part Collision Hulls + Articulated Rotors
    arm_specs = [
        ("fl", +arm, +arm, +45.0,  "ccw", "led_green"),
        ("fr", +arm, -arm, -45.0,  "cw",  "led_red"),
        ("rl", -arm, +arm, +135.0, "cw",  "led_blue"),
        ("rr", -arm, -arm, -135.0, "ccw", "led_blue"),
    ]
    arms_xml = []
    for tag, mx, my, deg, spin_tag, led_mat in arm_specs:
        rad = _deg2rad(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = 0.44 * mx, 0.44 * my
        ex, ey = 0.67 * mx, 0.67 * my
        kx = cx - 0.018 * sa
        ky = cy + 0.018 * ca
        arms_xml.append(f"""
      <!-- Arm {tag}: Visual CAD Assembly (group="2") -->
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

      <!-- Arm {tag}: Semantic Physics Colliders (group="3", Blue Arm/Motor) -->
      <geom name="arm_{tag}_boom_col" class="collision" type="capsule"
            fromto="{0.26*mx:.4f} {0.26*my:.4f} {0.023+z0:.4f} {0.97*mx:.4f} {0.97*my:.4f} {0.025+z0:.4f}"
            size="0.0175" mass="0.10" rgba="0.25 0.55 0.90 0.48"/>
      <geom name="motor_{tag}_col" class="collision" type="cylinder"
            pos="{mx:.4f} {my:.4f} {0.0405+z0:.4f}" size="0.030 0.0405"
            mass="0.10" rgba="0.25 0.55 0.90 0.50"/>

      <!-- Motor Thrust Application Site (group="4") -->
      <site name="motor_site_{tag}" group="4" type="sphere"
            pos="{mx:.4f} {my:.4f} {0.066+z0:.4f}" size="0.012" rgba="0.95 0.25 0.25 0.40"/>

      <!-- Articulated Sculpted Twisted NACA-2412 Propeller Body -->
      <body name="rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.062+z0:.4f}">
        <joint name="rotor_{tag}_spin_joint" type="hinge" axis="0 0 1"
               range="-3.14159 3.14159" damping="0.01" armature="0.002"
               frictionloss="0.005" solreflimit="0.005 1" solreffriction="0.004 1"/>
        <geom name="rotor_{tag}_blade_visual" class="visual" type="mesh"
              mesh="propeller_{spin_tag}_vis" material="prop_carbon"/>
        <geom name="rotor_{tag}_tip_visual" class="visual" type="mesh"
              mesh="prop_tip_{spin_tag}_vis" material="prop_tip_yellow"/>
        <geom name="rotor_{tag}_bolt_p_visual" class="visual" type="cylinder"
              pos="0.016 0 0.006" size="0.0030 0.0018" material="cnc_alu"/>
        <geom name="rotor_{tag}_bolt_n_visual" class="visual" type="cylinder"
              pos="-0.016 0 0.006" size="0.0030 0.0018" material="cnc_alu"/>
        <geom name="rotor_{tag}_blade_col" class="collision" type="box"
              pos="0 0 0.002" size="0.174 0.014 0.005"
              mass="0.005" rgba="0.88 0.35 0.65 0.48"/>
      </body>""")

    # Dipole antenna angles in radians (matching euler="-22 -20 0" and "22 -20 0" deg)
    dip_l_r = f"{_deg2rad(-22.0):.6f} {_deg2rad(-20.0):.6f} 0"
    dip_r_r = f"{_deg2rad(22.0):.6f} {_deg2rad(-20.0):.6f} 0"
    pi_rad = f"{math.pi:.6f}"
    half_pi = f"{0.5 * math.pi:.6f}"
    neg_half_pi = f"{-0.5 * math.pi:.6f}"

    xml = f"""<mujoco model="hk_hillfire_uav">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <default>
    <default class="hk_hillfire_uav">
      <joint damping="0.04" armature="0.005" frictionloss="0.025" solreflimit="0.005 1" solreffriction="0.004 1"/>
      <default class="visual">
        <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="collision">
        <geom group="3" contype="1" conaffinity="1" condim="4"
              friction="0.85 0.02 0.005" solref="0.005 1" solimp="0.95 0.99 0.001"
              margin="0" rgba="0.20 0.75 0.35 0.48"/>
      </default>
    </default>
  </default>

  <asset>
{_pbr_textures_and_materials_xml(tex_prefix="", include_uav_accents=False)}

    <!-- 42 Watertight Aerospace CAD Visual Meshes (inertia="shell") -->
{mesh_lines}
  </asset>

  <worldbody>
    <!-- Canonical Root Body: semantic snake_case name, zero transform, NO freejoint, feet flush at z = 0.000 m -->
    <body name="hk_hillfire_uav" childclass="hk_hillfire_uav">
      <!-- ==================== SEMANTIC AFFORDANCE & SENSOR SITES (group="4") ==================== -->
      <site name="imu_site" group="4" type="sphere"
            pos="0.044 0 {0.079+z0:.4f}" size="0.012" rgba="0.15 0.80 0.85 0.40"/>
      <site name="lidar_site" group="4" type="cylinder"
            pos="0.045 0.048 {-0.022+z0:.4f}" euler="{pi_rad} 0 0"
            size="0.008 0.008" rgba="0.15 0.80 0.85 0.40"/>
      <site name="landing_support_site" group="4" type="box"
            pos="0 0 0.006" size="0.185 0.145 0.006" rgba="0.15 0.80 0.85 0.28"/>

      <!-- ==================== MULTI-PART SEMANTIC COLLIDERS (group="3", exact 4.38 kg root) ==================== -->
      <!-- Primary Carbon Chassis Core + Nose/Gimbal Isolation Mount + Underside 6S LiPo Pack (Green: 2.85 kg) -->
      <geom name="chassis_core_col" class="collision" type="box"
            pos="0 0 {0.027+z0:.4f}" size="0.126 0.106 0.029"
            mass="1.35" rgba="0.20 0.75 0.35 0.48"/>
      <geom name="chassis_nose_gimbal_mount_col" class="collision" type="box"
            pos="0.128 0 {-0.010+z0:.4f}" size="0.036 0.042 0.018"
            mass="0.05" rgba="0.20 0.75 0.35 0.48"/>
      <geom name="battery_pack_col" class="collision" type="box"
            pos="-0.022 0.008 {-0.041+z0:.4f}" size="0.088 0.056 0.039"
            mass="1.45" rgba="0.20 0.75 0.35 0.50"/>

      <!-- Avionics, Navigation & Comms Stack Colliders (Cyan/Teal: 0.61 kg) -->
      <geom name="px4_cube_col" class="collision" type="box"
            pos="0.044 0 {0.076+z0:.4f}" size="0.033 0.026 0.0195"
            mass="0.12" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="jetson_compute_col" class="collision" type="box"
            pos="-0.048 0 {0.076+z0:.4f}" size="0.042 0.034 0.016"
            mass="0.16" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="rollcage_left_col" class="collision" type="capsule"
            fromto="-0.098 0.056 {0.072+z0:.4f} 0.082 0.056 {0.072+z0:.4f}"
            size="0.010" mass="0.01" rgba="0.18 0.72 0.85 0.46"/>
      <geom name="rollcage_right_col" class="collision" type="capsule"
            fromto="-0.098 -0.056 {0.072+z0:.4f} 0.082 -0.056 {0.072+z0:.4f}"
            size="0.010" mass="0.01" rgba="0.18 0.72 0.85 0.46"/>
      <geom name="mesh_radio_col" class="collision" type="box"
            pos="-0.106 0 {0.028+z0:.4f}" size="0.024 0.034 0.015"
            mass="0.10" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="mesh_dipole_left_col" class="collision" type="capsule"
            fromto="-0.118 0.020 {0.045+z0:.4f} -0.154 0.060 {0.136+z0:.4f}"
            size="0.0065" mass="0.01" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="mesh_dipole_right_col" class="collision" type="capsule"
            fromto="-0.118 -0.020 {0.045+z0:.4f} -0.154 -0.060 {0.136+z0:.4f}"
            size="0.0065" mass="0.01" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="rtk_mast_col" class="collision" type="capsule"
            fromto="0.012 0.068 {0.056+z0:.4f} 0.012 0.068 {0.165+z0:.4f}"
            size="0.008" mass="0.02" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="rtk_dome_col" class="collision" type="cylinder"
            pos="0.012 0.068 {0.178+z0:.4f}" size="0.036 0.016"
            mass="0.06" rgba="0.18 0.72 0.85 0.50"/>
      <geom name="lidar_pod_col" class="collision" type="box"
            pos="0.045 0.052 {-0.014+z0:.4f}" size="0.020 0.016 0.013"
            mass="0.04" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="cellular_mod_col" class="collision" type="box"
            pos="0.010 -0.098 {0.060+z0:.4f}" size="0.018 0.016 0.046"
            mass="0.04" rgba="0.18 0.72 0.85 0.48"/>
      <geom name="adsb_rx_col" class="collision" type="box"
            pos="0.072 -0.052 {0.104+z0:.4f}" size="0.017 0.014 0.050"
            mass="0.03" rgba="0.18 0.72 0.85 0.48"/>

      <!-- Reinforced Carbon T-Skid Landing Gear Colliders (Gold: 0.12 kg, exact bottom z = 0.0000 m!) -->
      <geom name="skid_left_rail_col" class="collision" type="capsule"
            fromto="-0.174 0.132 0.0142 0.174 0.132 0.0142"
            size="0.0142" mass="0.030" rgba="0.90 0.80 0.15 0.54"/>
      <geom name="skid_right_rail_col" class="collision" type="capsule"
            fromto="-0.174 -0.132 0.0142 0.174 -0.132 0.0142"
            size="0.0142" mass="0.030" rgba="0.90 0.80 0.15 0.54"/>
      <geom name="skid_left_brace_col" class="collision" type="capsule"
            fromto="-0.084 0.109 {-0.086+z0:.4f} 0.084 0.109 {-0.086+z0:.4f}"
            size="0.006" mass="0.005" rgba="0.90 0.80 0.15 0.50"/>
      <geom name="skid_right_brace_col" class="collision" type="capsule"
            fromto="-0.084 -0.109 {-0.086+z0:.4f} 0.084 -0.109 {-0.086+z0:.4f}"
            size="0.006" mass="0.005" rgba="0.90 0.80 0.15 0.50"/>
      <geom name="skid_left_strut_rear_col" class="collision" type="capsule"
            fromto="-0.068 0.082 {z0:.4f} -0.098 0.132 0.020"
            size="0.013" mass="0.0125" rgba="0.90 0.80 0.15 0.50"/>
      <geom name="skid_left_strut_front_col" class="collision" type="capsule"
            fromto="0.068 0.082 {z0:.4f} 0.098 0.132 0.020"
            size="0.013" mass="0.0125" rgba="0.90 0.80 0.15 0.50"/>
      <geom name="skid_right_strut_rear_col" class="collision" type="capsule"
            fromto="-0.068 -0.082 {z0:.4f} -0.098 -0.132 0.020"
            size="0.013" mass="0.0125" rgba="0.90 0.80 0.15 0.50"/>
      <geom name="skid_right_strut_front_col" class="collision" type="capsule"
            fromto="0.068 -0.082 {z0:.4f} 0.098 -0.132 0.020"
            size="0.013" mass="0.0125" rgba="0.90 0.80 0.15 0.50"/>

      <!-- ==================== 1. CHAMFERED CNC 650mm CARBON AIRFRAME & PDB (group="2") ==================== -->
      <geom name="chassis_plate_bot_visual" class="visual" type="mesh" mesh="chassis_plate_bot_vis"
            pos="0 0 {0.002+z0:.4f}" material="carbon_weave"/>
      <geom name="chassis_plate_top_visual" class="visual" type="mesh" mesh="chassis_plate_top_vis"
            pos="0 0 {0.052+z0:.4f}" material="carbon_weave"/>
      <geom name="chassis_accent_trim_visual" class="visual" type="mesh" mesh="chassis_accent_trim_vis"
            pos="0 0 {0.049+z0:.4f}" material="accent_blue"/>
      <geom name="fuselage_side_cowls_visual" class="visual" type="mesh" mesh="fuselage_side_cowls_vis"
            pos="0 0 {z0:.4f}" material="gunmetal"/>
      <geom name="central_pdb_visual" class="visual" type="box"
            pos="0 0 {0.015+z0:.4f}" size="0.070 0.068 0.0038" material="pcb_trace_mat"/>
{chr(10).join(standoffs_xml)}

      <!-- ==================== 2. FLIGHT CONTROLLER (PIXHAWK / PX4 CUBE) ==================== -->
{chr(10).join(px4_dampers)}
      <geom name="px4_carrier_visual" class="visual" type="mesh" mesh="px4_carrier_vis"
            pos="0.044 0 {0.066+z0:.4f}" material="pcb_blue"/>
      <geom name="px4_cube_visual" class="visual" type="mesh" mesh="px4_cube_case_vis"
            pos="0.044 0 {0.080+z0:.4f}" material="px4_case"/>
      <geom name="px4_orange_collar_visual" class="visual" type="box"
            pos="0.044 0 {0.0935+z0:.4f}" size="0.012 0.012 0.0008" material="px4_orange"/>
      <geom name="px4_status_led_visual" class="visual" type="box"
            pos="0.0665 0 {0.080+z0:.4f}" size="0.0018 0.009 0.0028" material="led_green"/>

      <!-- ==================== 3. EDGE AI COMPUTE (NVIDIA JETSON ORIN NANO) ==================== -->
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
      <geom name="avionics_rollcage_visual" class="visual" type="mesh" mesh="avionics_rollcage_vis"
            pos="0 0 {z0:.4f}" material="gunmetal"/>
      <geom name="battery_cables_visual" class="visual" type="mesh" mesh="battery_cables_vis"
            pos="0 0 {z0:.4f}" material="rubber_black"/>

      <!-- ==================== 4. NAVIGATION SENSORS (RTK-GNSS + LASER ALTIMETER) ==================== -->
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

      <geom name="lidar_pod_visual" class="visual" type="mesh" mesh="lidar_pod_vis"
            pos="0.045 0.052 {-0.013+z0:.4f}" material="gunmetal"/>
      <geom name="lidar_tx_lens_visual" class="visual" type="cylinder"
            pos="0.045 0.046 {-0.0245+z0:.4f}" size="0.0052 0.0032" material="lidar_red_optic"/>
      <geom name="lidar_rx_lens_visual" class="visual" type="cylinder"
            pos="0.045 0.058 {-0.0245+z0:.4f}" size="0.0052 0.0032" material="eo_sapphire"/>

      <!-- ==================== 5. COMMS & SAFETY (AD-HOC MESH + 4G/5G + ADS-B IN) ==================== -->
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

      <geom name="cellular_modem_visual" class="visual" type="mesh" mesh="lidar_pod_vis"
            pos="0.010 -0.088 {0.028+z0:.4f}" material="gunmetal"/>
      <geom name="cellular_sma_visual" class="visual" type="cylinder"
            pos="0.010 -0.105 {0.036+z0:.4f}" size="0.0045 0.005" material="gold_lens"/>
      <geom name="cellular_paddle_visual" class="visual" type="mesh" mesh="cellular_paddle_vis"
            pos="0.010 -0.105 {0.039+z0:.4f}" material="rubber_black"/>

      <geom name="adsb_receiver_visual" class="visual" type="mesh" mesh="adsb_module_vis"
            pos="0.072 -0.052 {0.064+z0:.4f}" material="cnc_red"/>
      <geom name="adsb_sma_visual" class="visual" type="cylinder"
            pos="0.072 -0.052 {0.074+z0:.4f}" size="0.0048 0.0040" material="gold_lens"/>
      <geom name="adsb_coil_visual" class="visual" type="cylinder"
            pos="0.072 -0.052 {0.095+z0:.4f}" size="0.0052 0.0095" material="rubber_black"/>
      <geom name="adsb_whip_visual" class="visual" type="cylinder"
            pos="0.072 -0.052 {0.118+z0:.4f}" size="0.0024 0.036" material="gold_lens"/>

      <!-- ==================== 6. RUGGED FIREPROOF 6S 16,000 mAh SMART LiPo PACK ==================== -->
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

      <!-- ==================== 7. ARTICULATED 2-AXIS DUAL EO ZOOM / LWIR THERMAL GIMBAL ==================== -->
      <geom name="gimbal_mount_top_visual" class="visual" type="mesh" mesh="gimbal_mount_plate_vis"
            pos="0.122 0 {-0.002+z0:.4f}" material="carbon_weave"/>
{chr(10).join(gimbal_dampers)}
      <geom name="gimbal_mount_bot_visual" class="visual" type="mesh" mesh="gimbal_mount_plate_vis"
            pos="0.122 0 {-0.019+z0:.4f}" material="carbon_weave"/>

      <body name="gimbal_roll" pos="0.122 0 {-0.036+z0:.4f}">
        <joint name="gimbal_roll_joint" type="hinge" axis="1 0 0"
               range="-0.55 0.55" damping="0.04" armature="0.005"
               frictionloss="0.025" solreflimit="0.005 1" solreffriction="0.004 1"/>
        <geom name="gimbal_roll_motor_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
              pos="-0.024 0 0.002" material="gunmetal"/>
        <geom name="gimbal_roll_yoke_visual" class="visual" type="mesh" mesh="gimbal_roll_yoke_vis"
              pos="0 0 0" material="brushed_alu_mat"/>
        <geom name="gimbal_pitch_motor_left_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
              pos="0.008 0.043 -0.024" euler="0 0 {half_pi}" material="gunmetal"/>
        <geom name="gimbal_pitch_motor_right_visual" class="visual" type="mesh" mesh="gimbal_motor_drum_vis"
              pos="0.008 -0.043 -0.024" euler="0 0 {neg_half_pi}" material="gunmetal"/>
        <geom name="gimbal_roll_yoke_col" class="collision" type="box"
              pos="-0.008 0 -0.010" size="0.024 0.046 0.018"
              mass="0.04" rgba="0.95 0.55 0.15 0.50"/>

        <body name="gimbal_pitch" pos="0.008 0 -0.024">
          <joint name="gimbal_pitch_joint" type="hinge" axis="0 1 0"
                 range="-0.35 1.15" damping="0.04" armature="0.005"
                 frictionloss="0.025" solreflimit="0.005 1" solreffriction="0.004 1"/>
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
          <geom name="gimbal_turret_col" class="collision" type="box"
                pos="0.009 0 0.001" size="0.042 0.037 0.027"
                mass="0.06" rgba="0.95 0.55 0.15 0.52"/>
          <site name="eo_camera_site" group="4" type="sphere"
                pos="0.052 0.0165 0" size="0.010" rgba="0.95 0.80 0.15 0.40"/>
        </body>
      </body>

      <!-- ==================== 8. REINFORCED CARBON T-SKID LANDING GEAR (Visual group="2") ==================== -->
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
{"".join(arms_xml)}
    </body>
  </worldbody>

  <contact>
    <exclude name="chassis_gimbal_roll_exclude" body1="hk_hillfire_uav" body2="gimbal_roll"/>
    <exclude name="chassis_gimbal_pitch_exclude" body1="hk_hillfire_uav" body2="gimbal_pitch"/>
    <exclude name="gimbal_roll_pitch_exclude" body1="gimbal_roll" body2="gimbal_pitch"/>
    <exclude name="chassis_rotor_fl_exclude" body1="hk_hillfire_uav" body2="rotor_fl"/>
    <exclude name="chassis_rotor_fr_exclude" body1="hk_hillfire_uav" body2="rotor_fr"/>
    <exclude name="chassis_rotor_rl_exclude" body1="hk_hillfire_uav" body2="rotor_rl"/>
    <exclude name="chassis_rotor_rr_exclude" body1="hk_hillfire_uav" body2="rotor_rr"/>
  </contact>

  <actuator>
    <general name="motor_fl_thrust" site="motor_site_fl" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <general name="motor_fr_thrust" site="motor_site_fr" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="motor_rl_thrust" site="motor_site_rl" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="motor_rr_thrust" site="motor_site_rr" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <position name="gimbal_roll_servo" joint="gimbal_roll_joint" kp="1.2" kv="0.14" ctrlrange="-0.55 0.55"/>
    <position name="gimbal_pitch_servo" joint="gimbal_pitch_joint" kp="1.2" kv="0.14" ctrlrange="-0.35 1.15"/>
  </actuator>

  <sensor>
    <subtreecom name="hk_hillfire_uav_com" body="hk_hillfire_uav"/>
    <accelerometer name="imu_accelerometer" site="imu_site"/>
    <gyro name="imu_gyroscope" site="imu_site"/>
    <magnetometer name="imu_magnetometer" site="imu_site"/>
    <framepos name="rtk_position" objtype="site" objname="imu_site"/>
    <framequat name="rtk_orientation" objtype="site" objname="imu_site"/>
    <rangefinder name="laser_altimeter" site="lidar_site"/>
  </sensor>
</mujoco>
"""
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_xml = asset_dir / "model.xml"
    out_xml.write_text(xml, encoding="utf-8")
    return out_xml


# ---------------------------------------------------------------------------
# 2. Full 6-DOF Flight & 4-UAV HK Hillside Swarm Scenes (MuJoCo 3.17 + PBR)
# ---------------------------------------------------------------------------
def mesh_assets_xml(scale: float) -> str:
    sc = f"{scale:.4f} {scale:.4f} {scale:.4f}"
    lines = [
        f'    <mesh name="{name}" file="../assets/meshes/{name}.obj" scale="{sc}" inertia="shell"/>'
        for name in MESH_NAMES
    ]
    return "\n".join(lines)


def uav_body_xml(idx: int, init_pos, accent_mat: str, scale: float = 1.0, detailed: bool = True) -> str:
    """
    Build a 1-to-1 Table-3.1 industrial 650 mm, 4.50 kg Hill-Fire UAV MJCF body using upgraded
    watertight CAD meshes, multi-layer PBR materials, and visible `group="3"` multi-part colliders.
    """
    s = scale
    arm = 0.23 * s
    prop_r = 0.175 * s
    px, py, pz = init_pos

    standoffs_xml = []
    for k in range(8):
        ang = math.radians(22.5 + 45.0 * k)
        sx = 0.112 * s * math.cos(ang)
        sy = 0.112 * s * math.sin(ang)
        standoffs_xml.append(
            f'<geom group="2" type="cylinder" pos="{sx:.4f} {sy:.4f} {0.027*s:.4f}" '
            f'size="{0.0052*s:.4f} {0.022*s:.4f}" material="brushed_alu_mat" contype="0" conaffinity="0"/>'
            f'<geom group="2" type="cylinder" pos="{sx:.4f} {sy:.4f} {0.058*s:.4f}" '
            f'size="{0.0042*s:.4f} {0.0016*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
        )
    for deg in (45.0, 135.0, -135.0, -45.0):
        rad = math.radians(deg)
        for off in (-0.016, 0.016):
            bx = (0.136 * math.cos(rad) - off * math.sin(rad)) * s
            by = (0.136 * math.sin(rad) + off * math.cos(rad)) * s
            standoffs_xml.append(
                f'<geom group="2" type="cylinder" pos="{bx:.4f} {by:.4f} {0.058*s:.4f}" '
                f'size="{0.0036*s:.4f} {0.0014*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
            )

    arm_specs = [
        ("fl", +arm, +arm, +45.0,  "ccw", "led_green"),
        ("fr", +arm, -arm, -45.0,  "cw",  "led_red"),
        ("rl", -arm, +arm, +135.0, "cw",  "led_blue"),
        ("rr", -arm, -arm, -135.0, "ccw", "led_blue"),
    ]

    arms_xml = []
    for tag, mx, my, deg, spin_tag, led_mat in arm_specs:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = 0.44 * mx, 0.44 * my
        ex, ey = 0.67 * mx, 0.67 * my
        kx = cx - 0.018 * s * sa
        ky = cy + 0.018 * s * ca

        extra_arm = ""
        if detailed:
            extra_arm = (
                f'<geom group="2" type="mesh" mesh="clamp_knob" pos="{kx:.4f} {ky:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}" '
                f'material="brushed_alu_mat" contype="0" conaffinity="0"/>\n'
                f'<geom group="2" type="mesh" mesh="esc_heatsink" pos="{ex:.4f} {ey:.4f} {0.035*s:.4f}" euler="0 0 {deg:.1f}" '
                f'material="brushed_alu_mat" contype="0" conaffinity="0"/>\n'
                f'<geom group="2" type="capsule" fromto="{0.44*mx:.4f} {0.44*my:.4f} {0.011*s:.4f} {0.93*mx:.4f} {0.93*my:.4f} {0.014*s:.4f}" '
                f'size="{0.0028*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>\n'
                f'<geom group="2" type="sphere" pos="{(ex - 0.016*s*sa):.4f} {(ey + 0.016*s*ca):.4f} {0.026*s:.4f}" '
                f'size="{0.0028*s:.4f}" material="led_green" contype="0" conaffinity="0"/>\n'
            )

        arms_xml.append(f"""
        <!-- Arm {tag}: Carbon Boom, CNC Folding Clamp, 40A ESC, Vented BLDC Motor & Twisted NACA Propeller -->
        <geom name="uav{idx}_arm_{tag}" group="2" type="capsule" fromto="{0.26*mx:.4f} {0.26*my:.4f} {0.023*s:.4f} {0.97*mx:.4f} {0.97*my:.4f} {0.025*s:.4f}"
              size="{0.0125*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="folding_clamp" pos="{cx:.4f} {cy:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}"
              material="cnc_red" contype="0" conaffinity="0"/>
        <geom name="uav{idx}_esc_{tag}" group="2" type="mesh" mesh="esc_housing" pos="{ex:.4f} {ey:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}"
              material="esc_body" contype="0" conaffinity="0"/>
        {extra_arm}
        <geom group="2" type="mesh" mesh="motor_mount_base" pos="{mx:.4f} {my:.4f} {0.025*s:.4f}" euler="0 0 {deg:.1f}"
              material="carbon_weave" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="motor_stator" pos="{mx:.4f} {my:.4f} {0.032*s:.4f}"
              material="copper_coil" contype="0" conaffinity="0"/>
        <geom name="uav{idx}_motor_{tag}" group="2" type="mesh" mesh="motor_bell" pos="{mx:.4f} {my:.4f} {0.039*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="motor_spinner" pos="{mx:.4f} {my:.4f} {0.064*s:.4f}"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <geom group="2" type="cylinder" pos="{mx:.4f} {my:.4f} {0.014*s:.4f}" size="{0.0115*s:.4f} {0.0035*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom group="2" type="sphere" pos="{mx:.4f} {my:.4f} {0.010*s:.4f}" size="{0.0092*s:.4f}"
              material="{led_mat}" contype="0" conaffinity="0"/>

        <!-- Arm/Motor group="3" Physics Colliders -->
        <geom group="3" type="capsule" fromto="{0.36*mx:.4f} {0.36*my:.4f} {0.024*s:.4f} {0.90*mx:.4f} {0.90*my:.4f} {0.025*s:.4f}"
              size="{0.0175*s:.4f}" rgba="0.25 0.55 0.90 0.48" contype="1" conaffinity="1"/>
        <geom group="3" type="cylinder" pos="{mx:.4f} {my:.4f} {0.044*s:.4f}" size="{0.030*s:.4f} {0.036*s:.4f}"
              rgba="0.25 0.55 0.90 0.50" contype="1" conaffinity="1"/>

        <site name="uav{idx}_motor_site_{tag}" group="4" pos="{mx:.4f} {my:.4f} {0.066*s:.4f}" size="0.01" rgba="0.95 0.25 0.25 0.35"/>

        <body name="uav{idx}_rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.062*s:.4f}">
          <inertial pos="0 0 0" mass="0.005" diaginertia="2e-6 2e-6 4e-6"/>
          <joint name="uav{idx}_prop_jnt_{tag}" type="hinge" axis="0 0 1" damping="0.0"/>
          <geom group="2" type="mesh" mesh="propeller_{spin_tag}" material="prop_carbon" contype="0" conaffinity="0"/>
          <geom group="2" type="mesh" mesh="prop_tip_{spin_tag}" material="prop_tip_yellow" contype="0" conaffinity="0"/>
          <geom group="2" type="cylinder" pos="{0.016*s:.4f} 0 {0.006*s:.4f}" size="{0.0030*s:.4f} {0.0018*s:.4f}"
                material="cnc_alu" contype="0" conaffinity="0"/>
          <geom group="2" type="cylinder" pos="{-0.016*s:.4f} 0 {0.006*s:.4f}" size="{0.0030*s:.4f} {0.0018*s:.4f}"
                material="cnc_alu" contype="0" conaffinity="0"/>
          <geom group="2" type="cylinder" size="{prop_r:.4f} {0.0010*s:.4f}" rgba="0.82 0.90 0.98 0.055" contype="0" conaffinity="0"/>
        </body>""")

    px4_dampers = []
    gimbal_dampers = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            px4_dampers.append(
                f'<geom group="2" type="cylinder" pos="{(0.044 + dx*0.022)*s:.4f} {(dy*0.018)*s:.4f} {0.060*s:.4f}" '
                f'size="{0.0055*s:.4f} {0.0040*s:.4f}" material="px4_orange" contype="0" conaffinity="0"/>'
            )
            gimbal_dampers.append(
                f'<geom group="2" type="mesh" mesh="gimbal_damper" pos="{(0.122 + dx*0.022)*s:.4f} {(dy*0.022)*s:.4f} {-0.0105*s:.4f}" '
                f'material="rubber_black" contype="0" conaffinity="0"/>'
            )

    batt_soc_leds = [
        f'<geom group="2" type="box" pos="{-0.1065*s:.4f} {(-0.015 + bk*0.010)*s:.4f} {-0.036*s:.4f}" '
        f'size="{0.0015*s:.4f} {0.0032*s:.4f} {0.0022*s:.4f}" material="led_green" contype="0" conaffinity="0"/>'
        for bk in range(4)
    ]

    jetson_extras = ""
    if detailed:
        jetson_extras = f"""
        <geom group="2" type="box" pos="{-0.086*s:.4f} {0.012*s:.4f} {0.069*s:.4f}" size="{0.005*s:.4f} {0.012*s:.4f} {0.006*s:.4f}"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <geom group="2" type="cylinder" pos="{-0.014*s:.4f} {0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom group="2" type="cylinder" pos="{-0.014*s:.4f} {-0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom group="2" type="cylinder" pos="{-0.082*s:.4f} {0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom group="2" type="cylinder" pos="{-0.082*s:.4f} {-0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="avionics_rollcage" pos="0 0 0" material="gunmetal" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="battery_cables" pos="0 0 0" material="rubber_black" contype="0" conaffinity="0"/>"""

    return f"""
    <body name="uav_{idx}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="uav{idx}_free"/>
      <!-- Exact Table 3.1 Mass Budget: 4.38 kg chassis/avionics/battery + 0.10 kg gimbal + 0.02 kg rotors = 4.50 kg -->
      <inertial pos="0 0 0.01" mass="4.38" diaginertia="0.041 0.041 0.074"/>
      <site name="uav{idx}_imu_site" group="4" pos="{0.044*s:.4f} 0 {0.079*s:.4f}" size="0.01" rgba="0.15 0.80 0.85 0.35"/>
      <site name="uav{idx}_lidar_site" group="4" pos="{0.045*s:.4f} {0.048*s:.4f} {-0.022*s:.4f}" euler="180 0 0" size="0.008" rgba="0.15 0.80 0.85 0.35"/>

      <!-- Upgraded SimReady Multi-Part group="3" Physics Colliders (hidden by default in renders, visible on toggle!) -->
      <geom name="uav{idx}_chassis_col" group="3" type="box" pos="0 0 {0.027*s:.4f}" size="{0.120*s:.4f} {0.106*s:.4f} {0.029*s:.4f}"
            rgba="0.20 0.75 0.35 0.48" contype="1" conaffinity="1"/>
      <geom name="uav{idx}_batt_col" group="3" type="box" pos="{-0.020*s:.4f} 0 {-0.046*s:.4f}" size="{0.088*s:.4f} {0.048*s:.4f} {0.034*s:.4f}"
            rgba="0.20 0.75 0.35 0.50" contype="1" conaffinity="1"/>
      <geom name="uav{idx}_skid_l_col" group="3" type="capsule"
            fromto="{-0.174*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {0.174*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0142*s:.4f}" rgba="0.90 0.80 0.15 0.54" contype="1" conaffinity="1"/>
      <geom name="uav{idx}_skid_r_col" group="3" type="capsule"
            fromto="{-0.174*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {0.174*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0142*s:.4f}" rgba="0.90 0.80 0.15 0.54" contype="1" conaffinity="1"/>

      <!-- ==================== 1. CHAMFERED CNC 650mm CARBON AIRFRAME & PDB ==================== -->
      <geom name="uav{idx}_plate_bot" group="2" type="mesh" mesh="chassis_plate_bot" pos="0 0 {0.002*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_plate_top" group="2" type="mesh" mesh="chassis_plate_top" pos="0 0 {0.052*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_accent" group="2" type="mesh" mesh="chassis_accent_trim" pos="0 0 {0.049*s:.4f}"
            material="{accent_mat}" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="fuselage_side_cowls" pos="0 0 0"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_pdb" group="2" type="box" pos="0 0 {0.015*s:.4f}" size="{0.070*s:.4f} {0.068*s:.4f} {0.0038*s:.4f}"
            material="pcb_trace_mat" contype="0" conaffinity="0"/>
      {''.join(standoffs_xml)}

      <!-- ==================== 2. FLIGHT CONTROLLER (PIXHAWK / PX4 CUBE) ==================== -->
      {''.join(px4_dampers)}
      <geom name="uav{idx}_px4_carrier" group="2" type="mesh" mesh="px4_carrier" pos="{0.044*s:.4f} 0 {0.066*s:.4f}"
            material="pcb_blue" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_px4_cube" group="2" type="mesh" mesh="px4_cube_case" pos="{0.044*s:.4f} 0 {0.080*s:.4f}"
            material="px4_case" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.044*s:.4f} 0 {0.0935*s:.4f}" size="{0.012*s:.4f} {0.012*s:.4f} {0.0008*s:.4f}"
            material="px4_orange" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.0665*s:.4f} 0 {0.080*s:.4f}" size="{0.0018*s:.4f} {0.009*s:.4f} {0.0028*s:.4f}"
            material="led_green" contype="0" conaffinity="0"/>

      <!-- ==================== 3. EDGE AI COMPUTE (NVIDIA JETSON ORIN NANO) ==================== -->
      <geom name="uav{idx}_jetson_pcb" group="2" type="box" pos="{-0.048*s:.4f} 0 {0.065*s:.4f}"
            size="{0.041*s:.4f} {0.033*s:.4f} {0.0035*s:.4f}" material="pcb_trace_mat" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_jetson_heatsink" group="2" type="mesh" mesh="jetson_heatsink" pos="{-0.048*s:.4f} 0 {0.074*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="jetson_fan_blades" pos="{-0.048*s:.4f} 0 {0.081*s:.4f}"
            material="prop_carbon" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="jetson_fan_ring" pos="{-0.048*s:.4f} 0 {0.087*s:.4f}"
            material="nvidia_green" contype="0" conaffinity="0"/>
      {jetson_extras}

      <!-- ==================== 4. NAVIGATION SENSORS (RTK-GNSS + LASER ALTIMETER) ==================== -->
      <geom group="2" type="mesh" mesh="rtk_mast_base" pos="{0.012*s:.4f} {0.068*s:.4f} {0.056*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.118*s:.4f}" size="{0.0046*s:.4f} {0.048*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_rtk_dome" group="2" type="mesh" mesh="rtk_dome" pos="{0.012*s:.4f} {0.068*s:.4f} {0.172*s:.4f}"
            material="rtk_white" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.173*s:.4f}" size="{0.0362*s:.4f} {0.0010*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.163*s:.4f}" size="{0.0335*s:.4f} {0.0022*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.166*s:.4f}" size="{0.0358*s:.4f} {0.0014*s:.4f}"
            material="led_cyan" contype="0" conaffinity="0"/>

      <geom name="uav{idx}_lidar_pod" group="2" type="mesh" mesh="lidar_pod" pos="{0.045*s:.4f} {0.052*s:.4f} {-0.013*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.045*s:.4f} {0.046*s:.4f} {-0.0245*s:.4f}" size="{0.0052*s:.4f} {0.0032*s:.4f}"
            material="lidar_red_optic" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.045*s:.4f} {0.058*s:.4f} {-0.0245*s:.4f}" size="{0.0052*s:.4f} {0.0032*s:.4f}"
            material="eo_sapphire" contype="0" conaffinity="0"/>

      <!-- ==================== 5. COMMS & SAFETY (AD-HOC MESH + 4G/5G + ADS-B IN) ==================== -->
      <geom name="uav{idx}_mesh_radio" group="2" type="mesh" mesh="mesh_radio_body" pos="{-0.106*s:.4f} 0 {0.028*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{-0.118*s:.4f} {0.020*s:.4f} {0.042*s:.4f}" size="{0.0048*s:.4f} {0.0045*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{-0.118*s:.4f} {-0.020*s:.4f} {0.042*s:.4f}" size="{0.0048*s:.4f} {0.0045*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="dipole_antenna" pos="{-0.118*s:.4f} {0.020*s:.4f} {0.045*s:.4f}" euler="-22 -20 0"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="dipole_antenna" pos="{-0.118*s:.4f} {-0.020*s:.4f} {0.045*s:.4f}" euler="22 -20 0"
            material="rubber_black" contype="0" conaffinity="0"/>

      <geom name="uav{idx}_cellular_mod" group="2" type="mesh" mesh="lidar_pod" pos="{0.010*s:.4f} {-0.088*s:.4f} {0.028*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.010*s:.4f} {-0.105*s:.4f} {0.036*s:.4f}" size="{0.0045*s:.4f} {0.005*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="cellular_paddle" pos="{0.010*s:.4f} {-0.105*s:.4f} {0.039*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>

      <geom name="uav{idx}_adsb_rx" group="2" type="mesh" mesh="adsb_module" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.064*s:.4f}"
            material="cnc_red" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.074*s:.4f}" size="{0.0048*s:.4f} {0.0040*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.095*s:.4f}" size="{0.0052*s:.4f} {0.0095*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.118*s:.4f}" size="{0.0024*s:.4f} {0.036*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>

      <!-- ==================== 6. RUGGED FIREPROOF 6S 16,000 mAh SMART LiPo PACK ==================== -->
      <geom group="2" type="box" pos="{-0.020*s:.4f} 0 {-0.010*s:.4f}" size="{0.088*s:.4f} {0.048*s:.4f} {0.0038*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_batt" group="2" type="mesh" mesh="battery_hardcase" pos="{-0.020*s:.4f} 0 {-0.046*s:.4f}"
            material="fireproof_case" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{-0.054*s:.4f} 0 {-0.046*s:.4f}" size="{0.0115*s:.4f} {0.0478*s:.4f} {0.0338*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.014*s:.4f} 0 {-0.046*s:.4f}" size="{0.0115*s:.4f} {0.0478*s:.4f} {0.0338*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{-0.054*s:.4f} {-0.0485*s:.4f} {-0.046*s:.4f}" size="{0.013*s:.4f} {0.0025*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.014*s:.4f} {-0.0485*s:.4f} {-0.046*s:.4f}" size="{0.013*s:.4f} {0.0025*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{-0.106*s:.4f} 0 {-0.054*s:.4f}" size="{0.0045*s:.4f} {0.020*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      {''.join(batt_soc_leds)}
      <geom group="2" type="box" pos="{-0.075*s:.4f} {0.048*s:.4f} {-0.026*s:.4f}" size="{0.0095*s:.4f} {0.0072*s:.4f} {0.0062*s:.4f}"
            material="xt90_yellow" contype="0" conaffinity="0"/>

      <!-- ==================== 7. ARTICULATED 2-AXIS DUAL EO ZOOM / LWIR THERMAL GIMBAL ==================== -->
      <geom group="2" type="mesh" mesh="gimbal_mount_plate" pos="{0.122*s:.4f} 0 {-0.002*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      {''.join(gimbal_dampers)}
      <geom group="2" type="mesh" mesh="gimbal_mount_plate" pos="{0.122*s:.4f} 0 {-0.019*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>

      <body name="uav{idx}_gimbal_roll" pos="{0.122*s:.4f} 0 {-0.036*s:.4f}">
        <inertial pos="0 0 0" mass="0.04" diaginertia="2e-4 2e-4 2e-4"/>
        <joint name="uav{idx}_gimbal_roll_jnt" type="hinge" axis="1 0 0" range="-0.55 0.55" damping="0.02" armature="0.005"/>
        <geom group="2" type="mesh" mesh="gimbal_motor_drum" pos="{-0.024*s:.4f} 0 {0.002*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="gimbal_roll_yoke" pos="0 0 0"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="gimbal_motor_drum" pos="{0.008*s:.4f} {0.043*s:.4f} {-0.024*s:.4f}" euler="0 0 90"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom group="2" type="mesh" mesh="gimbal_motor_drum" pos="{0.008*s:.4f} {-0.043*s:.4f} {-0.024*s:.4f}" euler="0 0 -90"
              material="gunmetal" contype="0" conaffinity="0"/>

        <body name="uav{idx}_gimbal_pitch" pos="{0.008*s:.4f} 0 {-0.024*s:.4f}">
          <inertial pos="0 0 0" mass="0.06" diaginertia="3e-4 3e-4 3e-4"/>
          <joint name="uav{idx}_gimbal_pitch_jnt" type="hinge" axis="0 1 0" range="-0.35 1.35" damping="0.02" armature="0.005"/>
          <geom name="uav{idx}_cam_body" group="2" type="mesh" mesh="gimbal_pitch_turret" pos="0 0 0"
                material="gunmetal" contype="0" conaffinity="0"/>
          <geom group="2" type="mesh" mesh="eo_lens_barrel" pos="{0.031*s:.4f} {0.0165*s:.4f} 0"
                material="carbon_weave" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_eo_lens" group="2" type="mesh" mesh="eo_lens_glass" pos="{0.031*s:.4f} {0.0165*s:.4f} 0"
                material="eo_sapphire" contype="0" conaffinity="0"/>
          <geom group="2" type="mesh" mesh="lwir_lens_barrel" pos="{0.031*s:.4f} {-0.0165*s:.4f} 0"
                material="cnc_red" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_lwir_lens" group="2" type="mesh" mesh="lwir_lens_glass" pos="{0.031*s:.4f} {-0.0165*s:.4f} 0"
                material="gold_lens" contype="0" conaffinity="0"/>
        </body>
      </body>

      <!-- ==================== 8. REINFORCED CARBON T-SKID LANDING GEAR ==================== -->
      <geom group="2" type="box" pos="{-0.068*s:.4f} {0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.068*s:.4f} {0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{-0.068*s:.4f} {0.082*s:.4f} {0.000*s:.4f} {-0.098*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{0.068*s:.4f} {0.082*s:.4f} {0.000*s:.4f} {0.098*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{-0.084*s:.4f} {0.109*s:.4f} {-0.086*s:.4f} {0.084*s:.4f} {0.109*s:.4f} {-0.086*s:.4f}"
            size="{0.0044*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_skid_l_tube" group="2" type="capsule" fromto="{-0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0092*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_tjoint" pos="{-0.098*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_tjoint" pos="{0.098*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_foot" pos="{0.164*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_foot" pos="{-0.164*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}" euler="0 0 180"
            material="rubber_black" contype="0" conaffinity="0"/>

      <geom group="2" type="box" pos="{-0.068*s:.4f} {-0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="box" pos="{0.068*s:.4f} {-0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{-0.068*s:.4f} {-0.082*s:.4f} {0.000*s:.4f} {-0.098*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{0.068*s:.4f} {-0.082*s:.4f} {0.000*s:.4f} {0.098*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="capsule" fromto="{-0.084*s:.4f} {-0.109*s:.4f} {-0.086*s:.4f} {0.084*s:.4f} {-0.109*s:.4f} {-0.086*s:.4f}"
            size="{0.0044*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_skid_r_tube" group="2" type="capsule" fromto="{-0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0092*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_tjoint" pos="{-0.098*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_tjoint" pos="{0.098*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_foot" pos="{0.164*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom group="2" type="mesh" mesh="skid_foot" pos="{-0.164*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}" euler="0 0 180"
            material="rubber_black" contype="0" conaffinity="0"/>
      {''.join(arms_xml)}
    </body>"""


def uav_actuators_xml(idx: int) -> str:
    return f"""
    <general name="uav{idx}_m_fl" site="uav{idx}_motor_site_fl" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_fr" site="uav{idx}_motor_site_fr" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_rl" site="uav{idx}_motor_site_rl" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_rr" site="uav{idx}_motor_site_rr" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <position name="uav{idx}_gimbal_roll_act"  joint="uav{idx}_gimbal_roll_jnt"  kp="1.2" kv="0.14" ctrlrange="-0.55 0.55"/>
    <position name="uav{idx}_gimbal_pitch_act" joint="uav{idx}_gimbal_pitch_jnt" kp="1.2" kv="0.14" ctrlrange="-0.35 1.35"/>"""


def uav_sensors_xml(idx: int) -> str:
    return f"""
    <accelerometer name="uav{idx}_acc"   site="uav{idx}_imu_site"/>
    <gyro          name="uav{idx}_gyro"  site="uav{idx}_imu_site"/>
    <magnetometer  name="uav{idx}_mag"   site="uav{idx}_imu_site"/>
    <framepos      name="uav{idx}_rtk_p" objtype="site" objname="uav{idx}_imu_site"/>
    <framequat     name="uav{idx}_rtk_q" objtype="site" objname="uav{idx}_imu_site"/>
    <rangefinder   name="uav{idx}_lidar" site="uav{idx}_lidar_site"/>"""


def write_single_uav_scene(out_xml: Path):
    xml = f"""<mujoco model="hk_hillfire_uav_single">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="40"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.30 0.33 0.38" diffuse="0.48 0.50 0.54" specular="0.22 0.22 0.24"/>
    <rgba haze="0.08 0.12 0.19 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.14 0.21 0.32" rgb2="0.04 0.06 0.11" width="512" height="512"/>
    <texture name="slate_grid" type="2d" builtin="checker" rgb1="0.12 0.18 0.26" rgb2="0.16 0.23 0.33" width="512" height="512" mark="edge" markrgb="0.28 0.40 0.54"/>
    <material name="ground_mat" texture="slate_grid" texrepeat="18 18" reflectance="0.18" specular="0.30" shininess="0.4"/>
{_pbr_textures_and_materials_xml(tex_prefix="../assets/", include_uav_accents=True, for_opengl_317=True)}
{mesh_assets_xml(1.0)}
  </asset>

  <worldbody>
    <!-- 3-Point Aerospace Studio Lighting Rig -->
    <light name="sun_key"   directional="true" pos="4 -5 9"  dir="-0.40 0.45 -0.80" diffuse="0.96 0.94 0.90" specular="0.52 0.52 0.50" castshadow="true"/>
    <light name="rim_cool"  directional="true" pos="-5 6 5"  dir="0.52 -0.52 -0.42" diffuse="0.38 0.48 0.62" specular="0.45 0.52 0.62" castshadow="false"/>
    <light name="under_fill" directional="true" pos="2 3 -2" dir="-0.25 -0.35 0.70" diffuse="0.22 0.24 0.28" specular="0.08 0.08 0.10" castshadow="false"/>

    <geom name="floor" type="plane" size="30 30 0.1" material="ground_mat" contype="1" conaffinity="1"/>

    <!-- Obstacle Pillars for S-Curve Avoidance Showcase -->
    <geom name="obs_1" type="box" pos="0.8 -0.65 0.85" size="0.22 0.22 0.85" rgba="0.85 0.20 0.55 1" contype="0" conaffinity="0"/>
    <geom name="obs_2" type="box" pos="3.1 0.75 0.95"  size="0.22 0.22 0.95" rgba="0.32 0.22 0.88 1" contype="0" conaffinity="0"/>
    <geom name="obs_3" type="box" pos="2.1 -1.55 0.75" size="0.22 0.22 0.75" rgba="0.95 0.62 0.12 1" contype="0" conaffinity="0"/>

    <!-- Simulated Hotspot Target Marker on Ground -->
    <geom name="fire_beacon_outer" type="cylinder" pos="4.6 0.0 0.02" size="0.48 0.02" rgba="1.0 0.35 0.05 0.75" contype="0" conaffinity="0"/>
    <geom name="fire_beacon_inner" type="cylinder" pos="4.6 0.0 0.03" size="0.24 0.03" rgba="1.0 0.75 0.10 0.92" contype="0" conaffinity="0"/>

    <!-- Takeoff Pad -->
    <geom name="home_pad" type="cylinder" pos="-1.2 0.0 0.01" size="0.45 0.01" rgba="0.14 0.18 0.24 1" contype="0" conaffinity="0"/>

    {uav_body_xml(0, (-1.2, 0.0, 0.18), "uav_accent_0", scale=1.0, detailed=True)}
  </worldbody>

  <actuator>
    {uav_actuators_xml(0)}
  </actuator>

  <sensor>
    {uav_sensors_xml(0)}
  </sensor>
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")


def generate_hillside_trees_xml() -> str:
    """Scatter 78 organic 3D Hong Kong country-park pine/scrub trees across the ridge."""
    rng = np.random.default_rng(77)
    lines = []
    placed = []
    fire_c = np.array([5.8, 6.2])
    home_c = np.array([-19.0, -19.0])
    foliage_mats = ["tree_leaf_dark", "tree_leaf_olive", "tree_leaf_dry"]

    attempts = 0
    while len(placed) < 78 and attempts < 800:
        attempts += 1
        tx = float(rng.uniform(-22.5, 22.5))
        ty = float(rng.uniform(-22.5, 22.5))
        pt = np.array([tx, ty])
        if np.linalg.norm(pt - home_c) < 4.8:
            continue
        if np.linalg.norm(pt - fire_c) < 5.2:
            continue
        if any(np.linalg.norm(pt - p) < 2.2 for p in placed):
            continue
        placed.append(pt)
        tz = float(eval_hillside_z(tx, ty)) - 0.08
        yaw = float(rng.uniform(0.0, 360.0))
        mat = foliage_mats[len(placed) % len(foliage_mats)]
        idx_t = len(placed)
        sz_tag = ("s", "m", "l")[idx_t % 3]
        lines.append(
            f'    <geom type="mesh" mesh="tree_trunk_{sz_tag}" pos="{tx:.2f} {ty:.2f} {tz:.2f}" '
            f'euler="0 0 {yaw:.1f}" material="tree_bark" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'    <geom type="mesh" mesh="tree_canopy_{sz_tag}" pos="{tx:.2f} {ty:.2f} {tz:.2f}" '
            f'euler="0 0 {yaw:.1f}" material="{mat}" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def write_swarm_hillside_scene(out_xml: Path):
    init_xy = [
        (-13.5, -13.5),
        (9.0,  -12.5),
        (16.5,  16.0),
        (-13.0,  14.0),
    ]
    accent_mats = ["uav_accent_0", "uav_accent_1", "uav_accent_2", "uav_accent_3"]
    bodies, acts, sens = [], [], []
    for i, ((ix, iy), am) in enumerate(zip(init_xy, accent_mats)):
        z_gnd = float(eval_hillside_z(ix, iy))
        bodies.append(uav_body_xml(i, (ix, iy, z_gnd + 4.5), am, scale=1.75, detailed=False))
        acts.append(uav_actuators_xml(i))
        sens.append(uav_sensors_xml(i))

    hb_z = float(eval_hillside_z(-19.0, -19.0))
    fire_z0 = float(eval_hillside_z(7.0, 7.5)) + 1.8
    trees_xml = generate_hillside_trees_xml()

    xml = f"""<mujoco model="hk_hillfire_swarm_3d">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.24 0.25 0.28" diffuse="0.42 0.42 0.44" specular="0.14 0.14 0.14"/>
    <rgba haze="0.42 0.48 0.58 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.48 0.60 0.74" rgb2="0.14 0.19 0.30" width="512" height="512"/>
    <texture name="hill_tex" type="2d" file="../assets/hk_terrain_tex.png"/>
    <material name="hill_mat" texture="hill_tex" texrepeat="1 1" reflectance="0.02" specular="0.06" shininess="0.08"/>
    <material name="tree_bark"       rgba="0.24 0.18 0.13 1" specular="0.05" shininess="0.05"/>
    <material name="tree_leaf_dark"  rgba="0.14 0.25 0.13 1" specular="0.08" shininess="0.10"/>
    <material name="tree_leaf_olive" rgba="0.20 0.31 0.15 1" specular="0.08" shininess="0.10"/>
    <material name="tree_leaf_dry"   rgba="0.30 0.33 0.17 1" specular="0.08" shininess="0.10"/>
    <hfield name="hk_ridge" file="../assets/hk_hillside_hfield.png" size="{HFIELD_HALF_XY} {HFIELD_HALF_XY} {HFIELD_MAX_Z} {HFIELD_BASE_Z}"/>
{_pbr_textures_and_materials_xml(tex_prefix="../assets/", include_uav_accents=True, for_opengl_317=True)}
{mesh_assets_xml(1.75)}
    <mesh name="tree_trunk_s"  file="../assets/meshes/tree_trunk.obj"  scale="0.72 0.72 0.75" inertia="shell"/>
    <mesh name="tree_canopy_s" file="../assets/meshes/tree_canopy.obj" scale="0.78 0.78 0.78" inertia="shell"/>
    <mesh name="tree_trunk_m"  file="../assets/meshes/tree_trunk.obj"  scale="1.00 1.00 1.05" inertia="shell"/>
    <mesh name="tree_canopy_m" file="../assets/meshes/tree_canopy.obj" scale="1.05 1.05 1.05" inertia="shell"/>
    <mesh name="tree_trunk_l"  file="../assets/meshes/tree_trunk.obj"  scale="1.28 1.28 1.38" inertia="shell"/>
    <mesh name="tree_canopy_l" file="../assets/meshes/tree_canopy.obj" scale="1.32 1.32 1.35" inertia="shell"/>
  </asset>

  <worldbody>
    <!-- Late-Afternoon Hong Kong Golden-Hour Sun + Cool Sky Fill + Subtle Upward Fire-Bounce Fill Light -->
    <light name="sun_hk" directional="true" pos="26 -22 30" dir="-0.55 0.45 -0.68" diffuse="0.90 0.85 0.76" specular="0.24 0.22 0.20" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-20 20 25" dir="0.5 -0.5 -0.6" diffuse="0.28 0.32 0.40" castshadow="false"/>
    <light name="fire_point_light" directional="true" pos="7.0 7.5 {fire_z0:.2f}" dir="-0.20 -0.20 0.92"
           diffuse="0.30 0.11 0.02" specular="0.16 0.06 0.01" castshadow="false"/>

    <geom name="terrain" type="hfield" hfield="hk_ridge" pos="0 0 0" material="hill_mat" contype="1" conaffinity="1"/>

    <!-- Natural 3D Hong Kong Country Park Hillside Trees & Scrub -->
{trees_xml}

    <geom name="swap_pad_base" type="cylinder" pos="-19.0 -19.0 {hb_z + 0.18:.3f}" size="2.4 0.18"
          rgba="0.16 0.20 0.26 1" contype="1" conaffinity="1"/>
    <geom name="swap_pad_ring" type="cylinder" pos="-19.0 -19.0 {hb_z + 0.37:.3f}" size="1.85 0.02"
          rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>
    <geom name="swap_pad_inner" type="cylinder" pos="-19.0 -19.0 {hb_z + 0.38:.3f}" size="1.45 0.02"
          rgba="0.16 0.20 0.26 1" contype="0" conaffinity="0"/>

    {''.join(bodies)}
  </worldbody>

  <actuator>
    {''.join(acts)}
  </actuator>

  <sensor>
    {''.join(sens)}
  </sensor>
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")


def build_all():
    base = Path(__file__).resolve().parent
    generate_all_uav_assets(base / "assets")
    generate_hillside_heightfield_png(base / "assets" / "hk_hillside_hfield.png")
    generate_hk_hillside_texture(base / "assets" / "hk_terrain_tex.png", eval_hillside_z, HFIELD_HALF_XY)
    simready_xml = write_simready_uav_asset(base / "assets" / "hk_hillfire_uav")
    write_single_uav_scene(base / "models" / "uav_single_scene.xml")
    write_swarm_hillside_scene(base / "models" / "swarm_hillside_scene.xml")
    print("Built SimReady PBR UAV asset:", simready_xml)
    print("Built 1-to-1 Table 3.1 flight/swarm MJCF scenes in:", base / "models")


if __name__ == "__main__":
    build_all()
