#!/usr/bin/env python3
"""
Industrial-Grade 1-to-1 CAD-Mesh MJCF Model & Asset Builder for ROSE5770 Section 3.

Every hardware subsystem in Report Table 3.1 is modeled with custom beveled/sculpted
Wavefront OBJ CAD meshes (with explicit normals & UVs), high-resolution procedural
textures, real 4-motor physics actuation, and MuJoCo <sensor> definitions:
  1. Airframe & MTOW (650 mm woven carbon-fiber X4, 4.50 kg exact MTOW):
     - Chamfered octagonal carbon upper/lower decks with 4 flared X-arm root lugs,
       protective avionics roll-frame, 8 CNC aluminum standoffs + hex bolts,
       anodized red CNC folding arm clamps + knurled locking knobs, reinforced
       carbon T-skid landing gear with CNC T-joints, cross-braces & ribbed rubber feet.
  2. Propulsion & Power:
     - 4x individual vented BLDC motors at exact X4 sites (±0.23 m -> 650 mm wheelbase)
       with 12-pole notched copper stators, teardrop carbon/CNC mounts, faceted spinners,
       4x sculpted 3D twisted NACA-2412 carbon propellers + conforming yellow tips,
       4x contoured 40A ESCs with 7-fin aluminum heatsinks & braided 3-phase leads,
       central gold-trace PDB, and ruggedized ribbed 6S 16 Ah LiPo pack + XT90 + cables.
  3. Flight & Edge Compute:
     - Stepped beveled Pixhawk / PX4 Cube on orange vibration dampers + carrier connectors
     - NVIDIA Jetson Orin Nano PCB + 11-fin carved heatsink + 7-blade axial cooling fan.
  4. Perception Payload:
     - Articulated 2-Axis Stabilized Dual EO Zoom + LWIR Thermal Gimbal (Zenmuse style)
       with 4 hourglass rubber dampers, curved CNC roll U-yoke, brushless motor drums,
       finned rugged turret housing, stepped optical barrels & curved sapphire/gold lenses.
  5. Navigation Sensors:
     - Foldable carbon RTK-GNSS mast + lathe-revolved aerodynamic mushroom radome + LED ring
     - Downward-facing dual-optic Laser Altimeter pod + real MuJoCo <rangefinder>.
  6. Communication & Safety:
     - Rear finned Ad-Hoc Mesh transceiver + gold SMA connectors + dual tapered MIMO dipoles
     - Side 4G/5G cellular modem + aerodynamic paddle antenna
     - Dedicated ADS-B In receiver module + vertical 1090 MHz coil-loaded whip antenna.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image

from generate_uav_meshes import generate_all_uav_assets, generate_hk_hillside_texture


HFIELD_HALF_XY = 25.0
HFIELD_MAX_Z = 7.2
HFIELD_BASE_Z = 0.5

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


def mesh_assets_xml(scale: float) -> str:
    sc = f"{scale:.4f} {scale:.4f} {scale:.4f}"
    lines = [
        f'    <mesh name="{name}" file="../assets/meshes/{name}.obj" scale="{sc}"/>'
        for name in MESH_NAMES
    ]
    return "\n".join(lines)


def uav_body_xml(idx: int, init_pos, accent_rgba: str, scale: float = 1.0, detailed: bool = True) -> str:
    """
    Build a 1-to-1 Table-3.1 industrial 650 mm, 4.50 kg Hill-Fire UAV MJCF body using CAD meshes.

    Mass budget (exact total = 4.50 kg):
      - Main chassis + avionics + battery + arms/motors/ESCs: 4.38 kg (main inertial)
      - Articulated 2-axis EO/LWIR gimbal roll+pitch bodies:  0.10 kg (0.04 + 0.06 kg)
      - 4 lightweight animated rotor blades:                  0.02 kg (4 x 0.005 kg)
      Total = 4.50 kg, matching Report Table 3.1 exactly!
    """
    s = scale
    arm = 0.23 * s          # ±0.23 m -> diagonal wheelbase = 0.6505 m (650 mm)
    prop_r = 0.175 * s      # ~13.8 inch sculpted NACA carbon propeller radius
    px, py, pz = init_pos

    # 8 CNC aluminum standoffs + stainless hex socket cap bolts around central deck
    standoffs_xml = []
    for k in range(8):
        ang = math.radians(22.5 + 45.0 * k)
        sx = 0.112 * s * math.cos(ang)
        sy = 0.112 * s * math.sin(ang)
        standoffs_xml.append(
            f'<geom type="cylinder" pos="{sx:.4f} {sy:.4f} {0.027*s:.4f}" '
            f'size="{0.0052*s:.4f} {0.022*s:.4f}" material="brushed_alu_mat" contype="0" conaffinity="0"/>'
            f'<geom type="cylinder" pos="{sx:.4f} {sy:.4f} {0.058*s:.4f}" '
            f'size="{0.0042*s:.4f} {0.0016*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
        )
    # 4 extra arm-lug clamp hex bolts on top deck
    for deg in (45.0, 135.0, -135.0, -45.0):
        rad = math.radians(deg)
        for off in (-0.016, 0.016):
            bx = (0.136 * math.cos(rad) - off * math.sin(rad)) * s
            by = (0.136 * math.sin(rad) + off * math.cos(rad)) * s
            standoffs_xml.append(
                f'<geom type="cylinder" pos="{bx:.4f} {by:.4f} {0.058*s:.4f}" '
                f'size="{0.0036*s:.4f} {0.0014*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
            )

    # 4 X-configuration arms: Carbon Boom + Folding Clamp + 40A ESC + Vented BLDC + Twisted NACA Prop
    arm_specs = [
        ("fl", +arm, +arm, +45.0,  "ccw", "0.08 0.95 0.30 1"),   # Front-Left (CCW, Green LED)
        ("fr", +arm, -arm, -45.0,  "cw",  "0.98 0.16 0.14 1"),   # Front-Right (CW, Red LED)
        ("rl", -arm, +arm, +135.0, "cw",  "0.16 0.64 1.00 1"),   # Rear-Left (CW, Blue LED)
        ("rr", -arm, -arm, -135.0, "ccw", "0.16 0.64 1.00 1"),   # Rear-Right (CCW, Blue LED)
    ]

    arms_xml = []
    for tag, mx, my, deg, spin_tag, led_rgba in arm_specs:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        cx, cy = 0.44 * mx, 0.44 * my
        ex, ey = 0.67 * mx, 0.67 * my
        # Knurled locking knob protruding perpendicularly from the anodized red folding clamp
        kx = cx - 0.018 * s * sa
        ky = cy + 0.018 * s * ca

        extra_arm = ""
        if detailed:
            extra_arm = (
                f'<!-- Knurled Quick-Release Clamp Locking Knob -->\n'
                f'<geom type="mesh" mesh="clamp_knob" pos="{kx:.4f} {ky:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}" '
                f'material="brushed_alu_mat" contype="0" conaffinity="0"/>\n'
                f'<!-- 7-Fin Extruded Aluminum ESC Heatsink -->\n'
                f'<geom type="mesh" mesh="esc_heatsink" pos="{ex:.4f} {ey:.4f} {0.035*s:.4f}" euler="0 0 {deg:.1f}" '
                f'material="brushed_alu_mat" contype="0" conaffinity="0"/>\n'
                f'<!-- Braided Under-Arm 3-Phase Motor Cable Conduit -->\n'
                f'<geom type="capsule" fromto="{0.44*mx:.4f} {0.44*my:.4f} {0.011*s:.4f} {0.93*mx:.4f} {0.93*my:.4f} {0.014*s:.4f}" '
                f'size="{0.0028*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>\n'
                f'<!-- ESC Telemetry Status LED -->\n'
                f'<geom type="sphere" pos="{(ex - 0.016*s*sa):.4f} {(ey + 0.016*s*ca):.4f} {0.026*s:.4f}" '
                f'size="{0.0028*s:.4f}" rgba="0.10 0.95 0.45 1" contype="0" conaffinity="0"/>\n'
            )

        arms_xml.append(f"""
        <!-- Arm {tag}: Carbon Boom, CNC Folding Clamp, 40A ESC, Vented BLDC Motor & Twisted NACA Propeller -->
        <geom name="uav{idx}_arm_{tag}" type="capsule" fromto="{0.26*mx:.4f} {0.26*my:.4f} {0.023*s:.4f} {0.97*mx:.4f} {0.97*my:.4f} {0.025*s:.4f}"
              size="{0.0125*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
        <!-- Anodized Red CNC Split-Collar Folding Arm Clamp -->
        <geom type="mesh" mesh="folding_clamp" pos="{cx:.4f} {cy:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}"
              material="cnc_red" contype="0" conaffinity="0"/>
        <!-- Contoured Arm-Mounted 40A FOC ESC Module -->
        <geom name="uav{idx}_esc_{tag}" type="mesh" mesh="esc_housing" pos="{ex:.4f} {ey:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}"
              material="esc_body" contype="0" conaffinity="0"/>
        {extra_arm}
        <!-- Teardrop CNC Carbon/Alu Motor Mount Base -->
        <geom type="mesh" mesh="motor_mount_base" pos="{mx:.4f} {my:.4f} {0.025*s:.4f}" euler="0 0 {deg:.1f}"
              material="carbon_weave" contype="0" conaffinity="0"/>
        <!-- 12-Pole Corrugated Copper Stator Windings Core -->
        <geom type="mesh" mesh="motor_stator" pos="{mx:.4f} {my:.4f} {0.032*s:.4f}"
              material="copper_coil" contype="0" conaffinity="0"/>
        <!-- Vented Stepped CNC Gunmetal BLDC Outer Rotor Bell -->
        <geom name="uav{idx}_motor_{tag}" type="mesh" mesh="motor_bell" pos="{mx:.4f} {my:.4f} {0.039*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <!-- Faceted Conical CNC Silver Prop Spinner Nut + Collar -->
        <geom type="mesh" mesh="motor_spinner" pos="{mx:.4f} {my:.4f} {0.064*s:.4f}"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <!-- Under-Motor Navigation LED Bezel & Glowing Lens -->
        <geom type="cylinder" pos="{mx:.4f} {my:.4f} {0.014*s:.4f}" size="{0.0115*s:.4f} {0.0035*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom type="sphere" pos="{mx:.4f} {my:.4f} {0.010*s:.4f}" size="{0.0092*s:.4f}"
              rgba="{led_rgba}" contype="0" conaffinity="0"/>

        <!-- Exact Physical Thrust & Reaction-Torque Application Site -->
        <site name="uav{idx}_motor_site_{tag}" pos="{mx:.4f} {my:.4f} {0.066*s:.4f}" size="0.01"/>

        <!-- Animated Sculpted 3D Twisted NACA-2412 Carbon-Fiber Propeller -->
        <body name="uav{idx}_rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.062*s:.4f}">
          <inertial pos="0 0 0" mass="0.005" diaginertia="2e-6 2e-6 4e-6"/>
          <joint name="uav{idx}_prop_jnt_{tag}" type="hinge" axis="0 0 1" damping="0.0"/>
          <geom type="mesh" mesh="propeller_{spin_tag}" material="prop_carbon" contype="0" conaffinity="0"/>
          <geom type="mesh" mesh="prop_tip_{spin_tag}" rgba="0.98 0.80 0.08 1" contype="0" conaffinity="0"/>
          <!-- Twin CNC Folding Blade-Grip Pivot Bolts -->
          <geom type="cylinder" pos="{0.016*s:.4f} 0 {0.006*s:.4f}" size="{0.0030*s:.4f} {0.0018*s:.4f}"
                material="cnc_alu" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="{-0.016*s:.4f} 0 {0.006*s:.4f}" size="{0.0030*s:.4f} {0.0018*s:.4f}"
                material="cnc_alu" contype="0" conaffinity="0"/>
          <!-- Ultra-Subtle Spinning Rotor Sweep Disc -->
          <geom type="cylinder" size="{prop_r:.4f} {0.0010*s:.4f}" rgba="0.82 0.90 0.98 0.065" contype="0" conaffinity="0"/>
        </body>""")

    # 4 orange anti-vibration damper grommets for Pixhawk/PX4 & 4 hourglass rubber dampers for Gimbal
    px4_dampers = []
    gimbal_dampers = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            px4_dampers.append(
                f'<geom type="cylinder" pos="{(0.044 + dx*0.022)*s:.4f} {(dy*0.018)*s:.4f} {0.060*s:.4f}" '
                f'size="{0.0055*s:.4f} {0.0040*s:.4f}" rgba="0.96 0.42 0.05 1" contype="0" conaffinity="0"/>'
            )
            gimbal_dampers.append(
                f'<geom type="mesh" mesh="gimbal_damper" pos="{(0.122 + dx*0.022)*s:.4f} {(dy*0.022)*s:.4f} {-0.0105*s:.4f}" '
                f'material="rubber_black" contype="0" conaffinity="0"/>'
            )

    # 4-bar green SoC LED strip on battery rear face + 4 brass standoffs under Jetson PCB
    batt_soc_leds = []
    for bk in range(4):
        by = (-0.015 + bk * 0.010) * s
        batt_soc_leds.append(
            f'<geom type="box" pos="{-0.1065*s:.4f} {by:.4f} {-0.036*s:.4f}" '
            f'size="{0.0015*s:.4f} {0.0032*s:.4f} {0.0022*s:.4f}" rgba="0.12 0.96 0.36 1" contype="0" conaffinity="0"/>'
        )

    jetson_extras = ""
    if detailed:
        jetson_extras = f"""
        <!-- Jetson I/O Metal Shield Block (Ethernet + Dual USB) & Corner Brass Standoffs -->
        <geom type="box" pos="{-0.086*s:.4f} {0.012*s:.4f} {0.069*s:.4f}" size="{0.005*s:.4f} {0.012*s:.4f} {0.006*s:.4f}"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{-0.014*s:.4f} {0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{-0.014*s:.4f} {-0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{-0.082*s:.4f} {0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{-0.082*s:.4f} {-0.027*s:.4f} {0.061*s:.4f}" size="{0.0028*s:.4f} {0.0045*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        <!-- Protective Avionics Carbon Roll-Frame Arch -->
        <geom type="mesh" mesh="avionics_rollcage" pos="0 0 0" material="gunmetal" contype="0" conaffinity="0"/>
        <!-- Braided Silicone Battery Power Leads arching cleanly into Central PDB -->
        <geom type="mesh" mesh="battery_cables" pos="0 0 0" material="rubber_black" contype="0" conaffinity="0"/>"""

    return f"""
    <body name="uav_{idx}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="uav{idx}_free"/>
      <!-- Exact Table 3.1 Mass Budget: 4.38 kg chassis/avionics/battery + 0.10 kg gimbal + 0.02 kg rotors = 4.50 kg -->
      <inertial pos="0 0 0.01" mass="4.38" diaginertia="0.041 0.041 0.074"/>
      <site name="uav{idx}_imu_site" pos="{0.044*s:.4f} 0 {0.079*s:.4f}" size="0.01"/>
      <!-- Downward Laser Altimeter / Rangefinder Optical Site (-Z points downward) -->
      <site name="uav{idx}_lidar_site" pos="{0.045*s:.4f} {0.048*s:.4f} {-0.022*s:.4f}" euler="180 0 0" size="0.008"/>

      <!-- Clean Landing Collision Box matching Skid Bottom -->
      <geom name="uav{idx}_col" type="box" pos="0 0 {-0.068*s:.4f}" size="{0.15*s:.4f} {0.145*s:.4f} {0.108*s:.4f}"
            rgba="0 0 0 0" contype="1" conaffinity="1"/>

      <!-- ==================== 1. CHAMFERED CNC 650mm CARBON AIRFRAME & PDB ==================== -->
      <geom name="uav{idx}_plate_bot" type="mesh" mesh="chassis_plate_bot" pos="0 0 {0.002*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_plate_top" type="mesh" mesh="chassis_plate_top" pos="0 0 {0.052*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <!-- Sleek Chamfered Perimeter Accent Trim Bezel & Vented Inter-Deck Side Cowls -->
      <geom name="uav{idx}_accent" type="mesh" mesh="chassis_accent_trim" pos="0 0 {0.049*s:.4f}"
            rgba="{accent_rgba}" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="fuselage_side_cowls" pos="0 0 0"
            material="gunmetal" contype="0" conaffinity="0"/>
      <!-- Central Power Distribution Board (Gold-Trace PCB Texture) -->
      <geom name="uav{idx}_pdb" type="box" pos="0 0 {0.015*s:.4f}" size="{0.070*s:.4f} {0.068*s:.4f} {0.0038*s:.4f}"
            material="pcb_trace_mat" contype="0" conaffinity="0"/>
      {''.join(standoffs_xml)}

      <!-- ==================== 2. FLIGHT CONTROLLER (PIXHAWK / PX4 CUBE) ==================== -->
      {''.join(px4_dampers)}
      <geom name="uav{idx}_px4_carrier" type="mesh" mesh="px4_carrier" pos="{0.044*s:.4f} 0 {0.066*s:.4f}"
            material="pcb_blue" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_px4_cube" type="mesh" mesh="px4_cube_case" pos="{0.044*s:.4f} 0 {0.080*s:.4f}"
            material="px4_case" contype="0" conaffinity="0"/>
      <!-- Signature Cube Orange Top Collar Accent + Front RGB Status LED -->
      <geom type="box" pos="{0.044*s:.4f} 0 {0.0935*s:.4f}" size="{0.012*s:.4f} {0.012*s:.4f} {0.0008*s:.4f}"
            rgba="0.96 0.44 0.06 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.0665*s:.4f} 0 {0.080*s:.4f}" size="{0.0018*s:.4f} {0.009*s:.4f} {0.0028*s:.4f}"
            rgba="0.10 0.96 0.45 1" contype="0" conaffinity="0"/>

      <!-- ==================== 3. EDGE AI COMPUTE (NVIDIA JETSON ORIN NANO) ==================== -->
      <geom name="uav{idx}_jetson_pcb" type="box" pos="{-0.048*s:.4f} 0 {0.065*s:.4f}"
            size="{0.041*s:.4f} {0.033*s:.4f} {0.0035*s:.4f}" material="pcb_trace_mat" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_jetson_heatsink" type="mesh" mesh="jetson_heatsink" pos="{-0.048*s:.4f} 0 {0.074*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <!-- 7-Blade Recessed Axial Fan + Hollow NVIDIA-Green Shroud Ring -->
      <geom type="mesh" mesh="jetson_fan_blades" pos="{-0.048*s:.4f} 0 {0.081*s:.4f}"
            material="prop_carbon" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="jetson_fan_ring" pos="{-0.048*s:.4f} 0 {0.087*s:.4f}"
            rgba="0.46 0.78 0.00 1" contype="0" conaffinity="0"/>
      {jetson_extras}

      <!-- ==================== 4. NAVIGATION SENSORS (RTK-GNSS + LASER ALTIMETER) ==================== -->
      <!-- Foldable CNC Mast Hinge + Carbon Rod + Lathe-Revolved RTK-GNSS Radome + Cyan Lock Ring -->
      <geom type="mesh" mesh="rtk_mast_base" pos="{0.012*s:.4f} {0.068*s:.4f} {0.056*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.118*s:.4f}" size="{0.0046*s:.4f} {0.048*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_rtk_dome" type="mesh" mesh="rtk_dome" pos="{0.012*s:.4f} {0.068*s:.4f} {0.172*s:.4f}"
            material="rtk_white" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.173*s:.4f}" size="{0.0362*s:.4f} {0.0010*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.163*s:.4f}" size="{0.0335*s:.4f} {0.0022*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.166*s:.4f}" size="{0.0358*s:.4f} {0.0014*s:.4f}"
            rgba="0.06 0.88 1.00 1" contype="0" conaffinity="0"/>

      <!-- Downward Dual-Optic Laser Altimeter / LiDAR Rangefinder Pod -->
      <geom name="uav{idx}_lidar_pod" type="mesh" mesh="lidar_pod" pos="{0.045*s:.4f} {0.052*s:.4f} {-0.013*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.045*s:.4f} {0.046*s:.4f} {-0.0245*s:.4f}" size="{0.0052*s:.4f} {0.0032*s:.4f}"
            rgba="0.88 0.08 0.14 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.045*s:.4f} {0.058*s:.4f} {-0.0245*s:.4f}" size="{0.0052*s:.4f} {0.0032*s:.4f}"
            material="eo_sapphire" contype="0" conaffinity="0"/>

      <!-- ==================== 5. COMMS & SAFETY (AD-HOC MESH + 4G/5G + ADS-B IN) ==================== -->
      <!-- Rear Finned Tactical Ad-Hoc Mesh Radio + Gold SMA Nuts + Dual Angled MIMO Dipoles -->
      <geom name="uav{idx}_mesh_radio" type="mesh" mesh="mesh_radio_body" pos="{-0.106*s:.4f} 0 {0.028*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.118*s:.4f} {0.020*s:.4f} {0.042*s:.4f}" size="{0.0048*s:.4f} {0.0045*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.118*s:.4f} {-0.020*s:.4f} {0.042*s:.4f}" size="{0.0048*s:.4f} {0.0045*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="dipole_antenna" pos="{-0.118*s:.4f} {0.020*s:.4f} {0.045*s:.4f}" euler="-22 -20 0"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="dipole_antenna" pos="{-0.118*s:.4f} {-0.020*s:.4f} {0.045*s:.4f}" euler="22 -20 0"
            material="rubber_black" contype="0" conaffinity="0"/>

      <!-- Side 4G/5G Cellular Telemetry Modem + Gold SMA + Sculpted Aerodynamic Paddle -->
      <geom name="uav{idx}_cellular_mod" type="mesh" mesh="lidar_pod" pos="{0.010*s:.4f} {-0.088*s:.4f} {0.028*s:.4f}"
            material="gunmetal" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.010*s:.4f} {-0.105*s:.4f} {0.036*s:.4f}" size="{0.0045*s:.4f} {0.005*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="cellular_paddle" pos="{0.010*s:.4f} {-0.105*s:.4f} {0.039*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>

      <!-- Dedicated ADS-B In Receiver Module + Gold SMA + 1090 MHz Coil-Loaded Whip -->
      <geom name="uav{idx}_adsb_rx" type="mesh" mesh="adsb_module" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.064*s:.4f}"
            material="cnc_red" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.074*s:.4f}" size="{0.0048*s:.4f} {0.0040*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.095*s:.4f}" size="{0.0052*s:.4f} {0.0095*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.118*s:.4f}" size="{0.0024*s:.4f} {0.036*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>

      <!-- ==================== 6. RUGGED FIREPROOF 6S 16,000 mAh SMART LiPo PACK ==================== -->
      <!-- Underside Carbon Battery Tray -->
      <geom type="box" pos="{-0.020*s:.4f} 0 {-0.010*s:.4f}" size="{0.088*s:.4f} {0.048*s:.4f} {0.0038*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <!-- Chamfered Ribbed Fireproof Aerospace Hard-Case + Tactical Velcro Straps + CNC Buckles -->
      <geom name="uav{idx}_batt" type="mesh" mesh="battery_hardcase" pos="{-0.020*s:.4f} 0 {-0.046*s:.4f}"
            material="fireproof_case" contype="0" conaffinity="0"/>
      <geom type="box" pos="{-0.054*s:.4f} 0 {-0.046*s:.4f}" size="{0.0115*s:.4f} {0.0478*s:.4f} {0.0338*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.014*s:.4f} 0 {-0.046*s:.4f}" size="{0.0115*s:.4f} {0.0478*s:.4f} {0.0338*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="box" pos="{-0.054*s:.4f} {-0.0485*s:.4f} {-0.046*s:.4f}" size="{0.013*s:.4f} {0.0025*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.014*s:.4f} {-0.0485*s:.4f} {-0.046*s:.4f}" size="{0.013*s:.4f} {0.0025*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <!-- Rear Quick-Release CNC Latch + 4-Bar Green SoC LED Gauge + Yellow XT90-S Connector -->
      <geom type="box" pos="{-0.106*s:.4f} 0 {-0.054*s:.4f}" size="{0.0045*s:.4f} {0.020*s:.4f} {0.011*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      {''.join(batt_soc_leds)}
      <geom type="box" pos="{-0.075*s:.4f} {0.048*s:.4f} {-0.026*s:.4f}" size="{0.0095*s:.4f} {0.0072*s:.4f} {0.0062*s:.4f}"
            rgba="0.96 0.80 0.05 1" contype="0" conaffinity="0"/>

      <!-- ==================== 7. ARTICULATED 2-AXIS DUAL EO ZOOM / LWIR THERMAL GIMBAL ==================== -->
      <!-- Chamfered Carbon Vibration-Isolation Plates + 4 Hourglass Rubber Damper Balls -->
      <geom type="mesh" mesh="gimbal_mount_plate" pos="{0.122*s:.4f} 0 {-0.002*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      {''.join(gimbal_dampers)}
      <geom type="mesh" mesh="gimbal_mount_plate" pos="{0.122*s:.4f} 0 {-0.019*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>

      <!-- Gimbal Roll Axis Body -->
      <body name="uav{idx}_gimbal_roll" pos="{0.122*s:.4f} 0 {-0.036*s:.4f}">
        <inertial pos="0 0 0" mass="0.04" diaginertia="2e-4 2e-4 2e-4"/>
        <joint name="uav{idx}_gimbal_roll_jnt" type="hinge" axis="1 0 0" range="-0.55 0.55" damping="0.02" armature="0.005"/>
        <!-- Rear Brushless Roll Motor Drum + Curved CNC Aluminum Roll U-Yoke + Pitch Motor Caps -->
        <geom type="mesh" mesh="gimbal_motor_drum" pos="{-0.024*s:.4f} 0 {0.002*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="gimbal_roll_yoke" pos="0 0 0"
              material="brushed_alu_mat" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="gimbal_motor_drum" pos="{0.008*s:.4f} {0.043*s:.4f} {-0.024*s:.4f}" euler="0 0 90"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="gimbal_motor_drum" pos="{0.008*s:.4f} {-0.043*s:.4f} {-0.024*s:.4f}" euler="0 0 -90"
              material="gunmetal" contype="0" conaffinity="0"/>

        <!-- Gimbal Pitch Axis Body: Sculpted Aerospace Dual EO Zoom + LWIR Thermal Turret -->
        <body name="uav{idx}_gimbal_pitch" pos="{0.008*s:.4f} 0 {-0.024*s:.4f}">
          <inertial pos="0 0 0" mass="0.06" diaginertia="3e-4 3e-4 3e-4"/>
          <joint name="uav{idx}_gimbal_pitch_jnt" type="hinge" axis="0 1 0" range="-0.35 1.35" damping="0.02" armature="0.005"/>
          <geom name="uav{idx}_cam_body" type="mesh" mesh="gimbal_pitch_turret" pos="0 0 0"
                material="gunmetal" contype="0" conaffinity="0"/>
          <!-- EO Optical Zoom Stepped Barrel + Curved Anti-Reflective Sapphire Lens (Left) -->
          <geom type="mesh" mesh="eo_lens_barrel" pos="{0.031*s:.4f} {0.0165*s:.4f} 0"
                material="carbon_weave" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_eo_lens" type="mesh" mesh="eo_lens_glass" pos="{0.031*s:.4f} {0.0165*s:.4f} 0"
                material="eo_sapphire" contype="0" conaffinity="0"/>
          <!-- LWIR Thermal Stepped Barrel + Curved Gold Germanium Lens (Right) -->
          <geom type="mesh" mesh="lwir_lens_barrel" pos="{0.031*s:.4f} {-0.0165*s:.4f} 0"
                material="cnc_red" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_lwir_lens" type="mesh" mesh="lwir_lens_glass" pos="{0.031*s:.4f} {-0.0165*s:.4f} 0"
                material="gold_lens" contype="0" conaffinity="0"/>
        </body>
      </body>

      <!-- ==================== 8. REINFORCED CARBON T-SKID LANDING GEAR ==================== -->
      <!-- Left Skid Assembly: Upper CNC Mounts, Legs, Cross-Brace, CNC T-Joints & Ribbed Rubber Feet -->
      <geom type="box" pos="{-0.068*s:.4f} {0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.068*s:.4f} {0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.068*s:.4f} {0.082*s:.4f} {0.000*s:.4f} {-0.098*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.068*s:.4f} {0.082*s:.4f} {0.000*s:.4f} {0.098*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.084*s:.4f} {0.109*s:.4f} {-0.086*s:.4f} {0.084*s:.4f} {0.109*s:.4f} {-0.086*s:.4f}"
            size="{0.0044*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0092*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_tjoint" pos="{-0.098*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_tjoint" pos="{0.098*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_foot" pos="{0.164*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_foot" pos="{-0.164*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}" euler="0 0 180"
            material="rubber_black" contype="0" conaffinity="0"/>

      <!-- Right Skid Assembly -->
      <geom type="box" pos="{-0.068*s:.4f} {-0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.068*s:.4f} {-0.082*s:.4f} {-0.003*s:.4f}" size="{0.012*s:.4f} {0.011*s:.4f} {0.008*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.068*s:.4f} {-0.082*s:.4f} {0.000*s:.4f} {-0.098*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.068*s:.4f} {-0.082*s:.4f} {0.000*s:.4f} {0.098*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0072*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.084*s:.4f} {-0.109*s:.4f} {-0.086*s:.4f} {0.084*s:.4f} {-0.109*s:.4f} {-0.086*s:.4f}"
            size="{0.0044*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0092*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_tjoint" pos="{-0.098*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_tjoint" pos="{0.098*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="brushed_alu_mat" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_foot" pos="{0.164*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="skid_foot" pos="{-0.164*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}" euler="0 0 180"
            material="rubber_black" contype="0" conaffinity="0"/>
      {''.join(arms_xml)}
    </body>"""


def uav_actuators_xml(idx: int) -> str:
    """
    True 1-to-1 X4 Individual Motor-Site Thrust & Reaction-Torque Actuators (0-24 N each)
    + Active 2-Axis Gimbal Stabilization Position Servos!
    """
    return f"""
    <!-- 4 Individual Brushless Motor Thrust + Reaction Yaw-Torque Actuators (at exact X4 motor sites) -->
    <general name="uav{idx}_m_fl" site="uav{idx}_motor_site_fl" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_fr" site="uav{idx}_motor_site_fr" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_rl" site="uav{idx}_motor_site_rl" gear="0 0 1 0 0  0.02" ctrlrange="0 24"/>
    <general name="uav{idx}_m_rr" site="uav{idx}_motor_site_rr" gear="0 0 1 0 0 -0.02" ctrlrange="0 24"/>
    <!-- Active 2-Axis EO/LWIR Gimbal Stabilization Servos (critically damped with armature=0.005) -->
    <position name="uav{idx}_gimbal_roll_act"  joint="uav{idx}_gimbal_roll_jnt"  kp="1.2" kv="0.14" ctrlrange="-0.55 0.55"/>
    <position name="uav{idx}_gimbal_pitch_act" joint="uav{idx}_gimbal_pitch_jnt" kp="1.2" kv="0.14" ctrlrange="-0.35 1.35"/>"""


def uav_sensors_xml(idx: int) -> str:
    """Real MuJoCo <sensor> suite matching Table 3.1: 9-DOF IMU, RTK-GNSS Pose, Laser Altimeter."""
    return f"""
    <accelerometer name="uav{idx}_acc"   site="uav{idx}_imu_site"/>
    <gyro          name="uav{idx}_gyro"  site="uav{idx}_imu_site"/>
    <magnetometer  name="uav{idx}_mag"   site="uav{idx}_imu_site"/>
    <framepos      name="uav{idx}_rtk_p" objtype="site" objname="uav{idx}_imu_site"/>
    <framequat     name="uav{idx}_rtk_q" objtype="site" objname="uav{idx}_imu_site"/>
    <rangefinder   name="uav{idx}_lidar" site="uav{idx}_lidar_site"/>"""


COMMON_ASSETS_AND_MATERIALS = """
    <texture name="carbon_tex" type="2d" file="../assets/carbon_weave.png"/>
    <texture name="alu_tex"    type="2d" file="../assets/brushed_alu.png"/>
    <texture name="pcb_tex"    type="2d" file="../assets/pcb_trace.png"/>
    <material name="carbon_weave"    texture="carbon_tex" texrepeat="2 2" specular="0.55" shininess="0.72" reflectance="0.06"/>
    <material name="brushed_alu_mat" texture="alu_tex"    texrepeat="2 2" specular="0.70" shininess="0.74" reflectance="0.16"/>
    <material name="pcb_trace_mat"   texture="pcb_tex"    texrepeat="2 2" specular="0.40" shininess="0.55"/>
    <material name="prop_carbon"     rgba="0.10 0.11 0.13 1" specular="0.52" shininess="0.72" reflectance="0.05"/>
    <material name="gunmetal"        rgba="0.18 0.20 0.24 1" specular="0.72" shininess="0.80" reflectance="0.10"/>
    <material name="cnc_alu"         rgba="0.64 0.68 0.73 1" specular="0.78" shininess="0.82" reflectance="0.16"/>
    <material name="cnc_red"         rgba="0.76 0.12 0.13 1" specular="0.72" shininess="0.78" reflectance="0.10"/>
    <material name="copper_coil"     rgba="0.82 0.45 0.18 1" specular="0.82" shininess="0.82" reflectance="0.12"/>
    <material name="esc_body"        rgba="0.12 0.14 0.18 1" specular="0.40" shininess="0.55"/>
    <material name="pcb_blue"        rgba="0.06 0.22 0.52 1" specular="0.42" shininess="0.55"/>
    <material name="px4_case"        rgba="0.14 0.15 0.18 1" specular="0.58" shininess="0.70"/>
    <material name="rtk_white"       rgba="0.83 0.86 0.90 1" specular="0.42" shininess="0.62" reflectance="0.04"/>
    <material name="fireproof_case"  rgba="0.90 0.31 0.05 1" specular="0.38" shininess="0.52"/>
    <material name="rubber_black"    rgba="0.08 0.08 0.09 1" specular="0.14" shininess="0.18"/>
    <material name="eo_sapphire"     rgba="0.08 0.42 0.92 1" specular="0.98" shininess="0.98" reflectance="0.32"/>
    <material name="gold_lens"       rgba="0.90 0.70 0.18 1" specular="0.98" shininess="0.98" reflectance="0.32"/>
"""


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
    {COMMON_ASSETS_AND_MATERIALS}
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

    {uav_body_xml(0, (-1.2, 0.0, 0.18), "0.12 0.56 0.88 1", scale=1.0, detailed=True)}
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
    # Exclude swap pad (-19,-19) and core ignition zone around (7.0, 7.5) -> (4.5, 5.0)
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
        # Leave central burn clearing open while allowing natural treeline right outside fire edge!
        if np.linalg.norm(pt - fire_c) < 5.2:
            continue
        if any(np.linalg.norm(pt - p) < 2.2 for p in placed):
            continue
        placed.append(pt)
        tz = float(eval_hillside_z(tx, ty)) - 0.08
        yaw = float(rng.uniform(0.0, 360.0))
        mat = foliage_mats[len(placed) % len(foliage_mats)]
        idx_t = len(placed)
        # Pick 3 discrete tree scale mesh variants (small/med/tall)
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
    accents = [
        "0.12 0.56 0.88 1",
        "0.95 0.50 0.08 1",
        "0.17 0.72 0.28 1",
        "0.62 0.40 0.84 1",
    ]
    bodies, acts, sens = [], [], []
    for i, ((ix, iy), col) in enumerate(zip(init_xy, accents)):
        z_gnd = float(eval_hillside_z(ix, iy))
        bodies.append(uav_body_xml(i, (ix, iy, z_gnd + 4.5), col, scale=1.75, detailed=False))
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
    {COMMON_ASSETS_AND_MATERIALS}
    {mesh_assets_xml(1.75)}
    <mesh name="tree_trunk_s"  file="../assets/meshes/tree_trunk.obj"  scale="0.72 0.72 0.75"/>
    <mesh name="tree_canopy_s" file="../assets/meshes/tree_canopy.obj" scale="0.78 0.78 0.78"/>
    <mesh name="tree_trunk_m"  file="../assets/meshes/tree_trunk.obj"  scale="1.00 1.00 1.05"/>
    <mesh name="tree_canopy_m" file="../assets/meshes/tree_canopy.obj" scale="1.05 1.05 1.05"/>
    <mesh name="tree_trunk_l"  file="../assets/meshes/tree_trunk.obj"  scale="1.28 1.28 1.38"/>
    <mesh name="tree_canopy_l" file="../assets/meshes/tree_canopy.obj" scale="1.32 1.32 1.35"/>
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
    write_single_uav_scene(base / "models" / "uav_single_scene.xml")
    write_swarm_hillside_scene(base / "models" / "swarm_hillside_scene.xml")
    print("Built high-detail CAD-mesh 1-to-1 Table 3.1 MJCF assets and models in:", base)


if __name__ == "__main__":
    build_all()
