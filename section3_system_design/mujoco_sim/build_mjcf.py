#!/usr/bin/env python3
"""
Industrial-Grade 1-to-1 MJCF Model & Asset Builder for ROSE5770 Section 3.

Every hardware subsystem in Report Table 2 is explicitly modeled in 3D geometry,
physics actuation, and MuJoCo <sensor> definitions:
  1. Airframe & MTOW (650 mm carbon-fiber X4, 4.50 kg total mass):
     - Woven carbon-fiber octagonal upper/lower plates, 8 CNC aluminum standoffs,
       arm-folding CNC clamps, reinforced carbon T-skid landing gear with dampers.
  2. Propulsion & Power:
     - 4x individual brushless motors at exact X4 sites (±0.23 m -> 650 mm wheelbase)
       with 4 individual thrust+reaction-torque site actuators (0-24 N each),
       4x arm-mounted finned 40A ESC modules, 4x tapered carbon propellers + spinners,
       central PDB, and fireproof hard-case 6S 16,000 mAh LiPo battery with latches & straps.
  3. Flight & Edge Compute (separated & explicitly modeled):
     - Pixhawk / PX4 Cube flight controller on 4 orange anti-vibration damper balls (at CG)
     - NVIDIA Jetson Orin Nano carrier board + finned aluminum heatsink + cooling fan.
  4. Perception Payload:
     - Articulated 2-Axis Stabilized Gimbal (4-ball damper plate -> roll yoke -> pitch turret)
       carrying sapphire EO zoom lens + metallic gold Germanium LWIR thermal lens + lens hoods,
       driven by active MuJoCo roll/pitch stabilization actuators.
  5. Navigation Sensors (both 3D pods AND real MuJoCo <sensor> blocks):
     - Foldable carbon RTK-GNSS mushroom antenna mast + onboard 9-DOF IMU/barometer (inside PX4)
     - Downward-facing Laser Altimeter (LiDAR rangefinder pod + real MuJoCo <rangefinder> sensor).
  6. Communication & Safety:
     - Rear Ad-hoc Mesh Radio transceiver + dual angled MIMO dipole antennas
     - Side 4G/5G cellular telemetry module + paddle antenna
     - Dedicated ADS-B In receiver module + vertical 1090 MHz stub antenna.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image


HFIELD_HALF_XY = 25.0
HFIELD_MAX_Z = 7.2
HFIELD_BASE_Z = 0.5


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


def generate_carbon_weave_texture(out_png: Path):
    """Generate a realistic 2x2 twill carbon-fiber weave texture (256x256 RGB)."""
    size = 256
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cell = 8
    for y in range(size):
        for x in range(size):
            gx = (x // cell) % 4
            gy = (y // cell) % 4
            phase = (gx + gy) % 4
            lx = (x % cell) / cell
            ly = (y % cell) / cell
            if phase in (0, 1):
                # Warp fiber sheen
                val = 34 + int(22 * math.sin(math.pi * lx))
            else:
                # Weft fiber sheen
                val = 22 + int(16 * math.sin(math.pi * ly))
            img[y, x] = (val, val + 2, val + 5)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, mode="RGB").save(out_png)


def generate_hillside_heightfield_png(out_png: Path):
    xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    ys = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    XX, YY = np.meshgrid(xs, ys)
    Z = raw_hillside_elevation(XX, YY)
    Z_norm = (Z - Z.min()) / max(float(Z.max() - Z.min()), 1e-6)
    img_arr = np.round(np.flipud(Z_norm) * 255.0).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_arr, mode="L").save(out_png)


def uav_body_xml(idx: int, init_pos, accent_rgba: str, scale: float = 1.0, detailed: bool = True) -> str:
    """
    Build a 1-to-1 Table-2-faithful industrial 650 mm, 4.50 kg Hill-Fire UAV MJCF body.

    Mass budget (exact total = 4.50 kg):
      - Main chassis + avionics + battery + arms/motors/ESCs: 4.38 kg (main inertial)
      - Articulated 2-axis EO/LWIR gimbal roll+pitch bodies:  0.10 kg (0.04 + 0.06 kg)
      - 4 lightweight animated rotor blades:                  0.02 kg (4 x 0.005 kg)
      Total = 4.50 kg, matching Report Table 2 exactly!
    """
    s = scale
    arm = 0.23 * s          # ±0.23 m -> diagonal wheelbase = 0.6505 m (650 mm!)
    prop_r = 0.175 * s      # ~13.8 inch carbon propeller radius
    px, py, pz = init_pos

    # 8 octagonal CNC aluminum standoffs around the central frame
    standoffs_xml = []
    for k in range(8):
        ang = math.radians(22.5 + 45.0 * k)
        sx = 0.118 * s * math.cos(ang)
        sy = 0.118 * s * math.sin(ang)
        standoffs_xml.append(
            f'<geom type="cylinder" pos="{sx:.4f} {sy:.4f} {0.028*s:.4f}" '
            f'size="{0.0055*s:.4f} {0.024*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
        )

    # 4 X-configuration arms: Motor Mount + BLDC Bell + Finned 40A ESC + Tapered Carbon Propeller + LED
    arm_specs = [
        ("fl", +arm, +arm, +45.0,  "0.08 0.92 0.28 1"),   # Front-Left (CCW, Green LED)
        ("fr", +arm, -arm, -45.0,  "0.96 0.16 0.14 1"),   # Front-Right (CW, Red LED)
        ("rl", -arm, +arm, +135.0, "0.18 0.62 1.00 1"),   # Rear-Left (CW, Blue LED)
        ("rr", -arm, -arm, -135.0, "0.18 0.62 1.00 1"),   # Rear-Right (CCW, Blue LED)
    ]

    arms_xml = []
    for tag, mx, my, deg, led_rgba in arm_specs:
        # Arm clamp (folding mechanism at 38% radius) and arm-mounted 40A ESC (at 58% radius)
        cx, cy = 0.42 * mx, 0.42 * my
        ex, ey = 0.64 * mx, 0.64 * my
        # Heatsink fins on 40A ESC (3 ribs)
        esc_fins = ""
        if detailed:
            esc_fins = (
                f'<geom type="box" pos="{ex:.4f} {ey:.4f} {0.036*s:.4f}" euler="0 0 {deg:.1f}" '
                f'size="{0.024*s:.4f} {0.011*s:.4f} {0.003*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>'
            )

        # Tapered multi-segment carbon propeller blade (inner thick root + outer swept tip)
        arms_xml.append(f"""
        <!-- Arm {tag}: Carbon Boom, Folding Clamp, 40A ESC, BLDC Motor, Individual Thrust Site & Propeller -->
        <geom name="uav{idx}_arm_{tag}" type="capsule" fromto="{0.28*mx:.4f} {0.28*my:.4f} {0.022*s:.4f} {mx:.4f} {my:.4f} {0.026*s:.4f}"
              size="{0.0135*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
        <!-- CNC Folding Arm Clamp -->
        <geom type="box" pos="{cx:.4f} {cy:.4f} {0.023*s:.4f}" euler="0 0 {deg:.1f}"
              size="{0.018*s:.4f} {0.019*s:.4f} {0.017*s:.4f}" material="cnc_red" contype="0" conaffinity="0"/>
        <!-- Arm-Mounted 40A ESC Module with Aluminum Heatsink -->
        <geom name="uav{idx}_esc_{tag}" type="box" pos="{ex:.4f} {ey:.4f} {0.024*s:.4f}" euler="0 0 {deg:.1f}"
              size="{0.028*s:.4f} {0.014*s:.4f} {0.011*s:.4f}" material="esc_body" contype="0" conaffinity="0"/>
        {esc_fins}
        <!-- CNC Motor Mount Base -->
        <geom type="cylinder" pos="{mx:.4f} {my:.4f} {0.026*s:.4f}" size="{0.030*s:.4f} {0.008*s:.4f}"
              material="carbon_weave" contype="0" conaffinity="0"/>
        <!-- BLDC Stator & Copper Windings Ring -->
        <geom type="cylinder" pos="{mx:.4f} {my:.4f} {0.042*s:.4f}" size="{0.026*s:.4f} {0.011*s:.4f}"
              material="copper_coil" contype="0" conaffinity="0"/>
        <!-- BLDC Outer Rotor Bell -->
        <geom name="uav{idx}_motor_{tag}" type="cylinder" pos="{mx:.4f} {my:.4f} {0.052*s:.4f}" size="{0.028*s:.4f} {0.010*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <!-- Prop Hub Spinner Nut -->
        <geom type="cylinder" pos="{mx:.4f} {my:.4f} {0.068*s:.4f}" size="{0.010*s:.4f} {0.007*s:.4f}"
              material="cnc_alu" contype="0" conaffinity="0"/>
        <!-- Under-Motor Navigation LED -->
        <geom type="sphere" pos="{mx:.4f} {my:.4f} {0.009*s:.4f}" size="{0.011*s:.4f}"
              rgba="{led_rgba}" contype="0" conaffinity="0"/>

        <!-- Exact Physical Thrust & Torque Application Site -->
        <site name="uav{idx}_motor_site_{tag}" pos="{mx:.4f} {my:.4f} {0.066*s:.4f}" size="0.01"/>

        <!-- Animated Tapered Carbon-Fiber Propeller -->
        <body name="uav{idx}_rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.065*s:.4f}">
          <inertial pos="0 0 0" mass="0.005" diaginertia="2e-6 2e-6 4e-6"/>
          <joint name="uav{idx}_prop_jnt_{tag}" type="hinge" axis="0 0 1" damping="0.0"/>
          <geom type="box" pos="0 0 0" size="{0.52*prop_r:.4f} {0.017*s:.4f} {0.0025*s:.4f}"
                euler="5 0 0" material="prop_carbon" contype="0" conaffinity="0"/>
          <geom type="box" pos="{0.74*prop_r:.4f} 0 0" size="{0.26*prop_r:.4f} {0.011*s:.4f} {0.0020*s:.4f}"
                euler="8 0 0" material="prop_carbon" contype="0" conaffinity="0"/>
          <geom type="box" pos="{-0.74*prop_r:.4f} 0 0" size="{0.26*prop_r:.4f} {0.011*s:.4f} {0.0020*s:.4f}"
                euler="8 0 0" material="prop_carbon" contype="0" conaffinity="0"/>
          <!-- Safety Yellow Prop Tips -->
          <geom type="box" pos="{0.97*prop_r:.4f} 0 0" size="{0.03*prop_r:.4f} {0.010*s:.4f} {0.0022*s:.4f}"
                rgba="0.98 0.80 0.08 1" contype="0" conaffinity="0"/>
          <geom type="box" pos="{-0.97*prop_r:.4f} 0 0" size="{0.03*prop_r:.4f} {0.010*s:.4f} {0.0022*s:.4f}"
                rgba="0.98 0.80 0.08 1" contype="0" conaffinity="0"/>
          <!-- Subtle Spinning Motion-Blur Disc -->
          <geom type="cylinder" size="{prop_r:.4f} {0.0015*s:.4f}" rgba="0.80 0.88 0.96 0.11" contype="0" conaffinity="0"/>
        </body>""")

    # Jetson Orin Nano finned heatsink ribs (5 parallel aluminum fins)
    jetson_fins_xml = []
    if detailed:
        for fk in range(-2, 3):
            jetson_fins_xml.append(
                f'<geom type="box" pos="{-0.048*s:.4f} {(fk*0.011)*s:.4f} {0.089*s:.4f}" '
                f'size="{0.034*s:.4f} {0.0025*s:.4f} {0.008*s:.4f}" material="gunmetal" contype="0" conaffinity="0"/>'
            )

    # 4 orange rubber vibration damper balls for Pixhawk/PX4 & 4 for 2-axis gimbal
    px4_dampers = []
    gimbal_dampers = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            px4_dampers.append(
                f'<geom type="sphere" pos="{(0.042 + dx*0.022)*s:.4f} {(dy*0.018)*s:.4f} {0.059*s:.4f}" '
                f'size="{0.0065*s:.4f}" rgba="0.95 0.42 0.06 1" contype="0" conaffinity="0"/>'
            )
            gimbal_dampers.append(
                f'<geom type="sphere" pos="{(0.115 + dx*0.024)*s:.4f} {(dy*0.024)*s:.4f} {-0.010*s:.4f}" '
                f'size="{0.0075*s:.4f}" rgba="0.10 0.10 0.12 1" contype="0" conaffinity="0"/>'
            )

    return f"""
    <body name="uav_{idx}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="uav{idx}_free"/>
      <!-- Main structure + avionics + power mass = 4.38 kg (+ 0.10 kg gimbal + 0.02 kg rotors = 4.50 kg exact!) -->
      <inertial pos="0 0 0.01" mass="4.38" diaginertia="0.041 0.041 0.074"/>
      <site name="uav{idx}_imu_site" pos="{0.042*s:.4f} 0 {0.074*s:.4f}" size="0.01"/>
      <!-- Downward Laser Altimeter / Rangefinder Optical Site (-Z axis points downward -> rotate +180 deg around X) -->
      <site name="uav{idx}_lidar_site" pos="{0.045*s:.4f} {0.048*s:.4f} {-0.022*s:.4f}" euler="180 0 0" size="0.008"/>

      <!-- Clean Landing Collision Box matching Skid Bottom -->
      <geom name="uav{idx}_col" type="box" pos="0 0 {-0.068*s:.4f}" size="{0.15*s:.4f} {0.145*s:.4f} {0.108*s:.4f}"
            rgba="0 0 0 0" contype="1" conaffinity="1"/>

      <!-- ==================== 1. CARBON-FIBER 650mm AIRFRAME & PDB ==================== -->
      <geom name="uav{idx}_plate_bot" type="cylinder" pos="0 0 {0.002*s:.4f}" size="{0.132*s:.4f} {0.005*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_plate_top" type="cylinder" pos="0 0 {0.052*s:.4f}" size="{0.128*s:.4f} {0.005*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <!-- Central Power Distribution Board (PCB Green + Copper Pads) -->
      <geom name="uav{idx}_pdb" type="box" pos="0 0 {0.015*s:.4f}" size="{0.068*s:.4f} {0.068*s:.4f} {0.004*s:.4f}"
            material="pcb_green" contype="0" conaffinity="0"/>
      <!-- Sleek Perimeter Accent Trim Ring (keeps woven carbon top plate visible!) -->
      <geom name="uav{idx}_accent" type="cylinder" pos="0 0 {0.051*s:.4f}" size="{0.132*s:.4f} {0.0032*s:.4f}"
            rgba="{accent_rgba}" contype="0" conaffinity="0"/>
      {''.join(standoffs_xml)}

      <!-- ==================== 2. FLIGHT CONTROLLER (PIXHAWK / PX4 CUBE) ==================== -->
      {''.join(px4_dampers)}
      <geom name="uav{idx}_px4_carrier" type="box" pos="{0.042*s:.4f} 0 {0.066*s:.4f}"
            size="{0.032*s:.4f} {0.025*s:.4f} {0.004*s:.4f}" material="pcb_blue" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_px4_cube" type="box" pos="{0.042*s:.4f} 0 {0.079*s:.4f}"
            size="{0.022*s:.4f} {0.022*s:.4f} {0.011*s:.4f}" material="px4_case" contype="0" conaffinity="0"/>
      <!-- PX4 Status LED Strip -->
      <geom type="box" pos="{0.064*s:.4f} 0 {0.079*s:.4f}" size="{0.002*s:.4f} {0.010*s:.4f} {0.003*s:.4f}"
            rgba="0.1 0.95 0.4 1" contype="0" conaffinity="0"/>

      <!-- ==================== 3. EDGE AI COMPUTE (NVIDIA JETSON ORIN NANO) ==================== -->
      <geom name="uav{idx}_jetson_pcb" type="box" pos="{-0.048*s:.4f} 0 {0.066*s:.4f}"
            size="{0.040*s:.4f} {0.032*s:.4f} {0.005*s:.4f}" material="pcb_green" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_jetson_heatsink" type="box" pos="{-0.048*s:.4f} 0 {0.078*s:.4f}"
            size="{0.036*s:.4f} {0.028*s:.4f} {0.008*s:.4f}" material="gunmetal" contype="0" conaffinity="0"/>
      <!-- NVIDIA Green Accent Badge + Cooling Fan Hub -->
      <geom type="cylinder" pos="{-0.048*s:.4f} 0 {0.095*s:.4f}" size="{0.016*s:.4f} {0.003*s:.4f}"
            rgba="0.46 0.73 0.00 1" contype="0" conaffinity="0"/>
      {''.join(jetson_fins_xml)}

      <!-- ==================== 4. NAVIGATION SENSORS (RTK-GNSS + LASER ALTIMETER) ==================== -->
      <!-- Foldable Carbon RTK-GNSS Mast + Dual-Band White Mushroom Dome -->
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.062*s:.4f}" size="{0.011*s:.4f} {0.009*s:.4f}"
            material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.118*s:.4f}" size="{0.005*s:.4f} {0.052*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_rtk_dome" type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.174*s:.4f}"
            size="{0.034*s:.4f} {0.012*s:.4f}" rgba="0.95 0.96 0.98 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.012*s:.4f} {0.068*s:.4f} {0.163*s:.4f}" size="{0.035*s:.4f} {0.003*s:.4f}"
            material="cnc_alu" contype="0" conaffinity="0"/>
      <!-- Downward-Facing Laser Altimeter / LiDAR Rangefinder Pod (Underside Right) -->
      <geom name="uav{idx}_lidar_pod" type="box" pos="{0.045*s:.4f} {0.052*s:.4f} {-0.014*s:.4f}"
            size="{0.018*s:.4f} {0.014*s:.4f} {0.011*s:.4f}" material="gunmetal" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.045*s:.4f} {0.046*s:.4f} {-0.025*s:.4f}" size="{0.005*s:.4f} {0.003*s:.4f}"
            rgba="0.80 0.08 0.15 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.045*s:.4f} {0.058*s:.4f} {-0.025*s:.4f}" size="{0.005*s:.4f} {0.003*s:.4f}"
            rgba="0.12 0.15 0.20 1" contype="0" conaffinity="0"/>

      <!-- ==================== 5. COMMS & SAFETY (AD-HOC MESH + 4G/5G + ADS-B IN) ==================== -->
      <!-- Rear Ad-Hoc Mesh Radio Transceiver + Dual Angled MIMO Dipole Antennas -->
      <geom name="uav{idx}_mesh_radio" type="box" pos="{-0.108*s:.4f} 0 {0.028*s:.4f}"
            size="{0.022*s:.4f} {0.032*s:.4f} {0.013*s:.4f}" material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.122*s:.4f} {0.020*s:.4f} {0.036*s:.4f} {-0.155*s:.4f} {0.055*s:.4f} {0.125*s:.4f}"
            size="{0.0045*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.122*s:.4f} {-0.020*s:.4f} {0.036*s:.4f} {-0.155*s:.4f} {-0.055*s:.4f} {0.125*s:.4f}"
            size="{0.0045*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>

      <!-- Side 4G/5G Cellular Telemetry Modem + Flat Paddle Antenna -->
      <geom name="uav{idx}_cellular_mod" type="box" pos="{0.010*s:.4f} {-0.088*s:.4f} {0.028*s:.4f}"
            size="{0.024*s:.4f} {0.014*s:.4f} {0.012*s:.4f}" material="gunmetal" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.010*s:.4f} {-0.105*s:.4f} {0.068*s:.4f}" size="{0.012*s:.4f} {0.003*s:.4f} {0.032*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>

      <!-- Dedicated ADS-B In Receiver Module + Vertical 1090 MHz Brass/Gold Stub Antenna -->
      <geom name="uav{idx}_adsb_rx" type="box" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.065*s:.4f}"
            size="{0.016*s:.4f} {0.014*s:.4f} {0.008*s:.4f}" material="cnc_red" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.072*s:.4f} {-0.052*s:.4f} {0.108*s:.4f}" size="{0.0035*s:.4f} {0.036*s:.4f}"
            material="gold_lens" contype="0" conaffinity="0"/>

      <!-- ==================== 6. FIREPROOF 6S 16,000 mAh LiPo BATTERY PACK ==================== -->
      <!-- Underside Carbon Battery Tray -->
      <geom type="box" pos="{-0.022*s:.4f} 0 {-0.012*s:.4f}" size="{0.088*s:.4f} {0.048*s:.4f} {0.004*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      <!-- Fireproof Hard-Shell Orange-Red Enclosure + Black Retention Straps + Safety Latches -->
      <geom name="uav{idx}_batt" type="box" pos="{-0.022*s:.4f} 0 {-0.048*s:.4f}"
            size="{0.084*s:.4f} {0.045*s:.4f} {0.032*s:.4f}" material="fireproof_case" contype="0" conaffinity="0"/>
      <geom type="box" pos="{-0.055*s:.4f} 0 {-0.048*s:.4f}" size="{0.011*s:.4f} {0.0475*s:.4f} {0.034*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="box" pos="{0.012*s:.4f} 0 {-0.048*s:.4f}" size="{0.011*s:.4f} {0.0475*s:.4f} {0.034*s:.4f}"
            material="rubber_black" contype="0" conaffinity="0"/>
      <!-- Metallic Latch & XT90 Power Connector -->
      <geom type="box" pos="{-0.108*s:.4f} 0 {-0.048*s:.4f}" size="{0.005*s:.4f} {0.018*s:.4f} {0.014*s:.4f}"
            material="cnc_alu" contype="0" conaffinity="0"/>
      <geom type="box" pos="{-0.075*s:.4f} {0.048*s:.4f} {-0.026*s:.4f}" size="{0.009*s:.4f} {0.007*s:.4f} {0.006*s:.4f}"
            rgba="0.96 0.80 0.05 1" contype="0" conaffinity="0"/>

      <!-- ==================== 7. ARTICULATED 2-AXIS DUAL EO / LWIR THERMAL GIMBAL ==================== -->
      <!-- Front Gimbal Vibration Isolator Plate + 4 Rubber Balls -->
      <geom type="box" pos="{0.115*s:.4f} 0 {-0.002*s:.4f}" size="{0.034*s:.4f} {0.034*s:.4f} {0.004*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>
      {''.join(gimbal_dampers)}
      <geom type="box" pos="{0.115*s:.4f} 0 {-0.018*s:.4f}" size="{0.032*s:.4f} {0.032*s:.4f} {0.004*s:.4f}"
            material="carbon_weave" contype="0" conaffinity="0"/>

      <!-- Gimbal Roll Axis Body -->
      <body name="uav{idx}_gimbal_roll" pos="{0.115*s:.4f} 0 {-0.038*s:.4f}">
        <inertial pos="0 0 0" mass="0.04" diaginertia="2e-4 2e-4 2e-4"/>
        <joint name="uav{idx}_gimbal_roll_jnt" type="hinge" axis="1 0 0" range="-0.55 0.55" damping="0.02" armature="0.005"/>
        <!-- Roll Motor + L-Shaped CNC Yoke -->
        <geom type="cylinder" pos="{-0.024*s:.4f} 0 0" euler="0 90 0" size="{0.013*s:.4f} {0.009*s:.4f}"
              material="gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="{-0.008*s:.4f} {0.036*s:.4f} {-0.012*s:.4f}" size="{0.010*s:.4f} {0.005*s:.4f} {0.022*s:.4f}"
              material="cnc_alu" contype="0" conaffinity="0"/>
        <geom type="box" pos="{-0.008*s:.4f} {-0.036*s:.4f} {-0.012*s:.4f}" size="{0.010*s:.4f} {0.005*s:.4f} {0.022*s:.4f}"
              material="cnc_alu" contype="0" conaffinity="0"/>

        <!-- Gimbal Pitch Axis Body: Dual EO Zoom + LWIR Thermal Camera Turret -->
        <body name="uav{idx}_gimbal_pitch" pos="{0.008*s:.4f} 0 {-0.024*s:.4f}">
          <inertial pos="0 0 0" mass="0.06" diaginertia="3e-4 3e-4 3e-4"/>
          <joint name="uav{idx}_gimbal_pitch_jnt" type="hinge" axis="0 1 0" range="-0.35 1.35" damping="0.02" armature="0.005"/>
          <!-- Main Rugged Dual-Sensor Housing -->
          <geom name="uav{idx}_cam_body" type="box" pos="0 0 0" size="{0.032*s:.4f} {0.036*s:.4f} {0.024*s:.4f}"
                material="gunmetal" contype="0" conaffinity="0"/>
          <!-- EO Optical Zoom Barrel + Sapphire Lens (Left Side) -->
          <geom type="cylinder" pos="{0.034*s:.4f} {0.016*s:.4f} 0" euler="0 90 0"
                size="{0.017*s:.4f} {0.012*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_eo_lens" type="cylinder" pos="{0.045*s:.4f} {0.016*s:.4f} 0" euler="0 90 0"
                size="{0.013*s:.4f} {0.003*s:.4f}" material="eo_sapphire" contype="0" conaffinity="0"/>
          <!-- LWIR Thermal Barrel + Gold Germanium Lens (Right Side) -->
          <geom type="cylinder" pos="{0.034*s:.4f} {-0.016*s:.4f} 0" euler="0 90 0"
                size="{0.015*s:.4f} {0.010*s:.4f}" material="cnc_red" contype="0" conaffinity="0"/>
          <geom name="uav{idx}_lwir_lens" type="cylinder" pos="{0.044*s:.4f} {-0.016*s:.4f} 0" euler="0 90 0"
                size="{0.011*s:.4f} {0.003*s:.4f}" material="gold_lens" contype="0" conaffinity="0"/>
        </body>
      </body>

      <!-- ==================== 8. REINFORCED CARBON T-SKID LANDING GEAR ==================== -->
      <!-- Left Skid -->
      <geom type="capsule" fromto="{-0.068*s:.4f} {0.082*s:.4f} {0.002*s:.4f} {-0.095*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0075*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.068*s:.4f} {0.082*s:.4f} {0.002*s:.4f} {0.095*s:.4f} {0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0075*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0095*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.168*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {-0.135*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0125*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.135*s:.4f} {0.132*s:.4f} {-0.165*s:.4f} {0.168*s:.4f} {0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0125*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>
      <!-- Right Skid -->
      <geom type="capsule" fromto="{-0.068*s:.4f} {-0.082*s:.4f} {0.002*s:.4f} {-0.095*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0075*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.068*s:.4f} {-0.082*s:.4f} {0.002*s:.4f} {0.095*s:.4f} {-0.132*s:.4f} {-0.162*s:.4f}"
            size="{0.0075*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {0.165*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0095*s:.4f}" material="carbon_weave" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.168*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {-0.135*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0125*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.135*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f} {0.168*s:.4f} {-0.132*s:.4f} {-0.165*s:.4f}"
            size="{0.0125*s:.4f}" material="rubber_black" contype="0" conaffinity="0"/>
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
    """Real MuJoCo <sensor> suite matching Table 2: 9-DOF IMU, RTK-GNSS Pose, Laser Altimeter."""
    return f"""
    <accelerometer name="uav{idx}_acc"   site="uav{idx}_imu_site"/>
    <gyro          name="uav{idx}_gyro"  site="uav{idx}_imu_site"/>
    <magnetometer  name="uav{idx}_mag"   site="uav{idx}_imu_site"/>
    <framepos      name="uav{idx}_rtk_p" objtype="site" objname="uav{idx}_imu_site"/>
    <framequat     name="uav{idx}_rtk_q" objtype="site" objname="uav{idx}_imu_site"/>
    <rangefinder   name="uav{idx}_lidar" site="uav{idx}_lidar_site"/>"""


COMMON_ASSETS_AND_MATERIALS = """
    <texture name="carbon_tex" type="2d" file="../assets/carbon_weave.png"/>
    <material name="carbon_weave"   texture="carbon_tex" texrepeat="6 6" specular="0.45" shininess="0.6" reflectance="0.05"/>
    <material name="prop_carbon"    rgba="0.11 0.12 0.14 1" specular="0.35" shininess="0.5"/>
    <material name="gunmetal"       rgba="0.20 0.22 0.26 1" specular="0.60" shininess="0.7"/>
    <material name="cnc_alu"        rgba="0.78 0.81 0.85 1" specular="0.80" shininess="0.85"/>
    <material name="cnc_red"        rgba="0.75 0.14 0.14 1" specular="0.65" shininess="0.7"/>
    <material name="copper_coil"    rgba="0.76 0.42 0.18 1" specular="0.70" shininess="0.7"/>
    <material name="esc_body"       rgba="0.14 0.16 0.20 1" specular="0.30" shininess="0.4"/>
    <material name="pcb_green"      rgba="0.08 0.42 0.22 1" specular="0.35" shininess="0.5"/>
    <material name="pcb_blue"       rgba="0.08 0.26 0.56 1" specular="0.35" shininess="0.5"/>
    <material name="px4_case"       rgba="0.16 0.17 0.19 1" specular="0.45" shininess="0.6"/>
    <material name="fireproof_case" rgba="0.90 0.32 0.06 1" specular="0.30" shininess="0.4"/>
    <material name="rubber_black"   rgba="0.09 0.09 0.10 1" specular="0.12" shininess="0.15"/>
    <material name="eo_sapphire"    rgba="0.10 0.44 0.88 1" specular="0.95" shininess="0.95" reflectance="0.25"/>
    <material name="gold_lens"      rgba="0.88 0.68 0.20 1" specular="0.95" shininess="0.95" reflectance="0.25"/>
"""


def write_single_uav_scene(out_xml: Path):
    xml = f"""<mujoco model="hk_hillfire_uav_single">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.38 0.40 0.44" diffuse="0.58 0.58 0.60" specular="0.22 0.22 0.22"/>
    <rgba haze="0.12 0.18 0.28 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.18 0.28 0.42" rgb2="0.05 0.09 0.16" width="512" height="512"/>
    <texture name="blue_grid" type="2d" builtin="checker" rgb1="0.16 0.28 0.42" rgb2="0.23 0.37 0.53" width="512" height="512" mark="edge" markrgb="0.45 0.58 0.72"/>
    <material name="ground_mat" texture="blue_grid" texrepeat="16 16" reflectance="0.16" specular="0.25"/>
    {COMMON_ASSETS_AND_MATERIALS}
  </asset>

  <worldbody>
    <light name="sun_key" directional="true" pos="4 -5 9" dir="-0.35 0.4 -0.85" diffuse="0.92 0.92 0.90" specular="0.40 0.40 0.40" castshadow="true"/>
    <light name="rim_fill" directional="true" pos="-5 6 5" dir="0.5 -0.5 -0.5" diffuse="0.32 0.38 0.48" castshadow="false"/>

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

    {uav_body_xml(0, (-1.2, 0.0, 0.18), "0.12 0.47 0.71 1", scale=1.0, detailed=True)}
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


def write_swarm_hillside_scene(out_xml: Path):
    init_xy = [
        (-13.5, -13.5),
        (9.0,  -12.5),
        (16.5,  16.0),
        (-13.0,  14.0),
    ]
    accents = [
        "0.12 0.47 0.71 1",
        "0.95 0.50 0.08 1",
        "0.17 0.68 0.24 1",
        "0.58 0.38 0.78 1",
    ]
    bodies, acts, sens = [], [], []
    for i, ((ix, iy), col) in enumerate(zip(init_xy, accents)):
        z_gnd = float(eval_hillside_z(ix, iy))
        bodies.append(uav_body_xml(i, (ix, iy, z_gnd + 4.5), col, scale=1.75, detailed=False))
        acts.append(uav_actuators_xml(i))
        sens.append(uav_sensors_xml(i))

    hb_z = float(eval_hillside_z(-19.0, -19.0))

    xml = f"""<mujoco model="hk_hillfire_swarm_3d">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.36 0.40 0.44" diffuse="0.58 0.58 0.56" specular="0.18 0.18 0.18"/>
    <rgba haze="0.55 0.68 0.82 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.46 0.66 0.86" rgb2="0.16 0.26 0.42" width="512" height="512"/>
    <texture name="hill_tex" type="2d" builtin="checker" rgb1="0.22 0.42 0.24" rgb2="0.26 0.48 0.27" width="512" height="512" mark="edge" markrgb="0.18 0.34 0.19"/>
    <material name="hill_mat" texture="hill_tex" texrepeat="24 24" reflectance="0.04" specular="0.10" shininess="0.12"/>
    <hfield name="hk_ridge" file="../assets/hk_hillside_hfield.png" size="{HFIELD_HALF_XY} {HFIELD_HALF_XY} {HFIELD_MAX_Z} {HFIELD_BASE_Z}"/>
    {COMMON_ASSETS_AND_MATERIALS}
  </asset>

  <worldbody>
    <light name="sun_hk" directional="true" pos="22 -24 38" dir="-0.45 0.48 -0.75" diffuse="0.95 0.92 0.86" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-20 20 25" dir="0.5 -0.5 -0.6" diffuse="0.25 0.30 0.38" castshadow="false"/>

    <geom name="terrain" type="hfield" hfield="hk_ridge" pos="0 0 0" material="hill_mat" contype="1" conaffinity="1"/>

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
    generate_carbon_weave_texture(base / "assets" / "carbon_weave.png")
    generate_hillside_heightfield_png(base / "assets" / "hk_hillside_hfield.png")
    write_single_uav_scene(base / "models" / "uav_single_scene.xml")
    write_swarm_hillside_scene(base / "models" / "swarm_hillside_scene.xml")
    print("Built 1-to-1 Table 2 industrial MJCF assets and models in:", base)


if __name__ == "__main__":
    build_all()
