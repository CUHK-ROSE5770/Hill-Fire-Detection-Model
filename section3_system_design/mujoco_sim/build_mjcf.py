#!/usr/bin/env python3
"""
Procedural MJCF Model & Terrain Heightfield Builder for ROSE5770 MuJoCo Simulations.

Generates:
  1. assets/hk_hillside_hfield.png   (65x65 8-bit grayscale HK Country Park ridge DEM)
  2. models/uav_single_scene.xml     (High-detail 4.5 kg X4 Hill-Fire UAV + classic MuJoCo checkerboard + obstacles)
  3. models/swarm_hillside_scene.xml (4 full-physics 6-DOF UAVs over 3D HK hillside <hfield> + valley swap pad)
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image


# Consistent hillside DEM function mapped onto [-25, 25] x [-25, 25] m (1:10 scale of 500x500m sector)
HFIELD_HALF_XY = 25.0   # Arena spans [-25, +25] m -> 50 m x 50 m
HFIELD_MAX_Z = 7.2      # Peak hill elevation in MuJoCo arena (m)
HFIELD_BASE_Z = 0.5     # Base thickness below z=0


def raw_hillside_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth Hong Kong Country Park ridge elevation in [0, HFIELD_MAX_Z] for x,y in [-25, 25]."""
    # Map [-25, 25] -> [0, 500] to stay faithful to swarm_sim.py topography
    gx = (x + HFIELD_HALF_XY) * 10.0
    gy = (y + HFIELD_HALF_XY) * 10.0
    z_full = (
        120.0 * np.exp(-((gx - 340.0) ** 2 + (gy - 350.0) ** 2) / (2.0 * 140.0 ** 2))
        + 85.0 * np.exp(-((gx - 155.0) ** 2 + (gy - 335.0) ** 2) / (2.0 * 115.0 ** 2))
        + 55.0 * np.exp(-((gx - 375.0) ** 2 + (gy - 145.0) ** 2) / (2.0 * 110.0 ** 2))
        + 10.0 * np.sin(gx / 70.0) * np.cos(gy / 70.0)
    )
    # Flatten SW valley corner around (-19, -19) for clean swap pad placement
    valley_mask = 1.0 - np.exp(-((x + 19.0) ** 2 + (y + 19.0) ** 2) / (2.0 * 5.2 ** 2))
    z_full = np.maximum(0.0, z_full * valley_mask)
    return z_full


def eval_hillside_z(x, y):
    """Exact heightfield surface elevation in MuJoCo world coordinates (meters)."""
    # Compute global min/max on the exact same grid used for PNG quantization
    xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    ys = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    XX, YY = np.meshgrid(xs, ys)
    Z_grid = raw_hillside_elevation(XX, YY)
    zmin, zmax = float(Z_grid.min()), float(Z_grid.max())
    val = raw_hillside_elevation(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    norm = np.clip((val - zmin) / max(zmax - zmin, 1e-6), 0.0, 1.0)
    return norm * HFIELD_MAX_Z


def generate_hillside_heightfield_png(out_png: Path):
    """Save 65x65 grayscale heightfield image (row 0 = +Y in MuJoCo PNG convention)."""
    xs = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    ys = np.linspace(-HFIELD_HALF_XY, HFIELD_HALF_XY, 65)
    XX, YY = np.meshgrid(xs, ys)
    Z = raw_hillside_elevation(XX, YY)
    Z_norm = (Z - Z.min()) / max(float(Z.max() - Z.min()), 1e-6)
    # Flip vertically because image row 0 corresponds to +Y in MuJoCo hfield PNG loader
    img_arr = np.round(np.flipud(Z_norm) * 255.0).astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_arr, mode="L").save(out_png)


def uav_body_xml(idx: int, init_pos, accent_rgba: str, scale: float = 1.0) -> str:
    """
    Build a detailed 4.5 kg 650 mm carbon-fiber X4 Hill-Fire UAV MJCF body.
    Includes:
      - Exact Table 2 mass (4.5 kg) & inertia (0.042, 0.042, 0.075 kg*m^2)
      - Carbon chassis plates, Jetson/PX4 avionics deck, orange fireproof LiPo pack
      - Dual EO + LWIR thermal gimbal pod with blue & gold lenses
      - RTK-GNSS mushroom antenna + ADS-B rod antenna
      - 4 X-config carbon arms, brushless motors, LEDs, and 4 spinning rotor joints
    """
    s = scale
    arm = 0.23 * s          # X/Y offset for 650mm diagonal wheelbase (0.23 * sqrt(2) = 0.325 m)
    arm_len = 0.165 * s
    prop_r = 0.155 * s
    px, py, pz = init_pos

    arm_specs = [
        ("fl", +arm, +arm, +45.0, "0.10 0.90 0.25 1"),   # Front-Left (Green nav LED)
        ("fr", +arm, -arm, -45.0, "0.95 0.15 0.15 1"),   # Front-Right (Red nav LED)
        ("rl", -arm, +arm, +135.0, "0.20 0.65 1.00 1"),  # Rear-Left (Blue LED)
        ("rr", -arm, -arm, -135.0, "0.20 0.65 1.00 1"),  # Rear-Right (Blue LED)
    ]

    arms_xml = []
    for tag, mx, my, deg, led_rgba in arm_specs:
        rad = math.radians(deg)
        ax_c = 0.52 * mx
        ay_c = 0.52 * my
        arms_xml.append(f"""
        <!-- Arm {tag} -->
        <geom name="uav{idx}_arm_{tag}" type="capsule" fromto="0 0 {0.01*s:.4f} {mx:.4f} {my:.4f} {0.025*s:.4f}"
              size="{0.015*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
        <geom name="uav{idx}_motor_{tag}" type="cylinder" pos="{mx:.4f} {my:.4f} {0.038*s:.4f}"
              size="{0.028*s:.4f} {0.018*s:.4f}" material="metal_dark" contype="0" conaffinity="0"/>
        <geom name="uav{idx}_bell_{tag}" type="cylinder" pos="{mx:.4f} {my:.4f} {0.056*s:.4f}"
              size="{0.024*s:.4f} {0.008*s:.4f}" material="silver_metal" contype="0" conaffinity="0"/>
        <geom name="uav{idx}_led_{tag}" type="sphere" pos="{mx*1.08:.4f} {my*1.08:.4f} {0.018*s:.4f}"
              size="{0.014*s:.4f}" rgba="{led_rgba}" contype="0" conaffinity="0"/>
        <body name="uav{idx}_rotor_{tag}" pos="{mx:.4f} {my:.4f} {0.068*s:.4f}">
          <inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>
          <joint name="uav{idx}_prop_jnt_{tag}" type="hinge" axis="0 0 1" damping="0.0"/>
          <geom type="box" size="{prop_r:.4f} {0.016*s:.4f} {0.003*s:.4f}" material="prop_blade" contype="0" conaffinity="0"/>
          <geom type="cylinder" size="{prop_r:.4f} {0.002*s:.4f}" rgba="0.78 0.86 0.95 0.16" contype="0" conaffinity="0"/>
        </body>""")

    return f"""
    <body name="uav_{idx}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="uav{idx}_free"/>
      <inertial pos="0 0 0" mass="4.5" diaginertia="0.042 0.042 0.075"/>
      <site name="uav{idx}_center" pos="0 0 0" size="0.02"/>

      <!-- Collision hull for clean ground contact -->
      <geom name="uav{idx}_col" type="box" pos="0 0 {-0.05*s:.4f}" size="{0.14*s:.4f} {0.14*s:.4f} {0.095*s:.4f}"
            rgba="0 0 0 0" contype="1" conaffinity="1"/>

      <!-- Main Carbon-Fiber Octagonal Chassis & Avionics Stack -->
      <geom name="uav{idx}_plate_bot" type="cylinder" pos="0 0 {0.0*s:.4f}" size="{0.125*s:.4f} {0.012*s:.4f}"
            material="carbon" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_plate_top" type="cylinder" pos="0 0 {0.048*s:.4f}" size="{0.115*s:.4f} {0.010*s:.4f}"
            material="carbon" contype="0" conaffinity="0"/>
      <geom name="uav{idx}_avionics" type="box" pos="0 0 {0.024*s:.4f}" size="{0.085*s:.4f} {0.072*s:.4f} {0.020*s:.4f}"
            material="metal_dark" contype="0" conaffinity="0"/>
      <!-- Team Accent Canopy Ring (Color-Coded per UAV) -->
      <geom name="uav{idx}_accent" type="cylinder" pos="0 0 {0.060*s:.4f}" size="{0.095*s:.4f} {0.010*s:.4f}"
            rgba="{accent_rgba}" contype="0" conaffinity="0"/>

      <!-- Top RTK-GNSS Mushroom Antenna + ADS-B Rod -->
      <geom type="cylinder" pos="{-0.04*s:.4f} 0 {0.105*s:.4f}" size="{0.008*s:.4f} {0.042*s:.4f}"
            material="carbon" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{-0.04*s:.4f} 0 {0.152*s:.4f}" size="{0.036*s:.4f} {0.012*s:.4f}"
            rgba="0.95 0.96 0.98 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="{0.055*s:.4f} {0.035*s:.4f} {0.095*s:.4f}" size="{0.004*s:.4f} {0.032*s:.4f}"
            material="silver_metal" contype="0" conaffinity="0"/>

      <!-- Underside Fireproof 6S LiPo Battery Pack (Orange-Red) -->
      <geom name="uav{idx}_batt" type="box" pos="{-0.025*s:.4f} 0 {-0.038*s:.4f}"
            size="{0.078*s:.4f} {0.048*s:.4f} {0.028*s:.4f}" rgba="0.88 0.30 0.08 1" contype="0" conaffinity="0"/>

      <!-- Front Dual EO + LWIR Thermal Gimbal Pod -->
      <geom type="box" pos="{0.085*s:.4f} 0 {-0.045*s:.4f}" size="{0.038*s:.4f} {0.046*s:.4f} {0.032*s:.4f}"
            material="metal_dark" contype="0" conaffinity="0"/>
      <!-- EO Zoom Lens (Sapphire Blue) -->
      <geom type="cylinder" pos="{0.125*s:.4f} {0.020*s:.4f} {-0.046*s:.4f}" euler="0 90 0"
            size="{0.018*s:.4f} {0.008*s:.4f}" rgba="0.12 0.42 0.82 1" contype="0" conaffinity="0"/>
      <!-- LWIR Thermal Lens (Metallic Gold Germanium) -->
      <geom type="cylinder" pos="{0.125*s:.4f} {-0.020*s:.4f} {-0.046*s:.4f}" euler="0 90 0"
            size="{0.015*s:.4f} {0.008*s:.4f}" rgba="0.85 0.65 0.18 1" contype="0" conaffinity="0"/>

      <!-- Dual Carbon Landing Skids -->
      <geom type="capsule" fromto="{-0.06*s:.4f} {0.08*s:.4f} {-0.01*s:.4f} {-0.08*s:.4f} {0.115*s:.4f} {-0.135*s:.4f}"
            size="{0.008*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.06*s:.4f} {0.08*s:.4f} {-0.01*s:.4f} {0.08*s:.4f} {0.115*s:.4f} {-0.135*s:.4f}"
            size="{0.008*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.14*s:.4f} {0.115*s:.4f} {-0.138*s:.4f} {0.14*s:.4f} {0.115*s:.4f} {-0.138*s:.4f}"
            size="{0.010*s:.4f}" material="carbon" contype="0" conaffinity="0"/>

      <geom type="capsule" fromto="{-0.06*s:.4f} {-0.08*s:.4f} {-0.01*s:.4f} {-0.08*s:.4f} {-0.115*s:.4f} {-0.135*s:.4f}"
            size="{0.008*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{0.06*s:.4f} {-0.08*s:.4f} {-0.01*s:.4f} {0.08*s:.4f} {-0.115*s:.4f} {-0.135*s:.4f}"
            size="{0.008*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="{-0.14*s:.4f} {-0.115*s:.4f} {-0.138*s:.4f} {0.14*s:.4f} {-0.115*s:.4f} {-0.138*s:.4f}"
            size="{0.010*s:.4f}" material="carbon" contype="0" conaffinity="0"/>
      {''.join(arms_xml)}
    </body>"""


def uav_actuators_xml(idx: int) -> str:
    """Body-frame thrust + 3-axis torque wrench actuators for exact 6-DOF control."""
    return f"""
    <general name="uav{idx}_thrust" site="uav{idx}_center" gear="0 0 1 0 0 0" ctrlrange="0 96"/>
    <general name="uav{idx}_tx"     site="uav{idx}_center" gear="0 0 0 1 0 0" ctrlrange="-12 12"/>
    <general name="uav{idx}_ty"     site="uav{idx}_center" gear="0 0 0 0 1 0" ctrlrange="-12 12"/>
    <general name="uav{idx}_tz"     site="uav{idx}_center" gear="0 0 0 0 0 1" ctrlrange="-6 6"/>"""


COMMON_MATERIALS = """
    <material name="carbon" rgba="0.12 0.13 0.15 1" specular="0.35" shininess="0.5"/>
    <material name="metal_dark" rgba="0.22 0.24 0.28 1" specular="0.5" shininess="0.6"/>
    <material name="silver_metal" rgba="0.75 0.78 0.82 1" specular="0.7" shininess="0.8"/>
    <material name="prop_blade" rgba="0.16 0.17 0.19 1" specular="0.2" shininess="0.3"/>
"""


def write_single_uav_scene(out_xml: Path):
    xml = f"""<mujoco model="hk_hillfire_uav_single">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="RK4"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.38 0.42" diffuse="0.55 0.55 0.58" specular="0.2 0.2 0.2"/>
    <rgba haze="0.12 0.18 0.28 1"/>
  </visual>

  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.18 0.28 0.42" rgb2="0.05 0.09 0.16" width="512" height="512"/>
    <texture name="blue_grid" type="2d" builtin="checker" rgb1="0.16 0.28 0.42" rgb2="0.23 0.37 0.53" width="512" height="512" mark="edge" markrgb="0.45 0.58 0.72"/>
    <material name="ground_mat" texture="blue_grid" texrepeat="16 16" reflectance="0.16" specular="0.25"/>
    {COMMON_MATERIALS}
  </asset>

  <worldbody>
    <light name="sun_key" directional="true" pos="4 -5 9" dir="-0.35 0.4 -0.85" diffuse="0.9 0.9 0.88" specular="0.35 0.35 0.35" castshadow="true"/>
    <light name="rim_fill" directional="true" pos="-5 6 5" dir="0.5 -0.5 -0.5" diffuse="0.25 0.32 0.42" castshadow="false"/>

    <geom name="floor" type="plane" size="30 30 0.1" material="ground_mat" contype="1" conaffinity="1"/>

    <!-- Obstacle / Tree-Trunk Pillars for S-Curve Avoidance Showcase -->
    <geom name="obs_1" type="box" pos="0.8 -0.65 0.85" size="0.22 0.22 0.85" rgba="0.85 0.20 0.55 1" contype="0" conaffinity="0"/>
    <geom name="obs_2" type="box" pos="3.1 0.75 0.95"  size="0.22 0.22 0.95" rgba="0.32 0.22 0.88 1" contype="0" conaffinity="0"/>
    <geom name="obs_3" type="box" pos="2.1 -1.55 0.75" size="0.22 0.22 0.75" rgba="0.95 0.62 0.12 1" contype="0" conaffinity="0"/>

    <!-- Simulated Hotspot Target Marker on Ground -->
    <geom name="fire_beacon_outer" type="cylinder" pos="4.6 0.0 0.02" size="0.48 0.02" rgba="1.0 0.35 0.05 0.75" contype="0" conaffinity="0"/>
    <geom name="fire_beacon_inner" type="cylinder" pos="4.6 0.0 0.03" size="0.24 0.03" rgba="1.0 0.75 0.10 0.92" contype="0" conaffinity="0"/>

    <!-- Takeoff Pad -->
    <geom name="home_pad" type="cylinder" pos="-1.2 0.0 0.01" size="0.45 0.01" rgba="0.14 0.18 0.24 1" contype="0" conaffinity="0"/>

    {uav_body_xml(0, (-1.2, 0.0, 0.16), "0.12 0.47 0.71 1", scale=1.0)}
  </worldbody>

  <actuator>
    {uav_actuators_xml(0)}
  </actuator>
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")


def write_swarm_hillside_scene(out_xml: Path):
    # Initial 4-UAV positions across the 50m x 50m hillside arena
    init_xy = [
        (-13.5, -13.5),  # UAV-1 (Blue, SW)
        (9.0,  -12.5),   # UAV-2 (Orange, SE)
        (16.5,  16.0),   # UAV-3 (Green, NE)
        (-13.0,  14.0),  # UAV-4 (Purple, NW)
    ]
    accents = [
        "0.12 0.47 0.71 1",  # Blue
        "0.95 0.50 0.08 1",  # Orange
        "0.17 0.68 0.24 1",  # Green
        "0.58 0.38 0.78 1",  # Purple
    ]
    bodies = []
    acts = []
    for i, ((ix, iy), col) in enumerate(zip(init_xy, accents)):
        z_gnd = float(eval_hillside_z(ix, iy))
        # Visual scale 1.75x so all 4 drones, spinning props & shadows are super clear from wide hillside camera
        bodies.append(uav_body_xml(i, (ix, iy, z_gnd + 4.5), col, scale=1.75))
        acts.append(uav_actuators_xml(i))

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
    {COMMON_MATERIALS}
  </asset>

  <worldbody>
    <light name="sun_hk" directional="true" pos="22 -24 38" dir="-0.45 0.48 -0.75" diffuse="0.95 0.92 0.86" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="sky_fill" directional="true" pos="-20 20 25" dir="0.5 -0.5 -0.6" diffuse="0.25 0.30 0.38" castshadow="false"/>

    <!-- 3D Hong Kong Country Park Hillside Terrain -->
    <geom name="terrain" type="hfield" hfield="hk_ridge" pos="0 0 0" material="hill_mat" contype="1" conaffinity="1"/>

    <!-- Valley Base / Automated Battery-Swap Helipad -->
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
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")


def build_all():
    base = Path(__file__).resolve().parent
    generate_hillside_heightfield_png(base / "assets" / "hk_hillside_hfield.png")
    write_single_uav_scene(base / "models" / "uav_single_scene.xml")
    write_swarm_hillside_scene(base / "models" / "swarm_hillside_scene.xml")
    print("Built MJCF assets and models in:", base)


if __name__ == "__main__":
    build_all()
