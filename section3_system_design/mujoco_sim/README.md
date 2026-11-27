# MuJoCo Full 6-DOF Physics Simulation (`section3_system_design/mujoco_sim/`)

Full 6-DOF rigid-body physics simulations built in **MuJoCo 3.17** (200 Hz RK4 integration) for the **ROSE5770 Mini-Project** (*Cooperative Multi-UAV Swarm System for Early Hill Fire Detection and Perimeter Tracking in Hong Kong Country Parks*).

## Custom 1-to-1 CAD-Mesh MJCF Models (`generate_uav_meshes.py`, `build_mjcf.py`)

Every hardware module listed in Report **Table 3.1** is modeled with **42 procedural aerospace-CAD Wavefront `.obj` meshes** (explicit smooth/creased vertex normals + UV coordinates, `assets/meshes/`), 3 high-resolution procedural textures (`carbon_weave.png`, `brushed_alu.png`, `pcb_trace.png`), individual motor actuation, and real MuJoCo `<sensor>` blocks:

1. **`models/uav_single_scene.xml`** — Custom **4.50 kg, 650 mm woven carbon-fiber X4 Hill-Fire UAV** (`4.38 kg` frame/avionics/battery + `0.10 kg` articulated 2-axis gimbal + `0.02 kg` rotors = `4.50 kg` exact):
   - **Airframe & Power**: Chamfered octagonal carbon-fiber decks with 4 flared X-arm root lugs, vented louvered inter-deck side cowlings, 8 CNC aluminum standoffs + hex cap bolts, gold-trace central PDB, anodized red CNC split-collar folding clamps + knurled locking knobs, 4 contoured **40A FOC ESCs** with 7-fin aluminum heatsinks, 4 vented **BLDC motors** with 12-pole notched copper stators driven by **4 individual motor-site thrust+reaction-torque actuators (`0–24 N`)**, sculpted **3D twisted NACA-2412 scimitar carbon propellers** with conforming yellow wingtips, rugged ribbed fireproof **6S 16,000 mAh LiPo** with straps, 4-bar SoC gauge, XT90 & braided power cables, and carbon T-skid landing gear with CNC T-joints, cross-braces & ribbed rubber feet.
   - **Avionics & Sensors**: Beveled **Pixhawk / PX4 Cube** on orange dampers + carrier connectors, **NVIDIA Jetson Orin Nano** (11-fin carved heatsink + 7-blade recessed axial fan + NVIDIA-green shroud ring), **Zenmuse-style articulated 2-axis stabilized EO + LWIR thermal gimbal** (hourglass dampers, curved CNC U-yoke, finned turret, stepped barrels & curved sapphire/gold optics), **lathe-revolved RTK-GNSS radome** with cyan lock ring, **dual-optic Laser Altimeter pod** (`<rangefinder>`), **finned Ad-Hoc Mesh radio + dual tapered MIMO dipoles**, **4G/5G aerodynamic paddle**, and **ADS-B In receiver + 1090 MHz coil-loaded whip**.
2. **`models/swarm_hillside_scene.xml`** — **4 full-physics 6-DOF UAVs** (sharing all 44 scaled CAD/vegetation meshes) over a 3D Hong Kong Country Park `<hfield>` mountain ridge with a 1024×1024 DEM-aligned autumn terrain texture (`assets/hk_terrain_tex.png`), 78 low-poly 3D pine/scrub trees, valley battery-swap helipad, and a **5-layer volumetric wildfire renderer** (fractal jagged perimeter, matte charred black-ash burn scar + pulsing smoldering ember beds, 220+ self-emissive wind-tilted 3-layer blackbody flame tongues, 48 spiralling ember sparks, 88 billowing silvery-ash smoke puffs, dynamic warm bounce light, and selective optical lens bloom).

## Generated High-Resolution Outputs (`outputs/`)

- `mujoco_uav_annotated_blueprint.png` — **1-to-1 Table 3.1 Hardware Callout Blueprint** (front & rear 3/4 views with exact 3D-to-2D projected callouts for every hardware module).
- `mujoco_uav_closeup.png` — 1920×1080 studio hero close-up of the CAD-mesh industrial 4.50 kg Hill-Fire UAV.
- `mujoco_single_showcase.png` & `mujoco_single_demo.mp4` — Smooth S-curve obstacle avoidance (`RMSE = 0.322 m`) + sudden 10 m/s crosswind gust rejection (`peak drift = 0.193 m`, `peak tilt = 14.89° ≤ ±15°`, active 2-axis gimbal stabilization, live laser altimeter `<rangefinder>` mean error `0.040 m`).
- `mujoco_swarm_showcase.png` & `mujoco_swarm_demo.mp4` — 4-UAV decentralized hillside patrol, APF fire-perimeter ring tracking, and `UAV-2` tangent RTH descent with 3-UAV self-healing (`0 collisions`, min spacing `4.25 m` scaled / `42.5 m` full-scale equivalent).
- `mujoco_metrics.json` — Verified physics and sensor telemetry metrics.

## Setup & Running Locally (macOS / Linux)

```bash
cd section3_system_design/mujoco_sim
uv venv .venv && uv pip install --python .venv/bin/python "mujoco>=3.2,<4.0" numpy pillow imageio imageio-ffmpeg matplotlib

# 1) Regenerate all HD PNG renders, 1-to-1 hardware blueprint, and 30 FPS MP4 videos (headless)
.venv/bin/python run_mujoco_demos.py

# 2) Inspect static 1-to-1 3D UAV design model (use plain python on macOS; press Space to pause gravity)
.venv/bin/python -m mujoco.viewer --mjcf=models/uav_single_scene.xml

# 3) Run live interactive dynamic flight simulation (uses mjpython on macOS)
.venv/bin/mjpython interactive_viewer.py --scene swarm
.venv/bin/mjpython interactive_viewer.py --scene single
```
