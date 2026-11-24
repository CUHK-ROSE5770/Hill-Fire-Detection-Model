# MuJoCo 4.0 Full 6-DOF Physics Simulation (`section3_system_design/mujoco_sim/`)

Full 6-DOF rigid-body physics simulations built in **MuJoCo 4.0.1** (200 Hz RK4 integration) for the **ROSE5770 Mini-Project** (*Cooperative Multi-UAV Swarm System for Early Hill Fire Detection and Perimeter Tracking in Hong Kong Country Parks*).

## Custom MJCF Models (`build_mjcf.py`)

1. **`models/uav_single_scene.xml`** — Custom **4.5 kg, 650 mm carbon-fiber X4 Hill-Fire UAV** (matching Table 2 mass `4.5 kg` and inertia `diag(0.042, 0.042, 0.075) kg·m²`) equipped with spinning rotors, dual EO + LWIR thermal gimbal pod, RTK-GNSS mushroom antenna, ADS-B rod, orange fireproof LiPo pack, and navigation LEDs inside the classic MuJoCo checkerboard arena with obstacle pillars.
2. **`models/swarm_hillside_scene.xml`** — **4 full-physics 6-DOF UAVs** operating over a 3D Hong Kong Country Park `<hfield>` mountain ridge (`assets/hk_hillside_hfield.png`) with a valley battery-swap helipad, draped dynamic 3D fire rings, rising smoke puffs, glowing 3D flight trails, and ground-projected sensor FOV rings.

## Generated High-Resolution Outputs (`outputs/`)

- `mujoco_uav_closeup.png` — 1920×1080 studio hero close-up of the custom 4.5 kg Hill-Fire UAV.
- `mujoco_single_showcase.png` & `mujoco_single_demo.mp4` — Smooth S-curve obstacle avoidance (`RMSE = 0.325 m`) + sudden 10 m/s crosswind gust rejection (`peak drift = 0.194 m`, `peak tilt = 14.9° ≤ ±15°`).
- `mujoco_swarm_showcase.png` & `mujoco_swarm_demo.mp4` — 4-UAV decentralized hillside patrol, APF fire-perimeter ring tracking, and `UAV-2` tangent RTH descent with 3-UAV self-healing (`0 collisions`, min spacing `4.68 m` scaled / `46.8 m` full-scale equivalent).
- `mujoco_metrics.json` — Verified physics metrics.

## Setup & Running Locally (macOS / Linux)

```bash
cd section3_system_design/mujoco_sim
uv venv .venv && uv pip install --python .venv/bin/python mujoco numpy pillow imageio imageio-ffmpeg matplotlib

# 1) Regenerate all HD PNG renders and 30 FPS MP4 videos (headless)
.venv/bin/python run_mujoco_demos.py

# 2) Open the native dark-panel interactive MuJoCo GUI viewer on macOS
.venv/bin/mjpython interactive_viewer.py --scene swarm
.venv/bin/mjpython interactive_viewer.py --scene single
```
