# Section 3: System Design, Architecture & Multi-Level Verification Suite

This folder contains the complete Section 3 report manuscript, self-created architecture/control diagrams, and a 5-script quantitative verification suite for the **ROSE5770 Mini-Project** (*Cooperative Multi-UAV Swarm System for Early Hill Fire Detection and Perimeter Tracking in Hong Kong Country Parks*).

## Contents

| File | Description | Outputs in `outputs/` |
| :--- | :--- | :--- |
| `Section3_System_Design_and_Methodology.md` | Complete English Section 3 report (aligned 1-to-1 with all Python & MuJoCo simulations), Table 3.1, Table 3.2, Figures 3.1–3.6, and APA 6th references | — |
| `generate_architecture_fig.py` | Self-created 300 DPI decentralized swarm system architecture mapped to Course Figure 2 | `figure2_system_architecture.png` |
| `swarm_sim.py` | 2.5D HK hillside DEM + wind-driven elliptical fire + 4-UAV decentralized APF/Voronoi swarm + battery-swap relay vs. Single-UAV baseline | `figure4_swarm_simulation.png`, `swarm_demo.mp4`, `swarm_demo.gif`, `simulation_metrics.json` |
| `monte_carlo_eval.py` | 30-trial randomized Monte Carlo scalability study (`N = 1, 2, 4, 6`) + APF/reciprocal safety barrier ablation (`OFF` vs `ON`) | `figure_s1_monte_carlo_ablation.png`, `monte_carlo_metrics.json` |
| `quadrotor_pid_sim.py` | Nonlinear 6-DOF 4.5 kg quadrotor cascaded PID + ESO wind-gust rejection (10 m/s ridge gust) + self-created PID block diagram | `figure_s2_cascaded_pid_control.png`, `pid_control_metrics.json` |
| `ray_dem_and_minsnap_eval.py` | 200-viewpoint Ray–DEM vs. flat-ground hillside geolocation accuracy (L5) + 7th-order $C^4$ Minimum-Snap patrol smoothness (L4) | `figure_s3_ray_dem_minsnap.png`, `ray_dem_minsnap_metrics.json` |
| `swarm_3d_sim.py` | True 3D terrain-following HK hillside visualization with draped 3D fire & translucent FOV cones + rotating 3D PPT animation | `figure_s4_3d_hillside_swarm.png`, `swarm_3d_demo.mp4`, `swarm_3d_demo.gif` |
| `mujoco_sim/` | **MuJoCo 4.0 full 6-DOF rigid-body physics simulator** (1-to-1 Table 2 industrial 4.5 kg carbon UAV MJCF with 4 individual motor actuators, 2-axis active gimbal, real `<sensor>` suite + 4-UAV 3D `<hfield>` swarm) | `mujoco_uav_annotated_blueprint.png`, `mujoco_uav_closeup.png`, `mujoco_single_showcase.png`, `mujoco_swarm_showcase.png`, `mujoco_single_demo.mp4`, `mujoco_swarm_demo.mp4` |

## Quick Start

```bash
pip install -r section3_system_design/requirements.txt
cd section3_system_design
python3 generate_architecture_fig.py
python3 swarm_sim.py
python3 monte_carlo_eval.py
python3 quadrotor_pid_sim.py
python3 ray_dem_and_minsnap_eval.py
python3 swarm_3d_sim.py
```

## Key Verified Quantitative Highlights

| Verification Module | Baseline / Ablation | Proposed Design | Improvement |
| :--- | :---: | :---: | :---: |
| Single Benchmark Detection Time (`swarm_sim.py`) | 148.0 s | **13.0 s** | **-91.2%** |
| 30-Trial Monte Carlo Detection Time (`N=1` vs `N=4`) | 110.7 ± 39.6 s | **15.9 ± 15.1 s** | **-85.6%** |
| 30-Trial Monte Carlo Steady Coverage (`N=1` vs `N=4`) | 31.3 ± 12.5% | **99.9 ± 0.2%** | **+68.6 pp** |
| Safety Ablation Breach Rate (`Barrier OFF` vs `ON`) | 36.7% (min 2.7 m) | **0.0% (min 33.2 m)** | **100% eliminated** |
| 6-DOF PID 10 m/s Gust Peak Drift (`Std` vs `PID+ESO`) | 0.93 m | **0.25 m** | **-73.3%** |
| Ray–DEM Hillside Geolocation Error (200 Views) | 20.81 m mean | **0.79 m mean** | **-96.2%** |
| Minimum-Snap Patrol RMS Jerk (`Linear` vs `Min-Snap`) | 1.98 m/s³ | **0.42 m/s³** | **-78.8%** |
