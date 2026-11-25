# 3. System Design and Methodology

## 3.1 Overall Decentralized Autonomous Swarm Architecture

Aligned with the autonomous unmanned system framework studied in this course, the proposed solution integrates four homogeneous multi-rotor UAVs, an Ad-hoc Mesh communication layer, and a GIS-enabled Ground Control Station (GCS) into a closed-loop decentralized swarm (Figure 2). Rather than relying on a centralized ground computer for real-time commands, each UAV operates autonomously—executing onboard perception, state estimation, trajectory optimization, and flight control—while asynchronously exchanging compact state vectors, B-spline trajectories, and fire alerts with peers. This eliminates single-point failure: if one UAV loses cellular signal behind a ridge or returns for battery replacement, the remaining aircraft autonomously rebalance coverage without mission interruption.

![Figure 2: Decentralized Multi-UAV Swarm Architecture Mapped to the Autonomous Unmanned System Framework](outputs/figure2_system_architecture.png)
*Figure 2. Self-created decentralized multi-UAV swarm system architecture mapped directly to the studied autonomous unmanned system framework.*

## 3.2 Hardware Platform, Sensing Payload, and Mountain Communication

Each node adopts a weather-resistant 650 mm carbon-fiber multi-rotor airframe with a 4.5 kg maximum takeoff weight (MTOW), fitting Hong Kong Civil Aviation Department (CAD) Category A2 limits (250 g–7 kg) while withstanding ridge crosswinds. As detailed in Table 2, a Pixhawk/PX4 flight controller handles deterministic stabilization, while an NVIDIA Jetson Orin Nano runs onboard AI inference and planning. A two-axis gimbal mounts an electro-optical (EO) zoom camera for early faint-smoke detection and a long-wave infrared (LWIR) thermal imager for canopy penetration and nighttime hotspot confirmation. Because 4G/5G coverage often drops in steep country-park valleys (e.g., Pat Sin Leng and Tai Mo Shan), an Ad-hoc Mesh radio (300 m range) relays alerts across peer nodes. An ADS-B In receiver further enables automated airspace yielding to Government Flying Service (GFS) firefighting helicopters.

**Table 2. Unified Hardware Specifications and Operational Parameters of Each UAV Unit**

| Subsystem | Specification / Selected Component | Key Role & Engineering Justification |
| :--- | :--- | :--- |
| **Airframe & MTOW** | 650 mm weather-resistant carbon multi-rotor; **4.5 kg** MTOW | Fits HK CAD Category A2 (< 7 kg); high ridge-wind stability |
| **Propulsion & Power** | BLDC motors + 40A ESCs; 6S 16,000 mAh LiPo in fireproof case | **~40 min** endurance; cruises at **8 m/s** at **70 m** AGL |
| **Flight & Edge Compute** | Pixhawk / PX4 + NVIDIA Jetson Orin Nano | Decouples low-level control from real-time AI & planning |
| **Perception Payload** | Dual EO / LWIR thermal gimbal (~58 m ground FOV radius at 70 m AGL) | Early white-smoke detection (EO) + thermal ΔT cross-check (LWIR) |
| **Navigation Sensors** | RTK-GNSS + 9-DOF IMU + barometer / laser altimeter | Decimeter-level 3D pose estimation via EKF |
| **Communication & Safety** | Ad-hoc Mesh (300 m) + 4G/5G hybrid + ADS-B In receiver | Valley multi-hop relay; automated manned helicopter deconfliction |

## 3.3 Positioning, State Estimation, and Ray–DEM Fire Geolocation

Each UAV estimates 3D position $\mathbf{p} \in \mathbb{R}^3$, velocity $\mathbf{v}$, and rotation matrix $\mathbf{R} \in SO(3)$ via an Extended Kalman Filter (EKF) fusing RTK-GNSS, 9-DOF IMU, and barometric/laser altitude. Because flat-ground projection yields severe errors on steep Hong Kong slopes, each confirmed smoke or flame bounding-box centroid $(u, v)$ is back-projected using camera intrinsics $\mathbf{K}$ and EKF pose $(\mathbf{p}, \mathbf{R})$ to intersect the Hong Kong Lands Department Digital Elevation Model (DEM). Across 200 simulated hillside viewpoints with realistic EKF and pixel noise (`ray_dem_and_minsnap_eval.py`), Ray–DEM intersection reduced mean geolocation error from **20.81 m** to **0.79 m** (**-96.2%**). Multi-UAV detections are then fused at the GCS into a real-time GIS fire-perimeter map.

## 3.4 Dynamic Modelling and Cascaded Flight Control

Each quadrotor follows 6-DOF rigid-body dynamics subject to gravity compensation and mountain gust disturbances. PX4 executes a two-stage cascaded PID controller: the outer loop maps position/velocity errors into thrust and attitude setpoints, while the inner loop stabilizes attitude and body angular rates into motor thrusts via X4 mixing. An Extended State Observer (ESO) supplies disturbance feedforward alongside ±15° tilt clamping, integral anti-windup, and thrust saturation limits. Nonlinear 6-DOF gust-rejection trials (`quadrotor_pid_sim.py`) under a sudden **10 m/s** ridge crosswind confirmed that PID+ESO cut peak lateral drift by **73.3%** (**0.25 m** vs. **0.93 m** for standard PID), keeping pitch within **14.9°** and peak motor load at **49.5%**.

## 3.5 Two-Stage Swarm Motion Planning and Collision Avoidance

### 3.5.1 Stage 1: Risk-Weighted Voronoi Coverage Patrol

Before ignition is detected, the GCS generates a prior fire-risk map $P(x, y)$ from Hong Kong Observatory wind forecasts, dryness indices, and historical hotspots. Risk-weighted Voronoi partitioning assigns non-overlapping sectors to the four UAVs, prioritizing high-risk ridges. Within each cell, a 7th-order $C^4$-continuous minimum-snap polynomial trajectory (Mellinger & Kumar, 2011) smooths boustrophedon turns, reducing peak acceleration by **49.8%** and RMS jerk by **78.8%** compared with piecewise-linear patrol.

### 3.5.2 Stage 2: APF and EGO-Swarm Perimeter Tracking with Reciprocal Avoidance

Upon three-frame ignition confirmation and a Mesh `FIRE_ALERT`, the swarm shifts to perimeter tracking along a standoff ring ($d_{\text{obs}} = 26\text{ m}$) outside the expanding fire boundary. Guidance combines Tanner's Artificial Potential Field (APF) (Tanner et al., 2003) with EGO-Swarm decentralized B-spline optimization (Zhou et al., 2021). Three virtual forces govern each active UAV: (1) cyclic azimuth attraction ($\Delta\phi = 2\pi / N_{\text{active}}$) spacing aircraft evenly without crossing paths; (2) inter-agent repulsion enforcing $d_{ij} \ge 25\text{ m}$; and (3) a thermal-core barrier maintaining $d_{\text{fire}} \ge 15\text{ m}$ outside active flames. Local B-spline trajectories minimize $\min_{\mathbf{Q}} \{\omega_s J_s + \omega_d J_d + \omega_c J_c + \omega_w J_w\}$ (smoothness, feasibility, fire clearance, and reciprocal avoidance), validated through asynchronous trajectory sharing.

## 3.6 Distributed Task Planning and Battery-Swap Relay

An onboard Behavior Tree coordinates five states: *Risk-Map Patrol*, *3-Frame Verification*, *Swarm Perimeter Tracking*, *Battery-Swap Relay*, and *Helicopter Yield*. To sustain multi-hour fires beyond the 40 min flight limit, a UAV reaching 30% State of Charge (SoC) broadcasts `LEAVING` and executes a fire-avoiding tangent Return-to-Home (RTH) detour to the swap pad, while the three remaining aircraft seamlessly rebalance from 90° to 120° spacing until the recharged node rejoins.

## 3.7 Multi-UAV Cooperative Simulation, 3D Visualization, and Monte Carlo Verification

A Python 2.5D/3D simulation suite (`swarm_sim.py`, `swarm_3d_sim.py`, `monte_carlo_eval.py`) validated the swarm over a 500 m × 500 m Hong Kong hillside DEM with a wind-driven elliptical fire spread model (Rothermel, 1972) under northeast monsoon winds. In the 210 s benchmark (Figure 4), the 4-UAV swarm detected ignition in **13.0 s** versus **148.0 s** for a single UAV (**-91.2%**) and sustained **96.0%** average perimeter coverage (**99.9%** during `UAV-2`'s **87.0–172.0 s** battery-swap relay) versus **31.5%** post-detection single-UAV coverage, with **zero collisions** (min spacing **34.4 m**) and **zero fire breaches** (min clearance **20.6 m**). Across 30 randomized Monte Carlo trials (Table 3), 4 UAVs emerged as the cost-optimal configuration (**15.9 ± 15.1 s** detection; **99.9%** coverage), while disabling the APF/reciprocal barrier raised safety-breach rate from **0%** to **36.7%**.

**Table 3. Summary of Multi-Level Simulation & Quantitative Verification Results (`section3_system_design/`)**

| Verification Module | Baseline / Ablation | Proposed Design | Quantified Improvement |
| :--- | :---: | :---: | :---: |
| **30-Trial Monte Carlo: Detection Time** (`N=1` vs `N=4`) | 110.7 ± 39.6 s | **15.9 ± 15.1 s** | **-85.6%** detection latency |
| **30-Trial Monte Carlo: Steady Coverage** (`N=1` vs `N=4`) | 31.3 ± 12.5% | **99.9 ± 0.2%** | **+68.6 pp** perimeter coverage |
| **Safety Ablation: Breach Rate** (`Barrier OFF` vs `ON`) | 36.7% (min 2.7 m) | **0.0% (min 33.2 m)** | **100%** breach elimination |
| **6-DOF PID 10 m/s Gust Rejection** (`Std PID` vs `PID+ESO`) | 0.93 m peak drift | **0.25 m peak drift** | **-73.3%** drift; tilt ≤ 14.9° |
| **Ray–DEM Geolocation (200 Views)** (`Flat` vs `Ray–DEM`) | 20.81 m mean err | **0.79 m mean err** | **-96.2%** localization error |
| **Minimum-Snap Patrol Smoothness** (`Linear` vs `Min-Snap`) | 1.98 m/s³ RMS jerk | **0.42 m/s³ RMS jerk** | **-78.8%** jerk; **-49.8%** peak acc |
| **MuJoCo 4.0 6-DOF Physics** (`mujoco_sim/`) | 10 m/s gust + 4-UAV `<hfield>` | **0.19 m drift; 0 collisions** | Tilt ≤ **14.9°**; min sep **42.8 m** eq.; LiDAR err **0.04 m** |

![Figure 4: Multi-UAV Cooperative Hill-Fire Detection & Perimeter Tracking Simulation](outputs/figure4_swarm_simulation.png)
*Figure 4. Self-created 2.5D multi-UAV cooperative simulation results: (a) Stage 1→2 Voronoi patrol and fire summon; (b) Stage 3 tangent RTH detour of UAV-2 and 3-UAV self-healing formation; (c) real-time perimeter coverage comparison against single-UAV baseline; (d) inter-UAV and fire-core safety clearance verification.*

*(Additional self-created 300 DPI verification figures and 2.5D/3D presentation animations—`figure_s1_monte_carlo_ablation.png`, `figure_s2_cascaded_pid_control.png`, `figure_s3_ray_dem_minsnap.png`, `figure_s4_3d_hillside_swarm.png`, `swarm_demo.mp4`, and `swarm_3d_demo.mp4`—are included in `section3_system_design/outputs/` for appendix and oral presentation use.)*

---

## References (APA 6th — Section 3 Citations for Master Reference List)

- Mellinger, D., & Kumar, V. (2011). Minimum snap trajectory generation and control for quadrotors. In *2011 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 2520–2525). IEEE. https://doi.org/10.1109/ICRA.2011.5980409
- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels* (Research Paper INT-115). Ogden, UT: U.S. Department of Agriculture, Forest Service, Intermountain Forest and Range Experiment Station.
- Tanner, H. G., Jadbabaie, A., & Pappas, G. J. (2003). Stable flocking of mobile agents, Part I: Fixed topology. In *42nd IEEE International Conference on Decision and Control (CDC)* (Vol. 2, pp. 2010–2015). IEEE. https://doi.org/10.1109/CDC.2003.1272910
- Zhou, X., Zhu, J., Zhou, H., Xu, C., & Gao, F. (2021). EGO-Swarm: A fully autonomous and decentralized quadrotor swarm system in cluttered environments. In *2021 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 4101–4107). IEEE. https://doi.org/10.1109/ICRA.2021.9561902
