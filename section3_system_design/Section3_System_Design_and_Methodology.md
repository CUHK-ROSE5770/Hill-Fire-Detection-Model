# 3. System Design and Methodology

*(Note for team merge: Figures `3.1`–`3.7` and Tables `3.1`–`3.2` are self-created and excluded from the 3,000-word limit; renumber sequentially during final assembly.)*

## 3.1 Overall Decentralized Autonomous Swarm Architecture

Aligned with the studied autonomous unmanned system framework, our solution integrates four homogeneous multi-rotor UAVs, an Ad-hoc Mesh network, and a GIS-enabled Ground Control Station (GCS) into a closed-loop decentralized swarm (**Figure 3.1**). Each UAV autonomously executes onboard perception, state estimation, trajectory optimization, and flight control while asynchronously exchanging compact state vectors, B-spline trajectories, and fire alerts with peers. Eliminating central real-time command removes single-point failure: if one UAV loses cellular signal behind a ridge or returns for battery replacement, the remaining aircraft autonomously rebalance coverage without interrupting fire monitoring.

![Figure 3.1: Decentralized Multi-UAV Swarm Architecture Mapped to the Autonomous Unmanned System Framework](outputs/figure2_system_architecture.png)
*Figure 3.1. Self-created decentralized multi-UAV swarm system architecture mapped directly to the studied autonomous unmanned system framework.*

## 3.2 Hardware Platform, 1-to-1 3D Model, and Mountain Communication

Each UAV uses a 650 mm woven carbon-fiber X4 airframe with an exact **4.50 kg** maximum takeoff weight (MTOW)—**4.38 kg** structure, avionics, propulsion, and battery; **0.10 kg** active two-axis gimbal; and **0.02 kg** rotors—satisfying Hong Kong CAD Category A2 limits (250 g–7 kg). As itemized in **Table 3.1** and mirrored module-by-module in our audited SimReady Filament PBR MuJoCo 3D hardware blueprint (**Figure 3.2**, 42 watertight CAD `.obj` meshes, 4-channel PBR maps, and 37 multi-part `group="3"` colliders), a vibration-damped **Pixhawk/PX4 Cube** handles deterministic control while a finned **NVIDIA Jetson Orin Nano** runs edge AI and planning. Four arm-mounted **40A ESCs** drive brushless motors at exact X4 sites `(±0.23 m, ±0.23 m)`, powered by a fireproof **6S 16,000 mAh LiPo** pack (~40 min endurance). An articulated **two-axis stabilized gimbal** carries an electro-optical (EO) zoom camera for faint early smoke and a long-wave infrared (LWIR) thermal imager for canopy penetration. Because 4G/5G drops in steep country-park valleys (e.g., Pat Sin Leng, Tai Mo Shan), a rear **Ad-hoc Mesh radio** (dual MIMO, 300 m range) relays multi-hop alerts, while an **ADS-B In receiver** (1090 MHz) enables automated airspace yielding to Government Flying Service (GFS) helicopters.

**Table 3.1. Unified Hardware Specifications and 1-to-1 MuJoCo Model Mapping of Each UAV Unit**

| Subsystem | Specification / Selected Component | 1-to-1 MuJoCo Representation & Role |
| :--- | :--- | :--- |
| **Airframe & MTOW** | 650 mm woven carbon-fiber X4; **4.50 kg** MTOW | Octagonal plates, 8 CNC standoffs, folding clamps, carbon T-skids; fits HK CAD Cat A2 |
| **Propulsion & Power** | 4× BLDC + arm-mounted 40A ESCs; fireproof 6S 16 Ah LiPo + PDB | 4 individual motor-site actuators (`0–24 N` + yaw torque); **~40 min**, **8 m/s** at **70 m** AGL |
| **Flight & Edge Compute** | Pixhawk / PX4 Cube (damped) + NVIDIA Jetson Orin Nano | Distinct damped PX4 cube & finned Jetson deck separating control from AI/planning |
| **Perception Payload** | Active 2-axis EO zoom + LWIR thermal gimbal (~58 m FOV radius) | Articulated `roll`/`pitch` servo joints countering UAV tilt; EO smoke + thermal ΔT check |
| **Navigation Sensors** | RTK-GNSS mast + 9-DOF IMU + barometer + Laser Altimeter | Native `<accelerometer>`, `<gyro>`, `<magnetometer>`, `<framepos>`, `<rangefinder>` |
| **Comms & Safety** | Ad-hoc Mesh (dual MIMO, 300 m) + 4G/5G paddle + ADS-B In | Distinct rear/side antenna assemblies; valley relay & GFS helicopter deconfliction |

![Figure 3.2: 1-to-1 SimReady Filament PBR Hardware Blueprint of the 4.5 kg / 650 mm Carbon X4 Hill-Fire UAV](mujoco_sim/outputs/mujoco_uav_annotated_blueprint.png)
*Figure 3.2. Self-created Filament PBR (`mjrf`) 1-to-1 MuJoCo hardware blueprint of the audited SimReady 4.50 kg / 650 mm carbon X4 UAV, showing exact module-by-module correspondence with Table 3.1 across front-3/4 and rear-3/4 studio views.*

## 3.3 Positioning, State Estimation, and Ray–DEM Fire Geolocation

Each UAV estimates 3D pose $(\mathbf{p}, \mathbf{R})$ and velocity $\mathbf{v}$ via an Extended Kalman Filter (EKF) fusing RTK-GNSS, 9-DOF IMU, and downward laser altimeter readings (verified in MuJoCo `<rangefinder>` at **0.040 m** mean error under gust tilt). To avoid flat-ground projection errors on steep Hong Kong slopes, each confirmed smoke/flame centroid $(u, v)$ is back-projected using camera intrinsics $\mathbf{K}$ and EKF pose to intersect the Hong Kong Lands Department Digital Elevation Model (DEM). Across 200 simulated hillside views (**Figure 3.4a–b**), Ray–DEM intersection reduced mean geolocation error from **20.81 m** to **0.79 m** (**-96.2%**) before multi-UAV fusion at the GIS map.

## 3.4 Dynamic Modelling and Cascaded Flight Control

Each quadrotor follows 6-DOF rigid-body dynamics actuated by four individual rotor thrusts ($0\text{–}24\text{ N}$) and reaction yaw torques via X4 mixing. PX4 executes a two-stage cascaded PID controller (**Figure 3.3a**)—outer position/velocity loop feeding inner attitude/rate stabilization—while active two-axis gimbal servos cancel airframe tilt to keep optics horizon-locked. An Extended State Observer (ESO) provides wind-gust feedforward alongside ±15° tilt clamping, anti-windup, and thrust saturation limits. Under a **10 m/s** ridge crosswind (**Figure 3.3b–d**), PID+ESO cut peak hover drift by **73.3%** (**0.25 m** vs. **0.93 m**; steady error **0.096 m**), keeping tilt within **14.86°** and motor load at **49.5%**.

![Figure 3.3: Two-Stage Cascaded PID + ESO Architecture and 10 m/s Gust Rejection](outputs/figure_s2_cascaded_pid_control.png)
*Figure 3.3. Self-created two-stage cascaded PID + ESO control block diagram (a) and nonlinear 6-DOF 10 m/s ridge-gust rejection benchmark comparing standard PID against proposed PID+ESO (b–d).*

## 3.5 Two-Stage Swarm Motion Planning and Collision Avoidance

### 3.5.1 Stage 1: Risk-Weighted Voronoi Coverage Patrol

Using Hong Kong Observatory wind forecasts, dryness indices, and historical hotspots, the GCS generates a prior fire-risk map $P(x, y)$. Risk-weighted Voronoi partitioning assigns non-overlapping cells to the four UAVs, each following a 7th-order $C^4$-continuous minimum-snap polynomial trajectory (Mellinger & Kumar, 2011) that cuts peak acceleration by **49.8%** and RMS jerk by **78.8%** over piecewise-linear turns (**Figure 3.4c**).

![Figure 3.4: Ray-DEM Mountain Geolocation and Minimum-Snap Patrol Validation](outputs/figure_s3_ray_dem_minsnap.png)
*Figure 3.4. Self-created validation of Ray–DEM hillside geolocation across 200 viewpoints (a–b) and 7th-order $C^4$ minimum-snap patrol smoothness against piecewise-linear cornering (c).*

### 3.5.2 Stage 2: APF and EGO-Swarm Perimeter Tracking with Reciprocal Avoidance

Upon three-frame ignition confirmation and a Mesh `FIRE_ALERT`, the swarm orbits a standoff ring ($d_{\text{obs}} = 26\text{ m}$) outside the expanding flame edge by combining Tanner's Artificial Potential Field (APF) (Tanner et al., 2003) with EGO-Swarm decentralized B-spline refinement (Zhou et al., 2021). Three forces govern each aircraft: (1) cyclic azimuth attraction ($\Delta\phi = 2\pi / N_{\text{active}}$) preventing crossing paths; (2) inter-agent repulsion enforcing $d_{ij} \ge 25\text{ m}$; and (3) a thermal-core barrier keeping $d_{\text{fire}} \ge 15\text{ m}$ outside flames. Local trajectories minimize $\min_{\mathbf{Q}} \{\omega_s J_s + \omega_d J_d + \omega_c J_c + \omega_w J_w\}$ (smoothness, feasibility, fire clearance, reciprocal avoidance) via peer trajectory sharing.

## 3.6 Distributed Task Planning and Battery-Swap Relay

An onboard Behavior Tree coordinates five states: *Risk-Map Patrol*, *3-Frame Verification*, *Perimeter Tracking*, *Battery-Swap Relay*, and *Helicopter Yield*. To monitor multi-hour fires beyond the 40 min flight limit, any UAV reaching 30% State of Charge (SoC) broadcasts `LEAVING` and follows a fire-avoiding tangent Return-to-Home (RTH) detour to the valley swap pad, while the three remaining aircraft rebalance from 90° to 120° spacing until the recharged node rejoins.

## 3.7 Multi-Level Simulation and End-to-End Section 4 Integration

Four complementary verification layers validated the complete system (**Table 3.2**):

1. **2.5D/3D Hillside Benchmark (`swarm_sim.py`, `swarm_3d_sim.py`, Figure 3.5)**: Over a 500 m × 500 m Hong Kong DEM with a monsoon-driven elliptical fire spread model (Rothermel, 1972), the 4-UAV swarm detected ignition in **13.0 s** vs. **148.0 s** for a single UAV (**-91.2%**) and sustained **96.0%** coverage (**99.9%** during `UAV-2`'s **87.0–172.0 s** relay) vs. **31.5%** post-detection baseline, with **zero collisions** (min **34.4 m**) and **zero fire breaches** (min **20.6 m**).
2. **30-Trial Monte Carlo & Safety Ablation (`monte_carlo_eval.py`)**: Across 30 randomized ignitions and wind headings ($N \in \{1, 2, 4, 6\}$), **4 UAVs** proved cost-optimal (**15.9 ± 15.1 s** detection, **-85.6%**; **99.9%** coverage), while disabling the APF/reciprocal safety barrier increased breach rate from **0.0%** to **36.7%**.
3. **SimReady MuJoCo 6-DOF Rigid-Body Physics (`mujoco_sim/`, Todorov et al., 2012, Figure 3.6)**: The standalone SimReady UAV asset passed all 7 static/PBR/mesh hygiene checks (**0 warnings**, **0** collider ray gaps, **-0.01 mm** resting hover) and 10 physical drop, articulation, and thin-slab impact scenarios. At 200 Hz RK4 with four individual motor actuators and active gimbals, single-UAV tests verified S-curve avoidance (**0.322 m** RMSE) and 10 m/s gust rejection (**0.193 m** drift, **14.89°** peak tilt), while the 4-UAV 3D `<hfield>` swarm confirmed collision-free tracking and RTH self-healing (**42.5 m** eq. min separation; **0 collisions**).
4. **Section 4 ↔ Section 3 Closed-Loop Integration (`integration/`, Figure 3.7)**: Directly binding Section 4's `ConfirmationGate`, `wind_forecast.project_perimeter`, and upgraded 640×640 YOLOv8n ONNX detector (`v8n_aerial_aug.onnx`, **48.5 FPS**, **24.4 ms** p95 CPU latency on 720p EO input) to Section 3's Ray–DEM localizer and APF planner eliminated **100%** of false swarm dispatches across three Hong Kong confusers (**0/3** vs. **3/3** RGB-only), geolocated confirmed ignition to **0.39 m** in HK WGS-84 GeoJSON, and improved expanded-fire 15 s downwind-front coverage by **+5.2 pp** (**89.7%** vs. **84.6%**; **97.7%** overall; **0 collisions**; **6/6** automated contract tests passing).

**Table 3.2. Summary of Multi-Level Quantitative Verification Results (`section3_system_design/`)**

| Verification Module | Baseline / Ablation | Proposed Design | Quantified Improvement |
| :--- | :---: | :---: | :---: |
| **210 s Hillside Benchmark** (`Single` vs `4-UAV Swarm`) | 148.0 s / 31.5% cov | **13.0 s / 96.0% cov** | **-91.2%** latency; **99.9%** 3-UAV relay |
| **30-Trial Monte Carlo Detection** (`N=1` vs `N=4`) | 110.7 ± 39.6 s | **15.9 ± 15.1 s** | **-85.6%** detection latency |
| **30-Trial Monte Carlo Coverage** (`N=1` vs `N=4`) | 31.3 ± 12.5% | **99.9 ± 0.2%** | **+68.6 pp** steady perimeter coverage |
| **Safety Ablation Breach Rate** (`Barrier OFF` vs `ON`) | 36.7% (min 2.7 m) | **0.0% (min 33.2 m)** | **100%** breach elimination |
| **6-DOF PID 10 m/s Gust Rejection** (`Std` vs `PID+ESO`) | 0.93 m peak drift | **0.25 m peak drift** | **-73.3%** drift; **0.096 m** steady error |
| **Ray–DEM Geolocation (200 Views)** (`Flat` vs `Ray–DEM`) | 20.81 m mean err | **0.79 m mean err** | **-96.2%** error (P95 66.2 → 1.66 m) |
| **Minimum-Snap Patrol Smoothness** (`Linear` vs `Min-Snap`) | 1.98 m/s³ RMS jerk | **0.42 m/s³ RMS jerk** | **-78.8%** jerk; **-49.8%** peak accel |
| **MuJoCo 6-DOF Physics (`mujoco_sim/`)** | SimReady 7+10 audit + `<hfield>` | **PASS; 0.193 m; 0 coll.** | S-curve **0.322 m**; sep **42.5 m** eq.; LiDAR **0.04 m** |
| **Section 4 ↔ 3 Integration (`integration/`)** | 3/3 RGB false; 84.6% front | **0/3 false; 89.7% front** | **+5.2 pp** downwind; **0.39 m** alert; **48.5 FPS** (640px) |

![Figure 3.5: Multi-UAV Cooperative Hill-Fire Detection & Perimeter Tracking Simulation](outputs/figure4_swarm_simulation.png)
*Figure 3.5. Self-created 2.5D multi-UAV cooperative simulation results: (a) Stage 1→2 Voronoi patrol and fire summon; (b) Stage 3 tangent RTH detour of UAV-2 and 3-UAV self-healing; (c) real-time perimeter coverage comparison; (d) inter-UAV and fire-core safety clearance verification.*

![Figure 3.6: MuJoCo Full 6-DOF Physics Simulation Over 3D Hong Kong Hillside](mujoco_sim/outputs/mujoco_swarm_showcase.png)
*Figure 3.6. Self-created MuJoCo 6-DOF full-physics 3D renders: (a) 1-to-1 industrial 4.50 kg UAV model; (b) Stage 1→2 hillside patrol and ignition summon; (c) Stage 2 4-UAV APF perimeter ring with stabilized EO/LWIR gimbals and glowing trails; (d) Stage 3 UAV-2 tangent RTH descent and 3-UAV self-healing.*

![Figure 3.7: Section 4 AI Perception and Wind Forecast Coupled with Section 3 Ray-DEM and APF Swarm](integration/outputs/figure_s5_end_to_end_integration.png)
*Figure 3.7. Self-created Section 4 ↔ Section 3 end-to-end closed-loop verification: (a) adversarial HK confuser rejection and Ray–DEM alert localization; (b) Section 4 `ConfirmationGate` thermal ΔT and 2-hit persistence filtering; (c) Section 4 15 s wind-spread projection steering Section 3 downwind-prioritized APF formation; (d) closed-loop downwind coverage gain and live 640×640 `v8n_aerial_aug.onnx` edge latency scorecard. (Companion Filament PBR 360° turntable, 6-view audit sheet, Monte Carlo `figure_s1_monte_carlo_ablation.png`, and HD FPV/hybrid MP4 demos are provided for oral presentation.)*

---

## References (APA 6th — Section 3 Citations for Master Reference List)

- Mellinger, D., & Kumar, V. (2011). Minimum snap trajectory generation and control for quadrotors. In *2011 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 2520–2525). IEEE. https://doi.org/10.1109/ICRA.2011.5980409
- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels* (Research Paper INT-115). Ogden, UT: U.S. Department of Agriculture, Forest Service, Intermountain Forest and Range Experiment Station.
- Tanner, H. G., Jadbabaie, A., & Pappas, G. J. (2003). Stable flocking of mobile agents, Part I: Fixed topology. In *42nd IEEE International Conference on Decision and Control (CDC)* (Vol. 2, pp. 2010–2015). IEEE. https://doi.org/10.1109/CDC.2003.1272910
- Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. In *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)* (pp. 5026–5033). IEEE. https://doi.org/10.1109/IROS.2012.6386109
- Zhou, X., Zhu, J., Zhou, H., Xu, C., & Gao, F. (2021). EGO-Swarm: A fully autonomous and decentralized quadrotor swarm system in cluttered environments. In *2021 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 4101–4107). IEEE. https://doi.org/10.1109/ICRA.2021.9561902
