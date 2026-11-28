# 3. System Design and Methodology

*(Note for team merge: Figures `3.1`–`3.10` and Tables `3.1`–`3.2` are 100% self-created and excluded from the 3,000-word limit; renumber sequentially during final assembly.)*

## 3.1 Overall Decentralized Autonomous Swarm Architecture

Aligned with the studied autonomous unmanned system framework, our solution integrates four homogeneous multi-rotor UAVs, an Ad-hoc Mesh network, and a GIS-enabled Ground Control Station (GCS) into a closed-loop decentralized swarm (**Figure 3.1**). Each UAV autonomously executes onboard perception, state estimation, trajectory optimization, and flight control while asynchronously exchanging compact state vectors, B-spline trajectories, and georeferenced fire alerts with peers. Eliminating central real-time command removes single-point failure: if one UAV loses cellular signal behind a steep ridge or returns for battery replacement, the remaining aircraft autonomously rebalance coverage without interrupting fire monitoring.

![Figure 3.1: Decentralized Multi-UAV Swarm Architecture Mapped to the Autonomous Unmanned System Framework](outputs/figure2_system_architecture.png)
*Figure 3.1. Self-created decentralized multi-UAV swarm system architecture mapped directly to the studied autonomous unmanned system framework.*

## 3.2 Hardware Platform, SimReady 3D Model, and Mountain Communication

Each UAV uses a 650 mm woven carbon-fiber X4 airframe with an exact **4.50 kg** maximum takeoff weight (MTOW)—**1.52 kg** carbon airframe and T-skid landing gear; **2.27 kg** four-motor propulsion, 40A ESCs, rotors, and 6S LiPo battery; **0.61 kg** flight/edge compute, navigation, and communication suite; and **0.10 kg** active two-axis gimbal—satisfying Hong Kong CAD Category A2 limits (250 g–7 kg). As itemized in **Table 3.1** and mirrored module-by-module in our audited SimReady Filament PBR MuJoCo 3D hardware blueprint (**Figure 3.2**) and six-stage exploded assembly teardown (**Figure 3.3**; 42 watertight CAD `.obj` meshes, 14 four-channel PBR texture maps, and 37 color-coded multi-part `group="3"` collision primitives), a vibration-damped **Pixhawk/PX4 Cube** handles deterministic flight control while a finned **NVIDIA Jetson Orin Nano** runs edge AI and planning. Four arm-mounted **40A ESCs** drive vented brushless motors at exact X4 sites `(±0.23 m, ±0.23 m)`, powered by a fireproof **6S 16,000 mAh LiPo** pack (~40 min endurance). An articulated **two-axis stabilized gimbal** carries an electro-optical (EO) zoom camera for faint early smoke and a long-wave infrared (LWIR) thermal imager for canopy penetration. Because 4G/5G drops in steep country-park valleys (e.g., Pat Sin Leng, Tai Mo Shan), a rear **Ad-hoc Mesh radio** (dual MIMO, 300 m range) relays multi-hop alerts, while an **ADS-B In receiver** (1090 MHz) enables automated airspace yielding to Government Flying Service (GFS) helicopters.

**Table 3.1. Unified Hardware Specifications and 1-to-1 SimReady MuJoCo Model Mapping of Each UAV Unit**

| Subsystem | Specification / Selected Component | 1-to-1 SimReady MuJoCo Representation & Role |
| :--- | :--- | :--- |
| **Airframe & Gear** | 650 mm woven carbon X4; **4.50 kg** MTOW (**1.52 kg** frame/skids) | Chamfered plates, 8 CNC standoffs, PDB, folding clamps, carbon T-skids; fits HK CAD Cat A2 |
| **Propulsion & Power** | 4× BLDC + 40A ESCs + NACA props; 6S 16 Ah LiPo (**2.27 kg**) | 4 individual motor-site actuators (`0–24 N` + yaw torque); **~40 min**, **8 m/s** at **70 m** AGL |
| **Flight & Edge Compute** | Pixhawk / PX4 Cube (damped) + NVIDIA Jetson Orin Nano | Decoupled damped PX4 (200 Hz control) & 11-fin fan-cooled Jetson (640px edge AI/planning) |
| **Perception Payload** | Active 2-axis EO zoom + LWIR gimbal (**0.10 kg**, ~58 m FOV) | Articulated `roll`/`pitch` servo joints countering UAV tilt; EO smoke + thermal ΔT check |
| **Navigation Sensors** | RTK-GNSS mast + 9-DOF IMU + barometer + Laser Altimeter | Native `<accelerometer>`, `<gyro>`, `<magnetometer>`, `<framepos>`, `<rangefinder>` |
| **Comms & Safety** | Ad-hoc Mesh (dual MIMO, 300 m) + 4G/5G paddle + ADS-B In | Distinct rear/side antenna assemblies; multi-hop valley relay & GFS helicopter deconfliction |

![Figure 3.2: 1-to-1 SimReady Filament PBR Hardware Blueprint of the 4.5 kg / 650 mm Carbon X4 Hill-Fire UAV](mujoco_sim/outputs/mujoco_uav_annotated_blueprint.png)
*Figure 3.2. Self-created Filament PBR (`mjrf`) 1-to-1 MuJoCo hardware blueprint of the audited SimReady 4.50 kg / 650 mm carbon X4 UAV, illustrating exact module-by-module correspondence with Table 3.1 across front-3/4 and rear-3/4 studio views.*

![Figure 3.3: Staged 3D Exploded Subsystem Teardown of the HK Hill-Fire UAV in Filament PBR](mujoco_sim/outputs/mujoco_uav_exploded_poster.png)
*Figure 3.3. Self-created six-batch 3D exploded subsystem teardown rendered in MuJoCo Filament PBR (`mjrf`), sequentially exposing all 42 watertight CAD components across Table 3.1's six hardware groups. Standalone hardware modeling videos (`mujoco_uav_exploded_breakdown.mp4`, 27.6 s; `mujoco_uav_pbr_turntable.mp4`, 10.0 s) are packaged separately from the operational mission demonstrations for oral presentation.*

## 3.3 Positioning, State Estimation, and Ray–DEM Fire Geolocation

Each UAV estimates 3D pose $(\mathbf{p}, \mathbf{R})$ and velocity $\mathbf{v}$ via an Extended Kalman Filter (EKF) fusing RTK-GNSS, 9-DOF IMU, and downward laser altimeter readings (verified in MuJoCo `<rangefinder>` at **0.040 m** mean error under gust tilt). To avoid flat-ground projection errors on steep Hong Kong slopes, each confirmed smoke/flame centroid $(u, v)$ is back-projected using camera intrinsics $\mathbf{K}$ and EKF pose to intersect the Hong Kong Lands Department Digital Elevation Model (DEM). Across 200 simulated hillside views (**Figure 3.5a–b**), Ray–DEM intersection reduced mean geolocation error from **20.81 m** to **0.79 m** (**-96.2%**) before multi-UAV fusion at the GIS map.

## 3.4 Dynamic Modelling and Cascaded Flight Control

Each quadrotor follows 6-DOF rigid-body dynamics actuated by four individual rotor thrusts ($0\text{–}24\text{ N}$) and reaction yaw torques via X4 mixing. PX4 executes a two-stage cascaded PID controller (**Figure 3.4a**)—outer position/velocity loop feeding inner attitude/rate stabilization—while active two-axis gimbal servos cancel airframe tilt to keep optics horizon-locked. An Extended State Observer (ESO) provides wind-gust feedforward alongside ±15° tilt clamping, anti-windup, and thrust saturation limits. Under a **10 m/s** ridge crosswind (**Figure 3.4b–d**), PID+ESO cut peak hover drift by **73.3%** (**0.25 m** vs. **0.93 m**; steady error **0.096 m**), keeping tilt within **14.86°** and motor load at **49.5%**.

![Figure 3.4: Two-Stage Cascaded PID + ESO Architecture and 10 m/s Gust Rejection](outputs/figure_s2_cascaded_pid_control.png)
*Figure 3.4. Self-created two-stage cascaded PID + ESO control block diagram (a) and nonlinear 6-DOF 10 m/s ridge-gust rejection benchmark comparing standard PID against proposed PID+ESO (b–d).*

## 3.5 Two-Stage Swarm Motion Planning and Collision Avoidance

### 3.5.1 Stage 1: Risk-Weighted Voronoi Coverage Patrol

Using Hong Kong Observatory wind forecasts, dryness indices, and historical hotspots, the GCS generates a prior fire-risk map $P(x, y)$. Risk-weighted Voronoi partitioning assigns non-overlapping cells to the four UAVs, each following a 7th-order $C^4$-continuous minimum-snap polynomial trajectory (Mellinger & Kumar, 2011) that cuts peak acceleration by **49.8%** and RMS jerk by **78.8%** over piecewise-linear turns (**Figure 3.5c**).

![Figure 3.5: Ray-DEM Mountain Geolocation and Minimum-Snap Patrol Validation](outputs/figure_s3_ray_dem_minsnap.png)
*Figure 3.5. Self-created validation of Ray–DEM hillside geolocation across 200 viewpoints (a–b) and 7th-order $C^4$ minimum-snap patrol smoothness against piecewise-linear cornering (c).*

### 3.5.2 Stage 2: APF and EGO-Swarm Perimeter Tracking with Reciprocal Avoidance

Upon three-frame ignition confirmation and a Mesh `FIRE_ALERT`, the swarm orbits a standoff ring ($d_{\text{obs}} = 26\text{ m}$) outside the expanding flame edge by combining Tanner's Artificial Potential Field (APF) (Tanner et al., 2003) with EGO-Swarm decentralized B-spline refinement (Zhou et al., 2021). Three forces govern each aircraft: (1) cyclic azimuth attraction ($\Delta\phi = 2\pi / N_{\text{active}}$) preventing crossing paths; (2) inter-agent repulsion enforcing $d_{ij} \ge 25\text{ m}$; and (3) a thermal-core barrier keeping $d_{\text{fire}} \ge 15\text{ m}$ outside flames. Local trajectories minimize $\min_{\mathbf{Q}} \{\omega_s J_s + \omega_d J_d + \omega_c J_c + \omega_w J_w\}$ (smoothness, feasibility, fire clearance, reciprocal avoidance) via peer trajectory sharing.

## 3.6 Distributed Task Planning and Battery-Swap Relay

An onboard Behavior Tree coordinates five states: *Risk-Map Patrol*, *3-Frame Verification*, *Perimeter Tracking*, *Battery-Swap Relay*, and *Helicopter Yield*. To monitor multi-hour fires beyond the 40 min flight limit, any UAV reaching 30% State of Charge (SoC) broadcasts `LEAVING` and follows a fire-avoiding tangent Return-to-Home (RTH) detour to the valley swap pad, while the three remaining aircraft rebalance from 90° to 120° spacing until the recharged node rejoins.

## 3.7 Multi-Level Simulation and End-to-End Section 4 Integration

Five complementary verification layers validated the complete system (**Table 3.2**):

1. **2.5D/3D Hillside Benchmark (`swarm_sim.py`, `swarm_3d_sim.py`, Figure 3.6)**: Over a 500 m × 500 m Hong Kong DEM with a monsoon-driven elliptical fire spread model (Rothermel, 1972), the 4-UAV swarm detected ignition in **13.0 s** vs. **148.0 s** for a single UAV (**-91.2%**) and sustained **96.0%** coverage (**99.9%** during `UAV-2`'s **87.0–172.0 s** relay) vs. **31.5%** post-detection baseline, with **zero collisions** (min **34.4 m**) and **zero fire breaches** (min **20.6 m**).
2. **30-Trial Monte Carlo & Safety Ablation (`monte_carlo_eval.py`)**: Across 30 randomized ignitions and wind headings ($N \in \{1, 2, 4, 6\}$), **4 UAVs** proved cost-optimal (**15.9 ± 15.1 s** detection, **-85.6%**; **99.9%** coverage), while disabling the APF/reciprocal safety barrier increased breach rate from **0.0%** to **36.7%**.
3. **SimReady MuJoCo 6-DOF Rigid-Body Physics (`mujoco_sim/`, Todorov et al., 2012, Figure 3.7)**: The standalone SimReady UAV asset passed all 7 static/PBR/mesh hygiene checks (**0 warnings**, **0** collider ray gaps, **-0.008 mm** resting hover) and 10 physical drop, articulation, and thin-slab impact scenarios. At 200 Hz RK4 with four individual motor actuators and active gimbals, single-UAV tests verified S-curve avoidance (**0.322 m** RMSE) and 10 m/s gust rejection (**0.193 m** drift, **14.89°** peak tilt), while the 4-UAV 3D `<hfield>` swarm confirmed collision-free tracking and RTH self-healing (**42.5 m** eq. min separation; **0 collisions**).
4. **Section 4 ↔ Section 3 Closed-Loop Integration & Live FPV Mission (`integration/`, Figures 3.8–3.9)**: Directly binding Section 4's `ConfirmationGate`, `wind_forecast.project_perimeter`, and upgraded 640×640 YOLOv8n ONNX detector (`v8n_aerial_aug.onnx`, **48.5 FPS**, **24.4 ms** p95 CPU latency on 720p EO input) to Section 3's Ray–DEM localizer and APF planner eliminated **100%** of false swarm dispatches across three Hong Kong confusers (**0/3** vs. **3/3** RGB-only), geolocated confirmed ignition to **0.39 m** in HK WGS-84 GeoJSON, and boosted expanded-fire 15 s downwind-front coverage by **+5.2 pp** (**89.7%** vs. **84.6%**; **97.7%** overall; **6/6** automated contract tests passing). Running `v8n_aerial_aug.onnx` live on `UAV-3`'s stabilized MuJoCo EO/LWIR gimbal feed (**Figure 3.9**) further demonstrated **0** false alarms during ridge patrol, autonomous confirmation and intercept (**87.8%** post-confirm live detection rate; **50.7 FPS** / **19.7 ms** in the multi-camera director cut), and collision-free 4-UAV APF tracking + `UAV-2` RTH relay (**44.7 m** min separation; **0 collisions**).
5. **True 1:1 Clear Water Bay Country Park End-to-End Mission (`build_cwb_scene.py`, `render_cwb_keynote_cinema.py`, Figure 3.10)**: Deploying the audited 6-DOF UAVs over a real **1.66 km × 1.66 km** Hong Kong Clear Water Bay DEM populated with **1,148** subtropical trees, a rooftop Fire Station GCS, and two **8.6 m** HK FSD fire engines verified the full rooftop-launch-to-suppression chain in a standalone **65.0 s** mission film (separated from the hardware modeling videos, with distance-adaptive 3D overview quadrotors and continuous 3D overview-to-FPV gimbal transitions). Live `v8n_aerial_aug.onnx` (**29.1 ms** mean / **34.4 FPS**) confirmed ignition at **9.3 s** (**1.15 m** Ray–DEM WGS-84 error), completed bidirectional RF alert/ACK transmission and two-hop `UAV-3` (+74 m AGL) Ad-hoc Mesh relay to the Fire Station GCS mast for FSD dispatch, and maintained **44.6 m** minimum inter-UAV separation with **0 collisions**.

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
| **SimReady MuJoCo 6-DOF Physics (`mujoco_sim/`)** | 7+10 audit + `<hfield>` | **PASS; 0.193 m; 0 coll.** | S-curve **0.322 m**; sep **42.5 m** eq.; LiDAR **0.04 m** |
| **Section 4 ↔ 3 Closed-Loop (`integration/`)** | 3/3 RGB false; 84.6% front | **0/3 false; 89.7% front** | **+5.2 pp** downwind; **0.39 m** alert; **48.5 FPS** (640px) |
| **Live 640px EO/LWIR FPV + Hybrid Swarm** | Patrol → Detect → Relay | **0 false; 44.7 m; 0 coll.** | **50.7 FPS** (`19.7 ms`); **87.8%** live lock; **6/6** tests |
| **1:1 Clear Water Bay Full Mission (`mujoco_sim/`)** | 1.66 km DEM · 1,148 trees | **9.3 s lock; 1.15 m; 0 coll.** | **34.4 FPS** (`29.1 ms`); **44.6 m** sep; **2-hop** relay |

![Figure 3.6: Multi-UAV Cooperative Hill-Fire Detection & Perimeter Tracking Simulation](outputs/figure4_swarm_simulation.png)
*Figure 3.6. Self-created 2.5D multi-UAV cooperative simulation results: (a) Stage 1→2 Voronoi patrol and fire summon; (b) Stage 3 tangent RTH detour of UAV-2 and 3-UAV self-healing; (c) real-time perimeter coverage comparison; (d) inter-UAV and fire-core safety clearance verification.*

![Figure 3.7: MuJoCo Full 6-DOF Physics Simulation Over 3D Hong Kong Hillside](mujoco_sim/outputs/mujoco_swarm_showcase.png)
*Figure 3.7. Self-created MuJoCo 6-DOF full-physics 3D renders: (a) Filament PBR SimReady 4.50 kg UAV model; (b) Stage 1→2 hillside patrol and volumetric fire summon; (c) Stage 2 4-UAV APF perimeter ring with stabilized EO/LWIR gimbals; (d) Stage 3 UAV-2 tangent RTH descent and 3-UAV self-healing.*

![Figure 3.8: Section 4 AI Perception and Wind Forecast Coupled with Section 3 Ray-DEM and APF Swarm](integration/outputs/figure_s5_end_to_end_integration.png)
*Figure 3.8. Self-created Section 4 ↔ Section 3 end-to-end closed-loop verification: (a) adversarial HK confuser rejection and Ray–DEM alert localization; (b) Section 4 `ConfirmationGate` thermal ΔT and 2-hit persistence filtering; (c) Section 4 15 s wind-spread projection steering Section 3 downwind-prioritized APF formation; (d) closed-loop downwind coverage gain and live 640×640 `v8n_aerial_aug.onnx` edge latency scorecard.*

![Figure 3.9: Live Closed-Loop Multi-Camera Director's Cut Coupling 4-UAV MuJoCo Swarm with UAV-3 EO/LWIR FPV](integration/outputs/hybrid_director_storyboard.png)
*Figure 3.9. Self-created 6-frame storyboard from the 22.9 s multi-camera hillside demonstration (`hybrid_swarm_fpv_demo.mp4`), showing transition from 4-UAV patrol (1–2) into UAV-3's live EO/LWIR gimbal executing 640×640 `v8n_aerial_aug.onnx` + thermal confirmation and fire intercept (3, 5), followed by 4-UAV APF tracking and UAV-2 RTH self-healing with live FPV picture-in-picture (4, 6).*

![Figure 3.10: Standalone 1:1 Clear Water Bay Country Park End-to-End Mission Demonstration Storyboard](mujoco_sim/outputs/cwb_mission_demo_storyboard.png)
*Figure 3.10. Self-created 12-beat storyboard from the standalone 65.0 s true-1:1 Clear Water Bay Country Park mission demonstration (`ROSE5770_ClearWaterBay_Mission_Demo.mp4`, cleanly separated from the hardware modeling videos with no intro sequence), illustrating Fire Station rooftop launch (1–2), 3D canopy patrol and live 640×640 `v8n_aerial_aug.onnx` + thermal fire lock at 1.15 m Ray–DEM error (3–4), bidirectional RF alert/ACK handshake to the GCS mast (5), two-stage wind- and DEM-informed 3D corridor planning (6–7), synchronized 3-UAV rooftop takeoff and 4-UAV Ad-Hoc Mesh tracking with modeled 3D overview quadrotors (8–10), two-hop `UAV-3` (+74 m) relay dispatching two 1:1 HK FSD fire engines (11), and targeted suppression to 0% flames (12). Companion Monte Carlo (`figure_s1_monte_carlo_ablation.png`), 6-view SimReady audit (`mujoco_uav_6view_inspection.png`), and seven HD MP4 presentation videos are archived in the repository.*

---

## References (APA 6th — Section 3 Citations for Master Reference List)

- Mellinger, D., & Kumar, V. (2011). Minimum snap trajectory generation and control for quadrotors. In *2011 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 2520–2525). IEEE. https://doi.org/10.1109/ICRA.2011.5980409
- Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland fuels* (Research Paper INT-115). Ogden, UT: U.S. Department of Agriculture, Forest Service, Intermountain Forest and Range Experiment Station.
- Tanner, H. G., Jadbabaie, A., & Pappas, G. J. (2003). Stable flocking of mobile agents, Part I: Fixed topology. In *42nd IEEE International Conference on Decision and Control (CDC)* (Vol. 2, pp. 2010–2015). IEEE. https://doi.org/10.1109/CDC.2003.1272910
- Todorov, E., Erez, T., & Tassa, Y. (2012). MuJoCo: A physics engine for model-based control. In *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)* (pp. 5026–5033). IEEE. https://doi.org/10.1109/IROS.2012.6386109
- Zhou, X., Zhu, J., Zhou, H., Xu, C., & Gao, F. (2021). EGO-Swarm: A fully autonomous and decentralized quadrotor swarm system in cluttered environments. In *2021 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 4101–4107). IEEE. https://doi.org/10.1109/ICRA.2021.9561902
