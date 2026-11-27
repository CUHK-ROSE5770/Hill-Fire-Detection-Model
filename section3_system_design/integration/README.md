# Section 3 ↔ Section 4 End-to-End Integration Bridge

This module implements and verifies the complete closed-loop data interface connecting **Section 4** ([`Hill-Fire-Detection-Sim/section4_ai`](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim)) with **Section 3** (`Hill-Fire-Detection-Model/section3_system_design`).

## Live End-to-End Dataflow

```text
Section 3 MuJoCo / 6-DOF UAV Camera + Aligned LWIR + EKF/Gimbal Telemetry
  │
  ▼  1. Edge Inference (`OnnxFireDetector` running Section 4 `v8n_base.onnx`, [1,3,256,256])
  │     + Aligned LWIR Thermal Contrast (`compute_thermal_delta`: P90 ROI − ring median)
  ▼  2. Section 4 `ConfirmationGate(frames=3, association_iou=0.30, min_thermal_delta_c=5.0, thermal_hits=2)`
  │     • Cold valley fog (ΔT = 0.8 °C)          -> REJECTED (`CONTINUE_PATROL`)
  │     • Sunglint + 1-frame 13 °C spike         -> REJECTED (`CONTINUE_PATROL`, needs ≥2 warm hits)
  │     • Canopy-occluded smoke (ΔT = None)      -> `rgb_candidate` -> `DISPATCH_VERIFY_UAV` (drift cue only)
  │     • Real ignition (3 frames + ≥2 ΔT ≥ 5°C) -> `confirmed` + `new_alert=True` -> `SUMMON_SWARM`
  ▼  3. Section 3 Ray–DEM Geolocation (`ray_dem_intersect` + `CameraIntrinsics` + `FlightTelemetry`)
  │     -> Exports exact Section 4 `infer.py` JSONL + Hong Kong WGS-84 RFC 7946 GeoJSON
  ▼  4. Section 4 `wind_forecast.project_perimeter(points, wind_xy_mps, seconds=15.0)`
  │     -> Extracts 15 s downwind spread forecast & `priority_indices`
  ▼  5. Section 3 Wind-Prioritized Tanner APF + Reciprocal Safety Filter + UAV-2 RTH Self-Healing
```

## Dynamic Cross-Repo Binding

`contracts.py` automatically detects and imports `perception.py` (`ConfirmationGate`, `Detection`, `Observation`, `iou`), `wind_forecast.py` (`project_perimeter`), and `models/v8n_base.onnx` directly from a sibling checkout at `../Hill-Fire-Detection-Sim/section4_ai`. When run standalone without the sibling repository, `contracts.py` falls back to a contract-identical shim matching `Hill-Fire-Detection-Sim@e8b4289`.

## Quick Start

```bash
cd section3_system_design/integration
# Run full end-to-end closed-loop benchmark + live v8n_base.onnx CPU test + Figure S5
../mujoco_sim/.venv/bin/python end_to_end_pipeline.py

# Run all 6 automated contract, geolocation, closed-loop, and live ONNX tests
../mujoco_sim/.venv/bin/python -m unittest test_integration.py -v

# Render 720p 30 FPS closed-loop First-Person View (FPV) gimbal mission video + storyboard
../mujoco_sim/.venv/bin/python render_fpv_mission.py

# Render 23s 720p 30 FPS unified multi-camera Director's Cut (4-UAV Overview <-> Live UAV-3 FPV + PiP)
../mujoco_sim/.venv/bin/python render_hybrid_director_cut.py
```

## Verified End-to-End Metrics (`outputs/integration_metrics.json`)

| Metric | Baseline / Ablation | Integrated Section 4 ↔ Section 3 | Verified Result |
| :--- | :---: | :---: | :---: |
| **Adversarial Confuser False Swarm Summons** (Fog, 1-Hit Spike, Smoke-Only) | **3 / 3** (RGB-only) | **0 / 3** (`ConfirmationGate` + LWIR) | **100%** false-summon elimination; 1 safe verify cue |
| **Real Ignition Confirmation & Ray–DEM Localization** | Flat-ground projection | Section 4 `new_alert` → Ray–DEM → WGS-84 | **13.0 s** confirm; **0.39 m** error (`22.4150°N, 114.1272°E`) |
| **15 s Downwind Priority Front Coverage (`t ≥ 120 s`)** | 84.6% (Uniform APF) | **89.7%** (Section 4 Wind Forecast → APF) | **+5.2 pp** downwind gain; **97.7%** steady perimeter cov |
| **Swarm Safety & Self-Healing Relay** | — | Reciprocal barrier + UAV-2 RTH relay | **0** collisions (min **56.8 m**); **0** fire breaches (min **20.2 m**) |
| **Live Section 4 `v8n_base.onnx` Inference (`onnxruntime` CPU)** | Target: `> 35 FPS`, `< 30 ms` | Batch-1 `[1,3,256,256]` on MuJoCo frame | **50.8 FPS** (`19.7 ms` mean, `21.6 ms` p95) |
| **Contract Serialization & Automated Tests** | `infer.py` JSONL + GeoJSON | 53 JSONL frames + 2 WGS-84 GeoJSON alerts | **6 / 6** unit & integration tests passing |

## Generated Artifacts (`outputs/`)

- `figure_s5_end_to_end_integration.png` — 300 DPI 2×2 publication figure showing confuser rejection, `ConfirmationGate` thermal ΔT timeline, 15 s wind projection → APF downwind focus, and closed-loop scorecard.
- `integration_metrics.json` — Machine-readable verified metrics from the full run.
- `fire_alert.geojson` — Standard RFC 7946 GeoJSON (Hong Kong Tai Mo Shan WGS-84) ready for GIS / GCS map ingestion.
- `section4_observations_replay.jsonl` — Exact Section 4 `infer.py` JSONL observation stream round-trip.
- `fpv_end_to_end_demo.mp4` — 1280×720 @ 30 FPS closed-loop FPV EO/LWIR gimbal video driven live by Section 4 `v8n_aug.onnx` (mean 5.36 ms / 186.7 FPS, 91.7% post-confirm live detection rate), Ironbow LWIR PiP, `ConfirmationGate`, Section 3 Ray–DEM HK WGS-84 lock, autonomous fire intercept & wind-prioritized orbit.
- `fpv_storyboard_keyframes.png` & `fpv_mission_log.json` — 4-stage keyframe storyboard sheet and verified frame-by-frame telemetry log.
- `hybrid_swarm_fpv_demo.mp4` — **Unified 5-Act Multi-Camera Director's Cut** (1280×720 @ 30 FPS, 22.9 s) seamlessly switching between 4-UAV hillside swarm aerial overview (with live UAV-3 FPV+ONNX PiP) and full-screen UAV-3 EO/LWIR FPV gimbal (`v8n_aug.onnx` 161.2 FPS, 0.45 m Ray–DEM lock, UAV-2 tangent RTH & 3-UAV self-healing, min separation **44.3 m**, **0 collisions**).
- `hybrid_director_storyboard.png` & `hybrid_mission_log.json` — 6-frame director storyboard and verified telemetry log.
