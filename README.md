# Hill Fire Detection Model

This repository is the planned modeling component of the Hill Fire Detection project. Its role is to develop and evaluate models for early hill-fire detection and fire-perimeter tracking.

## Project scope

- Develop the model and its training, inference, and evaluation workflows.
- Define the model input format and how predictions are represented.
- Use observations and reference outputs from the companion [Hill Fire Detection Sim](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim) repository when the shared data interface is available.

## Repository status

- **Group Presentation Deck (`presentation/`)**: Finalized CUHK-styled oral presentation ([`ROSE5770_Hill_Fire_Swarm_Presentation.pptx`](presentation/ROSE5770_Hill_Fire_Swarm_Presentation.pptx)) and CUHK template ([`CUHK_PPT_Template.pptx`](presentation/CUHK_PPT_Template.pptx)) covering all five sections, contribution table, and APA 6th references. See [`presentation/README.md`](presentation/README.md).
- **Complete Report Archive (`reports/`)**: Archived manuscripts for Sections 1, 2 & 5 ([`Section1_2_5_Problem_Literature_Safety.docx`](reports/Section1_2_5_Problem_Literature_Safety.docx)) and Section 4 ([`Section4_AI_Integration.pdf`](reports/Section4_AI_Integration.pdf), [`.docx`](reports/Section4_AI_Integration.docx), [`.md`](reports/Section4_AI_Integration.md)), complementing Section 3 in `section3_system_design/`. See [`reports/README.md`](reports/README.md).
- **Section 3 System Design, SimReady MuJoCo 6-DOF Physics & 1:1 Clear Water Bay Verification (`section3_system_design/`)**: Implemented and verified. Includes the decentralized 4-UAV hill-fire simulator (`swarm_sim.py`, `swarm_3d_sim.py`), 30-trial Monte Carlo & safety ablation (`monte_carlo_eval.py`), 6-DOF PID+ESO gust rejection (`quadrotor_pid_sim.py`), Ray–DEM & Min-Snap validation (`ray_dem_and_minsnap_eval.py`), audited SimReady Filament PBR 4.50 kg UAV MuJoCo 6-DOF physics suite (`mujoco_sim/`, separated standalone hardware modeling videos `mujoco_uav_exploded_breakdown.mp4` + `mujoco_uav_pbr_turntable.mp4` and standalone 1:1 Clear Water Bay Country Park mission demo `ROSE5770_ClearWaterBay_Mission_Demo.mp4`), and complete Section 3 report manuscripts (`.md` + `.docx`, Figures 3.1–3.10). See [`section3_system_design/README.md`](section3_system_design/README.md).
- **Section 3 ↔ Section 4 End-to-End Integration (`section3_system_design/integration/`)**: Implemented and verified against companion [`Hill-Fire-Detection-Sim/section4_ai`](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim). Dynamically binds Section 4's `ConfirmationGate`, `wind_forecast.project_perimeter`, and upgraded 640×640 `v8n_aerial_aug.onnx` checkpoint (48.5 FPS CPU on 720p EO; 34.4 FPS live in 1:1 Clear Water Bay) to Section 3's Ray–DEM localizer, HK WGS-84 GeoJSON exporter, and wind-prioritized APF swarm (0/3 false swarm summons, +5.2 pp downwind-front coverage, 6/6 automated tests passing). See [`section3_system_design/integration/README.md`](section3_system_design/integration/README.md).

## Contributing

Open a pull request using the [PR template](.github/pull_request_template.md). Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) for commit messages and PR titles in the form `type(scope): description`. The scope is optional.

```text
docs: describe model inputs and outputs
feat(model): add an evaluation entry point
fix(model): align prediction and reference timestamps
```

Record the checks you ran and their results. For data or model-interface changes, document the input and output changes and link any corresponding simulation change.

## License

[Apache License 2.0](LICENSE).
