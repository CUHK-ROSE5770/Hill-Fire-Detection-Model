# Hill Fire Detection Model

This repository is the planned modeling component of the Hill Fire Detection project. Its role is to develop and evaluate models for early hill-fire detection and fire-perimeter tracking.

## Project scope

- Develop the model and its training, inference, and evaluation workflows.
- Define the model input format and how predictions are represented.
- Use observations and reference outputs from the companion [Hill Fire Detection Sim](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim) repository when the shared data interface is available.

## Repository status

- **Section 3 System Design, MuJoCo 6-DOF Physics & Swarm Verification (`section3_system_design/`)**: Implemented and verified. Includes the decentralized 4-UAV hill-fire simulator (`swarm_sim.py`, `swarm_3d_sim.py`), 30-trial Monte Carlo & safety ablation (`monte_carlo_eval.py`), 6-DOF PID+ESO gust rejection (`quadrotor_pid_sim.py`), Ray–DEM & Min-Snap validation (`ray_dem_and_minsnap_eval.py`), 1-to-1 industrial 4.50 kg UAV MuJoCo 6-DOF physics suite (`mujoco_sim/`), and complete Section 3 report manuscripts (`.md` + `.docx`). See [`section3_system_design/README.md`](section3_system_design/README.md).
- **Section 3 ↔ Section 4 End-to-End Integration (`section3_system_design/integration/`)**: Implemented and verified against companion [`Hill-Fire-Detection-Sim/section4_ai`](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim). Dynamically binds Section 4's `ConfirmationGate`, `wind_forecast.project_perimeter`, and live `v8n_base.onnx` checkpoint (50.8 FPS CPU) to Section 3's Ray–DEM localizer, HK WGS-84 GeoJSON exporter, and wind-prioritized APF swarm (0/3 false swarm summons, +5.2 pp downwind-front coverage, 6/6 automated tests passing). See [`section3_system_design/integration/README.md`](section3_system_design/integration/README.md).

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
