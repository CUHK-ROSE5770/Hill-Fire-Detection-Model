# Hill Fire Detection Model

This repository is the planned modeling component of the Hill Fire Detection project. Its role is to develop and evaluate models for early hill-fire detection and fire-perimeter tracking.

## Project scope

- Develop the model and its training, inference, and evaluation workflows.
- Define the model input format and how predictions are represented.
- Use observations and reference outputs from the companion [Hill Fire Detection Sim](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim) repository when the shared data interface is available.

## Repository status

- **Section 3 System Design & Swarm Simulation (`section3_system_design/`)**: Implemented and verified. Includes the decentralized 4-UAV hill-fire detection and perimeter-tracking simulator (`swarm_sim.py`), self-created Figure 2 architecture generator (`generate_architecture_fig.py`), generated high-resolution figures/animations (`outputs/`), and the Section 3 report manuscript (`Section3_System_Design_and_Methodology.md`). See [`section3_system_design/README.md`](section3_system_design/README.md) for setup and execution instructions.
- **Detection Model Training & Evaluation**: Planned for Section 4 (`D-Fire` / YOLOv8 workflows and checkpoints).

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
