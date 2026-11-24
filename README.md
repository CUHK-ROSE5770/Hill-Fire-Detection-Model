# Hill Fire Detection Model

This repository is the planned modeling component of the Hill Fire Detection project. Its role is to develop and evaluate models for early hill-fire detection and fire-perimeter tracking.

## Project scope

- Develop the model and its training, inference, and evaluation workflows.
- Define the model input format and how predictions are represented.
- Use observations and reference outputs from the companion [Hill Fire Detection Sim](https://github.com/CUHK-ROSE5770/Hill-Fire-Detection-Sim) repository when the shared data interface is available.

## Repository status

This repository is at the initial documentation stage. Model code, dependency declarations, data, and checkpoints are planned. Setup instructions and a reproducible evaluation example can be added when the first runnable implementation lands.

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
