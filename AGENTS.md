# Repository Guidelines

## Project Structure & Module Organization
- `basicsr/`: core package (`archs/`, `data/`, `losses/`, `metrics/`, `models/`, `ops/`, `utils/`).
- `options/`: YAML configs for training and testing (`options/train/`, `options/test/`).
- `tests/`: pytest unit tests grouped by module (`test_archs/`, `test_losses/`, `test_metrics/`, `test_models/`).
- `scripts/`: helper scripts for distributed train/test, data prep, and utilities.
- `inference/`, `experiments/`, `logs/`, `results/`: inference entry points, experiment configs, and outputs.

## Build, Test, and Development Commands
- Install (dev mode):
  ```bash
  pip install -r requirements.txt
  python setup.py develop           # or: BASICSR_EXT=True python setup.py develop
  ```
- Train / test (single GPU):
  ```bash
  PYTHONPATH="./:${PYTHONPATH}" python basicsr/train.py -opt options/train/<model>/<config>.yml
  PYTHONPATH="./:${PYTHONPATH}" python basicsr/test.py  -opt options/test/<model>/<config>.yml
  ```
- Run unit tests:
  ```bash
  pytest tests/
  ```

## Coding Style & Naming Conventions
- Python, 4-space indentation, max line length 120 (see `setup.cfg`).
- Use:
  ```bash
  flake8 --config=setup.cfg basicsr/
  yapf -i -r basicsr/
  isort basicsr/
  ```
- File suffixes indicate registries: datasets `_dataset.py`, models `_model.py`, architectures `_arch.py`, etc.
- Prefer descriptive, lower_snake_case for functions/variables and CamelCase for classes.

## Testing Guidelines
- Tests use `pytest` and typically require a CUDA GPU (`tests/README.md`).
- Add tests alongside the module under `tests/<area>/`, e.g. `tests/test_archs/test_my_arch.py`.
- For new metrics/losses/models, cover both success paths and expected failures (`pytest.raises` where appropriate).

## Commit & Pull Request Guidelines
- Commit messages are short and descriptive, e.g. `Add AMR/VFS architectures and multi-scale configs`.
- One logical change per commit when possible (feature, bugfix, or refactor).
- PRs should include: brief summary, motivation, relevant configs (`options/*.yml`), and how you validated (commands and results).
- Reference related issues or papers when adding new architectures or datasets.

