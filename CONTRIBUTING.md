# Contributing Guide

## Setup

```bash
git clone <repo-url>
cd realestate-capstone
pip install -r requirements.txt
python scripts/generate_data.py
python scripts/run_training.py
pytest tests/ -v
```

## Branch Strategy

- `main` — production-ready, CI must pass
- `develop` — integration branch
- `feature/<name>` — new features

## Adding a New Model

1. Add model to `candidates` dict in `ml-pipeline/training/train.py`
2. Ensure it follows sklearn estimator interface (`fit`, `predict`)
3. Add evaluation in `ml-pipeline/evaluation/evaluator.py`
4. Write tests in `tests/test_system.py`
5. Update `CHANGELOG.md`

## Running Tests

```bash
pytest tests/ -v --cov=backend --cov=ml_pipeline
```

## Code Style

- Follow PEP 8
- Use `loguru` for all logging (not `print` in production code)
- Docstrings on all public functions
- Type hints on all function signatures
