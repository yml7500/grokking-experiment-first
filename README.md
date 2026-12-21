# Optimizer & Grokking Research Infrastructure

Minimal PyTorch scaffold for experimenting with general gradient descent,
matrix-orthogonalized optimizers, and second-order preconditioners on modular
arithmetic grokking tasks.

## Environment Setup

A Python 3.13 virtual environment is installed at `.venv/`.

```bash
source .venv/bin/activate
python scripts/check_env.py
```

## Project Layout

- `src/data.py` — Modular arithmetic dataset generator (`add`, `sub`, `mul` mod `p`) and train/val splits.
- `src/models.py` — Minimal `ModularMLP` and `ModularTransformer` (explicit 2D `Linear` weight matrices).
- `src/optimizers.py` — Working `GeneralGD` baseline + `torch.optim.Optimizer` stubs (`MatrixOrthogonalOptimizer`, `SecondOrderOptimizer`) with optimizer math left to you.
- `src/metrics.py` — Loss/accuracy evaluation, raw weight norm logging, and `compute_custom_diagnostics` hook for your own measurements.
- `src/train.py` — Basic PyTorch training loop, deterministic seeding, JSONL logging (`runs/<name>/metrics.jsonl`), and checkpoint saving.
- `scripts/check_env.py` — Verifies PyTorch and benchmarks CPU vs. MPS matmul speed.
- `scripts/plot_run.py` — Plots train/val loss and accuracy from one or more `runs/<name>` directories.
- `scripts/run_experiment.py` — Minimal runner template with `TODO(user)` placeholders for your experimental controls and ablations.

## Where Your Code Goes (`TODO(user)`)

1. **Optimizer math:** `src/optimizers.py`
   - `MatrixOrthogonalOptimizer._compute_matrix_update`
   - `SecondOrderOptimizer._compute_preconditioned_update`
2. **Custom diagnostics:** `src/metrics.py`
   - `compute_custom_diagnostics`
3. **Experimental & ablation controls:** `scripts/run_experiment.py`
   - `build_experiment_configs`

## Basic Usage

Run the general gradient descent baseline from the CLI:

```bash
python -m src.train --run-name gd_test --optimizer gd --lr 0.1 --steps 500 --log-every 100
```

Plot one or more runs:

```bash
python scripts/plot_run.py runs/gd_test --out runs/gd_test.png
```
