"""Controlled experiment runner for fair, comparable optimizer graphs.

All runs share the exact same task, model, seed, step budget, logging cadence,
full-batch regime (1 step = 1 epoch), decoupled weight decay definition, and
matched effective per-step weight decay clock (`lr * weight_decay = 1e-3`).

Note: Mini-batch `torch.optim.SGD` is intentionally omitted from this primary
comparison to avoid confounding full-batch vs. mini-batch step sizes and
coupled-L2 vs. decoupled weight decay on the same x-axis.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python scripts/run_experiment.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import TrainConfig, train

DECAY_CLOCK = 1e-3  # Matched per-step decoupled weight shrinkage: lr * weight_decay

SHARED = dict(
    output_dir="runs/controlled",
    model="mlp",
    modulus=97,
    operation="add",
    train_fraction=0.5,
    batch_size=None,  # Full-batch across all optimizers (1 step = 1 full epoch)
    steps=10000,
    log_every=100,    # Fine resolution to pinpoint memorization, loss peak, and grokking
    seed=0,
)


def build_experiment_configs() -> list[TrainConfig]:
    """Controlled full-batch optimizer comparison at matched `lr * weight_decay = 1e-3`."""
    return [
        TrainConfig(
            run_name="gd",
            optimizer="gd",
            lr=0.1,
            weight_decay=DECAY_CLOCK / 0.1,       # 0.01
            momentum=0.9,
            **SHARED,
        ),
        TrainConfig(
            run_name="adamw",
            optimizer="adamw",
            lr=1e-3,
            weight_decay=DECAY_CLOCK / 1e-3,      # 1.0
            **SHARED,
        ),
        TrainConfig(
            run_name="matrix_orth",
            optimizer="matrix_orth",
            lr=4e-3,
            weight_decay=DECAY_CLOCK / 4e-3,      # 0.25
            momentum=0.9,
            **SHARED,
        ),
        TrainConfig(
            run_name="second_order",
            optimizer="second_order",
            lr=1e-2,
            weight_decay=DECAY_CLOCK / 1e-2,      # 0.1
            optimizer_kwargs={"precond_freq": 10},
            **SHARED,
        ),
    ]


def main() -> None:
    configs = build_experiment_configs()
    for cfg in configs:
        print(
            f"\n=== Running: {cfg.run_name} "
            f"(opt={cfg.optimizer}, lr={cfg.lr}, wd={cfg.weight_decay:g}, "
            f"lr*wd={cfg.lr * cfg.weight_decay:g}) ==="
        )
        out_dir = train(cfg)
        print(f"Finished {cfg.run_name} -> {out_dir}")


if __name__ == "__main__":
    main()
