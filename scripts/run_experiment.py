"""Template runner script for your experiments and ablations.

All experimental controls (seeds, learning rates, weight decays, optimizer comparisons,
model sizes, train fractions) and ablation grids are intentionally left to you.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly as `python scripts/run_experiment.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import TrainConfig, train


def build_experiment_configs() -> list[TrainConfig]:
    """Define the list of TrainConfig objects to execute.

    TODO(user): Replace or expand this list with your own experimental controls
    and ablation configurations (optimizers, LRs, weight decays, seeds, models, etc.).
    """


    return [
        TrainConfig(
            run_name="gd_example",
            optimizer="gd",
            model="mlp",
            steps=5000,
            log_every=500,
            weight_decay=0.01,
            lr=0.1,
        ),
        TrainConfig(
            run_name="SGD",
            optimizer="sgd",
            model="mlp",
            steps=5000,
            log_every=500,
            batch_size=256,
            weight_decay =1e-3,
            lr=0.1,
        ),
        TrainConfig(
            run_name="adamW",
            optimizer="adamw",
            model="mlp",
            steps=10000,
            log_every=500,
            weight_decay=0.5,
            lr=1e-3
        ),
        TrainConfig(
            run_name="matrix_orth",
            optimizer="matrix_orth",
            model="mlp",
            steps=10000,
            log_every=500,
            weight_decay=0.3,
            lr=0.05,
            momentum=0.2
        ),
        TrainConfig(
            run_name="second_order_optimizer",
            optimizer="second_order",
            model = "mlp",
            steps=10000,
            log_every=500,
            weight_decay=0.1,
            lr=7e-3,
            optimizer_kwargs={"precond_freq": 10}
        )
    ]


def main() -> None:
    configs = build_experiment_configs()
    for cfg in configs:
        print(f"\n=== Running: {cfg.run_name} ===")
        out_dir = train(cfg)
        print(f"Finished {cfg.run_name} -> {out_dir}")


if __name__ == "__main__":
    main()
