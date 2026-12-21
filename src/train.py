"""Basic PyTorch training loop, seeding, and JSONL metric logging."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data import Operation, make_modular_arithmetic_dataset
from src.metrics import collect_weight_norms, compute_custom_diagnostics, evaluate_split
from src.models import build_model
from src.optimizers import build_optimizer
from src.reporting import write_metrics_csv, write_weights_report


@dataclass
class TrainConfig:
    """Configuration for a single training run."""

    # Run metadata
    run_name: str = "gd_baseline"
    output_dir: str = "runs"
    seed: int = 0
    device: str = "cpu"  # "cpu", "mps", or "auto"

    # Task
    modulus: int = 97
    operation: Operation = "add"
    train_fraction: float = 0.5

    # Model
    model: str = "mlp"  # "mlp" or "transformer"
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    # Optimizer
    optimizer: str = "gd"  # "gd", "sgd", "adamw", "matrix_orth", "second_order"
    lr: float = 1e-1
    weight_decay: float = 0.0
    momentum: float = 0.9
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)

    # Loop
    steps: int = 2000
    batch_size: int | None = None  # None = full-batch gradient descent
    log_every: int = 100
    save_checkpoint: bool = True


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(device_spec: str) -> torch.device:
    """Resolve 'auto', 'cpu', or 'mps' to a torch.device."""
    if device_spec == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device_spec == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
    return torch.device(device_spec)


def train(config: TrainConfig) -> Path:
    """Execute one training run and write logs/artifacts to `<output_dir>/<run_name>`."""
    set_seed(config.seed)
    device = select_device(config.device)

    run_dir = Path(config.output_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    split = make_modular_arithmetic_dataset(
        modulus=config.modulus,
        operation=config.operation,
        train_fraction=config.train_fraction,
        seed=config.seed,
    )
    x_train = split.x_train.to(device)
    y_train = split.y_train.to(device)
    x_val = split.x_val.to(device)
    y_val = split.y_val.to(device)

    model = build_model(config.model, modulus=config.modulus, **config.model_kwargs).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(
        name=config.optimizer,
        model=model,
        lr=config.lr,
        weight_decay=config.weight_decay,
        momentum=config.momentum,
        **config.optimizer_kwargs,
    )

    metrics_path = run_dir / "metrics.jsonl"
    n_train = x_train.size(0)
    start_time = time.perf_counter()

    def log_step(step: int, f_out) -> dict[str, Any]:
        train_eval = evaluate_split(model, x_train, y_train, criterion)
        val_eval = evaluate_split(model, x_val, y_val, criterion)
        record: dict[str, Any] = {
            "step": step,
            "elapsed_sec": round(time.perf_counter() - start_time, 4),
            "train_loss": train_eval["loss"],
            "train_acc": train_eval["acc"],
            "val_loss": val_eval["loss"],
            "val_acc": val_eval["acc"],
            **collect_weight_norms(model),
            **compute_custom_diagnostics(model, x_train, y_train, criterion),
        }
        f_out.write(json.dumps(record) + "\n")
        f_out.flush()
        print(
            f"step {step:6d} | "
            f"train_loss={record['train_loss']:.4f} acc={record['train_acc']:.4f} | "
            f"val_loss={record['val_loss']:.4f} acc={record['val_acc']:.4f} | "
            f"norm={record['norm/total']:.3f}"
        )
        return record

    with open(metrics_path, "w", encoding="utf-8") as f_out:
        log_step(0, f_out)

        model.train()
        for step in range(1, config.steps + 1):
            if config.batch_size is None or config.batch_size >= n_train:
                bx, by = x_train, y_train
            else:
                idx = torch.randint(0, n_train, (config.batch_size,), device=device)
                bx, by = x_train[idx], y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            if step % config.log_every == 0 or step == config.steps:
                log_step(step, f_out)

    if config.save_checkpoint:
        torch.save(model.state_dict(), run_dir / "model.pt")

    write_metrics_csv(run_dir)
    write_weights_report(run_dir, state_dict=model.state_dict(), config=asdict(config))

    return run_dir


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Run a single PyTorch grokking training job.")
    parser.add_argument("--run-name", type=str, default="gd_baseline")
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "auto"])
    parser.add_argument("--modulus", type=int, default=97)
    parser.add_argument("--operation", type=str, default="add", choices=["add", "sub", "mul"])
    parser.add_argument("--train-fraction", type=float, default=0.5)
    parser.add_argument("--model", type=str, default="mlp", choices=["mlp", "transformer"])
    parser.add_argument(
        "--optimizer",
        type=str,
        default="gd",
        choices=["gd", "sgd", "adamw", "matrix_orth", "second_order"],
    )
    parser.add_argument("--lr", type=float, default=1e-1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        run_name=args.run_name,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        modulus=args.modulus,
        operation=args.operation,
        train_fraction=args.train_fraction,
        model=args.model,
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        steps=args.steps,
        batch_size=args.batch_size,
        log_every=args.log_every,
        save_checkpoint=not args.no_checkpoint,
    )


if __name__ == "__main__":
    cfg = parse_args()
    out = train(cfg)
    print(f"Saved run outputs to {out}")
