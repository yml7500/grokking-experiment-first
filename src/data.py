"""Dataset utilities for modular arithmetic grokking tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import DataLoader, TensorDataset

Operation = Literal["add", "sub", "mul"]


@dataclass
class ModularArithmeticSplit:
    """Container holding train and validation tensors for a modular arithmetic task."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    modulus: int
    operation: Operation

    def make_loaders(
        self,
        batch_size: int | None = None,
        shuffle_train: bool = True,
    ) -> tuple[DataLoader, DataLoader]:
        """Return PyTorch DataLoaders. If batch_size is None, uses full-batch loaders."""
        train_ds = TensorDataset(self.x_train, self.y_train)
        val_ds = TensorDataset(self.x_val, self.y_val)

        train_bs = len(train_ds) if batch_size is None else batch_size
        val_bs = len(val_ds) if batch_size is None else batch_size

        train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=shuffle_train)
        val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False)
        return train_loader, val_loader


def make_modular_arithmetic_dataset(
    modulus: int = 97,
    operation: Operation = "add",
    train_fraction: float = 0.5,
    seed: int = 0,
) -> ModularArithmeticSplit:
    """Build all (a, b) pairs in {0, ..., modulus - 1}^2 with target (a op b) mod modulus.

    Args:
        modulus: Prime or integer modulus p.
        operation: Binary operation ("add", "sub", or "mul").
        train_fraction: Fraction of all p^2 pairs assigned to the training split.
        seed: Random seed controlling the train/validation split.

    Returns:
        ModularArithmeticSplit with integer input pairs of shape (N, 2) and targets of shape (N,).
    """
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    grid = torch.arange(modulus, dtype=torch.long)
    a, b = torch.meshgrid(grid, grid, indexing="ij")
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)

    if operation == "add":
        y = (a_flat + b_flat) % modulus
    elif operation == "sub":
        y = (a_flat - b_flat) % modulus
    elif operation == "mul":
        y = (a_flat * b_flat) % modulus
    else:
        raise ValueError(f"Unsupported operation: {operation!r}")

    x = torch.stack([a_flat, b_flat], dim=1)  # shape: (p^2, 2)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(x.size(0), generator=generator)
    n_train = int(round(x.size(0) * train_fraction))

    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    return ModularArithmeticSplit(
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_val=x[val_idx],
        y_val=y[val_idx],
        modulus=modulus,
        operation=operation,
    )
