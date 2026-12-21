"""Basic raw measurement utilities and hooks for user-defined diagnostics."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, float]:
    """Compute scalar loss and classification accuracy on a tensor split."""
    was_training = model.training
    model.eval()

    logits = model(x)
    loss = criterion(logits, y).item()
    preds = logits.argmax(dim=-1)
    acc = (preds == y).float().mean().item()

    if was_training:
        model.train()

    return {"loss": loss, "acc": acc}


@torch.no_grad()
def collect_weight_norms(model: nn.Module) -> dict[str, float]:
    """Record raw Frobenius norms for each trainable 2D weight matrix."""
    stats: dict[str, float] = {}
    total_sq = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        norm_val = param.detach().norm().item()
        total_sq += norm_val * norm_val
        if param.ndim == 2:
            stats[f"norm/{name}"] = norm_val
    stats["norm/total"] = total_sq ** 0.5
    return stats


def compute_custom_diagnostics(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, Any]:
    """Hook called at each log step for user-defined landscape/spectral diagnostics.

    TODO(user): Add any custom measurements you want to log (e.g., singular value
    spectra via `torch.linalg.svdvals`, Hessian / sharpness estimates, update norms,
    or Fourier circuit measurements). Return a flat JSON-serializable dict.
    """
    return {}
