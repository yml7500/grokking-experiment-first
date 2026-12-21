"""Optimizer infrastructure: working GeneralGD baseline + stubs for user math.

The PyTorch Optimizer plumbing (parameter groups, state dicts, step loop, 2D vs 1D
dispatch) is wired up here. All matrix-orthogonalized and second-order update math
is intentionally left to the user in the marked TODO sections.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch.optim import Optimizer


class GeneralGD(Optimizer):
    """Transparent general gradient descent baseline.

    Update rule (when momentum == 0 and weight_decay == 0):
        p <- p - lr * grad

    When momentum > 0:
        v <- momentum * v + grad
        p <- p - lr * v

    When weight_decay > 0 (decoupled):
        p <- p - lr * weight_decay * p
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = {"lr": lr, "momentum": momentum, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            weight_decay: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                if momentum != 0.0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = grad.detach().clone()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(momentum).add_(grad)
                    update = buf
                else:
                    update = grad

                p.add_(update, alpha=-lr)

        return loss


class MatrixOrthogonalOptimizer(Optimizer):
    """Skeleton PyTorch Optimizer for matrix-orthogonalized methods (e.g. Muon / Polar SVD).

    Plumbing is provided; implement the matrix update math in `_compute_matrix_update`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        **extra_hparams: Any,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            **extra_hparams,
        }
        super().__init__(params, defaults)

    def _compute_matrix_update(
        self,
        grad: torch.Tensor,
        param: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
    ) -> torch.Tensor:
        """Transform a 2D gradient matrix into an orthogonalized update matrix.

        Args:
            grad: 2D gradient tensor with same shape as `param`.
            param: 2D parameter tensor.
            state: Per-parameter optimizer state dictionary (e.g. momentum buffer).
            group: Hyperparameter dictionary for this parameter group.

        Returns:
            2D tensor `update` applied via `param.add_(update, alpha=-lr)`.
        """
        momentum = group["momentum"]
        if momentum != 0.0:
            buffer = state.get("momentum_buffer")
            if buffer is None:
                buffer = grad.detach().clone()
                state["momentum_buffer"] = buffer
            else:
                buffer.mul_(momentum).add_(grad)
            update = buffer
        else:
            update = grad
        eps = group.get("eps", 1e-7)
        ns_steps = group.get("ns_steps", 5)

        X = update.float()
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.T
        X = X / (X.norm() + eps)
        a = 3.4445
        b = -4.7750
        c = 2.0315
        for _ in range(ns_steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(grad.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            weight_decay: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                state["step"] = state.get("step", 0) + 1

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                if p.ndim == 2:
                    update = self._compute_matrix_update(grad, p, state, group)
                else:
                    raise ValueError(f"Expected 2D parameter, got shape {p.shape}")

                p.add_(update, alpha=-lr)

        return loss

class HybridOptimizer:
    """Simple composition class that holds list of optimizers.
    """
    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
    
    def zero_grad(self, set_to_none = True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)
    
    def step(self, closure=None):
        for optimizer in self.optimizers:
            optimizer.step()



class SecondOrderOptimizer(Optimizer):
    """Skeleton PyTorch Optimizer for second-order / Kronecker preconditioning methods
    (e.g. Shampoo, SOAP, K-FAC, or Gauss-Newton preconditioning).

    Plumbing is provided; implement the preconditioner math in `_compute_preconditioned_update`.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-2,
        weight_decay: float = 0.0,
        damping: float = 1e-4,
        precond_freq: int = 1,
        **extra_hparams: Any,
    ) -> None:
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "damping": damping,
            "precond_freq": precond_freq,
            **extra_hparams,
        }
        super().__init__(params, defaults)

    def _compute_preconditioned_update(
        self,
        grad: torch.Tensor,
        param: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
    ) -> torch.Tensor:
        """Update curvature/preconditioner statistics in `state` and return preconditioned update.

        Args:
            grad: Gradient tensor with same shape as `param`.
            param: Parameter tensor.
            state: Per-parameter optimizer state dictionary (store L/R factors, eigenbases, etc.).
            group: Hyperparameter dictionary for this parameter group.

        Returns:
            Tensor `update` applied via `param.add_(update, alpha=-lr)`.
        """
        damping = group.get("damping")
        left = state.get("Left")
        right = state.get("Right")
        beta = 0.95
        if left is None:
            left = damping * torch.eye(grad.size(0), device=grad.device, dtype=grad.dtype)
        if right is None:
            right = damping * torch.eye(grad.size(1), device=grad.device, dtype=grad.dtype)
        left_update = grad @ grad.T
        right_update = grad.T @ grad
        left = beta * left + (1 - beta) * left_update
        right = beta * right + (1 - beta) * right_update
        state["Left"] = left
        state["Right"] = right

        precond_freq = group.get("precond_freq")
        step = state.get("step")
        if (step - 1) % precond_freq == 0 or state.get("Left_inv") is None:
            L, V = torch.linalg.eigh(left)
            L_inv = torch.clamp(L, min=damping).pow(-0.25)
            V_inv = (V * L_inv) @ V.T
            R, Q = torch.linalg.eigh(right)
            R_inv = torch.clamp(R, min=damping).pow(-0.25)
            Q_inv = (Q * R_inv) @ Q.T
            state["Left_inv"] = V_inv
            state["Right_inv"] = Q_inv
            return V_inv @ grad @ Q_inv
        V_inv = state["Left_inv"]
        Q_inv = state["Right_inv"]
        return V_inv @ grad @ Q_inv

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            weight_decay: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                state["step"] = state.get("step", 0) + 1

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                update = self._compute_preconditioned_update(grad, p, state, group)
                p.add_(update, alpha=-lr)

        return loss


def build_optimizer(
    name: str,
    model: torch.nn.Module,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    momentum: float = 0.0,
    **extra_kwargs: Any,
) -> HybridOptimizer:
    """Factory returning an optimizer by name.

    Built-in options:
        - "gd": GeneralGD (transparent baseline in this file)
        - "sgd": torch.optim.SGD
        - "adamw": torch.optim.AdamW
        - "matrix_orth": MatrixOrthogonalOptimizer (user stub)
        - "second_order": SecondOrderOptimizer (user stub)
    """
    params = [p for p in model.parameters() if p.requires_grad]
    matrix_params = [p for p in params if p.ndim == 2]
    other_params = [p for p in params if p.ndim != 2]

    if name == "gd":
        return HybridOptimizer([GeneralGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)])
    if name == "sgd":
        return HybridOptimizer([torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)])
    if name == "adamw":
        return HybridOptimizer([torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)])
    if name == "matrix_orth":
        opts = []
        if matrix_params:
            opts.append(MatrixOrthogonalOptimizer(
                matrix_params, lr=lr, momentum=momentum, weight_decay=weight_decay, **extra_kwargs
            ))
        if other_params:
            opts.append(torch.optim.AdamW(other_params, lr=lr, weight_decay=weight_decay, **extra_kwargs))
        return HybridOptimizer(opts)
    if name == "second_order":
        opts = []
        if matrix_params:
            opts.append(SecondOrderOptimizer(
                matrix_params, lr=lr, momentum=momentum, weight_decay=weight_decay, **extra_kwargs
            ))
        if other_params:
            opts.append(torch.optim.AdamW(other_params, lr=lr, weight_decay=weight_decay))
        return HybridOptimizer(opts)

    raise ValueError(
        f"Unknown optimizer {name!r}. Choose from: gd, sgd, adamw, matrix_orth, second_order."
    )
