"""Minimal PyTorch models with transparent 2D weight matrices."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModularMLP(nn.Module):
    """Simple embedding + 2-hidden-layer MLP for binary modular arithmetic."""

    def __init__(
        self,
        modulus: int = 97,
        d_embed: int = 128,
        d_hidden: int = 256,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(modulus, d_embed)
        self.fc1 = nn.Linear(2 * d_embed, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.head = nn.Linear(d_hidden, modulus)

        if activation == "relu":
            self.act = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2) integer token indices
        e = self.embedding(x)  # (batch, 2, d_embed)
        h = e.reshape(e.size(0), -1)  # (batch, 2 * d_embed)
        h = self.act(self.fc1(h))
        h = self.act(self.fc2(h))
        return self.head(h)


class SimpleTransformerBlock(nn.Module):
    """Explicit single-block Transformer with separate Q/K/V/O and MLP linear matrices."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape

        h = self.ln1(x)
        q = self.w_q(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(h).view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.w_o(out)

        h = self.ln2(x)
        x = x + self.ff2(F.gelu(self.ff1(h)))
        return x


class ModularTransformer(nn.Module):
    """Minimal Transformer over the 3-token sequence [a, b, =]."""

    def __init__(
        self,
        modulus: int = 97,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        self.modulus = modulus
        self.eq_token_id = modulus  # extra token representing "="

        self.token_embed = nn.Embedding(modulus + 1, d_model)
        self.pos_embed = nn.Embedding(3, d_model)
        self.blocks = nn.ModuleList(
            [SimpleTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, modulus, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2) -> append "=" token to form (batch, 3)
        b = x.size(0)
        eq = torch.full((b, 1), self.eq_token_id, dtype=x.dtype, device=x.device)
        tokens = torch.cat([x, eq], dim=1)
        pos = torch.arange(3, device=x.device).unsqueeze(0)

        h = self.token_embed(tokens) + self.pos_embed(pos)
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        return self.head(h[:, -1, :])  # logits from the "=" token position


def build_model(model_name: str, modulus: int, **kwargs) -> nn.Module:
    """Construct a model by name."""
    if model_name == "mlp":
        return ModularMLP(modulus=modulus, **kwargs)
    if model_name == "transformer":
        return ModularTransformer(modulus=modulus, **kwargs)
    raise ValueError(f"Unknown model: {model_name!r}. Expected 'mlp' or 'transformer'.")


def named_matrix_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return all trainable 2D weight matrices (useful for matrix-level optimizers/logging)."""
    return [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and param.ndim == 2
    ]
