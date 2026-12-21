"""Human-readable text and CSV export helpers for training runs and model weights."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch


def load_run_config(run_dir: Path) -> dict[str, Any]:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return {}
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)


def load_run_metrics(run_dir: Path) -> list[dict[str, Any]]:
    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    csv_path = run_dir / "metrics.csv"
    if csv_path.exists():
        rows: list[dict[str, Any]] = []
        with open(csv_path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                parsed: dict[str, Any] = {}
                for k, v in row.items():
                    if k == "step":
                        parsed[k] = int(float(v))
                    else:
                        try:
                            parsed[k] = float(v)
                        except (TypeError, ValueError):
                            parsed[k] = v
                rows.append(parsed)
        return rows

    raise FileNotFoundError(f"No metrics.jsonl or metrics.csv found in {run_dir}")


def write_metrics_csv(run_dir: Path, rows: list[dict[str, Any]] | None = None) -> Path:
    """Write run metrics to a plain-text `metrics.csv` table inside `run_dir`."""
    if rows is None:
        rows = load_run_metrics(run_dir)
    if not rows:
        raise ValueError(f"No metric rows to write for {run_dir}")

    # Preserve column order across all rows
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    csv_path = run_dir / "metrics.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return csv_path


def summarize_state_dict(state_dict: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """Compute per-tensor statistics (norms, moments, top singular values) for a state dict."""
    summaries: list[dict[str, Any]] = []
    for name, tensor in state_dict.items():
        t = tensor.detach().float().cpu()
        info: dict[str, Any] = {
            "name": name,
            "shape": list(t.shape),
            "numel": int(t.numel()),
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=False).item()),
            "min": float(t.min().item()),
            "max": float(t.max().item()),
            "frobenius_norm": float(t.norm().item()),
            "top_singular_values": [],
        }
        if t.ndim == 2 and torch.isfinite(t).all():
            svals = torch.linalg.svdvals(t)
            info["top_singular_values"] = [round(float(v), 4) for v in svals[:5].tolist()]
            info["spectral_norm"] = float(svals[0].item())
        else:
            info["spectral_norm"] = None
        summaries.append(info)
    return summaries


def write_weights_report(
    run_dir: Path,
    state_dict: dict[str, torch.Tensor] | None = None,
    rows: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Write a GitHub-Flavored Markdown summary of config, training stats, and model weights."""
    if config is None:
        config = load_run_config(run_dir)
    if rows is None:
        rows = load_run_metrics(run_dir)
    if state_dict is None:
        ckpt_path = run_dir / "model.pt"
        if ckpt_path.exists():
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    lines: list[str] = []
    lines.append(f"# Run Report: `{run_dir.name}`")

    if config:
        lines.append("\n## Configuration\n")
        lines.append("| Parameter | Value |")
        lines.append("|---|---|")
        for k, v in config.items():
            lines.append(f"| `{k}` | `{v}` |")

    if rows:
        best_val = max(rows, key=lambda r: r["val_acc"] if r["val_acc"] == r["val_acc"] else -1.0)
        first = rows[0]
        last = rows[-1]
        lines.append("\n## Run Summary\n")
        lines.append(f"- **Steps:** `{first['step']}` → `{last['step']}` ({len(rows)} logged points)")
        lines.append(f"- **Elapsed:** `{last.get('elapsed_sec', 'n/a')} s`")
        lines.append(f"- **Final Train:** loss `{last['train_loss']:.6f}`, acc `{last['train_acc']:.4f}`")
        lines.append(f"- **Final Val:** loss `{last['val_loss']:.6f}`, acc `{last['val_acc']:.4f}`")
        lines.append(
            f"- **Best Val Acc:** `{best_val['val_acc']:.4f}` at step `{best_val['step']}` "
            f"(val loss `{best_val['val_loss']:.6f}`)"
        )

        lines.append("\n## Training / Validation Trajectory\n")
        lines.append("| Step | Train Loss | Train Acc | Val Loss | Val Acc | Total Weight Norm |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['step']} | {r['train_loss']:.5f} | {r['train_acc']:.4f} | "
                f"{r['val_loss']:.5f} | {r['val_acc']:.4f} | {r.get('norm/total', float('nan')):.4f} |"
            )

    if state_dict is not None:
        summaries = summarize_state_dict(state_dict)
        total_params = sum(s["numel"] for s in summaries)
        lines.append(f"\n## Model Weights & Network Values ({total_params:,} total parameters)\n")
        lines.append("| Layer | Shape | Frobenius Norm | Spectral Norm | Mean | Std | Min | Max |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for s in summaries:
            shape_str = "×".join(str(d) for d in s["shape"])
            spec_str = f"{s['spectral_norm']:.4f}" if s["spectral_norm"] is not None else "—"
            lines.append(
                f"| `{s['name']}` | `{shape_str}` | {s['frobenius_norm']:.4f} | {spec_str} | "
                f"{s['mean']:.5f} | {s['std']:.4f} | {s['min']:.4f} | {s['max']:.4f} |"
            )

        lines.append("\n### Top-5 Singular Values (2D Weight Matrices)\n")
        lines.append("| Layer | Top-5 Singular Values |")
        lines.append("|---|---|")
        for s in summaries:
            if s["top_singular_values"]:
                vals = ", ".join(f"{v:.4f}" for v in s["top_singular_values"])
                lines.append(f"| `{s['name']}` | `{vals}` |")

        lines.append("\n### Sample Raw Weight Values (first 5 entries per tensor)\n")
        lines.append("| Layer | First 5 Values |")
        lines.append("|---|---|")
        for name, tensor in state_dict.items():
            flat = tensor.detach().float().cpu().reshape(-1)[:5].tolist()
            formatted = ", ".join(f"{v:+.5f}" for v in flat)
            lines.append(f"| `{name}` | `[{formatted}, ...]` |")

    report_path = run_dir / "weights_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def export_raw_weights_csv(run_dir: Path) -> Path:
    """Export every full weight tensor from `model.pt` as plain-text CSV files."""
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No model.pt found in {run_dir}")

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    out_dir = run_dir / "weights_csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, tensor in state_dict.items():
        t = tensor.detach().float().cpu()
        csv_file = out_dir / f"{name}.csv"
        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if t.ndim == 1:
                writer.writerow([f"{v:.6g}" for v in t.tolist()])
            elif t.ndim == 2:
                for row in t.tolist():
                    writer.writerow([f"{v:.6g}" for v in row])
            else:
                writer.writerow([f"{v:.6g}" for v in t.reshape(-1).tolist()])
    return out_dir
