"""Inspect, export (CSV / Markdown), and plot training runs and model weights.

Examples:
    # Summarize all runs in runs/, export metrics.csv + weights_report.md, and plot:
    python scripts/inspect_runs.py

    # Inspect specific runs with full per-step and per-layer tables + open plot window:
    python scripts/inspect_runs.py runs/adamW runs/matrix_orth --details --show

    # Also export every full weight matrix from model.pt into plain-text CSV files:
    python scripts/inspect_runs.py runs/matrix_orth --export-raw-weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting import (
    export_raw_weights_csv,
    load_run_config,
    load_run_metrics,
    summarize_state_dict,
    write_metrics_csv,
    write_weights_report,
)


def discover_run_dirs(paths: list[Path]) -> list[Path]:
    if paths:
        return [p for p in paths if p.is_dir()]
    runs_root = ROOT / "runs"
    if not runs_root.exists():
        return []
    return sorted(
        d for d in runs_root.iterdir()
        if d.is_dir() and ((d / "metrics.jsonl").exists() or (d / "metrics.csv").exists())
    )


def print_overview_table(run_dirs: list[Path]) -> None:
    header = (
        f"{'run':<24} | {'opt':<12} | {'lr':>7} | {'wd':>6} | "
        f"{'steps':>6} | {'tr_acc':>6} | {'val_acc':>7} | {'best_val':>13} | {'norm':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for run_dir in run_dirs:
        cfg = load_run_config(run_dir)
        rows = load_run_metrics(run_dir)
        last = rows[-1]
        best = max(rows, key=lambda r: r["val_acc"] if r["val_acc"] == r["val_acc"] else -1.0)
        best_str = f"{best['val_acc']:.4f}@{best['step']}"
        print(
            f"{run_dir.name:<24} | {str(cfg.get('optimizer', '?')):<12} | "
            f"{cfg.get('lr', float('nan')):>7.4g} | {cfg.get('weight_decay', float('nan')):>6.4g} | "
            f"{last['step']:>6d} | {last['train_acc']:>6.4f} | {last['val_acc']:>7.4f} | "
            f"{best_str:>13} | {last.get('norm/total', float('nan')):>7.2f}"
        )


def print_run_details(run_dir: Path) -> None:
    rows = load_run_metrics(run_dir)
    print(f"\n=== {run_dir.name} ===")
    print(
        f"  {'step':>6} | {'tr_loss':>9} | {'tr_acc':>7} | "
        f"{'va_loss':>9} | {'va_acc':>7} | {'norm/total':>10}"
    )
    print("  " + "-" * 62)
    for r in rows:
        print(
            f"  {r['step']:>6d} | {r['train_loss']:>9.5f} | {r['train_acc']:>7.4f} | "
            f"{r['val_loss']:>9.5f} | {r['val_acc']:>7.4f} | {r.get('norm/total', float('nan')):>10.3f}"
        )

    ckpt = run_dir / "model.pt"
    if ckpt.exists():
        state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
        summaries = summarize_state_dict(state_dict)
        print("\n  Weights summary:")
        print(
            f"  {'layer':<22} | {'shape':<10} | {'fro_norm':>8} | "
            f"{'spec_norm':>9} | {'std':>7} | {'top_3_svals'}"
        )
        print("  " + "-" * 86)
        for s in summaries:
            shape_str = "x".join(str(d) for d in s["shape"])
            spec_str = f"{s['spectral_norm']:>9.4f}" if s["spectral_norm"] is not None else f"{'n/a':>9}"
            top3 = s["top_singular_values"][:3]
            print(
                f"  {s['name']:<22} | {shape_str:<10} | {s['frobenius_norm']:>8.3f} | "
                f"{spec_str} | {s['std']:>7.4f} | {top3}"
            )


def plot_runs(run_dirs: list[Path], out_path: Path, log_x: bool, show: bool) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax_acc, ax_loss, ax_norm = axes

    for run_dir in run_dirs:
        rows = load_run_metrics(run_dir)
        label = run_dir.name
        steps = [r["step"] for r in rows]
        tr_acc = [r["train_acc"] for r in rows]
        va_acc = [r["val_acc"] for r in rows]
        tr_loss = [r["train_loss"] for r in rows]
        va_loss = [r["val_loss"] for r in rows]
        norms = [r.get("norm/total", float("nan")) for r in rows]

        (line,) = ax_acc.plot(steps, va_acc, linewidth=2.0, label=f"{label} (val)")
        color = line.get_color()
        ax_acc.plot(steps, tr_acc, linestyle="--", alpha=0.55, color=color, label=f"{label} (train)")

        ax_loss.plot(steps, va_loss, linewidth=2.0, color=color, label=f"{label} (val)")
        ax_loss.plot(steps, tr_loss, linestyle="--", alpha=0.55, color=color, label=f"{label} (train)")

        ax_norm.plot(steps, norms, linewidth=2.0, color=color, label=label)

    ax_acc.set_title("Accuracy over Steps")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(-0.02, 1.02)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=7)

    ax_loss.set_title("Cross-Entropy Loss over Steps")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=7)

    ax_norm.set_title("Total Weight Norm over Steps")
    ax_norm.set_xlabel("Step")
    ax_norm.set_ylabel("Frobenius Norm")
    ax_norm.grid(True, alpha=0.3)
    ax_norm.legend(fontsize=8)

    if log_x:
        for ax in axes:
            ax.set_xscale("symlog", linthresh=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved graph to {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display text tables, export CSV/weight reports, and plot run curves."
    )
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Run directories to inspect (defaults to all runs in runs/).",
    )
    parser.add_argument(
        "--details",
        action="store_true",
        help="Print per-step metrics and per-layer weight stats for every run.",
    )
    parser.add_argument(
        "--export-raw-weights",
        action="store_true",
        help="Also export full raw weight tensors to <run_dir>/weights_csv/*.csv.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the PNG graph.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/results_overview.png"),
        help="Output path for the PNG graph.",
    )
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Use a symlog x-axis on the graph.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the matplotlib graph in a window.",
    )
    args = parser.parse_args()

    run_dirs = discover_run_dirs(args.run_dirs)
    if not run_dirs:
        print("No run directories found.")
        return

    for run_dir in run_dirs:
        write_metrics_csv(run_dir)
        write_weights_report(run_dir)
        if args.export_raw_weights and (run_dir / "model.pt").exists():
            raw_dir = export_raw_weights_csv(run_dir)
            print(f"Exported raw weight CSVs -> {raw_dir}")

    print_overview_table(run_dirs)
    if args.details:
        for run_dir in run_dirs:
            print_run_details(run_dir)

    if not args.no_plot:
        plot_runs(run_dirs, out_path=args.out, log_x=args.log_x, show=args.show)


if __name__ == "__main__":
    main()
