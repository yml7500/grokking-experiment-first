"""Plot train/validation loss and accuracy curves from one or more run directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(run_dir: Path) -> list[dict]:
    metrics_file = run_dir / "metrics.jsonl"
    if not metrics_file.exists():
        raise FileNotFoundError(f"No metrics.jsonl found in {run_dir}")
    with open(metrics_file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot metrics.jsonl from one or more runs.")
    parser.add_argument(
        "run_dirs",
        nargs="+",
        type=Path,
        help="Path(s) to run directories containing metrics.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/curves.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Use logarithmic x-axis for steps",
    )
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_loss, ax_acc = axes

    for run_dir in args.run_dirs:
        rows = load_metrics(run_dir)
        label = run_dir.name
        steps = [r["step"] for r in rows]
        train_loss = [r["train_loss"] for r in rows]
        val_loss = [r["val_loss"] for r in rows]
        train_acc = [r["train_acc"] for r in rows]
        val_acc = [r["val_acc"] for r in rows]

        (line,) = ax_loss.plot(steps, train_loss, linestyle="--", alpha=0.7, label=f"{label} (train)")
        ax_loss.plot(steps, val_loss, color=line.get_color(), label=f"{label} (val)")

        ax_acc.plot(steps, train_acc, linestyle="--", alpha=0.7, color=line.get_color(), label=f"{label} (train)")
        ax_acc.plot(steps, val_acc, color=line.get_color(), label=f"{label} (val)")

    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(-0.02, 1.02)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=8)

    if args.log_x:
        ax_loss.set_xscale("symlog", linthresh=10)
        ax_acc.set_xscale("symlog", linthresh=10)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
