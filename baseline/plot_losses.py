from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot training and validation loss from log_history.json.")
    parser.add_argument("run_dir", type=Path, help="Directory with log_history.json")
    parser.add_argument("--output-dir", type=Path, help="Where to save the plots (default: run_dir)")
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = json.loads((args.run_dir / "log_history.json").read_text(encoding="utf-8"))
    output_dir = args.output_dir or args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    train = [(entry["step"], entry["loss"]) for entry in history if "loss" in entry]
    validation = [(entry["epoch"], entry["eval_loss"]) for entry in history if "eval_loss" in entry]

    for points, name, xlabel, ylabel in (
        (train, "training_loss_plot.png", "training step", "training loss"),
        (validation, "validation_loss_plot.png", "epoch", "validation loss"),
    ):
        plt.figure(figsize=(7, 4))
        plt.plot([x for x, _ in points], [y for _, y in points], marker="o" if len(points) < 20 else None)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(f"{args.title} – {ylabel}" if args.title else ylabel)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / name, dpi=120)
        plt.close()
        print(output_dir / name)


if __name__ == "__main__":
    main()
