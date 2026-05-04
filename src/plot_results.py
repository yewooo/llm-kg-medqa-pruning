from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--experiments-dir", default="experiments")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics = []
    for path in Path(args.experiments_dir).glob("*/metrics.json"):
        metrics.append(pd.read_json(path, typ="series").to_dict())
    if metrics:
        df = pd.DataFrame(metrics)
        df.to_csv(results_dir / "accuracy_comparison.csv", index=False)
        ax = df.plot.bar(x="setting", y="accuracy", legend=False, ylim=(0, 1), title="Accuracy Comparison")
        ax.set_ylabel("Accuracy")
        plt.tight_layout()
        plt.savefig(plots_dir / "accuracy_comparison.png")
        plt.close()

    pruning = []
    for path in Path(args.experiments_dir).glob("*/pruning_statistics_*.csv"):
        if path.stat().st_size:
            pruning.append(pd.read_csv(path))
    if pruning:
        pdf = pd.concat(pruning)
        summary = pdf.groupby(["setting", "split"], as_index=False).agg(
            avg_nodes_before=("nodes_before", "mean"),
            avg_nodes_after=("nodes_after", "mean"),
            avg_pruning_ratio=("pruning_ratio", "mean"),
            parse_failure_rate=("parse_failed", "mean"),
        )
        summary.to_csv(results_dir / "pruning_statistics.csv", index=False)
        ax = summary.plot.bar(x="setting", y="avg_pruning_ratio", legend=False, ylim=(0, 1), title="Pruning Ratio")
        ax.set_ylabel("Average pruning ratio")
        plt.tight_layout()
        plt.savefig(plots_dir / "pruning_ratio.png")
        plt.close()


if __name__ == "__main__":
    main()
