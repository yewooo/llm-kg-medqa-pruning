from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments-dir", default="experiments")
    parser.add_argument("--out", default="results/token_cost_comparison.csv")
    args = parser.parse_args()

    rows = []
    for path in Path(args.experiments_dir).glob("*/token_usage_*.csv"):
        if path.stat().st_size == 0:
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        rows.append(
            {
                "setting": df["setting"].iloc[0],
                "split": df["split"].iloc[0],
                "avg_input_tokens": df["input_tokens"].mean(),
                "avg_output_tokens": df["output_tokens"].mean(),
                "total_tokens": (df["input_tokens"] + df["output_tokens"]).sum(),
            }
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
