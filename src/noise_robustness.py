from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from .config import load_config
from .graph_utils import inject_noise_nodes
from .llm_pruner import LLMPruner
from .qagnn_adapter import QAGNNAdapter
from .qagnn_baseline import evaluate_predictions, predict_sample


def run_noise_level(config: dict, noise_level: float, max_samples: int) -> list[dict]:
    data_cfg = config["data"]
    llm_cfg = config["llm"]
    prune_cfg = config["pruning"]
    adapter = QAGNNAdapter(data_cfg["root"], data_cfg["dataset"], data_cfg["kg"])
    split = data_cfg["split"]
    samples = adapter.load_samples(split, max_samples=max_samples)
    grounded = adapter.load_grounded(split, max_samples=max_samples)
    entries = adapter.load_raw_graph_entries(split, max_samples=max_samples)
    graphs_by_sample = adapter.to_choice_graphs(samples, entries, grounded)

    noisy_by_sample = {}
    for sample in samples:
        noisy_by_sample[sample.sample_id] = [
            inject_noise_nodes(
                graph,
                adapter.vocab,
                noise_level=noise_level,
                seed=hash((sample.sample_id, graph.choice_label, noise_level)) % (2**31),
            )
            for graph in graphs_by_sample[sample.sample_id]
        ]

    baseline_predictions = [predict_sample(sample, noisy_by_sample[sample.sample_id]) for sample in samples]
    baseline_metrics = evaluate_predictions(baseline_predictions)

    pruner = LLMPruner(
        mode=llm_cfg["mode"],
        model=llm_cfg["model"],
        prompt_version="v2_optimized",
        threshold=0.25,
        max_nodes_per_prompt=int(prune_cfg["max_nodes_per_prompt"]),
        raw_log_dir=Path(llm_cfg["raw_log_dir"]).with_name(f"llm_raw_noise_{noise_level:g}"),
        max_retries=int(llm_cfg["max_retries"]),
        request_timeout=int(llm_cfg.get("request_timeout", 180)),
        sleep_seconds=float(llm_cfg.get("sleep_seconds", 0.0)),
        use_cache=bool(llm_cfg.get("use_cache", True)),
        fallback_on_error=bool(llm_cfg.get("fallback_on_error", True)),
        keep_top_cid2score=int(prune_cfg.get("keep_top_cid2score", 3)),
    )
    pruned_predictions = []
    pruning_ratios = []
    parse_failures = 0
    mandatory_failures = 0
    total_graphs = 0
    for sample in tqdm(samples, desc=f"noise={noise_level:g}", unit="sample"):
        pruned_graphs = []
        for graph in noisy_by_sample[sample.sample_id]:
            total_graphs += 1
            result = pruner.prune(sample, graph)
            pruned_graphs.append(result.graph)
            pruning_ratios.append(1.0 - result.graph.node_count / max(1, graph.node_count))
            parse_failures += int(result.parse_failed)
            mandatory_failures += int(len(result.graph.mandatory_node_ids) != len(graph.mandatory_node_ids))
        pruned_predictions.append(predict_sample(sample, pruned_graphs))
    pruned_metrics = evaluate_predictions(pruned_predictions)

    return [
        {
            "setting": "baseline_noisy",
            "split": split,
            "max_samples": max_samples,
            "noise_level": noise_level,
            "accuracy": baseline_metrics["accuracy"],
            "avg_pruning_ratio": 0.0,
            "parse_failure_rate": 0.0,
            "mandatory_failure_rate": 0.0,
        },
        {
            "setting": "v2_pruned_noisy",
            "split": split,
            "max_samples": max_samples,
            "noise_level": noise_level,
            "accuracy": pruned_metrics["accuracy"],
            "avg_pruning_ratio": sum(pruning_ratios) / max(1, len(pruning_ratios)),
            "parse_failure_rate": parse_failures / max(1, total_graphs),
            "mandatory_failure_rate": mandatory_failures / max(1, total_graphs),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--levels", default="0.0,0.1,0.2,0.3")
    parser.add_argument("--out", default="results/noise_robustness.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    levels = [float(x) for x in args.levels.split(",")]
    rows = []
    for level in levels:
        rows.extend(run_noise_level(config, level, args.max_samples))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
