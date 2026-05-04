from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import load_config
from .graph_utils import prune_graph, top_scored_node_ids
from .llm_pruner import LLMPruner
from .qagnn_adapter import QAGNNAdapter
from .qagnn_baseline import evaluate_predictions, predict_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=["llm_v1_basic", "llm_v2_optimized"], required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--thresholds", default="0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.7")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = load_config()
    prompt_versions = {
        "llm_v1_basic": "v1_basic",
        "llm_v2_optimized": "v2_optimized",
    }
    prompt_version = prompt_versions[args.setting]
    thresholds = [float(x) for x in args.thresholds.split(",")]
    data_cfg = config["data"]
    adapter = QAGNNAdapter(data_cfg["root"], data_cfg["dataset"], data_cfg["kg"])
    samples = adapter.load_samples(args.split, max_samples=args.max_samples)
    grounded = adapter.load_grounded(args.split, max_samples=args.max_samples)
    entries = adapter.load_raw_graph_entries(args.split, max_samples=args.max_samples)
    graphs_by_sample = adapter.to_choice_graphs(samples, entries, grounded)

    parser_pruner = LLMPruner(
        mode="gemini",
        model=config["llm"]["model"],
        prompt_version=prompt_version,
        threshold=0.0,
        max_nodes_per_prompt=int(config["pruning"]["max_nodes_per_prompt"]),
        raw_log_dir=config["llm"]["raw_log_dir"],
    )

    rows = []
    for threshold in thresholds:
        predictions = []
        prune_ratios = []
        parse_failed = 0
        total_graphs = 0
        for sample in samples:
            pruned_graphs = []
            for graph in graphs_by_sample[sample.sample_id]:
                total_graphs += 1
                raw_path = Path(config["llm"]["raw_log_dir"]) / f"{sample.sample_id}_{graph.choice_label}_{prompt_version}.json"
                if not raw_path.exists():
                    raise FileNotFoundError(f"Missing cached raw response: {raw_path}")
                raw = json.loads(raw_path.read_text(encoding="utf-8"))["raw_response"]
                decisions, failed = parser_pruner._parse_or_fallback(raw, sample, graph)
                parse_failed += int(failed)
                keep = {d.node_id for d in decisions if d.relevance_score >= threshold}
                keep |= graph.mandatory_node_ids
                keep |= top_scored_node_ids(graph, int(config["pruning"].get("keep_top_cid2score", 3)))
                pruned = prune_graph(graph, keep)
                prune_ratios.append(1.0 - pruned.node_count / max(1, graph.node_count))
                pruned_graphs.append(pruned)
            predictions.append(predict_sample(sample, pruned_graphs))
        metrics = evaluate_predictions(predictions)
        rows.append(
            {
                "setting": args.setting,
                "split": args.split,
                "max_samples": args.max_samples,
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "avg_pruning_ratio": sum(prune_ratios) / len(prune_ratios),
                "parse_failure_rate": parse_failed / max(1, total_graphs),
            }
        )

    out = Path(args.out or f"results/{args.setting}_threshold_sweep.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
