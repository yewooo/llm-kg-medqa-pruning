from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm

from .config import load_config
from .llm_pruner import LLMPruner
from .qagnn_adapter import QAGNNAdapter
from .qagnn_baseline import evaluate_predictions, predict_sample
from .schemas import ChoiceGraph, PruningResult


SETTINGS = {
    "baseline": {"pruning": {"enabled": False}},
    "llm_v1_basic": {"pruning": {"enabled": True, "prompt_version": "v1_basic"}},
    "llm_v2_optimized": {"pruning": {"enabled": True, "prompt_version": "v2_optimized", "threshold": 0.25}},
}


def apply_setting(config: dict, setting: str) -> dict:
    if setting not in SETTINGS:
        raise ValueError(f"Unknown setting {setting}. Choose from {sorted(SETTINGS)}")
    config = json.loads(json.dumps(config))
    config["experiment"]["setting"] = setting
    for section, values in SETTINGS[setting].items():
        config.setdefault(section, {}).update(values)
    return config


def run_setting(config: dict) -> dict:
    data_cfg = config["data"]
    exp_cfg = config["experiment"]
    prune_cfg = config["pruning"]
    llm_cfg = config["llm"]

    setting = exp_cfg["setting"]
    out_dir = Path(exp_cfg["output_dir"]) / setting
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = QAGNNAdapter(data_cfg["root"], data_cfg["dataset"], data_cfg["kg"])
    split = data_cfg["split"]
    max_samples = data_cfg.get("max_samples")
    samples = adapter.load_samples(split, max_samples=max_samples)
    grounded = adapter.load_grounded(split, max_samples=max_samples)
    raw_entries = adapter.load_raw_graph_entries(split, max_samples=max_samples)
    graphs_by_sample = adapter.to_choice_graphs(samples, raw_entries, grounded)

    pruner = None
    if prune_cfg.get("enabled"):
        pruner = LLMPruner(
            mode=llm_cfg["mode"],
            model=llm_cfg["model"],
            prompt_version=prune_cfg["prompt_version"],
            threshold=float(prune_cfg["threshold"]),
            max_nodes_per_prompt=int(prune_cfg["max_nodes_per_prompt"]),
            raw_log_dir=llm_cfg["raw_log_dir"],
            max_retries=int(llm_cfg["max_retries"]),
            request_timeout=int(llm_cfg.get("request_timeout", 180)),
            sleep_seconds=float(llm_cfg.get("sleep_seconds", 0.0)),
            use_cache=bool(llm_cfg.get("use_cache", True)),
            fallback_on_error=bool(llm_cfg.get("fallback_on_error", True)),
            keep_top_cid2score=int(prune_cfg.get("keep_top_cid2score", 3)),
        )

    predictions = []
    pruning_rows = []
    token_rows = []
    for sample in tqdm(samples, desc=f"{setting}:{split}", unit="sample"):
        graphs: list[ChoiceGraph] = []
        for graph in graphs_by_sample[sample.sample_id]:
            before_nodes = graph.node_count
            before_edges = graph.edge_count
            result: PruningResult | None = pruner.prune(sample, graph) if pruner else None
            final_graph = result.graph if result else graph
            graphs.append(final_graph)
            pruning_rows.append(
                {
                    "setting": setting,
                    "split": split,
                    "sample_id": sample.sample_id,
                    "choice_label": graph.choice_label,
                    "nodes_before": before_nodes,
                    "nodes_after": final_graph.node_count,
                    "edges_before": before_edges,
                    "edges_after": final_graph.edge_count,
                    "pruning_ratio": 1.0 - final_graph.node_count / max(1, before_nodes),
                    "mandatory_retained": len(final_graph.mandatory_node_ids) == len(graph.mandatory_node_ids),
                    "parse_failed": bool(result.parse_failed) if result else False,
                }
            )
            if result:
                token_rows.append(
                    {
                        "setting": setting,
                        "split": split,
                        "sample_id": sample.sample_id,
                        "choice_label": graph.choice_label,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                    }
                )
        predictions.append(predict_sample(sample, graphs))

    metrics = evaluate_predictions(predictions)
    metrics.update({"setting": setting, "split": split})
    write_predictions(out_dir / f"predictions_{split}.csv", predictions)
    write_rows(out_dir / f"pruning_statistics_{split}.csv", pruning_rows)
    write_rows(out_dir / f"token_usage_{split}.csv", token_rows)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def write_predictions(path: Path, predictions) -> None:
    rows = [
        {
            "sample_id": pred.sample_id,
            "predicted_label": pred.predicted_label,
            "answer_key": pred.answer_key,
            "correct": pred.correct,
            "scores": json.dumps(pred.scores),
        }
        for pred in predictions
    ]
    write_rows(path, rows)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--setting", choices=sorted(SETTINGS), default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    setting = args.setting or config["experiment"]["setting"]
    config = apply_setting(config, setting)
    if args.split:
        config["data"]["split"] = args.split
    if args.max_samples is not None:
        config["data"]["max_samples"] = None if args.max_samples <= 0 else args.max_samples

    metrics = run_setting(config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
