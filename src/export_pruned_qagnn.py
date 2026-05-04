from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy import sparse
from tqdm import tqdm

from .config import load_config
from .load_data import load_statement_samples
from .qagnn_adapter import QAGNNAdapter


def filter_relation_block_adj(adj, keep_local: list[int], num_nodes: int):
    """Filter QA-GNN sparse adjacency while preserving relation blocks.

    QA-GNN stores adjacency as relation blocks over local concept indices. Row
    and column indices can exceed num_nodes, so we map them through modulo
    num_nodes for keep/drop decisions and remap the local node component.
    """
    if adj is None:
        return None
    coo = adj.tocoo()
    keep_set = set(keep_local)
    old_to_new = {old: new for new, old in enumerate(keep_local)}
    new_n = len(keep_local)
    rows = []
    cols = []
    data = []
    for r, c, value in zip(coo.row, coo.col, coo.data):
        r = int(r)
        c = int(c)
        r_local = r % num_nodes
        c_local = c % num_nodes
        if r_local not in keep_set or c_local not in keep_set:
            continue
        r_block = r // num_nodes
        c_block = c // num_nodes
        rows.append(r_block * new_n + old_to_new[r_local])
        cols.append(c_block * new_n + old_to_new[c_local])
        data.append(value)
    shape = (coo.shape[0] // num_nodes * new_n, coo.shape[1] // num_nodes * new_n)
    return sparse.coo_matrix((data, (rows, cols)), shape=shape)


def parse_scores(raw_response: str) -> dict[str, float]:
    obj = json.loads(raw_response)
    return {
        str(row["node_id"]): max(0.0, min(1.0, float(row["relevance_score"])))
        for row in obj.get("nodes", [])
        if "node_id" in row and "relevance_score" in row
    }


def export_pruned(config_path: str, split: str, setting: str, max_samples: int, out_path: str) -> None:
    config = load_config(config_path)
    prompt_version = "v1_basic" if setting == "llm_v1_basic" else "v2_optimized"
    threshold = 0.45 if setting == "llm_v1_basic" else 0.25
    raw_log_dir = Path(config["llm"]["raw_log_dir"])
    adapter = QAGNNAdapter(config["data"]["root"], config["data"]["dataset"], config["data"]["kg"])
    paths = adapter.paths(split)
    samples = load_statement_samples(paths["statement"], max_samples=max_samples)
    with paths["graph"].open("rb") as f:
        entries = pickle.load(f)
    entries = entries[: max_samples * 4]

    pruned_entries = []
    row_idx = 0
    for sample in tqdm(samples, desc=f"export {setting}", unit="sample"):
        for choice in sample.choices:
            entry = entries[row_idx]
            concepts = np.asarray(entry["concepts"])
            qmask = np.asarray(entry.get("qmask", np.zeros(len(concepts), dtype=bool))).astype(bool)
            amask = np.asarray(entry.get("amask", np.zeros(len(concepts), dtype=bool))).astype(bool)
            raw_path = raw_log_dir / f"{sample.sample_id}_{choice.label}_{prompt_version}.json"
            scores = parse_scores(json.loads(raw_path.read_text(encoding="utf-8"))["raw_response"])
            keep_local = []
            for local_idx, cid in enumerate(concepts):
                cid_str = str(int(cid))
                mandatory = bool(qmask[local_idx]) or bool(amask[local_idx])
                if mandatory or scores.get(cid_str, 0.0) >= threshold:
                    keep_local.append(local_idx)
            if not keep_local:
                keep_local = list(range(len(concepts)))

            new_entry = dict(entry)
            new_entry["concepts"] = concepts[keep_local]
            new_entry["qmask"] = qmask[keep_local]
            new_entry["amask"] = amask[keep_local]
            raw_cid2score = entry.get("cid2score") or {}
            new_entry["cid2score"] = {
                k: v for k, v in raw_cid2score.items() if str(k) in {str(int(concepts[i])) for i in keep_local}
            }
            new_entry["adj"] = filter_relation_block_adj(entry.get("adj"), keep_local, len(concepts))
            pruned_entries.append(new_entry)
            row_idx += 1

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(pruned_entries, f)
    print(f"wrote {len(pruned_entries)} entries to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--setting", choices=["llm_v1_basic", "llm_v2_optimized"], default="llm_v2_optimized")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--out", default="results/pruned_graphs/dev.v2.pruned.graph.adj.pk")
    args = parser.parse_args()
    export_pruned(args.config, args.split, args.setting, args.max_samples, args.out)


if __name__ == "__main__":
    main()
