from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from .load_data import load_grounded_rows, load_statement_samples, load_vocab
from .schemas import ChoiceGraph, GraphEdge, GraphNode, QASample


class QAGNNAdapter:
    """Adapter for QA-GNN MedQA-USMLE preprocessed files.

    The graph pickle is a list of question-answer subgraphs. Each entry has
    keys such as adj, concepts, qmask, amask, and cid2score. Loading requires
    scipy because adj is stored as a scipy sparse matrix.
    """

    def __init__(self, data_root: str | Path, dataset: str = "medqa_usmle", kg: str = "ddb") -> None:
        self.data_root = Path(data_root)
        self.dataset = dataset
        self.kg = kg
        self.dataset_dir = self.data_root / dataset
        self.kg_dir = self.data_root / kg
        self.vocab = load_vocab(self.kg_dir / "vocab.txt")

    def paths(self, split: str) -> dict[str, Path]:
        return {
            "statement": self.dataset_dir / "statement" / f"{split}.statement.jsonl",
            "grounded": self.dataset_dir / "grounded" / f"{split}.grounded.jsonl",
            "graph": self.dataset_dir / "graph" / f"{split}.graph.adj.pk",
        }

    def load_samples(self, split: str, max_samples: int | None = None) -> list[QASample]:
        return load_statement_samples(self.paths(split)["statement"], max_samples=max_samples)

    def load_grounded(self, split: str, max_samples: int | None = None) -> list[dict]:
        return load_grounded_rows(self.paths(split)["grounded"], max_samples=max_samples)

    def load_raw_graph_entries(self, split: str, max_samples: int | None = None, num_choices: int = 4) -> list[dict]:
        limit = None if max_samples is None else max_samples * num_choices
        with self.paths(split)["graph"].open("rb") as f:
            entries = pickle.load(f)
        return entries if limit is None else entries[:limit]

    def concept_name(self, concept_id: int | str) -> str:
        idx = int(concept_id)
        if 0 <= idx < len(self.vocab):
            return self.vocab[idx]
        return f"concept_{concept_id}"

    def to_choice_graphs(
        self,
        samples: list[QASample],
        graph_entries: list[dict],
        grounded_rows: list[dict] | None = None,
    ) -> dict[str, list[ChoiceGraph]]:
        by_sample: dict[str, list[ChoiceGraph]] = {}
        row_idx = 0
        for sample in samples:
            graphs = []
            for choice in sample.choices:
                entry = graph_entries[row_idx]
                grounded = grounded_rows[row_idx] if grounded_rows else None
                graphs.append(self._entry_to_choice_graph(sample, choice.label, choice.text, entry, grounded, row_idx))
                row_idx += 1
            by_sample[sample.sample_id] = graphs
        return by_sample

    def _entry_to_choice_graph(
        self,
        sample: QASample,
        choice_label: str,
        choice_text: str,
        entry: dict[str, Any],
        grounded: dict[str, Any] | None,
        row_idx: int,
    ) -> ChoiceGraph:
        concepts = [int(c) for c in entry["concepts"]]
        qmask = list(entry.get("qmask", [False] * len(concepts)))
        amask = list(entry.get("amask", [False] * len(concepts)))
        raw_cid2score = entry.get("cid2score") or {}
        cid2score = {str(k): float(v) for k, v in raw_cid2score.items()}

        nodes: list[GraphNode] = []
        mandatory: set[str] = set()
        for local_idx, cid in enumerate(concepts):
            cid_str = str(cid)
            if local_idx < len(qmask) and bool(qmask[local_idx]):
                node_type = "question"
                mandatory.add(cid_str)
            elif local_idx < len(amask) and bool(amask[local_idx]):
                node_type = "answer"
                mandatory.add(cid_str)
            else:
                node_type = "other"
            nodes.append(
                GraphNode(
                    node_id=cid_str,
                    name=self.concept_name(cid),
                    node_type=node_type,
                    score=cid2score.get(cid_str, 0.0),
                    metadata={"local_idx": local_idx},
                )
            )

        edges = self._edges_from_adj(entry.get("adj"), concepts)
        metadata = {
            "qagnn_row_idx": row_idx,
            "grounded": grounded or {},
            "raw_node_count": len(concepts),
            "raw_edge_count": len(edges),
        }
        return ChoiceGraph(
            sample_id=sample.sample_id,
            choice_label=choice_label,
            choice_text=choice_text,
            nodes=nodes,
            edges=edges,
            mandatory_node_ids=mandatory,
            metadata=metadata,
        )

    def _edges_from_adj(self, adj: Any, concepts: list[int]) -> list[GraphEdge]:
        if adj is None:
            return []
        coo = adj.tocoo() if hasattr(adj, "tocoo") else adj
        rows = getattr(coo, "row", [])
        cols = getattr(coo, "col", [])
        data = getattr(coo, "data", [1.0] * len(rows))
        edges: list[GraphEdge] = []
        n = len(concepts)
        for r, c, weight in zip(rows, cols, data):
            # QA-GNN adjacency can encode relation blocks. We keep local node
            # connectivity by reducing indices modulo the number of concepts.
            src_idx = int(r) % n
            dst_idx = int(c) % n
            if src_idx == dst_idx:
                continue
            edges.append(
                GraphEdge(
                    source=str(concepts[src_idx]),
                    target=str(concepts[dst_idx]),
                    relation="qagnn_adj",
                    weight=float(weight) if isinstance(weight, (int, float)) else 1.0,
                )
            )
        return edges


def load_qagnn_choice_graphs(
    data_root: str | Path,
    split: str,
    max_samples: int | None = None,
    dataset: str = "medqa_usmle",
    kg: str = "ddb",
) -> tuple[list[QASample], dict[str, list[ChoiceGraph]]]:
    adapter = QAGNNAdapter(data_root=data_root, dataset=dataset, kg=kg)
    samples = adapter.load_samples(split, max_samples=max_samples)
    grounded = adapter.load_grounded(split, max_samples=max_samples)
    entries = adapter.load_raw_graph_entries(split, max_samples=max_samples)
    return samples, adapter.to_choice_graphs(samples, entries, grounded)
