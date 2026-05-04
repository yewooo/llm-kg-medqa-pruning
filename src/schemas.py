from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AnswerChoice:
    label: str
    text: str


@dataclass
class QASample:
    sample_id: str
    question: str
    choices: list[AnswerChoice]
    answer_key: str | None = None


@dataclass
class GraphNode:
    node_id: str
    name: str
    node_type: str = "other"
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str = "related_to"
    weight: float = 1.0


@dataclass
class ChoiceGraph:
    sample_id: str
    choice_label: str
    choice_text: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    mandatory_node_ids: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)


@dataclass
class PruningDecision:
    node_id: str
    relevance_score: float
    reason: str = ""


@dataclass
class PruningResult:
    graph: ChoiceGraph
    decisions: list[PruningDecision]
    input_tokens: int = 0
    output_tokens: int = 0
    parse_failed: bool = False
    raw_response_path: str | None = None


@dataclass
class Prediction:
    sample_id: str
    predicted_label: str
    scores: dict[str, float]
    answer_key: str | None = None

    @property
    def correct(self) -> bool | None:
        if self.answer_key is None:
            return None
        return self.predicted_label == self.answer_key
