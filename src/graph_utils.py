from __future__ import annotations

import random
import re
from collections import deque

from .schemas import ChoiceGraph, GraphEdge, GraphNode


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


def prune_graph(graph: ChoiceGraph, keep_node_ids: set[str]) -> ChoiceGraph:
    keep = keep_node_ids | graph.mandatory_node_ids
    nodes = [node for node in graph.nodes if node.node_id in keep]
    node_ids = {node.node_id for node in nodes}
    edges = [edge for edge in graph.edges if edge.source in node_ids and edge.target in node_ids]
    metadata = dict(graph.metadata)
    metadata.update({"pre_prune_nodes": graph.node_count, "pre_prune_edges": graph.edge_count})
    return ChoiceGraph(
        sample_id=graph.sample_id,
        choice_label=graph.choice_label,
        choice_text=graph.choice_text,
        nodes=nodes,
        edges=edges,
        mandatory_node_ids=set(graph.mandatory_node_ids) & node_ids,
        metadata=metadata,
    )


def top_scored_node_ids(graph: ChoiceGraph, k: int) -> set[str]:
    if k <= 0:
        return set()
    ranked = sorted(graph.nodes, key=lambda n: n.score, reverse=True)
    return {node.node_id for node in ranked[:k]}


def lexical_relevance(question: str, choice_text: str, node: GraphNode) -> float:
    context = tokenize(question) | tokenize(choice_text)
    node_tokens = tokenize(node.name)
    if not node_tokens:
        return 0.0
    overlap = len(context & node_tokens) / len(node_tokens)
    score_bonus = max(0.0, min(1.0, node.score))
    type_bonus = 0.2 if node.node_type in {"question", "answer"} else 0.0
    return overlap + 0.25 * score_bonus + type_bonus


def shortest_question_answer_distance(graph: ChoiceGraph) -> int | None:
    question_nodes = {n.node_id for n in graph.nodes if n.node_type == "question"}
    answer_nodes = {n.node_id for n in graph.nodes if n.node_type == "answer"}
    if not question_nodes or not answer_nodes:
        return None
    adj: dict[str, set[str]] = {}
    for edge in graph.edges:
        adj.setdefault(edge.source, set()).add(edge.target)
        adj.setdefault(edge.target, set()).add(edge.source)
    queue = deque([(node_id, 0) for node_id in question_nodes])
    seen = set(question_nodes)
    while queue:
        node_id, dist = queue.popleft()
        if node_id in answer_nodes:
            return dist
        for nxt in adj.get(node_id, set()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def inject_noise_nodes(
    graph: ChoiceGraph,
    vocab: list[str],
    noise_level: float,
    seed: int = 0,
) -> ChoiceGraph:
    if noise_level <= 0:
        return graph
    rng = random.Random(seed)
    add_count = max(1, int(round(graph.node_count * noise_level)))
    existing = {node.node_id for node in graph.nodes}
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    for _ in range(add_count):
        idx = rng.randrange(len(vocab))
        while str(idx) in existing:
            idx = rng.randrange(len(vocab))
        node_id = str(idx)
        existing.add(node_id)
        nodes.append(GraphNode(node_id=node_id, name=vocab[idx], node_type="noise", score=0.0))
        if graph.nodes:
            anchor = rng.choice(graph.nodes).node_id
            edges.append(GraphEdge(source=anchor, target=node_id, relation="injected_noise", weight=0.1))
    metadata = dict(graph.metadata)
    metadata["injected_noise_level"] = noise_level
    metadata["injected_noise_nodes"] = add_count
    return ChoiceGraph(
        sample_id=graph.sample_id,
        choice_label=graph.choice_label,
        choice_text=graph.choice_text,
        nodes=nodes,
        edges=edges,
        mandatory_node_ids=set(graph.mandatory_node_ids),
        metadata=metadata,
    )
