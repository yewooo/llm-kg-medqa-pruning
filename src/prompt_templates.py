from __future__ import annotations

import json

from .schemas import ChoiceGraph, QASample


def compact_nodes(graph: ChoiceGraph, max_nodes: int) -> list[dict[str, str]]:
    ranked = sorted(graph.nodes, key=lambda n: (n.node_type in {"question", "answer"}, n.score), reverse=True)
    return [
        {"id": node.node_id, "name": node.name, "type": node.node_type}
        for node in ranked[:max_nodes]
    ]


def build_prompt(version: str, sample: QASample, graph: ChoiceGraph, max_nodes: int = 80) -> str:
    if version == "v2_optimized":
        return build_v2_optimized_prompt(sample, graph, max_nodes)
    return build_v1_basic_prompt(sample, graph, max_nodes)


def build_v1_basic_prompt(sample: QASample, graph: ChoiceGraph, max_nodes: int) -> str:
    choices = "; ".join(f"{c.label}. {c.text}" for c in sample.choices)
    nodes = compact_nodes(graph, max_nodes)
    return (
        "You are helping prune a medical knowledge graph for question answering.\n"
        "Score each candidate node by semantic relevance to the clinical question and answer choices.\n"
        "Use scores from 0.0 to 1.0. Return only valid JSON.\n\n"
        f"Question: {sample.question}\n"
        f"Answer choices: {choices}\n"
        f"Current answer choice: {graph.choice_label}. {graph.choice_text}\n"
        f"Candidate nodes JSON: {json.dumps(nodes, ensure_ascii=False)}\n\n"
        "Output format:\n"
        '{"nodes":[{"node_id":"...","relevance_score":0.0,"reason":"short explanation"}]}'
    )


def build_v2_optimized_prompt(sample: QASample, graph: ChoiceGraph, max_nodes: int) -> str:
    choices = " | ".join(f"{c.label}:{c.text}" for c in sample.choices)
    nodes = compact_nodes(graph, max_nodes)
    return (
        "Score medical knowledge graph nodes for relevance to this QA item. JSON only.\n"
        "Goal: identify nodes that should be kept for graph reasoning.\n"
        "First judge relevance to the clinical question, then consider support for the current choice.\n"
        "Question evidence nodes should receive similar scores across choices; answer-specific nodes may score higher when they support the current choice.\n"
        "Scale:\n"
        "1.0 = direct clinical concept (disease, drug, biomarker, mechanism)\n"
        "0.7 = strong evidence or causal relation\n"
        "0.5 = useful intermediate concept\n"
        "0.2 = weakly related or generic\n"
        "0.0 = irrelevant\n"
        "Use short clinical phrases (3-8 words).\n"
        "Only use node_id from the provided Nodes. Do not create new nodes.\n"
        f"Q: {sample.question}\n"
        f"Choices: {choices}\n"
        f"Current: {graph.choice_label}:{graph.choice_text}\n"
        f"Nodes: {json.dumps(nodes, separators=(',', ':'), ensure_ascii=False)}\n"
        'JSON schema: {"nodes":[{"node_id":string,"relevance_score":number,"reason":string}]}'
    )
