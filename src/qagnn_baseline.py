from __future__ import annotations

from .graph_utils import lexical_relevance, shortest_question_answer_distance
from .schemas import ChoiceGraph, Prediction, QASample


def score_choice_graph(sample: QASample, graph: ChoiceGraph, distance_weight: float = 0.15) -> float:
    node_score = sum(lexical_relevance(sample.question, graph.choice_text, node) for node in graph.nodes)
    node_score /= max(1, len(graph.nodes))

    qa_distance = shortest_question_answer_distance(graph)
    distance_score = 0.0 if qa_distance is None else 1.0 / (1.0 + qa_distance)

    answer_entity_bonus = 0.3 if any(node.node_type == "answer" for node in graph.nodes) else 0.0
    return node_score + distance_weight * distance_score + answer_entity_bonus


def predict_sample(sample: QASample, graphs: list[ChoiceGraph]) -> Prediction:
    scores = {graph.choice_label: score_choice_graph(sample, graph) for graph in graphs}
    predicted_label = max(scores, key=scores.get)
    return Prediction(
        sample_id=sample.sample_id,
        predicted_label=predicted_label,
        scores=scores,
        answer_key=sample.answer_key,
    )


def evaluate_predictions(predictions: list[Prediction]) -> dict[str, float]:
    labeled = [pred for pred in predictions if pred.correct is not None]
    accuracy = sum(bool(pred.correct) for pred in labeled) / max(1, len(labeled))
    return {"num_samples": float(len(predictions)), "accuracy": accuracy}
