from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .schemas import AnswerChoice, QASample


def read_jsonl(path: str | Path) -> Iterable[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_statement_samples(path: str | Path, max_samples: int | None = None) -> list[QASample]:
    samples: list[QASample] = []
    for row in read_jsonl(path):
        question = row["question"]
        choices = [AnswerChoice(label=c["label"], text=c["text"]) for c in question["choices"]]
        samples.append(
            QASample(
                sample_id=row["id"],
                question=question["stem"],
                choices=choices,
                answer_key=row.get("answerKey"),
            )
        )
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def load_grounded_rows(path: str | Path, max_samples: int | None = None, num_choices: int = 4) -> list[dict]:
    limit = None if max_samples is None else max_samples * num_choices
    rows = []
    for row in read_jsonl(path):
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows


def load_vocab(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]
