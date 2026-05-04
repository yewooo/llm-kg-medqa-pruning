from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .graph_utils import lexical_relevance, prune_graph, top_scored_node_ids
from .prompt_templates import build_prompt
from .schemas import ChoiceGraph, PruningDecision, PruningResult, QASample


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def rough_token_count(text: str) -> int:
    return max(1, len(text) // 4)


class LLMPruner:
    def __init__(
        self,
        mode: str = "mock",
        model: str = "gpt-3.5-turbo",
        prompt_version: str = "v1_basic",
        threshold: float = 0.45,
        max_nodes_per_prompt: int = 80,
        raw_log_dir: str | Path = "logs/llm_raw",
        max_retries: int = 3,
        request_timeout: int = 180,
        sleep_seconds: float = 0.0,
        use_cache: bool = True,
        fallback_on_error: bool = True,
        keep_top_cid2score: int = 3,
    ) -> None:
        self.mode = mode
        self.model = model
        self.prompt_version = prompt_version
        self.threshold = threshold
        self.max_nodes_per_prompt = max_nodes_per_prompt
        self.raw_log_dir = Path(raw_log_dir)
        self.max_retries = max_retries
        self.request_timeout = request_timeout
        self.sleep_seconds = sleep_seconds
        self.use_cache = use_cache
        self.fallback_on_error = fallback_on_error
        self.keep_top_cid2score = keep_top_cid2score
        self.raw_log_dir.mkdir(parents=True, exist_ok=True)

    def prune(self, sample: QASample, graph: ChoiceGraph) -> PruningResult:
        prompt = build_prompt(self.prompt_version, sample, graph, self.max_nodes_per_prompt)
        raw_path = self._raw_path(sample.sample_id, graph.choice_label)
        cached = self._read_cached(raw_path, prompt) if self.use_cache else None
        api_failed = False
        if cached is not None:
            raw = cached
        else:
            try:
                raw = self._call(prompt, sample.sample_id, graph.choice_label)
            except Exception as exc:
                if not self.fallback_on_error:
                    raise
                api_failed = True
                raw = json.dumps({"error": str(exc), "nodes": []})
            if self.sleep_seconds > 0:
                time.sleep(self.sleep_seconds)
        raw_path = self._write_raw(sample.sample_id, graph.choice_label, prompt, raw, api_failed=api_failed)
        decisions, parse_failed = self._parse_or_fallback(raw, sample, graph)
        parse_failed = parse_failed or api_failed
        keep = {
            decision.node_id
            for decision in decisions
            if decision.relevance_score >= self.threshold
        }
        keep |= graph.mandatory_node_ids
        keep |= top_scored_node_ids(graph, self.keep_top_cid2score)
        pruned = prune_graph(graph, keep)
        return PruningResult(
            graph=pruned,
            decisions=decisions,
            input_tokens=rough_token_count(prompt),
            output_tokens=rough_token_count(raw),
            parse_failed=parse_failed,
            raw_response_path=str(raw_path),
        )

    def _call(self, prompt: str, sample_id: str, choice_label: str) -> str:
        if self.mode == "mock":
            return self._mock_response(prompt)
        if self.mode == "gemini":
            return self._gemini_response(prompt)
        if self.mode != "openai":
            raise ValueError(f"Unsupported LLM mode: {self.mode}")
        return self._openai_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        match = re.search(r"(?:Candidate nodes JSON|Nodes):\s*(\[.*?\])\s*(?:\n|JSON schema|Output)", prompt, re.DOTALL)
        nodes: list[dict[str, Any]] = []
        if match:
            try:
                nodes = json.loads(match.group(1))
            except json.JSONDecodeError:
                nodes = []
        scored = []
        prompt_tokens = set(re.findall(r"[a-z0-9]+", prompt.lower()))
        for node in nodes:
            name_tokens = set(re.findall(r"[a-z0-9]+", str(node.get("name", "")).lower()))
            overlap = len(prompt_tokens & name_tokens) / max(1, len(name_tokens))
            type_bonus = 0.25 if node.get("type") in {"question", "answer"} else 0.0
            score = min(1.0, overlap + type_bonus)
            scored.append(
                {
                    "node_id": str(node.get("id")),
                    "relevance_score": round(score, 3),
                    "reason": "mock lexical relevance score",
                }
            )
        return json.dumps({"nodes": scored})

    def _openai_response(self, prompt: str) -> str:
        from openai import OpenAI

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set; use llm.mode=mock for offline runs.")
        client = OpenAI()
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_error = exc
                time.sleep(2**attempt)
        raise RuntimeError(f"OpenAI call failed after retries: {last_error}")

    def _gemini_response(self, prompt: str) -> str:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set; use llm.mode=mock for offline runs.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        schema = {
            "type": "OBJECT",
            "properties": {
                "nodes": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "node_id": {"type": "STRING"},
                            "relevance_score": {"type": "NUMBER"},
                            "reason": {"type": "STRING"},
                        },
                        "required": ["node_id", "relevance_score", "reason"],
                    },
                }
            },
            "required": ["nodes"],
        }
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        payload = json.dumps(body).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                url,
                data=payload,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                    obj = json.loads(response.read().decode("utf-8"))
                return obj["candidates"][0]["content"]["parts"][0]["text"]
            except (
                TimeoutError,
                socket.timeout,
                urllib.error.URLError,
                urllib.error.HTTPError,
                KeyError,
                IndexError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                retry_after = 0.0
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    retry_after_header = exc.headers.get("Retry-After")
                    try:
                        retry_after = float(retry_after_header) if retry_after_header else 60.0
                    except ValueError:
                        retry_after = 60.0
                time.sleep(max(retry_after, 2**attempt))
        raise RuntimeError(f"Gemini call failed after retries: {last_error}")

    def _parse_or_fallback(
        self,
        raw: str,
        sample: QASample,
        graph: ChoiceGraph,
    ) -> tuple[list[PruningDecision], bool]:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            match = JSON_RE.search(raw)
            if not match:
                return self._fallback_decisions(sample, graph), True
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                return self._fallback_decisions(sample, graph), True
        decisions = []
        for row in obj.get("nodes", []):
            try:
                decisions.append(
                    PruningDecision(
                        node_id=str(row["node_id"]),
                        relevance_score=max(0.0, min(1.0, float(row["relevance_score"]))),
                        reason=str(row.get("reason", "")),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        if not decisions:
            return self._fallback_decisions(sample, graph), True
        return decisions, False

    def _fallback_decisions(self, sample: QASample, graph: ChoiceGraph) -> list[PruningDecision]:
        return [
            PruningDecision(
                node_id=node.node_id,
                relevance_score=max(0.0, min(1.0, lexical_relevance(sample.question, graph.choice_text, node))),
                reason="fallback lexical relevance",
            )
            for node in graph.nodes[: self.max_nodes_per_prompt]
        ]

    def _raw_path(self, sample_id: str, choice_label: str) -> Path:
        return self.raw_log_dir / f"{sample_id}_{choice_label}_{self.prompt_version}.json"

    def _read_cached(self, path: Path, prompt: str) -> str | None:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if payload.get("prompt") != prompt:
            return None
        if payload.get("mode") != self.mode or payload.get("model") != self.model:
            return None
        raw = payload.get("raw_response")
        return raw if isinstance(raw, str) and raw else None

    def _write_raw(self, sample_id: str, choice_label: str, prompt: str, raw: str, api_failed: bool = False) -> Path:
        path = self._raw_path(sample_id, choice_label)
        payload = {
            "sample_id": sample_id,
            "choice_label": choice_label,
            "mode": self.mode,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "api_failed": api_failed,
            "prompt": prompt,
            "raw_response": raw,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
