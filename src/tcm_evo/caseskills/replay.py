"""Deterministic replay of model outputs, keyed by the exact prompts and sampling settings."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..io import atomic_text, digest, read_json
from ..llm.client import JSONResult, LLMTransportError
from .agent import MODEL, URL


def request_key(messages, task, sample_key, temperature):
    payload = {"model": MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": 8192, "reasoning_effort": "none"}
    return digest({"protocol": 1, "base_url": URL, "payload": payload,
                   "sample_key": sample_key, "task": task})


def compact(cache: Path, out: Path, *additional: Path):
    """Export only parsed, schema-checked generated text from a dedicated experiment cache."""
    responses = {}
    for path in (cache, *additional):
        for key, value in contents(path).items():
            if key in responses and responses[key] != value:
                raise ValueError("conflicting model replies")
            responses[key] = value
    lines = [json.dumps(k, ensure_ascii=False) + ":" +
             json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for k, v in sorted(responses.items())]
    atomic_text(out, "{\n" + ",\n".join(lines) + "\n}\n")


def contents(cache):
    schema = {"skills": {"lesson", "evidence", "rank", "center", "errors", "brief", "rich", "cut", "text", "draft", "choice",
                         "side", "field", "value"},
              "rules": {"when", "why", "keep", "also"}}
    db = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        responses = {}
        for key, value in db.execute("SELECT key,value FROM responses ORDER BY key"):
            response = json.loads(value)
            fields = response["data"]
            if not response["ok"]:
                responses[key] = None
                continue
            category, = fields
            items = fields[category]
            if category == "rank":
                valid = all(isinstance(h, str) and len(h) <= 12 for h in items)
            else:
                valid = category in schema and all(isinstance(r, dict) and r.keys() <= schema[category]
                                                    for r in items)
                for r in items if valid and category == "skills" else []:
                    for branch in ("brief", "rich"):
                        if branch in r and (not isinstance(r[branch], dict) or set(r[branch]) != {
                                "source", "power", "gain", "smooth", "linear", "reciprocal"}):
                            valid = False
            if not valid:
                raise ValueError(f"unexpected generated content in {key}")
            responses[key] = fields
    finally:
        db.close()
    return responses


class Replay:
    """No fallback to a live provider, especially when the cases or feedback differ."""
    def __init__(self, file):
        self.responses = read_json(file)
        self.hits = 0

    def chat_json(self, messages, *, task, sample_key, temperature):
        key = request_key(messages, task, sample_key, temperature)
        if key not in self.responses:
            raise LLMTransportError(f"missing {task} response for prompt hash {key}")
        fields = self.responses[key]
        self.hits += 1
        return JSONResult(fields or {}, ok=fields is not None, raw=json.dumps(fields, ensure_ascii=False))

    def map(self, fn, items):
        return list(map(fn, items))

    def usage_snapshot(self):
        return {"requests": 0, "cache_hits": self.hits}

    def close(self):
        pass
