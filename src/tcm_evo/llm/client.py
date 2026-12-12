from __future__ import annotations

import copy
import json
import math
import os
import random
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from ..io import canonical_json, digest


class LLMTransportError(RuntimeError):
    """No completed model response: callers must abort without scoring or committing."""


@dataclass
class JSONResult:
    data: dict = field(default_factory=dict)
    ok: bool = True
    error: str = ""
    raw: str = ""
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> JSONResult:
        return cls(**value)


def strict_json(raw: str) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonfinite JSON number: {value}")

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")

    def check(item):
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite JSON number")
        if isinstance(item, dict):
            for child in item.values():
                check(child)
        if isinstance(item, list):
            for child in item:
                check(child)
    check(value)
    return value


class LLMClient:
    def __init__(self, cfg, cache_path: str | Path, transport: Callable | None = None):
        self.cfg, self.transport = copy.deepcopy(cfg), transport or self._http
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.cache = sqlite3.connect(str(cache_path), check_same_thread=False)
        self.cache.execute("PRAGMA journal_mode=WAL")
        self.cache.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.cache.execute("CREATE TABLE IF NOT EXISTS accounting (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        self.cache.commit()
        self.lock = threading.RLock()
        self.sem = threading.BoundedSemaphore(max(1, int(getattr(cfg, "workers", 4))))
        self._cooldown_until = 0.0
        self._last_dispatch = 0.0
        self._pace_until = 0.0
        self.usage = {"requests": 0, "cache_hits": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "estimated_cost": 0.0}
        previous = self.cache.execute("SELECT value FROM accounting WHERE id = 1").fetchone()
        if previous:
            self.usage.update(json.loads(previous[0]))

    def _save_usage(self) -> None:
        self.cache.execute("INSERT OR REPLACE INTO accounting VALUES (1, ?)", (canonical_json(self.usage),))
        self.cache.commit()

    def _http(self, payload: dict) -> dict:
        key = os.environ.get(self.cfg.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        request = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
        host = urllib.parse.urlparse(url).hostname
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.cfg.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        with urllib.request.urlopen(request, timeout=self.cfg.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _record_usage(self, usage: dict) -> None:
        with self.lock:
            self.usage["requests"] += 1
            self.usage["prompt_tokens"] += max(0, int(usage.get("prompt_tokens", 0)))
            self.usage["completion_tokens"] += max(0, int(usage.get("completion_tokens", 0)))
            self.usage["estimated_cost"] = (
                self.usage["prompt_tokens"] * self.cfg.input_cost_per_million
                + self.usage["completion_tokens"] * self.cfg.output_cost_per_million) / 1_000_000
            self._save_usage()

    def chat_json(self, messages: list[dict], *, temperature: float = 0.0,
                  sample_key: str, task: str = "") -> JSONResult:
        payload = {"model": self.cfg.model, "messages": messages, "temperature": temperature,
                   "max_tokens": self.cfg.max_tokens}
        effort = getattr(self.cfg, "reasoning_effort", None)
        if effort:
            payload["reasoning_effort"] = effort
        if getattr(self.cfg, "json_mode", False):
            payload["response_format"] = {"type": "json_object"}
        # Slot identity is part of the cache key: high-temperature draws never collapse.
        key = digest({"protocol": 1, "base_url": self.cfg.base_url,
                      "payload": payload, "sample_key": sample_key, "task": task})
        with self.lock:
            cached = self.cache.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
            if cached:
                self.usage["cache_hits"] += 1
                self._save_usage()
                return JSONResult.from_dict(json.loads(cached[0]))
        result = None
        is_live = self.transport == self._http
        for attempt in range(self.cfg.retries + 1):
            retry_payload = dict(payload)
            if attempt:
                retry_payload["messages"] = messages + [{"role": "user", "content":
                    "只输出一个完整且精简的 JSON 对象，不要 Markdown，不要多余字段。"}]
            if is_live:
                while True:
                    with self.lock:
                        now = time.monotonic()
                        gap = 1.2 if now < self._pace_until else 0.25
                        next_ok = max(self._cooldown_until, self._last_dispatch + gap)
                        if now >= next_ok:
                            self._last_dispatch = now
                            break
                        wait_cd = next_ok - now
                    time.sleep(min(wait_cd, 2.0))
            try:
                with self.sem:
                    response = self.transport(retry_payload)
                choice = response["choices"][0]
                raw = choice["message"].get("content")
                finish_reason = choice.get("finish_reason")
                if raw is None and choice["message"].get("refusal"):
                    raw = ""
                if not isinstance(raw, str):
                    raise ValueError("missing response content")
            except (OSError, TimeoutError, urllib.error.URLError, ValueError, KeyError, IndexError, TypeError) as exc:
                if attempt == self.cfg.retries:
                    raise LLMTransportError(f"LLM request failed ({type(exc).__name__}); case not committed") from exc
                if not is_live:
                    time.sleep(min(0.05 * 2 ** attempt, 0.2))
                elif isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    retry_after = 0.0
                    if exc.headers and exc.headers.get("Retry-After"):
                        try:
                            retry_after = float(exc.headers.get("Retry-After"))
                        except ValueError:
                            retry_after = 0.0
                    delay = max(retry_after, min(2.5 * (2 ** attempt), 30.0)) + random.uniform(0.3, 1.2)
                    with self.lock:
                        now = time.monotonic()
                        self._cooldown_until = max(self._cooldown_until, now + delay)
                        self._pace_until = max(self._pace_until, now + 60.0)
                    time.sleep(delay)
                else:
                    delay = min(1.0 * (2 ** attempt), 16.0) + random.uniform(0.1, 0.6)
                    time.sleep(delay)
                continue
            usage = response.get("usage") or {}
            self._record_usage(usage)
            try:
                if finish_reason == "length":
                    raise ValueError("truncated")
                if finish_reason not in {None, "stop"}:
                    raise ValueError(f"finish_reason:{finish_reason}")
                cleaned = raw.strip()
                if getattr(self.cfg, "strip_fences", True) and cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    if len(lines) >= 2 and lines[-1].strip() == "```":
                        cleaned = "\n".join(lines[1:-1]).strip()
                result = JSONResult(strict_json(cleaned), raw=raw, usage=usage)
                break
            except (ValueError, TypeError) as exc:
                result = JSONResult(ok=False, error=str(exc), raw=raw, usage=usage)
        if result is None:
            raise LLMTransportError("no model response")
        with self.lock:
            self.cache.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, canonical_json(result.to_dict())))
            self.cache.commit()
        return result

    def map(self, fn: Callable, items, *, workers: int | None = None, desc: str = "") -> list:
        with ThreadPoolExecutor(max_workers=workers or self.cfg.workers) as pool:
            return list(pool.map(fn, items))

    def usage_snapshot(self) -> dict:
        with self.lock:
            return dict(self.usage)

    def close(self) -> None:
        with self.lock:
            self.cache.close()
