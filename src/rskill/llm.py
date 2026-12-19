"""OpenAI-compatible LLM client with multi-key round-robin pool, (model, prompt, sample_id) cache, and CostLedger."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence


class LLMTransportError(RuntimeError):
    """Raised when an HTTP/API request fails after retries (never scored as F1=0)."""


class BudgetExceededError(RuntimeError):
    """Raised before issuing a live API request if the hard call cap would be exceeded."""


@dataclass
class LLMResponse:
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    error: str = ""
    cached: bool = False
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0
    retries: int = 0
    finish_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LLMResponse:
        return cls(
            ok=bool(d.get("ok", True)),
            data=dict(d.get("data") or {}),
            raw=str(d.get("raw", "")),
            error=str(d.get("error", "")),
            cached=bool(d.get("cached", False)),
            model=str(d.get("model", "")),
            usage=dict(d.get("usage") or {}),
            elapsed=float(d.get("elapsed", 0.0)),
            retries=int(d.get("retries", 0)),
            finish_reason=str(d.get("finish_reason", "")),
        )


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """Parse a JSON object from raw LLM text, allowing fenced JSON blocks."""
    t = (text or "").strip()
    if not t:
        return None, "empty"
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj, "complete"
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj, "fenced"
        except Exception:
            pass
    i, j = t.find("{"), t.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(t[i : j + 1])
            if isinstance(obj, dict):
                return obj, "extracted"
        except Exception:
            pass
    return None, "invalid_json"


def load_env_file(path: str | Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a local .env file without mutating os.environ or logging values."""
    out: dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        return out
    for raw in p.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def parse_api_keys(raw_value: str) -> list[str]:
    """Split comma/semicolon/whitespace-separated API key strings cleanly."""
    return [k.strip() for k in re.split(r"[,;\s]+", str(raw_value or "")) if k.strip()]


class APIKeyPool:
    """Thread-safe round-robin API key pool with rate-limit/error cooldown rotation.

    Security invariant: never exposes plaintext keys in repr, logs, or stats.
    """

    def __init__(self, keys: Sequence[str] = ()) -> None:
        self._keys: tuple[str, ...] = tuple(str(k).strip() for k in keys if str(k).strip())
        self._lock = threading.Lock()
        self._cursor: int = 0
        self._cooldown_until: list[float] = [0.0] * len(self._keys)
        self._usage_by_slot: list[int] = [0] * len(self._keys)
        self._errors_by_slot: list[int] = [0] * len(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        return f"APIKeyPool(n_keys={len(self._keys)})"

    def acquire(self) -> tuple[int, str]:
        """Return `(slot_index, api_key)` using round-robin, skipping keys in cooldown."""
        if not self._keys:
            return -1, ""
        with self._lock:
            n = len(self._keys)
            now = time.monotonic()
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if self._cooldown_until[idx] <= now:
                    self._cursor = (idx + 1) % n
                    self._usage_by_slot[idx] += 1
                    return idx, self._keys[idx]
            # All keys are in cooldown: pick the one whose cooldown expires earliest
            idx = min(range(n), key=lambda i: self._cooldown_until[i])
            self._cursor = (idx + 1) % n
            self._usage_by_slot[idx] += 1
            return idx, self._keys[idx]

    def mark_error(self, slot_index: int, cooldown_seconds: float = 10.0) -> None:
        if slot_index < 0 or slot_index >= len(self._keys):
            return
        with self._lock:
            self._errors_by_slot[slot_index] += 1
            self._cooldown_until[slot_index] = max(
                self._cooldown_until[slot_index],
                time.monotonic() + max(0.0, float(cooldown_seconds)),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "n_keys": len(self._keys),
                "usage_by_slot": {f"key_{i}": c for i, c in enumerate(self._usage_by_slot)},
                "errors_by_slot": {f"key_{i}": c for i, c in enumerate(self._errors_by_slot)},
            }


class CostLedger:
    """Thread-safe per-method LLM call, token, retry, and latency accounting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_method: dict[str, dict[str, Any]] = {}

    def _slot(self, method: str) -> dict[str, Any]:
        return self._by_method.setdefault(
            method,
            {
                "calls": 0,
                "live_calls": 0,
                "cache_hits": 0,
                "retries": 0,
                "errors": 0,
                "truncated_calls": 0,
                "finish_reasons": {},
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "elapsed_seconds": 0.0,
            },
        )

    def record(
        self,
        method: str,
        *,
        cached: bool,
        ok: bool,
        retries: int = 0,
        usage: dict[str, Any] | None = None,
        elapsed: float = 0.0,
        finish_reason: str = "",
    ) -> None:
        u = usage or {}
        pt = int(u.get("prompt_tokens", 0) or 0)
        ct = int(u.get("completion_tokens", 0) or 0)
        tt = int(u.get("total_tokens", pt + ct) or (pt + ct))
        fr = str(finish_reason or "").strip().lower()
        with self._lock:
            s = self._slot(method)
            s["calls"] += 1
            if cached:
                s["cache_hits"] += 1
            else:
                s["live_calls"] += 1
            s["retries"] += int(retries)
            if not ok:
                s["errors"] += 1
            if fr == "length":
                s["truncated_calls"] += 1
            if fr:
                s["finish_reasons"][fr] = int(s["finish_reasons"].get(fr, 0)) + 1
            s["prompt_tokens"] += pt
            s["completion_tokens"] += ct
            s["total_tokens"] += tt
            s["elapsed_seconds"] += float(elapsed)

    def total_live_calls(self) -> int:
        with self._lock:
            return sum(int(s["live_calls"]) for s in self._by_method.values())

    def total_calls(self) -> int:
        with self._lock:
            return sum(int(s["calls"]) for s in self._by_method.values())

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_m = {
                k: {**v, "finish_reasons": dict(v.get("finish_reasons") or {})}
                for k, v in self._by_method.items()
            }
        fr_totals: dict[str, int] = {}
        for v in by_m.values():
            for fk, fc in (v.get("finish_reasons") or {}).items():
                fr_totals[fk] = fr_totals.get(fk, 0) + int(fc)
        total_calls = sum(v["calls"] for v in by_m.values())
        trunc_calls = sum(v.get("truncated_calls", 0) for v in by_m.values())
        totals = {
            "calls": total_calls,
            "live_calls": sum(v["live_calls"] for v in by_m.values()),
            "cache_hits": sum(v["cache_hits"] for v in by_m.values()),
            "retries": sum(v["retries"] for v in by_m.values()),
            "errors": sum(v["errors"] for v in by_m.values()),
            "truncated_calls": trunc_calls,
            "truncation_rate": round(trunc_calls / float(total_calls), 6) if total_calls > 0 else 0.0,
            "finish_reasons": fr_totals,
            "prompt_tokens": sum(v["prompt_tokens"] for v in by_m.values()),
            "completion_tokens": sum(v["completion_tokens"] for v in by_m.values()),
            "total_tokens": sum(v["total_tokens"] for v in by_m.values()),
            "elapsed_seconds": round(sum(v["elapsed_seconds"] for v in by_m.values()), 3),
        }
        return {"by_method": by_m, "totals": totals}


class RSkillLLMClient:
    """OpenAI-compatible client with multi-key round-robin pool and `(model, prompt, sample_id)` cache."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:3425/v1",
        model: str = "workbuddy-ai/deepseek-v4.1-flash",
        api_key_env: str = "DEEPSEEK_API_KEY",
        api_keys: Sequence[str] | None = None,
        env_file: str | Path | None = None,
        cache_path: str | Path = "runs/rskill_llm_cache.sqlite",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: int = 120,
        max_retries: int = 3,
        rate_limit_cooldown: float = 15.0,
        max_live_calls: int | None = None,
        extra_body: dict[str, Any] | None = None,
        ledger: CostLedger | None = None,
        transport: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.rate_limit_cooldown = float(rate_limit_cooldown)
        self.max_live_calls = max_live_calls
        self.extra_body: dict[str, Any] = dict(extra_body or {})
        self.ledger = ledger or CostLedger()
        self._transport = transport
        self._lock = threading.RLock()
        self._live_calls_made = 0

        resolved_keys: list[str] = []
        if api_keys is not None:
            resolved_keys = [str(k).strip() for k in api_keys if str(k).strip()]
        else:
            env_val = os.environ.get(api_key_env, "")
            if not env_val and env_file is not None:
                env_val = load_env_file(env_file).get(api_key_env, "")
            resolved_keys = parse_api_keys(env_val)
        self.key_pool = APIKeyPool(resolved_keys)

        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(cache_path), timeout=60.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=60000")
        self._conn.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.commit()

    def __repr__(self) -> str:
        return f"RSkillLLMClient(base_url={self.base_url!r}, model={self.model!r}, keys={self.key_pool!r})"

    @staticmethod
    def make_cache_key(model: str, prompt: list[dict[str, str]], sample_id: str) -> str:
        """Deterministic cache key strictly over `(model, prompt, sample_id)`."""
        blob = json.dumps(
            {
                "model": str(model),
                "prompt": prompt,
                "sample_id": str(sample_id),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _http_post(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "OpenAI/Python 1.50.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
        host = urllib.parse.urlparse(url).hostname
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_transport(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        if self._transport is None:
            return self._http_post(payload, api_key)
        # Support both transport(payload) and transport(payload, api_key)
        try:
            return self._transport(payload, api_key)
        except TypeError:
            return self._transport(payload)

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "default",
        sample_id: str | None = None,
        sample_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        sid = str(sample_id if sample_id is not None else (sample_key if sample_key is not None else "0"))
        temp = self.temperature if temperature is None else float(temperature)
        mtok = self.max_tokens if max_tokens is None else int(max_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtok,
        }
        if self.extra_body:
            payload.update(self.extra_body)
        if extra_body:
            payload.update(extra_body)
        ckey = self.make_cache_key(self.model, messages, sid)
        with self._lock:
            row = self._conn.execute("SELECT value FROM responses WHERE key = ?", (ckey,)).fetchone()
            if row is not None:
                res = LLMResponse.from_dict(json.loads(row[0]))
                res.cached = True
                self.ledger.record(
                    task,
                    cached=True,
                    ok=res.ok,
                    retries=0,
                    usage=res.usage,
                    elapsed=0.0,
                    finish_reason=res.finish_reason,
                )
                return res

        t0 = time.monotonic()
        retries_used = 0
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            with self._lock:
                if self.max_live_calls is not None and self._live_calls_made >= self.max_live_calls:
                    raise BudgetExceededError(
                        f"Hard live LLM call budget exceeded ({self._live_calls_made}/{self.max_live_calls})"
                    )
                self._live_calls_made += 1
            slot_idx, api_key = self.key_pool.acquire()
            try:
                raw_resp = self._call_transport(payload, api_key)
                choice = raw_resp["choices"][0]
                content = str(choice["message"].get("content") or "")
                finish_reason = str(choice.get("finish_reason") or "")
                usage = dict(raw_resp.get("usage") or {})
                model_used = str(raw_resp.get("model") or self.model)
                obj, status = parse_json_object(content)
                elapsed = time.monotonic() - t0
                res = LLMResponse(
                    ok=(obj is not None),
                    data=obj if obj is not None else {},
                    raw=content,
                    error="" if obj is not None else status,
                    cached=False,
                    model=model_used,
                    usage=usage,
                    elapsed=elapsed,
                    retries=retries_used,
                    finish_reason=finish_reason,
                )
                with self._lock:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO responses (key, value) VALUES (?, ?)",
                        (ckey, json.dumps(res.to_dict(), ensure_ascii=False)),
                    )
                    self._conn.commit()
                self.ledger.record(
                    task,
                    cached=False,
                    ok=res.ok,
                    retries=retries_used,
                    usage=usage,
                    elapsed=elapsed,
                    finish_reason=finish_reason,
                )
                return res
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, KeyError, json.JSONDecodeError, RuntimeError) as exc:
                if isinstance(exc, BudgetExceededError):
                    raise
                last_err = exc
                retries_used += 1
                self.key_pool.mark_error(slot_idx, cooldown_seconds=self.rate_limit_cooldown)
                if attempt < self.max_retries:
                    # Only sleep when all keys are exhausted or single-key mode; otherwise rotate immediately
                    if len(self.key_pool) <= 1 or attempt >= len(self.key_pool):
                        is_429 = isinstance(exc, urllib.error.HTTPError) and getattr(exc, "code", None) == 429
                        base_wait = 3.0 * (1.8**attempt) if is_429 else 1.5 * (2**attempt)
                        time.sleep(min(25.0 if is_429 else 8.0, base_wait))
                else:
                    self.ledger.record(task, cached=False, ok=False, retries=retries_used, usage={}, elapsed=time.monotonic() - t0)
                    raise LLMTransportError(f"LLM transport failed after {retries_used} attempts: {type(exc).__name__}") from exc
        raise LLMTransportError(f"LLM transport failed: {type(last_err).__name__ if last_err else 'unknown'}")

    def close(self) -> None:
        self._conn.close()


class MockRSkillLLM:
    """Deterministic offline LLM backend for unit tests (zero network)."""

    def __init__(
        self,
        handler: Callable[[list[dict[str, str]], str, str], dict[str, Any]] | None = None,
        *,
        ledger: CostLedger | None = None,
        max_live_calls: int | None = None,
    ) -> None:
        self.handler = handler
        self.ledger = ledger or CostLedger()
        self.max_live_calls = max_live_calls
        self.model = "mock-rskill-llm"
        self.calls: list[dict[str, Any]] = []

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        task: str = "default",
        sample_id: str | None = None,
        sample_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        sid = str(sample_id if sample_id is not None else (sample_key if sample_key is not None else "0"))
        if self.max_live_calls is not None and len(self.calls) >= self.max_live_calls:
            raise BudgetExceededError(f"Mock hard call budget exceeded ({len(self.calls)}/{self.max_live_calls})")
        self.calls.append({"task": task, "sample_id": sid, "messages": messages})
        if self.handler is not None:
            data = self.handler(messages, task, sid)
        elif task.startswith("rationale_judge"):
            data = {"equivalent": True, "score": 0.8, "matched_gold_count": 1, "reason": "mock equivalent"}
        else:
            data = {
                "syndrome": ["脾虚湿困证"],
                "treatment": ["健脾祛湿"],
                "formula": ["参苓白术散"],
                "herbs": ["茯苓", "白术", "甘草", "陈皮", "党参"],
            }
        raw = json.dumps(data, ensure_ascii=False)
        usage = {
            "prompt_tokens": sum(len(m.get("content", "")) for m in messages),
            "completion_tokens": len(raw),
            "total_tokens": sum(len(m.get("content", "")) for m in messages) + len(raw),
        }
        self.ledger.record(task, cached=False, ok=True, retries=0, usage=usage, elapsed=0.001, finish_reason="stop")
        return LLMResponse(
            ok=True,
            data=data,
            raw=raw,
            cached=False,
            model=self.model,
            usage=usage,
            elapsed=0.001,
            finish_reason="stop",
        )
