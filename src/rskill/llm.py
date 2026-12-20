"""OpenAI-compatible LLM client with endpoint-isolated cache, multi-key pool, 429 circuit breaker, and CostLedger."""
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
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ENDPOINT_MAGPIE_WORKBUDDY = "magpie_workbuddy"
ENDPOINT_OPENCODE_GO = "opencode_go"
ENDPOINT_AUTO_DUAL = "auto_dual"
LEGACY_ENDPOINT_LABEL = "magpie_workbuddy (legacy)"

MAGPIE_DEFAULT_BASE_URL = "http://127.0.0.1:3425/v1"
MAGPIE_DEFAULT_MODEL = "workbuddy-ai/deepseek-v4.1-flash"

OPENCODE_GO_DEFAULT_BASE_URL = "https://opencode.ai/zen/go/v1"
OPENCODE_GO_DEFAULT_MODEL = "deepseek-v4.1-flash"
OPENCODE_GO_REQUIRED_URL_SUBSTR = "/zen/go/v1"
DEFAULT_ENDPOINT_CONCURRENCY = {
    ENDPOINT_MAGPIE_WORKBUDDY: 8,
    ENDPOINT_OPENCODE_GO: 4,
}

DEFAULT_LLM_KEYS_ENV_FILE = Path(
    r"C:\Users\yyzy\AppData\Roaming\orca\agy-sessions"
    r"\e8bf3ab651bce20a9a36565f29789f50\brain"
    r"\05ee7953-4667-4780-8d87-05c32da24295\scratch\llm_keys.env"
)

_NON_LLM_METHOD_NAMES = frozenset({"global_freq", "knn_k5", "knn_k10", "knn_voting"})


class LLMTransportError(RuntimeError):
    """Raised when an HTTP/API request fails after retries (never scored as F1=0)."""

    def __init__(self, message: str, *, http_attempts: int = 0) -> None:
        self.http_attempts = max(0, int(http_attempts))
        super().__init__(message)


class BudgetExceededError(RuntimeError):
    """Raised before issuing a live API request if the hard call cap would be exceeded."""


class EndpointQuotaExhaustedError(LLMTransportError):
    """Raised when an endpoint exhausts quota across all keys (consecutive HTTP 429 circuit breaker)."""

    def __init__(
        self,
        *,
        endpoint_id: str,
        consecutive_429: int,
        completed_cached_calls: int,
        total_live_calls: int,
        keys_tried: int,
        total_keys: int,
        last_error: str,
        http_attempts: int = 0,
    ) -> None:
        self.endpoint_id = str(endpoint_id)
        self.consecutive_429 = int(consecutive_429)
        self.completed_cached_calls = int(completed_cached_calls)
        self.total_live_calls = int(total_live_calls)
        self.keys_tried = int(keys_tried)
        self.total_keys = int(total_keys)
        self.last_error = str(last_error)
        self.http_attempts = max(0, int(http_attempts))
        if self.consecutive_429:
            failure_summary = (
                f"quota exhausted after {self.consecutive_429} consecutive HTTP 429 responses "
                f"across {self.keys_tried}/{self.total_keys} key(s)"
            )
        else:
            failure_summary = "unavailable after transport/API failures"
        super().__init__(
            f"Endpoint '{self.endpoint_id}' {failure_summary} "
            f"(completed_cached_calls={self.completed_cached_calls}, live_calls={self.total_live_calls}). "
            f"Last error: {self.last_error}",
            http_attempts=http_attempts,
        )


class DualEndpointUnavailableError(LLMTransportError):
    """Raised when both routes fail transiently and the caller should pause/resume."""

    def __init__(self, *, last_error: str, total_live_calls: int = 0) -> None:
        self.endpoint_id = ENDPOINT_AUTO_DUAL
        self.consecutive_429 = 0
        self.completed_cached_calls = 0
        self.total_live_calls = int(total_live_calls)
        self.keys_tried = 0
        self.total_keys = 0
        self.last_error = str(last_error)
        super().__init__(
            "All configured endpoints are temporarily unavailable; "
            "request details omitted; resume from the saved checkpoint."
        )


def validate_endpoint_config(
    endpoint_id: str,
    base_url: str,
    model: str,
    *,
    api_key_env: str = "",
) -> None:
    """Enforce hard endpoint safety guardrails (never route opencode_go to /zen/v1, -free, or legacy keys)."""
    ep = str(endpoint_id or "").strip()
    url = str(base_url or "").strip()
    mdl = str(model or "").strip()
    env_name = str(api_key_env or "").strip()
    if ep == ENDPOINT_OPENCODE_GO:
        if OPENCODE_GO_REQUIRED_URL_SUBSTR not in url:
            raise ValueError(
                f"opencode_go endpoint requires base_url containing '{OPENCODE_GO_REQUIRED_URL_SUBSTR}', "
                f"got {url!r} (legacy /zen/v1 is strictly forbidden)"
            )
        if "-free" in mdl.lower():
            raise ValueError(
                f"opencode_go endpoint strictly forbids '-free' models, got {mdl!r}"
            )
        if env_name == "OPENCODE_API_KEYS":
            raise ValueError(
                "opencode_go endpoint strictly forbids legacy OPENCODE_API_KEYS; use OPENCODE_GO_API_KEYS"
            )


def _is_http_429(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError) and getattr(exc, "code", None) == 429:
        return True
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    return bool(re.search(r"\b429\b", str(exc)))


def extract_reasoning_tokens(usage: Mapping[str, Any] | None) -> int:
    """Extract reasoning_tokens from OpenAI-compatible or OpenCode Go usage payload."""
    if not usage:
        return 0
    details = usage.get("completion_tokens_details")
    if isinstance(details, Mapping) and details.get("reasoning_tokens") is not None:
        try:
            return int(details.get("reasoning_tokens") or 0)
        except (TypeError, ValueError):
            pass
    opencode_meta = usage.get("opencode")
    if isinstance(opencode_meta, Mapping):
        oc_tokens = opencode_meta.get("tokens")
        if isinstance(oc_tokens, Mapping) and oc_tokens.get("reasoning") is not None:
            try:
                return int(oc_tokens.get("reasoning") or 0)
            except (TypeError, ValueError):
                pass
    if usage.get("reasoning_tokens") is not None:
        try:
            return int(usage.get("reasoning_tokens") or 0)
        except (TypeError, ValueError):
            pass
    return 0


def summarize_prediction_endpoints(preds: Mapping[str, Any]) -> dict[str, int]:
    """Count predictions by endpoint_id, labeling missing legacy LLM provenance explicitly."""
    counts: dict[str, int] = {}
    for pred in preds.values():
        meta = getattr(pred, "meta", None)
        if meta is None and isinstance(pred, Mapping):
            meta = pred.get("meta")
        meta_d = dict(meta or {})
        ep = str(meta_d.get("endpoint_id") or "").strip()
        if not ep:
            method_name = str(meta_d.get("method") or "").strip()
            if method_name in _NON_LLM_METHOD_NAMES:
                ep = "non_llm"
            else:
                ep = LEGACY_ENDPOINT_LABEL
        counts[ep] = counts.get(ep, 0) + 1
    return counts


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
    endpoint_id: str = ""
    reasoning_content: str = ""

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
            endpoint_id=str(d.get("endpoint_id", "")),
            reasoning_content=str(d.get("reasoning_content", "")),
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


def resolve_endpoint_settings(
    endpoint_id: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_keys: Sequence[str] | None = None,
    env_file: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve endpoint connection settings from os.environ / env_file with hard safety checks.

    Never prints or logs API keys.
    """
    ep = str(endpoint_id or ENDPOINT_MAGPIE_WORKBUDDY).strip()
    env_map = load_env_file(env_file if env_file is not None else DEFAULT_LLM_KEYS_ENV_FILE)

    def _get(var_name: str, default: str = "") -> str:
        val = os.environ.get(var_name, "").strip()
        if val:
            return val
        return str(env_map.get(var_name, default) or default).strip()

    if ep == ENDPOINT_OPENCODE_GO:
        resolved_url = (base_url or _get("OPENCODE_GO_BASE_URL", OPENCODE_GO_DEFAULT_BASE_URL)).rstrip("/")
        resolved_model = model or _get("OPENCODE_GO_MODEL", OPENCODE_GO_DEFAULT_MODEL)
        if api_keys is not None:
            resolved_keys = [str(k).strip() for k in api_keys if str(k).strip()]
        else:
            resolved_keys = parse_api_keys(_get("OPENCODE_GO_API_KEYS", ""))
        validate_endpoint_config(
            ep,
            resolved_url,
            resolved_model,
            api_key_env="OPENCODE_GO_API_KEYS",
        )
        return {
            "endpoint_id": ep,
            "base_url": resolved_url,
            "model": resolved_model,
            "api_key_env": "OPENCODE_GO_API_KEYS",
            "api_keys": resolved_keys,
            "extra_body": {"reasoning_effort": "none"},
        }

    if ep == ENDPOINT_MAGPIE_WORKBUDDY:
        resolved_url = (base_url or MAGPIE_DEFAULT_BASE_URL).rstrip("/")
        resolved_model = model or MAGPIE_DEFAULT_MODEL
        if api_keys is not None:
            resolved_keys = [str(k).strip() for k in api_keys if str(k).strip()]
        else:
            resolved_keys = parse_api_keys(_get("DEEPSEEK_API_KEY", ""))
        return {
            "endpoint_id": ep,
            "base_url": resolved_url,
            "model": resolved_model,
            "api_key_env": "DEEPSEEK_API_KEY",
            "api_keys": resolved_keys,
            "extra_body": {"reasoning_effort": "none"},
        }

    raise ValueError(f"Unsupported endpoint_id: {ep!r}")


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
    """Thread-safe per-method & per-endpoint LLM call, token, retry, and latency accounting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_method: dict[str, dict[str, Any]] = {}
        self._by_endpoint: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _empty_bucket() -> dict[str, Any]:
        return {
            "calls": 0,
            "live_calls": 0,
            "http_attempts": 0,
            "cache_hits": 0,
            "retries": 0,
            "errors": 0,
            "truncated_calls": 0,
            "finish_reasons": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "elapsed_seconds": 0.0,
        }

    def _slot(self, method: str) -> dict[str, Any]:
        s = self._by_method.get(method)
        if s is None:
            s = self._empty_bucket()
            s["endpoints"] = {}
            self._by_method[method] = s
        return s

    def _ep_slot(self, endpoint_id: str) -> dict[str, Any]:
        key = str(endpoint_id or "unknown")
        s = self._by_endpoint.get(key)
        if s is None:
            s = self._empty_bucket()
            self._by_endpoint[key] = s
        return s

    @staticmethod
    def _accumulate(
        bucket: dict[str, Any],
        *,
        cached: bool,
        ok: bool,
        retries: int,
        pt: int,
        ct: int,
        rt: int,
        tt: int,
        elapsed: float,
        fr: str,
        http_attempts: int,
    ) -> None:
        bucket["calls"] += 1
        if cached:
            bucket["cache_hits"] += 1
        else:
            bucket["live_calls"] += 1
        bucket["http_attempts"] += max(0, int(http_attempts))
        bucket["retries"] += int(retries)
        if not ok:
            bucket["errors"] += 1
        if fr == "length":
            bucket["truncated_calls"] += 1
        if fr:
            bucket["finish_reasons"][fr] = int(bucket["finish_reasons"].get(fr, 0)) + 1
        bucket["prompt_tokens"] += pt
        bucket["completion_tokens"] += ct
        bucket["reasoning_tokens"] += rt
        bucket["total_tokens"] += tt
        bucket["elapsed_seconds"] += float(elapsed)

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
        endpoint_id: str = "",
        http_attempts: int | None = None,
    ) -> None:
        u = usage or {}
        pt = int(u.get("prompt_tokens", 0) or 0)
        ct = int(u.get("completion_tokens", 0) or 0)
        rt = extract_reasoning_tokens(u)
        tt = int(u.get("total_tokens", pt + ct) or (pt + ct))
        fr = str(finish_reason or "").strip().lower()
        ep = str(endpoint_id or "").strip() or "unknown"
        attempts = 0 if cached else max(1, int(retries) + 1)
        if http_attempts is not None:
            attempts = max(0, int(http_attempts))
        with self._lock:
            s = self._slot(method)
            self._accumulate(
                s,
                cached=cached,
                ok=ok,
                retries=retries,
                pt=pt,
                ct=ct,
                rt=rt,
                tt=tt,
                elapsed=elapsed,
                fr=fr,
                http_attempts=attempts,
            )
            s["endpoints"][ep] = int(s["endpoints"].get(ep, 0)) + 1

            ep_s = self._ep_slot(ep)
            self._accumulate(
                ep_s,
                cached=cached,
                ok=ok,
                retries=retries,
                pt=pt,
                ct=ct,
                rt=rt,
                tt=tt,
                elapsed=elapsed,
                fr=fr,
                http_attempts=attempts,
            )

    def total_live_calls(self) -> int:
        with self._lock:
            return sum(int(s["live_calls"]) for s in self._by_method.values())

    def total_calls(self) -> int:
        with self._lock:
            return sum(int(s["calls"]) for s in self._by_method.values())

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_m = {
                k: {
                    **v,
                    "finish_reasons": dict(v.get("finish_reasons") or {}),
                    "endpoints": dict(v.get("endpoints") or {}),
                }
                for k, v in self._by_method.items()
            }
            by_ep = {
                k: {
                    **v,
                    "finish_reasons": dict(v.get("finish_reasons") or {}),
                    "elapsed_seconds": round(float(v.get("elapsed_seconds", 0.0)), 3),
                }
                for k, v in self._by_endpoint.items()
            }
        fr_totals: dict[str, int] = {}
        ep_call_totals: dict[str, int] = {}
        for v in by_m.values():
            for fk, fc in (v.get("finish_reasons") or {}).items():
                fr_totals[fk] = fr_totals.get(fk, 0) + int(fc)
            for ek, ec in (v.get("endpoints") or {}).items():
                ep_call_totals[ek] = ep_call_totals.get(ek, 0) + int(ec)
        total_calls = sum(v["calls"] for v in by_m.values())
        trunc_calls = sum(v.get("truncated_calls", 0) for v in by_m.values())
        totals = {
            "calls": total_calls,
            "live_calls": sum(v["live_calls"] for v in by_m.values()),
            "http_attempts": sum(v.get("http_attempts", 0) for v in by_m.values()),
            "cache_hits": sum(v["cache_hits"] for v in by_m.values()),
            "retries": sum(v["retries"] for v in by_m.values()),
            "errors": sum(v["errors"] for v in by_m.values()),
            "truncated_calls": trunc_calls,
            "truncation_rate": round(trunc_calls / float(total_calls), 6) if total_calls > 0 else 0.0,
            "finish_reasons": fr_totals,
            "endpoints": ep_call_totals,
            "prompt_tokens": sum(v["prompt_tokens"] for v in by_m.values()),
            "completion_tokens": sum(v["completion_tokens"] for v in by_m.values()),
            "reasoning_tokens": sum(v.get("reasoning_tokens", 0) for v in by_m.values()),
            "total_tokens": sum(v["total_tokens"] for v in by_m.values()),
            "elapsed_seconds": round(sum(v["elapsed_seconds"] for v in by_m.values()), 3),
        }
        return {"by_method": by_m, "by_endpoint": by_ep, "totals": totals}


class RSkillLLMClient:
    """OpenAI-compatible client with endpoint-isolated cache, multi-key pool, and 429 circuit breaker."""

    def __init__(
        self,
        *,
        endpoint_id: str = ENDPOINT_MAGPIE_WORKBUDDY,
        base_url: str = MAGPIE_DEFAULT_BASE_URL,
        model: str = MAGPIE_DEFAULT_MODEL,
        api_key_env: str = "DEEPSEEK_API_KEY",
        api_keys: Sequence[str] | None = None,
        env_file: str | Path | None = None,
        cache_path: str | Path = "runs/rskill_llm_cache.sqlite",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: int = 120,
        max_retries: int = 3,
        rate_limit_cooldown: float = 15.0,
        consecutive_429_threshold: int = 6,
        retry_backoff_scale: float = 1.0,
        allow_legacy_cache_fallback: bool | None = None,
        max_live_calls: int | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        session_id: str | None = None,
        ledger: CostLedger | None = None,
        transport: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.endpoint_id = str(endpoint_id or ENDPOINT_MAGPIE_WORKBUDDY).strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        validate_endpoint_config(
            self.endpoint_id,
            self.base_url,
            self.model,
            api_key_env=self.api_key_env,
        )
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.rate_limit_cooldown = float(rate_limit_cooldown)
        self.consecutive_429_threshold = max(1, int(consecutive_429_threshold))
        self.retry_backoff_scale = max(0.0, float(retry_backoff_scale))
        if allow_legacy_cache_fallback is None:
            self._allow_legacy_cache_fallback = self.endpoint_id == ENDPOINT_MAGPIE_WORKBUDDY
        else:
            self._allow_legacy_cache_fallback = bool(allow_legacy_cache_fallback)
        self.max_live_calls = max_live_calls
        self.extra_body: dict[str, Any] = dict(extra_body or {})
        self.extra_headers: dict[str, str] = {str(k): str(v) for k, v in (extra_headers or {}).items()}
        if self.endpoint_id == ENDPOINT_OPENCODE_GO and "reasoning_effort" not in self.extra_body:
            self.extra_body["reasoning_effort"] = "none"
        self.cache_path = Path(cache_path)
        self.session_id: str = (
            str(session_id).strip()
            if session_id
            else f"rskill-{self.cache_path.stem}-{uuid.uuid4().hex[:8]}"
        )
        self.ledger = ledger or CostLedger()
        self._transport = transport
        self._lock = threading.RLock()
        self._live_calls_made = 0
        self._completed_cached_calls = 0
        self._consecutive_429 = 0
        self._http_429_total = 0
        self._keys_seen_429_streak: set[int] = set()

        resolved_keys: list[str] = []
        if api_keys is not None:
            resolved_keys = [str(k).strip() for k in api_keys if str(k).strip()]
        else:
            env_val = os.environ.get(api_key_env, "")
            if not env_val and env_file is not None:
                env_val = load_env_file(env_file).get(api_key_env, "")
            resolved_keys = parse_api_keys(env_val)
        self.key_pool = APIKeyPool(resolved_keys)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.cache_path), timeout=60.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=60000")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses ("
            "key TEXT PRIMARY KEY, "
            "value TEXT NOT NULL, "
            "endpoint_id TEXT DEFAULT 'magpie_workbuddy'"
            ")"
        )
        cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(responses)").fetchall()}
        if "endpoint_id" not in cols:
            self._conn.execute("ALTER TABLE responses ADD COLUMN endpoint_id TEXT DEFAULT 'magpie_workbuddy'")
        self._conn.commit()

    @classmethod
    def from_endpoint(
        cls,
        endpoint_id: str,
        *,
        cache_path: str | Path,
        base_url: str | None = None,
        model: str | None = None,
        api_keys: Sequence[str] | None = None,
        env_file: str | Path | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout: int = 180,
        max_retries: int = 8,
        rate_limit_cooldown: float = 12.0,
        consecutive_429_threshold: int = 6,
        retry_backoff_scale: float = 1.0,
        max_live_calls: int | None = None,
        extra_body: dict[str, Any] | None = None,
        ledger: CostLedger | None = None,
        transport: Callable[..., dict[str, Any]] | None = None,
    ) -> RSkillLLMClient:
        settings = resolve_endpoint_settings(
            endpoint_id,
            base_url=base_url,
            model=model,
            api_keys=api_keys,
            env_file=env_file,
        )
        merged_extra = dict(settings.get("extra_body") or {})
        if extra_body:
            merged_extra.update(extra_body)
        return cls(
            endpoint_id=settings["endpoint_id"],
            base_url=settings["base_url"],
            model=settings["model"],
            api_key_env=settings["api_key_env"],
            api_keys=settings["api_keys"],
            cache_path=cache_path,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
            max_retries=max_retries,
            rate_limit_cooldown=rate_limit_cooldown,
            consecutive_429_threshold=consecutive_429_threshold,
            retry_backoff_scale=retry_backoff_scale,
            max_live_calls=max_live_calls,
            extra_body=merged_extra,
            ledger=ledger,
            transport=transport,
        )

    def __repr__(self) -> str:
        return (
            f"RSkillLLMClient(endpoint_id={self.endpoint_id!r}, base_url={self.base_url!r}, "
            f"model={self.model!r}, keys={self.key_pool!r})"
        )

    @property
    def http_429_count(self) -> int:
        with self._lock:
            return int(self._http_429_total)

    @staticmethod
    def make_legacy_cache_key(model: str, prompt: list[dict[str, str]], sample_id: str) -> str:
        """Legacy cache key over `(model, prompt, sample_id)` (for read-only WorkBuddy backward compat)."""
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

    @staticmethod
    def make_cache_key(
        model: str,
        prompt: list[dict[str, str]],
        sample_id: str,
        *,
        endpoint_id: str | None = None,
    ) -> str:
        """Deterministic endpoint-aware cache key over `(endpoint_id, model, prompt, sample_id)`."""
        if not endpoint_id:
            return RSkillLLMClient.make_legacy_cache_key(model, prompt, sample_id)
        blob = json.dumps(
            {
                "endpoint_id": str(endpoint_id),
                "model": str(model),
                "prompt": prompt,
                "sample_id": str(sample_id),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def lookup_cache(
        self,
        messages: list[dict[str, str]],
        *,
        sample_id: str | None = None,
        sample_key: str | None = None,
    ) -> tuple[LLMResponse | None, str]:
        """Inspect cache without issuing a live call. Returns `(response_or_None, hit_mode)`."""
        sid = str(sample_id if sample_id is not None else (sample_key if sample_key is not None else "0"))
        ckey = self.make_cache_key(self.model, messages, sid, endpoint_id=self.endpoint_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT value, endpoint_id FROM responses WHERE key = ?",
                (ckey,),
            ).fetchone()
            if row is not None:
                res = LLMResponse.from_dict(json.loads(row[0]))
                res.cached = True
                if not res.endpoint_id:
                    res.endpoint_id = str(row[1] or self.endpoint_id)
                return res, "endpoint_key"
            if self._allow_legacy_cache_fallback:
                lkey = self.make_legacy_cache_key(self.model, messages, sid)
                lrow = self._conn.execute(
                    "SELECT value, endpoint_id FROM responses WHERE key = ?",
                    (lkey,),
                ).fetchone()
                if lrow is not None:
                    row_ep = str(lrow[1] or "").strip()
                    if row_ep in {"", ENDPOINT_MAGPIE_WORKBUDDY}:
                        res = LLMResponse.from_dict(json.loads(lrow[0]))
                        res.cached = True
                        if not res.endpoint_id:
                            res.endpoint_id = ENDPOINT_MAGPIE_WORKBUDDY
                        return res, "legacy_fallback"
        return None, "miss"

    def _http_post(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        user_agent = (
            "tcm-skill-evo-rskill/1.0"
            if self.endpoint_id == ENDPOINT_OPENCODE_GO
            else "OpenAI/Python 1.50.0"
        )
        headers = {
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        }
        if self.endpoint_id == ENDPOINT_OPENCODE_GO:
            headers["x-opencode-session"] = self.session_id
        if self.extra_headers:
            headers.update(self.extra_headers)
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

        ckey = self.make_cache_key(self.model, messages, sid, endpoint_id=self.endpoint_id)
        cached_res, _ = self.lookup_cache(messages, sample_id=sid)
        if cached_res is not None:
            with self._lock:
                self._completed_cached_calls += 1
            self.ledger.record(
                task,
                cached=True,
                ok=cached_res.ok,
                retries=0,
                usage=cached_res.usage,
                elapsed=0.0,
                finish_reason=cached_res.finish_reason,
                endpoint_id=cached_res.endpoint_id or self.endpoint_id,
                http_attempts=0,
            )
            return cached_res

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
                msg_obj = choice.get("message") or {}
                content = str(msg_obj.get("content") or "")
                reasoning_content = str(
                    msg_obj.get("reasoning_content")
                    or msg_obj.get("reasoning")
                    or ""
                )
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
                    endpoint_id=self.endpoint_id,
                    reasoning_content=reasoning_content,
                )
                with self._lock:
                    self._consecutive_429 = 0
                    self._keys_seen_429_streak.clear()
                    self._completed_cached_calls += 1
                    self._conn.execute(
                        "INSERT OR REPLACE INTO responses (key, value, endpoint_id) VALUES (?, ?, ?)",
                        (ckey, json.dumps(res.to_dict(), ensure_ascii=False), self.endpoint_id),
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
                    endpoint_id=self.endpoint_id,
                    http_attempts=retries_used + 1,
                )
                return res
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                OSError,
                KeyError,
                json.JSONDecodeError,
                RuntimeError,
            ) as exc:
                if isinstance(exc, (BudgetExceededError, EndpointQuotaExhaustedError)):
                    raise
                last_err = exc
                retries_used += 1
                is_429 = _is_http_429(exc)
                self.key_pool.mark_error(slot_idx, cooldown_seconds=self.rate_limit_cooldown)
                if is_429:
                    with self._lock:
                        self._consecutive_429 += 1
                        self._http_429_total += 1
                        if slot_idx >= 0:
                            self._keys_seen_429_streak.add(slot_idx)
                        n_keys = len(self.key_pool)
                        all_keys_tried = (n_keys == 0) or (len(self._keys_seen_429_streak) >= n_keys)
                        if self._consecutive_429 >= self.consecutive_429_threshold and all_keys_tried:
                            err_summary = type(exc).__name__
                            c429 = self._consecutive_429
                            ccached = self._completed_cached_calls
                            clive = self._live_calls_made
                            ktried = len(self._keys_seen_429_streak) if n_keys > 0 else 1
                            ktotal = max(1, n_keys)
                            self.ledger.record(
                                task,
                                cached=False,
                                ok=False,
                                retries=retries_used,
                                usage={},
                                elapsed=time.monotonic() - t0,
                                endpoint_id=self.endpoint_id,
                                http_attempts=retries_used,
                            )
                            raise EndpointQuotaExhaustedError(
                                endpoint_id=self.endpoint_id,
                                consecutive_429=c429,
                                completed_cached_calls=ccached,
                                total_live_calls=clive,
                                keys_tried=ktried,
                                total_keys=ktotal,
                                last_error=err_summary,
                                http_attempts=retries_used,
                            ) from exc
                if isinstance(exc, urllib.error.HTTPError) and getattr(exc, "code", None) in {400, 401, 403, 404}:
                    self.ledger.record(
                        task,
                        cached=False,
                        ok=False,
                        retries=retries_used,
                        usage={},
                        elapsed=time.monotonic() - t0,
                        endpoint_id=self.endpoint_id,
                        http_attempts=retries_used,
                    )
                    raise LLMTransportError(
                        f"Non-retriable HTTP {exc.code} from endpoint '{self.endpoint_id}'; response body omitted",
                        http_attempts=retries_used,
                    ) from exc
                if attempt < self.max_retries:
                    # Only sleep when all keys are exhausted or single-key mode; otherwise rotate immediately
                    if len(self.key_pool) <= 1 or attempt >= len(self.key_pool):
                        base_wait = 3.0 * (1.8**attempt) if is_429 else 1.5 * (2**attempt)
                        wait_sec = min(25.0 if is_429 else 8.0, base_wait) * self.retry_backoff_scale
                        if wait_sec > 0.0:
                            time.sleep(wait_sec)
                else:
                    self.ledger.record(
                        task,
                        cached=False,
                        ok=False,
                        retries=retries_used,
                        usage={},
                        elapsed=time.monotonic() - t0,
                        endpoint_id=self.endpoint_id,
                        http_attempts=retries_used,
                    )
                    raise LLMTransportError(
                        f"LLM transport failed after {retries_used} attempts: {type(exc).__name__}",
                        http_attempts=retries_used,
                    ) from exc
        raise LLMTransportError(f"LLM transport failed: {type(last_err).__name__ if last_err else 'unknown'}")

    def close(self) -> None:
        self._conn.close()

    @property
    def http_attempt_count(self) -> int:
        """Total HTTP attempts made by this client, including retry attempts."""
        with self._lock:
            return self._live_calls_made


@dataclass
class _EndpointLoad:
    limit: int
    in_flight: int = 0
    queued: int = 0
    avg_latency_seconds: float = 1.0
    cooldown_until: float = 0.0
    exhausted: bool = False
    started: int = 0
    completed: int = 0
    successes: int = 0
    failures: int = 0
    cache_hits: int = 0
    http_attempts: int = 0
    total_service_seconds: float = 0.0
    peak_in_flight: int = 0


@dataclass(frozen=True)
class _EndpointLease:
    endpoint_id: str
    started_at: float


class _NoEndpointSlot(RuntimeError):
    def __init__(self, endpoint_ids: Sequence[str]) -> None:
        self.endpoint_ids = tuple(endpoint_ids)
        super().__init__("no healthy endpoint slot")


class _SharedEndpointScheduler:
    """One process-wide admission controller shared by every dual-client instance."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._limits = dict(DEFAULT_ENDPOINT_CONCURRENCY)
        self._states: dict[str, _EndpointLoad] = {}
        self._cooldown_seconds = 2.0
        self._window_started_at = time.monotonic()
        self._total_peak_in_flight = 0

    def _state(self, endpoint_id: str) -> _EndpointLoad:
        ep = str(endpoint_id)
        state = self._states.get(ep)
        if state is None:
            state = _EndpointLoad(limit=max(1, int(self._limits.get(ep, 1))))
            self._states[ep] = state
        return state

    def configure(self, limits: Mapping[str, int] | None) -> None:
        if limits is None:
            return
        with self._condition:
            for endpoint_id, limit in limits.items():
                normalized = str(endpoint_id).strip()
                if not normalized:
                    continue
                value = int(limit)
                if value < 1:
                    raise ValueError("endpoint concurrency limits must be positive")
                self._limits[normalized] = value
                self._state(normalized).limit = value
            self._condition.notify_all()

    def acquire(self, endpoint_ids: Sequence[str]) -> _EndpointLease:
        ordered = tuple(dict.fromkeys(str(ep) for ep in endpoint_ids))
        if not ordered:
            raise _NoEndpointSlot(())
        queued_endpoint: str | None = None
        with self._condition:
            for ep in ordered:
                self._state(ep)
            try:
                while True:
                    now = time.monotonic()
                    healthy = [ep for ep in ordered if not self._state(ep).exhausted]
                    if not healthy:
                        raise _NoEndpointSlot(ordered)
                    ready = [ep for ep in healthy if self._state(ep).cooldown_until <= now]
                    available = [ep for ep in ready if self._state(ep).in_flight < self._state(ep).limit]
                    if available:
                        # A free endpoint is preferred by estimated completion time, then input order.
                        ep = min(
                            available,
                            key=lambda candidate: (
                                self._state(candidate).avg_latency_seconds
                                * (self._state(candidate).in_flight + 1),
                                ordered.index(candidate),
                            ),
                        )
                        if queued_endpoint is not None:
                            self._state(queued_endpoint).queued -= 1
                            queued_endpoint = None
                        state = self._state(ep)
                        state.in_flight += 1
                        state.started += 1
                        state.peak_in_flight = max(state.peak_in_flight, state.in_flight)
                        total_in_flight = sum(item.in_flight for item in self._states.values())
                        self._total_peak_in_flight = max(self._total_peak_in_flight, total_in_flight)
                        return _EndpointLease(ep, time.monotonic())

                    if ready:
                        # Both healthy endpoints are full; queue at the endpoint with the shortest
                        # estimated completion time (service latency x active and queued work).
                        target = min(
                            ready,
                            key=lambda candidate: (
                                self._state(candidate).avg_latency_seconds
                                * (
                                    self._state(candidate).in_flight
                                    + self._state(candidate).queued
                                    + 1
                                ),
                                ordered.index(candidate),
                            ),
                        )
                        if queued_endpoint != target:
                            if queued_endpoint is not None:
                                self._state(queued_endpoint).queued -= 1
                            self._state(target).queued += 1
                            queued_endpoint = target
                        self._condition.wait(timeout=0.5)
                        continue

                    if queued_endpoint is not None:
                        self._state(queued_endpoint).queued -= 1
                        queued_endpoint = None
                    next_ready = min(self._state(ep).cooldown_until for ep in healthy)
                    # Cooldowns are short. Wake periodically as well as on slot release so a
                    # stale clock or notification cannot strand a waiter indefinitely.
                    self._condition.wait(timeout=max(0.01, min(0.5, next_ready - now)))
            finally:
                if queued_endpoint is not None:
                    self._state(queued_endpoint).queued -= 1

    def release(
        self,
        lease: _EndpointLease,
        *,
        error: LLMTransportError | None,
        http_attempts: int,
    ) -> None:
        elapsed = max(0.0, time.monotonic() - lease.started_at)
        with self._condition:
            state = self._state(lease.endpoint_id)
            state.in_flight = max(0, state.in_flight - 1)
            state.completed += 1
            state.total_service_seconds += elapsed
            state.http_attempts += max(0, int(http_attempts))
            state.avg_latency_seconds = 0.8 * state.avg_latency_seconds + 0.2 * max(0.001, elapsed)
            if error is None:
                state.successes += 1
            else:
                state.failures += 1
                if isinstance(error, EndpointQuotaExhaustedError):
                    state.exhausted = True
                else:
                    state.cooldown_until = max(
                        state.cooldown_until,
                        time.monotonic() + self._cooldown_seconds,
                    )
            self._condition.notify_all()

    def all_exhausted(self, endpoint_ids: Sequence[str]) -> bool:
        ordered = tuple(dict.fromkeys(str(ep) for ep in endpoint_ids))
        with self._condition:
            return bool(ordered) and all(self._state(ep).exhausted for ep in ordered)

    def record_cache_hit(self, endpoint_id: str) -> None:
        with self._condition:
            self._state(endpoint_id).cache_hits += 1

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._condition:
            endpoints = {
                ep: {
                    "limit": state.limit,
                    "in_flight": state.in_flight,
                    "queued": state.queued,
                    "avg_latency_seconds": round(state.avg_latency_seconds, 4),
                    "cooldown_remaining_seconds": round(max(0.0, state.cooldown_until - now), 3),
                    "exhausted": state.exhausted,
                    "started": state.started,
                    "completed": state.completed,
                    "successes": state.successes,
                    "failures": state.failures,
                    "cache_hits": state.cache_hits,
                    "http_attempts": state.http_attempts,
                    "total_service_seconds": round(state.total_service_seconds, 3),
                    "peak_in_flight": state.peak_in_flight,
                }
                for ep, state in sorted(self._states.items())
            }
            return {
                "window_seconds": round(max(0.0, now - self._window_started_at), 3),
                "total_in_flight": sum(state.in_flight for state in self._states.values()),
                "total_queued": sum(state.queued for state in self._states.values()),
                "total_started": sum(state.started for state in self._states.values()),
                "total_completed": sum(state.completed for state in self._states.values()),
                "total_successes": sum(state.successes for state in self._states.values()),
                "total_failures": sum(state.failures for state in self._states.values()),
                "total_cache_hits": sum(state.cache_hits for state in self._states.values()),
                "total_http_attempts": sum(state.http_attempts for state in self._states.values()),
                "peak_total_in_flight": self._total_peak_in_flight,
                "endpoints": endpoints,
            }

    def reset_window(self) -> None:
        with self._condition:
            for state in self._states.values():
                state.started = 0
                state.completed = 0
                state.successes = 0
                state.failures = 0
                state.cache_hits = 0
                state.http_attempts = 0
                state.total_service_seconds = 0.0
                state.peak_in_flight = state.in_flight
            self._total_peak_in_flight = sum(state.in_flight for state in self._states.values())
            self._window_started_at = time.monotonic()

    def reset_for_tests(self) -> None:
        with self._condition:
            self._states.clear()
            self._limits = dict(DEFAULT_ENDPOINT_CONCURRENCY)
            self._window_started_at = time.monotonic()
            self._total_peak_in_flight = 0
            self._condition.notify_all()


_SHARED_ENDPOINT_SCHEDULER = _SharedEndpointScheduler()


@dataclass
class _InFlightRouteCall:
    event: threading.Event = field(default_factory=threading.Event)
    response: LLMResponse | None = None
    error: BaseException | None = None


class DualEndpointLLMClient:
    """Shared-capacity WorkBuddy/OpenCode router with cache-first concurrent routing.

    `concurrent` chooses a healthy endpoint by estimated completion time and enforces
    process-wide per-endpoint concurrency limits. `failover` retains ordered primary
    then backup behavior. Both modes keep endpoint cache keys and provenance isolated.
    """

    def __init__(
        self,
        clients: Sequence[RSkillLLMClient],
        *,
        ledger: CostLedger | None = None,
        routing_mode: str = "concurrent",
        concurrency_limits: Mapping[str, int] | None = None,
    ) -> None:
        if not clients:
            raise ValueError("DualEndpointLLMClient requires at least one sub-client")
        self.clients: list[RSkillLLMClient] = list(clients)
        endpoint_ids = [str(cli.endpoint_id) for cli in self.clients]
        if len(set(endpoint_ids)) != len(endpoint_ids):
            raise ValueError("DualEndpointLLMClient requires unique endpoint IDs")
        if any(ep not in {ENDPOINT_MAGPIE_WORKBUDDY, ENDPOINT_OPENCODE_GO} for ep in endpoint_ids):
            raise ValueError("DualEndpointLLMClient only supports calibrated WorkBuddy and OpenCode Go endpoints")
        mode = str(routing_mode).strip().lower()
        if mode not in {"concurrent", "failover"}:
            raise ValueError("routing_mode must be 'concurrent' or 'failover'")
        _SHARED_ENDPOINT_SCHEDULER.configure(concurrency_limits)
        self.routing_mode = mode
        self.ledger = ledger or self.clients[0].ledger
        self.endpoint_id = ENDPOINT_AUTO_DUAL
        self.model = self.clients[0].model
        self._lock = threading.RLock()
        self._failover_disabled: set[str] = set()
        self._inflight: dict[str, _InFlightRouteCall] = {}

    @classmethod
    def routing_snapshot(cls) -> dict[str, Any]:
        return _SHARED_ENDPOINT_SCHEDULER.snapshot()

    @classmethod
    def reset_routing_window(cls) -> None:
        _SHARED_ENDPOINT_SCHEDULER.reset_window()

    @classmethod
    def reset_router_for_tests(cls) -> None:
        _SHARED_ENDPOINT_SCHEDULER.reset_for_tests()

    @staticmethod
    def _route_key(messages: list[dict[str, str]], kwargs: Mapping[str, Any]) -> str:
        sample_id = kwargs.get("sample_id")
        if sample_id is None:
            sample_id = kwargs.get("sample_key")
        request = {
            "messages": messages,
            "task": kwargs.get("task", "default"),
            "sample_id": sample_id,
            "temperature": kwargs.get("temperature"),
            "max_tokens": kwargs.get("max_tokens"),
            "extra_body": kwargs.get("extra_body"),
        }
        blob = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cached_response(self, messages: list[dict[str, str]], kwargs: Mapping[str, Any]) -> LLMResponse | None:
        sid = kwargs.get("sample_id") if kwargs.get("sample_id") is not None else kwargs.get("sample_key")
        for cli in self.clients:
            cached_res, _ = cli.lookup_cache(messages, sample_id=sid)
            if cached_res is not None:
                _SHARED_ENDPOINT_SCHEDULER.record_cache_hit(cli.endpoint_id)
                return cli.chat_json(messages, **dict(kwargs))
        return None

    def _raise_unavailable(
        self,
        failures: Sequence[tuple[str, LLMTransportError]],
        *,
        endpoint_ids: Sequence[str],
    ) -> None:
        if _SHARED_ENDPOINT_SCHEDULER.all_exhausted(endpoint_ids):
            quota_failures = [exc for _, exc in failures if isinstance(exc, EndpointQuotaExhaustedError)]
            raise EndpointQuotaExhaustedError(
                endpoint_id=self.endpoint_id,
                consecutive_429=max((exc.consecutive_429 for exc in quota_failures), default=0),
                completed_cached_calls=sum(exc.completed_cached_calls for exc in quota_failures),
                total_live_calls=self.ledger.total_live_calls(),
                keys_tried=sum(exc.keys_tried for exc in quota_failures),
                total_keys=sum(exc.total_keys for exc in quota_failures),
                last_error="All configured endpoints exhausted quota; response details omitted",
                http_attempts=sum(exc.http_attempts for exc in quota_failures),
            )
        summary = ", ".join(f"{endpoint}={type(exc).__name__}" for endpoint, exc in failures)
        raise DualEndpointUnavailableError(
            last_error=(
                f"No endpoint succeeded ({summary or 'all routes cooling or exhausted'}); "
                "response details omitted"
            ),
            total_live_calls=self.ledger.total_live_calls(),
        )

    def _route_concurrent(self, messages: list[dict[str, str]], kwargs: Mapping[str, Any]) -> LLMResponse:
        endpoint_ids = [cli.endpoint_id for cli in self.clients]
        attempted: set[str] = set()
        failures: list[tuple[str, LLMTransportError]] = []
        while len(attempted) < len(self.clients):
            remaining = [cli.endpoint_id for cli in self.clients if cli.endpoint_id not in attempted]
            try:
                lease = _SHARED_ENDPOINT_SCHEDULER.acquire(remaining)
            except _NoEndpointSlot:
                self._raise_unavailable(failures, endpoint_ids=endpoint_ids)
            cli = next(client for client in self.clients if client.endpoint_id == lease.endpoint_id)
            attempted.add(cli.endpoint_id)
            try:
                result = cli.chat_json(messages, **dict(kwargs))
            except LLMTransportError as exc:
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=exc, http_attempts=exc.http_attempts)
                failures.append((cli.endpoint_id, exc))
            except BaseException:
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=None, http_attempts=0)
                raise
            else:
                attempts = max(0, int(result.retries) + 1) if not result.cached else 0
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=None, http_attempts=attempts)
                return result
        self._raise_unavailable(failures, endpoint_ids=endpoint_ids)
        raise AssertionError("unreachable")

    def _route_failover(self, messages: list[dict[str, str]], kwargs: Mapping[str, Any]) -> LLMResponse:
        failures: list[tuple[str, LLMTransportError]] = []
        for cli in self.clients:
            with self._lock:
                if cli.endpoint_id in self._failover_disabled:
                    continue
            try:
                lease = _SHARED_ENDPOINT_SCHEDULER.acquire([cli.endpoint_id])
            except _NoEndpointSlot:
                continue
            try:
                result = cli.chat_json(messages, **dict(kwargs))
            except LLMTransportError as exc:
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=exc, http_attempts=exc.http_attempts)
                failures.append((cli.endpoint_id, exc))
                with self._lock:
                    self._failover_disabled.add(cli.endpoint_id)
            except BaseException:
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=None, http_attempts=0)
                raise
            else:
                attempts = max(0, int(result.retries) + 1) if not result.cached else 0
                _SHARED_ENDPOINT_SCHEDULER.release(lease, error=None, http_attempts=attempts)
                return result
        self._raise_unavailable(failures, endpoint_ids=[cli.endpoint_id for cli in self.clients])
        raise AssertionError("unreachable")

    def _chat_json_owner(self, messages: list[dict[str, str]], kwargs: Mapping[str, Any]) -> LLMResponse:
        cached = self._cached_response(messages, kwargs)
        if cached is not None:
            return cached
        if self.routing_mode == "failover":
            return self._route_failover(messages, kwargs)
        return self._route_concurrent(messages, kwargs)

    def chat_json(self, messages: list[dict[str, str]], **kwargs: Any) -> LLMResponse:
        route_key = self._route_key(messages, kwargs)
        with self._lock:
            inflight = self._inflight.get(route_key)
            is_owner = inflight is None
            if inflight is None:
                inflight = _InFlightRouteCall()
                self._inflight[route_key] = inflight
        if not is_owner:
            inflight.event.wait()
            if inflight.error is not None:
                raise inflight.error
            if inflight.response is None:
                raise LLMTransportError("Concurrent route completed without a response")
            response = replace(inflight.response, cached=True)
            self.ledger.record(
                str(kwargs.get("task", "default")),
                cached=True,
                ok=response.ok,
                usage=response.usage,
                elapsed=0.0,
                finish_reason=response.finish_reason,
                endpoint_id=response.endpoint_id,
                http_attempts=0,
            )
            _SHARED_ENDPOINT_SCHEDULER.record_cache_hit(response.endpoint_id)
            return response

        try:
            response = self._chat_json_owner(messages, kwargs)
            inflight.response = response
            return response
        except BaseException as exc:
            inflight.error = exc
            raise
        finally:
            inflight.event.set()
            with self._lock:
                self._inflight.pop(route_key, None)

    def close(self) -> None:
        for cli in self.clients:
            cli.close()


class MockRSkillLLM:
    """Deterministic offline LLM backend for unit tests (zero network)."""

    def __init__(
        self,
        handler: Callable[[list[dict[str, str]], str, str], dict[str, Any]] | None = None,
        *,
        ledger: CostLedger | None = None,
        max_live_calls: int | None = None,
        endpoint_id: str = "mock",
    ) -> None:
        self.handler = handler
        self.ledger = ledger or CostLedger()
        self.max_live_calls = max_live_calls
        self.endpoint_id = str(endpoint_id or "mock")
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
        self.ledger.record(
            task,
            cached=False,
            ok=True,
            retries=0,
            usage=usage,
            elapsed=0.001,
            finish_reason="stop",
            endpoint_id=self.endpoint_id,
        )
        return LLMResponse(
            ok=True,
            data=data,
            raw=raw,
            cached=False,
            model=self.model,
            usage=usage,
            elapsed=0.001,
            finish_reason="stop",
            endpoint_id=self.endpoint_id,
        )
