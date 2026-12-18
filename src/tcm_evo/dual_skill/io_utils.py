from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import yaml

from ..config import Cfg
from ..llm.client import LLMClient
from ..llm.mock import MockLLM


def load_dual_config(path: str | Path, overrides: list[str] = ()) -> Cfg:
    """Load standalone dual_skill YAML config + --set key.subkey=val overrides."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    def _wrap(v):
        if isinstance(v, dict):
            return Cfg({k: _wrap(val) for k, val in v.items()})
        return v

    cfg = _wrap(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"invalid --set override (expected k=v): {item}")
        key_path, raw_val = item.split("=", 1)
        val = yaml.safe_load(raw_val)
        parts = key_path.strip().split(".")
        cur = cfg
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = Cfg()
            cur = cur[p]
        cur[parts[-1]] = _wrap(val)
    return cfg


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def atomic_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        if os.name != "nt":
            try:
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            except OSError:
                pass
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_json(path: str | Path, value) -> None:
    atomic_text(path, canonical_json(value))


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def dir_lock(directory: str | Path):
    """Cross-platform (Windows + POSIX) advisory directory lock."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".lock"
    with lock_path.open("a+b") as handle:
        if os.name != "nt":
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        else:
            import msvcrt
            handle.seek(0)
            if lock_path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class DualSkillLLMClient(LLMClient):
    """LLMClient subclass supporting documented custom headers & multi-key pool failover."""

    def __init__(
        self,
        cfg,
        cache_path: str | Path,
        *,
        extra_headers: dict[str, str] | None = None,
        transport=None,
    ):
        self._extra_headers = dict(extra_headers or {})
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._dead_keys: set[str] = set()
        super().__init__(cfg, cache_path, transport=transport)

    def _active_keys(self) -> list[str]:
        raw = os.environ.get(self.cfg.api_key_env, "").strip()
        if not raw:
            return [""]
        parts = [p.strip() for p in re.split(r"[,;\s]+", raw) if p.strip()]
        if len(parts) <= 1:
            return parts or [""]
        with self._rr_lock:
            alive = [k for k in parts if k not in self._dead_keys]
            if not alive:
                alive = parts
            start = self._rr_idx % len(alive)
            self._rr_idx += 1
            return alive[start:] + alive[:start]

    def _send_once(self, url: str, body: bytes, headers: dict[str, str]) -> dict:
        request = urllib.request.Request(url, body, headers)
        host = urllib.parse.urlparse(url).hostname
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.cfg.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        with urllib.request.urlopen(request, timeout=self.cfg.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _http(self, payload: dict) -> dict:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        keys = self._active_keys()
        last_exc: BaseException | None = None
        for idx, key in enumerate(keys):
            headers = {"Content-Type": "application/json", "User-Agent": "tcm-skill-evo/1.0"}
            headers.update(self._extra_headers)
            if key:
                headers["Authorization"] = f"Bearer {key}"
                if len(keys) > 1 and "x-opencode-session" in headers:
                    k_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:6]
                    headers["x-opencode-session"] = f"{headers['x-opencode-session']}-{k_tag}"
            try:
                return self._send_once(url, body, headers)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if key and len(keys) > 1 and exc.code in {401, 403}:
                    with self._rr_lock:
                        self._dead_keys.add(key)
                    continue
                if key and len(keys) > 1 and exc.code == 429 and idx + 1 < len(keys):
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def make_dual_llm(cfg, cache_path: str | Path, *, session_id: str | None = None):
    """Instantiate MockLLM or DualSkillLLMClient without modifying legacy hash-locked LLM modules."""
    if cfg.llm.provider == "mock":
        return MockLLM(cfg.llm)
    extra_headers: dict[str, str] = {}
    base_url = str(getattr(cfg.llm, "base_url", "") or "")
    sid = session_id or getattr(cfg.llm, "session_id", None) or os.environ.get("OPENCODE_SESSION_ID")
    if sid:
        extra_headers["x-opencode-session"] = str(sid)
    elif "opencode.ai" in base_url:
        extra_headers["x-opencode-session"] = f"tcm-skill-evo-{Path(cache_path).stem}"
    return DualSkillLLMClient(cfg.llm, cache_path, extra_headers=extra_headers)
