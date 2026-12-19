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
from types import MappingProxyType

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


def extract_json_text(raw: str) -> str:
    """Strip reasoning prefixes (`<think>...</think>`, `## Final Response`, markdown fences) and isolate `{...}`."""
    s = str(raw or "").strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if "## Final Response" in s:
        s = s.split("## Final Response", 1)[1].strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            body = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            s = "\n".join(body).strip()
    if not s.startswith("{"):
        l_idx = s.find("{")
        r_idx = s.rfind("}")
        if l_idx != -1 and r_idx > l_idx:
            s = s[l_idx : r_idx + 1]
    return s


def parse_json_object(raw: str, *, strip_fences: bool = True) -> tuple[dict | None, str]:
    s = extract_json_text(raw) if strip_fences else str(raw or "").strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, "ok"
    except Exception:
        pass
    try:
        import json_repair  # type: ignore

        obj = json_repair.loads(s)
        if isinstance(obj, dict):
            return obj, "repaired"
    except Exception:
        pass
    return None, "invalid"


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
        if transport is None and (
            bool(getattr(cfg, "fast_local", False))
            or ":18425" in str(getattr(cfg, "base_url", ""))
        ):
            transport = lambda payload: self._http(payload)  # noqa: E731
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
            def _clean_res(r: dict) -> dict:
                try:
                    ch0 = (r.get("choices") or [None])[0]
                    if isinstance(ch0, dict) and isinstance(ch0.get("message"), dict):
                        cnt = ch0["message"].get("content")
                        if isinstance(cnt, str) and ("</think>" in cnt or "## Final Response" in cnt or not cnt.lstrip().startswith("{")):
                            cand = extract_json_text(cnt)
                            if cand.startswith("{") and cand.endswith("}"):
                                ch0["message"]["content"] = cand
                except Exception:
                    pass
                return r

            try:
                return _clean_res(self._send_once(url, body, headers))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 400:
                    try:
                        err_txt = exc.read().decode("utf-8", errors="ignore")
                        m_ctx = re.search(r"maximum context length is (\d+).*?at least (\d+) input tokens", err_txt)
                        if m_ctx:
                            max_ctx, in_toks = int(m_ctx.group(1)), int(m_ctx.group(2))
                            safe_mt = max(256, max_ctx - in_toks - 32)
                            clamped = dict(payload)
                            clamped["max_tokens"] = safe_mt
                            return _clean_res(self._send_once(url, json.dumps(clamped, ensure_ascii=False).encode("utf-8"), headers))
                    except Exception:
                        pass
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


_PHARM_PREFIX_CHARS: frozenset[str] = frozenset(
    "生熟炙炒焦麸醋酒蜜盐姜制淡黑清法燀蒸煨煅炭霜鲜干云怀川广浙温建粉北南西东全光白赤青黄红大小六块苦甜竹沥"
)
_PHARM_CACHE: dict[str, dict] = {}
_CLASSIC_FORMULA_CACHE: dict[str, dict[str, list[str]]] = {}


def load_classic_formulas(formulas_path: str | Path | None = None) -> dict[str, list[str]]:
    """Load read-only textbook classical TCM formula core herb compositions for card-name auditing."""
    p = (
        Path(formulas_path)
        if formulas_path is not None
        else Path(__file__).resolve().parents[3] / "kb" / "classic_formulas.json"
    )
    key = str(p.resolve()) if p.exists() else str(p)
    if key in _CLASSIC_FORMULA_CACHE:
        return _CLASSIC_FORMULA_CACHE[key]
    if not p.exists():
        return {}
    raw = read_json(p)
    formulas = raw.get("formulas") if isinstance(raw, dict) else {}
    out = {str(k).strip(): [str(h).strip() for h in v if str(h).strip()] for k, v in (formulas or {}).items() if isinstance(v, list)}
    _CLASSIC_FORMULA_CACHE[key] = out
    return out


def load_pharmacopoeia_reference(pharmacopoeia_path: str | Path | None = None) -> dict:
    """Load read-only Chinese Pharmacopoeia herb -> categories / natures / meridians reference."""
    p = (
        Path(pharmacopoeia_path)
        if pharmacopoeia_path is not None
        else Path(__file__).resolve().parents[3] / "kb" / "herb_pharmacopoeia.json"
    )
    key = str(p.resolve()) if p.exists() else str(p)
    if key in _PHARM_CACHE:
        return _PHARM_CACHE[key]
    if not p.exists():
        return {"categories": {}, "natures": {}, "meridians": {}}
    data = read_json(p)
    _PHARM_CACHE[key] = data
    return data


def _lookup_pharm_entry(herb: str, table: dict[str, list[str]], lexicon=None) -> list[str]:
    if not herb or not table:
        return []
    if herb in table:
        return list(table[herb])
    if lexicon is not None:
        for nh in lexicon.normalize(herb):
            if nh in table:
                return list(table[nh])
    # Longest safe processing/origin-prefixed suffix match (e.g. 浙麦冬->麦冬, 竹沥半夏->半夏)
    if len(herb) >= 3:
        for base_len in range(len(herb) - 1, 1, -1):
            base = herb[-base_len:]
            pref = herb[:-base_len]
            if base in table and len(pref) <= 2 and all(ch in _PHARM_PREFIX_CHARS for ch in pref):
                return list(table[base])
    return []


def hydrate_kb_pharmacopoeia(
    kb,
    *,
    pharmacopoeia_path: str | Path | None = None,
    fa_specs: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] | None = None,
) -> dict[str, int]:
    """Hydrate missing herb categories/natures/meridians on `kb` from read-only Pharmacopoeia & KG functions.

    Never overwrites existing non-empty entries on `kb` and never modifies legacy hash-locked files.
    Fixes empty `kb.categories` on datasets without a local `herb_category/` folder (e.g. Gancao-EMR
    or remote GPU hosts without `data/raw/PTM/data/herb_category`).
    """
    ref = load_pharmacopoeia_reference(pharmacopoeia_path)
    ref_cats: dict[str, list[str]] = ref.get("categories") or {}
    ref_nats: dict[str, list[str]] = ref.get("natures") or {}
    ref_mers: dict[str, list[str]] = ref.get("meridians") or {}

    lex = getattr(kb, "lexicon", None)
    vocab = list(getattr(lex, "labels", ()) or ())
    cur_cats = {k: set(v) for k, v in getattr(kb, "categories", {}).items()}
    cur_nats = {k: set(v) for k, v in getattr(kb, "herb_nature", {}).items()}
    cur_mers = {k: set(v) for k, v in getattr(kb, "herb_meridian", {}).items()}
    herb_funcs = getattr(kb, "herb_functions", {})

    # Reverse-index pharmacopoeia entries through the dataset lexicon so alias variants map back
    if lex is not None:
        for raw_h, vals in ref_cats.items():
            for nh in lex.normalize(raw_h):
                if nh not in cur_cats or not cur_cats[nh]:
                    cur_cats.setdefault(nh, set()).update(vals)
        for raw_h, vals in ref_nats.items():
            for nh in lex.normalize(raw_h):
                if nh not in cur_nats or not cur_nats[nh]:
                    cur_nats.setdefault(nh, set()).update(vals)
        for raw_h, vals in ref_mers.items():
            for nh in lex.normalize(raw_h):
                if nh not in cur_mers or not cur_mers[nh]:
                    cur_mers.setdefault(nh, set()).update(vals)

    added_cats = 0
    added_nats = 0
    added_mers = 0
    for h in vocab:
        if not cur_cats.get(h):
            found = _lookup_pharm_entry(h, ref_cats, lex)
            if not found and fa_specs and herb_funcs.get(h):
                fblob = " ".join(herb_funcs.get(h, ()))
                found = [cat_names[0] for _, cat_names, kw_hints in fa_specs if any(kw in fblob for kw in kw_hints)]
            if found:
                cur_cats.setdefault(h, set()).update(found)
                added_cats += 1
        if not cur_nats.get(h):
            found_n = _lookup_pharm_entry(h, ref_nats, lex)
            if found_n:
                cur_nats.setdefault(h, set()).update(found_n)
                added_nats += 1
        if not cur_mers.get(h):
            found_m = _lookup_pharm_entry(h, ref_mers, lex)
            if found_m:
                cur_mers.setdefault(h, set()).update(found_m)
                added_mers += 1

    kb.categories = MappingProxyType({k: frozenset(v) for k, v in cur_cats.items() if v})
    kb.herb_nature = MappingProxyType({k: frozenset(v) for k, v in cur_nats.items() if v})
    kb.herb_meridian = MappingProxyType({k: frozenset(v) for k, v in cur_mers.items() if v})
    return {
        "n_vocab": len(vocab),
        "n_categories": sum(1 for h in vocab if kb.categories.get(h)),
        "n_natures": sum(1 for h in vocab if kb.herb_nature.get(h)),
        "n_meridians": sum(1 for h in vocab if kb.herb_meridian.get(h)),
        "added_categories": added_cats,
        "added_natures": added_nats,
        "added_meridians": added_mers,
    }
