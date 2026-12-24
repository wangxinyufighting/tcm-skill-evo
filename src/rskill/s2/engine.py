"""High-concurrency LLM pool, dual-AIMD traffic controller, and isolated S2 data loaders.

Guarantees:
- Zero access to frozen test splits (reads only S1's verified SHA-256 isolated caches).
- Zero mutation of `runs/route2_teachability/`, `runs/p1_full/`, or `runs/scaling_s1_zero_api/`.
- WorkBuddy (`magpie_workbuddy`) high concurrency (24-32w) with dual AIMD step-down on
  HTTP 429 or transient socket drop (`status=0`) bursts.
- Strict atomic JSON/JSONL persistence and pre-reveal disk sealing.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from ..data import HerbNormalizer, text_key
from ..llm import (
    APIKeyPool,
    CostLedger,
    DEFAULT_LLM_KEYS_ENV_FILE,
    ENDPOINT_MAGPIE_WORKBUDDY,
    ENDPOINT_OPENCODE_GO,
    MAGPIE_DEFAULT_BASE_URL,
    MAGPIE_DEFAULT_MODEL,
    MockRSkillLLM,
    OPENCODE_GO_DEFAULT_BASE_URL,
    RSkillLLMClient,
    load_env_file,
    parse_api_keys,
)
from ..methods.archskill_llm import deidentify_text
from ..schema import CaseGold, CaseInput, MemoryState

ROOT = Path(__file__).resolve().parents[3]
S1_OUT = ROOT / "runs/scaling_s1_zero_api"
S2_OUT = ROOT / "runs/scaling_s2"
P1_OUT = ROOT / "runs/p1_full"
GC_WORK = ROOT / "data/gancao_emr_rskill/scaling_train_val_only.jsonl"
GC_GOLD = ROOT / "data/gancao_emr_rskill/scaling_val_rationale_gold.jsonl"
PTM_UNIQUE = S1_OUT / "ptm_unique_train_val.jsonl"
P1_ORDER = S1_OUT / "p1_order.json"
DOCS = ("108635", "124126", "182")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def verify_isolated_sources() -> dict[str, Any]:
    """Fail-closed SHA-256 verification of S1 isolated train/val-only inputs (zero frozen test)."""
    wl = json.loads((S1_OUT / "whitelist.json").read_text(encoding="utf-8"))
    uq = json.loads((S1_OUT / "unique.json").read_text(encoding="utf-8"))
    for path in (GC_WORK, GC_GOLD, P1_ORDER):
        if sha256_file(path) != wl["sha256"][path.name]:
            raise ValueError(f"S2 isolated input digest mismatch: {path.name}")
    if sha256_file(PTM_UNIQUE) != uq["sha256"]:
        raise ValueError("S2 PTM unique digest mismatch")
    if uq["after"]["text_key_overlap"]:
        raise ValueError("S2 PTM train/val overlap detected")
    for part in ("work_frozen", "train_val"):
        if set(wl["gancao"]["isolation"][part].values()) != {0}:
            raise ValueError(f"S2 Gancao isolation failed: {part}")
    return {"whitelist_sha256": sha256_file(S1_OUT / "whitelist.json"), "unique_sha256": uq["sha256"]}


def load_isolated_gancao(normalizer: HerbNormalizer | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load strictly isolated Gancao train (18,000) and val (2,000) + val rationale gold."""
    verify_isolated_sources()
    norm = normalizer or HerbNormalizer()
    tr, va = [], []
    for r in read_jsonl(GC_WORK):
        if r.get("split") not in ("train", "val"):
            raise ValueError(f"forbidden split in isolated Gancao cache: {r.get('split')!r}")
        item = {
            "case_id": str(r["case_id"]),
            "doctor_id": str(r["doctor_id"]),
            "text": deidentify_text(str(r["text"])),
            "text_key": str(r.get("text_key") or text_key(str(r["text"]))),
            "split": str(r["split"]),
            "herbs": tuple(norm.normalize_list(r.get("herbs") or [])),
            "disease": tuple(r.get("disease") or ()),
        }
        if item["split"] == "train":
            tr.append(item)
        else:
            va.append(item)
    gold_rat = {str(r["case_id"]): r for r in read_jsonl(GC_GOLD)}
    if len(tr) != 18000 or len(va) != 2000 or len(gold_rat) != 2000:
        raise ValueError(f"unexpected isolated Gancao counts: tr={len(tr)} va={len(va)} rat={len(gold_rat)}")
    return tr, va, gold_rat


def load_isolated_ptm(normalizer: HerbNormalizer | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly isolated PTM-Unique train (19,135) and val (693)."""
    verify_isolated_sources()
    norm = normalizer or HerbNormalizer()
    tr, va = [], []
    for r in read_jsonl(PTM_UNIQUE):
        if r.get("split") not in ("train", "val"):
            raise ValueError(f"forbidden split in isolated PTM cache: {r.get('split')!r}")
        desc = deidentify_text(str(r["desc"]))
        item = {
            "case_id": str(r["cid"]),
            "doctor_id": "ptm",
            "text": desc,
            "text_key": text_key(desc),
            "split": str(r["split"]),
            "herbs": tuple(norm.normalize_list(r.get("herbs") or [])),
            "disease": (),
        }
        if item["split"] == "train":
            tr.append(item)
        else:
            va.append(item)
    return tr, va


def get_tier1_doctor_split(
    tr_all: Sequence[dict[str, Any]],
    va_all: Sequence[dict[str, Any]],
    doc: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return exact P1-aligned train stream (~1,800) and P1 100-case val slice for one doctor."""
    p1_ord = json.loads(P1_ORDER.read_text(encoding="utf-8"))
    tr_doc = sorted((r for r in tr_all if r["doctor_id"] == doc), key=lambda r: r["case_id"])
    if [r["case_id"] for r in tr_doc[:500]] != p1_ord[doc]["train"]:
        raise ValueError(f"P1 train[:500] order mismatch for doctor {doc}")
    p1_val_ids = p1_ord[doc]["val"]
    va_by_id = {r["case_id"]: r for r in va_all if r["doctor_id"] == doc}
    va_p1 = [va_by_id[cid] for cid in p1_val_ids]
    if len(va_p1) != 100:
        raise ValueError(f"expected 100 P1 val cases for doctor {doc}, got {len(va_p1)}")
    return tr_doc, va_p1


def get_tier2_gancao_split(
    tr_all: Sequence[dict[str, Any]],
    va_all: Sequence[dict[str, Any]],
    *,
    val_per_doc: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic shuffled 18,000 train stream + stratified 500-case val (50/doc × 10 docs)."""
    tr = list(tr_all)
    random.Random(seed).shuffle(tr)
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for r in va_all:
        by_doc.setdefault(r["doctor_id"], []).append(r)
    va_strat: list[dict[str, Any]] = []
    for doc in sorted(by_doc):
        items = sorted(by_doc[doc], key=lambda x: x["case_id"])
        rng = random.Random(seed + sum(ord(ch) for ch in doc))
        picked = list(items)
        rng.shuffle(picked)
        va_strat.extend(sorted(picked[:val_per_doc], key=lambda x: x["case_id"]))
    return tr, va_strat


def get_tier2_ptm_split(
    tr_all: Sequence[dict[str, Any]],
    va_all: Sequence[dict[str, Any]],
    *,
    val_n: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic shuffled PTM train stream + fixed 500-case val slice."""
    tr = list(tr_all)
    random.Random(seed).shuffle(tr)
    va = sorted(va_all, key=lambda x: x["case_id"])
    rng = random.Random(seed)
    picked = list(va)
    rng.shuffle(picked)
    return tr, sorted(picked[: min(val_n, len(picked))], key=lambda x: x["case_id"])


def to_case_input(row: Mapping[str, Any]) -> CaseInput:
    """Strict label-blind projection: drops herbs/disease/rationale before predict()."""
    return CaseInput(
        case_id=str(row["case_id"]),
        text=str(row["text"]),
        text_key=str(row["text_key"]),
        split=str(row["split"]),
        doctor_id=str(row.get("doctor_id", "")),
    )


def to_case_gold(row: Mapping[str, Any]) -> CaseGold:
    return CaseGold(
        case_id=str(row["case_id"]),
        herbs=tuple(row["herbs"]),
    )


def build_memory_state(train_rows: Sequence[Mapping[str, Any]]) -> MemoryState:
    mem = MemoryState()
    for r in train_rows:
        mem.add(to_case_input(r), to_case_gold(r), include_rationale=False)
    return mem


class AdaptiveTrafficController:
    """Thread-safe concurrency pool with dual AIMD step-down (429 + status=0 drop guard).

    Never holds locks across network I/O. Supports per-key slot balancing for OpenCode Go
    and high concurrency (up to 32) for local Magpie WorkBuddy.
    """

    def __init__(
        self,
        *,
        endpoint_id: str,
        initial_limit: int,
        min_limit: int = 4,
        step_ladder: Sequence[int] = (4, 6, 8, 12, 16, 24, 32),
        n_keys: int = 1,
        cooldown_429: float = 15.0,
        cooldown_drop: float = 8.0,
    ) -> None:
        self.endpoint_id = endpoint_id
        self.max_limit = int(initial_limit)
        self.min_limit = min(int(min_limit), self.max_limit)
        ladder = sorted({int(x) for x in step_ladder if self.min_limit <= int(x) <= self.max_limit} | {self.min_limit, self.max_limit})
        self.ladder = ladder
        self.limit = self.max_limit
        self.n_keys = max(1, int(n_keys))
        self.cooldown_429 = float(cooldown_429)
        self.cooldown_drop = float(cooldown_drop)

        self._cond = threading.Condition()
        self._active = 0
        self._peak = 0
        self._slot_active: Counter[int] = Counter()
        self._until = 0.0
        self._streak_429 = 0
        self._streak_drop = 0
        self._clean_since_reduce = 0
        self._recent: deque[int] = deque(maxlen=40)
        self._status_counts: Counter[int] = Counter()
        self._step_downs = 0

    def _step_down_locked(self, reason: str, cooldown: float) -> None:
        idx = self.ladder.index(self.limit)
        if idx > 0:
            self.limit = self.ladder[idx - 1]
            self._step_downs += 1
        self._clean_since_reduce = 0
        self._until = max(self._until, time.monotonic() + cooldown)

    def _maybe_step_up_locked(self) -> None:
        if self.limit < self.max_limit and self._clean_since_reduce >= 80:
            idx = self.ladder.index(self.limit)
            if idx + 1 < len(self.ladder):
                self.limit = self.ladder[idx + 1]
            self._clean_since_reduce = 0

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return {
                "endpoint_id": self.endpoint_id,
                "limit": self.limit,
                "max_limit": self.max_limit,
                "peak": self._peak,
                "step_downs": self._step_downs,
                "status_counts": {str(k): v for k, v in sorted(self._status_counts.items())},
            }

    def wrap(self, base_url: str, *, key_pool: APIKeyPool | None = None, timeout: int = 180, session_id: str = "") -> Callable[[dict[str, Any], str], dict[str, Any]]:
        url = f"{base_url.rstrip('/')}/chat/completions"
        host = urllib.parse.urlparse(url).hostname
        is_local = host in {"127.0.0.1", "localhost", "::1"}

        def post(payload: dict[str, Any], api_key: str = "") -> dict[str, Any]:
            slot = 0
            if key_pool is not None and api_key and hasattr(key_pool, "_keys"):
                for pos, k in enumerate(key_pool._keys):
                    if k == api_key:
                        slot = pos
                        break
            with self._cond:
                while True:
                    delay = self._until - time.monotonic()
                    slot_cap = max(1, (self.limit + self.n_keys - 1) // self.n_keys)
                    if delay <= 0 and self._active < self.limit and (self.n_keys == 1 or self._slot_active[slot] < slot_cap):
                        self._active += 1
                        self._slot_active[slot] += 1
                        if self._active > self._peak:
                            self._peak = self._active
                        break
                    self._cond.wait(timeout=delay if delay > 0 else 0.1)

            status = 0
            try:
                headers = {
                    "Content-Type": "application/json",
                    "User-Agent": "tcm-skill-evo-s2/1.0" if self.endpoint_id == ENDPOINT_OPENCODE_GO else "OpenAI/Python 1.50.0",
                }
                if self.endpoint_id == ENDPOINT_OPENCODE_GO and session_id:
                    headers["x-opencode-session"] = session_id
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                req = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
                if is_local or (self.endpoint_id == ENDPOINT_OPENCODE_GO and os.environ.get("RSKILL_DIRECT_OPENCODE") == "1"):
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                else:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                status = 200
                return data
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                raise
            finally:
                with self._cond:
                    self._active -= 1
                    self._slot_active[slot] -= 1
                    self._status_counts[status] += 1
                    self._recent.append(status)
                    if status == 200:
                        self._streak_429 = 0
                        self._streak_drop = 0
                        self._clean_since_reduce += 1
                        self._maybe_step_up_locked()
                    elif status == 429:
                        self._streak_429 += 1
                        if self._streak_429 >= 2:
                            self._step_down_locked("429", self.cooldown_429 * min(4, 2 ** (self._streak_429 - 2)))
                    elif status == 0:
                        self._streak_drop += 1
                        drops_in_win = sum(1 for c in self._recent if c == 0)
                        if self._streak_drop >= 6 or (len(self._recent) >= 30 and drops_in_win >= 6 and drops_in_win / len(self._recent) > 0.15):
                            self._step_down_locked("drop", self.cooldown_drop)
                            self._streak_drop = 0
                    self._cond.notify_all()

        return post


def make_workbuddy_client(
    cache_path: Path,
    *,
    workers: int = 24,
    ledger: CostLedger | None = None,
    max_tokens: int = 1024,
    max_live_calls: int | None = None,
    traffic: AdaptiveTrafficController | None = None,
) -> tuple[RSkillLLMClient, AdaptiveTrafficController]:
    ctrl = traffic or AdaptiveTrafficController(
        endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY,
        initial_limit=workers,
        min_limit=8,
        step_ladder=(8, 12, 16, 20, 24, 32),
        n_keys=1,
    )
    client = RSkillLLMClient(
        endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY,
        base_url=MAGPIE_DEFAULT_BASE_URL,
        model=MAGPIE_DEFAULT_MODEL,
        api_keys=[],
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=0.0,
        timeout=180,
        max_retries=6,
        rate_limit_cooldown=15.0,
        consecutive_429_threshold=8,
        max_live_calls=max_live_calls,
        extra_body={"reasoning_effort": "none"},
        allow_legacy_cache_fallback=True,
        ledger=ledger,
        transport=ctrl.wrap(MAGPIE_DEFAULT_BASE_URL, timeout=180),
    )
    return client, ctrl


def make_opencode_judge_client(
    cache_path: Path,
    *,
    workers: int = 16,
    ledger: CostLedger | None = None,
    env_file: Path = DEFAULT_LLM_KEYS_ENV_FILE,
    max_tokens: int = 384,
    max_live_calls: int | None = None,
    traffic: AdaptiveTrafficController | None = None,
) -> tuple[RSkillLLMClient, AdaptiveTrafficController]:
    env_val = os.environ.get("OPENCODE_GO_API_KEYS", "")
    if not env_val and env_file.is_file():
        env_val = load_env_file(env_file).get("OPENCODE_GO_API_KEYS", "")
    keys = parse_api_keys(env_val)
    if not keys:
        raise RuntimeError("OPENCODE_GO_API_KEYS not found")
    session = "ses_" + os.urandom(16).hex()
    key_pool = APIKeyPool(keys)
    max_rung = max(int(workers), 12 * len(keys), 24)
    base_ladder = [4, 6, 8, 12, 16, 20, 24]
    step = 24
    while step < max_rung:
        step = min(max_rung, step + max(4, 2 * len(keys)))
        base_ladder.append(step)
    ctrl = traffic or AdaptiveTrafficController(
        endpoint_id=ENDPOINT_OPENCODE_GO,
        initial_limit=workers,
        min_limit=4,
        step_ladder=tuple(sorted(set(base_ladder))),
        n_keys=len(keys),
        cooldown_429=20.0,
        cooldown_drop=10.0,
    )
    client = RSkillLLMClient(
        endpoint_id=ENDPOINT_OPENCODE_GO,
        base_url=OPENCODE_GO_DEFAULT_BASE_URL,
        model="gpt-5.6-luna",
        api_key_env="OPENCODE_GO_API_KEYS",
        api_keys=keys,
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=0.0,
        timeout=180,
        max_retries=6,
        rate_limit_cooldown=20.0,
        consecutive_429_threshold=6,
        max_live_calls=max_live_calls,
        extra_body={"reasoning_effort": "none"},
        session_id=session,
        allow_legacy_cache_fallback=False,
        ledger=ledger,
        transport=ctrl.wrap(OPENCODE_GO_DEFAULT_BASE_URL, key_pool=key_pool, timeout=180, session_id=session),
    )
    client.key_pool = key_pool
    return client, ctrl


def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any], *, workers: int) -> list[Any]:
    """Order-preserving ThreadPoolExecutor map."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    results: list[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(futs):
            idx = futs[fut]
            results[idx] = fut.result()
    return results
