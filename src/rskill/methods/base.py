"""Shared base classes, prompt helpers, embedders, and snapshot utilities for evolving agents."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ..baselines import _PRESCRIBE_SYSTEM_PROMPT, _extract_list
from ..data import HerbNormalizer
from ..metrics import f1_at_k, precision_at_k
from ..schema import BaseAgent, CaseGold, CaseInput, MemoryState, Prediction

UNIFIED_PRESCRIBE_SYSTEM_PROMPT = _PRESCRIBE_SYSTEM_PROMPT


def estimate_tokens(text: str) -> int:
    """Deterministic CJK-aware token estimator (~1 token/CJK char, ~0.35 token/ASCII char)."""
    if not text:
        return 0
    total = 0.0
    for ch in text:
        if ord(ch) > 127:
            total += 1.0
        elif not ch.isspace():
            total += 0.35
        else:
            total += 0.1
    return int(round(total))


def format_herb_list(herbs: Sequence[str], max_items: int = 30) -> str:
    items = [str(h).strip() for h in herbs if str(h).strip()][:max_items]
    return "、".join(items)


def clip_text(text: str, max_chars: int = 320) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "..."


def gold_herbs_only(gold: CaseGold) -> tuple[str, ...]:
    """Strict anti-leakage accessor: evolving training methods may ONLY observe gold.herbs."""
    return tuple(gold.herbs)


def herb_diff_summary(pred_herbs: Sequence[str], gold_herbs: Sequence[str], k: int = 5) -> dict[str, Any]:
    """Compute P@5, F1@5, top-5 hits, missed gold herbs, and extra predicted herbs."""
    p5 = precision_at_k(pred_herbs, gold_herbs, k=k)
    f15 = f1_at_k(pred_herbs, gold_herbs, k=k)
    gset = set(gold_herbs)
    pred_top5 = list(dict.fromkeys(pred_herbs))[:k]
    pred_set = set(pred_herbs)
    hits_top5 = [h for h in pred_top5 if h in gset]
    wrong_top5 = [h for h in pred_top5 if h not in gset]
    missed_gold = [h for h in gold_herbs if h not in pred_set]
    return {
        "p@5": p5,
        "f1@5": f15,
        "hits_top5": hits_top5,
        "wrong_top5": wrong_top5,
        "missed_gold": missed_gold[:12],
    }


def parse_prescription_response(
    res: Any,
    case_id: str,
    normalizer: HerbNormalizer,
    *,
    max_herbs: int = 30,
    method: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> Prediction:
    """Parse unified 4-field JSON `{syndrome, treatment, formula, herbs}` into Prediction."""
    meta = {
        "method": method,
        "cached": bool(getattr(res, "cached", False)),
        "finish_reason": str(getattr(res, "finish_reason", "")),
    }
    if extra_meta:
        meta.update(extra_meta)
    if not res.ok or not isinstance(res.data, dict):
        return Prediction(
            case_id=case_id,
            ok=False,
            error=str(getattr(res, "error", "") or "invalid_json"),
            raw_response=str(getattr(res, "raw", "")),
            meta=meta,
        )
    herbs = normalizer.normalize_list(_extract_list(res.data.get("herbs")))[:max_herbs]
    syn = _extract_list(res.data.get("syndrome"))
    trt = _extract_list(res.data.get("treatment"))
    frm = _extract_list(res.data.get("formula"))
    reasoning = str(res.data.get("reasoning", "") or "").strip()
    if not herbs:
        return Prediction(
            case_id=case_id,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            reasoning=reasoning,
            ok=False,
            error="empty_prescription",
            raw_response=str(getattr(res, "raw", "")),
            meta=meta,
        )
    return Prediction(
        case_id=case_id,
        herbs=herbs,
        syndrome=syn,
        treatment=trt,
        formula=frm,
        reasoning=reasoning,
        ok=True,
        raw_response=str(getattr(res, "raw", "")),
        meta=meta,
    )


class TextRetriever:
    """Deterministic TF-IDF char_wb (2,4) cosine retriever with strict case_id & text_key exclusion."""

    def __init__(self, ngram_range: tuple[int, int] = (2, 4), max_features: int = 80000) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self._dirty = True
        self._items: list[dict[str, Any]] = []
        self._vec: TfidfVectorizer | None = None
        self._mat = None
        self._lock = threading.RLock()

    def set_items(self, items: list[dict[str, Any]]) -> None:
        with self._lock:
            self._items = list(items)
            self._dirty = True

    def add_item(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._items.append(item)
            self._dirty = True

    def _ensure(self) -> None:
        if not self._dirty:
            return
        if not self._items:
            self._vec = None
            self._mat = None
            self._dirty = False
            return
        texts = [str(it.get("text", "")) for it in self._items]
        self._vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            min_df=2 if len(texts) >= 20 else 1,
            max_features=self.max_features,
        )
        self._mat = self._vec.fit_transform(texts)
        self._dirty = False

    def query(
        self,
        text: str,
        *,
        k: int = 5,
        exclude_case_id: str | None = None,
        exclude_text_key: str | None = None,
    ) -> list[tuple[float, dict[str, Any]]]:
        with self._lock:
            self._ensure()
            if not self._items or self._vec is None or self._mat is None:
                return []
            q = self._vec.transform([text])
            sims = (self._mat @ q.T).toarray().ravel()
            valid = np.array(
                [
                    (exclude_case_id is None or it.get("case_id") != exclude_case_id)
                    and (exclude_text_key is None or it.get("text_key") != exclude_text_key)
                    for it in self._items
                ],
                dtype=bool,
            )
            if not valid.any():
                return []
            sims = np.where(valid, sims, -1.0)
            n_valid = int(valid.sum())
            top_n = min(k, n_valid)
            if top_n <= 0:
                return []
            if top_n < len(sims):
                part = np.argpartition(-sims, top_n - 1)[:top_n]
                order = part[np.argsort(-sims[part], kind="mergesort")]
            else:
                order = np.argsort(-sims, kind="mergesort")
            return [(float(sims[i]), self._items[i]) for i in order if sims[i] >= 0.0]


class Embedder(ABC):
    """Standard vector embedding interface for semantic memory retrieval (e.g. ReasoningBank)."""

    name: str = "base_embedder"

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized float32 array of shape `(len(texts), dim)`."""


class TfidfSVDEmbedder(Embedder):
    """Deterministic, zero-network offline char-ngram TF-IDF + SVD embedder."""

    name = "tfidf_svd_offline"

    def __init__(self, n_components: int = 128, ngram_range: tuple[int, int] = (2, 4)) -> None:
        self.n_components = int(n_components)
        self.ngram_range = ngram_range
        self._vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._fitted_corpus_size: int = 0
        self._lock = threading.RLock()

    def fit_corpus(self, texts: Sequence[str]) -> None:
        with self._lock:
            clean = [str(t or "") for t in texts if str(t or "").strip()]
            if not clean:
                self._vec = None
                self._svd = None
                self._fitted_corpus_size = 0
                return
            vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.ngram_range,
                sublinear_tf=True,
                min_df=2 if len(clean) >= 20 else 1,
                max_features=40000,
            )
            X = vec.fit_transform(clean)
            max_dim = min(self.n_components, X.shape[0] - 1, X.shape[1] - 1)
            if max_dim >= 4:
                svd = TruncatedSVD(n_components=max_dim, random_state=42)
                svd.fit(X)
                self._svd = svd
            else:
                self._svd = None
            self._vec = vec
            self._fitted_corpus_size = len(clean)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            items = [str(t or "") for t in texts]
            if not items:
                return np.zeros((0, 1), dtype=np.float32)
            if self._vec is None:
                self.fit_corpus(items)
            if self._vec is None:
                return np.zeros((len(items), 1), dtype=np.float32)
            X = self._vec.transform(items)
            if self._svd is not None:
                arr = self._svd.transform(X).astype(np.float32)
            else:
                arr = X.toarray().astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            return arr / norms


class LocalSentenceTransformerEmbedder(Embedder):
    """Offline local SentenceTransformer embedder (e.g. cached Qwen/Qwen3-Embedding-0.6B) with hash cache."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        cache_file: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.name = f"local_st:{model_name}"
        self._cache_file = Path(cache_file) if cache_file is not None else None
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        if self._cache_file is not None and self._cache_file.exists():
            try:
                npz = np.load(self._cache_file, allow_pickle=False)
                for k in npz.files:
                    self._cache[k] = npz[k].astype(np.float32)
            except Exception:
                self._cache = {}

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name, local_files_only=True)

    @staticmethod
    def _key(text: str) -> str:
        return "h_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            items = [str(t or "") for t in texts]
            if not items:
                return np.zeros((0, 1), dtype=np.float32)
            keys = [self._key(t) for t in items]
            missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
            if missing_idx:
                self._ensure_model()
                miss_texts = [items[i] for i in missing_idx]
                embs = self._model.encode(miss_texts, normalize_embeddings=True, show_progress_bar=False)
                embs = np.asarray(embs, dtype=np.float32)
                for pos, idx in enumerate(missing_idx):
                    self._cache[keys[idx]] = embs[pos]
                if self._cache_file is not None:
                    self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self._cache_file.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, **self._cache)
                    tmp.replace(self._cache_file)
            return np.stack([self._cache[k] for k in keys], axis=0).astype(np.float32)


class HTTPEmbedder(Embedder):
    """Dense embedding client calling a local or tunneled HTTP embedding service with `.npz` disk cache."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:18432/embed",
        *,
        model_name: str = "BAAI/bge-m3",
        cache_file: str | Path | None = None,
        timeout: int = 60,
        batch_size: int = 32,
    ) -> None:
        self.endpoint = endpoint
        self.model_name = model_name
        self.name = f"http_dense:{model_name}"
        self._cache_file = Path(cache_file) if cache_file is not None else None
        self.timeout = int(timeout)
        self.batch_size = max(1, int(batch_size))
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        if self._cache_file is not None and self._cache_file.exists():
            try:
                npz = np.load(self._cache_file, allow_pickle=False)
                for k in npz.files:
                    self._cache[k] = npz[k].astype(np.float32)
            except Exception:
                self._cache = {}

    @staticmethod
    def _key(text: str) -> str:
        return "h_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def _call_batch(self, texts: list[str]) -> np.ndarray:
        import urllib.parse
        import urllib.request

        payload = json.dumps({"texts": texts}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.endpoint, payload, {"Content-Type": "application/json"})
        host = urllib.parse.urlparse(self.endpoint).hostname
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        else:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        arr = np.asarray(data["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return arr / norms

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        with self._lock:
            items = [str(t or "") for t in texts]
            if not items:
                return np.zeros((0, 1), dtype=np.float32)
            keys = [self._key(t) for t in items]
            missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
            if missing_idx:
                for start in range(0, len(missing_idx), self.batch_size):
                    sub_idx = missing_idx[start : start + self.batch_size]
                    sub_texts = [items[i] for i in sub_idx]
                    embs = self._call_batch(sub_texts)
                    for pos, idx in enumerate(sub_idx):
                        self._cache[keys[idx]] = embs[pos]
                if self._cache_file is not None:
                    self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self._cache_file.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, **self._cache)
                    tmp.replace(self._cache_file)
            return np.stack([self._cache[k] for k in keys], axis=0).astype(np.float32)


class EvolvingAgent(BaseAgent, ABC):
    """Base class for all 8 online self-evolving / memory agents with snapshot export/load."""

    name: str = "evolving_base"

    def __init__(
        self,
        llm_client,
        *,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        self.llm = llm_client
        self.normalizer = normalizer or HerbNormalizer()
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        self.steps_seen: int = 0
        self.is_eval_mode: bool = False

    def set_eval_mode(self, enabled: bool) -> None:
        self.is_eval_mode = bool(enabled)

    @abstractmethod
    def render_memory_text(self) -> str:
        """Render the full memory bank as human-readable text for snapshot inspection."""

    @abstractmethod
    def memory_entry_count(self) -> int:
        """Return number of memory items / entries currently stored."""

    @abstractmethod
    def export_state(self) -> dict[str, Any]:
        """Serialize internal agent memory state into JSON-safe dict."""

    @abstractmethod
    def load_state(self, state: dict[str, Any]) -> None:
        """Restore internal agent memory state from serialized dict."""

    def export_snapshot(self, step: int | None = None) -> dict[str, Any]:
        mem_text = self.render_memory_text()
        return {
            "method": self.name,
            "step": int(self.steps_seen if step is None else step),
            "entry_count": int(self.memory_entry_count()),
            "char_count": len(mem_text),
            "est_tokens": estimate_tokens(mem_text),
            "memory_text": mem_text,
            "state": self.export_state(),
        }

    def load_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.steps_seen = int(snapshot.get("step", 0))
        self.load_state(dict(snapshot.get("state") or {}))

    def save_snapshot(self, path: str | Path, step: int | None = None) -> dict[str, Any]:
        snap = self.export_snapshot(step=step)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return snap

    def load_snapshot_file(self, path: str | Path) -> dict[str, Any]:
        snap = json.loads(Path(path).read_text(encoding="utf-8"))
        self.load_snapshot(snap)
        return snap
