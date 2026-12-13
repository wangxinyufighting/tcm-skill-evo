from __future__ import annotations

import hashlib
import os
import sys
import threading
from pathlib import Path

import numpy as np

QWEN_EMB_MODEL = "Qwen/Qwen3-Embedding-0.6B"
BGE_EMB_MODEL = "BAAI/bge-large-zh-v1.5"


def _local_model_cached(model_name: str) -> bool:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    return (hub / f"models--{model_name.replace('/', '--')}").exists()


def _import_hf():
    if "torchvision" not in sys.modules:
        sys.modules["torchvision"] = None  # type: ignore[assignment]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    return torch, AutoTokenizer, AutoModel


def _select_device(torch):
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FrozenSemanticEncoder:
    """Strictly ZERO-TRAINING, completely frozen off-the-shelf semantic retriever (Route A+).

    Uses pretrained off-the-shelf retrieval encoders (`Qwen/Qwen3-Embedding-0.6B` and
    `BAAI/bge-large-zh-v1.5`) strictly in `eval()` / `torch.no_grad()` mode with ZERO
    gradient updates and ZERO PTM fine-tuning — identical to standard RAG / Skill-Library
    dense retrievers (Voyager, ExpeL, MedRAG, TCM-RAG).

    Thread-safe with content-addressed `.npy` disk caching and automatic offline fallback
    when local HuggingFace weights are absent (e.g., in offline unit tests).
    """

    def __init__(
        self,
        *,
        cache_dir: str | Path = "data/external_kb/emb_cache",
        use_qwen: bool = True,
        use_bge: bool = True,
        max_len: int = 64,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_len = int(max_len)
        self.has_qwen = bool(use_qwen and _local_model_cached(QWEN_EMB_MODEL))
        self.has_bge = bool(use_bge and _local_model_cached(BGE_EMB_MODEL))
        self._lock = threading.Lock()
        self._models: dict[str, tuple] = {}
        self._mem_cache: dict[tuple[str, str], np.ndarray] = {}

    @property
    def available(self) -> bool:
        return self.has_qwen or self.has_bge

    def signature(self) -> str:
        parts = []
        if self.has_qwen:
            parts.append(f"qwen:{QWEN_EMB_MODEL}")
        if self.has_bge:
            parts.append(f"bge:{BGE_EMB_MODEL}")
        return hashlib.sha256(f"frozen_sem_v1|{'|'.join(parts)}|ml={self.max_len}".encode("utf-8")).hexdigest()[:16]

    def _ensure_model(self, which: str):
        if which in self._models:
            return self._models[which]
        torch, AutoTokenizer, AutoModel = _import_hf()
        dev = _select_device(torch)
        model_name = QWEN_EMB_MODEL if which == "qwen" else BGE_EMB_MODEL
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        if which == "qwen":
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            dtype = torch.bfloat16 if dev.type == "mps" else torch.float32
        else:
            dtype = torch.float32
        mdl = AutoModel.from_pretrained(model_name, local_files_only=True, dtype=dtype).to(dev).eval()
        self._models[which] = (torch, dev, tok, mdl)
        return self._models[which]

    @staticmethod
    def _batch_hash(which: str, texts: list[str], max_len: int) -> str:
        h = hashlib.sha256()
        h.update(f"{which}|ml={max_len}|n={len(texts)}|".encode("utf-8"))
        for t in texts:
            h.update(t[:120].encode("utf-8", errors="ignore"))
            h.update(b"\x00")
        return h.hexdigest()[:20]

    def encode_batch(self, texts: list[str], *, which: str = "qwen", cache_tag: str | None = None) -> np.ndarray | None:
        if not texts:
            return None
        if (which == "qwen" and not self.has_qwen) or (which == "bge" and not self.has_bge):
            return None
        key_hash = self._batch_hash(which, texts, self.max_len)
        cpath = None
        if cache_tag:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cpath = self.cache_dir / f"{cache_tag}_{which}_{key_hash}.npy"
            if cpath.exists():
                arr = np.load(cpath)
                if arr.shape[0] == len(texts) and np.isfinite(arr).all():
                    return arr.astype(np.float32)

        with self._lock:
            if cpath is not None and cpath.exists():
                arr = np.load(cpath)
                if arr.shape[0] == len(texts) and np.isfinite(arr).all():
                    return arr.astype(np.float32)
            torch, dev, tok, mdl = self._ensure_model(which)
            bs = 24 if which == "qwen" else 64
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            dim = int(mdl.config.hidden_size)
            arr = np.zeros((len(texts), dim), dtype=np.float32)
            with torch.no_grad():
                for b_idx, st in enumerate(range(0, len(order), bs)):
                    idxs = order[st:st + bs]
                    batch = [texts[i][:120] for i in idxs]
                    enc = tok(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(dev)
                    hs = mdl(**enc).last_hidden_state.float()
                    emb = hs[:, -1] if which == "qwen" else hs[:, 0]
                    emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy().astype(np.float32)
                    for pos, orig_i in enumerate(idxs):
                        arr[orig_i] = emb[pos]
                    if b_idx % 40 == 39 and dev.type == "mps":
                        torch.mps.empty_cache()
            if not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            if cpath is not None:
                tmp = cpath.with_suffix(".tmp.npy")
                np.save(tmp, arr)
                os.replace(tmp, cpath)
            return arr

    def encode_one(self, text: str, *, which: str = "qwen") -> np.ndarray | None:
        key = (which, text[:120])
        cached = self._mem_cache.get(key)
        if cached is not None:
            return cached
        arr = self.encode_batch([text], which=which)
        if arr is None or arr.shape[0] != 1:
            return None
        vec = arr[0]
        if len(self._mem_cache) < 8192:
            self._mem_cache[key] = vec
        return vec

    def encode_texts_for_graph(self, texts: list[str]) -> np.ndarray | None:
        """Drop-in zero-training dual-view encoder callback for SkillGraph.retrieve_with_scores."""
        if not texts:
            return None
        if len(texts) == 1:
            q = self.encode_one(texts[0], which="qwen") if self.has_qwen else None
            b = self.encode_one(texts[0], which="bge") if self.has_bge else None
            if q is not None and b is not None:
                v = np.concatenate([0.7746 * q, 0.6325 * b]).astype(np.float32)
                return v.reshape(1, -1)
            if q is not None:
                return q.reshape(1, -1)
            if b is not None:
                return b.reshape(1, -1)
            return None
        eq = self.encode_batch(texts, which="qwen") if self.has_qwen else None
        eb = self.encode_batch(texts, which="bge") if self.has_bge else None
        if eq is not None and eb is not None:
            return np.hstack([0.7746 * eq, 0.6325 * eb]).astype(np.float32)
        return eq if eq is not None else eb

    def release(self) -> None:
        """Free GPU/MPS weights after offline indexing while keeping lazy reload available."""
        with self._lock:
            self._models.clear()
            try:
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
