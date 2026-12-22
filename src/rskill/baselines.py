"""Unified prescribing baselines implementing `BaseAgent`."""
from __future__ import annotations

import collections
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import HerbNormalizer
from .schema import BaseAgent, CaseInput, MemoryRecord, MemoryState, Prediction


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


def clip_text(text: str, max_chars: int = 320) -> str:
    s = str(text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "..."


def select_kmeans_prototypes(
    train_cases: Sequence[CaseInput],
    m: int,
    *,
    random_state: int = 42,
    n_init: int = 10,
) -> list[int]:
    """Select `m` real training cases closest to TF-IDF KMeans(`n_clusters=m`) centroids.

    Shared deterministic prototype selector reused identically across P2-A2 and Stage 7.
    Returns sorted indices into `train_cases`.
    """
    n = len(train_cases)
    if m <= 0:
        return []
    if m >= n:
        return list(range(n))
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
        min_df=2 if n >= 20 else 1,
        max_features=80000,
    )
    X = vec.fit_transform([c.text for c in train_cases])
    km = KMeans(n_clusters=m, random_state=random_state, n_init=n_init)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_  # shape (m, d)
    # Squared Euclidean distance on L2-normalized rows: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    x_norm2 = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    c_norm2 = np.sum(centers * centers, axis=1)
    dots = np.asarray(X @ centers.T)

    selected: list[int] = []
    used: set[int] = set()
    for ci in range(m):
        members = np.where(labels == ci)[0]
        if len(members) > 0:
            dists = x_norm2[members] + c_norm2[ci] - 2.0 * dots[members, ci]
            order = members[np.argsort(dists, kind="mergesort")]
            chosen = None
            for idx in order:
                if int(idx) not in used:
                    chosen = int(idx)
                    break
            if chosen is not None:
                selected.append(chosen)
                used.add(chosen)
                continue
        # Fallback for any degenerate empty cluster: closest unused training point to centroid
        all_dists = x_norm2 + c_norm2[ci] - 2.0 * dots[:, ci]
        for idx in np.argsort(all_dists, kind="mergesort"):
            if int(idx) not in used:
                selected.append(int(idx))
                used.add(int(idx))
                break
    assert len(selected) == m
    return sorted(selected)


def select_kmeans_prototype_cases(
    train_cases: Sequence[CaseInput],
    m: int,
    *,
    random_state: int = 42,
    n_init: int = 10,
) -> list[CaseInput]:
    """Return the `m` deterministic TF-IDF k-means prototype `CaseInput` objects in stream order."""
    idxs = select_kmeans_prototypes(train_cases, m, random_state=random_state, n_init=n_init)
    return [train_cases[i] for i in idxs]


def memory_records_tokens(
    records: Sequence[MemoryRecord],
    *,
    clipped: bool = False,
    max_chars: int = 320,
) -> int:
    """Compute memory token count using the exact P2-A2 `estimate_tokens(text + herbs)` scale."""
    total = 0
    for rec in records:
        txt = clip_text(rec.text, max_chars) if clipped else rec.text
        herbs_str = "、".join(rec.herbs)
        total += estimate_tokens(f"{txt}\n{herbs_str}")
    return int(total)


class GlobalFrequentBaseline(BaseAgent):
    """Outputs the globally most frequent herbs in revealed training memory."""

    name = "global_freq"

    def __init__(self, top_k: int = 20) -> None:
        self.top_k = int(top_k)
        self._cached_ver: int = -1
        self._ranked: list[str] = []

    def _refresh(self, memory: MemoryState) -> None:
        if memory.version == self._cached_ver:
            return
        cnt: collections.Counter[str] = collections.Counter()
        for rec in memory.records():
            for h in set(rec.herbs):
                cnt[h] += 1
        self._ranked = [h for h, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
        self._cached_ver = memory.version

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        self._refresh(memory)
        return Prediction(
            case_id=case_input.case_id,
            herbs=self._ranked[: self.top_k],
            ok=True,
            meta={"method": self.name},
        )


class _TfidfMemoryIndex:
    """Lazy TF-IDF index over MemoryState, automatically rebuilt when memory changes.

    When `allowed_case_ids` is supplied, the index is strictly restricted to those
    training records (preserving deterministic order) and NEVER reads outside records.
    """

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int = 80000,
        allowed_case_ids: Sequence[str] | None = None,
    ) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.allowed_case_ids: tuple[str, ...] | None = (
            tuple(str(cid) for cid in allowed_case_ids) if allowed_case_ids is not None else None
        )
        self._cached_ver: int = -1
        self._recs: list[MemoryRecord] = []
        self._vec: TfidfVectorizer | None = None
        self._mat = None

    def pool_records(self, memory: MemoryState) -> list[MemoryRecord]:
        self.ensure(memory)
        return list(self._recs)

    def ensure(self, memory: MemoryState) -> None:
        if memory.version == self._cached_ver:
            return
        all_recs = memory.records()
        if self.allowed_case_ids is not None:
            by_id = {r.case_id: r for r in all_recs}
            recs = [by_id[cid] for cid in self.allowed_case_ids if cid in by_id]
        else:
            recs = all_recs
        self._recs = recs
        if recs:
            self._vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.ngram_range,
                sublinear_tf=True,
                min_df=2 if len(recs) >= 20 else 1,
                max_features=self.max_features,
            )
            self._mat = self._vec.fit_transform([r.text for r in recs])
        else:
            self._vec = None
            self._mat = None
        self._cached_ver = memory.version

    def query(
        self,
        case_input: CaseInput,
        memory: MemoryState,
        *,
        k: int = 10,
    ) -> list[tuple[float, MemoryRecord]]:
        self.ensure(memory)
        if not self._recs or self._vec is None or self._mat is None:
            return []
        q = self._vec.transform([case_input.text])
        sims = (self._mat @ q.T).toarray().ravel()
        # Exclude self and any exact text_key twins
        valid_mask = np.array(
            [
                (r.case_id != case_input.case_id) and (r.text_key != case_input.text_key)
                for r in self._recs
            ],
            dtype=bool,
        )
        if not valid_mask.any():
            return []
        sims = np.where(valid_mask, sims, -1.0)
        n_valid = int(valid_mask.sum())
        top_n = min(k, n_valid)
        if top_n <= 0:
            return []
        if top_n < len(sims):
            part = np.argpartition(-sims, top_n - 1)[:top_n]
            order = part[np.argsort(-sims[part], kind="mergesort")]
        else:
            order = np.argsort(-sims, kind="mergesort")
        return [(float(sims[i]), self._recs[i]) for i in order if sims[i] >= 0.0]


class KNNVotingBaseline(BaseAgent):
    """TF-IDF cosine kNN herb-voting baseline strictly isolated by case_id & text_key."""

    name = "knn_voting"

    def __init__(self, k: int = 10, top_k: int = 20, weighted: bool = True) -> None:
        self.k = int(k)
        self.top_k = int(top_k)
        self.weighted = bool(weighted)
        self._index = _TfidfMemoryIndex()

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        neighbors = self._index.query(case_input, memory, k=self.k)
        scores: collections.Counter[str] = collections.Counter()
        for sim, rec in neighbors:
            w = max(sim, 1e-6) if self.weighted else 1.0
            for h in set(rec.herbs):
                scores[h] += w
        ranked = [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_k]]
        return Prediction(
            case_id=case_input.case_id,
            herbs=ranked,
            ok=True,
            meta={
                "method": self.name,
                "k": self.k,
                "neighbor_ids": [r.case_id for _, r in neighbors],
                "top_sim": round(neighbors[0][0], 4) if neighbors else 0.0,
            },
        )


_PRESCRIBE_SYSTEM_PROMPT = (
    "你是资深中医临床医师。请根据患者病历信息完成辨证论治并开具完整中药处方。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出 Markdown 代码块或任何多余解释：\n"
    '{"syndrome": ["证候1", ...], "treatment": ["治法1", ...], "formula": ["基础方剂1", ...], "herbs": ["核心君药1", "核心药2", ...]}\n'
    "要求：\n"
    "1. herbs 为按临床重要性（君臣佐使/核心程度）从高到低排序的完整中药处方列表，必须输出至少 15 味（建议 15~20 味）纯中药名称，不要包含剂量、克数或括号说明；\n"
    "2. 前 5 味药必须是最核心的主药（君药与主臣药），第 6~15 味及之后按佐使次序排列；\n"
    "3. syndrome、treatment、formula 使用规范中医术语列表。"
)


def build_doctor_herb_profile(memory: MemoryState, top_n: int = 30) -> list[tuple[str, int, float]]:
    """Compute doctor Top-N herb usage rates strictly from revealed training `memory` (`train[:step]`)."""
    recs = memory.records()
    n = len(recs)
    if n == 0 or top_n <= 0:
        return []
    cnt: collections.Counter[str] = collections.Counter()
    for rec in recs:
        for h in set(rec.herbs):
            cnt[h] += 1
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[: int(top_n)]
    return [(h, int(c), float(c) / float(n)) for h, c in ranked]


def format_doctor_herb_profile(memory: MemoryState, top_n: int = 30) -> str:
    """Render Top-N herb profile from revealed training `memory` for prior-controlled baselines."""
    prof = build_doctor_herb_profile(memory, top_n=top_n)
    n = len(memory)
    if not prof:
        return "（当前尚无历史病例用药统计）"
    parts = [f"{i}. {h}({rate * 100:.1f}%)" for i, (h, _, rate) in enumerate(prof, 1)]
    return (
        f"该主治医生在已揭晓的 {n} 例历史训练病例中频次最高的 Top-{len(prof)} 常用中药及使用率（%）：\n"
        + "、".join(parts)
    )


def _extract_list(val: Any) -> list[str]:
    def item_text(item: Any) -> str:
        if isinstance(item, str):
            text = item.strip()
            if text.startswith(("{", "[")) and ":" in text:
                return ""
            return text
        if isinstance(item, Mapping):
            for key in ("name", "herb", "item", "title"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    if isinstance(val, (list, tuple)):
        return [text for item in val if (text := item_text(item))]
    if isinstance(val, str) and val.strip():
        parts = [s.strip() for s in val.replace("\u3001", ",").replace("\uff0c", ",").split(",") if s.strip()]
        return [part for part in parts if not (part.startswith(("{", "[")) and ":" in part)]
    if isinstance(val, Mapping):
        text = item_text(val)
        return [text] if text else []
    return []


class ZeroShotLLMBaseline(BaseAgent):
    """Zero-shot LLM baseline, with optional controlled oracle or doctor-profile modes."""

    def __init__(
        self,
        llm_client,
        *,
        normalizer: HerbNormalizer | None = None,
        oracle_mode: str | None = None,
        oracle_hints: Mapping[str, Mapping[str, Any]] | None = None,
        include_doctor_profile: bool = False,
        profile_top_n: int = 30,
        task_name: str | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        if oracle_mode not in {None, "syndrome_treatment", "syndrome_treatment_formula"}:
            raise ValueError(f"Unsupported oracle_mode: {oracle_mode!r}")
        if oracle_mode is not None and oracle_hints is None:
            raise ValueError("oracle_hints is required when oracle_mode is set")
        self.llm = llm_client
        self.normalizer = normalizer or HerbNormalizer()
        self.oracle_mode = oracle_mode
        self.oracle_hints = oracle_hints or {}
        self.include_doctor_profile = bool(include_doctor_profile)
        self.profile_top_n = int(profile_top_n)
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        if task_name:
            self.name = task_name
        elif oracle_mode:
            self.name = f"oracle_{oracle_mode}"
        elif self.include_doctor_profile:
            self.name = "zero_shot_profile"
        else:
            self.name = "zero_shot_llm"

    def _build_messages(self, case_input: CaseInput, memory: MemoryState | None = None) -> list[dict[str, str]]:
        lines: list[str] = []
        if self.include_doctor_profile and memory is not None:
            lines.append(format_doctor_herb_profile(memory, top_n=self.profile_top_n))
            lines.append("")
        lines.append(f"患者病历：\n{case_input.text}")
        if self.oracle_mode is not None:
            hint = self.oracle_hints.get(case_input.case_id) or {}
            syn = list(hint.get("syndrome") or [])
            trt = list(hint.get("treatment") or [])
            lines.append(f"\n主治医生已确定的中医证候：{syn}")
            lines.append(f"主治医生已确定的中医治法：{trt}")
            if self.oracle_mode == "syndrome_treatment_formula":
                frm = list(hint.get("formula") or [])
                lines.append(f"主治医生已选定的基础方剂：{frm}")
            lines.append("\n请严格遵循上述已确定的临床辨证/治法（及基础方剂），给出按重要性排序的完整中药处方（至少15味）JSON。")
        elif self.include_doctor_profile:
            lines.append("\n请结合该医生的常用药谱习惯与当前患者具体症状完成辨证论治，给出中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。")
        else:
            lines.append("\n请给出中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。")
        return [
            {"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        messages = self._build_messages(case_input, memory)
        skey = (
            f"{self.name}:{case_input.case_id}:n{len(memory)}"
            if self.include_doctor_profile
            else f"{self.name}:{case_input.case_id}"
        )
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=skey,
            temperature=self.temperature,
        )
        base_meta = {
            "method": self.name,
            "cached": res.cached,
            "finish_reason": str(getattr(res, "finish_reason", "")),
            "endpoint_id": str(getattr(res, "endpoint_id", "") or getattr(self.llm, "endpoint_id", "")),
        }
        if self.include_doctor_profile:
            base_meta["profile_n_train"] = len(memory)
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta=base_meta,
            )
        herbs = self.normalizer.normalize_list(_extract_list(res.data.get("herbs")))[: self.max_herbs]
        syn = _extract_list(res.data.get("syndrome"))
        trt = _extract_list(res.data.get("treatment"))
        frm = _extract_list(res.data.get("formula"))
        if not herbs:
            return Prediction(
                case_id=case_input.case_id,
                syndrome=syn,
                treatment=trt,
                formula=frm,
                ok=False,
                error="empty_prescription",
                raw_response=res.raw,
                meta=base_meta,
            )
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta=base_meta,
        )


class CaseRAGBaseline(BaseAgent):
    """Case-RAG baseline: retrieves k train neighbors showing ONLY symptoms + expert herbs,
    with optional Top-30 doctor herb profile from revealed training memory."""

    name = "case_rag"

    def __init__(
        self,
        llm_client,
        *,
        k: int = 5,
        normalizer: HerbNormalizer | None = None,
        include_doctor_profile: bool = False,
        profile_top_n: int = 30,
        task_name: str = "case_rag",
        temperature: float = 0.0,
        max_herbs: int = 30,
        max_neighbor_chars: int = 320,
    ) -> None:
        self.llm = llm_client
        self.k = int(k)
        self.normalizer = normalizer or HerbNormalizer()
        self.include_doctor_profile = bool(include_doctor_profile)
        self.profile_top_n = int(profile_top_n)
        self.name = task_name
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        self.max_neighbor_chars = int(max_neighbor_chars)
        self._index = _TfidfMemoryIndex()

    def _build_messages(
        self,
        case_input: CaseInput,
        neighbors: list[tuple[float, MemoryRecord]],
        memory: MemoryState | None = None,
    ) -> list[dict[str, str]]:
        blocks = []
        for idx, (sim, rec) in enumerate(neighbors, 1):
            snippet = rec.text[: self.max_neighbor_chars]
            if len(rec.text) > self.max_neighbor_chars:
                snippet += "..."
            # Strictly show ONLY retrieved symptom text + expert herbs (no hidden rationale!)
            blocks.append(f"[参考病例{idx} 相似度={sim:.2f}]\n病历：{snippet}\n专家处方：{'、'.join(rec.herbs)}")
        ref_section = "\n\n".join(blocks) if blocks else "（暂无历史参考病例）"
        prefix = ""
        if self.include_doctor_profile and memory is not None:
            prefix = format_doctor_herb_profile(memory, top_n=self.profile_top_n) + "\n\n"
        user_msg = (
            f"{prefix}"
            f"以下是检索到的 {len(neighbors)} 例相似历史病例及其专家处方（仅供参考，请结合当前患者具体症状辩证调整）：\n\n"
            f"{ref_section}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请给出当前患者的中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。"
        )
        return [
            {"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        neighbors = self._index.query(case_input, memory, k=self.k)
        messages = self._build_messages(case_input, neighbors, memory)
        skey = (
            f"{self.name}:{case_input.case_id}:n{len(memory)}"
            if self.include_doctor_profile
            else f"{self.name}:{case_input.case_id}"
        )
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=skey,
            temperature=self.temperature,
        )
        base_meta: dict[str, Any] = {
            "method": self.name,
            "cached": res.cached,
            "finish_reason": str(getattr(res, "finish_reason", "")),
            "endpoint_id": str(getattr(res, "endpoint_id", "") or getattr(self.llm, "endpoint_id", "")),
            "neighbor_ids": [r.case_id for _, r in neighbors],
        }
        if self.include_doctor_profile:
            base_meta["profile_n_train"] = len(memory)
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta=base_meta,
            )
        herbs = self.normalizer.normalize_list(_extract_list(res.data.get("herbs")))[: self.max_herbs]
        syn = _extract_list(res.data.get("syndrome"))
        trt = _extract_list(res.data.get("treatment"))
        frm = _extract_list(res.data.get("formula"))
        if not herbs:
            return Prediction(
                case_id=case_input.case_id,
                syndrome=syn,
                treatment=trt,
                formula=frm,
                ok=False,
                error="empty_prescription",
                raw_response=res.raw,
                meta=base_meta,
            )
        base_meta["top_sim"] = round(neighbors[0][0], 4) if neighbors else 0.0
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta=base_meta,
        )


class CasebookBaseline(BaseAgent):
    """Low-budget Casebook reference baseline (`casebook_{10,25,50}`).

    Injects ALL `m` k-means prototype `(x, y)` cases directly into the prompt in
    deterministic order WITHOUT retrieval, strictly hiding physician rationales
    (`syndrome` / `treatment` / `formula` / `disease`).
    """

    name = "casebook"

    def __init__(
        self,
        llm_client,
        *,
        pool_case_ids: Sequence[str] | None = None,
        normalizer: HerbNormalizer | None = None,
        task_name: str = "casebook",
        temperature: float = 0.0,
        max_herbs: int = 30,
        max_case_chars: int | None = None,
    ) -> None:
        self.llm = llm_client
        self.pool_case_ids: tuple[str, ...] | None = (
            tuple(str(cid) for cid in pool_case_ids) if pool_case_ids is not None else None
        )
        self.normalizer = normalizer or HerbNormalizer()
        self.name = task_name
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        self.max_case_chars = int(max_case_chars) if max_case_chars is not None else None

    def _select_pool_records(self, case_input: CaseInput, memory: MemoryState) -> list[MemoryRecord]:
        all_recs = memory.records()
        if self.pool_case_ids is not None:
            by_id = {r.case_id: r for r in all_recs}
            pool = [by_id[cid] for cid in self.pool_case_ids if cid in by_id]
        else:
            pool = all_recs
        return [
            r
            for r in pool
            if (r.case_id != case_input.case_id) and (r.text_key != case_input.text_key)
        ]

    def _build_messages(
        self,
        case_input: CaseInput,
        pool_records: list[MemoryRecord],
    ) -> list[dict[str, str]]:
        blocks: list[str] = []
        for idx, rec in enumerate(pool_records, 1):
            txt = clip_text(rec.text, self.max_case_chars) if self.max_case_chars is not None else rec.text
            # Strictly show ONLY symptom text + expert herbs (NEVER expose hidden rationale!)
            blocks.append(f"[原型病例{idx}]\n病历：{txt}\n专家处方：{'、'.join(rec.herbs)}")
        ref_section = "\n\n".join(blocks) if blocks else "（暂无历史原型病例）"
        user_msg = (
            f"以下是该主治医生的 {len(pool_records)} 例代表性原型历史病例及其专家处方"
            "（按固定顺序完整提供，不做检索；请结合该医生的用药习惯与当前患者具体症状辨证开方）：\n\n"
            f"{ref_section}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请给出当前患者的中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。"
        )
        return [
            {"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        pool_recs = self._select_pool_records(case_input, memory)
        messages = self._build_messages(case_input, pool_recs)
        mem_tok_full = memory_records_tokens(pool_recs, clipped=False)
        mem_tok_clip = memory_records_tokens(pool_recs, clipped=True)
        prompt_est_tok = estimate_tokens(messages[0]["content"]) + estimate_tokens(messages[1]["content"])

        skey = f"{self.name}:{case_input.case_id}:m{len(pool_recs)}"
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=skey,
            temperature=self.temperature,
        )
        usage = dict(getattr(res, "usage", None) or {})
        base_meta: dict[str, Any] = {
            "method": self.name,
            "pool_size": len(pool_recs),
            "pool_case_ids": [r.case_id for r in pool_recs],
            "memory_tokens": mem_tok_full,
            "memory_tokens_clipped": mem_tok_clip,
            "prompt_est_tokens": prompt_est_tok,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "cached": bool(res.cached),
            "finish_reason": str(getattr(res, "finish_reason", "")),
            "endpoint_id": str(getattr(res, "endpoint_id", "") or getattr(self.llm, "endpoint_id", "")),
        }
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta=base_meta,
            )
        herbs = self.normalizer.normalize_list(_extract_list(res.data.get("herbs")))[: self.max_herbs]
        syn = _extract_list(res.data.get("syndrome"))
        trt = _extract_list(res.data.get("treatment"))
        frm = _extract_list(res.data.get("formula"))
        if not herbs:
            return Prediction(
                case_id=case_input.case_id,
                syndrome=syn,
                treatment=trt,
                formula=frm,
                ok=False,
                error="empty_prescription",
                raw_response=res.raw,
                meta=base_meta,
            )
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta=base_meta,
        )


class CaseRAGPoolBaseline(CaseRAGBaseline):
    """Low-budget Case-RAG baseline (`case_rag_k5_pool_{10,25,50}`).

    Strictly restricts TF-IDF retrieval to the `m` k-means prototype cases (NEVER reads
    outside the pool), retrieves top-`k` (default 5) neighbors by TF-IDF cosine similarity,
    and uses the exact same `(x, y)` prompt format as `CaseRAGBaseline` (0 hidden rationale).
    """

    name = "case_rag_pool"

    def __init__(
        self,
        llm_client,
        *,
        k: int = 5,
        pool_case_ids: Sequence[str] | None = None,
        normalizer: HerbNormalizer | None = None,
        task_name: str = "case_rag_pool",
        temperature: float = 0.0,
        max_herbs: int = 30,
        max_neighbor_chars: int = 320,
    ) -> None:
        super().__init__(
            llm_client,
            k=k,
            normalizer=normalizer,
            include_doctor_profile=False,
            task_name=task_name,
            temperature=temperature,
            max_herbs=max_herbs,
            max_neighbor_chars=max_neighbor_chars,
        )
        self.pool_case_ids: tuple[str, ...] | None = (
            tuple(str(cid) for cid in pool_case_ids) if pool_case_ids is not None else None
        )
        self._index = _TfidfMemoryIndex(allowed_case_ids=self.pool_case_ids)

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        pool_recs = self._index.pool_records(memory)
        neighbors = self._index.query(case_input, memory, k=self.k)
        # Belt-and-suspenders guard: retrieved neighbors must strictly belong to the pool
        pool_id_set = {r.case_id for r in pool_recs}
        for _, rec in neighbors:
            if rec.case_id not in pool_id_set:
                raise RuntimeError(f"CaseRAGPoolBaseline retrieved out-of-pool case {rec.case_id}")

        messages = self._build_messages(case_input, neighbors, memory=None)
        mem_tok_full = memory_records_tokens(pool_recs, clipped=False)
        mem_tok_clip = memory_records_tokens(pool_recs, clipped=True)
        prompt_est_tok = estimate_tokens(messages[0]["content"]) + estimate_tokens(messages[1]["content"])

        skey = f"{self.name}:{case_input.case_id}:m{len(pool_recs)}:k{self.k}"
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=skey,
            temperature=self.temperature,
        )
        usage = dict(getattr(res, "usage", None) or {})
        base_meta: dict[str, Any] = {
            "method": self.name,
            "k": self.k,
            "pool_size": len(pool_recs),
            "pool_case_ids": [r.case_id for r in pool_recs],
            "neighbor_ids": [r.case_id for _, r in neighbors],
            "memory_tokens": mem_tok_full,
            "memory_tokens_clipped": mem_tok_clip,
            "prompt_est_tokens": prompt_est_tok,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "cached": bool(res.cached),
            "finish_reason": str(getattr(res, "finish_reason", "")),
            "endpoint_id": str(getattr(res, "endpoint_id", "") or getattr(self.llm, "endpoint_id", "")),
        }
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta=base_meta,
            )
        herbs = self.normalizer.normalize_list(_extract_list(res.data.get("herbs")))[: self.max_herbs]
        syn = _extract_list(res.data.get("syndrome"))
        trt = _extract_list(res.data.get("treatment"))
        frm = _extract_list(res.data.get("formula"))
        if not herbs:
            return Prediction(
                case_id=case_input.case_id,
                syndrome=syn,
                treatment=trt,
                formula=frm,
                ok=False,
                error="empty_prescription",
                raw_response=res.raw,
                meta=base_meta,
            )
        base_meta["top_sim"] = round(neighbors[0][0], 4) if neighbors else 0.0
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta=base_meta,
        )
