"""Unified prescribing baselines implementing `BaseAgent`."""
from __future__ import annotations

import collections
from typing import Any, Mapping

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import HerbNormalizer
from .schema import BaseAgent, CaseInput, MemoryRecord, MemoryState, Prediction


class GlobalFrequentBaseline(BaseAgent):
    """Outputs the globally most frequent herbs in revealed training memory."""

    name = "global_freq"

    def __init__(self, top_k: int = 10) -> None:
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
    """Lazy TF-IDF index over MemoryState, automatically rebuilt when memory changes."""

    def __init__(self, ngram_range: tuple[int, int] = (2, 4), max_features: int = 80000) -> None:
        self.ngram_range = ngram_range
        self.max_features = max_features
        self._cached_ver: int = -1
        self._recs: list[MemoryRecord] = []
        self._vec: TfidfVectorizer | None = None
        self._mat = None

    def ensure(self, memory: MemoryState) -> None:
        if memory.version == self._cached_ver:
            return
        recs = memory.records()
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

    def __init__(self, k: int = 10, top_k: int = 15, weighted: bool = True) -> None:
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
    "你是资深中医临床医师。请根据患者病历信息完成辨证论治并开具中药处方。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出 Markdown 代码块或任何多余解释：\n"
    '{"syndrome": ["证候1", ...], "treatment": ["治法1", ...], "formula": ["基础方剂1", ...], "herbs": ["核心君药1", "核心药2", ...]}\n'
    "要求：\n"
    "1. herbs 为按临床重要性（君臣佐使/核心程度）排序的 10~18 味纯中药名称列表，不要包含剂量、克数或括号说明；\n"
    "2. 前 5 味药必须是最核心的主药；\n"
    "3. syndrome、treatment、formula 使用规范中医术语列表。"
)


def _extract_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [s.strip() for s in val.replace("、", ",").replace("，", ",").split(",") if s.strip()]
    return []


class ZeroShotLLMBaseline(BaseAgent):
    """Zero-shot LLM baseline, with optional controlled oracle rationale-injection modes."""

    def __init__(
        self,
        llm_client,
        *,
        normalizer: HerbNormalizer | None = None,
        oracle_mode: str | None = None,
        oracle_hints: Mapping[str, Mapping[str, Any]] | None = None,
        task_name: str | None = None,
        temperature: float = 0.0,
        max_herbs: int = 25,
    ) -> None:
        if oracle_mode not in {None, "syndrome_treatment", "syndrome_treatment_formula"}:
            raise ValueError(f"Unsupported oracle_mode: {oracle_mode!r}")
        if oracle_mode is not None and oracle_hints is None:
            raise ValueError("oracle_hints is required when oracle_mode is set")
        self.llm = llm_client
        self.normalizer = normalizer or HerbNormalizer()
        self.oracle_mode = oracle_mode
        self.oracle_hints = oracle_hints or {}
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        self.name = task_name or (f"oracle_{oracle_mode}" if oracle_mode else "zero_shot_llm")

    def _build_messages(self, case_input: CaseInput) -> list[dict[str, str]]:
        lines = [f"患者病历：\n{case_input.text}"]
        if self.oracle_mode is not None:
            hint = self.oracle_hints.get(case_input.case_id) or {}
            syn = list(hint.get("syndrome") or [])
            trt = list(hint.get("treatment") or [])
            lines.append(f"\n主治医生已确定的中医证候：{syn}")
            lines.append(f"主治医生已确定的中医治法：{trt}")
            if self.oracle_mode == "syndrome_treatment_formula":
                frm = list(hint.get("formula") or [])
                lines.append(f"主治医生已选定的基础方剂：{frm}")
            lines.append("\n请严格遵循上述已确定的临床辨证/治法（及基础方剂），给出具体中药处方 JSON。")
        else:
            lines.append("\n请给出中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。")
        return [
            {"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        messages = self._build_messages(case_input)
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=f"{self.name}:{case_input.case_id}",
            temperature=self.temperature,
        )
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta={"method": self.name, "cached": res.cached},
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
                meta={"method": self.name, "cached": res.cached},
            )
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta={"method": self.name, "cached": res.cached},
        )


class CaseRAGBaseline(BaseAgent):
    """Case-RAG baseline: retrieves k=5 train neighbors showing ONLY symptoms + expert herbs."""

    name = "case_rag"

    def __init__(
        self,
        llm_client,
        *,
        k: int = 5,
        normalizer: HerbNormalizer | None = None,
        task_name: str = "case_rag",
        temperature: float = 0.0,
        max_herbs: int = 25,
        max_neighbor_chars: int = 320,
    ) -> None:
        self.llm = llm_client
        self.k = int(k)
        self.normalizer = normalizer or HerbNormalizer()
        self.name = task_name
        self.temperature = float(temperature)
        self.max_herbs = int(max_herbs)
        self.max_neighbor_chars = int(max_neighbor_chars)
        self._index = _TfidfMemoryIndex()

    def _build_messages(self, case_input: CaseInput, neighbors: list[tuple[float, MemoryRecord]]) -> list[dict[str, str]]:
        blocks = []
        for idx, (sim, rec) in enumerate(neighbors, 1):
            snippet = rec.text[: self.max_neighbor_chars]
            if len(rec.text) > self.max_neighbor_chars:
                snippet += "..."
            # Strictly show ONLY retrieved symptom text + expert herbs (no hidden rationale!)
            blocks.append(f"[参考病例{idx} 相似度={sim:.2f}]\n病历：{snippet}\n专家处方：{'、'.join(rec.herbs)}")
        ref_section = "\n\n".join(blocks) if blocks else "（暂无历史参考病例）"
        user_msg = (
            f"以下是检索到的 {len(neighbors)} 例相似历史病例及其专家处方（仅供参考，请结合当前患者具体症状辩证调整）：\n\n"
            f"{ref_section}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请给出当前患者的中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
        )
        return [
            {"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        neighbors = self._index.query(case_input, memory, k=self.k)
        messages = self._build_messages(case_input, neighbors)
        res = self.llm.chat_json(
            messages,
            task=self.name,
            sample_key=f"{self.name}:{case_input.case_id}",
            temperature=self.temperature,
        )
        if not res.ok or not isinstance(res.data, dict):
            return Prediction(
                case_id=case_input.case_id,
                ok=False,
                error=res.error or "invalid_json",
                raw_response=res.raw,
                meta={"method": self.name, "cached": res.cached, "neighbor_ids": [r.case_id for _, r in neighbors]},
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
                meta={"method": self.name, "cached": res.cached, "neighbor_ids": [r.case_id for _, r in neighbors]},
            )
        return Prediction(
            case_id=case_input.case_id,
            herbs=herbs,
            syndrome=syn,
            treatment=trt,
            formula=frm,
            ok=True,
            raw_response=res.raw,
            meta={
                "method": self.name,
                "cached": res.cached,
                "neighbor_ids": [r.case_id for _, r in neighbors],
                "top_sim": round(neighbors[0][0], 4) if neighbors else 0.0,
            },
        )
