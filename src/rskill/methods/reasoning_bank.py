"""ReasoningBank (Ouyang et al., Google Cloud AI Research, 2025, without MaTTS)."""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ..data import HerbNormalizer
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .base import (
    UNIFIED_PRESCRIBE_SYSTEM_PROMPT,
    Embedder,
    EvolvingAgent,
    TfidfSVDEmbedder,
    clip_text,
    format_herb_list,
    gold_herbs_only,
    herb_diff_summary,
    parse_prescription_response,
)

_RB_DISTILL_SUCCESS_SYSTEM = (
    "你是 ReasoningBank 记忆蒸馏模块（成功分支）。本次处方预测与主治医生真实处方高度一致。\n"
    "请提炼 1 条可迁移、可复用的临床思维与开方策略条目（ReasoningBank Memory Item），\n"
    "重点记录哪些症状/舌脉特征决定了核心药群与辨证方向，便于后续相似病例检索复用。\n"
    "请严格仅输出一个合法 JSON 对象：\n"
    '{"items": [{"title": "简短策略标题（<=18字）", "description": "一句话适用场景与核心结论（<=40字）", "content": "具体可操作的辨证要点与核心用药策略（<=90字）"}]}'
)

_RB_DISTILL_FAILURE_SYSTEM = (
    "你是 ReasoningBank 记忆蒸馏模块（失败分支）。本次处方预测与主治医生真实处方存在明显偏差。\n"
    "请提炼 1 条预防性纠错教训条目（Failure Lesson），明确指出模型误判或漏开该医生核心用药的原因及今后规避策略。\n"
    "请严格仅输出一个合法 JSON 对象：\n"
    '{"items": [{"title": "简短纠偏标题（<=18字）", "description": "一句话错误场景与规避要点（<=40字）", "content": "具体反思：遇到何种症状/舌脉特征应优先选用哪些药、避免哪些误区（<=90字）"}]}'
)


class ReasoningBankAgent(EvolvingAgent):
    """Faithful ReasoningBank implementation (Google 2025, without MaTTS).

    - Maintains a structured memory bank of `{id, title, description, content, outcome}` items.
    - Dual-branch distillation:
      - Success (`P@5 >= success_threshold`): distills reusable reasoning strategy.
      - Failure (`P@5 < success_threshold`): distills preventative error lesson.
    - Semantic vector retrieval via pluggable `Embedder` interface (local `Qwen3-Embedding-0.6B`
      in real experiments, deterministic `TfidfSVDEmbedder` in offline unit tests).
    """

    name = "reasoning_bank"

    _VALID_ABLATION_MODES = ("items_only", "items_plus_source")

    def __init__(
        self,
        llm_client,
        *,
        embedder: Embedder | None = None,
        k_mem: int = 5,
        success_threshold: float = 0.60,
        max_items: int = 200,
        ablation_mode: str = "items_only",
        max_source_chars: int = 260,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        if ablation_mode not in self._VALID_ABLATION_MODES:
            raise ValueError(
                f"Unsupported ReasoningBank ablation_mode {ablation_mode!r}; expected one of {self._VALID_ABLATION_MODES}"
            )
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.ablation_mode = str(ablation_mode)
        self.name = (
            "reasoning_bank"
            if self.ablation_mode == "items_only"
            else f"reasoning_bank_{self.ablation_mode}"
        )
        self.max_source_chars = int(max_source_chars)
        self.embedder: Embedder = embedder if embedder is not None else TfidfSVDEmbedder()
        self.k_mem = int(k_mem)
        self.success_threshold = float(success_threshold)
        self.max_items = int(max_items)

        self.items: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._success_count: int = 0
        self._failure_count: int = 0
        self._emb_matrix: np.ndarray | None = None
        self._emb_dirty: bool = True
        self._lock = threading.RLock()

    @staticmethod
    def _item_index_text(it: dict[str, Any]) -> str:
        return f"{it['title']}\n{it['description']}\n{it['content']}"

    def _ensure_embeddings(self) -> None:
        if not self._emb_dirty:
            return
        if not self.items:
            self._emb_matrix = None
            self._emb_dirty = False
            return
        texts = [self._item_index_text(it) for it in self.items]
        if isinstance(self.embedder, TfidfSVDEmbedder):
            self.embedder.fit_corpus(texts)
        self._emb_matrix = self.embedder.embed(texts)
        self._emb_dirty = False

    def _retrieve_items(self, case_input: CaseInput) -> list[tuple[float, dict[str, Any]]]:
        with self._lock:
            self._ensure_embeddings()
            if not self.items or self._emb_matrix is None:
                return []
            q_vec = self.embedder.embed([case_input.text])[0]
            sims = (self._emb_matrix @ q_vec).ravel()
            valid = np.array(
                [
                    (it.get("source_case_id") != case_input.case_id)
                    and (it.get("source_text_key") != case_input.text_key)
                    for it in self.items
                ],
                dtype=bool,
            )
            if not valid.any():
                return []
            sims = np.where(valid, sims, -2.0)
            top_n = min(self.k_mem, int(valid.sum()))
            if top_n <= 0:
                return []
            if top_n < len(sims):
                part = np.argpartition(-sims, top_n - 1)[:top_n]
                order = part[np.argsort(-sims[part], kind="mergesort")]
            else:
                order = np.argsort(-sims, kind="mergesort")
            return [(float(sims[i]), self.items[i]) for i in order if sims[i] > -1.5]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        retrieved = self._retrieve_items(case_input)
        attached_source_ids: list[str] = []
        if retrieved:
            blocks = []
            for idx, (sim, it) in enumerate(retrieved, 1):
                tag = "成功策略" if it.get("outcome") == "success" else "纠错教训"
                block = (
                    f"[记忆{idx} | {tag} | 相似度={sim:.2f}] {it['title']}\n"
                    f"摘要：{it['description']}\n"
                    f"细则：{it['content']}"
                )
                if self.ablation_mode == "items_plus_source":
                    src_cid = str(it.get("source_case_id") or "")
                    src_rec = memory.get(src_cid) if (src_cid and hasattr(memory, "get")) else None
                    if (
                        src_rec is not None
                        and src_rec.case_id != case_input.case_id
                        and src_rec.text_key != case_input.text_key
                    ):
                        # Strictly attach ONLY raw symptom text + expert herbs (NO hidden rationale!)
                        block += (
                            f"\n[来源训练病例]\n"
                            f"病历：{clip_text(src_rec.text, self.max_source_chars)}\n"
                            f"专家处方：{format_herb_list(src_rec.herbs)}"
                        )
                        attached_source_ids.append(src_rec.case_id)
                blocks.append(block)
            mem_section = "\n\n".join(blocks)
        else:
            mem_section = "（ReasoningBank 尚无历史记忆条目）"

        if self.ablation_mode == "items_plus_source":
            user_msg = (
                f"【检索到的相关推理记忆及对应来源训练病例（ReasoningBank Top-{len(retrieved)}）】\n{mem_section}\n\n"
                f"当前患者病历：\n{case_input.text}\n\n"
                "请参考上述临床推理记忆及来源病例的真实处方，结合当前患者病历辨证施治，输出四字段处方 JSON。"
            )
        else:
            user_msg = (
                f"【检索到的相关推理记忆（ReasoningBank Top-{len(retrieved)}）】\n{mem_section}\n\n"
                f"当前患者病历：\n{case_input.text}\n\n"
                "请参考上述临床推理记忆并结合当前患者病历辨证施治，输出四字段处方 JSON。"
            )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_predict",
            sample_id=f"{self.name}:pred:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        extra_meta: dict[str, Any] = {
            "retrieved_item_ids": [it["id"] for _, it in retrieved],
            "bank_size": len(self.items),
            "embedder": self.embedder.name,
        }
        if self.ablation_mode != "items_only":
            extra_meta["ablation_mode"] = self.ablation_mode
            extra_meta["source_case_ids"] = attached_source_ids
            extra_meta["source_attached_count"] = len(attached_source_ids)
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta=extra_meta,
        )

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)
        is_success = pred.ok and (diff["p@5"] >= self.success_threshold)
        outcome = "success" if is_success else "failure"

        sys_prompt = _RB_DISTILL_SUCCESS_SYSTEM if is_success else _RB_DISTILL_FAILURE_SYSTEM
        user_msg = (
            f"患者病历：{clip_text(case_input.text, 340)}\n"
            f"模型预测前5味：{format_herb_list((pred.herbs if pred.ok else [])[:5])}；"
            f"全预测：{format_herb_list((pred.herbs if pred.ok else [])[:15])}\n"
            f"医生真实处方：{format_herb_list(gold_herbs)}\n"
            f"评估：P@5={diff['p@5']:.2f} | 命中前5：{format_herb_list(diff['hits_top5'])} | "
            f"误开前5：{format_herb_list(diff['wrong_top5'])} | 漏开药：{format_herb_list(diff['missed_gold'])}\n\n"
            "请蒸馏 1 条结构化 ReasoningBank 记忆条目 JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_distill_{outcome}",
            sample_id=f"{self.name}:dist:{outcome}:{case_input.case_id}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=448,
        )
        if res.ok and isinstance(res.data, dict):
            raw_items = res.data.get("items") or []
            if isinstance(raw_items, list):
                with self._lock:
                    for raw in raw_items[:1]:
                        if not isinstance(raw, dict):
                            continue
                        title = str(raw.get("title", "") or "").strip()[:50]
                        desc = str(raw.get("description", "") or "").strip()[:100]
                        content = str(raw.get("content", "") or "").strip()[:220]
                        if not (title and content):
                            continue
                        mid = f"M{self._next_id:03d}"
                        self._next_id += 1
                        self.items.append({
                            "id": mid,
                            "title": title,
                            "description": desc or title,
                            "content": content,
                            "outcome": outcome,
                            "train_p@5": round(diff["p@5"], 4),
                            "source_case_id": case_input.case_id,
                            "source_text_key": case_input.text_key,
                            "created_step": self.steps_seen,
                        })
                        if is_success:
                            self._success_count += 1
                        else:
                            self._failure_count += 1
                    if len(self.items) > self.max_items:
                        self.items = self.items[-self.max_items :]
                    self._emb_dirty = True

    def memory_entry_count(self) -> int:
        return len(self.items)

    def render_memory_text(self) -> str:
        lines = [
            f"# ReasoningBank (n={len(self.items)}, success={self._success_count}, "
            f"failure={self._failure_count}, embedder={self.embedder.name})"
        ]
        for it in self.items:
            lines.append(
                f"- [{it['id']} | {it['outcome']} | P@5={it['train_p@5']:.2f}] "
                f"{it['title']} — {it['description']} | {it['content']}"
            )
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "items": [dict(it) for it in self.items],
            "next_id": self._next_id,
            "success_count": self._success_count,
            "failure_count": self._failure_count,
            "embedder_name": self.embedder.name,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.items = [dict(it) for it in (state.get("items") or [])]
            self._next_id = int(state.get("next_id", len(self.items) + 1))
            self._success_count = int(state.get("success_count", 0))
            self._failure_count = int(state.get("failure_count", 0))
            self._emb_dirty = True
