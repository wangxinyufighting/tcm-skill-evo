"""STaR-style Prompt-Level Rationalization (Zelikman et al., NeurIPS 2022)."""
from __future__ import annotations

from typing import Any

from ..baselines import _extract_list
from ..data import HerbNormalizer
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .base import (
    UNIFIED_PRESCRIBE_SYSTEM_PROMPT,
    EvolvingAgent,
    TextRetriever,
    clip_text,
    format_herb_list,
    gold_herbs_only,
    herb_diff_summary,
    parse_prescription_response,
)

_STAR_FORWARD_SYSTEM = (
    "你是资深中医临床医师。请根据患者病历先进行简明辨证论治推理，再给出标准完整处方 JSON。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出 Markdown 代码块或多余文字：\n"
    '{"reasoning": "80字以内的辨证、治法、方剂及核心君臣药配伍理由", '
    '"syndrome": ["证候1", ...], "treatment": ["治法1", ...], '
    '"formula": ["基础方剂1", ...], "herbs": ["核心君药1", "核心药2", ...]}\n'
    "要求：herbs 为按临床重要性（君臣佐使/核心程度）从高到低排序的完整处方列表，必须输出至少 15 味（建议 15~20 味）纯中药名（不含剂量/括号），前 5 味为最核心主药。"
)

_STAR_RATIONALIZE_SYSTEM = (
    "你是资深中医临床分析专家。现给出患者病历与资深主治医生实际开具的中药处方。\n"
    "请你逆向推演（Rationalization）该主治医生从患者症状、舌脉得出该处方的合理临床思考过程：\n"
    "包括可能的证候判断、治法思路、化裁方意以及关键药物（尤其是高频/特征药物）对应的临床配伍理由。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"reasoning": "100字以内紧凑、可复用的临床推理过程（覆盖证候/治法/方意/配伍理由）", '
    '"inferred_syndrome": ["推断证候"], "inferred_treatment": ["推断治法"], "inferred_formula": ["推断方意"]}'
)


class STaRRationaleAgent(EvolvingAgent):
    """Prompt-level STaR rationalization agent (Zelikman et al., 2022).

    - Online train stream (`split=='train'` & not eval mode):
      1. Zero-shot forward prediction `(z_hat, y_hat)` persisted before reveal.
      2. After gold herbs `y` are revealed:
         - If `P@5(y_hat, y) >= success_threshold`: retain forward rationale `z_hat`.
         - Otherwise: run STaR Rationalization given `(x, y)` (strictly NO gold syndrome/treatment/formula)
           to synthesize a coherent clinical rationale `z`.
         - Store `(x, z, y)` in the rationalized demonstration bank.
    - Frozen eval (`eval_mode=True` or `split!='train'`):
      Retrieve `k=5` most similar training cases via TF-IDF and present `(x, z, y)` demonstrations
      (controlled comparison vs `Case-RAG k=5` showing only `(x, y)`).
    """

    name = "star_rationale"

    def __init__(
        self,
        llm_client,
        *,
        k: int = 5,
        success_threshold: float = 0.60,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
        max_neighbor_chars: int = 280,
        train_zero_shot: bool = True,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.k = int(k)
        self.success_threshold = float(success_threshold)
        self.max_neighbor_chars = int(max_neighbor_chars)
        self.train_zero_shot = bool(train_zero_shot)
        self.examples: list[dict[str, Any]] = []
        self._retriever = TextRetriever()
        self._forward_kept = 0
        self._rationalized = 0

    def _build_train_messages(self, case_input: CaseInput) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": _STAR_FORWARD_SYSTEM},
            {
                "role": "user",
                "content": f"患者病历：\n{case_input.text}\n\n请先简述辨证配伍推理，再输出四字段处方 JSON。",
            },
        ]

    def _build_eval_messages(
        self, case_input: CaseInput, neighbors: list[tuple[float, dict[str, Any]]]
    ) -> list[dict[str, str]]:
        blocks = []
        for idx, (sim, ex) in enumerate(neighbors, 1):
            snippet = clip_text(ex["text"], self.max_neighbor_chars)
            rationale = str(ex.get("rationale", "")).strip()
            herbs_str = format_herb_list(ex.get("herbs", []))
            blocks.append(
                f"[参考案例{idx} 相似度={sim:.2f}]\n"
                f"病历：{snippet}\n"
                f"临床推理：{rationale}\n"
                f"专家处方：{herbs_str}"
            )
        ref_section = "\n\n".join(blocks) if blocks else "（暂无历史参考案例）"
        user_msg = (
            f"以下是检索到的 {len(neighbors)} 例相似历史病例、临床推理过程与专家处方（仅供参考，请结合当前患者具体症状辨证调整）：\n\n"
            f"{ref_section}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请参考上述病例的辨证推理与配伍思路，给出当前患者的中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
        )
        return [
            {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        use_zs = self.train_zero_shot and (not self.is_eval_mode) and (case_input.split == "train")
        if use_zs:
            messages = self._build_train_messages(case_input)
            res = self.llm.chat_json(
                messages,
                task=f"{self.name}_train_forward",
                sample_id=f"{self.name}:train:{case_input.case_id}",
                temperature=self.temperature,
            )
            return parse_prescription_response(
                res,
                case_input.case_id,
                self.normalizer,
                max_herbs=self.max_herbs,
                method=self.name,
                extra_meta={"phase": "train_forward"},
            )

        neighbors = self._retriever.query(
            case_input.text,
            k=self.k,
            exclude_case_id=case_input.case_id,
            exclude_text_key=case_input.text_key,
        )
        messages = self._build_eval_messages(case_input, neighbors)
        res = self.llm.chat_json(
            messages,
            task=f"{self.name}_eval",
            sample_id=f"{self.name}:eval:{case_input.case_id}",
            temperature=self.temperature,
        )
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={
                "phase": "eval_rag",
                "neighbor_ids": [ex["case_id"] for _, ex in neighbors],
                "top_sim": round(neighbors[0][0], 4) if neighbors else 0.0,
            },
        )

    def _rationalize(self, case_input: CaseInput, gold_herbs: tuple[str, ...]) -> str:
        user_msg = (
            f"患者病历：\n{case_input.text}\n\n"
            f"主治医生实际开具处方：{format_herb_list(gold_herbs)}\n\n"
            "请逆向推演该处方背后的中医证候、治法、方意与核心药物配伍理由，输出 JSON。"
        )
        messages = [
            {"role": "system", "content": _STAR_RATIONALIZE_SYSTEM},
            {"role": "user", "content": user_msg},
        ]
        res = self.llm.chat_json(
            messages,
            task=f"{self.name}_rationalize",
            sample_id=f"{self.name}:rat:{case_input.case_id}",
            temperature=0.0,
            max_tokens=512,
        )
        if res.ok and isinstance(res.data, dict):
            parts = []
            syn = _extract_list(res.data.get("inferred_syndrome"))
            trt = _extract_list(res.data.get("inferred_treatment"))
            frm = _extract_list(res.data.get("inferred_formula"))
            if syn:
                parts.append(f"证候:{'、'.join(syn[:2])}")
            if trt:
                parts.append(f"治法:{'、'.join(trt[:3])}")
            if frm:
                parts.append(f"方意:{'、'.join(frm[:2])}")
            reason = str(res.data.get("reasoning", "") or "").strip()
            if reason:
                parts.append(reason)
            if parts:
                return "；".join(parts)[:240]
        return f"围绕核心用药（{format_herb_list(gold_herbs[:6])}）随证配伍加减。"

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)
        p5 = diff["p@5"]

        if pred.ok and p5 >= self.success_threshold:
            parts = []
            if pred.syndrome:
                parts.append(f"证候:{'、'.join(pred.syndrome[:2])}")
            if pred.treatment:
                parts.append(f"治法:{'、'.join(pred.treatment[:3])}")
            if pred.formula:
                parts.append(f"方意:{'、'.join(pred.formula[:2])}")
            if pred.reasoning:
                parts.append(pred.reasoning)
            rationale = "；".join(parts)[:240] if parts else f"正向辨证施治，主药包括{format_herb_list(gold_herbs[:5])}。"
            source = "forward_kept"
            self._forward_kept += 1
        else:
            rationale = self._rationalize(case_input, gold_herbs)
            source = "rationalized"
            self._rationalized += 1

        ex = {
            "case_id": case_input.case_id,
            "text_key": case_input.text_key,
            "text": case_input.text,
            "herbs": list(gold_herbs),
            "rationale": rationale,
            "source": source,
            "train_p@5": round(p5, 4),
        }
        self.examples.append(ex)
        self._retriever.add_item(ex)

    def memory_entry_count(self) -> int:
        return len(self.examples)

    def render_memory_text(self) -> str:
        lines = [
            f"# STaR Rationalized Demonstration Bank (n={len(self.examples)}, "
            f"forward_kept={self._forward_kept}, rationalized={self._rationalized})"
        ]
        for i, ex in enumerate(self.examples, 1):
            lines.append(
                f"{i}. [{ex['case_id']} | {ex['source']} | train_P@5={ex['train_p@5']:.2f}] "
                f"推理：{ex['rationale']} | 处方：{format_herb_list(ex['herbs'][:10])}"
            )
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "examples": list(self.examples),
            "forward_kept": self._forward_kept,
            "rationalized": self._rationalized,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.examples = list(state.get("examples") or [])
        self._forward_kept = int(state.get("forward_kept", 0))
        self._rationalized = int(state.get("rationalized", 0))
        self._retriever.set_items(self.examples)
