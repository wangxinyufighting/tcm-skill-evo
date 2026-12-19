"""Dynamic Cheatsheet (Cumulative DC-Cu, Suzgun et al., 2025)."""
from __future__ import annotations

import re
from typing import Any

from ..data import HerbNormalizer
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .base import (
    UNIFIED_PRESCRIBE_SYSTEM_PROMPT,
    EvolvingAgent,
    clip_text,
    format_herb_list,
    gold_herbs_only,
    herb_diff_summary,
    parse_prescription_response,
)

_CHEATSHEET_TAG_RE = re.compile(r"<cheatsheet>\s*(.*?)\s*</cheatsheet>", re.DOTALL | re.IGNORECASE)

_DC_CURATOR_SYSTEM = (
    "你是 Dynamic Cheatsheet (DC-Cu) 记忆策划者（Curator）。你的任务是维护并持续演化一份简洁、高密度的单一临床速查手册（<cheatsheet>），"
    "用于帮助开方生成器学习该主治医生的诊疗思路、常用核心药对、典型症状加减与易错纠偏。\n"
    "更新原则：\n"
    "1. 保留旧手册中已被验证有效的通用规律与高频核心配伍，不要无故丢失重要经验；\n"
    "2. 结合本次病例的预测误差与医生真实处方，补充新发现的规律、修正冲突条目并合并冗余表述；\n"
    "3. 控制整份手册精炼紧凑（总字数严格控制在 750 字以内），按主题分条组织；\n"
    "4. 严格仅输出一个合法 JSON 对象：\n"
    '{"cheatsheet": "<cheatsheet>\\n更新后的完整临床速查手册内容\\n</cheatsheet>"}'
)


class DynamicCheatsheetAgent(EvolvingAgent):
    """Cumulative Dynamic Cheatsheet (DC-Cu, Suzgun et al., 2025).

    Maintains a single evolving natural-language `cheatsheet` document updated by the
    Curator after every revealed training case, then frozen at checkpoints for val evaluation.
    """

    name = "dynamic_cheatsheet"

    def __init__(
        self,
        llm_client,
        *,
        max_cheatsheet_chars: int = 2400,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 25,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.max_cheatsheet_chars = int(max_cheatsheet_chars)
        self.cheatsheet: str = ""
        self._update_count: int = 0

    def _build_messages(self, case_input: CaseInput) -> list[dict[str, str]]:
        cs_block = self.cheatsheet.strip() if self.cheatsheet.strip() else "（当前速查手册为空）"
        user_msg = (
            f"<cheatsheet>\n{cs_block}\n</cheatsheet>\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请参考上述临床速查手册，结合当前患者病历辨证论治，给出中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
        )
        return [
            {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        messages = self._build_messages(case_input)
        res = self.llm.chat_json(
            messages,
            task=f"{self.name}_generate",
            sample_id=f"{self.name}:gen:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={"cheatsheet_chars": len(self.cheatsheet)},
        )

    @staticmethod
    def _extract_cheatsheet(res_ok: bool, res_data: dict[str, Any], raw: str) -> str:
        if res_ok and isinstance(res_data, dict):
            val = str(res_data.get("cheatsheet", "") or "").strip()
            if val:
                m = _CHEATSHEET_TAG_RE.search(val)
                return m.group(1).strip() if m else val
        if raw:
            m = _CHEATSHEET_TAG_RE.search(raw)
            if m:
                return m.group(1).strip()
        return ""

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)

        prev_cs = self.cheatsheet.strip() if self.cheatsheet.strip() else "（尚无内容，请开始构建第一版临床速查手册）"
        user_msg = (
            f"当前 <cheatsheet>：\n<cheatsheet>\n{prev_cs}\n</cheatsheet>\n\n"
            f"最新揭晓训练病例（第 {self.steps_seen} 例，P@5={diff['p@5']:.2f}）：\n"
            f"病历：{clip_text(case_input.text, 340)}\n"
            f"模型预测前5味：{format_herb_list((pred.herbs if pred.ok else [])[:5])}；全预测：{format_herb_list((pred.herbs if pred.ok else [])[:15])}\n"
            f"医生真实处方：{format_herb_list(gold_herbs)}\n"
            f"命中前5：{format_herb_list(diff['hits_top5'])} | 误开前5：{format_herb_list(diff['wrong_top5'])} | 漏开药：{format_herb_list(diff['missed_gold'])}\n\n"
            "请输出更新后的完整 <cheatsheet> JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": _DC_CURATOR_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_curate",
            sample_id=f"{self.name}:cur:{case_input.case_id}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=1024,
        )
        updated = self._extract_cheatsheet(res.ok, res.data if res.ok else {}, res.raw)
        if updated:
            self.cheatsheet = updated[: self.max_cheatsheet_chars]
            self._update_count += 1

    def memory_entry_count(self) -> int:
        if not self.cheatsheet.strip():
            return 0
        # Count non-empty lines/bullets inside the single cheatsheet document
        lines = [ln.strip() for ln in self.cheatsheet.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return max(1, len(lines))

    def render_memory_text(self) -> str:
        return self.cheatsheet

    def export_state(self) -> dict[str, Any]:
        return {
            "cheatsheet": self.cheatsheet,
            "update_count": self._update_count,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.cheatsheet = str(state.get("cheatsheet", "") or "")
        self._update_count = int(state.get("update_count", 0))
