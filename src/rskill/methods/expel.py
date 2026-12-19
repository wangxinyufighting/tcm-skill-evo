"""ExpeL: LLM Agents Are Experiential Learners (Zhao et al., AAAI 2024)."""
from __future__ import annotations

from typing import Any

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

_EXPEL_UPDATER_SYSTEM = (
    "你是 ExpeL 临床经验提炼模块。你需要根据已揭晓的医生真实处方反馈，维护一份面向该主治医生的可复用开方经验列表（Insights）。\n"
    "每条经验带有重要性计数 count（新增默认 count=2；UPVOTE 使 count+1；DOWNVOTE 使 count-1，降到 <=0 自动删除；EDIT 修订现有经验）。\n"
    "请严格遵守 ExpeL 操作集，仅输出一个合法 JSON 对象，每次最多执行 2~3 个最关键的操作：\n"
    '{"operations": [\n'
    '  {"op": "ADD", "text": "一条具体、可操作的中医开方/加减经验（不超过60字）"},\n'
    '  {"op": "EDIT", "index": 1, "text": "修订后的经验文本"},\n'
    '  {"op": "UPVOTE", "index": 2},\n'
    '  {"op": "DOWNVOTE", "index": 3}\n'
    "]}\n"
    "注意：index 为当前经验列表的 1-based 编号；避免泛泛教科书套话，聚焦该医生的高频核心药、特殊配伍与漏药纠偏；若无需修改可输出空列表。"
)


class ExpeLAgent(EvolvingAgent):
    """Faithful ExpeL implementation (Zhao et al., AAAI 2024).

    Maintains:
      1. Importance-counted `insights` list updated via `ADD / EDIT / UPVOTE / DOWNVOTE`
         (initial count=2, pruned when count<=0, capped at `max_insights`).
      2. Successful / high-score training case pool for `k=5` similarity-based in-context retrieval.
    """

    name = "expel"

    _VALID_ABLATION_MODES = ("full", "insights_only", "retrieval_only")

    def __init__(
        self,
        llm_client,
        *,
        k: int = 5,
        success_threshold: float = 0.60,
        init_count: int = 2,
        max_insights: int = 25,
        compare_success_every: int = 5,
        ablation_mode: str = "full",
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
        max_neighbor_chars: int = 260,
    ) -> None:
        if ablation_mode not in self._VALID_ABLATION_MODES:
            raise ValueError(
                f"Unsupported ExpeL ablation_mode {ablation_mode!r}; expected one of {self._VALID_ABLATION_MODES}"
            )
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.ablation_mode = str(ablation_mode)
        self.name = "expel" if self.ablation_mode == "full" else f"expel_{self.ablation_mode}"
        self.k = int(k)
        self.success_threshold = float(success_threshold)
        self.init_count = int(init_count)
        self.max_insights = int(max_insights)
        self.compare_success_every = int(compare_success_every)
        self.max_neighbor_chars = int(max_neighbor_chars)

        self.insights: list[dict[str, Any]] = []
        self.success_cases: list[dict[str, Any]] = []
        self.all_cases: list[dict[str, Any]] = []
        self._success_ret = TextRetriever()
        self._all_ret = TextRetriever()
        self._success_seen_since_compare = 0
        self._op_counts: dict[str, int] = {"ADD": 0, "EDIT": 0, "UPVOTE": 0, "DOWNVOTE": 0}

    def _format_insights_block(self) -> str:
        if not self.insights:
            return "（暂无已提炼经验）"
        lines = []
        for idx, ins in enumerate(self.insights, 1):
            lines.append(f"{idx}. [重要性={ins['count']}] {ins['text']}")
        return "\n".join(lines)

    def _retrieve_demos(self, case_input: CaseInput) -> list[tuple[float, dict[str, Any]]]:
        demos = self._success_ret.query(
            case_input.text,
            k=self.k,
            exclude_case_id=case_input.case_id,
            exclude_text_key=case_input.text_key,
        )
        if len(demos) < self.k:
            seen = {d["case_id"] for _, d in demos}
            extra = self._all_ret.query(
                case_input.text,
                k=self.k * 2,
                exclude_case_id=case_input.case_id,
                exclude_text_key=case_input.text_key,
            )
            for sim, rec in extra:
                if rec["case_id"] not in seen:
                    demos.append((sim, rec))
                    seen.add(rec["case_id"])
                if len(demos) >= self.k:
                    break
        return demos[: self.k]

    def _build_messages(
        self, case_input: CaseInput, demos: list[tuple[float, dict[str, Any]]]
    ) -> list[dict[str, str]]:
        if self.ablation_mode == "insights_only":
            user_msg = (
                f"【已总结的临床开方经验（Insights）】\n{self._format_insights_block()}\n\n"
                f"当前患者病历：\n{case_input.text}\n\n"
                "请结合上述经验，给出当前患者的中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
            )
        elif self.ablation_mode == "retrieval_only":
            demo_blocks = []
            for idx, (sim, rec) in enumerate(demos, 1):
                demo_blocks.append(
                    f"[成功参考病例{idx} 相似度={sim:.2f}]\n"
                    f"病历：{clip_text(rec['text'], self.max_neighbor_chars)}\n"
                    f"专家处方：{format_herb_list(rec['herbs'])}"
                )
            demo_sec = "\n\n".join(demo_blocks) if demo_blocks else "（暂无历史参考病例）"
            user_msg = (
                f"【检索到的 {len(demos)} 例相似成功历史病例】\n{demo_sec}\n\n"
                f"当前患者病历：\n{case_input.text}\n\n"
                "请结合上述相似病例，给出当前患者的中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
            )
        else:
            demo_blocks = []
            for idx, (sim, rec) in enumerate(demos, 1):
                demo_blocks.append(
                    f"[成功参考病例{idx} 相似度={sim:.2f}]\n"
                    f"病历：{clip_text(rec['text'], self.max_neighbor_chars)}\n"
                    f"专家处方：{format_herb_list(rec['herbs'])}"
                )
            demo_sec = "\n\n".join(demo_blocks) if demo_blocks else "（暂无历史参考病例）"
            user_msg = (
                f"【已总结的临床开方经验（Insights）】\n{self._format_insights_block()}\n\n"
                f"【检索到的 {len(demos)} 例相似成功历史病例】\n{demo_sec}\n\n"
                f"当前患者病历：\n{case_input.text}\n\n"
                "请结合上述经验与相似病例，给出当前患者的中医证候、治法、基础方剂及按重要性排序的具体中药处方 JSON。"
            )
        return [
            {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        demos = [] if self.ablation_mode == "insights_only" else self._retrieve_demos(case_input)
        messages = self._build_messages(case_input, demos)
        res = self.llm.chat_json(
            messages,
            task=f"{self.name}_predict",
            sample_id=f"{self.name}:pred:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={
                "ablation_mode": self.ablation_mode,
                "n_insights": 0 if self.ablation_mode == "retrieval_only" else len(self.insights),
                "neighbor_ids": [d["case_id"] for _, d in demos],
            },
        )

    def _apply_operations(self, ops: list[Any]) -> None:
        if not isinstance(ops, list):
            return
        to_delete: set[int] = set()
        additions: list[str] = []
        for raw in ops[:4]:
            if not isinstance(raw, dict):
                continue
            op = str(raw.get("op", "")).strip().upper()
            if op == "ADD":
                txt = str(raw.get("text", "")).strip()
                if txt and all(txt != it["text"] for it in self.insights):
                    additions.append(txt[:160])
                    self._op_counts["ADD"] += 1
            elif op in {"EDIT", "UPVOTE", "DOWNVOTE"}:
                try:
                    idx = int(raw.get("index", 0)) - 1
                except (TypeError, ValueError):
                    continue
                if idx < 0 or idx >= len(self.insights):
                    continue
                if op == "EDIT":
                    txt = str(raw.get("text", "")).strip()
                    if txt:
                        self.insights[idx]["text"] = txt[:160]
                        self._op_counts["EDIT"] += 1
                elif op == "UPVOTE":
                    self.insights[idx]["count"] = min(20, int(self.insights[idx]["count"]) + 1)
                    self._op_counts["UPVOTE"] += 1
                elif op == "DOWNVOTE":
                    self.insights[idx]["count"] = int(self.insights[idx]["count"]) - 1
                    self._op_counts["DOWNVOTE"] += 1
                    if self.insights[idx]["count"] <= 0:
                        to_delete.add(idx)

        if to_delete:
            self.insights = [it for i, it in enumerate(self.insights) if i not in to_delete]
        for txt in additions:
            self.insights.append({"text": txt, "count": self.init_count, "created_step": self.steps_seen})

        # Keep bounded at max_insights by prioritizing higher count, then newer
        if len(self.insights) > self.max_insights:
            self.insights.sort(key=lambda it: (-int(it["count"]), -int(it.get("created_step", 0))))
            self.insights = self.insights[: self.max_insights]

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)
        p5 = diff["p@5"]
        is_success = pred.ok and (p5 >= self.success_threshold)

        # Contrast with nearest existing success case (ExpeL Compare + Failure Reflection)
        contrast_blocks = []
        if not is_success:
            near_succ = self._success_ret.query(
                case_input.text,
                k=1,
                exclude_case_id=case_input.case_id,
                exclude_text_key=case_input.text_key,
            )
            if near_succ:
                sim, sc = near_succ[0]
                contrast_blocks.append(
                    f"[对比成功病例 相似度={sim:.2f}]\n"
                    f"病历：{clip_text(sc['text'], 220)}\n"
                    f"医生处方：{format_herb_list(sc['herbs'])}"
                )
            should_extract = True
            mode_tag = "failure_contrast"
        else:
            self._success_seen_since_compare += 1
            should_extract = (self._success_seen_since_compare >= self.compare_success_every) or (len(self.insights) < 3)
            if should_extract:
                self._success_seen_since_compare = 0
            mode_tag = "success_consolidate"

        if should_extract:
            contrast_text = ("\n\n" + "\n\n".join(contrast_blocks)) if contrast_blocks else ""
            user_msg = (
                f"当前经验列表（上限 {self.max_insights} 条）：\n{self._format_insights_block()}\n\n"
                f"本次训练病例（结果：{'成功' if is_success else '失败'}，P@5={p5:.2f}）：\n"
                f"病历：{clip_text(case_input.text, 340)}\n"
                f"模型预测前5味：{format_herb_list((pred.herbs if pred.ok else [])[:5])}；全预测：{format_herb_list((pred.herbs if pred.ok else [])[:15])}\n"
                f"医生真实处方：{format_herb_list(gold_herbs)}\n"
                f"命中前5：{format_herb_list(diff['hits_top5'])} | 误开前5：{format_herb_list(diff['wrong_top5'])} | 漏开药：{format_herb_list(diff['missed_gold'])}"
                f"{contrast_text}\n\n"
                "请输出 ExpeL 经验列表更新操作 JSON（ADD / EDIT / UPVOTE / DOWNVOTE）。"
            )
            res = self.llm.chat_json(
                [
                    {"role": "system", "content": _EXPEL_UPDATER_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                task=f"{self.name}_update_{mode_tag}",
                sample_id=f"{self.name}:upd:{case_input.case_id}:s{self.steps_seen}",
                temperature=0.0,
                max_tokens=512,
            )
            if res.ok and isinstance(res.data, dict):
                self._apply_operations(res.data.get("operations") or [])

        rec = {
            "case_id": case_input.case_id,
            "text_key": case_input.text_key,
            "text": case_input.text,
            "herbs": list(gold_herbs),
            "p@5": round(p5, 4),
            "success": is_success,
        }
        self.all_cases.append(rec)
        self._all_ret.add_item(rec)
        if is_success:
            self.success_cases.append(rec)
            self._success_ret.add_item(rec)

    def memory_entry_count(self) -> int:
        return len(self.insights)

    def render_memory_text(self) -> str:
        lines = [
            f"# ExpeL Insights (n_insights={len(self.insights)}, success_cases={len(self.success_cases)}/{len(self.all_cases)}, ops={self._op_counts})"
        ]
        for idx, ins in enumerate(self.insights, 1):
            lines.append(f"{idx}. [count={ins['count']}] {ins['text']}")
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "insights": [dict(x) for x in self.insights],
            "success_cases": list(self.success_cases),
            "all_cases": list(self.all_cases),
            "success_seen_since_compare": self._success_seen_since_compare,
            "op_counts": dict(self._op_counts),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.insights = [dict(x) for x in (state.get("insights") or [])]
        self.success_cases = list(state.get("success_cases") or [])
        self.all_cases = list(state.get("all_cases") or [])
        self._success_seen_since_compare = int(state.get("success_seen_since_compare", 0))
        self._op_counts = dict(state.get("op_counts") or {"ADD": 0, "EDIT": 0, "UPVOTE": 0, "DOWNVOTE": 0})
        self._success_ret.set_items(self.success_cases)
        self._all_ret.set_items(self.all_cases)
