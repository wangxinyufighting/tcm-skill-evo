"""ACE: Agentic Context Engineering (Zhang et al., 2025) — Generator -> Reflector -> Curator."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from ..baselines import _extract_list
from ..data import HerbNormalizer
from ..schema import CaseGold, CaseInput, MemoryState, Prediction
from .base import (
    EvolvingAgent,
    clip_text,
    format_herb_list,
    gold_herbs_only,
    herb_diff_summary,
    parse_prescription_response,
)

ACE_SECTIONS = (
    "核心用药与高频配伍",
    "辨证与病机线索",
    "症状舌脉加减规则",
    "易错陷阱与避免误开",
)

_ACE_GENERATOR_SYSTEM = (
    "你是 ACE 架构中的临床开方生成器（Generator）。请结合给定的结构化经验手册（Playbook）与患者病历开具完整中药处方。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出 Markdown 代码块或任何多余解释：\n"
    '{"bullet_ids": ["B001", ...], "reasoning": "50字以内简明辨证理由", '
    '"syndrome": ["证候1", ...], "treatment": ["治法1", ...], '
    '"formula": ["基础方剂1", ...], "herbs": ["核心君药1", "核心药2", ...]}\n'
    "要求：\n"
    "1. bullet_ids 列出本次开方实际参考的 Playbook 条目编号（无则输出 []）；\n"
    "2. herbs 为按临床重要性（君臣佐使/核心程度）从高到低排序的完整处方列表，必须输出至少 15 味（建议 15~20 味）纯中药名（不含剂量/括号），前 5 味是最核心主药；\n"
    "3. syndrome、treatment、formula 使用规范中医术语列表。"
)

_ACE_REFLECTOR_SYSTEM = (
    "你是 ACE 架构中的临床反思者（Reflector）。给定病例、生成器预测及引用的 Playbook 条目、以及医生真实处方，\n"
    "请诊断预测成功与失误的根因，并对引用条目给出 helpful / harmful / neutral 标注，提出缺失的具体临床洞见。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"error_analysis": "80字以内根因诊断", '
    '"bullet_tags": [{"id": "B001", "tag": "helpful|harmful|neutral"}], '
    '"candidate_insights": [{"section": "核心用药与高频配伍|辨证与病机线索|症状舌脉加减规则|易错陷阱与避免误开", "content": "具体可操作的新规则（<=60字）"}]}'
)

_ACE_CURATOR_SYSTEM = (
    "你是 ACE 架构中的增量策划者（Curator）。为了防止 brevity bias 与上下文坍塌，你绝对不能重写整本 Playbook，\n"
    "只能输出结构化的增量变更操作（delta operations）：ADD / TAG / UPDATE / MERGE / PRUNE。\n"
    "请严格仅输出一个合法的 JSON 对象，每次最多输出 4 条高价值增量操作：\n"
    '{"operations": [\n'
    '  {"op": "ADD", "section": "症状舌脉加减规则", "content": "具体规则文本（<=60字）"},\n'
    '  {"op": "TAG", "id": "B001", "tag": "helpful"},\n'
    '  {"op": "UPDATE", "id": "B002", "content": "精细修订后的规则文本"},\n'
    '  {"op": "MERGE", "ids": ["B003", "B004"], "section": "核心用药与高频配伍", "content": "合并去重后的精炼规则"},\n'
    '  {"op": "PRUNE", "id": "B005"}\n'
    "]}\n"
    "要求：优先去重、合并相似规则；仅对有害或明显冗余条目使用 PRUNE；避免泛泛而谈。"
)


class ACEAgent(EvolvingAgent):
    """Faithful 3-role Agentic Context Engineering (Zhang et al., 2025).

    - Structured sectioned Playbook of bullets `{id, section, content, helpful_count, harmful_count}`.
    - Generator predicts + cites `bullet_ids`.
    - Reflector diagnoses errors, tags cited bullets, proposes candidate insights.
    - Curator outputs ONLY structured incremental delta ops (`ADD / TAG / UPDATE / MERGE / PRUNE`),
      never rewriting the whole playbook.
    """

    name = "ace"

    def __init__(
        self,
        llm_client,
        *,
        max_bullets: int | None = None,
        dedup_threshold: float = 0.85,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        # Faithful ACE (Zhang et al., 2025): uncapped natural growth by default (max_bullets=None),
        # relying on incremental delta ops + semantic/lexical deduplication instead of artificial truncation.
        self.max_bullets: int | None = int(max_bullets) if max_bullets is not None else None
        self.dedup_threshold: float = float(dedup_threshold)
        self.bullets: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._op_counts: dict[str, int] = {"ADD": 0, "TAG": 0, "UPDATE": 0, "MERGE": 0, "PRUNE": 0, "DEDUP_SKIP": 0}

    def _render_playbook(self) -> str:
        if not self.bullets:
            return "（当前 Playbook 为空）"
        by_sec: dict[str, list[dict[str, Any]]] = {s: [] for s in ACE_SECTIONS}
        for b in self.bullets:
            sec = b.get("section", ACE_SECTIONS[0])
            by_sec.setdefault(sec, []).append(b)
        lines: list[str] = []
        for sec, items in by_sec.items():
            if not items:
                continue
            lines.append(f"## {sec}")
            for b in items:
                lines.append(
                    f"- [{b['id']}] (helpful={b['helpful_count']}, harmful={b['harmful_count']}) {b['content']}"
                )
        return "\n".join(lines)

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        playbook_txt = self._render_playbook()
        user_msg = (
            f"【临床经验 Playbook】\n{playbook_txt}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请结合 Playbook 辨证开方，声明引用的 bullet_ids，并输出四字段处方 JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": _ACE_GENERATOR_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_generate",
            sample_id=f"{self.name}:gen:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        cited = _extract_list(res.data.get("bullet_ids")) if (res.ok and isinstance(res.data, dict)) else []
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={"bullet_ids": cited, "n_bullets": len(self.bullets)},
        )

    @staticmethod
    def _bigram_jaccard(a: str, b: str) -> float:
        sa = {a[i : i + 2] for i in range(max(0, len(a) - 1))} if len(a) >= 2 else ({a} if a else set())
        sb = {b[i : i + 2] for i in range(max(0, len(b) - 1))} if len(b) >= 2 else ({b} if b else set())
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / float(len(sa | sb))

    def _find_near_duplicate(self, content: str) -> dict[str, Any] | None:
        c = content.strip()
        if not c:
            return None
        for b in self.bullets:
            existing = str(b.get("content", "")).strip()
            if not existing:
                continue
            if c == existing:
                return b
            if self._bigram_jaccard(c, existing) >= self.dedup_threshold:
                return b
            if SequenceMatcher(None, c, existing).ratio() >= max(0.88, self.dedup_threshold):
                return b
        return None

    def _find_bullet(self, bid: str) -> dict[str, Any] | None:
        for b in self.bullets:
            if b["id"] == bid:
                return b
        return None

    def _apply_delta_ops(self, ops: list[Any], fallback_tags: list[Any]) -> None:
        # Apply Reflector tags if Curator didn't explicitly tag them
        tagged_ids: set[str] = set()
        if isinstance(ops, list):
            for raw in ops[:6]:
                if not isinstance(raw, dict):
                    continue
                op = str(raw.get("op", "")).strip().upper()
                if op == "ADD":
                    content = str(raw.get("content", "")).strip()[:160]
                    sec = str(raw.get("section", ACE_SECTIONS[0])).strip()
                    if sec not in ACE_SECTIONS:
                        sec = ACE_SECTIONS[0]
                    if content:
                        dup = self._find_near_duplicate(content)
                        if dup is not None:
                            # Semantic/lexical dedup: reinforce existing bullet instead of duplicating
                            dup["helpful_count"] = int(dup.get("helpful_count", 0)) + 1
                            self._op_counts["DEDUP_SKIP"] = int(self._op_counts.get("DEDUP_SKIP", 0)) + 1
                        else:
                            bid = f"B{self._next_id:03d}"
                            self._next_id += 1
                            self.bullets.append({
                                "id": bid,
                                "section": sec,
                                "content": content,
                                "helpful_count": 0,
                                "harmful_count": 0,
                                "created_step": self.steps_seen,
                            })
                            self._op_counts["ADD"] += 1
                elif op == "TAG":
                    bid = str(raw.get("id", "")).strip()
                    tag = str(raw.get("tag", "")).strip().lower()
                    b = self._find_bullet(bid)
                    if b is not None and tag in {"helpful", "harmful"}:
                        b[f"{tag}_count"] = int(b[f"{tag}_count"]) + 1
                        tagged_ids.add(bid)
                        self._op_counts["TAG"] += 1
                elif op == "UPDATE":
                    bid = str(raw.get("id", "")).strip()
                    content = str(raw.get("content", "")).strip()[:160]
                    b = self._find_bullet(bid)
                    if b is not None and content:
                        b["content"] = content
                        self._op_counts["UPDATE"] += 1
                elif op == "MERGE":
                    ids = [str(x).strip() for x in (raw.get("ids") or []) if str(x).strip()]
                    content = str(raw.get("content", "")).strip()[:160]
                    found = [b for b in self.bullets if b["id"] in ids]
                    if len(found) >= 2 and content:
                        sec = str(raw.get("section", found[0]["section"])).strip()
                        if sec not in ACE_SECTIONS:
                            sec = found[0]["section"]
                        h_sum = sum(int(b["helpful_count"]) for b in found)
                        m_sum = sum(int(b["harmful_count"]) for b in found)
                        id_set = {b["id"] for b in found}
                        self.bullets = [b for b in self.bullets if b["id"] not in id_set]
                        bid = f"B{self._next_id:03d}"
                        self._next_id += 1
                        self.bullets.append({
                            "id": bid,
                            "section": sec,
                            "content": content,
                            "helpful_count": h_sum,
                            "harmful_count": m_sum,
                            "created_step": self.steps_seen,
                        })
                        self._op_counts["MERGE"] += 1
                elif op == "PRUNE":
                    bid = str(raw.get("id", "")).strip()
                    before = len(self.bullets)
                    self.bullets = [b for b in self.bullets if b["id"] != bid]
                    if len(self.bullets) < before:
                        self._op_counts["PRUNE"] += 1

        # Ensure Reflector's explicit helpful/harmful tags are recorded even if Curator focused on ADD/UPDATE
        if isinstance(fallback_tags, list):
            for t in fallback_tags:
                if not isinstance(t, dict):
                    continue
                bid = str(t.get("id", "")).strip()
                tag = str(t.get("tag", "")).strip().lower()
                if bid in tagged_ids or tag not in {"helpful", "harmful"}:
                    continue
                b = self._find_bullet(bid)
                if b is not None:
                    b[f"{tag}_count"] = int(b[f"{tag}_count"]) + 1
                    self._op_counts["TAG"] += 1

        # Auto-prune net harmful bullets only; do NOT enforce artificial bullet-count cap when max_bullets is None
        self.bullets = [
            b for b in self.bullets if not (int(b["harmful_count"]) >= 3 and int(b["harmful_count"]) > int(b["helpful_count"]) + 1)
        ]
        if self.max_bullets is not None and len(self.bullets) > self.max_bullets:
            self.bullets.sort(
                key=lambda b: (
                    -(int(b["helpful_count"]) - int(b["harmful_count"])),
                    -int(b.get("created_step", 0)),
                )
            )
            self.bullets = self.bullets[: self.max_bullets]

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)
        cited_ids = list(pred.meta.get("bullet_ids") or [])
        cited_bullets = [b for b in self.bullets if b["id"] in cited_ids]
        cited_str = (
            "\n".join(f"- [{b['id']}] {b['content']}" for b in cited_bullets)
            if cited_bullets
            else "（本次未引用任何条目）"
        )

        # Role 2: Reflector
        ref_user = (
            f"患者病历：{clip_text(case_input.text, 340)}\n"
            f"生成器引用的 Playbook 条目：\n{cited_str}\n"
            f"生成器推理：{pred.reasoning[:120]}\n"
            f"生成器预测前5味：{format_herb_list((pred.herbs if pred.ok else [])[:5])}；全预测：{format_herb_list((pred.herbs if pred.ok else [])[:15])}\n"
            f"医生真实处方：{format_herb_list(gold_herbs)}\n"
            f"得分：P@5={diff['p@5']:.2f} | 命中前5：{format_herb_list(diff['hits_top5'])} | "
            f"误开前5：{format_herb_list(diff['wrong_top5'])} | 漏开药：{format_herb_list(diff['missed_gold'])}\n\n"
            "请进行根因诊断、对引用条目打标，并提出缺失的临床洞见 JSON。"
        )
        ref_res = self.llm.chat_json(
            [
                {"role": "system", "content": _ACE_REFLECTOR_SYSTEM},
                {"role": "user", "content": ref_user},
            ],
            task=f"{self.name}_reflect",
            sample_id=f"{self.name}:ref:{case_input.case_id}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=1024,
        )
        ref_data = ref_res.data if (ref_res.ok and isinstance(ref_res.data, dict)) else {}
        ref_tags = ref_data.get("bullet_tags") or []
        cand_insights = ref_data.get("candidate_insights") or []
        err_analysis = str(ref_data.get("error_analysis", "") or "")

        # Role 3: Curator (incremental delta operations ONLY; uncapped Playbook growth)
        cap_hint = f"/{self.max_bullets}" if self.max_bullets is not None else ""
        cur_user = (
            f"当前 Playbook（共 {len(self.bullets)}{cap_hint} 条）：\n{self._render_playbook()}\n\n"
            f"Reflector 诊断：{err_analysis}\n"
            f"Reflector 标注：{ref_tags}\n"
            f"Reflector 候选洞见：{cand_insights}\n\n"
            "请仅输出增量 delta operations JSON（ADD / TAG / UPDATE / MERGE / PRUNE），切勿重写整个 Playbook。"
        )
        cur_res = self.llm.chat_json(
            [
                {"role": "system", "content": _ACE_CURATOR_SYSTEM},
                {"role": "user", "content": cur_user},
            ],
            task=f"{self.name}_curate",
            sample_id=f"{self.name}:cur:{case_input.case_id}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=1024,
        )
        ops = cur_res.data.get("operations") if (cur_res.ok and isinstance(cur_res.data, dict)) else []
        self._apply_delta_ops(ops, ref_tags)

    def memory_entry_count(self) -> int:
        return len(self.bullets)

    def render_memory_text(self) -> str:
        header = f"# ACE Playbook (n_bullets={len(self.bullets)}, ops={self._op_counts})"
        return header + "\n" + self._render_playbook()

    def export_state(self) -> dict[str, Any]:
        return {
            "bullets": [dict(b) for b in self.bullets],
            "next_id": self._next_id,
            "op_counts": dict(self._op_counts),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.bullets = [dict(b) for b in (state.get("bullets") or [])]
        self._next_id = int(state.get("next_id", len(self.bullets) + 1))
        self._op_counts = dict(
            state.get("op_counts") or {"ADD": 0, "TAG": 0, "UPDATE": 0, "MERGE": 0, "PRUNE": 0, "DEDUP_SKIP": 0}
        )
        self._op_counts.setdefault("DEDUP_SKIP", 0)
