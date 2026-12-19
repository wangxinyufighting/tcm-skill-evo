"""Hypotheses-to-Theories (HtT, Zhu et al., 2023 / ICML 2024)."""
from __future__ import annotations

import math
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

_HTT_INDUCE_SYSTEM = (
    "你是 Hypotheses-to-Theories (HtT) 临床规则归纳模块。给定患者病历与医生真实处方，\n"
    "请提取 1~2 条可程序化检验的结构化条件规则（IF 症状/舌脉模式 THEN 推荐配伍药物）。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"rules": [\n'
    '  {"if_pattern": "简洁症状/舌脉/病机条件描述", '
    '"condition_keywords": ["病历中可匹配的短词1", "短词2"], '
    '"then_herbs": ["规范中药1", "规范中药2", "规范中药3"], '
    '"rationale": "25字以内配伍逻辑"}\n'
    "]}\n"
    "要求：condition_keywords 选 2~4 个病历中常见且有区分度的中文临床短词（2~4字，如“鼻塞”、“苔黄腻”、“脉弦”、“入睡困难”）；"
    "then_herbs 选 2~5 味该条件下最核心的纯中药名。"
)


class HtTAgent(EvolvingAgent):
    """Faithful Hypotheses-to-Theories (HtT, Zhu et al., 2023).

    - Induction stage (online train): extracts structured `IF <pattern> THEN <herbs>` rules
      from `(x, y)`, tracks empirical occurrence (`occ`) and accuracy (`acc`, mean fraction of
      `then_herbs` present in `y` across matching cases) on subsequent revealed cases, and
      filters verified rules (`occ >= min_occ` and `acc >= min_acc`) into the Theories bank.
    - Deduction stage (inference/eval): retrieves matching verified Theories and injects them
      into the prescribing prompt.
    """

    name = "htt"

    def __init__(
        self,
        llm_client,
        *,
        min_occ: int = 3,
        min_acc: float = 0.50,
        top_k_rules: int = 8,
        max_rules: int = 160,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.min_occ = int(min_occ)
        self.min_acc = float(min_acc)
        self.top_k_rules = int(top_k_rules)
        self.max_rules = int(max_rules)

        self.rules: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._theory_ret = TextRetriever()

    @staticmethod
    def _keyword_match_ratio(keywords: list[str], text: str) -> float:
        kws = [k for k in keywords if k]
        if not kws:
            return 0.0
        hits = sum(1 for k in kws if k in text)
        return hits / float(len(kws))

    @staticmethod
    def _rule_matches(rule: dict[str, Any], text: str) -> bool:
        kws = [k for k in (rule.get("condition_keywords") or []) if k]
        if not kws:
            return False
        hits = sum(1 for k in kws if k in text)
        needed = 1 if len(kws) <= 2 else max(2, math.ceil(0.5 * len(kws)))
        return hits >= needed

    def verified_theories(self) -> list[dict[str, Any]]:
        out = []
        for r in self.rules:
            occ = int(r.get("occ", 0))
            acc = float(r.get("acc", 0.0))
            if occ >= self.min_occ and acc >= self.min_acc:
                out.append(r)
        out.sort(key=lambda r: (-float(r["acc"]), -int(r["occ"]), r["id"]))
        return out

    def _rebuild_theory_index(self) -> None:
        theories = self.verified_theories()
        items = [
            {
                "case_id": r["id"],
                "text_key": r["id"],
                "text": f"{r['if_pattern']} {' '.join(r.get('condition_keywords') or [])}",
                "rule": r,
            }
            for r in theories
        ]
        self._theory_ret.set_items(items)

    def _retrieve_rules(self, case_input: CaseInput) -> list[dict[str, Any]]:
        theories = self.verified_theories()
        # During early online warmup when no rule has reached min_occ yet, allow high-acc hypotheses
        pool = theories if theories else [r for r in self.rules if float(r.get("acc", 0.0)) >= self.min_acc]
        if not pool:
            return []

        scored: list[tuple[float, dict[str, Any]]] = []
        # Compute TF-IDF similarity on verified theories if available
        sim_by_id: dict[str, float] = {}
        if theories:
            for sim, item in self._theory_ret.query(case_input.text, k=min(30, len(theories))):
                sim_by_id[item["case_id"]] = sim

        for r in pool:
            kw_ratio = self._keyword_match_ratio(r.get("condition_keywords") or [], case_input.text)
            tfidf_sim = sim_by_id.get(r["id"], 0.0)
            rel = 0.65 * kw_ratio + 0.35 * tfidf_sim
            if rel > 0.0:
                score = rel * (0.5 + 0.5 * float(r["acc"])) * math.log(1.0 + int(r["occ"]))
                scored.append((score, r))
        scored.sort(key=lambda x: (-x[0], -float(x[1]["acc"]), x[1]["id"]))
        chosen = [r for _, r in scored[: self.top_k_rules]]
        if len(chosen) < min(3, len(pool)):
            seen = {r["id"] for r in chosen}
            for r in sorted(pool, key=lambda x: (-int(x["occ"]), -float(x["acc"]), x["id"])):
                if r["id"] not in seen:
                    chosen.append(r)
                    seen.add(r["id"])
                if len(chosen) >= min(3, len(pool)):
                    break
        return chosen

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        matched = self._retrieve_rules(case_input)
        if matched:
            r_lines = [
                f"- [{r['id']}] (occ={r['occ']}, acc={r['acc']*100:.0f}%) "
                f"IF {r['if_pattern']} THEN 推荐配伍：{format_herb_list(r['then_herbs'])}"
                + (f"（{r['rationale']}）" if r.get("rationale") else "")
                for r in matched
            ]
            rules_block = "\n".join(r_lines)
        else:
            rules_block = "（尚无达到验证阈值的理论规则）"

        user_msg = (
            f"【已验证的临床理论规则库（HtT Theories，匹配 Top-{len(matched)}）】\n{rules_block}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请演绎应用上述匹配的临床理论规则，并结合患者全貌辨证施治，输出四字段处方 JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_deduce",
            sample_id=f"{self.name}:ded:{case_input.case_id}:s{self.steps_seen}",
            temperature=self.temperature,
        )
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={
                "matched_rule_ids": [r["id"] for r in matched],
                "n_theories": len(self.verified_theories()),
                "n_total_rules": len(self.rules),
            },
        )

    def _merge_or_add_rule(self, pat: str, kws: list[str], herbs: list[str], rationale: str, gold_set: set[str]) -> None:
        if not pat or not kws or not herbs:
            return
        hit_rate = len(set(herbs) & gold_set) / float(len(herbs))
        if hit_rate < 0.4:
            # Rule does not even match the inducing training case's real herbs
            return
        herb_set = set(herbs)
        kw_set = set(kws)
        # Merge with existing rule if high overlap in both keywords and herbs
        for r in self.rules:
            r_h = set(r["then_herbs"])
            r_k = set(r["condition_keywords"])
            h_jacc = len(herb_set & r_h) / float(max(1, len(herb_set | r_h)))
            k_jacc = len(kw_set & r_k) / float(max(1, len(kw_set | r_k)))
            if h_jacc >= 0.6 and k_jacc >= 0.4:
                r["occ"] = int(r["occ"]) + 1
                r["sum_precision"] = float(r["sum_precision"]) + hit_rate
                if hit_rate >= 0.5:
                    r["hits"] = int(r["hits"]) + 1
                r["acc"] = round(r["sum_precision"] / float(r["occ"]), 4)
                return

        rid = f"R{self._next_id:03d}"
        self._next_id += 1
        self.rules.append({
            "id": rid,
            "if_pattern": pat[:100],
            "condition_keywords": kws[:5],
            "then_herbs": herbs[:6],
            "rationale": rationale[:60],
            "occ": 1,
            "hits": 1 if hit_rate >= 0.5 else 0,
            "sum_precision": hit_rate,
            "acc": round(hit_rate, 4),
            "created_step": self.steps_seen,
        })

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        gold_set = set(gold_herbs)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)

        # Step 1: Empirically verify all existing rules against revealed (x_t, y_t)
        for r in self.rules:
            if self._rule_matches(r, case_input.text):
                r_herbs = r.get("then_herbs") or []
                if not r_herbs:
                    continue
                hit_rate = len(set(r_herbs) & gold_set) / float(len(r_herbs))
                r["occ"] = int(r["occ"]) + 1
                r["sum_precision"] = float(r["sum_precision"]) + hit_rate
                if hit_rate >= 0.5:
                    r["hits"] = int(r["hits"]) + 1
                r["acc"] = round(r["sum_precision"] / float(r["occ"]), 4)

        # Step 2: Induce new candidate rules from (x_t, y_t)
        if diff["p@5"] < 0.80 or len(self.rules) < 25:
            user_msg = (
                f"患者病历：{clip_text(case_input.text, 360)}\n"
                f"医生真实处方：{format_herb_list(gold_herbs)}\n"
                f"模型当前预测前5：{format_herb_list((pred.herbs if pred.ok else [])[:5])}（P@5={diff['p@5']:.2f}）\n\n"
                "请从该病例中归纳 1~2 条结构化 IF-THEN 临床配伍规则 JSON。"
            )
            res = self.llm.chat_json(
                [
                    {"role": "system", "content": _HTT_INDUCE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                task=f"{self.name}_induce",
                sample_id=f"{self.name}:ind:{case_input.case_id}:s{self.steps_seen}",
                temperature=0.0,
                max_tokens=512,
            )
            if res.ok and isinstance(res.data, dict):
                raw_rules = res.data.get("rules") or []
                if isinstance(raw_rules, list):
                    for rr in raw_rules[:2]:
                        if not isinstance(rr, dict):
                            continue
                        pat = str(rr.get("if_pattern", "") or "").strip()
                        kws = [k.strip() for k in _extract_list(rr.get("condition_keywords")) if len(k.strip()) >= 2]
                        herbs = self.normalizer.normalize_list(_extract_list(rr.get("then_herbs")))
                        rat = str(rr.get("rationale", "") or "").strip()
                        self._merge_or_add_rule(pat, kws, herbs, rat, gold_set)

        # Bound total candidate pool size, keeping verified theories first
        if len(self.rules) > self.max_rules:
            self.rules.sort(
                key=lambda r: (
                    -(1 if (int(r["occ"]) >= self.min_occ and float(r["acc"]) >= self.min_acc) else 0),
                    -float(r["acc"]),
                    -int(r["occ"]),
                    -int(r.get("created_step", 0)),
                )
            )
            self.rules = self.rules[: self.max_rules]

        self._rebuild_theory_index()

    def memory_entry_count(self) -> int:
        return len(self.verified_theories())

    def render_memory_text(self) -> str:
        theories = self.verified_theories()
        lines = [
            f"# HtT Theories Bank (verified={len(theories)} / total_rules={len(self.rules)}, "
            f"filter: occ>={self.min_occ}, acc>={self.min_acc:.2f})"
        ]
        for r in theories:
            lines.append(
                f"- [{r['id']}] occ={r['occ']} acc={r['acc']*100:.1f}% | "
                f"IF {r['if_pattern']} (kw={r['condition_keywords']}) "
                f"THEN {format_herb_list(r['then_herbs'])}"
            )
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "rules": [dict(r) for r in self.rules],
            "next_id": self._next_id,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.rules = [dict(r) for r in (state.get("rules") or [])]
        self._next_id = int(state.get("next_id", len(self.rules) + 1))
        self._rebuild_theory_index()
