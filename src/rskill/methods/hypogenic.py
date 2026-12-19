"""HypoGeniC: Hypothesis Generation with Large Language Models (Zhou et al., EMNLP 2024)."""
from __future__ import annotations

import math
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

_HYPOGENIC_GEN_SYSTEM = (
    "你是 HypoGeniC 临床假设归纳器。给定一组患者病历与主治医生真实处方（尤其是模型此前预测失误的病例），\n"
    "请你提出若干条具有可检验性、可迁移的中文临床开方假设（Hypotheses），总结该医生在特定症状/舌脉组合下偏好使用或规避的关键药群。\n"
    "请严格仅输出一个合法的 JSON 对象：\n"
    '{"hypotheses": ["假设1（不超过65字，明确条件与核心用药规律）", "假设2", ...]}\n'
    "要求：提出 2~3 条与现有假设库不重复、聚焦该医生特征用药规律的高区分度假设。"
)


class HypoGeniCAgent(EvolvingAgent):
    """Faithful HypoGeniC implementation (Zhou et al., EMNLP 2024).

    - Maintains a bounded natural-language hypothesis bank (default max 20) with
      per-hypothesis visit count `n_i` and cumulative P@5 reward.
    - Training: selects top-K hypotheses via UCB1 (`mean_reward + alpha * sqrt(log(t) / n_i)`),
      predicts & persists before reveal, updates selected hypotheses with `P@5` reward after reveal,
      routes low-score cases (`P@5 < wrong_threshold`) into `wrong_pool`, and induces new hypotheses
      every `W` wrong cases (with bank pruning when full).
    - Evaluation: injects top-K highest empirical-reward hypotheses from the frozen bank.
    """

    name = "hypogenic"

    def __init__(
        self,
        llm_client,
        *,
        max_hypotheses: int = 20,
        top_k_hyp: int = 5,
        ucb_alpha: float = 0.5,
        wrong_threshold: float = 0.60,
        wrong_pool_size: int = 10,
        init_batch_size: int = 10,
        num_new_hypotheses: int = 3,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 25,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.max_hypotheses = int(max_hypotheses)
        self.top_k_hyp = int(top_k_hyp)
        self.ucb_alpha = float(ucb_alpha)
        self.wrong_threshold = float(wrong_threshold)
        self.wrong_pool_size = int(wrong_pool_size)
        self.init_batch_size = int(init_batch_size)
        self.num_new_hypotheses = int(num_new_hypotheses)

        self.hypotheses: list[dict[str, Any]] = []
        self.init_pool: list[dict[str, Any]] = []
        self.wrong_pool: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._gen_rounds: int = 0

    def _ucb_score(self, h: dict[str, Any], total_steps: int) -> float:
        n_i = int(h.get("visits", 0))
        if n_i <= 0:
            return 10.0  # Explore unvisited hypotheses first
        mean_r = float(h.get("total_reward", 0.0)) / float(n_i)
        explore = self.ucb_alpha * math.sqrt(math.log(max(2, total_steps + 1)) / float(n_i))
        return mean_r + explore

    def _select_hypotheses(self, *, eval_mode: bool) -> list[dict[str, Any]]:
        if not self.hypotheses:
            return []
        if eval_mode:
            ranked = sorted(
                self.hypotheses,
                key=lambda h: (
                    -(float(h["total_reward"]) / max(1, int(h["visits"]))),
                    -int(h["visits"]),
                    h["id"],
                ),
            )
            return ranked[: self.top_k_hyp]
        t = max(1, self.steps_seen)
        ranked = sorted(
            self.hypotheses,
            key=lambda h: (-self._ucb_score(h, t), h["id"]),
        )
        return ranked[: self.top_k_hyp]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        eval_flag = self.is_eval_mode or (case_input.split != "train")
        selected = self._select_hypotheses(eval_mode=eval_flag)
        if selected:
            h_lines = [
                f"- [{h['id']}] (均值奖励={h['mean_reward']:.2f}, 次数={h['visits']}) {h['text']}"
                for h in selected
            ]
            hyp_block = "\n".join(h_lines)
        else:
            hyp_block = "（假设库初始化中，请基于中医临床辨证先验作答）"

        user_msg = (
            f"【当前激活的临床开方假设（Top-{len(selected)}）】\n{hyp_block}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请参考上述临床假设并结合患者具体症状辨证论治，输出四字段处方 JSON。"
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
        return parse_prescription_response(
            res,
            case_input.case_id,
            self.normalizer,
            max_herbs=self.max_herbs,
            method=self.name,
            extra_meta={
                "selected_hyp_ids": [h["id"] for h in selected],
                "bank_size": len(self.hypotheses),
            },
        )

    def _generate_hypotheses_from_pool(self, pool: list[dict[str, Any]], tag: str) -> None:
        self._gen_rounds += 1
        existing_txt = (
            "\n".join(f"- [{h['id']}] (reward={h['mean_reward']:.2f}) {h['text']}" for h in self.hypotheses)
            if self.hypotheses
            else "（空）"
        )
        case_blocks = []
        for idx, item in enumerate(pool, 1):
            case_blocks.append(
                f"[病例{idx} P@5={item['p@5']:.2f}]\n"
                f"病历：{clip_text(item['text'], 220)}\n"
                f"模型预测前5：{format_herb_list(item['pred_top5'])}\n"
                f"医生真实处方：{format_herb_list(item['gold_herbs'])}"
            )
        user_msg = (
            f"现有假设库（{len(self.hypotheses)}/{self.max_hypotheses} 条）：\n{existing_txt}\n\n"
            f"需要归纳的病例样本（共 {len(pool)} 例）：\n" + "\n\n".join(case_blocks) + "\n\n"
            f"请提出最多 {self.num_new_hypotheses} 条与现有假设不重复的高区分度临床开方假设 JSON。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": _HYPOGENIC_GEN_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_gen_{tag}",
            sample_id=f"{self.name}:gen:{tag}:r{self._gen_rounds}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=768,
        )
        if not (res.ok and isinstance(res.data, dict)):
            return
        raw_hyps = res.data.get("hypotheses") or []
        if not isinstance(raw_hyps, list):
            return
        existing_texts = {h["text"] for h in self.hypotheses}
        for txt in raw_hyps[: self.num_new_hypotheses]:
            s = str(txt or "").strip()[:180]
            if not s or s in existing_texts:
                continue
            hid = f"H{self._next_id:02d}"
            self._next_id += 1
            self.hypotheses.append({
                "id": hid,
                "text": s,
                "visits": 0,
                "total_reward": 0.0,
                "mean_reward": 0.0,
                "created_step": self.steps_seen,
            })
            existing_texts.add(s)

        # Prune lowest-reward tested hypotheses if exceeding max_hypotheses
        if len(self.hypotheses) > self.max_hypotheses:
            unvisited = [h for h in self.hypotheses if int(h["visits"]) == 0]
            visited = [h for h in self.hypotheses if int(h["visits"]) > 0]
            visited.sort(key=lambda h: (-float(h["mean_reward"]), -int(h["visits"]), h["id"]))
            keep_visited = max(0, self.max_hypotheses - len(unvisited))
            self.hypotheses = visited[:keep_visited] + unvisited[: self.max_hypotheses]
            self.hypotheses = self.hypotheses[: self.max_hypotheses]

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        diff = herb_diff_summary(pred.herbs if pred.ok else [], gold_herbs, k=5)
        reward = float(diff["p@5"])

        # Update UCB1 stats for hypotheses used in this prediction
        used_ids = set(pred.meta.get("selected_hyp_ids") or [])
        for h in self.hypotheses:
            if h["id"] in used_ids:
                h["visits"] = int(h["visits"]) + 1
                h["total_reward"] = float(h["total_reward"]) + reward
                h["mean_reward"] = round(h["total_reward"] / float(h["visits"]), 4)

        sample_rec = {
            "case_id": case_input.case_id,
            "text": case_input.text,
            "pred_top5": (pred.herbs if pred.ok else [])[:5],
            "gold_herbs": list(gold_herbs),
            "p@5": round(reward, 4),
        }

        if not self.hypotheses:
            self.init_pool.append(sample_rec)
            if len(self.init_pool) >= self.init_batch_size:
                self._generate_hypotheses_from_pool(self.init_pool, "init")
                self.init_pool = []
            return

        if reward < self.wrong_threshold:
            self.wrong_pool.append(sample_rec)
            if len(self.wrong_pool) >= self.wrong_pool_size:
                self._generate_hypotheses_from_pool(self.wrong_pool, "wrong_pool")
                self.wrong_pool = []

    def memory_entry_count(self) -> int:
        return len(self.hypotheses)

    def render_memory_text(self) -> str:
        lines = [
            f"# HypoGeniC Hypothesis Bank (n={len(self.hypotheses)}/{self.max_hypotheses}, "
            f"gen_rounds={self._gen_rounds}, pending_wrong={len(self.wrong_pool)})"
        ]
        ranked = sorted(self.hypotheses, key=lambda h: (-float(h["mean_reward"]), -int(h["visits"]), h["id"]))
        for h in ranked:
            lines.append(
                f"- [{h['id']}] mean_reward={h['mean_reward']:.3f} visits={h['visits']} "
                f"(step={h.get('created_step', 0)}): {h['text']}"
            )
        return "\n".join(lines)

    def export_state(self) -> dict[str, Any]:
        return {
            "hypotheses": [dict(h) for h in self.hypotheses],
            "init_pool": list(self.init_pool),
            "wrong_pool": list(self.wrong_pool),
            "next_id": self._next_id,
            "gen_rounds": self._gen_rounds,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.hypotheses = [dict(h) for h in (state.get("hypotheses") or [])]
        self.init_pool = list(state.get("init_pool") or [])
        self.wrong_pool = list(state.get("wrong_pool") or [])
        self._next_id = int(state.get("next_id", len(self.hypotheses) + 1))
        self._gen_rounds = int(state.get("gen_rounds", 0))
