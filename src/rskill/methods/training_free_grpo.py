"""Training-Free GRPO (Cai et al., Tencent Youtu Lab, 2025)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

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

_TFGRPO_SEMANTIC_ADV_SYSTEM = (
    "你是 Training-Free GRPO 的语义组内优势分析器（Semantic Advantage Analyzer）。\n"
    "对同一病例，模型进行了 G 次随机采样 rollout 并与医生真实处方对比计算了相对优势（Advantage）。\n"
    "请对比组内高分 rollout、低分 rollout 与医生真实处方，提炼出一条高信息量的“语义优势信号”：\n"
    "明确指出高分采样做对了什么、低分采样错在哪里、以及整体仍未覆盖的该医生关键用药规律。\n"
    "请严格仅输出一个合法 JSON 对象：\n"
    '{"semantic_advantage": "90字以内的核心对比结论与具体用药/辨证启示"}'
)

_TFGRPO_EXP_UPDATER_SYSTEM = (
    "你是 Training-Free GRPO 的经验库更新器（Experience Updater）。\n"
    "根据近期一批训练病例提炼的语义组内优势信号（Semantic Advantages），对当前编号经验库执行增量操作：ADD / MODIFY / DELETE。\n"
    "请严格仅输出一个合法 JSON 对象，每次最多执行 3 条操作：\n"
    '{"operations": [\n'
    '  {"op": "ADD", "content": "一条具体、可复用的临床开方经验（<=65字）"},\n'
    '  {"op": "MODIFY", "id": "E01", "content": "修订后的经验文本"},\n'
    '  {"op": "DELETE", "id": "E02"}\n'
    "]}\n"
    "要求：优先合并与精炼重复经验，保持经验库紧凑高信噪比，避免泛泛教科书套话。"
)


class TrainingFreeGRPOAgent(EvolvingAgent):
    """Faithful Training-Free GRPO implementation (Tencent Youtu, 2025).

    - Online training:
      1. Performs `G=4` group rollouts at `temperature=0.7` with distinct `sample_id`
         (`g0..g3`, cached strictly by `(model, prompt, sample_id)`), persisting the
         group before reveal.
      2. After reveal of `y`, computes composite reward `0.5*P@5 + 0.5*F1@5` and
         group-relative advantage `(R_g - mean) / (std + eps)`.
      3. Runs LLM Semantic Group-Advantage Analysis comparing high- vs low-advantage
         rollouts against `y`.
      4. Batches semantic advantages every `update_batch_size` steps and invokes the
         Experience Updater (`ADD / MODIFY / DELETE`) to evolve the experience library.
    - Evaluation: freezes experience library and runs single deterministic `temperature=0.0` pass.
    """

    name = "training_free_grpo"

    def __init__(
        self,
        llm_client,
        *,
        group_size: int = 4,
        rollout_temperature: float = 0.7,
        update_batch_size: int = 5,
        max_experiences: int = 25,
        rollout_workers: int | None = None,
        normalizer: HerbNormalizer | None = None,
        temperature: float = 0.0,
        max_herbs: int = 30,
    ) -> None:
        super().__init__(llm_client, normalizer=normalizer, temperature=temperature, max_herbs=max_herbs)
        self.group_size = int(group_size)
        self.rollout_temperature = float(rollout_temperature)
        self.update_batch_size = int(update_batch_size)
        self.max_experiences = int(max_experiences)
        # Avoid multithreading over MockRSkillLLM.calls list unless explicitly asked
        if rollout_workers is None:
            self.rollout_workers = 1 if hasattr(llm_client, "calls") else min(4, self.group_size)
        else:
            self.rollout_workers = max(1, int(rollout_workers))

        self.experiences: list[dict[str, Any]] = []
        self.pending_advantages: list[dict[str, Any]] = []
        self._next_id: int = 1
        self._op_counts: dict[str, int] = {"ADD": 0, "MODIFY": 0, "DELETE": 0}
        self._update_rounds: int = 0

    def _render_experiences(self) -> str:
        if not self.experiences:
            return "（当前经验库为空）"
        return "\n".join(f"- [{e['id']}] {e['content']}" for e in self.experiences)

    def _build_messages(self, case_input: CaseInput) -> list[dict[str, str]]:
        user_msg = (
            f"【已学习的临床开方经验库（Experiences）】\n{self._render_experiences()}\n\n"
            f"当前患者病历：\n{case_input.text}\n\n"
            "请结合上述临床经验与当前患者病历辨证论治，输出四字段处方 JSON。"
        )
        return [
            {"role": "system", "content": UNIFIED_PRESCRIBE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def predict(self, case_input: CaseInput, memory: MemoryState) -> Prediction:
        messages = self._build_messages(case_input)
        is_train = (not self.is_eval_mode) and (case_input.split == "train")

        if not is_train:
            res = self.llm.chat_json(
                messages,
                task=f"{self.name}_eval",
                sample_id=f"{self.name}:eval:{case_input.case_id}:s{self.steps_seen}",
                temperature=0.0,
            )
            return parse_prescription_response(
                res,
                case_input.case_id,
                self.normalizer,
                max_herbs=self.max_herbs,
                method=self.name,
                extra_meta={"n_experiences": len(self.experiences), "phase": "eval"},
            )

        # Training phase: G=4 stochastic rollouts at temperature=0.7 with distinct sample_id
        def _one_rollout(g: int) -> tuple[int, Prediction]:
            sid = f"{self.name}:rollout:{case_input.case_id}:s{self.steps_seen}:g{g}"
            res = self.llm.chat_json(
                messages,
                task=f"{self.name}_rollout",
                sample_id=sid,
                temperature=self.rollout_temperature,
            )
            p = parse_prescription_response(
                res,
                case_input.case_id,
                self.normalizer,
                max_herbs=self.max_herbs,
                method=self.name,
                extra_meta={"sample_id": sid, "group_idx": g},
            )
            return g, p

        if self.rollout_workers > 1 and self.group_size > 1:
            with ThreadPoolExecutor(max_workers=self.rollout_workers) as pool:
                rollouts = [p for _, p in pool.map(_one_rollout, range(self.group_size))]
        else:
            rollouts = [_one_rollout(g)[1] for g in range(self.group_size)]

        primary = next((r for r in rollouts if r.ok), rollouts[0])
        group_payload = [
            {
                "group_idx": idx,
                "sample_id": r.meta.get("sample_id", f"g{idx}"),
                "ok": r.ok,
                "herbs": list(r.herbs),
                "syndrome": list(r.syndrome),
                "treatment": list(r.treatment),
                "formula": list(r.formula),
            }
            for idx, r in enumerate(rollouts)
        ]
        return Prediction(
            case_id=case_input.case_id,
            herbs=list(primary.herbs),
            syndrome=list(primary.syndrome),
            treatment=list(primary.treatment),
            formula=list(primary.formula),
            reasoning=primary.reasoning,
            ok=primary.ok,
            error=primary.error,
            raw_response=primary.raw_response,
            meta={
                "method": self.name,
                "phase": "train_group",
                "group_size": self.group_size,
                "n_experiences": len(self.experiences),
                "group_rollouts": group_payload,
                "endpoint_id": str(primary.meta.get("endpoint_id", "")),
            },
        )

    def _apply_experience_ops(self, ops: list[Any]) -> None:
        if not isinstance(ops, list):
            return
        for raw in ops[:4]:
            if not isinstance(raw, dict):
                continue
            op = str(raw.get("op", "")).strip().upper()
            if op == "ADD":
                content = str(raw.get("content", "") or "").strip()[:180]
                if content and all(content != e["content"] for e in self.experiences):
                    eid = f"E{self._next_id:02d}"
                    self._next_id += 1
                    self.experiences.append({"id": eid, "content": content, "created_step": self.steps_seen})
                    self._op_counts["ADD"] += 1
            elif op == "MODIFY":
                eid = str(raw.get("id", "")).strip()
                content = str(raw.get("content", "") or "").strip()[:180]
                for e in self.experiences:
                    if e["id"] == eid and content:
                        e["content"] = content
                        self._op_counts["MODIFY"] += 1
                        break
            elif op == "DELETE":
                eid = str(raw.get("id", "")).strip()
                before = len(self.experiences)
                self.experiences = [e for e in self.experiences if e["id"] != eid]
                if len(self.experiences) < before:
                    self._op_counts["DELETE"] += 1

        if len(self.experiences) > self.max_experiences:
            self.experiences = self.experiences[-self.max_experiences :]

    def _flush_experience_updates(self) -> None:
        if not self.pending_advantages:
            return
        self._update_rounds += 1
        adv_lines = [
            f"{i}. [{a['case_id']} | mean_P@5={a['mean_p5']:.2f}, spread={a['spread']:.2f}] {a['semantic_advantage']}"
            for i, a in enumerate(self.pending_advantages, 1)
        ]
        user_msg = (
            f"当前经验库（{len(self.experiences)}/{self.max_experiences} 条）：\n{self._render_experiences()}\n\n"
            f"本批次 {len(self.pending_advantages)} 例训练病例的语义组内优势总结：\n" + "\n".join(adv_lines) + "\n\n"
            "请输出经验库更新操作 JSON（ADD / MODIFY / DELETE）。"
        )
        res = self.llm.chat_json(
            [
                {"role": "system", "content": _TFGRPO_EXP_UPDATER_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            task=f"{self.name}_exp_update",
            sample_id=f"{self.name}:expupd:r{self._update_rounds}:s{self.steps_seen}",
            temperature=0.0,
            max_tokens=512,
        )
        if res.ok and isinstance(res.data, dict):
            self._apply_experience_ops(res.data.get("operations") or [])
        self.pending_advantages = []

    def update(self, memory: MemoryState, case_input: CaseInput, pred: Prediction, gold: CaseGold) -> None:
        memory.add(case_input, gold, include_rationale=False)
        self.steps_seen += 1
        gold_herbs = gold_herbs_only(gold)
        rollouts = pred.meta.get("group_rollouts") or [
            {"group_idx": 0, "ok": pred.ok, "herbs": list(pred.herbs)}
        ]

        # Score each rollout and compute group-relative advantages
        scored = []
        rewards = []
        p5s = []
        for r in rollouts:
            herbs = r.get("herbs") or [] if r.get("ok", True) else []
            d = herb_diff_summary(herbs, gold_herbs, k=5)
            rew = 0.5 * d["p@5"] + 0.5 * d["f1@5"]
            rewards.append(rew)
            p5s.append(d["p@5"])
            scored.append({"r": r, "diff": d, "reward": rew})

        r_arr = np.asarray(rewards, dtype=float)
        r_mean = float(r_arr.mean())
        r_std = float(r_arr.std())
        for s in scored:
            s["adv"] = (s["reward"] - r_mean) / (r_std + 1e-6)
        scored.sort(key=lambda x: (-x["reward"], x["r"].get("group_idx", 0)))

        best = scored[0]
        worst = scored[-1]
        spread = float(best["diff"]["p@5"] - worst["diff"]["p@5"])
        mean_p5 = float(np.mean(p5s))

        # Semantic Group-Advantage Analysis whenever group differs or room to improve
        if spread > 0.01 or mean_p5 < 0.80:
            rollout_summary = (
                f"最佳采样（P@5={best['diff']['p@5']:.2f}, Adv={best['adv']:+.2f}）：前5={format_herb_list((best['r'].get('herbs') or [])[:5])}；"
                f"命中={format_herb_list(best['diff']['hits_top5'])}；误开={format_herb_list(best['diff']['wrong_top5'])}\n"
                f"最差采样（P@5={worst['diff']['p@5']:.2f}, Adv={worst['adv']:+.2f}）：前5={format_herb_list((worst['r'].get('herbs') or [])[:5])}；"
                f"命中={format_herb_list(worst['diff']['hits_top5'])}；误开={format_herb_list(worst['diff']['wrong_top5'])}"
            )
            user_msg = (
                f"患者病历：{clip_text(case_input.text, 320)}\n"
                f"组内 rollout（G={len(rollouts)}）相对优势对比：\n{rollout_summary}\n"
                f"医生真实处方：{format_herb_list(gold_herbs)}\n\n"
                "请输出本例的语义组内优势分析 JSON。"
            )
            adv_res = self.llm.chat_json(
                [
                    {"role": "system", "content": _TFGRPO_SEMANTIC_ADV_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                task=f"{self.name}_sem_adv",
                sample_id=f"{self.name}:adv:{case_input.case_id}:s{self.steps_seen}",
                temperature=0.0,
                max_tokens=384,
            )
            sem_adv = ""
            if adv_res.ok and isinstance(adv_res.data, dict):
                sem_adv = str(adv_res.data.get("semantic_advantage", "") or "").strip()[:180]
            if sem_adv:
                self.pending_advantages.append({
                    "case_id": case_input.case_id,
                    "mean_p5": round(mean_p5, 4),
                    "spread": round(spread, 4),
                    "semantic_advantage": sem_adv,
                })

        if self.steps_seen % self.update_batch_size == 0:
            self._flush_experience_updates()

    def memory_entry_count(self) -> int:
        return len(self.experiences)

    def render_memory_text(self) -> str:
        header = (
            f"# Training-Free GRPO Experience Library (n={len(self.experiences)}/{self.max_experiences}, "
            f"G={self.group_size}, rounds={self._update_rounds}, ops={self._op_counts})"
        )
        return header + "\n" + self._render_experiences()

    def export_state(self) -> dict[str, Any]:
        return {
            "experiences": [dict(e) for e in self.experiences],
            "pending_advantages": list(self.pending_advantages),
            "next_id": self._next_id,
            "op_counts": dict(self._op_counts),
            "update_rounds": self._update_rounds,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.experiences = [dict(e) for e in (state.get("experiences") or [])]
        self.pending_advantages = list(state.get("pending_advantages") or [])
        self._next_id = int(state.get("next_id", len(self.experiences) + 1))
        self._op_counts = dict(state.get("op_counts") or {"ADD": 0, "MODIFY": 0, "DELETE": 0})
        self._update_rounds = int(state.get("update_rounds", 0))
