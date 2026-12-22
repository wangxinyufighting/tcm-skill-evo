"""Combined 1-call `gpt-5.6-luna` rationale judge + 100-case calibration against Route 2 2-call judge.

Halves S2 judge API calls by evaluating `syndrome` and `treatment` in a single
structured JSON call, while preserving exact deterministic normalized-set shortcuts
and verifying statistical equivalence (kappa / Pearson r / mean bias) before deployment.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr

from ..metrics import normalized_exact_match

COMBINED_SYSTEM_PROMPT = (
    "你是资深中医临床评审专家。请分别判断模型预测的中医【证候】与【治法】和真实临床医生标注在中医语义上是否等价或覆盖。\n"
    "请严格仅输出一个合法的 JSON 对象，不要输出任何额外解释：\n"
    '{"syndrome": {"equivalent": true/false, "score": 0.0到1.0之间的语义一致度, "matched_gold_count": 整数, "reason": "不超过30字的简短理由"}, '
    '"treatment": {"equivalent": true/false, "score": 0.0到1.0之间的语义一致度, "matched_gold_count": 整数, "reason": "不超过30字的简短理由"}}'
)


def _parse_dim(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "parse_error", "ok": False}
    try:
        eq = bool(raw.get("equivalent", False))
        sc = float(raw.get("score", 0.0))
        sc = max(0.0, min(1.0, sc))
        mc = int(raw.get("matched_gold_count", 0) or 0)
        rs = str(raw.get("reason", "") or "")[:80]
        return {"equivalent": eq, "score": sc, "matched_gold_count": mc, "reason": rs, "ok": True}
    except (TypeError, ValueError):
        return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "parse_error", "ok": False}


class CombinedRationaleJudge:
    """Single-call syndrome+treatment judge with per-field exact-match shortcuts."""

    def __init__(self, llm_client, *, task_prefix: str = "s2_combined_judge") -> None:
        self.llm = llm_client
        self.task_prefix = task_prefix

    @staticmethod
    def _shortcut(field_name: str, pred_terms: Sequence[str], gold_terms: Sequence[str]) -> dict[str, Any] | None:
        if not gold_terms:
            return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "empty_gold", "ok": True, "shortcut": True}
        if not pred_terms:
            return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "empty_pred", "ok": True, "shortcut": True}
        nem = normalized_exact_match(pred_terms, gold_terms, strip_syndrome_suffix=(field_name == "syndrome"))
        if nem["exact_set"] == 1.0:
            return {
                "equivalent": True,
                "score": 1.0,
                "matched_gold_count": len(set(gold_terms)),
                "reason": "exact_normalized_match",
                "ok": True,
                "shortcut": True,
            }
        return None

    def judge_pair(
        self,
        case_id: str,
        pred_syndrome: Sequence[str],
        gold_syndrome: Sequence[str],
        pred_treatment: Sequence[str],
        gold_treatment: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        sc_syn = self._shortcut("syndrome", pred_syndrome, gold_syndrome)
        sc_trt = self._shortcut("treatment", pred_treatment, gold_treatment)
        if sc_syn is not None and sc_trt is not None:
            return {"syndrome": sc_syn, "treatment": sc_trt}

        user_prompt = (
            f"【证候维度】\n模型预测：{list(pred_syndrome)}\n医生标注：{list(gold_syndrome)}\n\n"
            f"【治法维度】\n模型预测：{list(pred_treatment)}\n医生标注：{list(gold_treatment)}\n\n"
            "请按中医术语语义等价标准（允许近义表述如“肝郁脾虚证”与“肝郁乘脾证”视为等价）分别独立评分，并输出严格 JSON。"
        )
        messages = [
            {"role": "system", "content": COMBINED_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        res = self.llm.chat_json(
            messages,
            task=self.task_prefix,
            sample_id=f"{case_id}:syn_trt_v1",
            temperature=0.0,
            max_tokens=384,
        )
        parsed_syn = sc_syn if sc_syn is not None else (_parse_dim(res.data.get("syndrome")) if (res.ok and isinstance(res.data, dict)) else {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "invalid_json", "ok": False})
        parsed_trt = sc_trt if sc_trt is not None else (_parse_dim(res.data.get("treatment")) if (res.ok and isinstance(res.data, dict)) else {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "invalid_json", "ok": False})

        if not (parsed_syn["ok"] and parsed_trt["ok"]):
            repair_messages = [
                {"role": "system", "content": COMBINED_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"{user_prompt}\n\n"
                        f"注意：上一次输出未能解析为合法双字段 JSON（片段：{str(res.raw or '')[:200]}）。"
                        "请仅输出一行严格合法的 JSON，同时包含 syndrome 与 treatment 两个子对象。"
                    ),
                },
            ]
            res2 = self.llm.chat_json(
                repair_messages,
                task=f"{self.task_prefix}_repair",
                sample_id=f"{case_id}:syn_trt_v1:repair1",
                temperature=0.0,
                max_tokens=384,
            )
            if sc_syn is None and res2.ok and isinstance(res2.data, dict):
                cand = _parse_dim(res2.data.get("syndrome"))
                if cand["ok"]:
                    cand["repaired"] = True
                    parsed_syn = cand
            if sc_trt is None and res2.ok and isinstance(res2.data, dict):
                cand = _parse_dim(res2.data.get("treatment"))
                if cand["ok"]:
                    cand["repaired"] = True
                    parsed_trt = cand

        return {"syndrome": parsed_syn, "treatment": parsed_trt}


def calibration_stats(
    combined_by_id: Mapping[str, Mapping[str, Any]],
    two_call_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare 1-call combined judge vs Route 2 sealed 2-call judge on shared cases."""
    common = sorted(set(combined_by_id) & set(two_call_by_id))
    out: dict[str, Any] = {"n": len(common)}
    for field in ("syndrome", "treatment"):
        x_sc, y_sc, x_eq, y_eq = [], [], [], []
        for cid in common:
            a = combined_by_id[cid][field]
            b = two_call_by_id[cid][field]
            if a.get("ok", True) and b.get("ok", True):
                x_sc.append(float(a["score"]))
                y_sc.append(float(b["score"]))
                x_eq.append(bool(a["equivalent"]))
                y_eq.append(bool(b["equivalent"]))
        if not x_sc:
            out[field] = {"n": 0}
            continue
        xa, ya = np.asarray(x_eq, dtype=bool), np.asarray(y_eq, dtype=bool)
        po = float(np.mean(xa == ya))
        pe = float(np.mean(xa) * np.mean(ya) + (1.0 - np.mean(xa)) * (1.0 - np.mean(ya)))
        kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
        pr = float(pearsonr(x_sc, y_sc).statistic) if len(set(x_sc)) > 1 and len(set(y_sc)) > 1 else 0.0
        sr = float(spearmanr(x_sc, y_sc).statistic) if len(set(x_sc)) > 1 and len(set(y_sc)) > 1 else 0.0
        bias = float(np.mean(x_sc) - np.mean(y_sc))
        eq_bias = float(np.mean(xa) - np.mean(ya))
        out[field] = {
            "n": len(x_sc),
            "combined_score": round(float(np.mean(x_sc)), 4),
            "twocall_score": round(float(np.mean(y_sc)), 4),
            "score_bias": round(bias, 4),
            "combined_equiv": round(float(np.mean(xa)), 4),
            "twocall_equiv": round(float(np.mean(ya)), 4),
            "equiv_bias": round(eq_bias, 4),
            "kappa": round(kappa, 4),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "pass_gate": bool(abs(bias) <= 0.03 and pr >= 0.85 and kappa >= 0.70),
        }
    out["overall_pass"] = bool(out["syndrome"].get("pass_gate") and out["treatment"].get("pass_gate"))
    return out
