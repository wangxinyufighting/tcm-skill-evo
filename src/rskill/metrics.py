"""Prescription evaluation metrics and hidden-rationale agreement evaluators."""
from __future__ import annotations

import collections
import math
import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np

from .schema import CaseGold, CaseInput, Prediction
from .stats import cluster_bootstrap_ci


def _dedup_ordered(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(x).strip() for x in items if str(x).strip()))


def precision_at_k(pred: Sequence[str], gold: Iterable[str], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    top = _dedup_ordered(pred)[:k]
    g = set(gold)
    return len(set(top) & g) / float(k)


def recall_at_k(pred: Sequence[str], gold: Iterable[str], k: int = 5) -> float:
    g = set(gold)
    if k <= 0 or not g:
        return 0.0
    top = _dedup_ordered(pred)[:k]
    return len(set(top) & g) / float(len(g))


def f1_at_k(pred: Sequence[str], gold: Iterable[str], k: int = 5) -> float:
    p = precision_at_k(pred, gold, k)
    r = recall_at_k(pred, gold, k)
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def ndcg_at_k(pred: Sequence[str], gold: Iterable[str], k: int = 5) -> float:
    """Binary-relevance NDCG@k aligned with `tcmskill.metrics.at_k`."""
    g = set(gold)
    if k <= 0 or not g:
        return 0.0
    top = _dedup_ordered(pred)[:k]
    dcg = sum((1.0 / math.log2(i + 2)) for i, h in enumerate(top) if h in g)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg if idcg > 0 else 0.0


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def normalize_rationale_term(term: str, *, strip_syndrome_suffix: bool = False) -> str:
    """Canonical string normalization for Chinese syndrome / treatment terms."""
    s = unicodedata.normalize("NFKC", str(term or "")).strip().lower()
    s = re.sub(r"[\s,，。；;、:：()（）\[\]【】\"'“”‘’\-_/]+", "", s)
    if strip_syndrome_suffix and len(s) >= 3:
        s = re.sub(r"(?:证候|证型|类证|证类|证|型)$", "", s)
    return s


def normalized_exact_match(
    pred_terms: Sequence[str],
    gold_terms: Sequence[str],
    *,
    strip_syndrome_suffix: bool = False,
) -> dict[str, float]:
    """String-normalized exact-match metrics between predicted and gold rationale term lists."""
    pset = {
        normalize_rationale_term(t, strip_syndrome_suffix=strip_syndrome_suffix)
        for t in pred_terms
        if normalize_rationale_term(t, strip_syndrome_suffix=strip_syndrome_suffix)
    }
    gset = {
        normalize_rationale_term(t, strip_syndrome_suffix=strip_syndrome_suffix)
        for t in gold_terms
        if normalize_rationale_term(t, strip_syndrome_suffix=strip_syndrome_suffix)
    }
    if not gset:
        return {"exact_set": 0.0, "any_hit": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
    if not pset:
        return {"exact_set": 0.0, "any_hit": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
    inter = len(pset & gset)
    prec = inter / float(len(pset))
    rec = inter / float(len(gset))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "exact_set": 1.0 if pset == gset else 0.0,
        "any_hit": 1.0 if inter > 0 else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "jaccard": inter / float(len(pset | gset)),
    }


class LLMRationaleJudge:
    """Structured LLM equivalence judge for syndrome / treatment rationale alignment.

    Supports response caching and CostLedger accounting through `RSkillLLMClient`.
    Note: Must only be invoked when explicitly budgeted.
    """

    SYSTEM_PROMPT = (
        "你是资深中医临床评审专家。请判断模型预测的中医证候或治法与真实临床医生标注在中医语义上是否等价或覆盖。\n"
        "请严格仅输出一个 JSON 对象，不要输出任何额外解释：\n"
        '{"equivalent": true/false, "score": 0.0到1.0之间的语义一致度, "matched_gold_count": 整数, "reason": "不超过40字的简短理由"}'
    )

    def __init__(self, llm_client, *, task_prefix: str = "rationale_judge") -> None:
        self.llm = llm_client
        self.task_prefix = task_prefix

    def judge(
        self,
        case_id: str,
        field_name: str,
        pred_terms: Sequence[str],
        gold_terms: Sequence[str],
    ) -> dict:
        if not gold_terms:
            return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "empty_gold", "ok": True}
        if not pred_terms:
            return {"equivalent": False, "score": 0.0, "matched_gold_count": 0, "reason": "empty_pred", "ok": True}
        # Fast deterministic short-circuit when exact normalized set matches (0 LLM calls)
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
        user_prompt = (
            f"评估维度：{field_name}\n"
            f"模型预测：{list(pred_terms)}\n"
            f"医生标注：{list(gold_terms)}\n"
            "请按中医术语语义等价标准（允许近义表述如“肝郁脾虚证”与“肝郁乘脾证”视为等价）打分并输出 JSON。"
        )
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        res = self.llm.chat_json(
            messages,
            task=f"{self.task_prefix}_{field_name}",
            sample_id=f"{case_id}:{field_name}",
            temperature=0.0,
        )
        repaired = False
        if not res.ok or not isinstance(res.data, dict):
            # One low-cost format-repair retry to eliminate transient non-JSON judge outputs
            repair_messages = [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"{user_prompt}\n\n"
                        f"注意：上一次输出未能解析为合法 JSON（原输出片段：{str(res.raw or '')[:240]}）。\n"
                        '请只输出一行严格合法的 JSON 对象，例如：{"equivalent": false, "score": 0.3, "matched_gold_count": 0, "reason": "简短理由"}。'
                    ),
                },
            ]
            res = self.llm.chat_json(
                repair_messages,
                task=f"{self.task_prefix}_{field_name}_repair",
                sample_id=f"{case_id}:{field_name}:repair1",
                temperature=0.0,
                max_tokens=256,
            )
            repaired = True
        if not res.ok or not isinstance(res.data, dict):
            return {
                "equivalent": False,
                "score": 0.0,
                "matched_gold_count": 0,
                "reason": res.error or "parse_error",
                "ok": False,
                "repaired": repaired,
            }
        try:
            score = float(res.data.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))
        raw_eq = res.data.get("equivalent", score >= 0.5)
        if isinstance(raw_eq, str):
            eq = raw_eq.strip().lower() in {"true", "1", "yes"}
        else:
            eq = bool(raw_eq)
        try:
            mgc = int(res.data.get("matched_gold_count", 0) or 0)
        except (TypeError, ValueError):
            mgc = 0
        return {
            "equivalent": eq,
            "score": score,
            "matched_gold_count": mgc,
            "reason": str(res.data.get("reason", ""))[:120],
            "ok": True,
            "shortcut": False,
            "repaired": repaired,
        }


def evaluate_predictions(
    cases: Sequence[CaseInput],
    preds_by_id: dict[str, Prediction],
    golds_by_id: dict[str, CaseGold],
    *,
    active_vocab_size: int,
    k: int = 5,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Compute complete prescription + rationale metrics and cluster bootstrap 95% CIs."""
    per_case: dict[str, dict[str, float]] = {}
    group_by_id: dict[str, str] = {}
    gold_herb_cnt: collections.Counter[str] = collections.Counter()
    hit_herb_cnt: collections.Counter[str] = collections.Counter()
    rec_topk_herbs: set[str] = set()

    for c in cases:
        cid = c.case_id
        pred = preds_by_id[cid]
        gold = golds_by_id[cid]
        group_by_id[cid] = c.text_key

        pred_h = _dedup_ordered(pred.herbs) if pred.ok else []
        gold_h = list(dict.fromkeys(gold.herbs))
        top_k = set(pred_h[:k])
        rec_topk_herbs.update(top_k)

        gset = set(gold_h)
        for h in gset:
            gold_herb_cnt[h] += 1
            if h in top_k:
                hit_herb_cnt[h] += 1

        syn_em = normalized_exact_match(pred.syndrome, gold.syndrome, strip_syndrome_suffix=True)
        trt_em = normalized_exact_match(pred.treatment, gold.treatment, strip_syndrome_suffix=False)

        per_case[cid] = {
            f"p@{k}": precision_at_k(pred_h, gold_h, k),
            f"r@{k}": recall_at_k(pred_h, gold_h, k),
            f"f1@{k}": f1_at_k(pred_h, gold_h, k),
            f"ndcg@{k}": ndcg_at_k(pred_h, gold_h, k),
            "jaccard": jaccard(pred_h, gold_h),
            "ok": 1.0 if pred.ok else 0.0,
            "len_pred": float(len(pred_h)),
            "len_gold": float(len(gold_h)),
            "syn_em_f1": syn_em["f1"],
            "syn_em_exact_set": syn_em["exact_set"],
            "syn_em_any_hit": syn_em["any_hit"],
            "trt_em_f1": trt_em["f1"],
            "trt_em_exact_set": trt_em["exact_set"],
            "trt_em_any_hit": trt_em["any_hit"],
        }

    metric_names = [
        f"p@{k}",
        f"r@{k}",
        f"f1@{k}",
        f"ndcg@{k}",
        "jaccard",
        "ok",
        "syn_em_f1",
        "syn_em_exact_set",
        "syn_em_any_hit",
        "trt_em_f1",
        "trt_em_exact_set",
        "trt_em_any_hit",
    ]
    summary: dict[str, object] = {
        "n_cases": len(cases),
        "n_clusters": len(set(group_by_id.values())),
    }
    ci95: dict[str, list[float]] = {}
    for m in metric_names:
        vals = {cid: per_case[cid][m] for cid in per_case}
        boot = cluster_bootstrap_ci(vals, group_by_id, n_boot=n_boot, seed=seed)
        summary[m] = boot["mean"]
        ci95[m] = boot["ci95"]

    macro_all = [hit_herb_cnt[h] / cnt for h, cnt in gold_herb_cnt.items() if cnt >= 1]
    macro_ge5 = [hit_herb_cnt[h] / cnt for h, cnt in gold_herb_cnt.items() if cnt >= 5]
    summary[f"herb_macro_recall@{k}"] = float(np.mean(macro_all)) if macro_all else 0.0
    summary[f"herb_macro_recall@{k}_ge5"] = float(np.mean(macro_ge5)) if macro_ge5 else 0.0
    summary["n_gold_herbs"] = len(gold_herb_cnt)
    summary["n_gold_herbs_ge5"] = len(macro_ge5)
    summary[f"unique_herbs@{k}"] = len(rec_topk_herbs)
    summary["active_vocab_size"] = int(active_vocab_size)
    summary[f"cov@{k}"] = len(rec_topk_herbs) / float(max(1, active_vocab_size))
    summary["ci95"] = ci95
    return {"summary": summary, "per_case": per_case, "group_by_id": group_by_id}
