"""一张方对原方的全部得分（指南 14.5），以及多张方的合并指标。"""
from __future__ import annotations

from collections import defaultdict

from ..metrics import at_k, prf, soft_prf

RANK_KS = (5, 10)
UNCAT = "未分类"


def category_vector(herbs, herb_info) -> dict[str, float]:
    """每味药权重 1，平均分给它的各个功效类别；没有类别的药归入「未分类」。"""
    v: dict[str, float] = defaultdict(float)
    for h in dict.fromkeys(herbs):
        cats = sorted(herb_info.categories(h)) or [UNCAT]
        for c in cats:
            v[c] += 1.0 / len(cats)
    return dict(v)


def category_f1(pred, gold, herb_info) -> float:
    a, b = category_vector(pred, herb_info), category_vector(gold, herb_info)
    tot = sum(a.values()) + sum(b.values())
    if not tot:
        return 1.0
    return 2 * sum(min(a.get(c, 0.0), b.get(c, 0.0)) for c in set(a) | set(b)) / tot


def rank_metrics(ranked, gold) -> dict:
    out = {}
    for k in RANK_KS:
        p, r, n = at_k(list(ranked), gold, k)
        out[f"p@{k}"], out[f"r@{k}"], out[f"ndcg@{k}"] = p, r, n
    return out


def compute_utility(f1: float, soft_f1: float, cat_f1: float, risk: int = 0, gold_risk: int = 0, valid: bool = True) -> float:
    """综合效用分 U：以原方 F1 为主（0.65），辅以同功效 Soft-F1（0.20）与治法构成 Cat-F1（0.15），扣除新增配伍禁忌。
    不把残缺的字面药症表直接加权进 U（避开风险 1）；药症知识支持度仅用于同分决胜与复盘归因。"""
    if not valid:
        return 0.0
    u = 0.65 * f1 + 0.20 * soft_f1 + 0.15 * cat_f1 - 0.10 * max(0, int(risk) - int(gold_risk))
    return round(float(max(0.0, min(1.0, u))), 6)


def score(pred, gold, res, kb=None, case_text: str = "") -> dict:
    pred = list(dict.fromkeys(pred or []))
    gold = list(dict.fromkeys(gold or []))
    gold_risk = len(res.incompat.violations(gold)) if hasattr(res, "incompat") else 0
    if not pred:
        row = {"f1": 0.0, "p": 0.0, "r": 0.0, "soft_f1": 0.0, "category_f1": 0.0, "utility": 0.0,
               "symptom_coverage": 0.0, "herb_support": 0.0, "n_herbs": 0, "risk": 0, "gold_risk": gold_risk, "valid": False}
        row.update({f"{m}@{k}": 0.0 for k in RANK_KS for m in ("p", "r", "ndcg")})
        return row
    p, r, f = prf(pred, gold)
    _, _, sf = soft_prf(pred, gold, res.herb_info.same_category)
    cf = category_f1(pred, gold, res.herb_info)
    risk = len(res.incompat.violations(pred)) if hasattr(res, "incompat") else 0
    kb_ev = kb.evaluate_rx(pred, case_text, res) if kb is not None else {"symptom_coverage": None, "herb_support": 0.0}
    u = compute_utility(f, sf, cf, risk=risk, gold_risk=gold_risk, valid=True)
    row = {"f1": f, "p": p, "r": r, "soft_f1": sf, "category_f1": cf, "utility": u,
           "symptom_coverage": kb_ev["symptom_coverage"], "herb_support": kb_ev["herb_support"],
           "n_herbs": len(pred), "risk": risk, "gold_risk": gold_risk, "valid": True}
    row.update(rank_metrics(pred, gold))
    return row

def merged_ranking(rxs) -> list[str]:
    """多张方的药按「出现的张数降序、最靠前的位置升序」合并排序。"""
    cnt: dict[str, int] = defaultdict(int)
    pos: dict[str, int] = {}
    for rx in rxs:
        for i, h in enumerate(dict.fromkeys(rx)):
            cnt[h] += 1
            pos[h] = min(pos.get(h, i), i)
    return sorted(cnt, key=lambda h: (-cnt[h], pos[h]))


def multi(rxs, gold, res) -> dict:
    rxs = [list(r) for r in rxs if r]
    if not rxs:
        out = {"f1@k": 0.0, "category_f1@k": 0.0, "n_out": 0}
        out.update({f"merged_{k}": v for k, v in rank_metrics([], gold).items()})
        return out
    scores = [score(r, gold, res) for r in rxs]
    out = {"f1@k": max(s["f1"] for s in scores), "category_f1@k": max(s["category_f1"] for s in scores), "n_out": len(rxs)}
    out.update({f"merged_{k}": v for k, v in rank_metrics(merged_ranking(rxs), gold).items()})
    return out


def competition_ranks(values) -> list[int]:
    """竞争排名：并列取最小名次（1 起）。"""
    return [1 + sum(v > x for v in values) for x in values]



def _kb_tiebreak_better(best_sc: dict, cur_sc: dict, kb_gap: float = 0.05) -> bool:
    """当 F1 相等时，若最优方案在药症覆盖率与有据用药比例上均不低于当前方案、且至少一项高出 >= kb_gap，判为知识占优。"""
    if abs(best_sc.get("f1", 0.0) - cur_sc.get("f1", 0.0)) > 1e-6:
        return False
    b_sup, c_sup = float(best_sc.get("herb_support") or 0.0), float(cur_sc.get("herb_support") or 0.0)
    b_cov, c_cov = best_sc.get("symptom_coverage"), cur_sc.get("symptom_coverage")
    if b_cov is not None and c_cov is not None:
        return b_cov >= c_cov - 1e-9 and b_sup >= c_sup - 1e-9 and ((b_cov - c_cov) >= kb_gap or (b_sup - c_sup) >= kb_gap)
    return (b_sup - c_sup) >= kb_gap


def bucket_solutions(sols: list[dict], scores: list[dict], gold: list[str], res,
                     min_gap: float = 0.05, good_margin: float = 0.03) -> dict:
    """将同一病例的多个候选药方划分为「好方组 good」「坏方组 bad」「微小波动组 noise」（避开风险 1 与风险 2）。

    - 好方组（good）：有效且无新增配伍禁忌、F1 > 0、综合分 U >= U_max - good_margin；
    - 波动组（noise）：与好方组任意方案仅差 <= 1 味药（对称差 <= 1）的采样波动，不进入坏方组以免学到随机伪规律；
    - 坏方组（bad）：与最高分存在实质差距（U_max - U >= min_gap，或同分但知识支持不足，或违犯配伍禁忌/无效），
      并标注败因类型（辨证/治法方向偏离 Type-A vs 治法相近但主药/加减失准 Type-B vs 同分知识支持不足 Type-K vs 配伍禁忌）。
    """
    if not sols:
        return {"ranked": [], "good": [], "bad": [], "noise": [], "failed_skills": [], "all_zero": True, "contrastive": False}
    gold_risk = len(res.incompat.violations(gold)) if hasattr(res, "incompat") else 0
    by_id: dict[str, list[float]] = defaultdict(list)
    for s, sc in zip(sols, scores):
        by_id[s["id"]].append(float(sc.get("f1", 0.0)))

    paired = []
    for s, sc in zip(sols, scores):
        u = sc.get("utility")
        if u is None:
            u = compute_utility(sc.get("f1", 0.0), sc.get("soft_f1", 0.0), sc.get("category_f1", 0.0),
                                risk=sc.get("risk", 0), gold_risk=gold_risk, valid=sc.get("valid", bool(s.get("药物"))))
        row = {
            **s,
            "f1": float(sc.get("f1", 0.0)),
            "soft_f1": float(sc.get("soft_f1", 0.0)),
            "category_f1": float(sc.get("category_f1", 0.0)),
            "utility": float(u),
            "symptom_coverage": sc.get("symptom_coverage"),
            "herb_support": float(sc.get("herb_support") or 0.0),
            "risk": int(sc.get("risk", 0)),
            "valid": bool(sc.get("valid", bool(s.get("药物")))),
            "samples": [round(x, 4) for x in by_id[s["id"]]],
        }
        paired.append(row)

    paired.sort(
        key=lambda r: (
            -r["utility"],
            -r["f1"],
            -r["category_f1"],
            -r["soft_f1"],
            -(r["symptom_coverage"] if r["symptom_coverage"] is not None else -1.0),
            -r["herb_support"],
            r["risk"],
            r.get("位置", 0),
        )
    )
    best = paired[0]
    all_zero = best["f1"] <= 0.0 and best["category_f1"] < 0.35

    good, bad, noise = [], [], []
    for r in paired:
        extra_risk = r["risk"] > gold_risk
        if not all_zero and r["valid"] and not extra_risk and r["f1"] > 0.0 and (
            r["utility"] >= best["utility"] - good_margin and not _kb_tiebreak_better(best, r)
        ):
            r["bucket"] = "good"
            r["failure_type"] = None
            r["sym_diff"] = len(set(r.get("药物") or []) ^ set(best.get("药物") or []))
            good.append(r)

    good_sets = [set(g.get("药物") or []) for g in good] or [set(best.get("药物") or [])]
    for r in paired:
        if r.get("bucket") == "good":
            continue
        rx_set = set(r.get("药物") or [])
        min_diff = min((len(rx_set ^ gs) for gs in good_sets), default=0)
        r["sym_diff"] = min_diff
        extra_risk = r["risk"] > gold_risk
        if not r["valid"] or extra_risk:
            r["bucket"] = "bad"
            r["failure_type"] = "配伍禁忌或无效处方"
            bad.append(r)
            continue
        if min_diff <= 1:
            # 与好方仅差 0–1 味药的微小采样波动，不放入坏方池（避开风险 2）
            r["bucket"] = "noise"
            r["failure_type"] = "单味药随机波动"
            noise.append(r)
            continue
        kb_worse = _kb_tiebreak_better(best, r)
        u_gap = best["utility"] - r["utility"]
        if u_gap >= min_gap or kb_worse:
            r["bucket"] = "bad"
            if best["category_f1"] - r["category_f1"] >= 0.35 or r["category_f1"] < 0.35:
                r["failure_type"] = "辨证/治法方向偏离"
            elif kb_worse and abs(best["f1"] - r["f1"]) <= 1e-6:
                r["failure_type"] = "同分但药症知识支持不足"
            else:
                r["failure_type"] = "治法相近但主药/加减失准"
            bad.append(r)
        else:
            r["bucket"] = "noise"
            r["failure_type"] = "差距未达显著阈值"
            noise.append(r)

    good_skill_ids = {r["id"] for r in good if r.get("kind") == "技能"}
    failed_skills = list(dict.fromkeys(r["id"] for r in bad if r.get("kind") == "技能" and r["id"] not in good_skill_ids))
    return {
        "ranked": paired,
        "good": good,
        "bad": bad,
        "noise": noise,
        "failed_skills": failed_skills,
        "all_zero": all_zero,
        "contrastive": bool(good and bad),
    }

def submit_metrics(ranking, first_rx: dict, n_out: int, gold, res, k_max: int = 3) -> dict:
    """交卷指标：只用各思路的首次执行（温度 0）。ranking 为揭晓前的排序；first_rx：思路 id → 首次执行的药物。

    f1@1 = 排序第一的思路；f1@out = 前 n_out 条的最高分；f1@3 = 前 3 条（不足按实际）的最高分。category_f1 同理。
    合并排序指标在前 n_out 张上计算；主方的 p/r/ndcg@5/10 取排序第一的那张。
    """
    ranked = [i for i in ranking if i in first_rx]
    sc = {i: score(first_rx[i], gold, res) for i in ranked}
    out = {"n_out": min(n_out, len(ranked))}
    for name, n in (("1", 1), ("out", n_out), ("3", k_max)):
        top = ranked[:max(1, n)]
        out[f"f1@{name}"] = max((sc[i]["f1"] for i in top), default=0.0)
        out[f"category_f1@{name}"] = max((sc[i]["category_f1"] for i in top), default=0.0)
    if ranked:
        main = sc[ranked[0]]
        out.update({k: main[k] for k in ("p", "r", "soft_f1") + tuple(f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg"))})
    out.update({f"merged_{k}": v for k, v in rank_metrics(merged_ranking([first_rx[i] for i in ranked[:max(1, n_out)]]), gold).items()})
    return out
