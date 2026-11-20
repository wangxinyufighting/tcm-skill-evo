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


def score(pred, gold, res) -> dict:
    pred = list(dict.fromkeys(pred or []))
    if not pred:
        row = {"f1": 0.0, "p": 0.0, "r": 0.0, "soft_f1": 0.0, "category_f1": 0.0, "n_herbs": 0, "risk": 0, "valid": False}
        row.update({f"{m}@{k}": 0.0 for k in RANK_KS for m in ("p", "r", "ndcg")})
        return row
    p, r, f = prf(pred, gold)
    _, _, sf = soft_prf(pred, gold, res.herb_info.same_category)
    row = {"f1": f, "p": p, "r": r, "soft_f1": sf, "category_f1": category_f1(pred, gold, res.herb_info),
           "n_herbs": len(pred), "risk": len(res.incompat.violations(pred)), "valid": True}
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
