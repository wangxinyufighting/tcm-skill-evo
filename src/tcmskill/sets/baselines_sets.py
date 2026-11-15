"""同预算基线（第 2 版 4.3）：底座单方、重采样、照抄前 K 医案、程序分型组方、未学习的一次列 K 种治法。

程序基线成本为零，只作表格里的对照行（基线，非上限），不用于判断 agent 这条路能不能走。
候选 = {"herbs": [...], "source": ..., "principle": [类别集合], "principle_text": ""}。
"""
from __future__ import annotations

import copy
from functools import partial

import numpy as np

from .. import prompts as P
from ..foundation.policy import CASES_TITLE, FOUNDATION_RX_SYSTEM, FoundationPolicy
from ..foundation.policy import install_mock_handler as _install_rx
from ..llm import LLMRequestError, build_llm
from .ledger import unit_hash
from .principle import (
    Categories,
    cat_f1,
    cluster_types,
    compose,
    pool_scores,
    type_prescription,
)


def candidate(herbs, source, cats: Categories, principle_text=""):
    return {"herbs": list(herbs), "source": source, "principle": cats.cat_set(cats.vec(herbs)), "principle_text": principle_text}


# ---------------------------------------------------------------------- 底座单方 / 重采样
class BasePolicy(FoundationPolicy):
    """底座 cases 组提示（逐字相同，走缓存）。"""

    def generate(self, llm, cases, neighbors, desc="base"):
        return self.run(llm, cases, [None] * len(cases), [nb[:5] for nb in neighbors], desc=desc)


def sample_llm(cfg, temperature, cache_path, log_path):
    """独立温度采样：每个样本用单独的缓存库，提示词完全相同、可续跑。"""
    c = copy.deepcopy(cfg)
    c.llm.temperature = float(temperature)
    c.llm.thinking = False
    c.llm.cache_path = "" if c.llm.provider == "mock" else str(cache_path)
    llm = build_llm(c)
    llm.call_log_path = str(log_path)
    install_mock_handlers(llm)
    return llm


# ---------------------------------------------------------------------- G1 / G2
def precedent_candidates(neighbors, cats, same_text=(), k=3):
    """G1：同描述的先例优先，其余按相似度。"""
    order = sorted(range(len(neighbors)), key=lambda i: (neighbors[i]["cid"] not in same_text, i))
    return [candidate(neighbors[i]["herbs"], f"G1:C{i + 1}", cats) for i in order[:k]]


def type_candidates(neighbors, cats, global_freq, attachment=None, k=3, n_neighbors=20):
    """G2：前 n 个医案按治法构成聚成至多 k 型，每型由程序组方；类别附件里的分型按医案支持度一起排序。"""
    top = neighbors[:n_neighbors]
    if not top:
        return []
    prof = np.stack([cats.vec(n["herbs"]) for n in top])
    w = np.array([max(n["sim"], 1e-6) for n in top])
    types = []
    for gi, members in enumerate(cluster_types(prof, w, max_k=k)):
        herbs, target = type_prescription([top[j] for j in members], cats, global_freq)
        types.append((float(w[members].sum()), herbs, target, f"G2:t{gi + 1}"))
    for ti, t in enumerate((attachment or {}).get("types", [])):
        target = np.asarray(t["target"])
        support = float(w @ cat_f1(np.tile(target, (len(top), 1)), prof))
        score = dict(pool_scores(top, len(top), global_freq))
        for h in t.get("core_herbs", []):
            score[h] = score.get(h, 0.0) + 0.5
        types.append((support * float(t.get("share", 1.0)), compose(target, score, cats, int(t.get("size", 8))),
                      target, f"G2:cat{ti + 1}"))
    out, seen = [], set()
    for _, herbs, _, src in sorted(types, key=lambda x: -x[0]):
        if herbs and frozenset(herbs) not in seen:
            seen.add(frozenset(herbs))
            out.append(candidate(herbs, src, cats))
    return out[:k]


# ---------------------------------------------------------------------- 基线：一次列 K 种治法
LIST_TASK = "sets_list"
LIST_SYSTEM = FOUNDATION_RX_SYSTEM.split("输出要求：")[0].replace(
    "开具一首中药处方。", "提出 {k} 个彼此不同的辨证 / 治法假设，并为每个假设各开一首中药处方。") + """输出要求：
1. 只输出一个 JSON 对象，不要输出其他文字；不需要为每味药给出引用或证据编号。
2. {k} 个假设的治法要确有区别（不是同一首方的小加减），按你认为的可能性从高到低排列。
3. 药名只能使用【药名词表】中的名称；不写剂量、炮制方法、产地或括号说明。
格式：{{"hypotheses":[{{"syndrome":"证候（不超过 20 字）","principle":"治法（不超过 20 字）","herbs":["药名"]}}]}}"""


class ListPolicy:
    def __init__(self, res, cats, k=3, max_herbs=30):
        self.res, self.cats, self.k, self.max_herbs = res, cats, int(k), int(max_herbs)
        self.system = LIST_SYSTEM.format(k=self.k) + P.vocab_block(res.lexicon.labels)

    def _answer(self, llm, item):
        case, nb = item
        user ="\n\n".join([f"【病例原文】\n{self.res.text(case)}",
                            CASES_TITLE + "\n" + "\n".join(P.render_candidate(i, n["text"], n["herbs"], n["sim"]) for i, n in enumerate(nb, 1)),
                            "请输出 JSON。"])
        r = llm.chat_json([{"role": "system", "content": self.system}, {"role": "user", "content": user}], task=LIST_TASK,
                          meta={"cid": case.cid, "cases": [n["herbs"] for n in nb], "k": self.k})
        out = {"cid": case.cid, "request_failed": bool(r.request_failed), "sets": []}
        hyps = r.data.get("hypotheses") if r.ok and isinstance(r.data, dict) else None
        for i, h in enumerate((hyps if isinstance(hyps, list) else [])[:self.k]):
            names = [x.get("name") if isinstance(x, dict) else x for x in (h.get("herbs") or [])] if isinstance(h, dict) else []
            herbs, _ = self.res.lexicon.normalize_list([x for x in names if isinstance(x, str) and x.strip()])
            if herbs and len(herbs) <= self.max_herbs:
                out["sets"].append(candidate(herbs, f"LIST:h{i + 1}", self.cats))
        return out

    def run(self, llm, cases, neighbors, desc=LIST_TASK):
        items = list(zip(cases, neighbors))
        one = partial(self._answer, llm)
        outs = llm.map(one, items, desc=desc)
        bad = [i for i, o in enumerate(outs) if o["request_failed"]]
        for i, o in zip(bad, llm.map(one, [items[i] for i in bad], desc=f"{desc}_retry") if bad else []):
            outs[i] = o
        if any(o["request_failed"] for o in outs):
            raise LLMRequestError(f"{desc}：请求重试后仍失败")
        return outs


def install_mock_handlers(llm):
    from ..mock import MockLLM

    _install_rx(llm)
    if isinstance(llm, MockLLM) and not hasattr(MockLLM, f"_h_{LIST_TASK}"):
        setattr(MockLLM, f"_h_{LIST_TASK}", staticmethod(
            lambda meta: {"hypotheses": [{"herbs": list(c)[:10]} for c in (meta.get("cases") or [["甘草"]])[:meta.get("k", 3)]]}))


def k_uniform(cid, budget, k_max=3, seed=0) -> int:
    """平均分配：按病例 ID 哈希确定性地给 floor(B) 或 ceil(B) 个，使平均方数等于预算。"""
    base = int(np.floor(budget))
    k = base + (unit_hash("uniform", seed, cid) < budget - base)
    return int(min(max(k, 1), k_max))


# ---------------------------------------------------------------------- 集合
def assemble(main, alternatives, k) -> list[dict]:
    """有序集合：主方在前，备选按顺序补足 k 个，处方完全相同的跳过。"""
    out, seen = [], set()
    for c in [main] + list(alternatives):
        if c and c["herbs"] and frozenset(c["herbs"]) not in seen:
            seen.add(frozenset(c["herbs"]))
            out.append(c)
        if len(out) >= k:
            break
    return out or ([main] if main else [])
