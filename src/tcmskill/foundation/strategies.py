"""新底座上的候选策略（都只看病例原文 + 全训练集相似医案，不看原方）。

- copy：照抄最相似医案 C1（不调 API）
- vote：前 k 个医案按相似度加权投票，味数取医案味数的加权平均（不调 API）
- free：LLM 看医案自由开方（底座 cases 组的同一提示词）
- select：LLM 选方加减，最终处方 = 底方 − remove + add（沿用第 2 阶段"选方加减"的提示词）
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import partial

from .. import prompts as P
from ..llm import LLMRequestError
from .retrieval import render_cases

SELECT_TASK = "foundation_select"


def copy_c1(neighbors: list[dict]) -> list[str]:
    return list(neighbors[0]["herbs"]) if neighbors else []


def vote(neighbors: list[dict]) -> list[str]:
    if not neighbors:
        return []
    score, first = defaultdict(float), {}
    weight = sum(max(n["sim"], 1e-6) for n in neighbors)
    for rank, n in enumerate(neighbors):
        for h in n["herbs"]:
            score[h] += max(n["sim"], 1e-6)
            first.setdefault(h, (rank, n["herbs"].index(h)))
    length = round(sum(max(n["sim"], 1e-6) * len(n["herbs"]) for n in neighbors) / weight)
    ranked = sorted(score, key=lambda h: (-score[h], first[h]))
    return ranked[:max(1, length)]


class SelectEditPolicy:
    """选方加减。transport 失败抛错（不记成 0 分）；解析失败按无效输出计分。"""

    def __init__(self, res, max_herbs: int = 30):
        self.res, self.max_herbs = res, int(max_herbs)
        self.system = P.PRESCRIBE_SELECT_EDIT + P.vocab_block(res.lexicon.labels)

    def _labels(self, names):
        names = [n.get("name") if isinstance(n, dict) else n for n in (names if isinstance(names, list) else [names])]
        return self.res.lexicon.normalize_list([n for n in names if isinstance(n, str) and n.strip()])

    def _answer(self, llm, item):
        case, neighbors = item
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": P.select_edit_user(self.res.text(case), render_cases(neighbors))}]
        meta = {"cid": case.cid, "cases": [n["herbs"] for n in neighbors]}
        result = llm.chat_json(messages, task=SELECT_TASK, meta=meta)
        out = {"cid": case.cid, "herbs": [], "oov": [], "ok": False, "error": result.error,
               "request_failed": bool(result.request_failed), "base": None}
        if not result.ok or not isinstance(result.data, dict):
            return out
        data = result.data
        m = re.search(r"[Cc]\s*(\d+)", str(data.get("base") or ""))
        bi = int(m.group(1)) - 1 if m else -1
        remove, oov1 = self._labels(data.get("remove") or [])
        add, oov2 = self._labels(data.get("add") or [])
        llm_herbs, oov3 = self._labels(data.get("herbs") or [])
        if 0 <= bi < len(neighbors):
            base = neighbors[bi]["herbs"]
            herbs = list(dict.fromkeys([h for h in base if h not in set(remove)] + add))
            out["base"] = f"C{bi + 1}"
        else:
            herbs = llm_herbs or add
        out.update(oov=oov1 + oov2 + oov3, analysis=str(data.get("syndrome") or "")[:120],
                   remove=remove, add=add, llm_herbs=llm_herbs)
        if len(herbs) > self.max_herbs:
            out.update(error="too_many_herbs", rejected_herbs=herbs)
            return out
        out.update(herbs=herbs, ok=bool(herbs), error=None if herbs else "empty_prescription")
        return out

    def run(self, llm, cases, neighbor_lists, desc=SELECT_TASK):
        items = list(zip(cases, neighbor_lists))
        one = partial(self._answer, llm)
        outs = llm.map(one, items, desc=desc)
        bad = [i for i, o in enumerate(outs) if o["request_failed"]]
        if bad:
            for i, o in zip(bad, llm.map(one, [items[i] for i in bad], desc=f"{desc}_retry")):
                outs[i] = o
        bad = [o["cid"] for o in outs if o["request_failed"]]
        if bad:
            raise LLMRequestError(f"{desc}：{len(bad)}/{len(items)} 个请求重试后仍失败（如 {', '.join(bad[:3])}）")
        return outs


def _mock_select(meta: dict) -> dict:
    """仅流程测试：选 C1，减去最后一味。"""
    base = list(meta["cases"][0]) if meta.get("cases") else []
    return {"syndrome": "（模拟）", "principle": "（模拟）", "base": "C1" if base else "none",
            "remove": base[-1:] if len(base) > 3 else [], "add": [], "herbs": base[:-1]}


def install_mock_select(llm) -> None:
    from ..mock import MockLLM

    if isinstance(llm, MockLLM) and not hasattr(MockLLM, f"_h_{SELECT_TASK}"):
        setattr(MockLLM, f"_h_{SELECT_TASK}", staticmethod(_mock_select))
