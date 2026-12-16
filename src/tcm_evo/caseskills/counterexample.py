"""Counterexamples to the deployed procedure, measured before any challenger is selected."""
from __future__ import annotations

from array import array
from collections import Counter

import numpy as np

from .program import Notebook, triggers

CORRECT = """
新的研究问题：长主治上许多重叠片段反复支持同一味常见药，排挤了区分性较强但少见的候选。不要盲目交换第5、6名。你现在能读历史首选程序在相似条件下的反例。先看哪些药反复漏掉，哪些反复误报，尝试写能纠错且避免来回振荡的技能。
evidence 现在还可使用 M=这N例中该药出现在真值却没进当时首选五名的次数，F=当时进首选五名但真值不含这味药的次数。U和V分别是该药在全部已揭晓病例中的漏报率和误报率（分母都是总例数）。所以历史首选报出次数为 C-M+F。系统在计算零关联对照时同时令 C=N*P、M=N*U、F=N*V。以上变量只给evidence，rank看不到。冷启动时这些计数很小。
请生成三个实质不同的方案。一个用漏报和误报相对全局的增量来抵消一部分重复计票。一个对比长短描述，尝试让有证据的低背景率候选也有机会进入前五，并且能在没有草稿时工作。另一个保留本轮有效部分，按最新误差诊断局部改进。反例计数来自不断变化的过去程序，不能直接取代原始命中率。"""


class Counterexamples(Notebook):
    """Store sparse top-five mistakes and hits alongside the revealed support counts."""
    def __init__(self, vocabulary):
        super().__init__(vocabulary)
        self.events = {}
        self.misses = np.zeros_like(self.total)
        self.false = np.zeros_like(self.total)

    def observe(self, case, herbs, *, revealed, prediction):
        super().observe(case, herbs, revealed=revealed)
        actual = set(herbs)
        chosen = set(prediction[:5]) & self.idx.keys()
        self.misses[[self.idx[h] for h in actual - chosen]] += 1
        self.false[[self.idx[h] for h in chosen - actual]] += 1
        ids = sorted(self.idx[h] + (0 if h in actual else len(self.idx)) for h in chosen)
        for t in triggers(case.text, case.cues):
            if t not in self.events:
                self.events[t] = array("I")
            self.events[t].extend(ids)

    def evidence(self, case, draft=(), *, text=True, placebo=None):
        obs = super().evidence(case, draft, text=text, placebo=placebo)
        signals, _, _, cells = obs
        missed = signals["C"].copy()
        false = np.zeros_like(missed)
        n = len(self.idx)
        for i, t in enumerate(cells):
            counts = np.bincount(self.events[t], minlength=2*n)
            missed[i] -= counts[:n]
            false[i] = counts[n:]
        seen = max(1, len(self.seen))
        signals.update(M=missed, F=false, U=self.misses / seen, V=self.false / seen)
        return obs


def breakdown(batch, deployed, book):
    """Use training cases only, after the entire window has been committed."""
    rows = []
    for lo, hi in ((0, 9), (9, 20), (20, 40), (40, 10**9)):
        subset = [c for c in batch if lo <= len(c.text) < hi]
        if not subset:
            continue
        misses, extra = Counter(), Counter()
        wins = 0
        for c in subset:
            actual, chosen = set(c.herbs), set(deployed[c.key][:5])
            wins += len(actual & chosen)
            misses.update(sorted(actual - chosen))
            extra.update(sorted(chosen - actual))
        rows.append([lo, len(subset), round(wins / (len(subset)*5), 4),
                     misses.most_common(6), extra.most_common(6)])
    return {"分段_字数下限例数P5漏报误报": rows, "已累计反馈": len(book.seen)}


def learn(book, case, herbs, predictions):
    if isinstance(book, Counterexamples):
        book.observe(case, herbs, revealed=True, prediction=predictions[case.key])
    else:
        book.observe(case, herbs, revealed=True)
