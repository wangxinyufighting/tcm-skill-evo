"""底座的两类参考材料：候选药表（药–症关系，按覆盖本例症状数排序）和全训练集相似医案。

两者都只读病例原文，不读原方。医案记忆固定为全部训练集（与 CaseRAG all_train 相同），
检索时只排除病例自己；测试 / 验证病例不在训练集里，因此不受影响。
"""
from __future__ import annotations

from collections import defaultdict

from .. import prompts as P
from ..stats import SeenStore


class FoundationRetriever:
    def __init__(self, res, kb, table_k: int = 30, case_k: int = 5):
        self.res, self.kb = res, kb
        self.table_k, self.case_k = int(table_k), int(case_k)
        self._store = None

    # ------------------------------------------------------------------ 全训练集医案
    @property
    def store(self) -> SeenStore:
        if self._store is None:
            store = SeenStore(self.res)
            store.add(self.res.get(self.res.splits["train"]))
            self._store = store
        return self._store

    def similar_cases(self, cases, k: int | None = None) -> list[list[dict]]:
        k = self.case_k if k is None else int(k)
        if k <= 0:
            return [[] for _ in cases]
        texts = [self.res.text(c) for c in cases]
        hits = self.store.neighbors_by_text(texts, k, exclude=[{c.cid} for c in cases])
        return [[{"cid": cid, "sim": round(float(sim), 3), "text": self.store.texts[self.store.pos[cid]],
                  "herbs": list(self.res.cases[cid].herbs)} for cid, sim in row] for row in hits]

    # ------------------------------------------------------------------ 候选药表
    def herb_table(self, text: str, k: int | None = None) -> list[dict]:
        """病例中出现（未被否定）的症状 → 药–症关系 → 每味药覆盖了几个症状。

        排序：覆盖症状数 ↓、覆盖症状总字数 ↓（长词更具体）、训练集用药频次 ↓、药名。
        只保留药名词表内的药，避免把词表外名称推给模型。
        """
        k = self.table_k if k is None else int(k)
        terms = sorted({s["term"] for s in self.kb.spans(text) if not s["negated"]})
        covered = defaultdict(set)
        labels = self.res.lexicon.label_set
        for term in terms:
            for eid in self.kb.by_symptom.get(term, []):
                for herb in self.kb.evidence[eid].herbs:
                    if herb in labels:
                        covered[herb].add(term)
        ranked = sorted(covered, key=lambda h: (-len(covered[h]), -sum(map(len, covered[h])),
                                                -self.res.herb_freq.get(h, 0), h))
        rows = []
        for herb in ranked[:k] if k > 0 else []:
            cats = sorted(self.res.herb_info.categories(herb))
            rows.append({"herb": herb, "n_covered": len(covered[herb]),
                         "covered": sorted(covered[herb], key=lambda t: (-len(t), t)), "categories": cats})
        return rows


def render_table(rows: list[dict]) -> str:
    lines = []
    for i, r in enumerate(rows, 1):
        cat = f"｜{'、'.join(r['categories'])}" if r["categories"] else ""
        lines.append(f"{i}. {r['herb']}｜覆盖 {r['n_covered']}：{'、'.join(r['covered'])}{cat}")
    return "\n".join(lines)


def render_cases(rows: list[dict]) -> str:
    return "\n".join(P.render_candidate(i, r["text"], r["herbs"], r["sim"]) for i, r in enumerate(rows, 1))
