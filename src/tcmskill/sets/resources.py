"""agent 可用的资源（第 2 版 3.3）：每种资源一个开关，开关状态进协议签名，并可进账本。

- 病例库：只含已揭晓的训练病例；相似医案检索（练习时可排除同描述）、先例类型、相似病例的分型统计。
- 按治法取候选药（工具）：给定功效类别，从相似医案和全库统计各类常用药。
- 药物知识：herb_category 中每味药的功效主治原文，按药名查。
- 药症关系：PTM 五份药症关系表，按症状或药名查（不再整表注入）。
- 方剂与证治知识：外部知识图谱 tcm_kg（证候—症状、证候—治法、证候/方—中药），按症状、证型、治法或方名查。
  只读 entitymapping / relationmapping / kg_final_*；herbPair*、symPair*、train/test（处方共现与处方数据）一律不读（6.3-4）。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..decision import text_key
from ..stats import SeenStore
from .principle import Categories, cluster_types

RESOURCES = ("case_types", "principle_herbs", "herb_knowledge", "symptom_relations", "formula_kg", "lookup")
DEFAULT_ON = {"case_types": True, "principle_herbs": True, "herb_knowledge": True, "symptom_relations": True,
              "formula_kg": False, "lookup": True}
QUERY_TYPES = {"herb": "herb_knowledge", "symptom": "symptom_relations", "formula": "formula_kg",
               "principle": "principle_herbs"}


# ---------------------------------------------------------------------- 病例库
class CaseLibrary:
    def __init__(self, res, cats: Categories):
        self.res, self.cats = res, cats
        self.store = SeenStore(res)
        self.by_key: dict[str, list[str]] = defaultdict(list)

    def __len__(self):
        return self.store.n

    def add(self, cases):
        cases = list(cases)
        bad = [c.cid for c in cases if c.split != "train"]
        if bad:   # 6.3-3：val / test 永不入库
            raise ValueError(f"只有训练病例可以入库：{bad[:3]}")
        new = [c for c in cases if c.cid not in self.store.pos]
        self.store.add(new)
        for c in new:
            self.by_key[text_key(c.desc)].append(c.cid)

    def same_text(self, case):
        return [c for c in self.by_key.get(text_key(case.desc), ()) if c != case.cid]

    def neighbors(self, cases, k, exclude_same_text=False) -> list[list[dict]]:
        if not len(self) or k <= 0:
            return [[] for _ in cases]
        excl = [{c.cid} | (set(self.same_text(c)) if exclude_same_text else set()) for c in cases]
        hits = self.store.neighbors_by_text([self.res.text(c) for c in cases], k, exclude=excl)
        return [[{"cid": cid, "sim": round(float(s), 4), "text": self.store.texts[self.store.pos[cid]],
                  "herbs": list(self.res.cases[cid].herbs), "cat": self.res.cases[cid].cat} for cid, s in row] for row in hits]

    def precedent(self, case, exclude_same_text=False) -> str:
        """unique：库里有同描述病例且处方全相同；ambiguous：同描述但处方不同；none：没有。"""
        same = [] if exclude_same_text else self.same_text(case)
        if not same:
            return "none"
        return "unique" if len({frozenset(self.res.cases[c].herbs) for c in same}) == 1 else "ambiguous"


def type_stats(neighbors, cats: Categories, max_types=3, n_herbs=8) -> list[dict]:
    """相似病例的分型统计：按治法构成聚类，每型给占比、类别集合、常用药（带例数）。"""
    if not neighbors:
        return []
    prof = np.stack([cats.vec(n["herbs"]) for n in neighbors])
    w = np.array([max(n["sim"], 1e-6) for n in neighbors])
    out = []
    for g in cluster_types(prof, w, max_k=max_types):
        target = (w[g, None] * prof[g]).sum(0) / w[g].sum()
        herbs = Counter(h for j in g for h in neighbors[j]["herbs"])
        out.append({"n": len(g), "share": round(float(w[g].sum() / w.sum()), 2), "principle": cats.cat_set(target),
                    "herbs": [f"{h}({c})" for h, c in herbs.most_common(n_herbs)],
                    "examples": [f"C{j + 1}" for j in g[:3]]})
    return out


def render_types(types) -> str:
    return "\n".join(f"- 型{i}：{t['n']} 例（加权占比 {t['share']:.0%}）；类别 {'、'.join(t['principle']) or '—'}；"
                     f"常用药 {'、'.join(t['herbs'])}；如 {'、'.join(t['examples'])}" for i, t in enumerate(types, 1)) or "（无）"


# ---------------------------------------------------------------------- 工具与查询
class Knowledge:
    """按需查询的外部 / 内部知识。所有查询都只读药物与知识表，不读当前病例的原方。"""

    def __init__(self, res, cats: Categories, kb=None, kg_dir=None, max_items=8):
        self.res, self.cats, self.kb, self.max_items = res, cats, kb, max_items
        self.kg = FormulaKG(kg_dir) if kg_dir and Path(kg_dir).exists() else None

    def herb(self, name):
        label = self.res.lexicon.lookup(name) if hasattr(self.res.lexicon, "lookup") else name
        label = label or name
        texts = []
        if self.kb is not None:
            texts = [self.kb.evidence[e].text for e in self.kb.by_herb.get(label, []) if self.kb.evidence[e].kind == "herb"]
        cats = sorted(self.res.herb_info.categories(label))
        if not texts and not cats:
            return f"{name}：未找到"
        return f"{label}（{'、'.join(cats) or '未分类'}）：" + ("；".join(t[:120] for t in texts[:2]) or "无功效原文")

    def symptom(self, term):
        if self.kb is None:
            return f"{term}：药症关系表未加载"
        herbs = Counter()
        for t in [term] + [s["term"] for s in self.kb.spans(term)]:
            for e in self.kb.by_symptom.get(t, []):
                herbs.update(self.kb.evidence[e].herbs)
        if herbs:
            return f"症状「{term}」相关药：" + "、".join(h for h, _ in herbs.most_common(self.max_items * 2))
        label = term if term in self.res.lexicon.label_set else None
        if label:   # 按药名查它关联的症状
            terms = Counter(t for e in self.kb.by_herb.get(label, []) for t in self.kb.evidence[e].terms)
            return f"药「{label}」相关症状：" + ("、".join(t for t, _ in terms.most_common(self.max_items * 2)) or "无")
        return f"{term}：药症关系表中未找到"

    def principle(self, categories, neighbors, n=None):
        """按治法取候选药：每个功效类别，从相似医案（相似度加权）取常用药，不足时用全库频次补。"""
        n = n or self.max_items // 2
        cats = [c for c in re.split(r"[、，,\s]+", categories) if c in self.cats.index] if isinstance(categories, str) else list(categories)
        if not cats:
            return f"未识别的功效类别：{categories}（可用：{'、'.join(self.cats.names)}）"
        local = defaultdict(float)
        for nb in neighbors:
            for h in nb["herbs"]:
                local[h] += max(nb["sim"], 1e-6)
        lines = []
        for c in cats:
            pool = [h for h in self.res.lexicon.labels if c in self.res.herb_info.categories(h)]
            ranked = sorted(pool, key=lambda h: (-local.get(h, 0.0), -self.res.herb_freq.get(h, 0)))[:n]
            lines.append(f"{c}：{'、'.join(ranked)}")
        return "\n".join(lines)

    def formula(self, q):
        if self.kg is None:
            return "方剂与证治知识未加载"
        return self.kg.query(q, self.max_items)

    def run(self, queries, enabled, neighbors, limit=4) -> list[dict]:
        out = []
        for q in (queries or [])[:limit]:
            if not isinstance(q, dict):
                continue
            kind, text = str(q.get("type") or ""), str(q.get("q") or "").strip()
            res_name = QUERY_TYPES.get(kind)
            if not text or not res_name:
                out.append({"type": kind, "q": text, "result": "不支持的查询类型"})
            elif not enabled.get(res_name):
                out.append({"type": kind, "q": text, "result": "该资源未开启"})
            else:
                fn = {"herb": self.herb, "symptom": self.symptom, "formula": self.formula}.get(kind)
                result = self.principle(text, neighbors) if kind == "principle" else fn(text)
                out.append({"type": kind, "q": text, "result": result})
        return out


class FormulaKG:
    """外部中医知识图谱（id 三元组）。只读映射与 kg_final_*，不读处方或共现文件。"""

    FORBIDDEN = ("herbPair", "symPair", "train.txt", "test.txt")
    USE = frozenset({"症状", "证候", "治法", "主治", "中药", "功能"})

    def __init__(self, root):
        root = Path(root)
        files = sorted(root.glob("kg_final_*.txt"))
        if any(any(f in p.name for f in self.FORBIDDEN) for p in files):
            raise ValueError("知识图谱目录里的处方 / 共现文件不能作为知识来源")
        files = [p for p in files if "two_hop" in p.name] or files   # 优先用二阶（含一阶）
        name = {}
        for line in (root / "entitymapping.txt").read_text(encoding="utf-8").splitlines():
            parts = line.rsplit("\t", 1)
            if len(parts) == 2 and parts[1].strip().isdigit():
                name[int(parts[1])] = parts[0]
        rel = {}
        for line in (root / "relationmapping.txt").read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 2:
                rel[int(parts[1])] = parts[0]
        self.out = defaultdict(lambda: defaultdict(set))   # 实体 → 关系 → 尾实体
        self.inv = defaultdict(lambda: defaultdict(set))
        path = files[-1] if files else None
        for line in (path.read_text(encoding="utf-8").splitlines() if path else []):
            p = line.split()
            if len(p) != 3:
                continue
            h, r, t = name.get(int(p[0])), rel.get(int(p[1])), name.get(int(p[2]))
            if h and t and r in self.USE:
                self.out[h][r].add(t)
                self.inv[t][r].add(h)
        self.names = sorted(set(self.out) | set(self.inv), key=len, reverse=True)

    def describe(self, entity, n):
        rows = [f"{r}：{'、'.join(sorted(v)[:n])}" for r, v in self.out.get(entity, {}).items() if r != "症状"]
        sym = sorted(self.out.get(entity, {}).get("症状", ()))[:n]
        if sym:
            rows.append(f"症状：{'、'.join(sym)}")
        return f"【{entity}】" + ("；".join(rows) or "无更多信息")

    def query(self, q, n=8):
        if q in self.out:
            return self.describe(q, n)
        hits = [e for e in self.names if len(e) >= 2 and e in q][:3] or [e for e in self.names if q in e][:3]
        if not hits:
            return f"「{q}」：知识图谱中未找到"
        lines = []
        for e in hits:
            parents = sorted(self.inv.get(e, {}).get("症状", ()))[:n]   # 症状 → 可能的证候
            lines.append(self.describe(e, n) + (f"；可见于：{'、'.join(parents)}" if parents else ""))
        return "\n".join(lines)

