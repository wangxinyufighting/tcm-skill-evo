"""知识图谱：只读 entitymapping.txt、relationmapping.txt、kg_final_two_hop.txt（指南 12.1）。

实体 0–359 为症状与病名，360–1112 为药物，其余为证、治法、表现描述与药物属性。只用到：
证候（症→证）、症状（证→表现）、治法（证→治法）、中药（证或症→药）、主治与功能（药→描述）。
实体表有抽取噪声，原样加载、不清洗。
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

ALLOWED = ("entitymapping.txt", "relationmapping.txt", "kg_final_two_hop.txt")
FORBIDDEN = ("symPair-5.txt", "herbPair-40.txt", "train.txt", "test.txt", "kg_final_one_hop.txt")
N_SYMPTOM, N_HERB_END = 360, 1113
USED = ("证候", "症状", "治法", "中药", "主治", "功能")


def read_kg_file(path) -> str:
    """唯一的读文件入口：拒绝禁用文件，也拒绝白名单以外的任何文件。"""
    name = Path(path).name
    if name in FORBIDDEN or name not in ALLOWED:
        raise ValueError(f"图谱加载器拒绝读取 {name}（只允许 {', '.join(ALLOWED)}）")
    return Path(path).read_text(encoding="utf-8-sig")


class KG:
    def __init__(self, root):
        self.root = Path(root)
        self.name: dict[int, str] = {}
        self.id: dict[str, int] = {}
        for line in read_kg_file(self.root / "entitymapping.txt").splitlines():
            parts = line.rsplit("\t", 1)
            if len(parts) == 2 and parts[1].strip().lstrip("-").isdigit():
                i = int(parts[1])
                self.name[i] = parts[0]
                self.id.setdefault(parts[0], i)
        rel = {}
        for line in read_kg_file(self.root / "relationmapping.txt").splitlines():
            parts = line.rsplit("\t", 1)
            if len(parts) == 2 and parts[1].strip().isdigit():
                rel[int(parts[1])] = parts[0].strip()
        self.out: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for line in read_kg_file(self.root / "kg_final_two_hop.txt").splitlines():
            p = line.split()
            if len(p) != 3:
                continue
            h, r, t = map(int, p)
            r_name = rel.get(r)
            if r_name in USED:
                self.out[h][r_name].append(t)
        self.symptoms = sorted((i, n) for i, n in self.name.items() if i < N_SYMPTOM and n)
        self.maxlen = max((len(n) for _, n in self.symptoms), default=1)
        self.sym_by_name = {n: i for i, n in self.symptoms}

    def signature(self) -> dict:
        return {n: hashlib.sha256((self.root / n).read_bytes()).hexdigest() for n in ALLOWED}

    def names(self, ids) -> list[str]:
        return [self.name[i] for i in ids if i in self.name]

    # ------------------------------------------------------------------ 症状匹配
    def match_symptoms(self, text: str) -> list[int]:
        """正向最长匹配：在描述中找出名字出现的症状实体（0–359）。"""
        out, i = [], 0
        while i < len(text):
            hit = None
            for L in range(min(self.maxlen, len(text) - i), 0, -1):
                sid = self.sym_by_name.get(text[i:i + L])
                if sid is not None:
                    hit = (sid, L)
                    break
            if hit:
                if hit[0] not in out:
                    out.append(hit[0])
                i += hit[1]
            else:
                i += 1
        return out

    def similar_symptoms(self, text: str, exclude, k: int) -> list[int]:
        """字符相似度补充：名字中出现在描述里的字所占比例 ≥ 0.5，名字至少 2 字。"""
        chars = set(text)
        scored = []
        for sid, n in self.symptoms:
            if sid in exclude or len(n) < 2:
                continue
            s = sum(c in chars for c in n) / len(n)
            if s >= 0.5:
                scored.append((-s, sid))
        return [sid for _, sid in sorted(scored)[:k]]

    # ------------------------------------------------------------------ 候选证
    def candidates(self, text: str, extra: int = 10, max_syndromes: int = 8, max_manifest: int = 6) -> dict:
        matched = self.match_symptoms(text)
        added = self.similar_symptoms(text, set(matched), extra)
        count: Counter = Counter()
        by: dict[int, list[int]] = defaultdict(list)
        for sid in matched + added:
            for syn in dict.fromkeys(self.out.get(sid, {}).get("证候", [])):
                count[syn] += 1
                by[syn].append(sid)
        ranked = sorted(count, key=lambda s: (-count[s], s))[:max_syndromes]
        syndromes = []
        for s in ranked:
            o = self.out.get(s, {})
            syndromes.append({"证": self.name.get(s, str(s)),
                              "命中症状": self.names(by[s]),
                              "治法": self.names(dict.fromkeys(o.get("治法", []))),
                              "表现": self.names(list(dict.fromkeys(o.get("症状", [])))[:max_manifest])})
        return {"描述中的症状": self.names(matched), "相近症状": self.names(added), "候选证": syndromes}

    def herb_desc(self, herb: str, n: int = 6) -> dict:
        """药物层：主治与功能（复盘时说明原方各药的作用）。"""
        i = self.id.get(herb)
        if i is None or not (N_SYMPTOM <= i < N_HERB_END):
            return {}
        o = self.out.get(i, {})
        return {k: self.names(o.get(k, [])[:n]) for k in ("功能", "主治") if o.get(k)}


def render_candidates(c: dict | None) -> str:
    if not c:
        return "（未使用图谱）"
    lines = [f"描述中的图谱症状：{'、'.join(c['描述中的症状']) or '（无）'}",
             f"字面相近的图谱症状（供取舍）：{'、'.join(c['相近症状']) or '（无）'}"]
    for i, s in enumerate(c["候选证"], 1):
        lines.append(f"G{i} {s['证']}（由 {'、'.join(s['命中症状'])} 指向）治法：{'、'.join(s['治法']) or '—'}；"
                     f"表现：{'、'.join(s['表现']) or '—'}")
    if not c["候选证"]:
        lines.append("（图谱中没有指向的证）")
    return "\n".join(lines)
