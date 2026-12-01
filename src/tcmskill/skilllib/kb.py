"""PTM 中医知识库（herb_category + 5 份药症关系表 + tcm_kg + 配伍禁忌）查询与好坏方对比归因诊断。

设计原则（避开风险 1）：
- PTM 药症关系表（herb_symptom_db_knowledge.txt、herb_symptom_knowledge.txt 等）覆盖原方仅约 22%，
  不能直接作为压倒原方 F1 的生成目标或主奖励。
- 本模块将药症关系表、herb_category（30 类功效与主治自由文本）、tcm_kg 图谱与配伍禁忌结合，用于：
  1. 同分/近分候选方的知识支持度 tie-break（symptom_coverage、herb_support）；
  2. 揭晓原方后，对「高分好方组 vs 低分坏方组 vs 原方」生成结构化的《知识库对齐与好坏方差异诊断》，
     帮助复盘 Agent 像中医专家一样看清"好方对在什么治法与核心药、坏方误抓了什么表象或偏离了什么治法"。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

RELATION_FILES = (
    "herb_symptom_db_knowledge.txt",
    "herb_symptom_knowledge.txt",
    "symptom_herb_db_knowledge.txt",
    "symptom_herb_knowledge.txt",
    "symptom_herb_tcm_mesh.txt",
)

NEG_RE = re.compile(r"(?:无|不|未|未见|否认|非|莫|勿)$")
CLAUSE_SPLIT_RE = re.compile(r"[，,。；;！!？?\s]+")


class PTMKnowledge:
    """PTM 药症关系与功效知识库（只读药物与症状知识表，不读当前病例原方）。"""

    def __init__(self, herb_to_symptoms: dict[str, set[str]] | None = None):
        self.herb_symptoms: dict[str, set[str]] = defaultdict(set)
        self.symptom_herbs: dict[str, set[str]] = defaultdict(set)
        for h, syms in (herb_to_symptoms or {}).items():
            for s in syms:
                s = s.strip()
                if len(s) >= 2:
                    self.herb_symptoms[h].add(s)
                    self.symptom_herbs[s].add(h)
        terms = sorted(self.symptom_herbs, key=lambda t: (-len(t), t))
        self.term_re = re.compile("|".join(map(re.escape, terms))) if terms else None

    @classmethod
    def load(cls, ptm_dir: str | Path | None, lexicon) -> PTMKnowledge:
        """从 data/raw/PTM/data 加载五份药症知识表；目录不存在时返回空关系表（单测环境下安全降级）。"""
        if not ptm_dir:
            return cls()
        root = Path(ptm_dir)
        if not root.is_dir():
            return cls()
        h2s: dict[str, set[str]] = defaultdict(set)

        def canon(name: str) -> str | None:
            if hasattr(lexicon, "lookup"):
                c = lexicon.lookup(name)
                if c:
                    return c
            if hasattr(lexicon, "normalize"):
                labs = lexicon.normalize(name)
                if labs:
                    return labs[0]
            return name if name in getattr(lexicon, "label_set", set()) else None

        for fname in RELATION_FILES:
            p = root / fname
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                parts = line.split("\t", 1)
                if len(parts) != 2 or not parts[1].strip():
                    continue
                head, tail = parts[0].strip(), [x.strip() for x in parts[1].split() if x.strip()]
                if fname.startswith("herb_symptom"):
                    h = canon(head)
                    if h:
                        h2s[h].update(s for s in tail if len(s) >= 2)
                else:
                    if len(head) >= 2:
                        for raw_h in tail:
                            h = canon(raw_h)
                            if h:
                                h2s[h].add(head)
        return cls(h2s)

    def case_symptoms(self, text: str) -> list[str]:
        """从病例描述中提取未被否定（如"无汗""不渴"）的已知症状词，按出现顺序去重。"""
        if not text or self.term_re is None:
            return []
        found: list[str] = []
        for clause in CLAUSE_SPLIT_RE.split(text):
            if not clause:
                continue
            for m in self.term_re.finditer(clause):
                term = m.group(0)
                prefix = clause[max(0, m.start() - 2) : m.start()]
                if NEG_RE.search(prefix):
                    continue
                if term not in found:
                    found.append(term)
        return found

    def evaluate_rx(self, herbs: Iterable[str], text: str, res=None) -> dict:
        """计算处方在药症知识库与 herb_category 主治原文上的支持度（仅用于同分决胜与诊断，不替代 F1）。"""
        hs = list(dict.fromkeys(herbs or []))
        if not hs:
            return {"symptom_coverage": 0.0, "herb_support": 0.0, "matched_by_herb": {}, "case_symptoms": []}
        syms = self.case_symptoms(text)
        sym_set = set(syms)
        matched_by_herb: dict[str, list[str]] = {}
        covered_syms: set[str] = set()
        supported_count = 0
        for h in hs:
            direct = sorted(sym_set & self.herb_symptoms.get(h, set()))
            # 若药症表未收录，再核对 herb_category 主治描述中是否出现患者正向症状片段
            if not direct and res is not None and hasattr(res, "herb_info"):
                desc = res.herb_info.describe(h, 300) if hasattr(res.herb_info, "describe") else ""
                direct = [s for s in syms if s in desc]
            if direct:
                matched_by_herb[h] = direct
                covered_syms.update(direct)
                supported_count += 1
        sym_cov = round(len(covered_syms) / len(sym_set), 4) if sym_set else None
        herb_sup = round(supported_count / len(hs), 4)
        return {
            "symptom_coverage": sym_cov,
            "herb_support": herb_sup,
            "matched_by_herb": matched_by_herb,
            "case_symptoms": syms,
        }


def _herb_brief(h: str, case_syms: set[str], res, kb: PTMKnowledge | None = None, kg=None) -> str:
    cats = "、".join(sorted(res.herb_info.categories(h))) or "未分类"
    desc = res.herb_info.describe(h, 80) if hasattr(res.herb_info, "describe") else ""
    rel_syms = sorted(case_syms & kb.herb_symptoms.get(h, set())) if kb is not None else []
    kg_fn = []
    if kg is not None and hasattr(kg, "herb_desc"):
        kd = kg.herb_desc(h) or {}
        for k, v in kd.items():
            kg_fn.append(f"{k}:{'/'.join(v[:3])}")
    parts = [f"{h}〔{cats}〕"]
    if rel_syms:
        parts.append(f"对症:{'、'.join(rel_syms[:4])}")
    if kg_fn:
        parts.append("图谱:" + "；".join(kg_fn))
    elif desc:
        parts.append(desc[:45])
    return "（".join([parts[0], "；".join(parts[1:]) + "）"]) if len(parts) > 1 else parts[0]


def diagnose_contrast(text: str, gold: list[str], good_pool: list[dict], bad_pool: list[dict],
                      res, kb: PTMKnowledge | None = None, kg=None) -> dict:
    """结合 herb_category、药症知识表、tcm_kg 与十八反十九畏，生成好方 vs 坏方 vs 原方的知识归因诊断。"""
    gold_set = set(gold)
    case_syms = set(kb.case_symptoms(text)) if kb is not None else set()

    # 1. 原方治法功效构成（按 herb_category 聚合）
    cat_herbs: dict[str, list[str]] = defaultdict(list)
    for h in gold:
        cs = sorted(res.herb_info.categories(h)) or ["未分类"]
        for c in cs:
            cat_herbs[c].append(h)
    gold_profile = [
        {"category": c, "count": len(hs), "herbs": hs}
        for c, hs in sorted(cat_herbs.items(), key=lambda x: (-len(x[1]), x[0]))
    ]

    good_herbs = set().union(*(set(s.get("药物") or []) for s in good_pool)) if good_pool else set()
    bad_herbs = set().union(*(set(s.get("药物") or []) for s in bad_pool)) if bad_pool else set()
    bad_common = set.intersection(*(set(s.get("药物") or []) for s in bad_pool)) if bad_pool else set()

    # 2. 好方命中而坏方普遍漏掉的原方关键药
    winner_hits = [h for h in gold if h in good_herbs and h not in bad_common]
    # 3. 所有候选均漏掉的原方盲区药
    all_pred = good_herbs | bad_herbs
    missed_gold = [h for h in gold if h not in all_pred]

    # 4. 坏方误加的高频药及功效方向偏离
    bad_fp_counter = Counter(
        h for s in bad_pool for h in (s.get("药物") or []) if h not in gold_set and h not in good_herbs
    )
    bad_fp_herbs = [h for h, _ in bad_fp_counter.most_common(6)]
    bad_fp_cats: dict[str, list[str]] = defaultdict(list)
    for h in bad_fp_herbs:
        for c in sorted(res.herb_info.categories(h)) or ["未分类"]:
            bad_fp_cats[c].append(h)

    # 5. 好方中的同功效替代药（未精确命中原方，但与原方未命中药同属一个 herb_category）
    unhit_gold = [h for h in gold if h not in good_herbs]
    soft_subs = []
    for gh in sorted(good_herbs - gold_set):
        for target in unhit_gold:
            if res.herb_info.same_category(gh, target):
                shared = sorted(res.herb_info.categories(gh) & res.herb_info.categories(target))
                soft_subs.append({"pred": gh, "gold": target, "categories": shared})
                break

    # 6. 坏方配伍禁忌检查
    bad_risks = []
    for s in bad_pool:
        v = res.incompat.violations(s.get("药物") or [])
        if v:
            bad_risks.append({"位置": s.get("位置"), "violations": v})

    lines = []
    if gold_profile:
        prof_str = "；".join(f"{x['category']}({x['count']}味:{'、'.join(x['herbs'])})" for x in gold_profile[:6])
        lines.append(f"- 原方治法功效构成（herb_category）：{prof_str}")
    if winner_hits:
        items = "；".join(_herb_brief(h, case_syms, res, kb, kg) for h in winner_hits[:6])
        lines.append(f"- 好方命中而坏方漏掉的核心药：{items}")
    if soft_subs:
        sub_str = "；".join(f"以「{x['pred']}」代「{x['gold']}」（同属{'/'.join(x['categories'])}）" for x in soft_subs[:4])
        lines.append(f"- 好方中的同类功效替代：{sub_str}")
    if bad_fp_cats:
        fp_str = "；".join(f"【{c}】{'、'.join(hs)}" for c, hs in sorted(bad_fp_cats.items(), key=lambda x: -len(x[1]))[:4])
        lines.append(f"- 坏方误加的偏离药及功效类别：{fp_str}")
    if bad_risks:
        r_str = "；".join(
            f"方案{r['位置']}犯" + "、".join(f"{v['type']}({v['a']}-{v['b']})" for v in r["violations"])
            for r in bad_risks
        )
        lines.append(f"- 坏方配伍禁忌警示：{r_str}")
    if missed_gold:
        m_str = "；".join(_herb_brief(h, case_syms, res, kb, kg) for h in missed_gold[:6])
        lines.append(f"- 所有候选均未命中的原方药（核对是否对应细微兼症，无法解释则归入「说不清的」）：{m_str}")

    return {
        "gold_profile": gold_profile,
        "winner_hits": winner_hits,
        "soft_substitutes": soft_subs,
        "bad_false_positives": bad_fp_herbs,
        "bad_risks": bad_risks,
        "missed_gold": missed_gold,
        "text": "\n".join(lines) or "（无明显知识差异）",
    }
