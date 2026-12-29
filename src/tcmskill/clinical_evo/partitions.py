from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from tcm_evo.dual_skill.concepts import CLINICAL_FACETS, PATHOGENESIS_VOCAB


ROOT = Path(__file__).resolve().parents[3]

# Strictly mutually exclusive 8-department 100% partition of PTM's 20 categories (cat 0..19)
DISJOINT_DEPARTMENT_CATS: dict[str, frozenset[int]] = {
    "肺系外感": frozenset({0, 10, 14}),
    "妇科经带胎产": frozenset({3, 17}),
    "儿科惊疳": frozenset({13}),
    "脾胃消化": frozenset({5, 9, 16}),
    "血证虚劳心神": frozenset({7, 8, 15, 19}),
    "头面五官杂病": frozenset({11, 12}),
    "中风痹痛筋骨": frozenset({4, 18}),
    "外科疮疡水湿": frozenset({1, 2, 6}),
}

# Main-paper 3 representative clinical departments (high-freq internal, pregnancy safety, pediatric toxicity)
PRIMARY_DEPARTMENTS: tuple[str, ...] = ("肺系外感", "妇科经带胎产", "儿科惊疳")
# Remaining 5 departments for complete 100% corpus appendix coverage
APPENDIX_DEPARTMENTS: tuple[str, ...] = ("脾胃消化", "血证虚劳心神", "头面五官杂病", "中风痹痛筋骨", "外科疮疡水湿")
ALL_DISJOINT_DEPARTMENTS: tuple[str, ...] = PRIMARY_DEPARTMENTS + APPENDIX_DEPARTMENTS

_CAT_TO_DEPT: dict[int, str] = {
    cat_id: dept for dept, cset in DISJOINT_DEPARTMENT_CATS.items() for cat_id in cset
}


def assign_disjoint_department(cat: int) -> str:
    """Map PTM integer category (0..19) to its unique mutually exclusive clinical department."""
    if cat not in _CAT_TO_DEPT:
        raise ValueError(f"Unknown PTM cat={cat!r}; expected 0..19")
    return _CAT_TO_DEPT[cat]


def normalize_text_key(text: str) -> str:
    """Deterministic text_key for twin-case clustering and disjoint-fold isolation."""
    cleaned = re.sub(r"[\s，。；、：！？,.;:!?()（）【】《》\"'“”]+", "", str(text or "")).strip()
    return hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:16]


class CanonicalSymptomExtractor:
    """Curated external-lexicon TCM clinical symptom extractor (ZERO raw character n-gram splitting)."""

    def __init__(self, root: Path = ROOT, extra_terms: list[str] | None = None):
        lex: set[str] = set()
        meta_path = root / "data" / "processed" / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for s in meta.get("ptm_symptoms") or []:
                s = str(s).strip()
                if len(s) >= 2:
                    lex.add(s)
        for rel in ("data/raw/PTM/data/symptom_contains.txt", "data/raw/PTM/data/symptom_list.txt"):
            p = root / rel
            if p.exists():
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if len(s) >= 2:
                        lex.add(s)
        for _, kws in CLINICAL_FACETS:
            for kw in kws:
                if len(kw) >= 2:
                    lex.add(kw)
        for pt in PATHOGENESIS_VOCAB:
            if len(pt) >= 2:
                lex.add(pt)
        # Curated standard clinical terminology additions (GB/T 16751.2 / textbook four-diagnosis terms)
        lex.update({
            "咳嗽", "喘促", "气短", "咳痰", "痰多", "黄痰", "白痰", "痰血", "咯血", "胸闷", "胸痛",
            "发热", "恶寒", "寒热往来", "盗汗", "自汗", "口渴", "口苦", "口干", "咽痛", "咽干",
            "头痛", "头晕", "眩晕", "耳鸣", "耳聋", "目赤", "目昏", "鼻塞", "流涕", "牙痛",
            "呕吐", "恶心", "反酸", "呃逆", "腹痛", "腹胀", "腹满", "泄泻", "便溏", "便秘", "痢疾",
            "心悸", "失眠", "不寐", "健忘", "烦躁", "神昏", "抽搐", "惊风", "癫痫", "中风", "半身不遂",
            "腰痛", "痹痛", "关节痛", "肢体麻木", "浮肿", "水肿", "黄疸", "小便不利", "尿频", "尿痛",
            "月经不调", "痛经", "闭经", "崩漏", "带下", "胎动不安", "产后恶露", "产后腹痛",
            "痈疽", "疮疡", "肿毒", "瘰疬", "湿疹", "瘙痒", "跌打损伤",
            "舌淡", "舌红", "舌绛", "舌紫", "舌暗", "舌胖", "齿痕", "苔白", "苔黄", "苔腻", "苔薄", "少苔", "无苔",
            "脉浮", "脉沉", "脉迟", "脉数", "脉细", "脉滑", "脉弦", "脉涩", "脉弱", "脉紧", "脉洪", "脉缓",
        })
        if extra_terms:
            for t in extra_terms:
                t = str(t).strip()
                if len(t) >= 2:
                    lex.add(t)
        self.lexicon: frozenset[str] = frozenset(lex)
        # Longest-first matching avoids redundant shorter fragments when a specific canonical symptom matches
        self._sorted_terms: list[str] = sorted(self.lexicon, key=lambda x: (-len(x), x))
        self._by_first_char: dict[str, list[str]] = collections.defaultdict(list)
        for t in self._sorted_terms:
            self._by_first_char[t[0]].append(t)

    def extract(self, text: str, given_symptoms: list[str] | None = None) -> list[str]:
        """Extract canonical clinical terms deterministically (sorted, deduplicated, zero n-gram garbage)."""
        found: set[str] = set()
        if given_symptoms:
            for s in given_symptoms:
                s = str(s).strip()
                if s in self.lexicon:
                    found.add(s)
        raw = str(text or "")
        n = len(raw)
        for i in range(n):
            cands = self._by_first_char.get(raw[i])
            if not cands:
                continue
            for term in cands:
                if raw.startswith(term, i):
                    found.add(term)
        # Drop strictly shadowed substrings when a longer canonical symptom already contains them,
        # unless the shorter term is explicitly in given_symptoms.
        explicit = set(given_symptoms or [])
        kept = sorted(
            t for t in found
            if t in explicit or not any((t != o and t in o) for o in found)
        )
        return kept


def load_ptm_partitioned(
    cases_path: Path | None = None,
    *,
    department: str | None = None,
    dedup_test_mode: str = "desc_dup",
) -> dict[str, list[dict[str, Any]]]:
    """Load PTM cases partitioned into train / val / test with mutually exclusive department assignment.

    dedup_test_mode:
      - 'desc_dup': primary blind test filter (flags.desc_dup == False, 3,543/5,019 globally)
      - 'near_dup': secondary blind test filter (flags.near_dup == False, 4,026/5,019 globally)
      - 'none': full official test split (5,019 globally)
    """
    p = cases_path or (ROOT / "data" / "processed" / "cases.jsonl")
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": [], "test_full": []}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            dept = assign_disjoint_department(int(rec["cat"]))
            if department is not None and department != "全科" and dept != department:
                continue
            rec["department"] = dept
            rec["text_key"] = normalize_text_key(rec["desc"])
            sp = rec["split"]
            if sp == "test":
                out["test_full"].append(rec)
                flags = rec.get("flags") or {}
                if dedup_test_mode == "desc_dup" and flags.get("desc_dup", False):
                    continue
                if dedup_test_mode == "near_dup" and flags.get("near_dup", False):
                    continue
                out["test"].append(rec)
            elif sp in ("train", "val"):
                out[sp].append(rec)
    return out


def clustered_paired_bootstrap(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    group_by_cid: dict[str, str],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided cluster-robust paired bootstrap grouped by `text_key` (accounts for near-duplicate clusters)."""
    cids = sorted(set(scores_a) & set(scores_b))
    if not cids:
        return {"n_cases": 0, "n_groups": 0, "mean_diff": 0.0, "ci95": [0.0, 0.0], "p_value": 1.0}
    groups: dict[str, list[float]] = collections.defaultdict(list)
    for cid in cids:
        g = group_by_cid.get(cid, cid)
        groups[g].append(float(scores_a[cid]) - float(scores_b[cid]))
    g_keys = sorted(groups.keys())
    g_sums = np.array([sum(groups[g]) for g in g_keys], dtype=np.float64)
    g_cnts = np.array([len(groups[g]) for g in g_keys], dtype=np.float64)
    obs = float(g_sums.sum() / g_cnts.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g_keys), size=(n_resamples, len(g_keys)))
    boot = g_sums[idx].sum(axis=1) / np.maximum(1.0, g_cnts[idx].sum(axis=1))
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    p = float(2.0 * min((boot <= 0.0).mean(), (boot >= 0.0).mean()))
    return {
        "n_cases": len(cids),
        "n_groups": len(g_keys),
        "mean_diff": round(obs, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_value": round(min(1.0, max(1.0 / n_resamples, p)), 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error adjusted p-values (preserves input order)."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = round(running, 6)
    return adj
