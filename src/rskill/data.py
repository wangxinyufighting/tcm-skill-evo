"""Data loading, herb normalization, and strict leak-free GroupSplit utilities."""
from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Sequence

from .schema import CaseGold, CaseInput

ANSWER_RE = re.compile(r"<answer>\s*(\[.*?\])\s*</answer>", re.DOTALL)
FORBIDDEN_LEAK_SUBSTRINGS = (
    "以下是患者的",
    "请给出",
    "诊疗风格",
    "模仿id",
    "中医疾病诊断",
    "中医证候诊断",
    "中医治法选择",
    "基础方剂选择",
    "具体中药选择",
)

HOSPITAL_ALIASES: dict[str, str] = {
    "黑顺片": "附子", "白附片": "附子", "熟附片": "附子", "制附片": "附子", "制附子": "附子", "淡附片": "附子",
    "法半夏": "半夏", "姜半夏": "半夏", "清半夏": "半夏", "制半夏": "半夏",
    "仙灵脾": "淫羊藿", "炙淫羊藿": "淫羊藿",
    "元胡": "延胡索", "玄胡": "延胡索", "玄胡索": "延胡索", "醋元胡": "延胡索", "醋延胡索": "延胡索",
    "旱莲草": "墨旱莲", "夜交藤": "首乌藤", "坤草": "益母草", "干益母草": "益母草", "干艾叶": "艾叶",
    "炙甘草": "甘草", "生甘草": "甘草", "粉甘草": "甘草",
    "生黄芪": "黄芪", "炙黄芪": "黄芪",
    "生白术": "白术", "炒白术": "白术", "焦白术": "白术", "麸炒白术": "白术",
    "生赤芍": "赤芍", "炒赤芍": "赤芍", "生白芍": "白芍", "炒白芍": "白芍", "酒白芍": "白芍",
    "醋香附": "香附", "制香附": "香附",
    "生川芎": "川芎", "酒川芎": "川芎",
    "生木香": "木香", "煨木香": "木香", "广木香": "木香",
    "生桂枝": "桂枝", "生当归": "当归", "酒当归": "当归", "全当归": "当归",
    "生龙骨": "龙骨", "煅龙骨": "龙骨", "生牡蛎": "牡蛎", "煅牡蛎": "牡蛎",
    "生石膏": "石膏", "煅石膏": "石膏", "生赭石": "代赭石", "煅赭石": "代赭石",
    "生山楂": "山楂", "焦山楂": "山楂", "炒山楂": "山楂",
    "焦神曲": "神曲", "炒神曲": "神曲", "建曲": "神曲",
    "焦麦芽": "麦芽", "炒麦芽": "麦芽", "生麦芽": "麦芽",
    "焦栀子": "栀子", "炒栀子": "栀子", "生栀子": "栀子",
    "炒酸枣仁": "酸枣仁", "生薏苡仁": "薏苡仁", "炒薏苡仁": "薏苡仁", "薏米": "薏苡仁",
    "茯神木": "茯神", "云茯苓": "茯苓", "白茯苓": "茯苓", "赤茯苓": "茯苓",
    "怀山药": "山药", "生山药": "山药", "炒山药": "山药", "麸炒山药": "山药",
    "怀牛膝": "牛膝", "川牛膝": "川牛膝",
    "制远志": "远志", "炙远志": "远志", "蜜远志": "远志",
    "炙麻黄": "麻黄", "生麻黄": "麻黄", "蜜麻黄": "麻黄",
    "炙百部": "百部", "蜜百部": "百部", "炙紫菀": "紫菀", "蜜紫菀": "紫菀",
    "炙款冬花": "款冬花", "蜜款冬花": "款冬花",
    "苦杏仁": "杏仁", "光杏仁": "杏仁", "燀杏仁": "杏仁", "炒杏仁": "杏仁",
    "炒桃仁": "桃仁", "燀桃仁": "桃仁",
    "全瓜蒌": "瓜蒌", "瓜蒌皮": "瓜蒌皮", "瓜蒌仁": "瓜蒌子", "炒瓜蒌子": "瓜蒌子",
    "制没药": "没药", "醋没药": "没药", "制乳香": "乳香", "醋乳香": "乳香",
    "醋五灵脂": "五灵脂", "炒王不留行": "王不留行", "炒路路通": "路路通",
    "醋柴胡": "柴胡", "北柴胡": "柴胡", "生柴胡": "柴胡", "软柴胡": "柴胡",
    "酒黄芩": "黄芩", "枯黄芩": "黄芩", "生黄芩": "黄芩",
    "酒黄连": "黄连", "川黄连": "黄连", "姜黄连": "黄连",
    "盐黄柏": "黄柏", "关黄柏": "黄柏", "川黄柏": "黄柏",
    "盐知母": "知母", "肥知母": "知母", "盐泽泻": "泽泻", "建泽泻": "泽泻",
    "盐车前子": "车前子", "包煎车前子": "车前子",
    "盐杜仲": "杜仲", "炒杜仲": "杜仲", "盐补骨脂": "补骨脂", "盐菟丝子": "菟丝子",
    "制何首乌": "何首乌", "生何首乌": "何首乌",
    "熟地": "熟地黄", "生地": "生地黄", "丹皮": "牡丹皮",
    "山萸肉": "山茱萸", "萸肉": "山茱萸", "枣皮": "山茱萸",
    "寸冬": "麦冬", "麦门冬": "麦冬", "天门冬": "天冬",
    "川断": "续断", "川续断": "续断",
}

PROC_PREFIX_RE = re.compile(
    r"^(?:麸炒|蜜炙|醋炙|盐炙|酒炙|姜炙|土炒|米炒|砂炒|蛤粉炒|包煎|先煎|后下|烊化|冲服|"
    r"生|炒|炙|醋|酒|盐|姜|蜜|制|煅|煨|焦|干|鲜|麸|净|嫩|老|绵|甜)"
)
PROC_SUFFIX_RE = re.compile(r"(?:炭|片|块|段|丝|粉|粒|珠)$")
SKU_BRACKET_RE = re.compile(r"[\[(（【][^\]\)）】]*[\])）】]")
KEEP_PREFIX_HERBS = ("生地", "熟地", "生石", "干姜", "生姜", "干漆", "甜杏", "绵马", "老鹳", "鲜竹", "嫩桂")


def clean_text(text: str) -> str:
    """Clean citation brackets and normalize whitespace (aligned with `tcm_evo.data.dataset`)."""
    t = re.sub(r"(?:引)?《[^》]{0,80}》(?:卷[^：:，。\s]{0,8})?[：:]?", " ", str(text or ""))
    t = re.sub(r"[（(][^()（）]*\d[^()（）]*[）)]", " ", t)
    t = re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]", " ", t)
    return re.sub(r"\s+", " ", t).strip(" ：:，,；;")


def text_key(text: str) -> str:
    """SHA-256 over NFKC-lowercased alphanumeric characters of cleaned clinical text."""
    normalized = unicodedata.normalize("NFKC", clean_text(text)).lower()
    normalized = "".join(c for c in normalized if c.isalnum())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _extract_raw_emr(user_content: str) -> str:
    s = str(user_content or "").strip()
    if "以下是患者的病例：" in s:
        s = s.split("以下是患者的病例：", 1)[1].lstrip()
    for marker in ("\n\n以下是患者的", "\n以下是患者的", "\n\n请给出", "\n请给出", "请给出中医", "请给出基础", "请给出具体"):
        pos = s.find(marker)
        if pos != -1:
            s = s[:pos]
    s = re.sub(r"\s+", " ", s).strip()
    for bad in FORBIDDEN_LEAK_SUBSTRINGS:
        if bad in s:
            raise ValueError(f"Leakage substring {bad!r} detected in EMR text: {s[:160]!r}")
    return s


def _parse_answer_list(gt_raw: str) -> list[str]:
    m = ANSWER_RE.search(str(gt_raw or ""))
    if not m:
        return []
    try:
        arr = json.loads(m.group(1))
        if isinstance(arr, list):
            return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:
        pass
    return []


class HerbNormalizer:
    """Deterministic, zero-leakage Chinese herb name canonicalizer."""

    def __init__(
        self,
        aliases: dict[str, str] | None = None,
        known_canon: set[str] | None = None,
    ) -> None:
        self.aliases: dict[str, str] = dict(HOSPITAL_ALIASES)
        if aliases:
            self.aliases.update(aliases)
        self.known_canon: set[str] = set(known_canon or ()) | set(self.aliases.values())

    @classmethod
    def from_repo(
        cls,
        aliases_path: str | Path = "kb/herb_aliases.json",
        ptm_herbs_path: str | Path | None = "data/raw/PTM/data/herbs_contains.txt",
    ) -> HerbNormalizer:
        aliases: dict[str, str] = {}
        ap = Path(aliases_path)
        if ap.exists():
            raw = json.loads(ap.read_text(encoding="utf-8"))
            for grp in ("synonyms", "processed"):
                for canon_h, surf_list in (raw.get(grp) or {}).items():
                    for sf in surf_list:
                        aliases[str(sf).strip()] = str(canon_h).strip()
        known: set[str] = set(aliases.values())
        if ptm_herbs_path is not None and Path(ptm_herbs_path).exists():
            for ln in Path(ptm_herbs_path).read_text(encoding="utf-8-sig").splitlines():
                h = ln.strip()
                if h:
                    known.add(h)
        # Hospital aliases take precedence over conflicting surface mappings
        aliases.update(HOSPITAL_ALIASES)
        known |= set(HOSPITAL_ALIASES.values())
        return cls(aliases=aliases, known_canon=known)

    def normalize(self, raw_herb: str) -> str:
        h = unicodedata.normalize("NFKC", str(raw_herb or "").strip())
        # Strip hospital pharmacy SKU brackets like [康源](88折) or (3克/袋)
        h = SKU_BRACKET_RE.sub("", h).strip()
        # Remove trailing dosage annotations if an LLM outputs e.g. "茯苓15g" or "黄芪 30克"
        h = re.sub(r"\s*\d+(?:\.\d+)?\s*(?:g|克|钱|两|分|ml|mg|片|粒|袋|枚|根|支|g/袋).*$", "", h, flags=re.I).strip()
        h = h.strip(" ,，。；;、:：\"'“”")
        if not h:
            return ""
        if h in self.aliases:
            return self.aliases[h]
        if h in self.known_canon:
            return h
        if len(h) >= 3:
            suf = PROC_SUFFIX_RE.sub("", h).strip()
            if suf in self.aliases:
                return self.aliases[suf]
            if suf in self.known_canon:
                return suf
        if len(h) >= 3:
            pre = PROC_PREFIX_RE.sub("", h).strip()
            if pre in self.aliases:
                return self.aliases[pre]
            if pre in self.known_canon:
                return pre
            both = PROC_SUFFIX_RE.sub("", pre).strip()
            if both in self.aliases:
                return self.aliases[both]
            if both in self.known_canon:
                return both
            if len(pre) >= 2 and not h.startswith(KEEP_PREFIX_HERBS):
                return pre
        return h

    def normalize_list(self, raw_herbs: Iterable[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for rh in raw_herbs:
            ch = self.normalize(rh)
            if ch and ch not in seen:
                seen.add(ch)
                out.append(ch)
        return out


def load_ptm(path: str | Path = "data/processed/cases.jsonl") -> tuple[list[CaseInput], dict[str, CaseGold]]:
    """Load processed PTM cases into strict label-blind CaseInput + CaseGold."""
    cases: list[CaseInput] = []
    golds: dict[str, CaseGold] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row["cid"])
            desc = str(row.get("desc", "")).strip()
            tkey = text_key(desc)
            # Extract classical book citation from desc_raw if present
            desc_raw = str(row.get("desc_raw", ""))
            m_book = re.search(r"《([^》]{1,30})》", desc_raw)
            book = m_book.group(1) if m_book else ""
            cases.append(
                CaseInput(
                    case_id=cid,
                    text=desc,
                    text_key=tkey,
                    split=str(row.get("split", "train")),
                    doctor_id=book,
                    patient_group_id=tkey,
                    metadata={"desc_strip": desc, "has_book": bool(book)},
                )
            )
            herbs = tuple(str(h) for h in (row.get("herbs") or []))
            golds[cid] = CaseGold(case_id=cid, herbs=herbs, raw_herbs=herbs)
    return cases, golds


def filter_ptm_unique(
    cases: Sequence[CaseInput],
    *,
    sim_threshold: float = 0.90,
    ngram_range: tuple[int, int] = (2, 4),
    max_features: int = 100000,
    chunk_size: int = 1000,
) -> tuple[list[CaseInput], dict]:
    """Filter PTM into the `PTM-Unique` benchmark subset (Condition A + Condition B).

    - Condition A: `case.text.strip()` occurs strictly once across the full corpus.
    - Condition B: TF-IDF char n-gram cosine similarity with every other case in the
      full corpus is strictly below `sim_threshold` (default 0.90).
    """
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    n = len(cases)
    if n == 0:
        return [], {"n_total": 0, "n_cond_a": 0, "n_cond_ab": 0}

    desc_counts = collections.Counter(c.text.strip() for c in cases)
    cond_a_mask = np.array([desc_counts[c.text.strip()] == 1 for c in cases], dtype=bool)

    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=2 if n >= 20 else 1,
        max_features=max_features,
    )
    X = vec.fit_transform([c.text for c in cases]).astype(np.float32)
    XT = X.T.tocsr()

    max_other_sim = np.zeros(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sims = (X[start:end] @ XT).toarray()
        for lr in range(end - start):
            sims[lr, start + lr] = -1.0
        max_other_sim[start:end] = sims.max(axis=1)

    cond_b_mask = max_other_sim < float(sim_threshold)
    unique_mask = cond_a_mask & cond_b_mask

    def _len_stats(mask: np.ndarray) -> dict:
        lens = np.array([len(cases[i].text.strip()) for i in range(n) if mask[i]], dtype=float)
        if len(lens) == 0:
            return {"n": 0}
        return {
            "n": int(len(lens)),
            "min": int(lens.min()),
            "p25": float(np.percentile(lens, 25)),
            "median": float(np.median(lens)),
            "mean": float(lens.mean()),
            "p75": float(np.percentile(lens, 75)),
            "p90": float(np.percentile(lens, 90)),
            "max": int(lens.max()),
        }

    unique_cases = [cases[i] for i in range(n) if unique_mask[i]]
    stats = {
        "n_total": n,
        "sim_threshold": float(sim_threshold),
        "tfidf_config": {
            "analyzer": "char_wb",
            "ngram_range": list(ngram_range),
            "sublinear_tf": True,
            "min_df": 2 if n >= 20 else 1,
            "max_features": max_features,
        },
        "n_dup_desc": int((~cond_a_mask).sum()),
        "pct_dup_desc": float((~cond_a_mask).mean()),
        "n_cond_a": int(cond_a_mask.sum()),
        "pct_cond_a": float(cond_a_mask.mean()),
        "n_cond_b_only_dropped_from_a": int((cond_a_mask & (~cond_b_mask)).sum()),
        "n_cond_ab": int(unique_mask.sum()),
        "pct_cond_ab": float(unique_mask.mean()),
        "len_dup_desc": _len_stats(~cond_a_mask),
        "len_cond_a_unique_desc": _len_stats(cond_a_mask),
        "len_cond_ab_ptm_unique": _len_stats(unique_mask),
    }
    return unique_cases, stats


def load_ptm_unique(
    path: str | Path = "data/processed/cases.jsonl",
    *,
    sim_threshold: float = 0.90,
    ngram_range: tuple[int, int] = (2, 4),
    max_features: int = 100000,
    chunk_size: int = 1000,
) -> tuple[list[CaseInput], dict[str, CaseGold], dict]:
    """Load PTM and return only the `PTM-Unique` subset (Condition A + Condition B) with stats."""
    all_cases, all_golds = load_ptm(path)
    unique_cases, stats = filter_ptm_unique(
        all_cases,
        sim_threshold=sim_threshold,
        ngram_range=ngram_range,
        max_features=max_features,
        chunk_size=chunk_size,
    )
    unique_golds = {c.case_id: all_golds[c.case_id] for c in unique_cases}
    return unique_cases, unique_golds, stats


def load_gancao_emr(
    parquet_dir: str | Path = "data/raw/gancao_tcm_instruct",
    normalizer: HerbNormalizer | None = None,
) -> tuple[list[CaseInput], dict[str, CaseGold]]:
    """Load all 25,000 Gancao-TCM-Instruct cases from official parquet files.

    Strict Zero-Leakage guarantees:
      - Strips ALL system-prompt doctor cheat tables and downstream prompts.
      - Groups every 5 aligned task rows into one clinical visit.
      - Computes `patient_group_id` linking cases that share `(doctor_id, orig_index)`
        OR identical normalized `现病史` (catching paraphrased duplicate pairs that
        cross the official parquet splits).
    """
    import pandas as pd

    gdir = Path(parquet_dir)
    norm = normalizer or HerbNormalizer.from_repo()
    raw_records: list[dict] = []
    expected_ab = ["disease", "syndrome", "treatment", "formula", "drug"]

    for sp in ("train", "valid", "test"):
        p_path = gdir / f"{sp}.parquet"
        if not p_path.exists():
            continue
        df = pd.read_parquet(p_path)
        n_cases = len(df) // 5
        abilities = df["ability"].tolist()
        data_sources = df["data_source"].tolist()
        prompts = df["prompt"].tolist()
        rms = df["reward_model"].tolist()
        eis = df["extra_info"].tolist()

        for b in range(n_cases):
            i = b * 5
            if abilities[i : i + 5] != expected_ab:
                raise ValueError(f"Unaligned 5-row block at {sp}:{i}: {abilities[i:i+5]}")
            doc_id = str(data_sources[i]).split("_", 1)[0]
            orig_idx = str((eis[i] or {}).get("index", ""))
            u_txt = ""
            for m in prompts[i]:
                if isinstance(m, dict) and m.get("role") == "user":
                    u_txt = str(m.get("content", ""))
                    break
            emr = _extract_raw_emr(u_txt)
            by_ab = {
                abilities[j]: _parse_answer_list(str((rms[j] or {}).get("ground_truth", "")))
                for j in range(i, i + 5)
            }
            m_xbs = re.search(r"现病史\s*[:：](.*)", emr, re.DOTALL)
            xbs_key = text_key(m_xbs.group(1)) if m_xbs else text_key(emr)
            cid = f"gc_{sp}_{b:05d}"
            raw_records.append(
                {
                    "cid": cid,
                    "official_split": sp,
                    "doctor_id": doc_id,
                    "orig_index": orig_idx,
                    "text": emr,
                    "text_key": text_key(emr),
                    "xbs_key": xbs_key,
                    "disease": tuple(by_ab.get("disease", [])),
                    "syndrome": tuple(by_ab.get("syndrome", [])),
                    "treatment": tuple(by_ab.get("treatment", [])),
                    "formula": tuple(by_ab.get("formula", [])),
                    "raw_herbs": tuple(by_ab.get("drug", [])),
                    "herbs": tuple(norm.normalize_list(by_ab.get("drug", []))),
                }
            )

    # Union-Find to build canonical `patient_group_id` linking same text_key, same xbs_key, or same (doc_id, orig_index)
    n = len(raw_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_tkey: dict[str, int] = {}
    seen_xbs: dict[str, int] = {}
    seen_doc_idx: dict[tuple[str, str], int] = {}
    for idx, r in enumerate(raw_records):
        tk = r["text_key"]
        if tk in seen_tkey:
            union(idx, seen_tkey[tk])
        else:
            seen_tkey[tk] = idx
        xk = r["xbs_key"]
        if xk in seen_xbs:
            union(idx, seen_xbs[xk])
        else:
            seen_xbs[xk] = idx
        di = (r["doctor_id"], r["orig_index"])
        if di in seen_doc_idx:
            union(idx, seen_doc_idx[di])
        else:
            seen_doc_idx[di] = idx

    cases: list[CaseInput] = []
    golds: dict[str, CaseGold] = {}
    for idx, r in enumerate(raw_records):
        root = find(idx)
        pgid = f"pg_{raw_records[root]['cid']}"
        cases.append(
            CaseInput(
                case_id=r["cid"],
                text=r["text"],
                text_key=r["text_key"],
                split=r["official_split"],
                doctor_id=r["doctor_id"],
                patient_group_id=pgid,
                metadata={
                    "official_split": r["official_split"],
                    "orig_index": r["orig_index"],
                },
            )
        )
        golds[r["cid"]] = CaseGold(
            case_id=r["cid"],
            herbs=r["herbs"],
            raw_herbs=r["raw_herbs"],
            disease=r["disease"],
            syndrome=r["syndrome"],
            treatment=r["treatment"],
            formula=r["formula"],
        )
    return cases, golds


def assert_split_isolation(splits: dict[str, list[CaseInput]]) -> None:
    """Assert zero case_id, text_key, and patient_group_id overlap across splits."""
    seen_ids: set[str] = set()
    seen_tkeys: set[str] = set()
    seen_pgids: set[str] = set()
    for sp, items in splits.items():
        cur_ids = {c.case_id for c in items}
        if len(cur_ids) != len(items):
            raise ValueError(f"Duplicate case_ids within split {sp!r}")
        cur_tkeys = {c.text_key for c in items}
        cur_pgids = {c.patient_group_id for c in items if c.patient_group_id}
        if seen_ids & cur_ids:
            raise ValueError(f"case_id overlap across splits into {sp!r}")
        if seen_tkeys & cur_tkeys:
            raise ValueError(f"text_key twin leakage across splits into {sp!r}")
        if seen_pgids & cur_pgids:
            raise ValueError(f"patient_group_id leakage across splits into {sp!r}")
        if any(c.split != sp for c in items):
            raise ValueError(f"CaseInput.split mismatch inside split {sp!r}")
        seen_ids |= cur_ids
        seen_tkeys |= cur_tkeys
        seen_pgids |= cur_pgids


def build_group_splits(
    cases: Sequence[CaseInput],
    *,
    val_frac: float = 0.08,
    test_frac: float = 0.20,
    seed: int = 42,
    stratify_by_doctor: bool = True,
) -> dict[str, list[CaseInput]]:
    """Deterministic GroupSplit isolating both `text_key` and `patient_group_id`.

    Uses Union-Find over `(text_key, patient_group_id)` so any connected twin or
    revisit/paraphrase cluster is assigned atomically to a single split.
    """
    n = len(cases)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if val_frac < 0 or test_frac < 0 or val_frac + test_frac >= 1.0:
        raise ValueError(f"Invalid split fractions: val={val_frac}, test={test_frac}")

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_tkey: dict[str, int] = {}
    by_pg: dict[str, int] = {}
    for i, c in enumerate(cases):
        if c.text_key in by_tkey:
            union(i, by_tkey[c.text_key])
        else:
            by_tkey[c.text_key] = i
        if c.patient_group_id:
            if c.patient_group_id in by_pg:
                union(i, by_pg[c.patient_group_id])
            else:
                by_pg[c.patient_group_id] = i

    comp_map: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(n):
        comp_map[find(i)].append(i)

    # Group components by doctor stratum if requested and doctor_ids exist
    strata: dict[str, list[list[int]]] = collections.defaultdict(list)
    use_doc = stratify_by_doctor and all(bool(c.doctor_id) for c in cases)
    for root in sorted(comp_map):
        members = sorted(comp_map[root], key=lambda idx: cases[idx].case_id)
        key = cases[members[0]].doctor_id if use_doc else "__all__"
        strata[key].append(members)

    rng = random.Random(seed)
    out: dict[str, list[CaseInput]] = {"train": [], "val": [], "test": []}

    for s_key in sorted(strata):
        comps = list(strata[s_key])
        comps.sort(key=lambda m: cases[m[0]].case_id)
        rng.shuffle(comps)
        n_total = sum(len(m) for m in comps)
        target_val = int(round(n_total * val_frac))
        target_test = int(round(n_total * test_frac))
        cur_val = 0
        cur_test = 0
        for m in comps:
            if cur_val < target_val:
                sp = "val"
                cur_val += len(m)
            elif cur_test < target_test:
                sp = "test"
                cur_test += len(m)
            else:
                sp = "train"
            for idx in m:
                c = cases[idx]
                out[sp].append(replace(c, split=sp))

    for sp in out:
        out[sp].sort(key=lambda c: c.case_id)
    assert_split_isolation(out)
    return out


def save_splits(splits: dict[str, list[CaseInput]], path: str | Path, *, meta: dict | None = None) -> None:
    """Persist deterministic split manifest (case_id lists + integrity stats)."""
    assert_split_isolation(splits)
    payload = {
        "meta": dict(meta or {}),
        "counts": {sp: len(items) for sp, items in splits.items()},
        "unique_text_keys": {sp: len({c.text_key for c in items}) for sp, items in splits.items()},
        "unique_patient_groups": {sp: len({c.patient_group_id for c in items if c.patient_group_id}) for sp, items in splits.items()},
        "splits": {sp: [c.case_id for c in items] for sp, items in splits.items()},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def apply_saved_splits(cases: Sequence[CaseInput], split_path: str | Path) -> dict[str, list[CaseInput]]:
    """Apply a saved deterministic split manifest to loaded CaseInput objects."""
    doc = json.loads(Path(split_path).read_text(encoding="utf-8"))
    by_id = {c.case_id: c for c in cases}
    out: dict[str, list[CaseInput]] = {}
    for sp, id_list in doc["splits"].items():
        out[sp] = [replace(by_id[cid], split=sp) for cid in id_list]
    assert_split_isolation(out)
    return out
