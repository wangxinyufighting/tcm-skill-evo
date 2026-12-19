#!/usr/bin/env python3
"""Prepare leak-free modern hospital outpatient EMR benchmark (`Gancao-EMR`) from gancao_tcm_instruct parquets.

Strict Zero-Leakage Protocol:
  1. Strips ALL system-prompt doctor-style cheat tables and ALL intermediate diagnostic prompts so `case.text`
     contains EXCLUSIVELY the raw patient outpatient clinical record (`主诉 + 现病史 + 四诊舌脉`).
  2. Performs deterministic `text_key` split isolation (`seed=42, val=0.15, test=0.15`) FIRST, then constructs
     `herbs_contains.txt` and `symptom_contains.txt` STRICTLY from the `train` partition (zero val/test vocab leakage).
  3. Stores real physician intermediate annotations (`中医疾病`, `证候 [理]`, `治法 [法]`, `基础方 [方]`) in a separate
     post-eval file `physician_lffy_annotations.json`—never exposed inside `Case.text` or `cases.jsonl`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from tcm_evo.data.dataset import clean_text, text_key
from tcm_evo.data.lexicon import HerbLexicon

ANSWER_RE = re.compile(r"<answer>\s*(\[.*?\])\s*</answer>", re.DOTALL)
THINK_TRIPLE_RE = re.compile(r'\(\s*"([^"]+)"\s*,\s*"[^"]*症状"\s*,\s*"([^"]+)"\s*\)')

HOSPITAL_ALIASES: dict[str, str] = {
    "黑顺片": "附子",
    "白附片": "附子",
    "熟附片": "附子",
    "制附片": "附子",
    "制附子": "附子",
    "淡附片": "附子",
    "法半夏": "半夏",
    "姜半夏": "半夏",
    "清半夏": "半夏",
    "制半夏": "半夏",
    "仙灵脾": "淫羊藿",
    "炙淫羊藿": "淫羊藿",
    "元胡": "延胡索",
    "玄胡": "延胡索",
    "玄胡索": "延胡索",
    "醋元胡": "延胡索",
    "醋延胡索": "延胡索",
    "旱莲草": "墨旱莲",
    "夜交藤": "首乌藤",
    "坤草": "益母草",
    "干益母草": "益母草",
    "干艾叶": "艾叶",
    "炙甘草": "甘草",
    "生甘草": "甘草",
    "粉甘草": "甘草",
    "生黄芪": "黄芪",
    "炙黄芪": "黄芪",
    "生白术": "白术",
    "炒白术": "白术",
    "焦白术": "白术",
    "麸炒白术": "白术",
    "生赤芍": "赤芍",
    "炒赤芍": "赤芍",
    "生白芍": "白芍",
    "炒白芍": "白芍",
    "酒白芍": "白芍",
    "醋香附": "香附",
    "制香附": "香附",
    "生川芎": "川芎",
    "酒川芎": "川芎",
    "生木香": "木香",
    "煨木香": "木香",
    "广木香": "木香",
    "生桂枝": "桂枝",
    "生当归": "当归",
    "酒当归": "当归",
    "全当归": "当归",
    "生龙骨": "龙骨",
    "煅龙骨": "龙骨",
    "生牡蛎": "牡蛎",
    "煅牡蛎": "牡蛎",
    "生石膏": "石膏",
    "煅石膏": "石膏",
    "生赭石": "代赭石",
    "煅赭石": "代赭石",
    "生山楂": "山楂",
    "焦山楂": "山楂",
    "炒山楂": "山楂",
    "焦神曲": "神曲",
    "炒神曲": "神曲",
    "建曲": "神曲",
    "焦麦芽": "麦芽",
    "炒麦芽": "麦芽",
    "生麦芽": "麦芽",
    "焦栀子": "栀子",
    "炒栀子": "栀子",
    "生栀子": "栀子",
    "炒酸枣仁": "酸枣仁",
    "生薏苡仁": "薏苡仁",
    "炒薏苡仁": "薏苡仁",
    "薏米": "薏苡仁",
    "茯神木": "茯神",
    "云茯苓": "茯苓",
    "白茯苓": "茯苓",
    "赤茯苓": "茯苓",
    "怀山药": "山药",
    "生山药": "山药",
    "炒山药": "山药",
    "麸炒山药": "山药",
    "怀牛膝": "牛膝",
    "川牛膝": "川牛膝",
    "制远志": "远志",
    "炙远志": "远志",
    "蜜远志": "远志",
    "炙麻黄": "麻黄",
    "生麻黄": "麻黄",
    "蜜麻黄": "麻黄",
    "炙百部": "百部",
    "蜜百部": "百部",
    "炙紫菀": "紫菀",
    "蜜紫菀": "紫菀",
    "炙款冬花": "款冬花",
    "蜜款冬花": "款冬花",
    "苦杏仁": "杏仁",
    "光杏仁": "杏仁",
    "燀杏仁": "杏仁",
    "炒杏仁": "杏仁",
    "炒桃仁": "桃仁",
    "燀桃仁": "桃仁",
    "全瓜蒌": "瓜蒌",
    "瓜蒌皮": "瓜蒌皮",
    "瓜蒌仁": "瓜蒌子",
    "炒瓜蒌子": "瓜蒌子",
    "制没药": "没药",
    "醋没药": "没药",
    "制乳香": "乳香",
    "醋乳香": "乳香",
    "醋五灵脂": "五灵脂",
    "炒王不留行": "王不留行",
    "炒路路通": "路路通",
    "醋柴胡": "柴胡",
    "北柴胡": "柴胡",
    "生柴胡": "柴胡",
    "软柴胡": "柴胡",
    "酒黄芩": "黄芩",
    "枯黄芩": "黄芩",
    "生黄芩": "黄芩",
    "酒黄连": "黄连",
    "川黄连": "黄连",
    "姜黄连": "黄连",
    "盐黄柏": "黄柏",
    "关黄柏": "黄柏",
    "川黄柏": "黄柏",
    "盐知母": "知母",
    "肥知母": "知母",
    "盐泽泻": "泽泻",
    "建泽泻": "泽泻",
    "盐车前子": "车前子",
    "包煎车前子": "车前子",
    "盐杜仲": "杜仲",
    "炒杜仲": "杜仲",
    "盐补骨脂": "补骨脂",
    "盐菟丝子": "菟丝子",
    "制何首乌": "何首乌",
    "生何首乌": "何首乌",
    "熟地": "熟地黄",
    "生地": "生地黄",
    "丹皮": "牡丹皮",
    "山萸肉": "山茱萸",
    "萸肉": "山茱萸",
    "枣皮": "山茱萸",
    "寸冬": "麦冬",
    "麦门冬": "麦冬",
    "天门冬": "天冬",
    "川断": "续断",
    "川续断": "续断",
    "仙鹤草": "仙鹤草",
}

PROC_PREFIX_RE = re.compile(
    r"^(?:麸炒|蜜炙|醋炙|盐炙|酒炙|姜炙|土炒|米炒|砂炒|蛤粉炒|包煎|先煎|后下|烊化|冲服|生|炒|炙|醋|酒|盐|姜|蜜|制|煅|煨|焦|干|鲜|麸|净|嫩|老|绵|甜)"
)
PROC_SUFFIX_RE = re.compile(r"(?:炭|片|块|段|丝|粉|粒|珠)$")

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


def _extract_raw_patient_emr(user_content: str) -> str:
    s = str(user_content or "").strip()
    if s.startswith("以下是患者的病例："):
        s = s[len("以下是患者的病例：") :].lstrip()
    elif "以下是患者的病例：" in s:
        s = s.split("以下是患者的病例：", 1)[1].lstrip()
    # Strip everything from the first downstream diagnostic block or instruction line onward
    for marker in ("\n\n以下是患者的", "\n以下是患者的", "\n\n请给出", "\n请给出", "请给出中医", "请给出基础", "请给出具体"):
        pos = s.find(marker)
        if pos != -1:
            s = s[:pos]
    s = re.sub(r"\s+", " ", s).strip()
    for bad in FORBIDDEN_LEAK_SUBSTRINGS:
        if bad in s:
            raise ValueError(f"Leakage substring {bad!r} detected in extracted EMR text: {s[:200]!r}")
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


def _canonicalize_herb_token(raw_h: str, base_aliases: dict[str, str], known_canon: set[str]) -> str:
    h = unicodedata.normalize("NFKC", str(raw_h or "").strip())
    h = re.sub(r"[（(].*?[）)]", "", h).strip()
    if not h:
        return ""
    if h in base_aliases:
        return base_aliases[h]
    if h in known_canon:
        return h
    # Try stripping hospital pharmacy suffixes like 人参片->人参, 茯苓块->茯苓, 黄柏丝->黄柏
    if len(h) >= 3:
        suf_stripped = PROC_SUFFIX_RE.sub("", h).strip()
        if suf_stripped in base_aliases:
            return base_aliases[suf_stripped]
        if suf_stripped in known_canon:
            return suf_stripped
    if len(h) >= 3:
        stripped = PROC_PREFIX_RE.sub("", h).strip()
        if stripped in base_aliases:
            return base_aliases[stripped]
        if stripped in known_canon:
            return stripped
        both = PROC_SUFFIX_RE.sub("", stripped).strip()
        if both in base_aliases:
            return base_aliases[both]
        if both in known_canon:
            return both
        if len(stripped) >= 2 and not h.startswith(("生地", "熟地", "生石", "干姜", "生姜")):
            return stripped
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gancao_dir", default="/mnt/local2/wxy/data/gancao_tcm_instruct")
    ap.add_argument("--base_ptm_dir", default="data/raw/PTM/data")
    ap.add_argument("--base_aliases", default="kb/herb_aliases.json")
    ap.add_argument("--out_dir", default="data/gancao_emr")
    ap.add_argument("--min_train_herb_df", type=int, default=6)
    ap.add_argument("--min_train_sym_df", type=int, default=5)
    ap.add_argument("--max_cases", type=int, default=12000, help="Cap total visits for fast deterministic benchmark")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gdir = Path(args.gancao_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_herbs = [
        h.strip()
        for h in (Path(args.base_ptm_dir) / "herbs_contains.txt").read_text(encoding="utf-8-sig").splitlines()
        if h.strip()
    ]
    base_syms = [
        s.strip()
        for s in (Path(args.base_ptm_dir) / "symptom_contains.txt").read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    raw_aliases = json.loads(Path(args.base_aliases).read_text(encoding="utf-8"))
    merged_aliases: dict[str, str] = {}
    for grp in ("synonyms", "processed"):
        for canon_h, surf_list in (raw_aliases.get(grp) or {}).items():
            for sf in surf_list:
                merged_aliases[str(sf).strip()] = str(canon_h).strip()
    merged_aliases.update(HOSPITAL_ALIASES)
    known_canon = set(base_herbs) | set(merged_aliases.values())

    # 1. Group rows across train/valid/test parquets by unique visit key
    visits: dict[str, dict] = {}
    for sp_file in ("train", "valid", "test"):
        p_path = gdir / f"{sp_file}.parquet"
        if not p_path.exists():
            continue
        df = pd.read_parquet(p_path)
        for row in df.to_dict(orient="records"):
            ex = row.get("extra_info") or {}
            v_idx = str(ex.get("index", ""))
            doc_id = str(row.get("data_source", "")).split("_", 1)[0]
            vid = f"{sp_file}_{doc_id}_{v_idx}"
            rec = visits.get(vid)
            if rec is None:
                rec = {
                    "vid": vid,
                    "src_split": sp_file,
                    "text": "",
                    "disease": [],
                    "gold_li": [],
                    "gold_fa": [],
                    "gold_fang": [],
                    "raw_herbs": [],
                    "triples_syms": set(),
                }
                visits[vid] = rec

            ability = str(row.get("ability", ""))
            msgs = row.get("prompt")
            if msgs is not None and not rec["text"]:
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "user":
                        rec["text"] = _extract_raw_patient_emr(m.get("content", ""))
                        break
            gt_str = str((row.get("reward_model") or {}).get("ground_truth", ""))
            ans = _parse_answer_list(gt_str)
            for _, sym_s in THINK_TRIPLE_RE.findall(gt_str):
                sym_clean = sym_s.strip()
                if 2 <= len(sym_clean) <= 8:
                    rec["triples_syms"].add(sym_clean)

            if ability == "disease":
                rec["disease"] = ans
            elif ability == "syndrome":
                rec["gold_li"] = ans
            elif ability == "treatment":
                rec["gold_fa"] = ans
            elif ability == "formula":
                rec["gold_fang"] = ans
            elif ability == "drug":
                rec["raw_herbs"] = ans

    valid_visits = [
        v for v in visits.values()
        if len(clean_text(v["text"])) >= 24 and len(v["raw_herbs"]) >= 3
    ]
    valid_visits.sort(key=lambda v: v["vid"])
    if args.max_cases > 0 and len(valid_visits) > args.max_cases:
        rng_sub = random.Random(args.seed)
        rng_sub.shuffle(valid_visits)
        valid_visits = sorted(valid_visits[: args.max_cases], key=lambda v: v["vid"])

    # 2. Deterministic text_key group partition BEFORE building vocabulary (100% zero val/test vocab leakage!)
    by_tkey: dict[str, list[dict]] = collections.defaultdict(list)
    for v in valid_visits:
        tk = text_key(v["text"])
        v["tkey"] = tk
        by_tkey[tk].append(v)

    all_keys = sorted(by_tkey)
    random.Random(args.seed).shuffle(all_keys)
    n_val_k = int(len(all_keys) * 0.15)
    n_test_k = int(len(all_keys) * 0.15)
    train_tkeys = set(all_keys[n_val_k + n_test_k :])

    # 3. Build canonical herb & symptom vocabularies STRICTLY from train_tkeys ONLY!
    train_herb_df: collections.Counter[str] = collections.Counter()
    train_sym_df: collections.Counter[str] = collections.Counter()
    raw_to_canon_train: dict[str, str] = {}
    for tk in train_tkeys:
        for v in by_tkey[tk]:
            seen_h: set[str] = set()
            for rh in v["raw_herbs"]:
                ch = _canonicalize_herb_token(rh, merged_aliases, known_canon)
                if ch and 1 <= len(ch) <= 6:
                    raw_to_canon_train[rh] = ch
                    seen_h.add(ch)
            for ch in seen_h:
                train_herb_df[ch] += 1
            for sm in v["triples_syms"]:
                train_sym_df[sm] += 1

    final_vocab_set = set(base_herbs) | {h for h, c in train_herb_df.items() if c >= args.min_train_herb_df}
    final_vocab = sorted(final_vocab_set)

    # Augment structured HerbLexicon JSON schema (`synonyms`, `processed`, `combos`, `strip_prefixes`, `strip_suffixes`)
    out_alias_doc = {
        "synonyms": {k: list(vals) for k, vals in (raw_aliases.get("synonyms") or {}).items()},
        "processed": {k: list(vals) for k, vals in (raw_aliases.get("processed") or {}).items()},
        "combos": dict(raw_aliases.get("combos") or {}),
        "strip_prefixes": list(raw_aliases.get("strip_prefixes") or []),
        "strip_suffixes": list(raw_aliases.get("strip_suffixes") or []),
    }
    clean_aliases = {k: tgt for k, tgt in merged_aliases.items() if tgt in final_vocab_set and k != tgt}
    for rh, ch in raw_to_canon_train.items():
        if ch in final_vocab_set and rh != ch:
            clean_aliases[rh] = ch
    for surf_name, canon_target in sorted(clean_aliases.items()):
        lst = out_alias_doc["processed"].setdefault(canon_target, [])
        if surf_name not in lst:
            lst.append(surf_name)

    herbs_txt_path = out_dir / "herbs_contains.txt"
    syms_txt_path = out_dir / "symptom_contains.txt"
    aliases_path = out_dir / "herb_aliases.json"

    herbs_txt_path.write_text("\n".join(final_vocab) + "\n", encoding="utf-8")
    final_syms = sorted(set(base_syms) | {s for s, c in train_sym_df.items() if c >= args.min_train_sym_df})
    syms_txt_path.write_text("\n".join(final_syms) + "\n", encoding="utf-8")
    aliases_path.write_text(json.dumps(out_alias_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lexicon = HerbLexicon.load(herbs_txt_path, aliases_path, merge_processed=True)

    # 4. Write cases.jsonl (ONLY cid, text, herbs) + separate post-eval physician_lffy_annotations.json
    cases_path = out_dir / "cases.jsonl"
    annot_map: dict[str, dict] = {}
    kept = 0
    with cases_path.open("w", encoding="utf-8") as fh:
        for idx, v in enumerate(valid_visits, 1):
            norm_herbs: list[str] = []
            for rh in v["raw_herbs"]:
                c_cand = _canonicalize_herb_token(rh, clean_aliases, final_vocab_set)
                nh, _ = lexicon.normalize_list([rh, c_cand])
                for h in nh:
                    if h not in norm_herbs:
                        norm_herbs.append(h)
            if len(norm_herbs) < 3:
                continue
            cid = f"emr{idx:06d}"
            # Re-verify zero leakage on final cleaned text
            c_txt = clean_text(v["text"])
            for bad in FORBIDDEN_LEAK_SUBSTRINGS:
                assert bad not in c_txt, f"Leakage in {cid}: {bad}"
            fh.write(json.dumps({"cid": cid, "text": v["text"], "herbs": norm_herbs}, ensure_ascii=False) + "\n")
            annot_map[cid] = {
                "src_vid": v["vid"],
                "disease": v["disease"],
                "gold_li": v["gold_li"],
                "gold_fa": v["gold_fa"],
                "gold_fang": v["gold_fang"],
            }
            kept += 1

    annot_path = out_dir / "physician_lffy_annotations.json"
    annot_path.write_text(json.dumps(annot_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Copy read-only Chinese Pharmacopoeia herb_category reference if present locally so kb.categories is populated
    import shutil
    ptm_cat_src = Path("data/raw/PTM/data/herb_category")
    dst_cat_dir = out_dir / "herb_category"
    if ptm_cat_src.is_dir() and not dst_cat_dir.exists():
        shutil.copytree(ptm_cat_src, dst_cat_dir)

    meta = {
        "total_kept_cases": kept,
        "n_unique_text_groups": len(by_tkey),
        "n_canonical_herbs": len(final_vocab),
        "n_symptoms": len(final_syms),
        "n_aliases": len(clean_aliases),
        "has_herb_category_dir": dst_cat_dir.is_dir(),
        "zero_cheat_verified": True,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_gancao_emr] DONE: {json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
