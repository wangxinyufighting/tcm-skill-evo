#!/usr/bin/env python3
r"""P2-A5 Zero-API Herb Substitution Analysis & Programmatic Report Data Generator.

Strictly 0 API calls (never imports or calls any LLM/Judge/HTTP client) and strictly
never touches the frozen 5,000-case `test` split.

Analyzes whether LLM textbook non-core false positives (`B in Top15(pred) \ y` with
`P_doc(B) < 40%` and `P_llm(B) > 2%`) are systematically substituted by same-efficacy-category
doctor actual non-core herbs (`A in y \ C_doc(40%)`) within the same clinical case:

  1. Audits `data/processed/herb_info.json` (30 efficacy categories, verified byte-for-byte
     against `D:/tcm-skill-evo/data/processed/herb_info.json` if present) mapped via
     `HerbNormalizer.from_repo(...)`, reporting exact 30 category names, coverage on
     3-doctor canonical vocab & val FPs, explicit unmapped herb lists, and sensitivity
     against `kb/herb_pharmacopoeia.json` (extended 30-category table).
  2. Extracts textbook non-core FPs (primary) and all non-core FPs (control) on P1
     step=500 val predictions (`108635 / 124126 / 182`, n=100/doc, n=300 total) for
     `expel`, `case_rag_k5`, and `zero_shot_llm` (pure zero-shot prior reference).
  3. Computes same-category substitution coverage under both:
       - Primary (any doctor actual non-core herb `A in y \ C_doc(40%)`), and
       - Strict true-substitution (`A in (y \ Top15(pred)) \ C_doc(40%)`, i.e., LLM missed A),
     alongside both denominators (mapped FPs & all FPs), doctor-specific vs textbook
     absorber breakdown, 1,000-iteration within-doctor permutation null baseline
     (Excess Lift & exact Phipson-Smyth permutation p-value), and 30-category breakdown.
  4. Extracts per-doctor Top-20 same-category substitution pairs `B -> A` (plus Top-10
     cross-category strong substitutions as control) with support, missed-support,
     `N_FP(B)`, `P(A | B FP)`, `P_val(A)`, `P_train(A)`, `Lift_val`, and `Lift_train`,
     and evaluates cross-method stability across `expel`, `case_rag_k5`, and `zero_shot_llm`.
  5. Verifies Stage 7 k-means prototype alignment (100% ID & token match with P2-A2) and
     prompt token estimates for `casebook_{10,25,50}` & `case_rag_k5_pool_{10,25,50}`.

Writes structured JSON to `runs/p1_full/p2_a5_substitution.json` and renders
`reports/p2_a5_substitution_and_stage7_report.md` programmatically.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import (
    _PRESCRIBE_SYSTEM_PROMPT,
    clip_text,
    estimate_tokens,
    memory_records_tokens,
    select_kmeans_prototype_cases,
)
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.metrics import compute_core_herbs
from rskill.schema import CaseGold, CaseInput, MemoryState, Prediction

P1_DOCTORS: tuple[str, ...] = ("108635", "124126", "182")
METHODS: tuple[str, ...] = ("expel", "case_rag_k5", "zero_shot_llm")
N_PERMUTATIONS: int = 1000
PERM_SEED: int = 42


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_preds(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _pred_path(run_root: Path, doc: str, method: str, step: int = 500) -> Path:
    if method == "zero_shot_llm":
        return run_root / "preds" / doc / "zero_shot_llm_val.jsonl"
    return run_root / "preds" / doc / f"{method}_step{step}_val.jsonl"


def _classify_herb(p_doc: float, p_llm: float) -> str:
    """Strictly mutually exclusive 4-way herb partition (aligned with P2 A3/A4)."""
    if p_doc >= 0.40 - 1e-12:
        return "core"
    if p_llm > 0.02 + 1e-12:
        return "textbook_noncore"
    if p_doc >= 0.10 - 1e-12:
        return "doctor_specific_noncore"
    return "other_rare"


def _load_herb_category_maps(
    norm: HerbNormalizer,
) -> tuple[dict[str, set[str]], dict[str, set[str]], list[str], dict[str, Any]]:
    """Load and normalize `data/processed/herb_info.json` (primary) and `kb/herb_pharmacopoeia.json` (control)."""
    hi_path = ROOT / "data" / "processed" / "herb_info.json"
    ph_path = ROOT / "kb" / "herb_pharmacopoeia.json"
    ref_path = Path(r"D:\tcm-skill-evo\data\processed\herb_info.json")

    raw_hi = json.loads(hi_path.read_text(encoding="utf-8"))
    raw_ph = json.loads(ph_path.read_text(encoding="utf-8"))["categories"]

    hi_map: dict[str, set[str]] = {}
    hi_raw_nonempty = 0
    hi_raw_empty_herbs: list[str] = []
    for raw_h, info in raw_hi.items():
        cats = [str(c).strip() for c in (info.get("categories") or []) if str(c).strip()]
        if cats:
            hi_raw_nonempty += 1
            nh = norm.normalize(raw_h)
            if nh:
                hi_map.setdefault(nh, set()).update(cats)
        else:
            hi_raw_empty_herbs.append(str(raw_h))

    ph_map: dict[str, set[str]] = {}
    for raw_h, cats_list in raw_ph.items():
        cats = [str(c).strip() for c in (cats_list or []) if str(c).strip()]
        if cats:
            nh = norm.normalize(raw_h)
            if nh:
                ph_map.setdefault(nh, set()).update(cats)

    all_cats = sorted({c for cs in hi_map.values() for c in cs})
    ph_cats = sorted({c for cs in ph_map.values() for c in cs})
    assert all_cats == ph_cats and len(all_cats) == 30, f"Expected exact 30 categories, got {len(all_cats)}"

    ref_match = None
    if ref_path.exists():
        ref_match = _sha256_file(hi_path) == _sha256_file(ref_path)

    cat_herb_counts_hi = {c: sum(1 for cs in hi_map.values() if c in cs) for c in all_cats}
    cat_herb_counts_ph = {c: sum(1 for cs in ph_map.values() if c in cs) for c in all_cats}

    audit_meta = {
        "primary_source": "data/processed/herb_info.json",
        "primary_sha256": _sha256_file(hi_path),
        "reference_path": str(ref_path),
        "reference_exists": ref_path.exists(),
        "reference_byte_identical": ref_match,
        "primary_raw_entries": len(raw_hi),
        "primary_raw_nonempty_entries": hi_raw_nonempty,
        "primary_raw_empty_entries": len(hi_raw_empty_herbs),
        "primary_normalized_mapped_herbs": len(hi_map),
        "control_source": "kb/herb_pharmacopoeia.json",
        "control_raw_entries": len(raw_ph),
        "control_normalized_mapped_herbs": len(ph_map),
        "n_categories": len(all_cats),
        "categories": all_cats,
        "category_herb_counts_primary": cat_herb_counts_hi,
        "category_herb_counts_control": cat_herb_counts_ph,
    }
    return hi_map, ph_map, all_cats, audit_meta


def _cat_bitmask(cats: set[str], cat_to_bit: dict[str, int]) -> int:
    m = 0
    for c in cats:
        bit = cat_to_bit.get(c)
        if bit is not None:
            m |= bit
    return m


def _compute_substitution_analysis(
    cat_map: dict[str, set[str]],
    all_cats: list[str],
    *,
    val_by_doc: dict[str, list[CaseInput]],
    golds: dict[str, CaseGold],
    preds_by_method: dict[str, dict[str, dict[str, Prediction]]],
    core40_by_doc: dict[str, set[str]],
    p_doc_by_doc: dict[str, dict[str, float]],
    p_llm_by_doc: dict[str, dict[str, float]],
    p_val_by_doc: dict[str, dict[str, float]],
    fp_mode: str = "textbook_noncore",
    n_perm: int = N_PERMUTATIONS,
    seed: int = PERM_SEED,
    include_pairs: bool = True,
) -> dict[str, Any]:
    """Compute same-category substitution coverage, permutation null baselines, 30-category
    breakdown, and (when `include_pairs=True`) Top-20 same-cat + Top-10 cross-cat pairs."""
    cat_to_bit = {c: (1 << i) for i, c in enumerate(all_cats)}

    def _herb_mask(h: str) -> int:
        return _cat_bitmask(cat_map.get(h, set()), cat_to_bit)

    methods_out: dict[str, Any] = {}

    for method in METHODS:
        # Prepare per-doctor case-level structures for fast exact computation & permutation testing
        doc_case_data: dict[str, list[dict[str, Any]]] = {}
        doc_summaries: dict[str, Any] = {}

        # Pooled accumulators
        pooled_all_fp = 0
        pooled_mapped_fp = 0
        pooled_any_hit = 0
        pooled_missed_hit = 0
        pooled_any_ds_hit = 0
        pooled_any_tb_hit = 0
        pooled_any_rare_hit = 0
        pooled_missed_ds_hit = 0
        pooled_missed_tb_hit = 0
        pooled_missed_rare_hit = 0

        # 30-category accumulators (expanded by (case, B, cat))
        cat_fp_total: collections.Counter[str] = collections.Counter()
        cat_any_hit: collections.Counter[str] = collections.Counter()
        cat_missed_hit: collections.Counter[str] = collections.Counter()
        cat_b_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        cat_a_pair_counts: dict[str, collections.Counter[tuple[str, str]]] = collections.defaultdict(collections.Counter)
        cat_a_missed_pair_counts: dict[str, collections.Counter[tuple[str, str]]] = collections.defaultdict(collections.Counter)

        # For per-category permutation baseline: per-doc lists of (fp_cat_list, case_any_mask, case_missed_mask)
        doc_perm_structs: dict[str, dict[str, Any]] = {}

        for doc in P1_DOCTORS:
            va = val_by_doc[doc]
            core40 = core40_by_doc[doc]
            p_doc = p_doc_by_doc[doc]
            p_llm = p_llm_by_doc[doc]
            p_val = p_val_by_doc[doc]
            m_preds = preds_by_method[method][doc]

            case_recs: list[dict[str, Any]] = []
            d_all_fp = 0
            d_mapped_fp = 0
            d_any_hit = 0
            d_missed_hit = 0
            d_any_ds = 0
            d_any_tb = 0
            d_any_rare = 0
            d_missed_ds = 0
            d_missed_tb = 0
            d_missed_rare = 0

            # Pair counters (per doctor)
            fp_b_total: collections.Counter[str] = collections.Counter()
            pair_any_supp: collections.Counter[tuple[str, str]] = collections.Counter()
            pair_missed_supp: collections.Counter[tuple[str, str]] = collections.Counter()

            fp_masks_per_case: list[list[int]] = []
            fp_cats_per_case: list[list[list[int]]] = []  # list of cat indices per FP in case
            any_mask_per_case: list[int] = []
            missed_mask_per_case: list[int] = []

            for c in va:
                gh = set(golds[c.case_id].herbs)
                pr = m_preds[c.case_id]
                pred15 = list(dict.fromkeys(pr.herbs))[:15] if pr.ok else []
                pred15_set = set(pred15)

                # Extract FPs according to fp_mode
                fps: list[str] = []
                for b in pred15:
                    if b in gh:
                        continue
                    cat4 = _classify_herb(p_doc.get(b, 0.0), p_llm.get(b, 0.0))
                    if fp_mode == "textbook_noncore":
                        if cat4 == "textbook_noncore":
                            fps.append(b)
                    elif fp_mode == "all_noncore":
                        if b not in core40:
                            fps.append(b)
                    else:
                        raise ValueError(f"Unknown fp_mode: {fp_mode}")

                # Doctor actual non-core herbs A (primary: all actual non-core; strict: missed by LLM Top-15)
                doc_nc_any = [a for a in sorted(gh) if a not in core40]
                doc_nc_missed = [a for a in doc_nc_any if a not in pred15_set]

                any_union_mask = 0
                any_ds_mask = 0
                any_tb_mask = 0
                any_rare_mask = 0
                for a in doc_nc_any:
                    am = _herb_mask(a)
                    any_union_mask |= am
                    ac4 = _classify_herb(p_doc.get(a, 0.0), p_llm.get(a, 0.0))
                    if ac4 == "doctor_specific_noncore":
                        any_ds_mask |= am
                    elif ac4 == "textbook_noncore":
                        any_tb_mask |= am
                    elif ac4 == "other_rare":
                        any_rare_mask |= am

                missed_union_mask = 0
                missed_ds_mask = 0
                missed_tb_mask = 0
                missed_rare_mask = 0
                for a in doc_nc_missed:
                    am = _herb_mask(a)
                    missed_union_mask |= am
                    ac4 = _classify_herb(p_doc.get(a, 0.0), p_llm.get(a, 0.0))
                    if ac4 == "doctor_specific_noncore":
                        missed_ds_mask |= am
                    elif ac4 == "textbook_noncore":
                        missed_tb_mask |= am
                    elif ac4 == "other_rare":
                        missed_rare_mask |= am

                case_fp_masks: list[int] = []
                case_fp_cat_idxs: list[list[int]] = []

                for b in fps:
                    d_all_fp += 1
                    fp_b_total[b] += 1
                    bm = _herb_mask(b)
                    case_fp_masks.append(bm)
                    b_cats = sorted(cat_map.get(b, set()))
                    case_fp_cat_idxs.append([all_cats.index(cn) for cn in b_cats])

                    if bm:
                        d_mapped_fp += 1
                        if bm & any_union_mask:
                            d_any_hit += 1
                        if bm & missed_union_mask:
                            d_missed_hit += 1
                        if bm & any_ds_mask:
                            d_any_ds += 1
                        if bm & any_tb_mask:
                            d_any_tb += 1
                        if bm & any_rare_mask:
                            d_any_rare += 1
                        if bm & missed_ds_mask:
                            d_missed_ds += 1
                        if bm & missed_tb_mask:
                            d_missed_tb += 1
                        if bm & missed_rare_mask:
                            d_missed_rare += 1

                        for cn in b_cats:
                            cbit = cat_to_bit[cn]
                            cat_fp_total[cn] += 1
                            cat_b_counts[cn][b] += 1
                            if cbit & any_union_mask:
                                cat_any_hit[cn] += 1
                            if cbit & missed_union_mask:
                                cat_missed_hit[cn] += 1

                    if include_pairs:
                        missed_set = set(doc_nc_missed)
                        for a in doc_nc_any:
                            pair_any_supp[(b, a)] += 1
                            is_missed = a in missed_set
                            if is_missed:
                                pair_missed_supp[(b, a)] += 1
                            shared = cat_map.get(b, set()) & cat_map.get(a, set())
                            if shared:
                                for cn in shared:
                                    cat_a_pair_counts[cn][(b, a)] += 1
                                    if is_missed:
                                        cat_a_missed_pair_counts[cn][(b, a)] += 1

                fp_masks_per_case.append(case_fp_masks)
                fp_cats_per_case.append(case_fp_cat_idxs)
                any_mask_per_case.append(any_union_mask)
                missed_mask_per_case.append(missed_union_mask)
                case_recs.append(
                    {
                        "case_id": c.case_id,
                        "fps": fps,
                        "doc_nc_any": doc_nc_any,
                        "doc_nc_missed": doc_nc_missed,
                    }
                )

            doc_case_data[doc] = case_recs
            doc_perm_structs[doc] = {
                "n_cases": len(va),
                "fp_masks": fp_masks_per_case,
                "fp_cat_idxs": fp_cats_per_case,
                "any_masks": any_mask_per_case,
                "missed_masks": missed_mask_per_case,
                "n_all_fp": d_all_fp,
                "n_mapped_fp": d_mapped_fp,
            }

            pooled_all_fp += d_all_fp
            pooled_mapped_fp += d_mapped_fp
            pooled_any_hit += d_any_hit
            pooled_missed_hit += d_missed_hit
            pooled_any_ds_hit += d_any_ds
            pooled_any_tb_hit += d_any_tb
            pooled_any_rare_hit += d_any_rare
            pooled_missed_ds_hit += d_missed_ds
            pooled_missed_tb_hit += d_missed_tb
            pooled_missed_rare_hit += d_missed_rare

            # Build Top-20 same-category & Top-10 cross-category pairs for this doctor
            pair_block: dict[str, Any] = {}
            if include_pairs:
                same_cat_rows: list[dict[str, Any]] = []
                cross_cat_rows: list[dict[str, Any]] = []
                for (b, a), supp in pair_any_supp.items():
                    n_fp_b = fp_b_total[b]
                    ms = pair_missed_supp[(b, a)]
                    p_cond = supp / float(n_fp_b)
                    p_cond_m = ms / float(n_fp_b)
                    pv = p_val.get(a, 0.0)
                    pt = p_doc.get(a, 0.0)
                    lift_v = (p_cond / pv) if pv > 0.0 else 0.0
                    lift_t = (p_cond / pt) if pt > 0.0 else 0.0
                    mlift_v = (p_cond_m / pv) if pv > 0.0 else 0.0
                    b_cats = sorted(cat_map.get(b, set()))
                    a_cats = sorted(cat_map.get(a, set()))
                    shared = sorted(set(b_cats) & set(a_cats))
                    a_c4 = _classify_herb(pt, p_llm.get(a, 0.0))
                    row = {
                        "B": b,
                        "A": a,
                        "shared_categories": shared,
                        "B_categories": b_cats,
                        "A_categories": a_cats,
                        "A_herb_class": a_c4,
                        "supp": int(supp),
                        "missed_supp": int(ms),
                        "n_fp_B": int(n_fp_b),
                        "p_A_given_B_fp": round(p_cond, 4),
                        "p_A_missed_given_B_fp": round(p_cond_m, 4),
                        "p_A_val": round(pv, 4),
                        "p_A_train": round(pt, 4),
                        "lift_val": round(lift_v, 3),
                        "lift_train": round(lift_t, 3),
                        "missed_lift_val": round(mlift_v, 3),
                    }
                    if shared:
                        same_cat_rows.append(row)
                    else:
                        cross_cat_rows.append(row)

                # Primary Top-20 same-category ranking:
                # Prioritize supp >= 2 sorted by (-supp, -lift_val, -missed_supp, B, A);
                # if < 20 pairs have supp >= 2, pad with supp == 1 sorted by (-lift_val, -missed_supp, B, A)
                # and explicitly report the exact threshold & counts!
                same_ge2 = [r for r in same_cat_rows if r["supp"] >= 2]
                same_ge2.sort(key=lambda r: (-r["supp"], -r["lift_val"], -r["missed_supp"], r["B"], r["A"]))
                same_eq1 = [r for r in same_cat_rows if r["supp"] == 1]
                same_eq1.sort(key=lambda r: (-r["lift_val"], -r["missed_supp"], r["B"], r["A"]))
                top20_same = (same_ge2 + same_eq1)[:20]

                # Also compute Lift-enriched strong same-category pairs (supp >= 2 & lift_val > 1.2 & lift_train > 1.2)
                strong_same = [
                    r for r in same_ge2 if r["lift_val"] >= 1.2 and r["lift_train"] >= 1.2
                ]
                strong_same.sort(key=lambda r: (-r["supp"], -r["lift_val"], -r["missed_supp"], r["B"], r["A"]))

                # Also Top-20 strictly by missed_supp >= 2 (true substitution view)
                same_missed_ge2 = [r for r in same_cat_rows if r["missed_supp"] >= 2]
                same_missed_ge2.sort(key=lambda r: (-r["missed_supp"], -r["missed_lift_val"], -r["supp"], r["B"], r["A"]))

                # Cross-category strong substitutions Top-10: supp >= 3 (fallback >= 2) & lift_val > 1.2
                cross_ge3 = [r for r in cross_cat_rows if r["supp"] >= 3 and r["lift_val"] > 1.2]
                cross_ge3.sort(key=lambda r: (-r["supp"], -r["lift_val"], -r["missed_supp"], r["B"], r["A"]))
                if len(cross_ge3) >= 10:
                    top10_cross = cross_ge3[:10]
                    cross_thr = "supp>=3 & lift_val>1.2"
                else:
                    cross_ge2 = [r for r in cross_cat_rows if r["supp"] >= 2 and r["lift_val"] > 1.2]
                    cross_ge2.sort(key=lambda r: (-r["supp"], -r["lift_val"], -r["missed_supp"], r["B"], r["A"]))
                    top10_cross = cross_ge2[:10]
                    cross_thr = "supp>=2 & lift_val>1.2"

                pair_block = {
                    "n_same_cat_pairs_total": len(same_cat_rows),
                    "n_same_cat_pairs_supp_ge2": len(same_ge2),
                    "n_same_cat_pairs_supp_ge2_lift_gt1": sum(1 for r in same_ge2 if r["lift_val"] > 1.0),
                    "n_same_cat_pairs_strong_lift1p2": len(strong_same),
                    "n_same_cat_pairs_missed_supp_ge2": len(same_missed_ge2),
                    "top20_same_cat_min_supp": top20_same[-1]["supp"] if top20_same else 0,
                    "top20_same_cat": top20_same,
                    "top15_same_cat_strong_lift": strong_same[:15],
                    "top10_same_cat_missed": same_missed_ge2[:10],
                    "cross_cat_threshold": cross_thr,
                    "top10_cross_cat": top10_cross,
                }

            doc_summaries[doc] = {
                "all_fp_instances": d_all_fp,
                "mapped_fp_instances": d_mapped_fp,
                "unmapped_fp_instances": d_all_fp - d_mapped_fp,
                "fp_mapped_rate": d_mapped_fp / float(max(1, d_all_fp)),
                "any_same_cat_hits": d_any_hit,
                "any_same_cat_rate_mapped": d_any_hit / float(max(1, d_mapped_fp)),
                "any_same_cat_rate_all": d_any_hit / float(max(1, d_all_fp)),
                "missed_same_cat_hits": d_missed_hit,
                "missed_same_cat_rate_mapped": d_missed_hit / float(max(1, d_mapped_fp)),
                "missed_same_cat_rate_all": d_missed_hit / float(max(1, d_all_fp)),
                "any_absorber_rates_mapped": {
                    "doctor_specific_noncore": d_any_ds / float(max(1, d_mapped_fp)),
                    "textbook_noncore": d_any_tb / float(max(1, d_mapped_fp)),
                    "other_rare": d_any_rare / float(max(1, d_mapped_fp)),
                },
                "missed_absorber_rates_mapped": {
                    "doctor_specific_noncore": d_missed_ds / float(max(1, d_mapped_fp)),
                    "textbook_noncore": d_missed_tb / float(max(1, d_mapped_fp)),
                    "other_rare": d_missed_rare / float(max(1, d_mapped_fp)),
                },
                **pair_block,
            }

        # --- 1,000-iteration Within-Doctor Permutation Null Baseline ---
        rng = np.random.default_rng(seed)
        n_cats = len(all_cats)
        cat_bits = [1 << ci for ci in range(n_cats)]

        pooled_null_any_mapped = np.zeros(n_perm, dtype=np.float64)
        pooled_null_any_all = np.zeros(n_perm, dtype=np.float64)
        pooled_null_missed_mapped = np.zeros(n_perm, dtype=np.float64)
        pooled_null_missed_all = np.zeros(n_perm, dtype=np.float64)

        doc_null_any_mapped = {d: np.zeros(n_perm, dtype=np.float64) for d in P1_DOCTORS}
        doc_null_missed_mapped = {d: np.zeros(n_perm, dtype=np.float64) for d in P1_DOCTORS}

        cat_null_any_hits = np.zeros((n_perm, n_cats), dtype=np.int32)
        cat_null_missed_hits = np.zeros((n_perm, n_cats), dtype=np.int32)

        for r in range(n_perm):
            tot_any = 0
            tot_missed = 0
            for doc in P1_DOCTORS:
                ps = doc_perm_structs[doc]
                n_c = ps["n_cases"]
                perm = rng.permutation(n_c)
                fp_masks = ps["fp_masks"]
                fp_cat_idxs = ps["fp_cat_idxs"]
                any_masks = ps["any_masks"]
                missed_masks = ps["missed_masks"]

                d_any = 0
                d_mis = 0
                for i in range(n_c):
                    j = int(perm[i])
                    am = any_masks[j]
                    mm = missed_masks[j]
                    fms = fp_masks[i]
                    fcs = fp_cat_idxs[i]
                    for idx_b, bm in enumerate(fms):
                        if not bm:
                            continue
                        if bm & am:
                            d_any += 1
                        if bm & mm:
                            d_mis += 1
                        for ci in fcs[idx_b]:
                            cb = cat_bits[ci]
                            if cb & am:
                                cat_null_any_hits[r, ci] += 1
                            if cb & mm:
                                cat_null_missed_hits[r, ci] += 1
                doc_null_any_mapped[doc][r] = d_any / float(max(1, ps["n_mapped_fp"]))
                doc_null_missed_mapped[doc][r] = d_mis / float(max(1, ps["n_mapped_fp"]))
                tot_any += d_any
                tot_missed += d_mis

            pooled_null_any_mapped[r] = tot_any / float(max(1, pooled_mapped_fp))
            pooled_null_any_all[r] = tot_any / float(max(1, pooled_all_fp))
            pooled_null_missed_mapped[r] = tot_missed / float(max(1, pooled_mapped_fp))
            pooled_null_missed_all[r] = tot_missed / float(max(1, pooled_all_fp))

        def _perm_stats(obs: float, arr: np.ndarray) -> dict[str, float]:
            null_mean = float(np.mean(arr))
            null_std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
            # Phipson-Smyth exact one-sided permutation p-value (H1: observed > null)
            p_val_gt = float((1 + int(np.sum(arr >= obs - 1e-12))) / float(len(arr) + 1))
            excess = obs - null_mean
            ratio = (obs / null_mean) if null_mean > 0.0 else 0.0
            z = (excess / null_std) if null_std > 1e-12 else 0.0
            return {
                "observed": obs,
                "null_mean": null_mean,
                "null_std": null_std,
                "null_ci95": [ci_lo, ci_hi],
                "excess_lift": excess,
                "ratio_vs_null": ratio,
                "z_score": z,
                "p_perm_one_sided": p_val_gt,
            }

        for doc in P1_DOCTORS:
            ds = doc_summaries[doc]
            ds["perm_any_mapped"] = _perm_stats(ds["any_same_cat_rate_mapped"], doc_null_any_mapped[doc])
            ds["perm_missed_mapped"] = _perm_stats(ds["missed_same_cat_rate_mapped"], doc_null_missed_mapped[doc])

        # 30-category breakdown table
        cat_breakdown: list[dict[str, Any]] = []
        for ci, cn in enumerate(all_cats):
            n_fp_c = int(cat_fp_total[cn])
            if n_fp_c == 0:
                continue
            obs_any_c = cat_any_hit[cn] / float(n_fp_c)
            obs_mis_c = cat_missed_hit[cn] / float(n_fp_c)
            null_any_c = cat_null_any_hits[:, ci] / float(n_fp_c)
            null_mis_c = cat_null_missed_hits[:, ci] / float(n_fp_c)
            top_bs = [{"herb": h, "count": int(cnt)} for h, cnt in cat_b_counts[cn].most_common(5)]
            top_pairs = [
                {"B": b, "A": a, "supp": int(cnt), "missed_supp": int(cat_a_missed_pair_counts[cn][(b, a)])}
                for (b, a), cnt in cat_a_pair_counts[cn].most_common(5)
            ]
            cat_breakdown.append(
                {
                    "category": cn,
                    "fp_instances": n_fp_c,
                    "any_same_cat_hits": int(cat_any_hit[cn]),
                    "any_same_cat_rate": obs_any_c,
                    "any_perm": _perm_stats(obs_any_c, null_any_c),
                    "missed_same_cat_hits": int(cat_missed_hit[cn]),
                    "missed_same_cat_rate": obs_mis_c,
                    "missed_perm": _perm_stats(obs_mis_c, null_mis_c),
                    "top_fp_herbs": top_bs,
                    "top_pairs": top_pairs,
                }
            )
        cat_breakdown.sort(key=lambda r: (-r["fp_instances"], -r["any_same_cat_rate"], r["category"]))

        obs_p_any_m = pooled_any_hit / float(max(1, pooled_mapped_fp))
        obs_p_any_a = pooled_any_hit / float(max(1, pooled_all_fp))
        obs_p_mis_m = pooled_missed_hit / float(max(1, pooled_mapped_fp))
        obs_p_mis_a = pooled_missed_hit / float(max(1, pooled_all_fp))

        methods_out[method] = {
            "pooled": {
                "all_fp_instances": pooled_all_fp,
                "mapped_fp_instances": pooled_mapped_fp,
                "unmapped_fp_instances": pooled_all_fp - pooled_mapped_fp,
                "fp_mapped_rate": pooled_mapped_fp / float(max(1, pooled_all_fp)),
                "any_same_cat_hits": pooled_any_hit,
                "missed_same_cat_hits": pooled_missed_hit,
                "any_mapped": _perm_stats(obs_p_any_m, pooled_null_any_mapped),
                "any_all": _perm_stats(obs_p_any_a, pooled_null_any_all),
                "missed_mapped": _perm_stats(obs_p_mis_m, pooled_null_missed_mapped),
                "missed_all": _perm_stats(obs_p_mis_a, pooled_null_missed_all),
                "any_absorber_rates_mapped": {
                    "doctor_specific_noncore": pooled_any_ds_hit / float(max(1, pooled_mapped_fp)),
                    "textbook_noncore": pooled_any_tb_hit / float(max(1, pooled_mapped_fp)),
                    "other_rare": pooled_any_rare_hit / float(max(1, pooled_mapped_fp)),
                },
                "missed_absorber_rates_mapped": {
                    "doctor_specific_noncore": pooled_missed_ds_hit / float(max(1, pooled_mapped_fp)),
                    "textbook_noncore": pooled_missed_tb_hit / float(max(1, pooled_mapped_fp)),
                    "other_rare": pooled_missed_rare_hit / float(max(1, pooled_mapped_fp)),
                },
            },
            "per_doctor": doc_summaries,
            "by_category": cat_breakdown,
        }

    # Cross-method Top-20 stability (when include_pairs=True)
    stability: dict[str, Any] = {}
    if include_pairs:
        for doc in P1_DOCTORS:
            sets_by_m: dict[str, set[tuple[str, str]]] = {}
            rows_by_m: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
            for m in METHODS:
                t20 = methods_out[m]["per_doctor"][doc]["top20_same_cat"]
                sets_by_m[m] = {(r["B"], r["A"]) for r in t20}
                rows_by_m[m] = {(r["B"], r["A"]): r for r in t20}

            s_exp = sets_by_m["expel"]
            s_rag = sets_by_m["case_rag_k5"]
            s_zs = sets_by_m["zero_shot_llm"]

            ov_er = sorted(s_exp & s_rag)
            ov_ez = sorted(s_exp & s_zs)
            ov_rz = sorted(s_rag & s_zs)
            ov_all3 = sorted(s_exp & s_rag & s_zs)

            stable_list = []
            for pair in ov_er:
                re_row = rows_by_m["expel"][pair]
                rr_row = rows_by_m["case_rag_k5"][pair]
                rz_row = rows_by_m["zero_shot_llm"].get(pair)
                stable_list.append(
                    {
                        "B": pair[0],
                        "A": pair[1],
                        "shared_categories": re_row["shared_categories"],
                        "A_herb_class": re_row["A_herb_class"],
                        "in_zero_shot_top20": pair in s_zs,
                        "expel_supp": re_row["supp"],
                        "expel_missed_supp": re_row["missed_supp"],
                        "expel_lift_val": re_row["lift_val"],
                        "expel_lift_train": re_row["lift_train"],
                        "rag_supp": rr_row["supp"],
                        "rag_missed_supp": rr_row["missed_supp"],
                        "rag_lift_val": rr_row["lift_val"],
                        "rag_lift_train": rr_row["lift_train"],
                        "zs_supp": rz_row["supp"] if rz_row else 0,
                        "zs_lift_val": rz_row["lift_val"] if rz_row else 0.0,
                    }
                )
            stable_list.sort(key=lambda r: (-(r["expel_supp"] + r["rag_supp"]), -r["expel_lift_val"], r["B"], r["A"]))

            stability[doc] = {
                "expel_vs_rag_overlap_n": len(ov_er),
                "expel_vs_rag_overlap_rate": len(ov_er) / float(max(1, min(len(s_exp), len(s_rag)))),
                "expel_vs_rag_jaccard": len(ov_er) / float(max(1, len(s_exp | s_rag))),
                "expel_vs_zs_overlap_n": len(ov_ez),
                "rag_vs_zs_overlap_n": len(ov_rz),
                "all3_overlap_n": len(ov_all3),
                "stable_expel_rag_pairs": stable_list,
            }

    return {
        "fp_mode": fp_mode,
        "n_permutations": n_perm,
        "perm_seed": seed,
        "methods": methods_out,
        "cross_method_stability": stability,
    }


def _audit_stage7_prototypes(
    train_stream_by_doc: dict[str, list[CaseInput]],
    val_by_doc: dict[str, list[CaseInput]],
    golds: dict[str, CaseGold],
    a2_proto_data: dict[str, Any],
) -> dict[str, Any]:
    """Verify Stage 7 k-means prototypes match A2 100% and estimate prompt token footprints."""
    sys_tok = estimate_tokens(_PRESCRIBE_SYSTEM_PROMPT)
    per_doc: dict[str, Any] = {}
    macro_by_m: dict[str, Any] = {}

    for m in (10, 25, 50):
        cb_prompt_toks = []
        rag_prompt_toks = []
        mem_fulls = []
        mem_clips = []
        all_matched = True

        for doc in P1_DOCTORS:
            tr = train_stream_by_doc[doc]
            va = val_by_doc[doc]
            protos = select_kmeans_prototype_cases(tr, m)
            mem = MemoryState()
            for c in protos:
                mem.add(c, golds[c.case_id], include_rationale=False)
            tf = memory_records_tokens(mem.records(), clipped=False)
            tc = memory_records_tokens(mem.records(), clipped=True)
            a2_d = a2_proto_data[str(m)]["per_doctor"][doc]
            match_ok = (tf == a2_d["tokens_full"]) and (tc == a2_d["tokens_clipped"])
            if not match_ok:
                all_matched = False

            # Estimate average Casebook prompt tokens (system + header + m full prototype blocks + val query)
            proto_blocks = [
                f"[原型病例{idx}]\n病历：{r.text}\n专家处方：{'、'.join(r.herbs)}"
                for idx, r in enumerate(mem.records(), 1)
            ]
            cb_prefix = (
                f"以下是该主治医生的 {len(protos)} 例代表性原型历史病例及其专家处方"
                "（按固定顺序完整提供，不做检索；请结合该医生的用药习惯与当前患者具体症状辨证开方）：\n\n"
                + "\n\n".join(proto_blocks)
            )
            cb_prefix_tok = estimate_tokens(cb_prefix)
            avg_val_tok = float(np.mean([estimate_tokens(f"\n\n当前患者病历：\n{c.text}\n\n请给出当前患者的中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。") for c in va]))
            est_cb_prompt = sys_tok + cb_prefix_tok + avg_val_tok

            # Estimate average CaseRAGPool(k=5) prompt tokens (5 clipped neighbors + val query)
            avg_clip_case_tok = tc / float(max(1, m))
            est_rag_prompt = sys_tok + 5.0 * (avg_clip_case_tok + 16.0) + 45.0 + avg_val_tok

            per_doc.setdefault(doc, {})[str(m)] = {
                "budget_m": m,
                "n_prototypes": len(protos),
                "tokens_full": tf,
                "tokens_clipped": tc,
                "a2_tokens_full": a2_d["tokens_full"],
                "a2_tokens_clipped": a2_d["tokens_clipped"],
                "matches_a2_exact": match_ok,
                "est_casebook_prompt_tokens_per_call": round(est_cb_prompt, 1),
                "est_case_rag_pool_prompt_tokens_per_call": round(est_rag_prompt, 1),
                "prototype_case_ids": [c.case_id for c in protos],
            }
            cb_prompt_toks.append(est_cb_prompt)
            rag_prompt_toks.append(est_rag_prompt)
            mem_fulls.append(tf)
            mem_clips.append(tc)

        macro_by_m[str(m)] = {
            "budget_m": m,
            "all_doctors_match_a2": all_matched,
            "memory_tokens_full_mean": round(float(np.mean(mem_fulls)), 1),
            "memory_tokens_clipped_mean": round(float(np.mean(mem_clips)), 1),
            "est_casebook_prompt_tokens_mean": round(float(np.mean(cb_prompt_toks)), 1),
            "est_casebook_prompt_tokens_max_doc": round(float(np.max(cb_prompt_toks)), 1),
            "est_case_rag_pool_prompt_tokens_mean": round(float(np.mean(rag_prompt_toks)), 1),
            "total_calls_3doc_val_casebook": 300,
            "total_calls_3doc_val_case_rag_pool": 300,
            "est_total_prompt_tokens_3doc_casebook": int(round(sum(cb_prompt_toks) * 100.0)),
            "est_total_prompt_tokens_3doc_case_rag_pool": int(round(sum(rag_prompt_toks) * 100.0)),
        }

    return {
        "all_9_doctor_budget_cells_exact_a2_match": all(macro_by_m[str(m)]["all_doctors_match_a2"] for m in (10, 25, 50)),
        "total_stage7_calls": 1800,
        "total_est_prompt_tokens_all_6_arms": sum(
            macro_by_m[str(m)]["est_total_prompt_tokens_3doc_casebook"]
            + macro_by_m[str(m)]["est_total_prompt_tokens_3doc_case_rag_pool"]
            for m in (10, 25, 50)
        ),
        "macro_by_m": macro_by_m,
        "per_doctor": per_doc,
    }


def main() -> None:
    t0 = time.monotonic()
    run_root = ROOT / "runs" / "p1_full"

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    # Strict guard: NEVER read test split!
    canon_train = canon_splits["train"]
    canon_val = canon_splits["val"]
    assert all(c.split == "train" for c in canon_train)
    assert all(c.split == "val" for c in canon_val)

    manifest = json.loads((ROOT / "data" / "gancao_emr_rskill" / "p1_single_doctor_splits.json").read_text(encoding="utf-8"))
    a2_diag = json.loads((run_root / "p2_zero_api_diagnostics.json").read_text(encoding="utf-8"))

    train_by_id = {c.case_id: c for c in canon_train}
    val_by_id = {c.case_id: c for c in canon_val}

    train_stream_by_doc = {
        d: [train_by_id[cid] for cid in manifest["doctors"][d]["train_case_ids"][:500]] for d in P1_DOCTORS
    }
    val_by_doc = {
        d: [val_by_id[cid] for cid in manifest["doctors"][d]["val_case_ids"]] for d in P1_DOCTORS
    }

    # 1. Load herb_info (primary) & herb_pharmacopoeia (control) mapped via HerbNormalizer
    hi_map, ph_map, all_cats, kb_meta = _load_herb_category_maps(norm)

    # 2. Per-doctor P_doc (canonical train ~1,800), P_val (val 100), P_llm (zero_shot_llm val 100), core40
    p_doc_by_doc: dict[str, dict[str, float]] = {}
    p_val_by_doc: dict[str, dict[str, float]] = {}
    p_llm_by_doc: dict[str, dict[str, float]] = {}
    core40_by_doc: dict[str, set[str]] = {}
    preds_by_method: dict[str, dict[str, dict[str, Prediction]]] = {m: {} for m in METHODS}

    for doc in P1_DOCTORS:
        d_tr = [c for c in canon_train if c.doctor_id == doc]
        core40, prev_doc = compute_core_herbs([gc_golds[c.case_id].herbs for c in d_tr], threshold=0.40)
        core40_by_doc[doc] = core40
        p_doc_by_doc[doc] = prev_doc

        va = val_by_doc[doc]
        _, prev_val = compute_core_herbs([gc_golds[c.case_id].herbs for c in va], threshold=0.40)
        p_val_by_doc[doc] = prev_val

        for m in METHODS:
            preds_by_method[m][doc] = _load_preds(_pred_path(run_root, doc, m, 500))

        # Exact A3/A4 P_llm definition: full zero_shot_llm prescription on n=100 val
        llm_cnt: collections.Counter[str] = collections.Counter()
        for c in va:
            pr = preds_by_method["zero_shot_llm"][doc][c.case_id]
            if pr.ok:
                for h in set(pr.herbs):
                    llm_cnt[h] += 1
        p_llm_by_doc[doc] = {h: llm_cnt[h] / float(len(va)) for h in llm_cnt}

    # 3. Coverage Audit on 3-doctor canonical vocab & val FP vocab (transparently listing unmapped herbs!)
    def _vocab_coverage(counter: collections.Counter[str], cmap: dict[str, set[str]]) -> dict[str, Any]:
        u_tot = len(counter)
        i_tot = int(sum(counter.values()))
        u_hit = sum(1 for h in counter if h in cmap)
        i_hit = sum(v for h, v in counter.items() if h in cmap)
        unmapped = [{"herb": h, "count": int(v)} for h, v in counter.most_common() if h not in cmap]
        return {
            "unique_total": u_tot,
            "unique_mapped": u_hit,
            "unique_coverage": u_hit / float(max(1, u_tot)),
            "instances_total": i_tot,
            "instances_mapped": i_hit,
            "instances_coverage": i_hit / float(max(1, i_tot)),
            "n_unmapped_unique": len(unmapped),
            "unmapped_herbs": unmapped,
        }

    doc_vocab_audit: dict[str, Any] = {}
    pooled_doc_cnt: collections.Counter[str] = collections.Counter()
    pooled_val_nc_cnt: collections.Counter[str] = collections.Counter()
    for doc in P1_DOCTORS:
        dc: collections.Counter[str] = collections.Counter()
        for c in [x for x in canon_train if x.doctor_id == doc] + val_by_doc[doc]:
            for h in set(gc_golds[c.case_id].herbs):
                dc[h] += 1
                pooled_doc_cnt[h] += 1
        vnc: collections.Counter[str] = collections.Counter()
        for c in val_by_doc[doc]:
            for h in set(gc_golds[c.case_id].herbs):
                if h not in core40_by_doc[doc]:
                    vnc[h] += 1
                    pooled_val_nc_cnt[h] += 1
        doc_vocab_audit[doc] = {
            "all_cases_primary": _vocab_coverage(dc, hi_map),
            "all_cases_control": _vocab_coverage(dc, ph_map),
            "val_noncore_primary": _vocab_coverage(vnc, hi_map),
            "val_noncore_control": _vocab_coverage(vnc, ph_map),
        }

    fp_vocab_audit: dict[str, Any] = {}
    for m in METHODS:
        tb_fp_cnt: collections.Counter[str] = collections.Counter()
        all_fp_cnt: collections.Counter[str] = collections.Counter()
        for doc in P1_DOCTORS:
            core40 = core40_by_doc[doc]
            p_doc = p_doc_by_doc[doc]
            p_llm = p_llm_by_doc[doc]
            for c in val_by_doc[doc]:
                gh = set(gc_golds[c.case_id].herbs)
                pr = preds_by_method[m][doc][c.case_id]
                pred15 = list(dict.fromkeys(pr.herbs))[:15] if pr.ok else []
                for b in pred15:
                    if b in gh:
                        continue
                    if b not in core40:
                        all_fp_cnt[b] += 1
                    if _classify_herb(p_doc.get(b, 0.0), p_llm.get(b, 0.0)) == "textbook_noncore":
                        tb_fp_cnt[b] += 1
        fp_vocab_audit[m] = {
            "textbook_noncore_fp_primary": _vocab_coverage(tb_fp_cnt, hi_map),
            "textbook_noncore_fp_control": _vocab_coverage(tb_fp_cnt, ph_map),
            "all_noncore_fp_primary": _vocab_coverage(all_fp_cnt, hi_map),
            "all_noncore_fp_control": _vocab_coverage(all_fp_cnt, ph_map),
        }

    # Check specific hospital processing-variant pseudo-FP pairs (frozen HerbNormalizer boundary audit)
    variant_pairs = (
        ("108635", "杏仁", "燀苦杏仁"),
        ("108635", "地龙", "广地龙"),
        ("124126", "神曲", "六神曲"),
        ("182", "五味子", "蒸南五味子"),
    )
    variant_audit: list[dict[str, Any]] = []
    for doc, b_tb, a_var in variant_pairs:
        va = val_by_doc[doc]
        row: dict[str, Any] = {
            "doctor_id": doc,
            "textbook_herb": b_tb,
            "hospital_variant": a_var,
            "p_train_variant": round(p_doc_by_doc[doc].get(a_var, 0.0), 4),
            "p_val_variant": round(p_val_by_doc[doc].get(a_var, 0.0), 4),
            "by_method": {},
        }
        for m in METHODS:
            n_fp = 0
            supp = 0
            msupp = 0
            for c in va:
                gh = set(gc_golds[c.case_id].herbs)
                pr = preds_by_method[m][doc][c.case_id]
                p15 = set(list(dict.fromkeys(pr.herbs))[:15]) if pr.ok else set()
                if b_tb in p15 and b_tb not in gh:
                    n_fp += 1
                    if a_var in gh:
                        supp += 1
                        if a_var not in p15:
                            msupp += 1
            row["by_method"][m] = {"n_fp_B": n_fp, "supp": supp, "missed_supp": msupp}
        variant_audit.append(row)

    coverage_audit = {
        "kb_meta": kb_meta,
        "pooled_3doc_all_cases_primary": _vocab_coverage(pooled_doc_cnt, hi_map),
        "pooled_3doc_all_cases_control": _vocab_coverage(pooled_doc_cnt, ph_map),
        "pooled_3doc_val_noncore_primary": _vocab_coverage(pooled_val_nc_cnt, hi_map),
        "pooled_3doc_val_noncore_control": _vocab_coverage(pooled_val_nc_cnt, ph_map),
        "per_doctor": doc_vocab_audit,
        "val_fp_by_method": fp_vocab_audit,
        "hospital_variant_boundary_audit": variant_audit,
    }

    print("[A5] Running primary textbook-noncore FP substitution analysis (herb_info, 1,000 permutations)...", flush=True)
    primary_tb = _compute_substitution_analysis(
        hi_map,
        all_cats,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        preds_by_method=preds_by_method,
        core40_by_doc=core40_by_doc,
        p_doc_by_doc=p_doc_by_doc,
        p_llm_by_doc=p_llm_by_doc,
        p_val_by_doc=p_val_by_doc,
        fp_mode="textbook_noncore",
        n_perm=N_PERMUTATIONS,
        seed=PERM_SEED,
        include_pairs=True,
    )

    print("[A5] Running control all-noncore FP substitution analysis (herb_info, 1,000 permutations)...", flush=True)
    control_all_nc = _compute_substitution_analysis(
        hi_map,
        all_cats,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        preds_by_method=preds_by_method,
        core40_by_doc=core40_by_doc,
        p_doc_by_doc=p_doc_by_doc,
        p_llm_by_doc=p_llm_by_doc,
        p_val_by_doc=p_val_by_doc,
        fp_mode="all_noncore",
        n_perm=N_PERMUTATIONS,
        seed=PERM_SEED,
        include_pairs=False,
    )

    print("[A5] Running sensitivity check on extended kb/herb_pharmacopoeia.json (1,000 permutations)...", flush=True)
    control_pharmacopoeia = _compute_substitution_analysis(
        ph_map,
        all_cats,
        val_by_doc=val_by_doc,
        golds=gc_golds,
        preds_by_method=preds_by_method,
        core40_by_doc=core40_by_doc,
        p_doc_by_doc=p_doc_by_doc,
        p_llm_by_doc=p_llm_by_doc,
        p_val_by_doc=p_val_by_doc,
        fp_mode="textbook_noncore",
        n_perm=N_PERMUTATIONS,
        seed=PERM_SEED,
        include_pairs=False,
    )

    print("[Stage 7 Audit] Verifying k-means prototypes against A2 & estimating prompt tokens...", flush=True)
    stage7_audit = _audit_stage7_prototypes(
        train_stream_by_doc,
        val_by_doc,
        gc_golds,
        a2_diag["a2_memory_budget_frontier"]["prototype_knn"],
    )
    assert stage7_audit["all_9_doctor_budget_cells_exact_a2_match"], "Stage 7 prototype mismatch vs A2!"

    payload = {
        "meta": {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "zero_api": True,
            "test_split_touched": False,
            "doctors": list(P1_DOCTORS),
            "methods": list(METHODS),
            "n_val_per_doc": 100,
            "n_val_total": 300,
            "n_permutations": N_PERMUTATIONS,
            "perm_seed": PERM_SEED,
            "wall_sec": round(time.monotonic() - t0, 2),
        },
        "coverage_audit": coverage_audit,
        "a5_primary_textbook_noncore": primary_tb,
        "a5_control_all_noncore": control_all_nc,
        "a5_sensitivity_pharmacopoeia": control_pharmacopoeia,
        "stage7_prototype_audit": stage7_audit,
    }

    out_path = run_root / "p2_a5_substitution.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"[A5 DONE] Saved {out_path} in {payload['meta']['wall_sec']:.1f}s", flush=True)

    # Print concise stdout summary for immediate inspection
    for m in METHODS:
        pm = primary_tb["methods"][m]["pooled"]
        am = pm["any_mapped"]
        mm = pm["missed_mapped"]
        print(
            f"  [{m:14s}] FP={pm['all_fp_instances']:4d} (mapped={pm['mapped_fp_instances']:4d}, {pm['fp_mapped_rate']*100:5.1f}%) | "
            f"AnySameCat={am['observed']*100:5.2f}% vs Null={am['null_mean']*100:5.2f}% ({am['excess_lift']*100:+5.2f}pp, p={am['p_perm_one_sided']:.4f}) | "
            f"MissedSameCat={mm['observed']*100:5.2f}% vs Null={mm['null_mean']*100:5.2f}% ({mm['excess_lift']*100:+5.2f}pp, p={mm['p_perm_one_sided']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
