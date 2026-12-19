#!/usr/bin/env python3
"""Zero-API analysis script for P1 Interim Report (reads strictly from runs/p1_full/ on disk)."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.metrics import (
    compute_core_herbs,
    evaluate_predictions,
    paired_win_tie_loss,
)
from rskill.schema import CaseGold, CaseInput, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni

DOCTORS = ("108635", "124126", "182")
CHECKPOINTS = (100, 250, 500)
COMPLETED_14 = (
    "global_freq",
    "knn_k5",
    "knn_k10",
    "zero_shot_llm",
    "zero_shot_profile",
    "case_rag_k5",
    "case_rag_k5_profile",
    "case_rag_k10",
    "oracle_syn_trt",
    "oracle_syn_trt_formula",
    "star_rationale",
    "expel",
    "hypogenic",
    "htt",
)
UNFINISHED_4 = ("ace", "training_free_grpo", "reasoning_bank", "dynamic_cheatsheet")


def _load_preds(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _pred_path(root: Path, doc: str, method: str, k: int) -> Path:
    if method in ("zero_shot_llm", "oracle_syn_trt", "oracle_syn_trt_formula"):
        return root / "preds" / doc / f"{method}_val.jsonl"
    return root / "preds" / doc / f"{method}_step{k}_val.jsonl"


def _audit_ace_sqlite(db_path: Path) -> dict[str, Any]:
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT value FROM responses").fetchall()
    conn.close()
    pts, cts, tts, frs = [], [], [], {}
    for (v,) in rows:
        d = json.loads(v)
        fr = str(d.get("finish_reason") or "")
        frs[fr] = frs.get(fr, 0) + 1
        u = d.get("usage") or {}
        pt = int(u.get("prompt_tokens", 0) or 0)
        ct = int(u.get("completion_tokens", 0) or 0)
        tt = int(u.get("total_tokens", pt + ct) or (pt + ct))
        pts.append(pt)
        cts.append(ct)
        tts.append(tt)
    return {
        "n_cached": len(rows),
        "finish_reasons": frs,
        "max_prompt_tokens": max(pts) if pts else 0,
        "max_total_tokens": max(tts) if tts else 0,
        "p95_prompt_tokens": int(np.percentile(pts, 95)) if pts else 0,
        "mean_prompt_tokens": round(float(np.mean(pts)), 1) if pts else 0.0,
        "mean_completion_tokens": round(float(np.mean(cts)), 1) if cts else 0.0,
        "total_tokens_sum": int(sum(tts)),
    }


def _audit_dc_control(ctrl_root: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for doc in DOCTORS:
        db = ctrl_root / "caches" / f"{doc}_dynamic_cheatsheet_curator.sqlite"
        if not db.exists():
            continue
        conn = sqlite3.connect(str(db))
        rows = conn.execute("SELECT value FROM responses").fetchall()
        conn.close()
        frs: dict[str, int] = {}
        rts, cts, pts, raw_lens = [], [], [], []
        stop_traj = []
        ok_cnt = 0
        for (v,) in rows:
            d = json.loads(v)
            fr = str(d.get("finish_reason") or "")
            frs[fr] = frs.get(fr, 0) + 1
            if d.get("ok"):
                ok_cnt += 1
            u = d.get("usage") or {}
            pt = int(u.get("prompt_tokens", 0) or 0)
            ct = int(u.get("completion_tokens", 0) or 0)
            rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
            raw = str(d.get("raw") or "")
            pts.append(pt)
            cts.append(ct)
            rts.append(rt)
            raw_lens.append(len(raw))
            if fr == "stop":
                stop_traj.append({"prompt_tokens": pt, "completion_tokens": ct, "raw_chars": len(raw), "has_close_tag": "</cheatsheet>" in raw})
        stop_traj.sort(key=lambda x: x["completion_tokens"])
        s100_p = ctrl_root / "snapshots" / doc / "dynamic_cheatsheet" / "step_100.json"
        s250_p = ctrl_root / "snapshots" / doc / "dynamic_cheatsheet" / "step_250.json"
        s100 = json.loads(s100_p.read_text(encoding="utf-8")) if s100_p.exists() else {}
        s250 = json.loads(s250_p.read_text(encoding="utf-8")) if s250_p.exists() else {}
        out[doc] = {
            "cached_curator_calls": len(rows),
            "finish_reasons": frs,
            "truncation_rate": round(frs.get("length", 0) / float(max(1, len(rows))), 4),
            "ok_count": ok_cnt,
            "reasoning_tokens_sum": int(sum(rts)),
            "reasoning_tokens_max": int(max(rts)) if rts else 0,
            "completion_tokens_mean": round(float(np.mean(cts)), 1) if cts else 0.0,
            "completion_tokens_max": int(max(cts)) if cts else 0,
            "raw_chars_mean": round(float(np.mean(raw_lens)), 1) if raw_lens else 0.0,
            "stop_trajectory": stop_traj,
            "snap100_update_count": (s100.get("state") or {}).get("update_count", 0),
            "snap250_update_count": (s250.get("state") or {}).get("update_count", 0),
            "snap100_chars": s100.get("char_count", 0),
            "snap100_est_tokens": s100.get("est_tokens", 0),
            "snap100_entries": s100.get("entry_count", 0),
            "snap100_equals_snap250": (s100.get("memory_text") == s250.get("memory_text")),
        }
    return out


def main() -> None:
    run_root = ROOT / "runs" / "p1_full"
    ctrl_root = run_root / "dc_truncated_control"
    manifest = json.loads((ROOT / "data" / "gancao_emr_rskill" / "p1_single_doctor_splits.json").read_text(encoding="utf-8"))

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    train_by_id = {c.case_id: c for c in canon_splits["train"]}
    val_by_id = {c.case_id: c for c in canon_splits["val"]}

    core_by_doc: dict[str, dict[str, set[str]]] = {}
    core_report: dict[str, Any] = {}
    val_by_doc: dict[str, list[CaseInput]] = {}
    doc_vocab_size: dict[str, int] = {}

    for doc in DOCTORS:
        d_info = manifest["doctors"][doc]
        train_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][:500]]
        val_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
        val_by_doc[doc] = val_cases
        doc_train_full = [c for c in canon_splits["train"] if c.doctor_id == doc]
        doc_vocab_size[doc] = len({h for c in doc_train_full for h in gc_golds[c.case_id].herbs})

        full_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
        s500_lists = [gc_golds[c.case_id].herbs for c in train_stream]
        core_by_doc[doc] = {}
        thr_info: dict[str, Any] = {}
        for thr in (0.30, 0.40, 0.50):
            tk = f"{thr:.2f}"
            cf, pf = compute_core_herbs(full_lists, threshold=thr)
            c5, p5 = compute_core_herbs(s500_lists, threshold=thr)
            core_by_doc[doc][tk] = cf
            jacc = len(cf & c5) / float(max(1, len(cf | c5)))
            thr_info[tk] = {
                "count_full": len(cf),
                "herbs_full": sorted(cf, key=lambda h: (-pf[h], h)),
                "prevalence_full": {h: round(pf[h], 4) for h in sorted(cf, key=lambda h: (-pf[h], h))},
                "count_stream500": len(c5),
                "herbs_stream500": sorted(c5, key=lambda h: (-p5[h], h)),
                "jaccard_full_vs_500": round(jacc, 4),
                "only_in_full": sorted(cf - c5),
                "only_in_500": sorted(c5 - cf),
            }
        core_report[doc] = {
            "n_doc_train_full": len(doc_train_full),
            "n_doc_train_500": len(train_stream),
            "n_val": len(val_cases),
            "doc_active_vocab": doc_vocab_size[doc],
            "mean_gold_len_val": round(float(np.mean([len(gc_golds[c.case_id].herbs) for c in val_cases])), 2),
            "thresholds": thr_info,
        }

    # Evaluate all 14 completed methods across all 3 doctors x 3 checkpoints
    per_doc_eval: dict[str, dict[int, dict[str, Any]]] = {doc: {k: {} for k in CHECKPOINTS} for doc in DOCTORS}
    per_doc_vs_gf: dict[str, dict[int, dict[str, Any]]] = {doc: {k: {} for k in CHECKPOINTS} for doc in DOCTORS}
    per_doc_contrasts: dict[str, dict[int, dict[str, Any]]] = {doc: {k: {} for k in CHECKPOINTS} for doc in DOCTORS}

    # Pooled across 3 doctors (n=300) for macro & pooled bootstrap tests
    pooled_per_case: dict[int, dict[str, dict[str, dict[str, float]]]] = {k: {m: {} for m in COMPLETED_14} for k in CHECKPOINTS}
    pooled_groups: dict[str, str] = {}

    for doc in DOCTORS:
        val_cases = val_by_doc[doc]
        grp = {c.case_id: c.text_key for c in val_cases}
        for c in val_cases:
            pooled_groups[f"{doc}:{c.case_id}"] = f"{doc}:{c.text_key}"

        for k in CHECKPOINTS:
            for m in COMPLETED_14:
                preds = _load_preds(_pred_path(run_root, doc, m, k))
                assert len(preds) == len(val_cases), f"Incomplete preds for {doc}/{m}/step{k}: {len(preds)}"
                ev = evaluate_predictions(
                    val_cases,
                    preds,
                    gc_golds,
                    active_vocab_size=doc_vocab_size[doc],
                    k=5,
                    core_herbs=core_by_doc[doc]["0.40"],
                    core_herbs_by_threshold=core_by_doc[doc],
                    n_boot=5000,
                    seed=42,
                )
                per_doc_eval[doc][k][m] = ev
                for cid, row in ev["per_case"].items():
                    pooled_per_case[k][m][f"{doc}:{cid}"] = row

            # Per-case ΔF1@15 & Win/Tie/Loss vs same-checkpoint global_freq
            gf_f15 = {cid: per_doc_eval[doc][k]["global_freq"]["per_case"][cid]["f1@15"] for cid in grp}
            for m in COMPLETED_14:
                mf15 = {cid: per_doc_eval[doc][k][m]["per_case"][cid]["f1@15"] for cid in grp}
                per_doc_vs_gf[doc][k][m] = paired_win_tie_loss(mf15, gf_f15, grp, n_boot=5000, seed=42)

            # Triple-baseline Holm-Bonferroni contrasts per doctor
            for ref in ("zero_shot_profile", "zero_shot_llm", "case_rag_k5"):
                c_block: dict[str, Any] = {}
                targets = [m for m in COMPLETED_14 if m != ref]
                for met in ("p@5", "f1@15", "noncore_f1@15"):
                    raw = {}
                    pvals = {}
                    rb = {cid: per_doc_eval[doc][k][ref]["per_case"][cid][met] for cid in grp}
                    for m in targets:
                        la = {cid: per_doc_eval[doc][k][m]["per_case"][cid][met] for cid in grp}
                        res = cluster_paired_bootstrap(la, rb, grp, n_boot=5000, seed=42)
                        raw[m] = res
                        pvals[m] = res["p_value"]
                    for m, ap in holm_bonferroni(pvals).items():
                        raw[m]["p_holm"] = ap
                    c_block[met] = raw
                per_doc_contrasts[doc][k][f"all_vs_{ref}"] = c_block

    # 3-doctor macro/pooled summaries & pooled triple-baseline Holm-Bonferroni tests (n=300)
    macro_summary: dict[str, Any] = {}
    pooled_contrasts: dict[str, Any] = {}
    pooled_vs_gf: dict[str, Any] = {}

    for k in CHECKPOINTS:
        macro_summary[str(k)] = {}
        gf_pool = {cid: pooled_per_case[k]["global_freq"][cid]["f1@15"] for cid in pooled_groups}
        pooled_vs_gf[str(k)] = {}
        for m in COMPLETED_14:
            # Since all 3 doctors have exactly n=100 val cases, 3-doctor macro mean == pooled mean for per-case metrics!
            row_sum: dict[str, Any] = {}
            for met in (
                "p@5", "f1@5", "f1@10", "f1@15", "ndcg@5",
                "noncore_p@15", "noncore_r@15", "noncore_f1@15",
                "len_pred", "ge15", "syn_em_f1", "syn_em_any_hit", "trt_em_f1", "trt_em_any_hit",
            ):
                vals = {cid: pooled_per_case[k][m][cid][met] for cid in pooled_groups}
                boot = cluster_bootstrap_ci(vals, pooled_groups, n_boot=5000, seed=42)
                row_sum[met] = boot["mean"]
                row_sum[f"{met}_ci95"] = boot["ci95"]
            # Non-case-level metrics (macro average across the 3 doctors)
            row_sum["herb_macro_recall@5"] = float(np.mean([per_doc_eval[d][k][m]["summary"]["herb_macro_recall@5"] for d in DOCTORS]))
            row_sum["cov@5"] = float(np.mean([per_doc_eval[d][k][m]["summary"]["cov@5"] for d in DOCTORS]))
            row_sum["unique_herbs@5_mean"] = float(np.mean([per_doc_eval[d][k][m]["summary"]["unique_herbs@5"] for d in DOCTORS]))
            # Non-core sensitivity across 30% / 40% / 50%
            nc_sens: dict[str, Any] = {}
            for tk in ("0.30", "0.40", "0.50"):
                sub = {}
                for sm in ("p@15", "r@15", "f1@15"):
                    col = f"noncore_{tk}_{sm}"
                    vals = {cid: pooled_per_case[k][m][cid][col] for cid in pooled_groups}
                    boot = cluster_bootstrap_ci(vals, pooled_groups, n_boot=5000, seed=42)
                    sub[f"noncore_{sm}"] = boot["mean"]
                    sub[f"noncore_{sm}_ci95"] = boot["ci95"]
                nc_sens[tk] = sub
            row_sum["noncore_by_threshold"] = nc_sens
            macro_summary[str(k)][m] = row_sum

            m_pool = {cid: pooled_per_case[k][m][cid]["f1@15"] for cid in pooled_groups}
            pooled_vs_gf[str(k)][m] = paired_win_tie_loss(m_pool, gf_pool, pooled_groups, n_boot=5000, seed=42)

        pooled_contrasts[str(k)] = {}
        for ref in ("zero_shot_profile", "zero_shot_llm", "case_rag_k5"):
            c_block = {}
            targets = [m for m in COMPLETED_14 if m != ref]
            for met in ("p@5", "f1@15", "noncore_f1@15"):
                raw = {}
                pvals = {}
                rb = {cid: pooled_per_case[k][ref][cid][met] for cid in pooled_groups}
                for m in targets:
                    la = {cid: pooled_per_case[k][m][cid][met] for cid in pooled_groups}
                    res = cluster_paired_bootstrap(la, rb, pooled_groups, n_boot=5000, seed=42)
                    raw[m] = res
                    pvals[m] = res["p_value"]
                for m, ap in holm_bonferroni(pvals).items():
                    raw[m]["p_holm"] = ap
                c_block[met] = raw
            pooled_contrasts[str(k)][f"all_vs_{ref}"] = c_block

    # Partial completed ACE evals (108635@100,250; 124126@100,250; 182@100) for transparent preview
    ace_partial_eval: dict[str, Any] = {}
    for doc in DOCTORS:
        val_cases = val_by_doc[doc]
        grp = {c.case_id: c.text_key for c in val_cases}
        ace_partial_eval[doc] = {}
        for k in CHECKPOINTS:
            preds = _load_preds(_pred_path(run_root, doc, "ace", k))
            if len(preds) == len(val_cases):
                ev = evaluate_predictions(
                    val_cases,
                    preds,
                    gc_golds,
                    active_vocab_size=doc_vocab_size[doc],
                    k=5,
                    core_herbs=core_by_doc[doc]["0.40"],
                    core_herbs_by_threshold=core_by_doc[doc],
                    n_boot=5000,
                    seed=42,
                )
                gf_f15 = {cid: per_doc_eval[doc][k]["global_freq"]["per_case"][cid]["f1@15"] for cid in grp}
                af15 = {cid: ev["per_case"][cid]["f1@15"] for cid in grp}
                ace_partial_eval[doc][str(k)] = {
                    "summary": ev["summary"],
                    "vs_global_freq_f1@15": paired_win_tie_loss(af15, gf_f15, grp, n_boot=5000, seed=42),
                }

    # Memory, cost, truncation & progress ledger for ALL 18 methods (including 4 unfinished)
    ledger_audit: dict[str, Any] = {"completed_14_meta": {}, "unfinished_4_progress": {}, "ace_inflation": {}}
    for doc in DOCTORS:
        ledger_audit["completed_14_meta"][doc] = {}
        for m in ("star_rationale", "expel", "hypogenic", "htt"):
            ledger_audit["completed_14_meta"][doc][m] = {}
            for k in CHECKPOINTS:
                tm_p = run_root / "meta" / doc / f"{m}_step{k}_train_meta.json"
                em_p = run_root / "meta" / doc / f"{m}_step{k}_eval_meta.json"
                sn_p = run_root / "snapshots" / doc / m / f"step_{k}.json"
                tm = json.loads(tm_p.read_text(encoding="utf-8")) if tm_p.exists() else {}
                em = json.loads(em_p.read_text(encoding="utf-8")) if em_p.exists() else {}
                sn = json.loads(sn_p.read_text(encoding="utf-8")) if sn_p.exists() else {}
                ledger_audit["completed_14_meta"][doc][m][str(k)] = {
                    "entry_count": sn.get("entry_count", 0),
                    "est_tokens": sn.get("est_tokens", 0),
                    "train_cost": tm.get("train_cost", {}),
                    "eval_cost": em.get("eval_cost", {}),
                    "train_wall_sec": tm.get("train_wall_sec", 0.0),
                    "eval_wall_sec": em.get("eval_wall_sec", 0.0),
                }

        ledger_audit["unfinished_4_progress"][doc] = {}
        for m in UNFINISHED_4:
            base = ctrl_root if m == "dynamic_cheatsheet" else run_root
            tp = base / "train_preds" / doc / f"{m}_train.jsonl"
            tn = len([ln for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]) if tp.exists() else 0
            ck_map = {}
            for k in CHECKPOINTS:
                sn_p = base / "snapshots" / doc / m / f"step_{k}.json"
                tm_p = base / "meta" / doc / f"{m}_step{k}_train_meta.json"
                em_p = base / "meta" / doc / f"{m}_step{k}_eval_meta.json"
                vp_p = base / "preds" / doc / f"{m}_step{k}_val.jsonl"
                vn = len([ln for ln in vp_p.read_text(encoding="utf-8").splitlines() if ln.strip()]) if vp_p.exists() else 0
                sn = json.loads(sn_p.read_text(encoding="utf-8")) if sn_p.exists() else None
                tm = json.loads(tm_p.read_text(encoding="utf-8")) if tm_p.exists() else None
                em = json.loads(em_p.read_text(encoding="utf-8")) if em_p.exists() else None
                ck_map[str(k)] = {
                    "snapshot_done": sn is not None,
                    "val_preds_done": vn,
                    "entry_count": sn.get("entry_count") if sn else None,
                    "char_count": sn.get("char_count") if sn else None,
                    "est_tokens": sn.get("est_tokens") if sn else None,
                    "train_cost": tm.get("train_cost") if tm else None,
                    "eval_cost": em.get("eval_cost") if em else None,
                    "state_summary": (
                        {sk: sv for sk, sv in (sn.get("state") or {}).items() if sk in ("op_counts", "update_count", "curator_calls", "curator_truncated_calls", "success_count", "failure_count", "embedder_name", "update_rounds")}
                        if sn
                        else None
                    ),
                }
            ledger_audit["unfinished_4_progress"][doc][m] = {
                "train_lines_done": tn,
                "checkpoints": ck_map,
            }

        # ACE dedicated token inflation audit
        ace_ck = {}
        for k in CHECKPOINTS:
            sn = json.loads((run_root / "snapshots" / doc / "ace" / f"step_{k}.json").read_text(encoding="utf-8"))
            tm = json.loads((run_root / "meta" / doc / f"ace_step{k}_train_meta.json").read_text(encoding="utf-8"))
            em_p = run_root / "meta" / doc / f"ace_step{k}_eval_meta.json"
            em = json.loads(em_p.read_text(encoding="utf-8")) if em_p.exists() else None
            tc = tm["train_cost"]
            ec = em["eval_cost"] if em else None
            ace_ck[str(k)] = {
                "bullets": sn["entry_count"],
                "memory_char_count": sn["char_count"],
                "memory_est_tokens": sn["est_tokens"],
                "op_counts": sn["state"]["op_counts"],
                "cum_train_calls": tc["calls"],
                "cum_train_trunc": tc["truncated_calls"],
                "cum_train_total_tokens": tc["total_tokens"],
                "train_mean_prompt_tokens_per_call": round(tc["prompt_tokens"] / float(max(1, tc["calls"])), 1),
                "train_mean_total_tokens_per_call": round(tc["total_tokens"] / float(max(1, tc["calls"])), 1),
                "eval_mean_prompt_tokens_per_call": round(ec["prompt_tokens"] / float(max(1, ec["calls"])), 1) if ec else None,
                "eval_mean_total_tokens_per_call": round(ec["total_tokens"] / float(max(1, ec["calls"])), 1) if ec else None,
            }
        ledger_audit["ace_inflation"][doc] = {
            "checkpoints": ace_ck,
            "sqlite_audit": _audit_ace_sqlite(run_root / "caches" / f"{doc}_ace.sqlite"),
        }

    # Check if any judge files exist in runs/p1_full/judge
    existing_judges = sorted(str(p.relative_to(run_root)).replace("\\", "/") for p in (run_root / "judge").rglob("*.json")) if (run_root / "judge").exists() else []

    # Strip per_case from saved JSON to keep compact & clean
    per_doc_clean = {
        doc: {
            str(k): {m: per_doc_eval[doc][k][m]["summary"] for m in COMPLETED_14}
            for k in CHECKPOINTS
        }
        for doc in DOCTORS
    }

    payload = {
        "doctors": list(DOCTORS),
        "checkpoints": list(CHECKPOINTS),
        "completed_14": list(COMPLETED_14),
        "unfinished_4": list(UNFINISHED_4),
        "existing_judge_files": existing_judges,
        "core_herbs_by_doctor": core_report,
        "macro_3doc_summary": macro_summary,
        "pooled_vs_global_freq": pooled_vs_gf,
        "pooled_contrasts": pooled_contrasts,
        "per_doctor_summary": per_doc_clean,
        "per_doctor_vs_global_freq": {d: {str(k): per_doc_vs_gf[d][k] for k in CHECKPOINTS} for d in DOCTORS},
        "per_doctor_contrasts": {d: {str(k): per_doc_contrasts[d][k] for k in CHECKPOINTS} for d in DOCTORS},
        "ace_partial_eval": ace_partial_eval,
        "ledger_audit": ledger_audit,
        "dc_truncated_control_audit": _audit_dc_control(ctrl_root),
    }

    out_path = run_root / "interim_analysis.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved zero-API interim analysis to {out_path}")

    # Print key headline table (3-doctor macro mean at step 100 / 250 / 500)
    for k in CHECKPOINTS:
        print(f"\n=== 3-DOCTOR MACRO MEAN @ STEP={k} (n=300) ===")
        print(f"{'Method':24s} {'P@5':>6s} {'F1@5':>6s} {'F1@10':>6s} {'F1@15':>6s} {'NC_P15':>6s} {'NC_R15':>6s} {'NC_F15':>6s} {'dF15_GF':>8s} {'W/T/L%':>13s} {'dNC_vs_ZSP':>11s} {'p_h':>6s} {'len':>5s} {'SynEM':>6s}")
        for m in COMPLETED_14:
            s = macro_summary[str(k)][m]
            vgf = pooled_vs_gf[str(k)][m]
            if m == "zero_shot_profile":
                dnc_s, ph_s = "ref", "-"
            else:
                c = pooled_contrasts[str(k)]["all_vs_zero_shot_profile"]["noncore_f1@15"][m]
                dnc_s = f"{c['diff']*100:+6.2f}pp"
                ph_s = f"{c['p_holm']:.4f}"
            wtl = f"{vgf['win_rate']*100:2.0f}/{vgf['tie_rate']*100:2.0f}/{vgf['loss_rate']*100:2.0f}"
            print(
                f"{m:24s} {s['p@5']*100:5.2f}% {s['f1@5']*100:5.2f}% {s['f1@10']*100:5.2f}% {s['f1@15']*100:5.2f}% "
                f"{s['noncore_p@15']*100:5.2f}% {s['noncore_r@15']*100:5.2f}% {s['noncore_f1@15']*100:5.2f}% "
                f"{vgf['diff']*100:+7.2f}pp {wtl:>13s} {dnc_s:>11s} {ph_s:>6s} {s['len_pred']:5.1f} {s['syn_em_f1']*100:5.1f}%"
            )


if __name__ == "__main__":
    main()
