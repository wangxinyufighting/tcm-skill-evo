#!/usr/bin/env python3
"""Audit Step 1 & 2 (Zero LLM calls):
1. Recompute Suite B (Free-Text) Oracle_BernoulliNB & SymbolicCard_NoLLM_RuleScore using genuine
   content-word overlap matching (thresholds 0.6 / 0.8 / 1.0) alongside verbatim substring baseline.
2. Compute size-matched DDF1@5, DDF1@8, and Mean |DDX| directly from saved blind test_head[0:200] rollouts
   across both `kimi-k3.2-flash` and `deepseek-v4.1-flash`, with 10,000-resample Holm-Bonferroni bootstrap.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import _bootstrap  # noqa: F401
import run_ddxplus_csse_routeA as RA
import run_ddxplus_symbolic_litmus as L
from verify_skill_contribution import clustered_paired_bootstrap

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "have", "has", "had", "you", "your", "yourself", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "or", "and", "that", "this", "it", "its", "any", "some", "somewhere", "more",
    "than", "last", "past", "ever", "noticed", "experiencing", "feel", "related", "reason",
    "consulting", "condition", "characterize", "where", "what", "how", "located", "affected",
    "region", "sound", "when", "does", "radiate", "another", "location", "pain", "site", "quality",
    "radiates", "hx", "recent", "history", "age", "sex", "n", "y",
}


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}


def content_match_ev(ev_str: str, note_toks: set[str], note_lower: str, thresh: float = 0.6) -> bool:
    if ev_str.lower() in note_lower:
        return True
    # Special handling for Age / Sex structured bins
    if ev_str.startswith("Age:"):
        m = re.search(r"(\d+)[\s-]*(?:year|yr|yo)", note_lower)
        if m:
            age = int(m.group(1))
            if "pediatric" in ev_str:
                return age < 18
            if "adult" in ev_str:
                return 18 <= age <= 60
            if "elderly" in ev_str:
                return age > 60
        return False
    if ev_str.startswith("Sex:"):
        if ev_str.endswith("F"):
            return bool(re.search(r"\b(female|woman|girl)\b", note_lower))
        if ev_str.endswith("M"):
            return bool(re.search(r"\b(male|man|boy)\b", note_lower))
        return False
    # For ": <val>" categorical attributes, require the value token itself to appear too!
    cleaned = RA.clean_phrase(ev_str)
    if ":" in cleaned:
        _, val = cleaned.split(":", 1)
        val_toks = content_tokens(val)
        if val_toks and not (val_toks & note_toks):
            return False
    ct = content_tokens(cleaned)
    if not ct:
        return False
    overlap = len(ct & note_toks) / len(ct)
    return overlap >= thresh


def score_at_k(pred_prim: str, pred_ddx: list[str], gold_prim: str, gold_ddx: list[str], k: int | None) -> dict:
    p_list = list(dict.fromkeys(([pred_prim] if pred_prim else []) + list(pred_ddx)))
    if k is not None:
        p_list = p_list[:k]
    pr = set(p_list)
    gd = set(gold_ddx)
    tp = len(pr & gd)
    ddp = tp / max(1, len(pr))
    ddr = tp / max(1, len(gd))
    ddf1 = (2.0 * ddp * ddr / (ddp + ddr)) if (ddp + ddr) > 0 else 0.0
    return {
        "top1": 1.0 if pred_prim == gold_prim else 0.0,
        "ddf1": ddf1,
        "size": float(len(pr)),
    }


def main() -> None:
    data_dir = Path("data/external/DDXPlus")
    evs = json.loads((data_dir / "release_evidences.json").read_text(encoding="utf-8"))
    tr = L.load_ddxplus_split(data_dir / "train_head.csv", evs, 4000)
    tr_k = {r["text_key"] for r in tr}
    te = [r for r in L.load_ddxplus_split(data_dir / "test_head.csv", evs) if r["text_key"] not in tr_k][:200]
    all_diseases = sorted({r["pathology"] for r in tr})
    grp = {r["cid"]: r["text_key"] for r in te}
    cids = sorted(grp)

    para_map = json.loads(Path("runs/ddxplus_blind_test200_lockin_kimi/test_paraphrased_notes.json").read_text(encoding="utf-8"))
    oracle_nb = L.OracleBernoulliNB(tr, all_diseases, damping=0.50)
    cards = RA.TrainStats(tr, all_diseases).build_stage1_cards()
    ret = RA.CSSERetriever(cards)

    # ------------------------------------------------------------------------
    # Part 1: Content-word overlap matchers on Suite B (200 paraphrased notes)
    # ------------------------------------------------------------------------
    print("=== PART 1: SUITE B CONTENT-WORD OVERLAP MATCHER SENSITIVITY (test_head[0:200]) ===")
    true_ev_avg = float(np.mean([len(r["ev_texts"]) for r in te]))
    print(f"True mean structured findings/patient: {true_ev_avg:.1f}")

    matcher_summary: dict[str, dict] = {}
    nb_pc_06: dict[str, dict] = {}
    nollm_pc_06: dict[str, dict] = {}

    for mode, th in [("verbatim_substring", None), ("content_overlap_0.6", 0.6), ("content_overlap_0.8", 0.8), ("content_overlap_1.0", 1.0)]:
        nb_t1, nb_f1, nb_f5, nb_f8, nb_sz, nb_rec = [], [], [], [], [], []
        nl_t1, nl_f1, nl_f5, nl_f8, nl_sz = [], [], [], [], []
        for r in te:
            note = para_map[r["cid"]]
            nl = note.lower()
            ntoks = content_tokens(note)
            if th is None:
                es = {e for e in oracle_nb.valid_evs if e.lower() in nl}
            else:
                es = {e for e in oracle_nb.valid_evs if content_match_ev(e, ntoks, nl, th)}
            nb_rec.append(len(es))
            pp, pd = oracle_nb._predict_from_set(es)
            sc_all = score_at_k(pp, pd, r["pathology"], r["ddx"], None)
            sc_5 = score_at_k(pp, pd, r["pathology"], r["ddx"], 5)
            sc_8 = score_at_k(pp, pd, r["pathology"], r["ddx"], 8)
            nb_t1.append(sc_all["top1"])
            nb_f1.append(sc_all["ddf1"])
            nb_f5.append(sc_5["ddf1"])
            nb_f8.append(sc_8["ddf1"])
            nb_sz.append(sc_all["size"])
            if mode == "content_overlap_0.6":
                nb_pc_06[r["cid"]] = {"top1": sc_all["top1"], "ddf1": sc_all["ddf1"], "ddf1@5": sc_5["ddf1"], "ddf1@8": sc_8["ddf1"], "size": sc_all["size"]}

            # SymbolicCard_NoLLM_RuleScore with content-word overlap matching
            sims = (ret.c_mat @ ret.vec.transform([note]).T).toarray().ravel()
            scored = []
            for i, c in enumerate(ret.cards):
                if th is None:
                    mp = sum(1 for e in c["primary_anchors"] if e.lower() in nl)
                    mm = sum(1 for e in c["primary_prerequisites"] if e.lower() not in nl)
                    mc = sum(1 for e in c["primary_exclusions"] if e.lower() in nl)
                else:
                    mp = sum(1 for e in c["primary_anchors"] if content_match_ev(e, ntoks, nl, th))
                    mm = sum(1 for e in c["primary_prerequisites"] if not content_match_ev(e, ntoks, nl, th))
                    mc = sum(1 for e in c["primary_exclusions"] if content_match_ev(e, ntoks, nl, th))
                sc_v = 1.2 * mp + 2.0 * float(sims[i]) - 0.9 * mm - 1.2 * mc
                scored.append((sc_v, float(sims[i]), c["disease"]))
            scored.sort(reverse=True)
            np_p = scored[0][2]
            np_d = [np_p] + [d for d in ret.by_name[np_p]["co_differentials"] if d != np_p]
            for sc_v, _, dn in scored[1:8]:
                if sc_v >= 0.8 and dn not in np_d:
                    np_d.append(dn)
            np_d = np_d[:10]
            s_all = score_at_k(np_p, np_d, r["pathology"], r["ddx"], None)
            s_5 = score_at_k(np_p, np_d, r["pathology"], r["ddx"], 5)
            s_8 = score_at_k(np_p, np_d, r["pathology"], r["ddx"], 8)
            nl_t1.append(s_all["top1"])
            nl_f1.append(s_all["ddf1"])
            nl_f5.append(s_5["ddf1"])
            nl_f8.append(s_8["ddf1"])
            nl_sz.append(s_all["size"])
            if mode == "content_overlap_0.6":
                nollm_pc_06[r["cid"]] = {"top1": s_all["top1"], "ddf1": s_all["ddf1"], "ddf1@5": s_5["ddf1"], "ddf1@8": s_8["ddf1"], "size": s_all["size"]}

        matcher_summary[mode] = {
            "nb_recovered_findings": round(float(np.mean(nb_rec)), 2),
            "nb_top1": round(float(np.mean(nb_t1)), 4),
            "nb_ddf1": round(float(np.mean(nb_f1)), 4),
            "nb_ddf1@5": round(float(np.mean(nb_f5)), 4),
            "nb_ddf1@8": round(float(np.mean(nb_f8)), 4),
            "nollm_top1": round(float(np.mean(nl_t1)), 4),
            "nollm_ddf1": round(float(np.mean(nl_f1)), 4),
            "nollm_ddf1@5": round(float(np.mean(nl_f5)), 4),
            "nollm_ddf1@8": round(float(np.mean(nl_f8)), 4),
        }
        print(
            f"  {mode:20s} | NB: evs={np.mean(nb_rec):4.1f} Top1={np.mean(nb_t1)*100:5.2f}% DDF1={np.mean(nb_f1)*100:5.2f}% "
            f"| NoLLM: Top1={np.mean(nl_t1)*100:5.2f}% DDF1={np.mean(nl_f1)*100:5.2f}% (DDF1@5={np.mean(nl_f5)*100:5.2f}%, @8={np.mean(nl_f8)*100:5.2f}%)"
        )

    # ------------------------------------------------------------------------
    # Part 2: Size-Matched DDF1@5, DDF1@8, Mean |DDX| + Bootstraps on Saved Rollouts
    # ------------------------------------------------------------------------
    gold_sz = float(np.mean([len(set(r["ddx"])) for r in te]))
    print(f"\n=== PART 2: SIZE-MATCHED DDF1@5 / DDF1@8 & MEAN |DDX| (gold mean |DDX| = {gold_sz:.2f}) ===")
    arms = [
        "Oracle_LogReg_TFIDF",
        "Oracle_BernoulliNB",
        "SymbolicCard_NoLLM_RuleScore",
        "S0_ZeroShot_1Call",
        "ACE_Expanded_1Call",
        "Case_RAG_k5_1Call",
        "SymbolicCard_RoleSep_NoCoDDX_1Call",
        "SymbolicCard_RoleSep_Top15_1Call",
    ]

    full_out: dict = {
        "n_eval": len(te),
        "n_pathologies_in_prefix": len({r["pathology"] for r in te}),
        "gold_mean_ddx_size": round(gold_sz, 2),
        "suiteB_matcher_sensitivity": matcher_summary,
        "backbones": {},
    }

    for bb, run_dir in [
        ("kimi-k3.2-flash", Path("runs/ddxplus_blind_test200_lockin_kimi")),
        ("deepseek-v4.1-flash", Path("runs/ddxplus_blind_test200_lockin_deepseek")),
    ]:
        full_out["backbones"][bb] = {}
        for suite in ("structured", "freetext"):
            print(f"\n--- {bb} | {suite.upper()} ---")
            pcs: dict[str, dict[str, dict]] = {}
            summs: dict[str, dict] = {}
            for a in arms:
                pc = {}
                for r in te:
                    ro = json.loads((run_dir / suite / a / "rollouts" / f"{r['cid']}.json").read_text(encoding="utf-8"))
                    pp = str(ro.get("primary_diagnosis") or "")
                    pd = list(ro.get("differential_diagnosis") or [])
                    s_all = score_at_k(pp, pd, r["pathology"], r["ddx"], None)
                    s_5 = score_at_k(pp, pd, r["pathology"], r["ddx"], 5)
                    s_8 = score_at_k(pp, pd, r["pathology"], r["ddx"], 8)
                    pc[r["cid"]] = {"top1": s_all["top1"], "ddf1": s_all["ddf1"], "ddf1@5": s_5["ddf1"], "ddf1@8": s_8["ddf1"], "size": s_all["size"]}
                pcs[a] = pc
                summs[a] = {
                    k: round(float(np.mean([pc[c][k] for c in cids])), 4)
                    for k in ("top1", "ddf1", "ddf1@5", "ddf1@8", "size")
                }
            if suite == "freetext":
                pcs["Oracle_BernoulliNB_ContentOverlap06"] = nb_pc_06
                summs["Oracle_BernoulliNB_ContentOverlap06"] = {k: round(float(np.mean([nb_pc_06[c][k] for c in cids])), 4) for k in ("top1", "ddf1", "ddf1@5", "ddf1@8", "size")}
                pcs["SymbolicCard_NoLLM_ContentOverlap06"] = nollm_pc_06
                summs["SymbolicCard_NoLLM_ContentOverlap06"] = {k: round(float(np.mean([nollm_pc_06[c][k] for c in cids])), 4) for k in ("top1", "ddf1", "ddf1@5", "ddf1@8", "size")}

            for a, s in summs.items():
                print(
                    f"  {a:38s}: |DDX|={s['size']:4.2f} Top1={s['top1']*100:6.2f}% "
                    f"DDF1={s['ddf1']*100:6.2f}% DDF1@5={s['ddf1@5']*100:6.2f}% DDF1@8={s['ddf1@8']*100:6.2f}%"
                )

            prim = "SymbolicCard_RoleSep_Top15_1Call"
            cts = []
            for a in summs:
                if a == prim:
                    continue
                row = {"right": a}
                for mk in ("top1", "ddf1", "ddf1@5", "ddf1@8"):
                    row[mk] = clustered_paired_bootstrap(
                        {c: pcs[prim][c][mk] for c in cids},
                        {c: pcs[a][c][mk] for c in cids},
                        grp,
                        samples=10000,
                        seed=42,
                    )
                cts.append(row)
            L._apply_holm(cts, ("top1", "ddf1", "ddf1@5", "ddf1@8"))
            full_out["backbones"][bb][suite] = {"summaries": summs, "contrasts": cts}
            print("  Key contrasts (Ours - Comparator):")
            for ct in cts:
                if ct["right"] in ("Case_RAG_k5_1Call", "ACE_Expanded_1Call", "SymbolicCard_NoLLM_ContentOverlap06", "Oracle_BernoulliNB_ContentOverlap06", "SymbolicCard_RoleSep_NoCoDDX_1Call"):
                    print(
                        f"    vs {ct['right']:36s}: dTop1={ct['top1']['mean_difference']*100:+6.2f}pp (ph={ct['top1']['p_holm']:.4f}) | "
                        f"dDDF1={ct['ddf1']['mean_difference']*100:+6.2f}pp (ph={ct['ddf1']['p_holm']:.4f}) | "
                        f"d@5={ct['ddf1@5']['mean_difference']*100:+6.2f}pp (ph={ct['ddf1@5']['p_holm']:.4f}) | "
                        f"d@8={ct['ddf1@8']['mean_difference']*100:+6.2f}pp (ph={ct['ddf1@8']['p_holm']:.4f})"
                    )

    out_dir = Path("runs/audit_v63_ddx_sizematch_and_matchers")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_ddx_report.json").write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'audit_ddx_report.json'}")


if __name__ == "__main__":
    main()
