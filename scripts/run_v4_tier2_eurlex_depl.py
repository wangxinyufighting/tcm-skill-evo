"""Tier-2 Optional Bonus: EUR-LEX Supervised Case-Free DEPL-Style Baseline (n=300 Official Test).

Builds a strong, strictly train-only supervised case-free per-label editable description /
prototype library (100 EuroVoc labels induced from the EXACT same N=12,000 EUR-LEX training
stream as RSME, retaining ZERO raw training documents at inference):
  1. For each of the 100 EuroVoc legal labels l:
       - Compute top-18 discriminative train-only TF-IDF terms (label centroid minus corpus mean),
         top-6 co-occurring EuroVoc labels, positive document count, and 3 short train-only excerpts.
       - Call `DeepSeek-V4.1-Flash` once per label (100 induction calls total) to produce an
         editable operational label protocol: `{definition, inclusion_cues, exclusion_boundaries, keywords}`.
  2. Evaluate TWO strong supervised case-free DEPL-style arms on the EXACT same n=300 official
     EUR-LEX test split (all predictions atomically `seal()`-ed before evaluation):
       - `depl_supervised_desc_llm`  : Pure text BM25+TF-IDF retrieval over the 100 supervised editable
                                       label protocols (Top-12 protocols -> DeepSeek-V4.1-Flash).
       - `depl_supervised_proto_llm` : Per-label supervised TF-IDF centroid prototype retrieval
                                       (100 unit train centroids, 0 raw docs -> Top-12 labels +
                                       their supervised editable protocols & cosine scores ->
                                       DeepSeek-V4.1-Flash).
  3. Head-to-head comparison against `ArchSkill v4 (RSME)` (355 compositional multi-label skill
     cards), `Zero-Train Label-Desc`, `Faithful ACE`, `Case-RAG-5`, and `Direct Ridge -> LLM`
     with paired bootstrap 95% CIs + Holm-Bonferroni!

Outputs saved to `runs/scaling_v4/v4_8_final_rebuttal/eurlex_depl_rebuttal.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from archskill_scaling import SEED, csr, rank, unit
from rskill.s2 import engine
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    canonicalize_predicted_labels,
    paired_bootstrap_ci,
    score_multilabel,
    tokenize_english,
)
from run_v4_generalization import _atomic_write_json, _holm_bonferroni, load_benchmark, run_parallel_llm

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_8_final_rebuttal" / "eurlex_depl"
GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization" / "eurlex"
RIDGE_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress"
EDIT_DIR = ROOT / "runs" / "scaling_v4" / "v4_7_rebuttal" / "edit_and_eurlex"


def build_depl_label_induction_prompt(
    label: str,
    n_pos: int,
    disc_terms: Sequence[str],
    co_labels: Sequence[str],
    snippets: Sequence[str],
) -> str:
    """Strictly train-only prompt to induce an editable operational legal label description (DEPL-style)."""
    return (
        "You are an expert European Union legal taxonomist building an editable operational classification "
        "protocol for a single EuroVoc legal concept based ONLY on training corpus statistics and snippets.\n"
        f"Target EuroVoc Label: {label} (appears in {n_pos} training acts)\n"
        f"Top discriminative corpus terms: {', '.join(disc_terms[:18])}\n"
        f"Frequently co-occurring EuroVoc labels: {', '.join(co_labels[:6])}\n"
        "Short training excerpts:\n"
        + "\n".join(f"- {s[:280]}" for s in snippets[:3])
        + "\n\nReturn ONLY a strict JSON object with keys:\n"
        '{"definition": "1-sentence concise legal scope", '
        '"inclusion_cues": ["3-5 concrete legal/lexical triggers from training evidence"], '
        '"exclusion_boundaries": ["2-3 closely related confusable legal areas where this label should NOT apply"], '
        '"keywords": ["8-12 crisp discriminative legal terms"]}'
    )


def build_depl_reader_prompt(
    doc_text: str,
    retrieved_protocols: Sequence[dict[str, Any]],
    valid_vocab: Sequence[str],
    *,
    retrieval_mode: str,
) -> str:
    """Case-free DEPL-style reader prompt using Top-12 supervised editable label protocols."""
    blocks = []
    for idx, p in enumerate(retrieved_protocols, 1):
        sc_str = f" (match={p['score']:.3f})" if "score" in p else ""
        cues = "; ".join(str(x) for x in p.get("inclusion_cues", [])[:4])
        excl = "; ".join(str(x) for x in p.get("exclusion_boundaries", [])[:2])
        blocks.append(
            f"{idx}. `{p['label']}`{sc_str}\n"
            f"   - Scope: {p.get('definition', '')}\n"
            f"   - Include when: {cues}\n"
            f"   - Exclude / boundary: {excl}"
        )
    return (
        "You are an expert EU Legal Legislation (EuroVoc Taxonomy) analyst. Assign the exact set of applicable "
        "canonical labels (ranked from highest to lowest confidence, typically 3 to 7 labels) from the Valid Label Catalog.\n"
        f"Below are the Top-{len(retrieved_protocols)} candidate EuroVoc labels retrieved via {retrieval_mode} "
        "(zero raw training documents retained at inference). You may also select any other exact canonical label "
        "from the Valid Label Catalog if clearly warranted by the legal text.\n"
        'Output ONLY a single valid JSON object: {"labels": ["label_1", "label_2", ...], "reasoning": "1-sentence justification"}.\n\n'
        f"=== Valid Label Catalog ({len(valid_vocab)} labels) ===\n" + ", ".join(valid_vocab) + "\n\n"
        "=== Retrieved Top-12 Supervised Editable EuroVoc Label Protocols ===\n" + "\n".join(blocks) + "\n\n"
        f"=== Input Legal Document ===\n{doc_text[:2800]}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = load_benchmark("eurlex", max_train=12000, n_zero_eval=1000, seed=SEED)
    tr_cases = spec["train"]
    eval_cases = spec["test"][:300]
    eval_cids = [c.cid for c in eval_cases]
    valid_vocab = spec["valid_vocab"]

    # Verify exact alignment with sealed RSME v4 EUR-LEX predictions on disk!
    v4_sealed = json.loads((GEN_DIR / "archskill_v4_sealed.json").read_text(encoding="utf-8"))
    assert [r["cid"] for r in v4_sealed["records"]] == eval_cids, "EUR-LEX 300 test CID mismatch!"

    cnt = Counter(l for c in tr_cases for l in set(c.labels))
    core_set = frozenset(l for l, ct in cnt.items() if ct / max(1, len(tr_cases)) >= 0.20)

    # 1. Build strictly train-only TF-IDF prefix matrix & per-label centroids (0 test leakage!)
    st_tmp = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    for c in tr_cases:
        st_tmp.observe(c.text, c.labels, "train")
    node = build_general_node(st_tmp, [c.text for c in eval_cases])
    x_tr = node.train
    q_ev = node.q
    x_mean = np.asarray(x_tr.mean(axis=0)).ravel().astype(np.float32)

    label_to_tr_idxs: dict[str, list[int]] = {l: [] for l in valid_vocab}
    for idx, c in enumerate(tr_cases):
        for l in set(c.labels):
            if l in label_to_tr_idxs:
                label_to_tr_idxs[l].append(idx)

    # Per-label unit supervised TF-IDF centroid prototypes (100 x D, 0 raw cases at inference!)
    centroids = np.zeros((len(valid_vocab), x_tr.shape[1]), dtype=np.float32)
    induce_items: list[tuple[str, str]] = []
    for li, lab in enumerate(valid_vocab):
        idxs = label_to_tr_idxs[lab]
        if idxs:
            c_vec = np.asarray(x_tr[idxs].mean(axis=0)).ravel().astype(np.float32)
            nrm = float(np.linalg.norm(c_vec))
            centroids[li] = (c_vec / max(nrm, 1e-8)).astype(np.float32)
            diff = c_vec - x_mean
            top_ti = np.argsort(-diff)[:20]
            disc_terms = [node.words[int(t)] for t in top_ti if diff[int(t)] > 0]
            co_cnt = Counter(other for ii in idxs for other in set(tr_cases[ii].labels) if other != lab)
            co_labs = [k for k, _ in co_cnt.most_common(6)]
            pick = [idxs[0], idxs[len(idxs) // 2], idxs[-1]] if len(idxs) >= 3 else idxs
            snips = [tr_cases[ii].text for ii in pick]
        else:
            disc_terms, co_labs, snips = [lab], [], []
        induce_items.append((lab, build_depl_label_induction_prompt(lab, len(idxs), disc_terms, co_labs, snips)))

    # 2. Induce 100 supervised editable label protocols (cached cleanly on disk!)
    proto_p = OUT_DIR / "eurlex_100_supervised_depl_protocols.json"
    ds_client, _ = engine.make_workbuddy_client(OUT_DIR / "eurlex_depl_ds.sqlite", workers=args.workers, max_tokens=512)
    if proto_p.exists():
        protocols = json.loads(proto_p.read_text(encoding="utf-8"))
        print(f"[DEPL] Reusing {len(protocols)} cached supervised editable EuroVoc protocols.", flush=True)
    else:
        print("[DEPL] Inducing 100 supervised editable EuroVoc protocols from 12K train stream...", flush=True)
        raw_ind = run_parallel_llm(ds_client, induce_items, tag="depl_induce_100", workers=args.workers, max_tokens=360)
        protocols = []
        for lab in valid_vocab:
            d = raw_ind[lab].get("parsed") or {}
            protocols.append({
                "label": lab,
                "definition": str(d.get("definition") or f"EU legislation concerning {lab}.").strip(),
                "inclusion_cues": [str(x).strip() for x in (d.get("inclusion_cues") or []) if str(x).strip()][:6],
                "exclusion_boundaries": [str(x).strip() for x in (d.get("exclusion_boundaries") or []) if str(x).strip()][:4],
                "keywords": [str(x).strip() for x in (d.get("keywords") or []) if str(x).strip()][:12],
            })
        _atomic_write_json(proto_p, protocols)
        print(f"[DEPL] Saved 100 supervised editable protocols -> {proto_p}", flush=True)

    # 3a. Case-Free BM25 + TF-IDF Text Retriever over the 100 Supervised Editable Protocols (0 raw cases!)
    from rank_bm25 import BM25Okapi

    proto_texts = [
        f"{p['label']}. {p['definition']} {' '.join(p['inclusion_cues'])} {' '.join(p['keywords'])}"
        for p in protocols
    ]
    proto_toks = [list(tokenize_english(txt, max_tokens=180)) for txt in proto_texts]
    bm25 = BM25Okapi(proto_toks)
    vocab_w: dict[str, int] = {}
    for ts in proto_toks:
        for w in ts:
            if w not in vocab_w:
                vocab_w[w] = len(vocab_w)
    d_raw = csr([[vocab_w[w] for w in ts] for ts in proto_toks], max(1, len(vocab_w)))
    df_d = np.asarray((d_raw > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_d = (np.log((1.0 + len(valid_vocab)) / (1.0 + df_d)) + 1.0).astype(np.float32)
    d_unit = unit(d_raw.multiply(idf_d))

    sim_desc = np.zeros((len(eval_cases), len(valid_vocab)), dtype=np.float64)
    for qi, c in enumerate(eval_cases):
        q_toks = list(tokenize_english(c.text, max_tokens=400))
        bm_sc = np.asarray(bm25.get_scores(q_toks), dtype=np.float64)
        if bm_sc.max() > 0:
            bm_sc = bm_sc / bm_sc.max()
        q_vec = unit(csr([[vocab_w[w] for w in q_toks if w in vocab_w]], max(1, len(vocab_w))).multiply(idf_d))
        cos_sc = np.asarray((q_vec @ d_unit.T).toarray(), dtype=np.float64).ravel()
        if cos_sc.max() > 0:
            cos_sc = cos_sc / cos_sc.max()
        sim_desc[qi] = 0.5 * bm_sc + 0.5 * cos_sc
    top12_desc = rank(sim_desc, 12)

    # 3b. Case-Free Supervised Per-Label TF-IDF Centroid Prototype Retriever (100 centroids, 0 raw cases!)
    sim_proto = np.asarray(q_ev @ centroids.T, dtype=np.float64)
    top12_proto = rank(sim_proto, 12)

    golds = [c.labels for c in eval_cases]
    proto_offline_preds = [[valid_vocab[int(j)] for j in row[:5]] for row in top12_proto]
    proto_offline_sc = score_multilabel(proto_offline_preds, golds, core_labels=core_set, eval_k=5)
    print(f"[DEPL] Supervised Prototype Offline Top-5: Micro={proto_offline_sc['micro_f1']:.2f} Sample={proto_offline_sc['sample_f1']:.2f} Tail={proto_offline_sc['tail_f1']:.2f}", flush=True)

    # 4. Run BOTH supervised DEPL-style LLM arms with pre-reveal atomic seal()
    arms_spec = [
        ("depl_supervised_desc_llm", top12_desc, sim_desc, "BM25+TF-IDF matching over 100 supervised editable label protocols"),
        ("depl_supervised_proto_llm", top12_proto, sim_proto, "supervised per-label TF-IDF centroid prototypes + editable label protocols"),
    ]
    pred_maps: dict[str, list[list[str]]] = {}
    prompt_chars: dict[str, float] = {}
    for arm_name, top12_idx, sim_mat, mode_desc in arms_spec:
        seal_p = OUT_DIR / f"{arm_name}_sealed.json"
        prompt_pairs: list[tuple[str, str]] = []
        for qi, c in enumerate(eval_cases):
            cand = [{**protocols[int(ci)], "score": float(sim_mat[qi, int(ci)])} for ci in top12_idx[qi]]
            prompt_pairs.append((c.cid, build_depl_reader_prompt(c.text, cand, valid_vocab, retrieval_mode=mode_desc)))
        prompt_chars[arm_name] = round(float(np.mean([len(p) for _, p in prompt_pairs])), 1)
        if seal_p.exists():
            rec = json.loads(seal_p.read_text(encoding="utf-8"))
            pred_maps[arm_name] = [list(r["labels"]) for r in rec["records"]]
            print(f"[DEPL] Reusing sealed {arm_name} ({rec['n']} cases)", flush=True)
        else:
            raw_out = run_parallel_llm(ds_client, prompt_pairs, tag=arm_name, workers=args.workers, max_tokens=420)
            recs = []
            for cid, _ in prompt_pairs:
                r = raw_out[cid]
                parsed = r.get("parsed") or {}
                raw_l = parsed.get("labels") or parsed.get("predicted_labels") or []
                labs = canonicalize_predicted_labels(raw_l, valid_vocab, max_labels=14)
                recs.append({"cid": cid, "ok": bool(r.get("ok")) and bool(labs), "labels": labs, "reasoning": str(parsed.get("reasoning", ""))[:200]})
            sha = _atomic_write_json(seal_p, {
                "arm": arm_name,
                "n": len(recs),
                "mean_prompt_chars": prompt_chars[arm_name],
                "sealed_utc": datetime.now(timezone.utc).isoformat(),
                "records": recs,
            })
            pred_maps[arm_name] = [list(r["labels"]) for r in recs]
            print(f"[SEALED] {arm_name}: {len(recs)} cases (sha={sha[:12]})", flush=True)

    # 5. Post-seal exact paired comparison against ALL sealed EUR-LEX arms!
    arm_preds = {
        "zero_shot": [list(r["labels"]) for r in json.loads((GEN_DIR / "zero_shot_sealed.json").read_text(encoding="utf-8"))["records"]],
        "zero_train_label_desc_llm": [list(r["labels"]) for r in json.loads((EDIT_DIR / "eurlex_zero_train_label_desc_sealed.json").read_text(encoding="utf-8"))["records"]],
        "faithful_ace": [list(r["labels"]) for r in json.loads((GEN_DIR / "faithful_ace_sealed.json").read_text(encoding="utf-8"))["records"]],
        "depl_supervised_proto_offline": proto_offline_preds,
        "depl_supervised_desc_llm": pred_maps["depl_supervised_desc_llm"],
        "depl_supervised_proto_llm": pred_maps["depl_supervised_proto_llm"],
        "case_rag_5": [list(r["labels"]) for r in json.loads((GEN_DIR / "case_rag_5_sealed.json").read_text(encoding="utf-8"))["records"]],
        "direct_ridge_llm": [list(r["labels"]) for r in json.loads((RIDGE_DIR / "eurlex" / "direct_ridge_llm_sealed.json").read_text(encoding="utf-8"))["records"]],
        "archskill_v4": [list(r["labels"]) for r in v4_sealed["records"]],
    }
    scored = {k: score_multilabel(p, golds, core_labels=core_set, eval_k=5) for k, p in arm_preds.items()}

    def _paired_vs_v4(ctrl_key: str) -> dict[str, Any]:
        out = {}
        pvals = []
        for m in ("sample_f1", "tail_f1", "p@k"):
            ci = paired_bootstrap_ci(
                [r[m] for r in scored["archskill_v4"]["per_case"]],
                [r[m] for r in scored[ctrl_key]["per_case"]],
                n_boot=5000,
                seed=42,
            )
            out[m] = ci
            pvals.append(ci["p_value"])
        for m, ph in zip(("sample_f1", "tail_f1", "p@k"), _holm_bonferroni(pvals)):
            out[m]["p_holm"] = ph
        return out

    paired = {
        "v4_vs_depl_supervised_desc": _paired_vs_v4("depl_supervised_desc_llm"),
        "v4_vs_depl_supervised_proto": _paired_vs_v4("depl_supervised_proto_llm"),
        "depl_proto_vs_zero_train_desc": {
            m: paired_bootstrap_ci(
                [r[m] for r in scored["depl_supervised_proto_llm"]["per_case"]],
                [r[m] for r in scored["zero_train_label_desc_llm"]["per_case"]],
                n_boot=5000,
                seed=42,
            )
            for m in ("sample_f1", "tail_f1", "p@k")
        },
    }

    proto_bytes_mb = round((centroids.astype(np.float16).nbytes + proto_p.stat().st_size) / (1024 * 1024), 2)
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_test": len(eval_cases),
        "n_train_supervised": len(tr_cases),
        "n_protocols": len(protocols),
        "depl_proto_plus_protocols_mb": proto_bytes_mb,
        "prompt_chars_mean": prompt_chars,
        "arms": {k: {m: scored[k][m] for m in ("micro_f1", "sample_f1", "tail_f1", "p@k")} for k in arm_preds},
        "paired": paired,
    }
    _atomic_write_json(OUT_DIR.parent / "eurlex_depl_rebuttal.json", summary)

    lines = [
        "# Tier-2 Optional Bonus: EUR-LEX Supervised Case-Free DEPL-Style Baseline (`n=300` Official Test)",
        "",
        f"> Identical `N=12,000` EUR-LEX training stream & `n=300` official test split. 100 supervised editable EuroVoc label protocols + 100 unit train centroids induced strictly from train (`{proto_bytes_mb} MB`, 0 raw docs retained at inference). Elapsed: {summary['elapsed_sec']}s.",
        "",
        "| Arm | Supervision & Case-Free Structure | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    desc_map = {
        "zero_shot": "0 train (catalog only)",
        "zero_train_label_desc_llm": "0 train (100 zero-train EuroVoc defs)",
        "faithful_ace": "12K stream (50 flat bullets)",
        "depl_supervised_proto_offline": "12K train (100 per-label centroids Top-5)",
        "depl_supervised_desc_llm": "12K train (100 supervised editable protocols, text-retrieved)",
        "depl_supervised_proto_llm": "12K train (100 supervised centroids + editable protocols)",
        "case_rag_5": "12K raw documents (NOT case-free)",
        "direct_ridge_llm": "12K train (78 MB Ridge matrix)",
        "archskill_v4": "**12K train (355 compositional multi-label skill cards)**",
    }
    for k in (
        "zero_shot",
        "zero_train_label_desc_llm",
        "faithful_ace",
        "depl_supervised_proto_offline",
        "depl_supervised_desc_llm",
        "depl_supervised_proto_llm",
        "case_rag_5",
        "direct_ridge_llm",
        "archskill_v4",
    ):
        s = scored[k]
        b_tag = "**" if k in ("archskill_v4", "depl_supervised_proto_llm", "depl_supervised_desc_llm") else ""
        lines.append(
            f"| {b_tag}`{k}`{b_tag} | {desc_map[k]} | {b_tag}{s['micro_f1']:.2f}{b_tag} | "
            f"{b_tag}{s['sample_f1']:.2f}{b_tag} | {b_tag}{s['tail_f1']:.2f}{b_tag} | {b_tag}{s['p@k']:.2f}{b_tag} |"
        )
    lines.append("")
    for tag, label in (
        ("v4_vs_depl_supervised_desc", "`ArchSkill v4 (RSME)` − `DEPL Supervised Text-Retrieved`"),
        ("v4_vs_depl_supervised_proto", "`ArchSkill v4 (RSME)` − `DEPL Supervised Prototype-Retrieved`"),
    ):
        p = paired[tag]
        lines.append(
            f"- **{label}**: "
            f"`Sample-F1 {p['sample_f1']['delta']:+.2f}pp [{p['sample_f1']['ci_lo']:+.2f}, {p['sample_f1']['ci_hi']:+.2f}] (p_holm={p['sample_f1']['p_holm']:.4f})` | "
            f"`Tail-F1 {p['tail_f1']['delta']:+.2f}pp (p_holm={p['tail_f1']['p_holm']:.4f})` | "
            f"`P@5 {p['p@k']['delta']:+.2f}pp (p_holm={p['p@k']['p_holm']:.4f})`"
        )
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "eurlex_depl_rebuttal.md").write_text(md, encoding="utf-8")
    print(f"\n[EUR-LEX DEPL DONE] Report -> {OUT_DIR.parent / 'eurlex_depl_rebuttal.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
