"""Cross-Domain Head-to-Head: Direct Supervised TF-IDF Ridge -> Frozen LLM (`A1`) vs. Sealed RSME.

Evaluates the strongest fair Direct Supervised TF-IDF Ridge numerical baseline
(`direct_ridge_llm`: full D x V_Y Ridge X_t -> Y_c + y_bar AND X_t -> Z_t top-K
predicted labels + calibrated scores + empirical frequencies + active lexical weights,
ZERO Markdown skill-card prose, exact same legal catalog & frozen DeepSeek-V4.1-Flash)
head-to-head against our already-sealed ArchSkill v4 (RSME) predictions on all 3
cross-domain English benchmarks (n=300 official test each):
  1. FiNER-139        (US-GAAP Financial XBRL, 139 classes — fine-grained semantic disambiguation)
  2. DDXPlus          (Western Clinical Differential Diagnosis, 49 pathologies — imbalanced long-tail)
  3. LexGLUE EUR-LEX  (EU Statutory Law, 100 EuroVoc concepts — long statutory multi-label)

All predictions are atomically `seal()`-ed before reading any test gold label.
Outputs saved to `runs/scaling_v4/v4_6_ridge_stress/crossdomain_ridge_vs_rsme.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter
import hashlib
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

from archskill_scaling import SEED, rank
from archskill_v4 import _solve_centered_projection
from rskill.s2 import engine
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    canonicalize_predicted_labels,
    paired_bootstrap_ci,
    score_multilabel,
    score_singlelabel,
)
from run_v4_generalization import _atomic_write_json, _holm_bonferroni, load_benchmark, run_parallel_llm

GEN_DIR = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"
OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress"


def build_general_direct_ridge_prompt(
    *,
    domain_name: str,
    task_type: str,
    target_k: int,
    query_text: str,
    top_label_stats: Sequence[dict[str, Any]],
    active_token_weights: Sequence[dict[str, Any]],
    valid_vocab: Sequence[str],
) -> str:
    """Fair, strong Direct Supervised TF-IDF Ridge -> Frozen LLM prompt (ZERO card prose)."""
    material = {
        "domain": domain_name,
        "query_text": query_text[:3200],
        "direct_ridge_label_predictions": list(top_label_stats),
        "active_lexical_token_ridge_weights": list(active_token_weights),
        "valid_label_catalog": list(valid_vocab),
    }
    if task_type == "single_label":
        task_inst = (
            f"You are an expert annotator for {domain_name}. Classify the marked target span `[...]` in `query_text` "
            "into the exact valid label from `valid_label_catalog`.\n"
            "You are given statistical predictions from a supervised full-vocabulary TF-IDF Ridge linear model fitted on "
            "the full training stream (`ridge_p`: binary ridge probability estimate, `ridge_z`: IDF-weighted ridge score, "
            "`train_freq_pct`: corpus prevalence, plus top active lexical n-gram weights).\n"
            "Use both the query context and these statistical scores to output the single best label first (and optionally "
            "one strong runner-up as 2nd item). Every label MUST exactly match `valid_label_catalog`.\n"
            'Return ONLY a strict JSON object: {"labels":["BestLabel","RunnerUpLabel"],"reasoning":"brief rationale"}.'
        )
    else:
        min_k = 1 if target_k <= 2 else 3
        task_inst = (
            f"You are an expert annotator for {domain_name}. Assign the applicable set of labels (typically {min_k} to "
            f"{target_k + 2} labels, ranked from most confident to least confident) from `valid_label_catalog`.\n"
            "You are given statistical predictions from a supervised full-vocabulary TF-IDF Ridge linear model fitted on "
            "the full training stream (`ridge_p`: binary ridge probability estimate, `ridge_z`: IDF-weighted ridge score, "
            "`train_freq_pct`: corpus prevalence, `group`: head>=20% vs tail<20%, plus top active lexical n-gram weights).\n"
            "Use both the query text and these statistical scores to select the accurate label set (including relevant "
            "rare/tail labels supported by the text). Every label MUST exactly match `valid_label_catalog`.\n"
            'Return ONLY a strict JSON object: {"labels":["Label1","Label2",...],"reasoning":"brief rationale"}.'
        )
    return (
        task_inst
        + "\nInput JSON:\n"
        + json.dumps(material, ensure_ascii=False, separators=(",", ":"))
    )


def run_one_benchmark(bench_name: str, *, workers: int = 32) -> dict[str, Any]:
    print(f"\n=== [CROSS-DOMAIN RIDGE STRESS: {bench_name.upper()}] ===", flush=True)
    spec = load_benchmark(bench_name, max_train=12000, n_zero_eval=1000, seed=SEED)
    train_cases = spec["train"]
    test_cases = spec["test"]
    task_type = spec["task_type"]
    target_k = spec["target_k"]
    valid_vocab = spec["valid_vocab"]
    domain_name = spec["domain_name"]
    eval_cases = test_cases[:300]
    eval_cids = [c.cid for c in eval_cases]

    # Verify exact alignment with sealed archskill_v4 predictions on disk
    v4_sealed_path = GEN_DIR / bench_name / "archskill_v4_sealed.json"
    v4_sealed = json.loads(v4_sealed_path.read_text(encoding="utf-8"))
    if [r["cid"] for r in v4_sealed["records"]] != eval_cids:
        raise RuntimeError(f"CID mismatch between load_benchmark and {v4_sealed_path}")

    # Load all existing sealed arms for complete comparison
    existing_arms: dict[str, list[list[str]]] = {}
    for arm in ("zero_shot", "faithful_ace", "reasoning_bank", "expel", "case_rag_5", "archskill_v2", "archskill_v4"):
        p = GEN_DIR / bench_name / f"{arm}_sealed.json"
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            existing_arms[arm] = [list(r["labels"]) for r in obj["records"]]

    # Build exact prefix TF-IDF node (matching run_v4_generalization.py checkpoint flushes!)
    stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    cur = 0
    for ckpt in spec["checkpoints"]:
        for c in train_cases[cur:ckpt]:
            stream.observe(c.text, c.labels, "train")
        cur = ckpt
        stream.flush_pool()
    node = build_general_node(stream, [c.text for c in eval_cases])

    # Fit exact full-vocabulary Direct Supervised TF-IDF Ridge (X_t -> Y_c + y_bar AND X_t -> Z_t)
    t_fit = time.time()
    n_tr, d_eff = node.train.shape
    v_y = len(node.vocab)
    y_raw = node.y.toarray().astype(np.float32)
    y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)
    z_raw = node.z.toarray().astype(np.float32)

    a1 = _solve_centered_projection(node.train, np.ones((n_tr, 1), dtype=np.float32), lam=1.0)
    active_f = np.unique(node.q.indices)
    f_to_loc = {int(col): i for i, col in enumerate(active_f)}
    p_yc_act = np.zeros((len(active_f), v_y), dtype=np.float32)
    sc_y = np.zeros((len(eval_cases), v_y), dtype=np.float64)
    sc_z = np.zeros((len(eval_cases), v_y), dtype=np.float64)

    for c0 in range(0, v_y, 64):
        c1 = min(v_y, c0 + 64)
        p_y_ch = _solve_centered_projection(node.train, y_raw[:, c0:c1], lam=1.0)
        p_yc_ch = p_y_ch - (a1 @ y_mean[:, c0:c1].astype(np.float32))
        sc_y[:, c0:c1] = np.asarray(node.q @ p_yc_ch, dtype=np.float64) + y_mean[:, c0:c1]
        p_yc_act[:, c0:c1] = p_yc_ch[active_f]

        p_z_ch = _solve_centered_projection(node.train, z_raw[:, c0:c1], lam=1.0)
        sc_z[:, c0:c1] = np.asarray(node.q @ p_z_ch, dtype=np.float64)
    fit_sec = round(time.time() - t_fit, 2)
    print(f"  [{bench_name}] Full Direct Ridge (D={d_eff}, V_Y={v_y}) solved in {fit_sec}s", flush=True)

    # Offline Direct Ridge predictions (exact same 300 cases)
    eval_k_off = target_k if task_type == "multi_label" else 2
    off_cols_y = rank(sc_y, min(eval_k_off, v_y))
    off_cols_z = rank(sc_z, min(eval_k_off, v_y))
    preds_off_y = [[node.vocab[int(c)] for c in row] for row in off_cols_y]
    preds_off_z = [[node.vocab[int(c)] for c in row] for row in off_cols_z]

    # Build A1 (Direct Ridge -> Frozen LLM) prompts strictly blind to test gold!
    top_n_show = 15 if task_type == "single_label" else 20
    top_cols = rank(sc_y, min(top_n_show, v_y))
    freq_vec = y_mean.ravel()
    prompts: list[tuple[str, str]] = []
    for i, case in enumerate(eval_cases):
        cols = [int(c) for c in top_cols[i]]
        lstats = []
        for rk, col in enumerate(cols, 1):
            fp = float(freq_vec[col])
            entry: dict[str, Any] = {
                "rank": rk,
                "label": node.vocab[col],
                "ridge_p": round(float(sc_y[i, col]), 4),
                "ridge_z": round(float(sc_z[i, col]), 4),
                "train_freq_pct": round(fp * 100.0, 2),
            }
            if task_type == "multi_label":
                entry["group"] = "head>=20%" if fp >= 0.20 else "tail<20%"
            lstats.append(entry)

        # Top-10 active lexical tokens contributing positively to top-8 predicted labels
        q_row = node.q[i]
        t8 = cols[:8]
        tok_stats = []
        if q_row.nnz > 0:
            f_idx = q_row.indices
            f_val = q_row.data.astype(np.float64)
            loc = np.asarray([f_to_loc[int(c)] for c in f_idx], dtype=np.int32)
            cmat = p_yc_act[loc][:, t8].astype(np.float64) * f_val[:, None]
            tot_pos = np.maximum(cmat, 0.0).sum(axis=1)
            best_pos = np.argsort(-tot_pos, kind="stable")[:10]
            for pos in best_pos:
                if tot_pos[pos] <= 0.0:
                    continue
                tok = node.words[int(f_idx[pos])] if int(f_idx[pos]) < len(node.words) else ""
                if len(tok) < 2:
                    continue
                h_ord = np.argsort(-cmat[pos], kind="stable")[:3]
                linked = [f"{node.vocab[t8[int(k)]]}({cmat[pos, int(k)]:+.3f})" for k in h_ord if cmat[pos, int(k)] > 0.0]
                if linked:
                    tok_stats.append({"token": tok, "top_label_weights": linked})

        prompts.append((
            case.cid,
            build_general_direct_ridge_prompt(
                domain_name=domain_name,
                task_type=task_type,
                target_k=target_k,
                query_text=case.text,
                top_label_stats=lstats,
                active_token_weights=tok_stats,
                valid_vocab=valid_vocab,
            ),
        ))

    mean_prompt_chars = round(float(np.mean([len(p) for _, p in prompts])), 1)
    b_out = OUT_DIR / bench_name
    b_out.mkdir(parents=True, exist_ok=True)
    sealed_path = b_out / "direct_ridge_llm_sealed.json"

    if sealed_path.exists():
        sealed_obj = json.loads(sealed_path.read_text(encoding="utf-8"))
        print(f"  [{bench_name}] Reusing sealed direct_ridge_llm ({sealed_obj['n']} cases)", flush=True)
    else:
        client, _ = engine.make_workbuddy_client(b_out / "cache_ridge_llm.sqlite", workers=workers, max_tokens=420)
        try:
            raw_res = run_parallel_llm(client, prompts, tag=f"{bench_name}_direct_ridge_llm", workers=workers, max_tokens=420)
        finally:
            client.close()

        records = []
        for cid, _ in prompts:
            r = raw_res.get(cid, {})
            parsed = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
            raw_labs = parsed.get("labels", [])
            if isinstance(raw_labs, str):
                raw_labs = [raw_labs]
            clean_labs = canonicalize_predicted_labels(raw_labs, valid_vocab, max_labels=(2 if task_type == "single_label" else max(12, target_k + 6)))
            records.append({
                "cid": cid,
                "ok": bool(r.get("ok")) and bool(clean_labs),
                "labels": clean_labs,
                "reasoning": str(parsed.get("reasoning", ""))[:240],
            })
        sealed_obj = {
            "benchmark": bench_name,
            "arm": "direct_ridge_llm",
            "n": len(records),
            "mean_prompt_chars": mean_prompt_chars,
            "records": records,
        }
        sha = _atomic_write_json(sealed_path, sealed_obj)
        print(f"  [SEALED] {bench_name}/direct_ridge_llm: {len(records)} cases (sha={sha[:12]})", flush=True)

    # POST-SEAL SCORING ONLY
    eval_golds = [c.labels for c in eval_cases]
    tr_freq = Counter(lab for c in train_cases for lab in c.labels)
    core_labels = frozenset(k for k, v in tr_freq.items() if v / max(1, len(train_cases)) >= 0.20)

    all_arms = {
        "direct_ridge_offline_y": preds_off_y,
        "direct_ridge_offline_z": preds_off_z,
        "direct_ridge_llm": [list(r["labels"]) for r in sealed_obj["records"]],
        **existing_arms,
    }

    scored: dict[str, Any] = {}
    per_case: dict[str, list[dict[str, float]]] = {}
    for arm_name, preds in all_arms.items():
        if task_type == "single_label":
            sc = score_singlelabel(preds, eval_golds)
        else:
            sc = score_multilabel(preds, eval_golds, core_labels=core_labels, eval_k=5)
        scored[arm_name] = {k: v for k, v in sc.items() if k != "per_case"}
        per_case[arm_name] = sc["per_case"]

    # Paired bootstrap: archskill_v4 vs direct_ridge_llm AND vs direct_ridge_offline_y / z
    m_keys = ("acc@1", "recall@2") if task_type == "single_label" else ("sample_f1", "tail_f1", "p@k")
    paired = {}
    for comp in ("direct_ridge_llm", "direct_ridge_offline_y", "direct_ridge_offline_z"):
        pm = {}
        for mk in m_keys:
            pm[mk] = paired_bootstrap_ci([x[mk] for x in per_case["archskill_v4"]], [x[mk] for x in per_case[comp]])
        ph = _holm_bonferroni([pm[mk]["p_value"] for mk in m_keys])
        for mk, pval in zip(m_keys, ph):
            pm[mk]["p_holm"] = pval
        paired[f"v4_vs_{comp}"] = pm

    pk = "acc@1" if task_type == "single_label" else "sample_f1"
    print(
        f"  [{bench_name} RESULT] RSME={scored['archskill_v4'][pk]:.2f} | "
        f"DirectRidge-LLM={scored['direct_ridge_llm'][pk]:.2f} | "
        f"DirectRidge-Off(Y)={scored['direct_ridge_offline_y'][pk]:.2f} | "
        f"Delta(RSME - RidgeLLM)={paired['v4_vs_direct_ridge_llm'][pk]['delta']:+.2f}pp (p_holm={paired['v4_vs_direct_ridge_llm'][pk]['p_holm']:.4f})",
        flush=True,
    )

    return {
        "benchmark": bench_name,
        "task_type": task_type,
        "n_eval": len(eval_cases),
        "ridge_fit_sec": fit_sec,
        "ridge_p_mb_f32": round(d_eff * v_y * 4 / (1024.0 * 1024.0), 2),
        "direct_ridge_llm_prompt_chars": mean_prompt_chars,
        "direct_ridge_llm_ok_rate": round(100.0 * sum(1 for r in sealed_obj["records"] if r["ok"]) / len(eval_cases), 2),
        "metrics": scored,
        "paired_v4": paired,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", default="finer,ddxplus,eurlex,aegis2,chemprot")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench_list = [x.strip() for x in args.benchmarks.split(",") if x.strip()]
    results = [run_one_benchmark(b, workers=args.workers) for b in bench_list]

    payload = {
        "protocol": "crossdomain_direct_ridge_llm_vs_rsme",
        "model": "workbuddy-ai/deepseek-v4.1-flash",
        "elapsed_sec": round(time.time() - t0, 2),
        "benchmarks": results,
    }
    engine.atomic_write_json(OUT_DIR / "crossdomain_ridge_vs_rsme.json", payload)

    lines = [
        "# Cross-Domain Head-to-Head: Direct Supervised TF-IDF Ridge (`A1`) vs. ArchSkill v4 (RSME)",
        "",
        f"> Frozen `DeepSeek-V4.1-Flash` (`n=300` official test per benchmark, identical `valid_vocab`, pre-reveal `seal()`, 5,000-resample paired bootstrap + Holm-Bonferroni).",
        "",
        "| Benchmark | Offline `Direct Ridge (X→Y)` | Offline `Direct Ridge (X→Z)` | **`A1: Direct Ridge → LLM`** | **`ArchSkill v4 (RSME)`** | **`RSME − DirectRidge-LLM` (`p_holm`)** | **`RSME − DirectRidge-Off(Y)` (`p_holm`)** |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        ms = r["metrics"]
        pv_l = r["paired_v4"]["v4_vs_direct_ridge_llm"]
        pv_o = r["paired_v4"]["v4_vs_direct_ridge_offline_y"]
        if r["task_type"] == "single_label":
            fmt = lambda k: f"{ms[k]['acc@1']:.2f} Acc / {ms[k]['macro_f1']:.2f} MF1 / {ms[k]['recall@2']:.2f} R@2"
            dl = f"`{pv_l['acc@1']['delta']:+.2f}` Acc / `{pv_l['recall@2']['delta']:+.2f}` R@2 (p={pv_l['acc@1']['p_holm']:.4f})"
            do = f"`{pv_o['acc@1']['delta']:+.2f}` Acc / `{pv_o['recall@2']['delta']:+.2f}` R@2 (p={pv_o['acc@1']['p_holm']:.4f})"
        else:
            fmt = lambda k: f"{ms[k]['sample_f1']:.2f} SF1 / {ms[k]['tail_f1']:.2f} Tail / {ms[k]['p@k']:.2f} P@5"
            dl = f"`{pv_l['sample_f1']['delta']:+.2f}` SF1 / `{pv_l['tail_f1']['delta']:+.2f}` Tail / `{pv_l['p@k']['delta']:+.2f}` P@5 (p={pv_l['sample_f1']['p_holm']:.4f}, Tail p={pv_l['tail_f1']['p_holm']:.4f})"
            do = f"`{pv_o['sample_f1']['delta']:+.2f}` SF1 / `{pv_o['tail_f1']['delta']:+.2f}` Tail (Tail p={pv_o['tail_f1']['p_holm']:.4f})"
        lines.append(
            f"| **{r['benchmark']}** | {fmt('direct_ridge_offline_y')} | {fmt('direct_ridge_offline_z')} "
            f"| {fmt('direct_ridge_llm')} | **{fmt('archskill_v4')}** | {dl} | {do} |"
        )

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "crossdomain_ridge_vs_rsme.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
