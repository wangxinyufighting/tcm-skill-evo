"""Cluster-Level Paired Bootstrap (B=10,000) + Joint Holm-Bonferroni Significance Evaluator.

Reads `dev_predictions.jsonl` (or `test_predictions.jsonl`) from completed Evo-v8 runs
(strictly offline, zero API calls) and computes paired cluster-bootstrap 95% CIs,
two-sided p-values, and Joint Holm-Bonferroni FWER-adjusted p-values at the
patient / document / sentence cluster level.

Statistical Invariants (Audited v8.8-final):
  1. Multi-seed Macro-F1 uses a `(n_clusters, n_seeds, k)` confusion tensor: each bootstrap
     cluster resample computes Macro-F1 **per seed first**, then averages across seeds so the
     point estimate matches the main-table multi-seed Macro-F1 mean identically (`0.00pp` drift).
  2. Multi-seed GZSL Harmonic Mean `H` groups by unique `(is_seen, cluster_id)` patient clusters
     into `(n_unique_clusters, n_seeds)` matrices before cluster resampling, eliminating any
     3x cross-seed pseudo-replication.
  3. All CIs estimate uncertainty over the test-cluster population for the fixed set of realized
     stream-order seeds (always reported alongside per-seed acceptance counts).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def _load_jsonl(path: Path, *, seed_tag: str | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if seed_tag is not None:
        for r in out:
            r["seed"] = seed_tag
    return out


def cluster_paired_bootstrap_f1(
    rows: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
    labels: list[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    chunk_size: int = 1000,
) -> dict[str, Any]:
    """Paired cluster-level bootstrap for multi-seed mean Macro-F1(arm_a) - Macro-F1(arm_b).

    Computes per-seed Macro-F1 first on each cluster resample, then averages across seeds,
    matching the exact main-table multi-seed mean estimator with zero cross-seed pseudo-replication.
    """
    seeds = sorted({str(r.get("seed", "s0")) for r in rows})
    s2i = {s: i for i, s in enumerate(seeds)}
    n_s = len(seeds)

    by_cl: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        cl = str(r.get("cluster_id") or r.get("cid") or r.get("pair_id"))
        by_cl[cl].append(r)
    cl_keys = sorted(by_cl.keys())
    n_c = len(cl_keys)

    l2i = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    ca_tp = np.zeros((n_c, n_s, k), dtype=np.int32)
    ca_fp = np.zeros((n_c, n_s, k), dtype=np.int32)
    ca_fn = np.zeros((n_c, n_s, k), dtype=np.int32)
    cb_tp = np.zeros((n_c, n_s, k), dtype=np.int32)
    cb_fp = np.zeros((n_c, n_s, k), dtype=np.int32)
    cb_fn = np.zeros((n_c, n_s, k), dtype=np.int32)

    for ci, ck in enumerate(cl_keys):
        for r in by_cl[ck]:
            si = s2i[str(r.get("seed", "s0"))]
            gi = l2i.get(str(r["gold"]), -1)
            ai = l2i.get(str(r[arm_a]), -1)
            bi = l2i.get(str(r[arm_b]), -1)
            if gi >= 0:
                if ai == gi:
                    ca_tp[ci, si, gi] += 1
                else:
                    ca_fn[ci, si, gi] += 1
                    if ai >= 0:
                        ca_fp[ci, si, ai] += 1
                if bi == gi:
                    cb_tp[ci, si, gi] += 1
                else:
                    cb_fn[ci, si, gi] += 1
                    if bi >= 0:
                        cb_fp[ci, si, bi] += 1

    def _mean_seed_f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
        # tp/fp/fn shape: (..., n_s, k) -> Macro-F1 per seed -> mean over seeds
        denom = 2 * tp + fp + fn
        f1_per_c = np.where(denom > 0, (2.0 * tp) / np.maximum(denom, 1), 0.0)
        return f1_per_c.mean(axis=-1).mean(axis=-1) * 100.0

    obs_a = float(_mean_seed_f1(ca_tp.sum(axis=0), ca_fp.sum(axis=0), ca_fn.sum(axis=0)))
    obs_b = float(_mean_seed_f1(cb_tp.sum(axis=0), cb_fp.sum(axis=0), cb_fn.sum(axis=0)))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        bsz = min(chunk_size, n_boot - start)
        idx = rng.integers(0, n_c, size=(bsz, n_c))
        fa = _mean_seed_f1(ca_tp[idx].sum(axis=1), ca_fp[idx].sum(axis=1), ca_fn[idx].sum(axis=1))
        fb = _mean_seed_f1(cb_tp[idx].sum(axis=1), cb_fp[idx].sum(axis=1), cb_fn[idx].sum(axis=1))
        diffs[start : start + bsz] = fa - fb

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / (n_boot + 1)))
    return {
        "n_cases": len(rows),
        "n_clusters": n_c,
        "n_seeds": n_s,
        "score_a": round(obs_a, 2),
        "score_b": round(obs_b, 2),
        "delta": round(obs_diff, 2),
        "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_raw": round(p_two, 5),
    }


def cluster_paired_bootstrap_gzsl_h(
    rows: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    chunk_size: int = 1000,
) -> dict[str, Any]:
    """Paired patient-cluster bootstrap for multi-seed mean TCM-SD GZSL Harmonic Mean H.

    Groups rows by unique `(is_seen, cluster_id)` patient clusters into `(n_unique_clusters, n_seeds)`
    arrays so 3-seed pooling NEVER causes 3x pseudo-replication of the same test patient.
    """
    seeds = sorted({str(r.get("seed", "s0")) for r in rows})
    s2i = {s: i for i, s in enumerate(seeds)}
    n_s = len(seeds)

    def _build_mat(subset: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, int]:
        by_cl: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for idx_r, r in enumerate(subset):
            cl = str(r.get("cluster_id") or r.get("user_id") or r.get("case_id") or r.get("cid") or f"row_{idx_r}")
            by_cl[cl].append(r)
        cl_keys = sorted(by_cl.keys())
        n_c = len(cl_keys)
        mat_a = np.zeros((n_c, n_s), dtype=np.float64)
        mat_b = np.zeros((n_c, n_s), dtype=np.float64)
        cnt = np.zeros((n_c, n_s), dtype=np.float64)
        for ci, ck in enumerate(cl_keys):
            for r in by_cl[ck]:
                si = s2i[str(r.get("seed", "s0"))]
                mat_a[ci, si] += float(int(r[arm_a]))
                mat_b[ci, si] += float(int(r[arm_b]))
                cnt[ci, si] += 1.0
        mat_a = np.where(cnt > 0, mat_a / np.maximum(cnt, 1.0), 0.0)
        mat_b = np.where(cnt > 0, mat_b / np.maximum(cnt, 1.0), 0.0)
        return mat_a, mat_b, n_c

    seen_rows = [r for r in rows if bool(r["is_seen"])]
    unseen_rows = [r for r in rows if not bool(r["is_seen"])]
    sa, sb, n_cs = _build_mat(seen_rows)
    ua, ub, n_cu = _build_mat(unseen_rows)

    def _mean_seed_h(s_mat: np.ndarray, u_mat: np.ndarray) -> np.ndarray:
        # s_mat / u_mat shape: (..., n_clusters, n_s) -> mean over clusters -> H per seed -> mean over seeds
        ms = s_mat.mean(axis=-2)
        mu = u_mat.mean(axis=-2)
        den = ms + mu
        h_per_s = np.where(den > 0, (2.0 * ms * mu) / np.maximum(den, 1e-12), 0.0)
        return h_per_s.mean(axis=-1) * 100.0

    obs_a = float(_mean_seed_h(sa, ua))
    obs_b = float(_mean_seed_h(sb, ub))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk_size):
        bsz = min(chunk_size, n_boot - start)
        bs = rng.integers(0, n_cs, size=(bsz, n_cs))
        bu = rng.integers(0, n_cu, size=(bsz, n_cu))
        ha = _mean_seed_h(sa[bs], ua[bu])
        hb = _mean_seed_h(sb[bs], ub[bu])
        diffs[start : start + bsz] = ha - hb

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / (n_boot + 1)))
    return {
        "n_cases": len(rows),
        "n_clusters": n_cs + n_cu,
        "n_seen_clusters": n_cs,
        "n_unseen_clusters": n_cu,
        "n_seeds": n_s,
        "score_a": round(obs_a, 2),
        "score_b": round(obs_b, 2),
        "delta": round(obs_diff, 2),
        "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "p_raw": round(p_two, 5),
    }


def apply_holm_bonferroni(contrasts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply exact Holm-Bonferroni FWER step-down correction across a family of contrasts."""
    m = len(contrasts)
    order = sorted(range(m), key=lambda i: contrasts[i]["p_raw"])
    running_max = 0.0
    out = [dict(c) for c in contrasts]
    for rank, idx in enumerate(order):
        adj = min(1.0, contrasts[idx]["p_raw"] * (m - rank))
        running_max = max(running_max, adj)
        out[idx]["p_holm"] = round(running_max, 5)
    return out


def main() -> None:
    primary: list[dict[str, Any]] = []
    secondary: list[dict[str, Any]] = []
    trec_labels = ["not relevant", "possibly relevant", "definitely relevant"]
    cnli_labels = ["Entailment", "Contradiction", "NotMentioned"]

    # ------------------------------------------------------------------
    # A. Pre-Registered Primary Contrast Family (Joint Holm-Bonferroni)
    # ------------------------------------------------------------------
    cnli_pooled: list[dict[str, Any]] = []
    for s_tag in ("s42", "s1024", "s2025"):
        cnli_pooled.extend(_load_jsonl(RUNS / f"v8_pilot_contractnli_{s_tag}/dev_predictions.jsonl", seed_tag=s_tag))
    if len(cnli_pooled) >= 680:
        for lbl_b, arm_b in [("Seed", "pred_seed"), ("RAG", "pred_case_rag"), ("ACE", "pred_ace"), ("HtT", "pred_htt")]:
            st = cluster_paired_bootstrap_f1(cnli_pooled, "pred_evolved_ebh", arm_b, cnli_labels)
            primary.append({"contrast": f"ContractNLI_DS_3Seed (eBH vs {lbl_b})", "seeds_accepted": "3/3", **st})

    # ContractNLI Ours(s42) vs Official dspy.GEPA (paired on exact same 20 unseen NDAs)
    cnli_s42 = _load_jsonl(RUNS / "v8_pilot_contractnli_s42/dev_predictions.jsonl", seed_tag="s42")
    gepa_cnli = _load_jsonl(RUNS / "v8_gepa_contractnli/dev_predictions.jsonl", seed_tag="s42")
    if cnli_s42 and gepa_cnli and len(cnli_s42) == len(gepa_cnli):
        gepa_by_id = {r["pair_id"]: r for r in gepa_cnli}
        merged_g = [{**r, "pred_gepa_real": gepa_by_id[r["pair_id"]]["pred_gepa_real"]} for r in cnli_s42 if r["pair_id"] in gepa_by_id]
        if merged_g:
            st = cluster_paired_bootstrap_f1(merged_g, "pred_evolved_ebh", "pred_gepa_real", cnli_labels)
            primary.append({"contrast": "ContractNLI_DS_s42 (eBH vs dspy.GEPA)", "seeds_accepted": "1/1", **st})

    # ContractNLI Qwen4-35B-A3B cross-family
    cnli_q4 = _load_jsonl(RUNS / "v8_pilot_contractnli_qwen4/dev_predictions.jsonl", seed_tag="s42")
    if cnli_q4:
        for lbl_b, arm_b in [("Seed", "pred_seed"), ("RAG", "pred_case_rag"), ("ACE", "pred_ace")]:
            st = cluster_paired_bootstrap_f1(cnli_q4, "pred_evolved_ebh", arm_b, cnli_labels)
            primary.append({"contrast": f"ContractNLI_Qwen4 (eBH vs {lbl_b})", "seeds_accepted": "1/1", **st})

    # TREC CT P0-2 Strict Patient-Cluster Isolation
    trec_pooled: list[dict[str, Any]] = []
    for s_tag in ("s42", "s1024", "s2025"):
        trec_pooled.extend(_load_jsonl(RUNS / f"v8_p0_trec_ct_ds_{s_tag}/dev_predictions.jsonl", seed_tag=s_tag))
    if len(trec_pooled) >= 300:
        st = cluster_paired_bootstrap_f1(trec_pooled, "pred_evolved_ebh", "pred_seed", trec_labels)
        primary.append({"contrast": "TREC_CT_DS_3Seed_P02 (eBH vs Seed)", "seeds_accepted": "1/3", **st})

    trec_q4 = _load_jsonl(RUNS / "v8_p0_trec_ct_qwen4/dev_predictions.jsonl", seed_tag="s42")
    if trec_q4:
        st = cluster_paired_bootstrap_f1(trec_q4, "pred_evolved_ebh", "pred_seed", trec_labels)
        primary.append({"contrast": "TREC_CT_Qwen4_P02 (eBH vs Seed)", "seeds_accepted": "1/1", **st})

    # TCM-SD Qwen4-35B-A3B
    tcm_q4 = _load_jsonl(RUNS / "v8_p0_tcmsd_qwen4/dev_predictions.jsonl", seed_tag="s42")
    if tcm_q4:
        st = cluster_paired_bootstrap_gzsl_h(tcm_q4, "fg_evo_ebh_alpha", "fg_seed_alpha")
        primary.append({"contrast": "TCM_SD_Qwen4 (eBH vs Seed)", "seeds_accepted": "1/1", **st})
        st2 = cluster_paired_bootstrap_gzsl_h(tcm_q4, "fg_evo_ebh_alpha", "case_rag_alpha")
        secondary.append({"contrast": "TCM_SD_Qwen4 (eBH vs RAG)", "seeds_accepted": "1/1", **st2})

    # ------------------------------------------------------------------
    # B. Secondary Per-Seed Diagnostic Breakdowns
    # ------------------------------------------------------------------
    for name, rel, s_tag, labels, a, b in [
        ("ContractNLI_DS_s42 (eBH vs Seed)", "v8_pilot_contractnli_s42/dev_predictions.jsonl", "s42", cnli_labels, "pred_evolved_ebh", "pred_seed"),
        ("ContractNLI_DS_s42 (eBH vs RAG)", "v8_pilot_contractnli_s42/dev_predictions.jsonl", "s42", cnli_labels, "pred_evolved_ebh", "pred_case_rag"),
        ("ContractNLI_DS_s42 (eBH vs ACE)", "v8_pilot_contractnli_s42/dev_predictions.jsonl", "s42", cnli_labels, "pred_evolved_ebh", "pred_ace"),
        ("ContractNLI_DS_s1024 (eBH vs Seed)", "v8_pilot_contractnli_s1024/dev_predictions.jsonl", "s1024", cnli_labels, "pred_evolved_ebh", "pred_seed"),
        ("ContractNLI_DS_s1024 (eBH vs RAG)", "v8_pilot_contractnli_s1024/dev_predictions.jsonl", "s1024", cnli_labels, "pred_evolved_ebh", "pred_case_rag"),
        ("ContractNLI_DS_s2025 (eBH vs Seed)", "v8_pilot_contractnli_s2025/dev_predictions.jsonl", "s2025", cnli_labels, "pred_evolved_ebh", "pred_seed"),
        ("ContractNLI_DS_s2025 (eBH vs RAG)", "v8_pilot_contractnli_s2025/dev_predictions.jsonl", "s2025", cnli_labels, "pred_evolved_ebh", "pred_case_rag"),
        ("TREC_CT_Qwen4_P02 (eBH vs RAG)", "v8_p0_trec_ct_qwen4/dev_predictions.jsonl", "s42", trec_labels, "pred_evolved_ebh", "pred_case_rag"),
        ("TREC_CT_DS_s2025_P02 (eBH vs Seed)", "v8_p0_trec_ct_ds_s2025/dev_predictions.jsonl", "s2025", trec_labels, "pred_evolved_ebh", "pred_seed"),
        ("TREC_CT_DS_s2025_P02 (eBH vs RAG)", "v8_p0_trec_ct_ds_s2025/dev_predictions.jsonl", "s2025", trec_labels, "pred_evolved_ebh", "pred_case_rag"),
    ]:
        rows = _load_jsonl(RUNS / rel, seed_tag=s_tag)
        if rows:
            st = cluster_paired_bootstrap_f1(rows, a, b, labels)
            secondary.append({"contrast": name, **st})

    if primary:
        primary = apply_holm_bonferroni(primary)
        out_p = RUNS / "v8_cluster_bootstrap_holm.json"
        out_p.write_text(
            json.dumps(
                {
                    "estimator_note": (
                        "Paired test-cluster bootstrap (B=10,000) for the fixed realized stream-seed mean "
                        "deployment estimator (per-seed Macro-F1 / GZSL H computed first, then averaged over seeds; "
                        "unique test patients/documents resampled without cross-seed pseudo-replication)."
                    ),
                    "primary_family_holm": primary,
                    "secondary_per_seed": secondary,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print("=== PRIMARY CONTRAST FAMILY (Joint Holm-Bonferroni FWER, B=10,000 Clusters, Per-Seed Mean Estimator) ===")
        for r in primary:
            print(
                f"{r['contrast']:42s} [{r.get('seeds_accepted','-')}] | {r['score_a']:5.2f} vs {r['score_b']:5.2f} | "
                f"Δ={r['delta']:+6.2f} CI95={r['ci95']} | p={r['p_raw']:.4f} p_holm={r['p_holm']:.4f}"
            )
        print("\n=== SECONDARY PER-SEED DIAGNOSTICS ===")
        for r in secondary:
            print(
                f"{r['contrast']:42s} | {r['score_a']:5.2f} vs {r['score_b']:5.2f} | "
                f"Δ={r['delta']:+6.2f} CI95={r['ci95']} | p_raw={r['p_raw']:.4f}"
            )
    else:
        print("No dev_predictions.jsonl files found yet.")


if __name__ == "__main__":
    main()
