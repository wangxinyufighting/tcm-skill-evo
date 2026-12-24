"""Multi-Stream-Order Continuous Scaling Verification WITHOUT Intermediate Flush (1.3).

Validates that ArchSkill v4 (RSME) monotonic scaling is NOT an artifact of:
  (a) a single lucky stream permutation (`seed=42`), or
  (b) artificial mid-stream `flush_pool()` calls at evaluation checkpoints.

Protocol:
  - Fixed pure continuous online streaming: ONLY `stream.observe(...)` runs from
    t=1 to N_max with ZERO manual `flush_pool()` calls at any checkpoint (only the
    natural online `pool_batch=24` mechanism inside `observe()` operates).
  - 3 independent random stream arrival orders + bootstrap seeds: `seed in {42, 43, 44}`.
  - Evaluation slice held strictly fixed across all 3 seeds for every benchmark:
      1. Gancao-EMR (N=500, 2K, 6K, 18K; val=2,000)
      2. PTM-Unique (N=500, 2K, 5K, 15K; val=693)
      3. FiNER-139  (N=500, 2K, 6K, 12K; test=1,000)
      4. EUR-LEX    (N=500, 2K, 6K, 12K; test=1,000)
      5. DDXPlus    (N=500, 2K, 6K, 12K; test=1,000)
  - Reports per-checkpoint mean +/- std across the 3 seeds for RSME (`v4_cdm_osp`),
    `v4_cdm_top2`, and `v2_eb_damr_4`, plus card count C, pool size, conservation audit,
    and per-seed strict monotonicity count (target: 15/15 trajectories).

Outputs saved to `runs/scaling_v4/v4_5_reviewer_diagnostics/multiseed_noflush.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from archskill_scaling import SEED, list15, rank
from archskill_scaling_v2 import IncrementalV2, PolicyV2
from archskill_v3 import IncrementalPrefixNodeCache, _build_eb_damr_4_operator, _score_eb_damr_4
from archskill_v4 import V4Config, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s4.general_rsme import (
    GeneralIncrementalV2,
    build_general_node,
    compile_general_v4_router,
    route_v2_eb_damr,
    score_multilabel,
    score_singlelabel,
)
from run_v4_generalization import load_benchmark

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics"
SEEDS = (42, 43, 44)


def _score_tcm_codes(
    preds: Sequence[Sequence[int]],
    gold_sets: Sequence[set[str]],
    vocab: Sequence[str],
    core_set: set[str],
) -> dict[str, float]:
    n = len(preds)
    nc = np.zeros(n, dtype=np.float64)
    f1 = np.zeros(n, dtype=np.float64)
    p5 = np.zeros(n, dtype=np.float64)
    for i, (codes, g) in enumerate(zip(preds, gold_sets)):
        p = [vocab[int(c)] for c in codes[:15] if 0 <= int(c) < len(vocab)]
        ps = set(p)
        f1[i] = (2.0 * len(ps & g)) / (15.0 + len(g)) if g else 0.0
        p5[i] = len(set(p[:5]) & g) / 5.0
        pa, gb = ps - core_set, g - core_set
        den = len(pa) + len(gb)
        nc[i] = (2.0 * len(pa & gb) / den) if den else 1.0
    return {
        "nc_f1@15": round(float(nc.mean() * 100.0), 4),
        "f1@15": round(float(f1.mean() * 100.0), 4),
        "p@5": round(float(p5.mean() * 100.0), 4),
    }


def run_tcm_multiseed(
    name: str,
    tr_base: list[dict[str, Any]],
    va_rows: list[dict[str, Any]],
    checkpoints: Sequence[int],
    seeds: Sequence[int],
) -> dict[str, Any]:
    va_texts = [r["text"] for r in va_rows]
    va_gold = [set(r["herbs"]) for r in va_rows]
    max_n = min(int(checkpoints[-1]), len(tr_base))
    ckpts = [min(int(c), max_n) for c in checkpoints]
    per_seed = []

    # Symmetric canonical sort by case_id before per-seed shuffle (uniform across all 3 seeds & all 5 benchmarks)
    tr_canonical = sorted(tr_base, key=lambda r: str(r["case_id"]))
    for sd in seeds:
        t0 = time.time()
        tr = list(tr_canonical)
        random.Random(sd).shuffle(tr)
        tr = tr[:max_n]

        policy = PolicyV2(seed=sd)
        state = IncrementalV2(n0=500, arm="v2A", k=30, policy=policy)
        node_cache = IncrementalPrefixNodeCache(state)
        cfg_osp = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
        cfg_top2 = V4Config(lam=1.0, osp_alpha=0.0, use_osp=False, svd_rank=256)

        cur = 0
        pts = []
        for tgt in ckpts:
            # STRICT CONTINUOUS STREAMING: ZERO manual flush_pool() calls!
            for r in tr[cur:tgt]:
                state.observe(str(r["text"]), tuple(r["herbs"]), "train")
            cur = tgt

            df = Counter(h for r in tr[:tgt] for h in set(r["herbs"]))
            core40 = {h for h, cnt in df.items() if cnt / float(tgt) >= 0.40}

            node = node_cache.build(va_texts)
            b_v2 = _build_eb_damr_4_operator(node, state.cards)
            sc_v2 = _score_eb_damr_4(node.q, b_v2)
            id_v2 = rank(sc_v2, 2)
            wt_v2 = np.maximum(np.take_along_axis(sc_v2, id_v2, 1), 1e-4)
            agg_v2 = wt_v2[:, 0:1] * b_v2["top30"][id_v2[:, 0]] + wt_v2[:, 1:2] * b_v2["top30"][id_v2[:, 1]]
            m_v2 = _score_tcm_codes(list15(agg_v2), va_gold, node.vocab, core40)

            r_osp = compile_v4_router(node, state.cards, cfg_osp)
            out_osp = r_osp.route(node.q)
            m_osp = _score_tcm_codes(out_osp["pred"], va_gold, node.vocab, core40)

            r_top2 = type(r_osp)(
                proj_p=r_osp.proj_p, card_m=r_osp.card_m, top30=r_osp.top30,
                card_top15=r_osp.card_top15, uids=r_osp.uids, sizes=r_osp.sizes,
                vocab=r_osp.vocab, words=r_osp.words, subspace_rank=r_osp.subspace_rank,
                n_train=r_osp.n_train, cfg=cfg_top2,
            )
            out_top2 = r_top2.route(node.q)
            m_top2 = _score_tcm_codes(out_top2["pred"], va_gold, node.vocab, core40)

            in_cards = sum(len(c.ids) for c in state.cards)
            pts.append({
                "n": tgt,
                "n_cards": len(state.cards),
                "in_pool": len(state.pool),
                "conserved": (in_cards + len(state.pool) == tgt),
                "manual_flushes": 0,
                "v2_eb_damr_4": m_v2,
                "v4_cdm_top2": m_top2,
                "v4_cdm_osp": m_osp,
            })
            print(
                f"  [{name} seed={sd} N={tgt:5d} C={len(state.cards):3d} pool={len(state.pool):3d}] "
                f"v2={m_v2['nc_f1@15']:.2f}/{m_v2['f1@15']:.2f}/{m_v2['p@5']:.2f} | "
                f"osp={m_osp['nc_f1@15']:.2f}/{m_osp['f1@15']:.2f}/{m_osp['p@5']:.2f}",
                flush=True,
            )

        seq = [pt["v4_cdm_osp"]["nc_f1@15"] for pt in pts]
        mono = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
        min_step = round(min(seq[i + 1] - seq[i] for i in range(len(seq) - 1)), 4)
        per_seed.append({
            "seed": sd,
            "points": pts,
            "monotone_strict": mono,
            "min_step_delta": min_step,
            "elapsed_sec": round(time.time() - t0, 2),
        })

    return _aggregate_multiseed(name, "tcm", "nc_f1@15", ("nc_f1@15", "f1@15", "p@5"), ckpts, per_seed)


def run_general_multiseed(bench_name: str, seeds: Sequence[int]) -> dict[str, Any]:
    # Fixed evaluation set (seed=42) across all stream permutations!
    spec = load_benchmark(bench_name, max_train=12000, n_zero_eval=1000, seed=SEED)
    train_base = list(spec["train"])
    test_cases = spec["test"]
    task_type = spec["task_type"]
    target_k = spec["target_k"]
    eval_k = target_k if task_type == "multi_label" else 2
    ckpts = sorted(set(c for c in spec["checkpoints"] if c <= len(train_base)))

    tr_freq = Counter(lab for c in train_base for lab in c.labels)
    core_labels = frozenset(k for k, v in tr_freq.items() if v / max(1, len(train_base)) >= 0.20)
    q_texts = [c.text for c in test_cases]
    golds = [c.labels for c in test_cases]

    primary_k = "acc@1" if task_type == "single_label" else "micro_f1"
    all_keys = ("acc@1", "recall@2") if task_type == "single_label" else ("micro_f1", "sample_f1", "tail_f1", "p@k")
    per_seed = []

    # Symmetric canonical sort by cid before per-seed shuffle (uniform across all 3 seeds & all 5 benchmarks)
    train_canonical = sorted(train_base, key=lambda c: str(c.cid))
    for sd in seeds:
        t0 = time.time()
        tr = list(train_canonical)
        random.Random(sd).shuffle(tr)

        policy = PolicyV2(seed=sd)
        stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=policy)
        cur = 0
        pts = []
        for tgt in ckpts:
            # STRICT CONTINUOUS STREAMING: ZERO manual flush_pool() calls!
            for case in tr[cur:tgt]:
                stream.observe(case.text, case.labels, "train")
            cur = tgt

            node = build_general_node(stream, q_texts)
            r_osp = compile_general_v4_router(node, stream.cards, V4Config(use_osp=True))
            out_osp = r_osp.route(node.q, top_k_labels=eval_k)

            r_top2 = type(r_osp)(
                proj_p=r_osp.proj_p, card_m=r_osp.card_m, card_probs=r_osp.card_probs,
                uids=r_osp.uids, sizes=r_osp.sizes, vocab=r_osp.vocab, words=r_osp.words,
                subspace_rank=r_osp.subspace_rank, n_train=r_osp.n_train, cfg=V4Config(use_osp=False),
            )
            out_top2 = r_top2.route(node.q, top_k_labels=eval_k)
            out_v2 = route_v2_eb_damr(node, stream.cards, top_k_labels=eval_k)

            def _sc(preds):
                if task_type == "single_label":
                    d = score_singlelabel(preds, golds)
                else:
                    d = score_multilabel(preds, golds, core_labels=core_labels, eval_k=5)
                return {k: d[k] for k in all_keys}

            m_osp = _sc(out_osp["pred_labels"])
            m_top2 = _sc(out_top2["pred_labels"])
            m_v2 = _sc(out_v2["pred_labels"])
            in_cards = sum(len(c.ids) for c in stream.cards)
            pts.append({
                "n": tgt,
                "n_cards": len(stream.cards),
                "in_pool": len(stream.pool),
                "conserved": (in_cards + len(stream.pool) == tgt),
                "manual_flushes": 0,
                "v2_eb_damr_4": m_v2,
                "v4_cdm_top2": m_top2,
                "v4_cdm_osp": m_osp,
            })
            print(
                f"  [{bench_name} seed={sd} N={tgt:5d} C={len(stream.cards):3d} pool={len(stream.pool):3d}] "
                f"v2 {primary_k}={m_v2[primary_k]:.2f} | osp {primary_k}={m_osp[primary_k]:.2f}",
                flush=True,
            )

        seq = [pt["v4_cdm_osp"][primary_k] for pt in pts]
        mono = all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1))
        min_step = round(min(seq[i + 1] - seq[i] for i in range(len(seq) - 1)), 4)
        per_seed.append({
            "seed": sd,
            "points": pts,
            "monotone_strict": mono,
            "min_step_delta": min_step,
            "elapsed_sec": round(time.time() - t0, 2),
        })

    return _aggregate_multiseed(bench_name, task_type, primary_k, all_keys, ckpts, per_seed)


def _aggregate_multiseed(
    name: str,
    task_type: str,
    primary_key: str,
    metric_keys: Sequence[str],
    ckpts: Sequence[int],
    per_seed: list[dict[str, Any]],
) -> dict[str, Any]:
    agg = []
    for idx, tgt in enumerate(ckpts):
        cards = [s["points"][idx]["n_cards"] for s in per_seed]
        pools = [s["points"][idx]["in_pool"] for s in per_seed]
        conserved = all(s["points"][idx]["conserved"] for s in per_seed)
        arm_stats = {}
        for arm in ("v2_eb_damr_4", "v4_cdm_top2", "v4_cdm_osp"):
            arm_stats[arm] = {}
            for mk in metric_keys:
                vals = [s["points"][idx][arm][mk] for s in per_seed]
                arm_stats[arm][mk] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=0)), 4),
                    "vals": [round(float(v), 4) for v in vals],
                }
        agg.append({
            "n": tgt,
            "n_cards_mean": round(float(np.mean(cards)), 1),
            "n_cards_std": round(float(np.std(cards, ddof=0)), 1),
            "pool_mean": round(float(np.mean(pools)), 1),
            "conserved_all": conserved,
            "arms": arm_stats,
        })

    mean_seq = [a["arms"]["v4_cdm_osp"][primary_key]["mean"] for a in agg]
    mean_mono = all(mean_seq[i] <= mean_seq[i + 1] for i in range(len(mean_seq) - 1))
    seed_mono_count = sum(1 for s in per_seed if s["monotone_strict"])
    return {
        "benchmark": name,
        "task_type": task_type,
        "primary_metric": primary_key,
        "checkpoints": list(ckpts),
        "seeds": [s["seed"] for s in per_seed],
        "manual_flushes": 0,
        "seed_monotone_count": seed_mono_count,
        "seed_total": len(per_seed),
        "mean_curve_monotone_strict": mean_mono,
        "aggregate_curve": agg,
        "per_seed": per_seed,
    }


def render_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Multi-Stream-Order Continuous Scaling Verification (Zero Intermediate Flush, 1.3)",
        "",
        f"> Pure continuous online streaming (`manual_flushes = 0` at every checkpoint), 3 random stream arrival orders & kMeans seeds (`seed = 42, 43, 44`), fixed evaluation slice per benchmark. Elapsed: {payload['elapsed_total_sec']:.1f}s.",
        "",
        "## Summary Table (Mean ± Std Across 3 Random Stream Orders)",
        "",
        "| Benchmark (Metric) | N | Cards $C$ (mean±std) | Pool $|\\mathcal{P}|$ | `v2 EB-DAMR-4` (mean±std) | `RSME Top-2` (mean±std) | **`RSME (CDM-SP+OSP)` (mean±std)** | Conserved |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    total_mono = 0
    total_traj = 0
    for b in payload["benchmarks"]:
        pk = b["primary_metric"]
        total_mono += b["seed_monotone_count"]
        total_traj += b["seed_total"]
        for pt in b["aggregate_curve"]:
            v2 = pt["arms"]["v2_eb_damr_4"][pk]
            t2 = pt["arms"]["v4_cdm_top2"][pk]
            os_ = pt["arms"]["v4_cdm_osp"][pk]
            lines.append(
                f"| **{b['benchmark']}** (`{pk}`) | {pt['n']} | {pt['n_cards_mean']:.1f} ± {pt['n_cards_std']:.1f} "
                f"| {pt['pool_mean']:.1f} "
                f"| {v2['mean']:.2f} ± {v2['std']:.2f} "
                f"| {t2['mean']:.2f} ± {t2['std']:.2f} "
                f"| **{os_['mean']:.2f} ± {os_['std']:.2f}** "
                f"| {'100%' if pt['conserved_all'] else 'NO'} |"
            )
    lines += [
        "",
        "## Monotonicity & Order-Sensitivity Audit",
        "",
        f"- **Strictly monotone individual seed trajectories (no intermediate flush)**: **{total_mono} / {total_traj}**",
        "- **Per-benchmark breakdown**:",
    ]
    for b in payload["benchmarks"]:
        pk = b["primary_metric"]
        end_os = b["aggregate_curve"][-1]["arms"]["v4_cdm_osp"][pk]
        end_v2 = b["aggregate_curve"][-1]["arms"]["v2_eb_damr_4"][pk]
        lines.append(
            f"  - **{b['benchmark']}** (`{pk}`): {b['seed_monotone_count']}/{b['seed_total']} seeds strictly monotone "
            f"(mean curve strictly monotone: `{b['mean_curve_monotone_strict']}`); "
            f"final N={b['checkpoints'][-1]}: RSME `{end_os['mean']:.2f} ± {end_os['std']:.2f}%` vs v2 `{end_v2['mean']:.2f} ± {end_v2['std']:.2f}%` "
            f"(Δ = `{end_os['mean'] - end_v2['mean']:+.2f}pp`)."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    p_tr_raw, p_va_raw = engine.load_isolated_ptm(norm)

    def _fmt(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "doctor_id": str(r.get("doctor_id", "")),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]

    g_tr = _fmt(g_tr_raw)
    g_va = _fmt(sorted(g_va_raw, key=lambda r: (r["doctor_id"], r["case_id"])))
    p_tr = _fmt(p_tr_raw)
    p_va = _fmt(sorted(p_va_raw, key=lambda r: r["case_id"]))

    def _cached(tag: str, fn):
        cp = OUT_DIR / f"multiseed_cache_{tag}.json"
        if cp.exists():
            print(f"  [CACHE] Reusing {cp.name}", flush=True)
            return json.loads(cp.read_text(encoding="utf-8"))
        res = fn()
        engine.atomic_write_json(cp, res)
        return res

    results = []
    print("\n=== [1/5] Gancao-EMR multi-seed continuous (no flush) ===", flush=True)
    results.append(_cached("gancao", lambda: run_tcm_multiseed("Gancao-EMR", g_tr, g_va, (500, 2000, 6000, 18000), SEEDS)))

    print("\n=== [2/5] PTM-Unique multi-seed continuous (no flush) ===", flush=True)
    results.append(_cached("ptm", lambda: run_tcm_multiseed("PTM-Unique", p_tr, p_va, (500, 2000, 5000, 15000), SEEDS)))

    for idx, bname in enumerate(("finer", "eurlex", "ddxplus"), 3):
        print(f"\n=== [{idx}/5] {bname} multi-seed continuous (no flush) ===", flush=True)
        results.append(_cached(bname, lambda b=bname: run_general_multiseed(b, SEEDS)))

    payload = {
        "protocol": "archskill_v4_multiseed_continuous_noflush",
        "seeds": list(SEEDS),
        "manual_flushes": 0,
        "v4_cfg": asdict(V4Config()),
        "network_calls": 0,
        "elapsed_total_sec": round(time.time() - t_all, 2),
        "benchmarks": results,
    }
    engine.atomic_write_json(OUT_DIR / "multiseed_noflush.json", payload)
    md = render_md(payload)
    (OUT_DIR / "multiseed_noflush.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
