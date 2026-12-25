"""v4.9 P1 Tiny-API Experiment (281 calls): `RSME Full Card + External Local Bulletin` + Card-Level Cluster Bootstrap.

Directly isolates rule PLACEMENT (`in-card 1-line surgical edit` vs `external local bulletin`)
holding EVERYTHING ELSE 100% IDENTICAL across the exact 15 independently randomly sampled cards
(`seed=2026`, n=281 across 4 cohorts from Q4):
  - Same RSME 2-card router (`c1, c2, w1, w2, mode`)
  - Same 2 Full Markdown skill cards (`uid2card[u1], uid2card[u2]`) & Growth Ledgers
  - Same prompt length (~3,650 vs 3,607 chars)
  - ONLY difference: in `RSME_fullcard_external_local`, the cards stay UNEDITED and the single
    card-matched rule is prepended externally via `build_local_single_rule_bulletin`, whereas in
    `RSME_1line_edit` the rule lives natively inside the affected card's `conditional_modifications`.

Also computes BOTH:
  - Case-level Wilson 95% CIs + exact 2x2 paired McNemar tests;
  - **Card-level Cluster Bootstrap 95% CIs (B=10,000 resampling the 15 cards!)** AND
    **Exact 2^15 = 32,768 Card-Level Paired Sign-Flip Permutation Tests** across ALL 4 arms!

Outputs saved to `runs/scaling_v4/v4_9_polish/p1_fullcard_external.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import itertools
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

import analyze_s2_final as s2
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from run_v4_ood_shift import _vectorize_queries_from_prefix
from run_v4_rebuttal_edit_and_eurlex import build_local_single_rule_bulletin
from run_v4_rule_editability import S3_CARDS_DIR, V4_CARDS_DIR
from run_v4_tier1_rebuttal_cpu import paired_mcnemar_2x2, wilson_ci
from run_v4_tier2_q4_edit_scale import OUT_DIR as Q4_DIR, sample_random_target_cards

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_9_polish" / "p1_fullcard_external"


def card_cluster_bootstrap_and_signflip(
    items: Sequence[dict[str, Any]],
    arm_flags: dict[str, Sequence[bool]],
    pairs: Sequence[tuple[str, str]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Card-level cluster bootstrap 95% CI (resampling cards with replacement) + exact 2^M sign-flip test."""
    card_ids = sorted({str(it["card_id"]) for it in items})
    m = len(card_ids)
    idx_by_card = {cid: [i for i, it in enumerate(items) if str(it["card_id"]) == cid] for cid in card_ids}

    # Per-card counts (pass_count, total_count) for each arm
    arms = list(arm_flags.keys())
    card_num = {a: np.array([sum(1 for i in idx_by_card[c] if arm_flags[a][i]) for c in card_ids], dtype=np.float64) for a in arms}
    card_den = np.array([len(idx_by_card[c]) for c in card_ids], dtype=np.float64)
    card_rate = {a: 100.0 * card_num[a] / np.maximum(1.0, card_den) for a in arms}

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_boot, m))
    den_b = np.maximum(1.0, card_den[draws].sum(axis=1))

    arm_ci: dict[str, Any] = {}
    arm_boots: dict[str, np.ndarray] = {}
    for a in arms:
        # Cluster-weighted overall proportion across resampled cards
        rate_b = 100.0 * card_num[a][draws].sum(axis=1) / den_b
        arm_boots[a] = rate_b
        obs = 100.0 * float(card_num[a].sum() / max(1.0, card_den.sum()))
        lo, hi = np.percentile(rate_b, [2.5, 97.5])
        arm_ci[a] = {
            "n_cards": m,
            "n_cases": int(card_den.sum()),
            "pct": round(obs, 2),
            "cluster_ci95_lo": round(float(lo), 2),
            "cluster_ci95_hi": round(float(hi), 2),
        }

    # Exact 2^M sign-flip permutation test on paired card-level rate differences
    pair_out: dict[str, Any] = {}
    for a, b in pairs:
        diff_b = arm_boots[a] - arm_boots[b]
        obs_d = 100.0 * float((card_num[a].sum() - card_num[b].sum()) / max(1.0, card_den.sum()))
        lo, hi = np.percentile(diff_b, [2.5, 97.5])
        d_cards = card_rate[a] - card_rate[b]
        obs_card_mean = float(d_cards.mean())
        wins = int(np.sum(d_cards > 1e-9))
        losses = int(np.sum(d_cards < -1e-9))
        if m <= 16:
            # Exact 2^M sign-flip distribution over card-level differences!
            signs = np.array(list(itertools.product((-1.0, 1.0), repeat=m)), dtype=np.float64)
            perm_means = (signs @ d_cards) / m
            p_exact_sf = float(np.mean(np.abs(perm_means) >= abs(obs_card_mean) - 1e-12))
        else:
            signs = rng.choice([-1.0, 1.0], size=(20000, m))
            perm_means = (signs @ d_cards) / m
            p_exact_sf = float((np.sum(np.abs(perm_means) >= abs(obs_card_mean) - 1e-12) + 1.0) / 20001.0)
        pair_out[f"{a}_vs_{b}"] = {
            "delta_pp": round(obs_d, 2),
            "cluster_ci95_lo": round(float(lo), 2),
            "cluster_ci95_hi": round(float(hi), 2),
            "card_wins_losses_ties": [wins, losses, m - wins - losses],
            "card_level_exact_signflip_p": round(p_exact_sf, 6),
        }

    return {"arm_cluster_ci95": arm_ci, "paired_cluster_stats": pair_out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # Reconstruct EXACT Q4 15 random cards (seed=2026) & 281 items
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    tr_ord, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    g_tr = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "train"} for r in tr_ord]
    g_va = [{"case_id": str(r["case_id"]), "doctor_id": str(r["doctor_id"]), "text": clean(r["text"]), "herbs": tuple(norm.normalize_list(r["herbs"])), "split": "val"} for r in iso_va]
    core40 = s2.core_herbs(g_tr, threshold=0.40)

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(g_tr, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(g_tr, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(g_tr, tgt, replay_counterfactual=False, flush=True)

    cmap: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    uid2card: dict[int, dict] = {}
    for idx, c in enumerate(stream.state.cards):
        card = dict(cmap[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        uid2card[int(c.uid)] = card

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_by_uid = {
        int(x["uid"]): x
        for x in stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    }

    node_va = stream.node_cache.build([r["text"] for r in g_va])
    r_osp = compile_v4_router(node_va, stream.state.cards, v4_cfg)
    out_va = r_osp.route(node_va.q)
    val_p1_uids = [int(r_osp.uids[int(row[0])]) for row in out_va["indices"]]
    val_p2_uids = [int(r_osp.uids[int(row[1])]) for row in out_va["indices"]]

    rule_specs = sample_random_target_cards(uid2card, val_p1_uids, norm, n_cards=15, min_val_cases=6, seed=2026)
    rs_by_uid = {rs["uid"]: rs for rs in rule_specs}

    items: list[dict[str, Any]] = []
    for rs in rule_specs:
        proto = rs["protocol"]
        for k, vi in enumerate(rs["val_idxs"]):
            base = g_va[vi]
            pos_note = proto["pos_notes"][k % len(proto["pos_notes"])]
            items.append({"eval_id": f"q4_{rs['card_id']}_pos_{k:02d}_{base['case_id']}", "doctor_id": base["doctor_id"], "cohort": "positive_trigger", "target_uid": rs["uid"], "card_id": rs["card_id"], "bad_herb": rs["bad_herb"], "sub_herb": rs["sub_herb"], "text": base["text"] + "\n" + pos_note, "gold_herbs": base["herbs"]})
            items.append({"eval_id": f"q4_{rs['card_id']}_neg_{k:02d}_{base['case_id']}", "doctor_id": base["doctor_id"], "cohort": "negative_unmodified", "target_uid": rs["uid"], "card_id": rs["card_id"], "bad_herb": rs["bad_herb"], "sub_herb": rs["sub_herb"], "text": base["text"], "gold_herbs": base["herbs"]})
            if k < 3:
                neg_note = proto["neg_notes"][k % len(proto["neg_notes"])]
                items.append({"eval_id": f"q4_{rs['card_id']}_hardneg_{k:02d}_{base['case_id']}", "doctor_id": base["doctor_id"], "cohort": "hard_negated", "target_uid": rs["uid"], "card_id": rs["card_id"], "bad_herb": rs["bad_herb"], "sub_herb": rs["sub_herb"], "text": base["text"] + "\n" + neg_note, "gold_herbs": base["herbs"]})

    c2_by_uid: dict[int, list[int]] = defaultdict(list)
    for vi in range(len(g_va)):
        u1, u2 = val_p1_uids[vi], val_p2_uids[vi]
        if u2 in rs_by_uid and u1 not in rs_by_uid:
            c2_by_uid[u2].append(vi)
    rng_c2 = random.Random(2027)
    for rs in rule_specs:
        vis = list(c2_by_uid.get(rs["uid"], []))
        rng_c2.shuffle(vis)
        for k, vi in enumerate(sorted(vis[:4])):
            base = g_va[vi]
            items.append({"eval_id": f"q4_{rs['card_id']}_c2neg_{k:02d}_{base['case_id']}", "doctor_id": base["doctor_id"], "cohort": "c2_secondary_hit_neg", "target_uid": rs["uid"], "card_id": rs["card_id"], "bad_herb": rs["bad_herb"], "sub_herb": rs["sub_herb"], "text": base["text"], "gold_herbs": base["herbs"]})

    eval_ids = [x["eval_id"] for x in items]
    # Verify exact 1-to-1 alignment with existing Q4 sealed predictions!
    q4_edit_rows = engine.read_jsonl(Q4_DIR / "RSME_1line_edit_predictions.jsonl")
    assert [r["case_id"] for r in q4_edit_rows] == eval_ids, "Q4 281 eval_id mismatch!"
    print(f"[P1] Verified exact alignment with all 281 Q4 items across 15 random cards.", flush=True)

    # Route with IDENTICAL RSME router & build `RSME_fullcard_external_local` prompt
    n_tr_eff = len(stream.state.herbs)
    x_df = np.asarray((node_va.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_df)) + 1.0).astype(np.float32)
    q_all = _vectorize_queries_from_prefix([x["text"] for x in items], node_va.words, idf_x)
    out_all = r_osp.route(q_all)

    prompts_ext: list[str] = []
    for i, it in enumerate(items):
        u1 = int(r_osp.uids[int(out_all["indices"][i, 0])])
        u2 = int(r_osp.uids[int(out_all["indices"][i, 1])])
        wts = [float(out_all["norm_weights"][i, 0]), float(out_all["norm_weights"][i, 1])]
        mode = str(out_all["modes"][i])
        hit_rs = rs_by_uid.get(u1) or rs_by_uid.get(u2)
        local_bull = build_local_single_rule_bulletin(hit_rs) + "\n\n" if hit_rs else ""
        lrs = [ledger_by_uid.get(u1), ledger_by_uid.get(u2)]
        # UNEDITED full Markdown cards + EXTERNAL local single-rule bulletin!
        p_full_uned = build_v4_reader_prompt(it["text"], [uid2card[u1], uid2card[u2]], wts, mode, ledger_records=lrs)
        prompts_ext.append(local_bull + p_full_uned)

    mean_chars_ext = round(float(np.mean([len(p) for p in prompts_ext])), 1)
    q4_sum = read(Q4_DIR.parent / "q4_edit_scale.json")
    prompt_chars = {**q4_sum["prompt_chars_mean"], "RSME_fullcard_external_local": mean_chars_ext}
    print(f"[P1] Prompt chars (matched!): {prompt_chars}", flush=True)

    # Execute ONLY the 281 calls for `RSME_fullcard_external_local` with pre-reveal atomic seal()
    pred_p = OUT_DIR / "RSME_fullcard_external_local_predictions.jsonl"
    seal_p = OUT_DIR / "RSME_fullcard_external_local_sealed.json"
    ds_usage = {}
    if pred_p.exists() and seal_p.exists() and read(seal_p)["sha256"] == engine.sha256_file(pred_p):
        print("[P1] Reusing sealed RSME_fullcard_external_local", flush=True)
        ext_map = {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
    else:
        ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "p1_ds.sqlite", workers=args.workers, max_tokens=2048)
        ds_pool = RequestPool(ds_client, ds_traffic, args.workers, {"task": "v4_9_p1_fullcard_external_local"}, OUT_DIR / "p1_ds_req.jsonl")
        try:
            jobs = [
                (it, ds_pool.submit("p1_RSME_fullcard_external_local", ["RSME_fullcard_external_local", it["eval_id"], digest(p)], messages(_READER_SYSTEM_PROMPT, p), lambda d: normalize_reader(d, norm), (1024, 2048)))
                for it, p in zip(items, prompts_ext)
            ]
            rows = [{"case_id": it["eval_id"], "doctor_id": it["doctor_id"], "method": "RSME_fullcard_external_local", **fut.result()} for it, fut in jobs]
            rec = seal(pred_p, rows, eval_ids)
            rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
            engine.atomic_write_json(seal_p, rec)
            print(f"[SEALED] RSME_fullcard_external_local: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
            ext_map = {r["case_id"]: r for r in rows}
        finally:
            ds_usage = ds_pool.snapshot()
            ds_pool.close()

    # Load all 4 sealed arms
    arms = ("A1_ridge_local_matched", "RSME_stats_local_matched", "RSME_fullcard_external_local", "RSME_1line_edit")
    preds_by_arm = {
        "A1_ridge_local_matched": {r["case_id"]: r for r in engine.read_jsonl(Q4_DIR / "A1_ridge_local_matched_predictions.jsonl")},
        "RSME_stats_local_matched": {r["case_id"]: r for r in engine.read_jsonl(Q4_DIR / "RSME_stats_local_matched_predictions.jsonl")},
        "RSME_fullcard_external_local": ext_map,
        "RSME_1line_edit": {r["case_id"]: r for r in q4_edit_rows},
    }

    cohorts = ("positive_trigger", "negative_unmodified", "hard_negated", "c2_secondary_hit_neg")
    pairs = [
        ("RSME_1line_edit", "RSME_fullcard_external_local"),
        ("RSME_fullcard_external_local", "RSME_stats_local_matched"),
        ("RSME_1line_edit", "RSME_stats_local_matched"),
        ("RSME_1line_edit", "A1_ridge_local_matched"),
        ("RSME_fullcard_external_local", "A1_ridge_local_matched"),
    ]
    wilson_res: dict[str, Any] = {}
    mcnemar_res: dict[str, Any] = {}
    cluster_res: dict[str, Any] = {}
    f1_res: dict[str, Any] = {}

    for coh in cohorts:
        sub = [x for x in items if x["cohort"] == coh]
        flags: dict[str, list[bool]] = {}
        f1s: dict[str, list[float]] = {}
        for arm in arms:
            fl, f1_l = [], []
            for it in sub:
                hs = preds_by_arm[arm][it["eval_id"]]["herbs"][:15]
                hset = set(hs)
                if coh == "positive_trigger":
                    fl.append((it["bad_herb"] not in hset) and (it["sub_herb"] in hset))
                elif coh in ("negative_unmodified", "hard_negated"):
                    fl.append((it["bad_herb"] in hset) and (it["sub_herb"] not in hset))
                else:
                    fl.append(it["sub_herb"] not in hset)
                f1_l.append(score(hs, it["gold_herbs"], core40)[1] * 100.0)
            flags[arm] = fl
            f1s[arm] = f1_l
        wilson_res[coh] = {arm: wilson_ci(sum(flags[arm]), len(flags[arm])) for arm in arms}
        f1_res[coh] = {arm: round(float(np.mean(f1s[arm])), 2) for arm in arms}
        mcnemar_res[coh] = {f"{a}_vs_{b}": paired_mcnemar_2x2(flags[a], flags[b]) for a, b in pairs}
        cluster_res[coh] = card_cluster_bootstrap_and_signflip(sub, flags, pairs, n_boot=10000, seed=42)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_cards": 15,
        "seed": 2026,
        "prompt_chars_mean": prompt_chars,
        "wilson_95ci": wilson_res,
        "f1@15_means": f1_res,
        "mcnemar_2x2": mcnemar_res,
        "card_level_cluster_bootstrap_and_signflip": cluster_res,
        "usage": ds_usage,
    }
    engine.atomic_write_json(OUT_DIR.parent / "p1_fullcard_external.json", summary)

    lines = [
        "# v4.9 P1 Experiment: `RSME Full Card + External Local Bulletin` vs `RSME 1-Line Edit` (15 Random Cards, n=281)",
        "",
        f"> Holds router, cards, prose content, and prompt budget constant (`RSME_fullcard_external_local={prompt_chars['RSME_fullcard_external_local']:.0f}` vs `RSME_1line_edit={prompt_chars['RSME_1line_edit']:.0f}` chars), changing ONLY rule placement (external local bulletin vs in-card surgical edit). Includes both case-level Wilson/McNemar AND **card-level cluster bootstrap 95% CI (B=10,000 over 15 cards) + exact $2^{{15}}$ card sign-flip p-values**. Elapsed: {summary['elapsed_sec']}s.",
        "",
        "## 4-Arm Performance (Case-Level Wilson 95% CI & Card-Level Cluster 95% CI)",
        "",
        "| Arm | Chars | Pos Comply (`n=90`) `Wilson / Cluster CI` | Neg Clean Preserve (`n=90`) `Wilson / Cluster CI` | Hard-Neg (`n=45`) `Wilson / Cluster CI` | `c2` Sec-Hit (`n=56`) `Wilson / Cluster CI` | `c2` `F1@15` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        def _fmt(coh: str) -> str:
            w = wilson_res[coh][arm]
            c = cluster_res[coh]["arm_cluster_ci95"][arm]
            return f"{w['pct']:.1f}% `W[{w['lo']:.1f},{w['hi']:.1f}]` / `C[{c['cluster_ci95_lo']:.1f},{c['cluster_ci95_hi']:.1f}]`"
        b = "**" if arm in ("RSME_1line_edit", "RSME_fullcard_external_local") else ""
        lines.append(
            f"| {b}`{arm}`{b} | {prompt_chars[arm]:.0f} | {_fmt('positive_trigger')} | {_fmt('negative_unmodified')} | "
            f"{_fmt('hard_negated')} | {_fmt('c2_secondary_hit_neg')} | {f1_res['c2_secondary_hit_neg'][arm]:.2f} |"
        )
    lines += [
        "",
        "## Exact 2×2 Paired McNemar + Card-Level Cluster Bootstrap & Exact $2^{15}$ Sign-Flip Tests",
        "",
        "| Cohort | Comparison (`A vs B`) | Δ (pp) | 2×2 `(11, 10, 01, 00)` | Case McNemar `p` | Card-Cluster 95% CI | Card W-L-T | Exact Card Sign-Flip `p` |",
        "|---|---|---:|---|---:|---|---|---:|",
    ]
    for coh in cohorts:
        for a, b in pairs:
            tag = f"{a}_vs_{b}"
            m = mcnemar_res[coh][tag]
            t = m["table_2x2"]
            c = cluster_res[coh]["paired_cluster_stats"][tag]
            wlt = c["card_wins_losses_ties"]
            lines.append(
                f"| `{coh}` | `{tag}` | {m['delta_pp']:+.2f} | `({t['n11_both_pass']},{t['n10_a_pass_b_fail']},{t['n01_a_fail_b_pass']},{t['n00_both_fail']})` | "
                f"**{m['mcnemar_exact_two_sided_p']:.4f}** | `[{c['cluster_ci95_lo']:+.2f}, {c['cluster_ci95_hi']:+.2f}]` | "
                f"`{wlt[0]}-{wlt[1]}-{wlt[2]}` | **{c['card_level_exact_signflip_p']:.4f}** |"
            )
    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "p1_fullcard_external.md").write_text(md, encoding="utf-8")
    print(f"\n[P1 DONE] Report -> {OUT_DIR.parent / 'p1_fullcard_external.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
