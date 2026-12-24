"""Strictly Decoupled 7-Arm Frozen-LLM Factorial Ablation on Gancao-EMR Val (n=500) (Part 2).

Fixed 451 unrevised PolicyV2 skill cards, fixed N=18,000 train prefix (seed=42),
strictly isolated Gancao-EMR Tier-2 val (n=500, 50/doc x 10 docs, 0 test accesses),
frozen `workbuddy-ai/deepseek-v4.1-flash` (`temperature=0.0`, `reasoning_effort=none`),
pre-reveal atomic `seal()` + SHA-256 verification before reading any val gold label.

Seven strictly single-factor arms on the IDENTICAL 451 PolicyV2 cards (zero card-count
confounding; matched prompt token budget & output schema):
  A0_uncentered_top2_flat    : Uncentered Ridge-SP (X->Z) Top-2, naive weights, flat 451 cards
                               (isolates pure centering gain A3 - A0 on identical 451 cards!)
  A1_direct_ridge_stats      : Direct Supervised TF-IDF Ridge (X->Y + X->dZ) top-30 herb stats
                               + discriminative lexical feature stats (ZERO Markdown card prose)
  A2_centered_top1_flat      : CDM-SP Top-1 single card (flat non-tiered card renderer)
  A3_centered_top2_alpha0    : CDM-SP Top-2 (alpha=0, naive weights, flat non-tiered renderer)
  A4_osp_equal50_flat        : CDM-SP + OSP (alpha=0.8) + equal 50/50 weights (flat renderer)
  A5_osp_nnls_flat           : CDM-SP + OSP (alpha=0.8) + NNLS weights + mode signal (flat renderer)
  A6_full_rsme_tiered        : Full RSME (+ Grounded Tiered Synthesis + Top-5 anchor + Growth Ledger)

Also evaluates:
  - Independent cross-family Rationale Judge (`workbuddy-ai/kimi-k3.2-flash`) across all 7
    sealed arms against unseen physician Syndrome & Treatment ground truths, PLUS offline
    doctor-FE + character-length + item-count OLS length-controlled audit (`s2.ols_length_controlled`).
  - Strictly UNCACHED single-request Stage-4 LLM E2E latency probe (dedicated fresh temp cache
    with `allow_legacy_cache_fallback=False`, asserting `res.cached is False` on every call).

Outputs saved to `runs/scaling_v4/v4_5_reviewer_diagnostics/factorial_ablation/`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, rank, unit
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, _solve_centered_projection, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.methods.archskill_llm import render_card_markdown
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import (
    RequestPool,
    check_rows,
    clean,
    digest,
    messages,
    normalize_reader,
    read,
    score,
    seal,
)
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_5_reviewer_diagnostics" / "factorial_ablation"
S3_CARDS_DIR = ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
V4_CARDS_DIR = ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
KEYS = ("nc_f1@15", "f1@15", "p@5")
ARM_ORDER = (
    "A0_uncentered_top2_flat",
    "A1_direct_ridge_stats",
    "A2_centered_top1_flat",
    "A3_centered_top2_alpha0",
    "A4_osp_equal50_flat",
    "A5_osp_nnls_flat",
    "A6_full_rsme_tiered",
)

OUTPUT_SCHEMA = {
    "syndrome": ["证候"],
    "treatment": ["治法"],
    "formula": "方名或方义",
    "herbs": ["规范中药名"],
    "reasoning": "简短理由",
}


def build_direct_ridge_stats_prompt(
    patient_text: str,
    top_herbs: Sequence[dict[str, Any]],
    feature_stats: Sequence[dict[str, Any]],
) -> str:
    """Arm 1: Pure numerical Direct Supervised TF-IDF Ridge stats (ZERO Markdown card prose)."""
    material = {
        "patient_text": str(patient_text),
        "direct_ridge_herb_predictions": list(top_herbs),
        "active_symptom_ridge_weights": list(feature_stats),
    }
    return (
        "请结合患者完整四诊病历与基于大规模历史训练数据拟合的稀疏线性岭回归（Direct TF-IDF Ridge）统计预测，独立进行辨证论治并开具处方：\n"
        "1. 辨证定方：仅依据患者四诊表现与统计候选药分布，独立概括证候（syndrome）、治法（treatment）和方名/方义（formula）。\n"
        "2. 处方输出：herbs 输出按临床主次与确信度由高到低严格排序的 15 味规范中药（纯字符串数组，无重复）；"
        "可综合参考 ridge_score、excess_z 与 train_freq_pct 统计指标及患者具体症状合理取舍与排序。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_flat_card_prompt(
    patient_text: str,
    selected_cards: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    *,
    mode_guidance: str | None = None,
) -> str:
    """Shared non-tiered flat prompt template for Arms A2, A3, A4, A5 (single-factor controlled)."""
    material: dict[str, Any] = {
        "patient_text": str(patient_text),
        "weights": [round(float(w), 4) for w in weights[: len(selected_cards)]],
        "selected_cards_markdown": "\n\n".join(render_card_markdown(c) for c in selected_cards),
    }
    if mode_guidance:
        material["composition_guidance"] = mode_guidance

    if len(selected_cards) == 1:
        lead = "请结合患者完整四诊病历与检索到的单张主技能卡进行辨证论治并开具处方。"
    else:
        lead = "请结合患者完整四诊病历与检索到的两张技能卡，按所给权重参考主卡或主副卡合方进行辨证论治并开具处方。"

    return (
        f"{lead}以主方骨架和方义为基础，结合随症加减与避药规则，独立输出证候（syndrome）、治法（treatment）、方名/方义（formula）及按临床主次由高到低排序的 15 味规范中药（herbs，纯字符串数组，无重复）。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def _mode_text(w0: float, w1: float, mode: str) -> str:
    if mode == "dominant_primary":
        return (
            f"主卡主导模式（主卡权重 {w0:.0%}，副卡权重 {w1:.0%}）：以主卡为核心底方确定主证与主方骨干，"
            "副卡仅在患者出现其独有兼证时酌情补充 1–3 味对症药。"
        )
    return (
        f"主副互补合方模式（主卡权重 {w0:.0%}，互补副卡权重 {w1:.0%}）：主卡定主证底方，"
        "互补副卡用于补足主卡未覆盖的兼证加减，按主副权重综合取舍骨干与佐药。"
    )


def _paired_vs(rows: list[dict], arm_a: str, arm_b: str, keys: Sequence[str] = KEYS) -> dict[str, Any]:
    out = {}
    for i, k in enumerate(keys):
        a = np.array([r[arm_a][i] for r in rows], dtype=float) * 100.0
        b = np.array([r[arm_b][i] for r in rows], dtype=float) * 100.0
        out[k] = {
            arm_a: round(float(a.mean()), 4),
            arm_b: round(float(b.mean()), 4),
            "delta": round(float((a - b).mean()), 4),
            "bootstrap": s2.paired_bootstrap(a, b, n_boot=5000, seed=42),
        }
    for x, ph in zip(out.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in out.values()])):
        x["bootstrap"]["p_holm"] = ph
    return out


class _TimedPoolJudgeAdapter:
    def __init__(self, pool: RequestPool, tag: str):
        self.pool = pool
        self.tag = tag

    def chat_json(self, messages_in, *, task, sample_id, **kwargs):
        def validate(obj):
            if (type(obj.get("equivalent")) is bool and type(obj.get("score")) in (int, float)
                    and 0 <= obj["score"] <= 1 and type(obj.get("matched_gold_count")) is int):
                return obj
            return None

        res = self.pool.submit(task, digest(sample_id), messages_in, validate, (256, 384)).result()
        return SimpleNamespace(ok=True, data=res, raw="", endpoint_id=self.tag)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--judge_model", default="workbuddy-ai/kimi-k3.2-flash")
    ap.add_argument("--skip_judge", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load exact isolated Gancao-EMR Tier-2 train (18K) & val (n=500, 50/doc x 10 docs)
    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    tr_ord, va_ord = engine.get_tier2_gancao_split(g_tr_raw, g_va_raw, val_per_doc=50, seed=42)

    def _fmt(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "text_key": str(r["text_key"]),
                "doctor_id": str(r["doctor_id"]),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]

    tr_rows = _fmt(tr_ord)
    va_rows = _fmt(va_ord)
    # Blinded validation inputs ONLY before seal()!
    va_blind = [
        {
            "case_id": r["case_id"],
            "text_key": r["text_key"],
            "doctor_id": r["doctor_id"],
            "text": r["text"],
        }
        for r in va_rows
    ]
    va_ids = [r["case_id"] for r in va_blind]
    print(f"[FACTORIAL] Loaded Gancao Tier-2 train={len(tr_rows)}, val={len(va_blind)} (strictly isolated)", flush=True)

    # Fast-path: if all 7 arms are already sealed + Stage-4 latency exists, skip CPU refit!
    all_sealed_ready = (
        all((OUT_DIR / f"{arm}_predictions.jsonl").exists() and (OUT_DIR / f"{arm}_sealed.json").exists() for arm in ARM_ORDER)
        and (OUT_DIR / "stage4_llm_e2e_latency.json").exists()
    )
    prompt_char_stats: dict[str, dict[str, float]] = {}
    pool_snap: dict[str, Any] = {}
    journal_path = OUT_DIR / "factorial_requests.jsonl"
    n_active_cards = 451
    protocol = {
        "task": "v4_5_factorial_ablation_7arm",
        "split": "gancao_tier2_val_500",
        "model": "workbuddy-ai/deepseek-v4.1-flash",
        "version": "2",
    }

    if all_sealed_ready:
        print("[FACTORIAL] All 7 arms & Stage-4 latency already sealed on disk; reusing directly (0 API calls)!", flush=True)
        for arm in ARM_ORDER:
            disk = engine.read_jsonl(OUT_DIR / f"{arm}_predictions.jsonl")
            lens = [int(r.get("prompt_chars", 0)) for r in disk]
            prompt_char_stats[arm] = {
                "mean_chars": round(float(np.mean(lens)), 1),
                "median_chars": round(float(np.median(lens)), 1),
                "p95_chars": round(float(np.percentile(lens, 95)), 1),
            }
        prev_sum = OUT_DIR / "summary_factorial_ablation.json"
        if prev_sum.exists():
            prev_obj = read(prev_sum)
            pool_snap = prev_obj.get("pool_snapshot", {})
            n_active_cards = int(prev_obj.get("n_cards", 451))
    else:
        # 2. Build locked 451 PolicyV2 cards on train ONLY
        v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
        stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
        for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
            if s_idx == 3:
                stream.advance_to(tr_rows, tgt - 512, replay_counterfactual=False, flush=False)
                stream.advance_to(tr_rows, tgt, replay_counterfactual=True, flush=True)
            else:
                stream.advance_to(tr_rows, tgt, replay_counterfactual=False, flush=True)
        n_active_cards = len(stream.state.cards)
        print(f"[FACTORIAL] Active cards C={n_active_cards}", flush=True)

        # Load exact pre-induced unrevised PolicyV2 cards from disk
        cmap: dict[tuple[int, int], dict] = {}
        for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
            if cdir.is_dir():
                for p in sorted(cdir.glob("*.json")):
                    parts = p.stem.split("_")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        obj = read(p).get("card")
                        if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                            cmap[(int(parts[0]), int(parts[1]))] = obj

        active_cards = []
        for idx, c in enumerate(stream.state.cards):
            key = (int(c.uid), int(c.refreshed))
            if key not in cmap:
                raise RuntimeError(f"Missing pre-induced card {key}")
            card = dict(cmap[key])
            card["card_id"] = f"U{int(c.uid):04d}"
            card["cluster"] = idx
            active_cards.append(card)

        inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
        active_uids = [int(c.uid) for c in stream.state.cards]
        ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
        ledger_by_uid = {int(x["uid"]): x for x in ledger_list}

        # 3. Compile shared prefix node, CDM-SP routers (Top-2 & OSP), and Direct Supervised TF-IDF Ridge
        va_texts = [r["text"] for r in va_blind]
        node = stream.node_cache.build(va_texts)

        r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
        out_osp = r_osp.route(node.q, measure_timing=True)

        r_top2 = type(r_osp)(
            proj_p=r_osp.proj_p, card_m=r_osp.card_m, top30=r_osp.top30,
            card_top15=r_osp.card_top15, uids=r_osp.uids, sizes=r_osp.sizes,
            vocab=r_osp.vocab, words=r_osp.words, subspace_rank=r_osp.subspace_rank,
            n_train=r_osp.n_train, cfg=V4Config(lam=1.0, osp_alpha=0.0, use_osp=False, svd_rank=256),
        )
        out_top2 = r_top2.route(node.q, measure_timing=False)

        # Fit Direct Supervised TF-IDF Ridge (X_t -> Y_cent+ȳ & X_t -> ΔZ) in memory-lean 64-col chunks!
        print("[FACTORIAL] Fitting Direct Supervised TF-IDF Ridge (chunked 64-col Block-CG) on train prefix...", flush=True)
        t_dr = time.time()
        n_tr_eff, d_eff = node.train.shape
        v_y = len(node.vocab)
        y_raw = node.y.toarray().astype(np.float32)
        y_mean = y_raw.mean(axis=0, keepdims=True).astype(np.float64)
        z_raw = node.z.toarray().astype(np.float32)
        z_mean = z_raw.mean(axis=0, keepdims=True).astype(np.float64)

        # Exact rank-1 algebraic centering vector a1 = (X^T X + lam I)^{-1} X^T 1
        a1 = _solve_centered_projection(node.train, np.ones((n_tr_eff, 1), dtype=np.float32), lam=1.0)
        qa1 = np.asarray(node.q @ a1, dtype=np.float64)

        # Collect active feature indices across the 500 val queries so we only retain p_yc rows needed for cue weights!
        active_f = np.unique(node.q.indices)
        f_to_local = {int(col): i for i, col in enumerate(active_f)}
        p_yc_active = np.zeros((len(active_f), v_y), dtype=np.float32)
        sc_y_hat = np.zeros((node.q.shape[0], v_y), dtype=np.float64)
        sc_z_hat = np.zeros((node.q.shape[0], v_y), dtype=np.float64)
        sc_dz_hat = np.zeros((node.q.shape[0], v_y), dtype=np.float64)

        for c0 in range(0, v_y, 64):
            c1 = min(v_y, c0 + 64)
            p_y_ch = _solve_centered_projection(node.train, y_raw[:, c0:c1], lam=1.0)
            p_yc_ch = p_y_ch - (a1 @ y_mean[:, c0:c1].astype(np.float32))
            sc_y_hat[:, c0:c1] = np.asarray(node.q @ p_yc_ch, dtype=np.float64) + y_mean[:, c0:c1]
            p_yc_active[:, c0:c1] = p_yc_ch[active_f]

            p_z_ch = _solve_centered_projection(node.train, z_raw[:, c0:c1], lam=1.0)
            qz_ch = np.asarray(node.q @ p_z_ch, dtype=np.float64)
            sc_z_hat[:, c0:c1] = qz_ch
            sc_dz_hat[:, c0:c1] = qz_ch - (qa1 @ z_mean[:, c0:c1])
        print(f"[FACTORIAL] Direct Ridge chunked solve done in {time.time() - t_dr:.1f}s (active_f={len(active_f)}/{d_eff})", flush=True)

        # Uncentered card prototypes on the EXACT SAME 451 PolicyV2 cards for Arm A0 (pure centering control!)
        m_raw_cards = unit(np.vstack([z_raw[card.ids].mean(axis=0) for card in stream.state.cards]).astype(np.float64))
        sc_uncent_cards = sc_z_hat @ m_raw_cards.T
        top2_uncent = rank(sc_uncent_cards, 2)
        w_u_raw = np.maximum(np.take_along_axis(sc_uncent_cards, top2_uncent, axis=1), 1e-4)
        nw_uncent = w_u_raw / np.maximum(w_u_raw.sum(axis=1, keepdims=True), 1e-8)

        herb_freq = y_mean.ravel()
        top30_ridge_cols = rank(sc_y_hat, 30)

        # Pre-build all 7 prompts per validation case (strictly blind to val gold!)
        prompts_by_arm: dict[str, list[tuple[dict[str, Any], str, dict[str, Any]]]] = {a: [] for a in ARM_ORDER}
        for j, row in enumerate(va_blind):
            txt = clean(row["text"])

            # A0: Uncentered Ridge-SP (X->Z) Top-2 on IDENTICAL 451 PolicyV2 cards (pure centering control)
            u0, u1 = int(top2_uncent[j, 0]), int(top2_uncent[j, 1])
            nw_u = [round(float(nw_uncent[j, 0]), 4), round(float(nw_uncent[j, 1]), 4)]
            p_a0 = build_flat_card_prompt(txt, [active_cards[u0], active_cards[u1]], nw_u)
            prompts_by_arm["A0_uncentered_top2_flat"].append((row, p_a0, {"card_uids": [int(active_cards[u0]["uid"]), int(active_cards[u1]["uid"])], "weights": nw_u}))

            # A1: Direct Ridge numerical predictions + active feature contributions (NO Markdown prose)
            cols30 = [int(c) for c in top30_ridge_cols[j]]
            herb_stats = []
            for rk, col in enumerate(cols30, 1):
                fp = float(herb_freq[col])
                herb_stats.append({
                    "rank": rk,
                    "herb": node.vocab[col],
                    "ridge_p": round(float(sc_y_hat[j, col]), 4),
                    "excess_z": round(float(sc_dz_hat[j, col]), 4),
                    "train_freq_pct": round(fp * 100.0, 1),
                    "group": "常驻高频" if fp >= 0.40 else "个性化非核心",
                })
            # Top-10 active patient tokens ranked by total positive L1 contribution to top-10 predicted herbs
            q_row = node.q[j]
            top10_cols = cols30[:10]
            feat_entries = []
            if q_row.nnz > 0:
                f_idx = q_row.indices
                f_val = q_row.data.astype(np.float64)
                loc_idx = np.asarray([f_to_local[int(c)] for c in f_idx], dtype=np.int32)
                contrib_mat = p_yc_active[loc_idx][:, top10_cols].astype(np.float64) * f_val[:, None]
                tot_pos = np.maximum(contrib_mat, 0.0).sum(axis=1)
                best_f = np.argsort(-tot_pos, kind="stable")[:10]
                for pos in best_f:
                    col_f = int(f_idx[pos])
                    tok = node.words[col_f] if col_f < len(node.words) else ""
                    if len(tok) < 2 or tot_pos[pos] <= 0.0:
                        continue
                    h_ord = np.argsort(-contrib_mat[pos], kind="stable")[:3]
                    linked = [f"{node.vocab[top10_cols[int(k)]]}({contrib_mat[pos, int(k)]:+.3f})" for k in h_ord if contrib_mat[pos, int(k)] > 0.0]
                    if linked:
                        feat_entries.append({"cue": tok, "top_herb_weights": linked})
            p_a1 = build_direct_ridge_stats_prompt(txt, herb_stats, feat_entries)
            prompts_by_arm["A1_direct_ridge_stats"].append((row, p_a1, {"top5_ridge": [node.vocab[c] for c in cols30[:5]]}))

            # A2: Centered Top-1 single card (flat)
            c1 = int(out_top2["indices"][j, 0])
            p_a2 = build_flat_card_prompt(txt, [active_cards[c1]], [1.0])
            prompts_by_arm["A2_centered_top1_flat"].append((row, p_a2, {"card_uids": [int(active_cards[c1]["uid"])], "weights": [1.0]}))

            # A3: Centered Top-2 (alpha=0, naive weights, flat)
            t2_0, t2_1 = int(out_top2["indices"][j, 0]), int(out_top2["indices"][j, 1])
            nw_t2 = [round(float(out_top2["norm_weights"][j, 0]), 4), round(float(out_top2["norm_weights"][j, 1]), 4)]
            p_a3 = build_flat_card_prompt(txt, [active_cards[t2_0], active_cards[t2_1]], nw_t2)
            prompts_by_arm["A3_centered_top2_alpha0"].append((row, p_a3, {"card_uids": [int(active_cards[t2_0]["uid"]), int(active_cards[t2_1]["uid"])], "weights": nw_t2}))

            # A4: Damped Pursuit (alpha=0.8) + equal 50/50 weights (flat)
            o_0, o_1 = int(out_osp["indices"][j, 0]), int(out_osp["indices"][j, 1])
            p_a4 = build_flat_card_prompt(txt, [active_cards[o_0], active_cards[o_1]], [0.5, 0.5])
            prompts_by_arm["A4_osp_equal50_flat"].append((row, p_a4, {"card_uids": [int(active_cards[o_0]["uid"]), int(active_cards[o_1]["uid"])], "weights": [0.5, 0.5]}))

            # A5: Damped Pursuit (alpha=0.8) + NNLS weights + mode signal (flat non-tiered card rendering)
            nw_osp = [round(float(out_osp["norm_weights"][j, 0]), 4), round(float(out_osp["norm_weights"][j, 1]), 4)]
            mode = str(out_osp["modes"][j])
            p_a5 = build_flat_card_prompt(
                txt,
                [active_cards[o_0], active_cards[o_1]],
                nw_osp,
                mode_guidance=_mode_text(nw_osp[0], nw_osp[1], mode),
            )
            prompts_by_arm["A5_osp_nnls_flat"].append((row, p_a5, {"card_uids": [int(active_cards[o_0]["uid"]), int(active_cards[o_1]["uid"])], "weights": nw_osp, "mode": mode}))

            # A6: Full RSME (+ Grounded Tiered Markdown rendering + Growth Ledger)
            sel_cards = [active_cards[o_0], active_cards[o_1]]
            sel_ledgers = [ledger_by_uid.get(int(sel_cards[0]["uid"])), ledger_by_uid.get(int(sel_cards[1]["uid"]))]
            p_a6 = build_v4_reader_prompt(txt, sel_cards, nw_osp, mode, ledger_records=sel_ledgers)
            prompts_by_arm["A6_full_rsme_tiered"].append((row, p_a6, {"card_uids": [int(sel_cards[0]["uid"]), int(sel_cards[1]["uid"])], "weights": nw_osp, "mode": mode}))

        # Report matched prompt char budgets before API calls
        prompt_char_stats = {}
        for arm in ARM_ORDER:
            lens = [len(p) for _, p, _ in prompts_by_arm[arm]]
            prompt_char_stats[arm] = {
                "mean_chars": round(float(np.mean(lens)), 1),
                "median_chars": round(float(np.median(lens)), 1),
                "p95_chars": round(float(np.percentile(lens, 95)), 1),
            }
            print(f"  [PROMPT BUDGET] {arm:25s}: mean={prompt_char_stats[arm]['mean_chars']:.0f} chars, median={prompt_char_stats[arm]['median_chars']:.0f}", flush=True)

        # 4. Run all 7 frozen-LLM arms with pre-reveal atomic seal() + live wall-clock latency capture
        protocol = {
            "task": "v4_5_factorial_ablation_7arm",
            "split": "gancao_tier2_val_500",
            "model": "workbuddy-ai/deepseek-v4.1-flash",
            "version": "2",
        }
        client, traffic = engine.make_workbuddy_client(OUT_DIR / "factorial_workbuddy.sqlite", workers=args.workers, max_tokens=1024)
        journal_path = OUT_DIR / "factorial_requests.jsonl"
        pool = RequestPool(client, traffic, args.workers, protocol, journal_path)

        arm_latency: dict[str, dict[str, Any]] = {}
        arm_receipts: dict[str, dict[str, Any]] = {}
        try:
            for arm in ARM_ORDER:
                pred_path = OUT_DIR / f"{arm}_predictions.jsonl"
                seal_path = OUT_DIR / f"{arm}_sealed.json"
                if pred_path.exists() and seal_path.exists():
                    rec = read(seal_path)
                    if rec["sha256"] == engine.sha256_file(pred_path) and rec["ids_sha256"] == digest(va_ids):
                        arm_receipts[arm] = rec
                        print(f"[FACTORIAL] Reusing sealed {arm} ({rec['count']} cases)", flush=True)
                        continue

                t_arm = time.time()
                jobs = []
                for row, prompt, meta in prompts_by_arm[arm]:
                    ident = [arm, row["case_id"], digest(prompt)]
                    t_sub = perf_counter_ns()
                    fut = pool.submit(
                        f"fac_{arm}",
                        ident,
                        messages(_READER_SYSTEM_PROMPT, prompt),
                        lambda data: normalize_reader(data, norm),
                        (1024, 2048),
                    )
                    jobs.append((row, len(prompt), meta, t_sub, fut))

                rows_out = []
                lat_ms = []
                for row, p_len, meta, t_sub, fut in jobs:
                    pred = fut.result()
                    dt_ms = (perf_counter_ns() - t_sub) / 1e6
                    lat_ms.append(dt_ms)
                    rows_out.append({
                        "case_id": row["case_id"],
                        "text_key": row["text_key"],
                        "doctor_id": row["doctor_id"],
                        "method": arm,
                        **pred,
                        "prompt_chars": p_len,
                        "meta": meta,
                    })

                receipt = seal(pred_path, rows_out, va_ids)
                receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
                receipt["elapsed_sec"] = round(time.time() - t_arm, 2)
                engine.atomic_write_json(seal_path, receipt)
                arm_receipts[arm] = receipt
                print(f"[SEALED] {arm}: {len(rows_out)} cases in {receipt['elapsed_sec']}s (sha={receipt['sha256'][:12]})", flush=True)

            # Measure strictly UNCACHED single-request Stage-4 LLM E2E latency on 20 live sequential calls!
            # Uses a brand-new temporary SQLite cache with allow_legacy_cache_fallback=False and asserts
            # res.cached is False on every single call so SQLite cache hits can NEVER distort latency.
            lat_file = OUT_DIR / "stage4_llm_e2e_latency.json"
            if not lat_file.exists():
                print("[FACTORIAL] Measuring strictly UNCACHED single-request Stage-4 LLM E2E latency (2 warmup + 20 live calls)...", flush=True)
                with tempfile.TemporaryDirectory() as tmpd:
                    tmp_db = Path(tmpd) / "uncached_probe.sqlite"
                    probe_client, _ = engine.make_workbuddy_client(tmp_db, workers=1, max_tokens=1024)
                    probe_client._allow_legacy_cache_fallback = False
                    seq_lat = []
                    try:
                        for idx in range(22):
                            row, prompt, _ = prompts_by_arm["A6_full_rsme_tiered"][idx]
                            t0 = perf_counter_ns()
                            res = probe_client.chat_json(
                                messages(_READER_SYSTEM_PROMPT, prompt),
                                task="stage4_latency_probe_live",
                                sample_id=f"live_probe_{idx}",
                                temperature=0.0,
                                max_tokens=1024,
                                extra_body={"reasoning_effort": "none"},
                            )
                            dt = (perf_counter_ns() - t0) / 1e6
                            if res.cached:
                                raise RuntimeError(f"Stage-4 latency probe unexpectedly hit cache on idx={idx}!")
                            if idx >= 2 and res.ok:
                                seq_lat.append(dt)
                    finally:
                        probe_client.close()
                if seq_lat:
                    lat_stats = {
                        "samples": len(seq_lat),
                        "cached_hits": 0,
                        "mean_ms": round(float(np.mean(seq_lat)), 1),
                        "p50_ms": round(float(np.median(seq_lat)), 1),
                        "p95_ms": round(float(np.percentile(seq_lat, 95)), 1),
                        "min_ms": round(float(np.min(seq_lat)), 1),
                        "max_ms": round(float(np.max(seq_lat)), 1),
                    }
                    engine.atomic_write_json(lat_file, lat_stats)
                    print(f"  [STAGE-4 LLM E2E LIVE] n={lat_stats['samples']} (0 cached) p50={lat_stats['p50_ms']}ms p95={lat_stats['p95_ms']}ms mean={lat_stats['mean_ms']}ms", flush=True)
        finally:
            pool_snap = pool.snapshot()
            pool.close()

    # Extract exact API token usage per arm from journal
    tok_by_arm: dict[str, dict[str, list[int]]] = {a: {"prompt": [], "completion": [], "total": []} for a in ARM_ORDER}
    if journal_path.exists():
        with journal_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                ev = json.loads(ln)
                st = str(ev.get("stage", ""))
                if not ev.get("ok") or not st.startswith("fac_"):
                    continue
                arm_name = st[4:]
                if arm_name in tok_by_arm:
                    u = ev.get("usage") or {}
                    if u.get("prompt_tokens"):
                        tok_by_arm[arm_name]["prompt"].append(int(u["prompt_tokens"]))
                        tok_by_arm[arm_name]["completion"].append(int(u.get("completion_tokens", 0)))
                        tok_by_arm[arm_name]["total"].append(int(u.get("total_tokens", 0)))

    token_summary = {}
    for arm in ARM_ORDER:
        p_t = tok_by_arm[arm]["prompt"]
        c_t = tok_by_arm[arm]["completion"]
        token_summary[arm] = {
            "prompt_chars_mean": prompt_char_stats[arm]["mean_chars"],
            "prompt_tokens_mean": round(float(np.mean(p_t)), 1) if p_t else 0.0,
            "completion_tokens_mean": round(float(np.mean(c_t)), 1) if c_t else 0.0,
            "n_logged": len(p_t),
        }

    # 5. POST-SEAL SCORING ONLY: Verify all 6 seals, then read val golds
    arm_preds: dict[str, dict[str, dict]] = {}
    for arm in ARM_ORDER:
        p = OUT_DIR / f"{arm}_predictions.jsonl"
        rec = read(OUT_DIR / f"{arm}_sealed.json")
        if rec["sha256"] != engine.sha256_file(p) or rec["ids_sha256"] != digest(va_ids):
            raise ValueError(f"Seal verification failed for {arm}")
        disk = engine.read_jsonl(p)
        check_rows(disk, va_ids)
        arm_preds[arm] = {r["case_id"]: r for r in disk}

    # Also load sealed S2 v2 baseline on identical 500 cases for full bridge comparison
    v2_path = engine.S2_OUT / "preds" / "tier2" / "gancao" / "archskill_v2_eb_damr_4_step18000.jsonl"
    v2_preds = {r["case_id"]: r for r in engine.read_jsonl(v2_path)} if v2_path.exists() else {}

    cores = s2.core_herbs(tr_rows, threshold=0.40)
    scored_rows = []
    for row in va_rows:
        cid = row["case_id"]
        gold = row["herbs"]
        item: dict[str, Any] = {"case_id": cid, "doc": row["doctor_id"]}
        for arm in ARM_ORDER:
            item[arm] = score(arm_preds[arm][cid]["herbs"], gold, cores)
        if cid in v2_preds:
            item["S2_v2_eb_damr_4"] = score(v2_preds[cid]["herbs"], gold, cores)
        scored_rows.append(item)

    means = {}
    all_score_arms = (["S2_v2_eb_damr_4"] if v2_preds else []) + list(ARM_ORDER)
    for arm in all_score_arms:
        means[arm] = {
            m: round(float(np.mean([r[arm][i] for r in scored_rows]) * 100.0), 4)
            for i, m in enumerate(KEYS)
        }

    # Incremental single-factor contrasts on IDENTICAL 451 cards + Full RSME vs every earlier arm
    contrasts = {}
    step_pairs = [
        ("A3_vs_A0_pure_centering_451cards", "A3_centered_top2_alpha0", "A0_uncentered_top2_flat"),
        ("A2_vs_A1_card_prose_vs_ridge", "A2_centered_top1_flat", "A1_direct_ridge_stats"),
        ("A3_vs_A2_dual_card_necessity", "A3_centered_top2_alpha0", "A2_centered_top1_flat"),
        ("A4_vs_A3_osp_residual_pursuit", "A4_osp_equal50_flat", "A3_centered_top2_alpha0"),
        ("A5_vs_A4_nnls_weights_and_mode", "A5_osp_nnls_flat", "A4_osp_equal50_flat"),
        ("A6_vs_A5_grounded_tiered_synthesis_plus_ledger", "A6_full_rsme_tiered", "A5_osp_nnls_flat"),
        ("A6_vs_A0_full_rsme_vs_uncentered_451", "A6_full_rsme_tiered", "A0_uncentered_top2_flat"),
        ("A6_vs_A1_full_rsme_vs_ridge", "A6_full_rsme_tiered", "A1_direct_ridge_stats"),
        ("A6_vs_A2_full_rsme_vs_top1", "A6_full_rsme_tiered", "A2_centered_top1_flat"),
        ("A6_vs_A3_full_rsme_vs_top2", "A6_full_rsme_tiered", "A3_centered_top2_alpha0"),
        ("A6_vs_A4_full_rsme_vs_osp50", "A6_full_rsme_tiered", "A4_osp_equal50_flat"),
    ]
    if v2_preds:
        step_pairs.append(("A6_vs_S2_v2_ref_different_card_budget", "A6_full_rsme_tiered", "S2_v2_eb_damr_4"))

    for label, a, b in step_pairs:
        contrasts[label] = _paired_vs(scored_rows, a, b)

    # 6. Independent Cross-Family Rationale Judge on all 7 sealed arms + offline OLS length control!
    judge_summary: dict[str, Any] = {}
    if not args.skip_judge:
        gold_all = {r["case_id"]: r for r in engine.read_jsonl(engine.GC_GOLD)}
        j_path = OUT_DIR / "judge_factorial_7arm.json"
        if j_path.exists():
            j_scored = read(j_path)
            print("[FACTORIAL] Reusing cached 7-arm rationale judge scores", flush=True)
        else:
            print(f"[FACTORIAL] Running independent cross-family Judge ({args.judge_model}) across all 7 sealed arms...", flush=True)
            j_client, j_traffic = engine.make_workbuddy_client(OUT_DIR / "judge_factorial.sqlite", workers=args.workers, max_tokens=384)
            j_client.model = args.judge_model
            j_pool = RequestPool(j_client, j_traffic, args.workers, {"task": "v4_5_factorial_judge_7arm", "model": args.judge_model}, OUT_DIR / "judge_requests.jsonl")
            try:
                j_map = {
                    arm: LLMRationaleJudge(_TimedPoolJudgeAdapter(j_pool, args.judge_model), task_prefix=f"jf_{arm}")
                    for arm in ARM_ORDER
                }
                jobs = [(arm, cid, fld) for arm in ARM_ORDER for cid in va_ids for fld in ("syndrome", "treatment")]

                def _one_j(job):
                    arm, cid, fld = job
                    p_list = [clean(t) for t in arm_preds[arm][cid][fld]]
                    g_list = [clean(t) for t in gold_all[cid].get(fld, [])]
                    return arm, cid, fld, j_map[arm].judge(cid, fld, p_list, g_list)

                j_scored = {arm: {cid: {} for cid in va_ids} for arm in ARM_ORDER}
                with ThreadPoolExecutor(max_workers=args.workers) as ex:
                    for arm, cid, fld, r_j in ex.map(_one_j, jobs):
                        if not r_j["ok"]:
                            raise ValueError(f"Judge failed: {arm}/{cid}/{fld}")
                        j_scored[arm][cid][fld] = r_j
                engine.atomic_write_json(j_path, j_scored)
            finally:
                j_pool.close()

        # Summarize judge scores + paired contrasts + offline doctor-FE/length/item OLS control!
        doc_by_id = {r["case_id"]: r["doctor_id"] for r in va_rows}
        j_means = {}
        for arm in ARM_ORDER:
            s_sc = np.array([j_scored[arm][cid]["syndrome"]["score"] for cid in va_ids], dtype=float) * 100.0
            s_eq = np.array([1.0 if j_scored[arm][cid]["syndrome"]["equivalent"] else 0.0 for cid in va_ids], dtype=float) * 100.0
            t_sc = np.array([j_scored[arm][cid]["treatment"]["score"] for cid in va_ids], dtype=float) * 100.0
            t_eq = np.array([1.0 if j_scored[arm][cid]["treatment"]["equivalent"] else 0.0 for cid in va_ids], dtype=float) * 100.0
            j_means[arm] = {
                "syndrome_score": round(float(s_sc.mean()), 2),
                "syndrome_equiv_pct": round(float(s_eq.mean()), 2),
                "syndrome_avg_chars": round(float(np.mean([sum(len(str(x)) for x in arm_preds[arm][cid]["syndrome"]) for cid in va_ids])), 1),
                "treatment_score": round(float(t_sc.mean()), 2),
                "treatment_equiv_pct": round(float(t_eq.mean()), 2),
                "treatment_avg_chars": round(float(np.mean([sum(len(str(x)) for x in arm_preds[arm][cid]["treatment"]) for cid in va_ids])), 1),
            }

        j_pairs = {}
        for comp in ("A0_uncentered_top2_flat", "A1_direct_ridge_stats", "A2_centered_top1_flat", "A3_centered_top2_alpha0", "A4_osp_equal50_flat", "A5_osp_nnls_flat"):
            jp = {}
            for fld in ("syndrome", "treatment"):
                def _recs(arm_k):
                    return [
                        {
                            "cid": cid,
                            "doc": doc_by_id[cid],
                            "chars": sum(len(str(x)) for x in arm_preds[arm_k][cid][fld]),
                            "items": len(arm_preds[arm_k][cid][fld]),
                            "score": float(j_scored[arm_k][cid][fld]["score"]) * 100.0,
                            "equiv": 100.0 if j_scored[arm_k][cid][fld]["equivalent"] else 0.0,
                        }
                        for cid in va_ids
                    ]
                ra, rb = _recs("A6_full_rsme_tiered"), _recs(comp)
                xa = np.array([r["score"] for r in ra], dtype=float)
                xb = np.array([r["score"] for r in rb], dtype=float)
                jp[fld] = {
                    "delta": round(float((xa - xb).mean()), 4),
                    "bootstrap": s2.paired_bootstrap(xa, xb, n_boot=5000, seed=42),
                    "ols_length_controlled": s2.ols_length_controlled(ra, rb, "score", 3000, 42),
                }
            for ph, fld in zip(s2.holm_adjust([jp[f]["bootstrap"]["p"] for f in ("syndrome", "treatment")]), ("syndrome", "treatment")):
                jp[fld]["bootstrap"]["p_holm"] = ph
            for ph, fld in zip(s2.holm_adjust([jp[f]["ols_length_controlled"]["p"] for f in ("syndrome", "treatment")]), ("syndrome", "treatment")):
                jp[fld]["ols_length_controlled"]["p_holm"] = ph
            j_pairs[f"A6_vs_{comp}"] = jp
        judge_summary = {"judge_model": args.judge_model, "means": j_means, "paired_vs_A6": j_pairs}

    stage4_lat = read(OUT_DIR / "stage4_llm_e2e_latency.json") if (OUT_DIR / "stage4_llm_e2e_latency.json").exists() else {}

    summary = {
        "protocol": protocol,
        "n_val": len(va_rows),
        "n_cards": n_active_cards,
        "prompt_tokens": token_summary,
        "prescription_means": means,
        "paired_contrasts": contrasts,
        "rationale_judge": judge_summary,
        "stage4_llm_e2e_latency_ms": stage4_lat,
        "pool_snapshot": pool_snap,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    engine.atomic_write_json(OUT_DIR / "summary_factorial_ablation.json", summary)

    # Render concise markdown report
    lines = [
        "# ArchSkill v4 (RSME) 7-Arm Strictly Decoupled Frozen-LLM Factorial Ablation (Part 2)",
        "",
        f"> Dataset: `Gancao-EMR Tier-2 val` (`n=500`, 50/doc × 10 docs, **identical `C=451` unrevised PolicyV2 cards across all card arms**, frozen `DeepSeek-V4.1-Flash`, pre-reveal `seal()`, cross-family Judge `{args.judge_model}` + offline doctor-FE/length/item OLS control).",
        "",
        "## 1. Main 7-Arm Factorial Table (Prescription + Unseen Rationale + Prompt Budget)",
        "",
        "| Arm (Single-Factor Progression on Identical 451 Cards) | Prompt Chars / Tokens | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) | Syndrome Score (Eq.%) | Treatment Score (Eq.%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if "S2_v2_eb_damr_4" in means:
        m = means["S2_v2_eb_damr_4"]
        lines.append(f"| *External Ref: `S2 v2 (EB-DAMR-4)` (different card budget)* | — | {m['nc_f1@15']:.2f} | {m['f1@15']:.2f} | {m['p@5']:.2f} | — | — |")
    for arm in ARM_ORDER:
        m = means[arm]
        tk = token_summary[arm]
        jm = judge_summary.get("means", {}).get(arm, {})
        syn_s = f"{jm['syndrome_score']:.2f} ({jm['syndrome_equiv_pct']:.1f}%)" if jm else "—"
        trt_s = f"{jm['treatment_score']:.2f} ({jm['treatment_equiv_pct']:.1f}%)" if jm else "—"
        lines.append(
            f"| **`{arm}`** | {tk['prompt_chars_mean']:.0f} / {tk['prompt_tokens_mean']:.0f} "
            f"| **{m['nc_f1@15']:.2f}** | **{m['f1@15']:.2f}** | **{m['p@5']:.2f}** | {syn_s} | {trt_s} |"
        )

    lines += [
        "",
        "## 2. Single-Factor Causal Contrasts (5,000-Resample Paired Bootstrap, Holm-Corrected)",
        "",
        "| Factor Isolated (`Arm A − Arm B`) | `Δ NC-F1@15` (pp / `p_holm`) | `Δ F1@15` (pp / `p_holm`) | `Δ P@5` (pp / `p_holm`) |",
        "|---|---|---|---|",
    ]
    for label, ct in contrasts.items():
        lines.append(
            f"| `{label}` "
            f"| `{ct['nc_f1@15']['delta']:+.2f}` (p={ct['nc_f1@15']['bootstrap']['p_holm']:.4f}) "
            f"| `{ct['f1@15']['delta']:+.2f}` (p={ct['f1@15']['bootstrap']['p_holm']:.4f}) "
            f"| `{ct['p@5']['delta']:+.2f}` (p={ct['p@5']['bootstrap']['p_holm']:.4f}) |"
        )

    if judge_summary.get("paired_vs_A6"):
        lines += [
            "",
            "## 3. Unseen Clinical Rationale Contrasts (`A6 Full RSME − Comparator`, Cross-Family Judge + OLS Length Control)",
            "",
            "| Comparison | `Δ Syndrome` Raw (pp / `p_holm`) | `Δ Syndrome` OLS Length-Ctrl (pp / `p_holm`) | `Δ Treatment` Raw (pp / `p_holm`) | `Δ Treatment` OLS Length-Ctrl (pp / `p_holm`) |",
            "|---|---|---|---|---|",
        ]
        for label, jp in judge_summary["paired_vs_A6"].items():
            s_ols = jp["syndrome"]["ols_length_controlled"]
            t_ols = jp["treatment"]["ols_length_controlled"]
            lines.append(
                f"| `{label}` "
                f"| `{jp['syndrome']['delta']:+.2f}` (p={jp['syndrome']['bootstrap']['p_holm']:.4f}) "
                f"| `{s_ols['mean']:+.2f}` (p={s_ols['p_holm']:.4f}) "
                f"| `{jp['treatment']['delta']:+.2f}` (p={jp['treatment']['bootstrap']['p_holm']:.4f}) "
                f"| `{t_ols['mean']:+.2f}` (p={t_ols['p_holm']:.4f}) |"
            )

    if stage4_lat:
        lines += [
            "",
            "## 4. Live Stage-4 Frozen-LLM End-to-End Latency (Strictly Uncached Single Requests)",
            "",
            f"- Samples: `{stage4_lat['samples']}` (`cached_hits={stage4_lat.get('cached_hits', 0)}`) | **p50 = `{stage4_lat['p50_ms']:.1f} ms`** | p95 = `{stage4_lat['p95_ms']:.1f} ms` | mean = `{stage4_lat['mean_ms']:.1f} ms`",
        ]

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "report_factorial_ablation.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
