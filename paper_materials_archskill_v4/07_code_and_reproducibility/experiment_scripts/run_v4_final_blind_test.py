"""Locked One-Shot Final Blind Test on Canonical Frozen Gancao-EMR Test (5,000 cases).

Pre-registered locked configuration (`sota-archskill-v4-20261224`, commit `18b892c`):
  - `PolicyV2()`, `V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)`
  - Strictly trained ONLY on canonical `train` (18,000 cases); `val` (2,000) untouched;
    `test` (5,000) verified strictly disjoint via `assert_split_isolation(splits)`.

Three locked evaluation stages:
  A. Full 5,000-case canonical blind test (Zero-API):
     Case-RAG-5 (vote) / kNN-10 / ArchSkill v2 (EB-DAMR-4) / ArchSkill v4 (CDM-SP+OSP).
  B. Stratified 1,000-case canonical blind test (100/doctor x 10 doctors, seed=42,
     pure frozen `DeepSeek-V4.1-Flash`, 32 workers):
     `zero_shot_llm`, `case_rag_5` (18K raw cases), `archskill_v2` (EB-DAMR-4, 451 cards),
     `archskill_v4` (CDM-SP + OSP + Grounded Tiered Synthesis, 451 cards, 0 raw cases).
     ALL 4,000 predictions are atomically `seal()`-ed and SHA-256 verified before any
     test gold label is read for scoring.
  C. Independent cross-family Rationale Judge (`workbuddy-ai/kimi-k3.2-flash`, 32 workers)
     on all 1,000 sealed blind test cases (`archskill_v4` vs `archskill_v2` vs `case_rag_5`
     vs `zero_shot_llm`), including length/item/doctor-FE OLS audit.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import _bootstrap  # noqa: F401
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rskill" / "methods"))

import analyze_s2_final as s2
from archskill_scaling import list15, rank
from archskill_scaling_v2 import PolicyV2
from archskill_v3 import _build_eb_damr_4_operator, _score_eb_damr_4
from archskill_v4 import ArchSkillV4Stream, V4Config, compile_v4_router
from rskill.baselines import _PRESCRIBE_SYSTEM_PROMPT
from rskill.data import HerbNormalizer, apply_saved_splits, assert_split_isolation, load_gancao_emr
from rskill.methods.archskill_llm import build_stage_c_prompt
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, check_rows, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt

OUT = engine.ROOT / "runs" / "scaling_v4" / "v4_3_canonical_blind_test"
S3_CARDS_DIR = engine.ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
V4_CARDS_DIR = engine.ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
V4_LEDGERS_FILE = engine.ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "growth_ledgers_sample.json"
KEYS = ("nc_f1@15", "f1@15", "p@5")
write = engine.atomic_write_json
read_rows = engine.read_jsonl


def _paired_vs(rows: list[dict], arm_a: str, arm_b: str) -> dict[str, Any]:
    out = {}
    for i, k in enumerate(KEYS):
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


def _doctor_sign_flip_p(doc_deltas: list[float]) -> float:
    """Exact two-sided sign-flip permutation test across the 10 doctors."""
    arr = np.asarray(doc_deltas, dtype=float)
    obs = abs(float(arr.mean()))
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(arr)):
        total += 1
        if abs(float(np.mean(arr * np.asarray(signs)))) >= obs - 1e-12:
            exceed += 1
    return round(exceed / float(total), 6)


def _score_code_arrays(preds, gold_sets, vocab, core_set):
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
    return nc * 100.0, f1 * 100.0, p5 * 100.0


def _zero_shot_messages(text: str) -> list[dict[str, str]]:
    user_msg = (
        f"当前患者病历：\n{text}\n\n"
        "请给出当前患者的中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。"
    )
    return [{"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]


def _case_rag_messages(text: str, neighbors: list[tuple[float, str, tuple[str, ...]]]) -> list[dict[str, str]]:
    blocks = []
    for idx, (sim, n_text, n_herbs) in enumerate(neighbors, 1):
        snip = n_text[:320] + ("..." if len(n_text) > 320 else "")
        blocks.append(f"[参考病例{idx} 相似度={sim:.2f}]\n病历：{snip}\n专家处方：{'、'.join(n_herbs)}")
    ref_section = "\n\n".join(blocks)
    user_msg = (
        f"以下是检索到的 {len(neighbors)} 例相似历史病例及其专家处方（仅供参考，请结合当前患者具体症状辩证调整）：\n\n"
        f"{ref_section}\n\n"
        f"当前患者病历：\n{text}\n\n"
        "请给出当前患者的中医证候、治法、基础方剂及按重要性排序的完整中药处方（至少15味）JSON。"
    )
    return [{"role": "system", "content": _PRESCRIBE_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]


class _PoolJudgeAdapter:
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
    ap.add_argument("--llm_per_doc", type=int, default=100, help="Stratified blind test cases per doctor (100 -> 1,000 total)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--judge_model", default="workbuddy-ai/kimi-k3.2-flash")
    ap.add_argument("--skip_judge", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load canonical Gancao-EMR and verify strict split isolation (train 18K / val 2K / test 5K)
    print("[BLIND TEST] Loading canonical Gancao-EMR and verifying split isolation...", flush=True)
    cases, golds = load_gancao_emr(engine.ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    splits = apply_saved_splits(cases, engine.ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    assert_split_isolation(splits)

    # Align train order identically to S2/S3/v4 interleaved 10-doctor stream (`get_tier2_gancao_split`, seed=42)
    iso_tr, iso_va, _ = engine.load_isolated_gancao(norm)
    iso_tr_ordered, _ = engine.get_tier2_gancao_split(iso_tr, iso_va, val_per_doc=50, seed=42)
    tr_by_id = {c.case_id: c for c in splits["train"]}
    if set(r["case_id"] for r in iso_tr_ordered) != set(tr_by_id):
        raise ValueError("Canonical train IDs mismatch isolated train cache")
    tr_rows = [
        {
            "case_id": r["case_id"],
            "text_key": r["text_key"],
            "doctor_id": r["doctor_id"],
            "split": "train",
            "text": r["text"],
            "herbs": tuple(norm.normalize_list(r["herbs"])),
        }
        for r in iso_tr_ordered
    ]

    # Canonical test (5,000 cases): strictly blind inputs first; gold kept separated until post-seal scoring!
    test_cases = sorted(splits["test"], key=lambda c: (c.doctor_id, c.case_id))
    if len(test_cases) != 5000:
        raise ValueError(f"Expected 5000 canonical test cases, got {len(test_cases)}")
    test_blind = [
        {
            "case_id": c.case_id,
            "text_key": c.text_key,
            "doctor_id": c.doctor_id,
            "split": "test",
            "text": c.text,
        }
        for c in test_cases
    ]

    # Deterministic stratified 1,000-case real-LLM blind test subset (100/doc x 10 docs, seed=42)
    by_doc: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(test_blind):
        by_doc[r["doctor_id"]].append(idx)
    rng = random.Random(42)
    llm_test_indices: list[int] = []
    for doc in sorted(by_doc):
        idxs = list(by_doc[doc])
        rng.shuffle(idxs)
        llm_test_indices.extend(sorted(idxs[: args.llm_per_doc]))
    llm_test_indices.sort()
    llm_test_blind = [test_blind[i] for i in llm_test_indices]
    llm_test_ids = [r["case_id"] for r in llm_test_blind]
    print(f"[BLIND TEST] Verified train={len(tr_rows)}, canonical_test={len(test_blind)}, llm_stratified={len(llm_test_blind)}", flush=True)

    # 2. Build locked PolicyV2 + V4 stream on train ONLY (zero val/test touched!)
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(tr_rows, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(tr_rows, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(tr_rows, tgt, replay_counterfactual=False, flush=True)
    print(f"[BLIND TEST] Locked PolicyV2 library ready: C={len(stream.state.cards)} active cards (compression={len(tr_rows)/len(stream.state.cards):.1f}x)", flush=True)

    # Load exact pre-induced unrevised 451 PolicyV2 cards
    cards_map: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cards_map[(int(parts[0]), int(parts[1]))] = obj
    active_cards = []
    for idx, c in enumerate(stream.state.cards):
        key = (int(c.uid), int(c.refreshed))
        if key not in cards_map:
            raise RuntimeError(f"Missing pre-induced PolicyV2 card {key}")
        card = dict(cards_map[key])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        active_cards.append(card)

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}

    # Compile routers strictly on blinded 5,000 test texts
    print("[BLIND TEST] Compiling v2 (EB-DAMR-4) and v4 (CDM-SP+OSP) routers on 5,000 blind test queries...", flush=True)
    t_comp = time.time()
    node = stream.node_cache.build([r["text"] for r in test_blind])
    b_v2 = _build_eb_damr_4_operator(node, stream.state.cards)
    sc_v2 = _score_eb_damr_4(node.q, b_v2)
    id_v2 = rank(sc_v2, 2)
    wt_v2_raw = np.maximum(np.take_along_axis(sc_v2, id_v2, 1), 1e-4)
    nw_v2 = wt_v2_raw / np.maximum(wt_v2_raw.sum(axis=1, keepdims=True), 1e-8)
    agg_v2 = wt_v2_raw[:, 0:1] * b_v2["top30"][id_v2[:, 0]] + wt_v2_raw[:, 1:2] * b_v2["top30"][id_v2[:, 1]]
    preds_v2_5k = list15(agg_v2)

    router_v4 = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_v4_5k = router_v4.route(node.q, measure_timing=True)
    # Also Top-2 ablation reusing identical projection
    router_top2 = type(router_v4)(
        proj_p=router_v4.proj_p, card_m=router_v4.card_m, top30=router_v4.top30,
        card_top15=router_v4.card_top15, uids=router_v4.uids, sizes=router_v4.sizes,
        vocab=router_v4.vocab, words=router_v4.words, subspace_rank=router_v4.subspace_rank,
        n_train=router_v4.n_train, cfg=V4Config(lam=1.0, osp_alpha=0.0, use_osp=False, svd_rank=256),
    )
    out_top2_5k = router_top2.route(node.q, measure_timing=False)
    print(f"[BLIND TEST] Routers compiled & routed 5,000 test cases in {time.time()-t_comp:.1f}s (v4 p50={out_v4_5k['timing']['p50_ms']:.3f}ms)", flush=True)

    # Also compute exact 18K TF-IDF Top-5 / Top-10 neighbors for Case-RAG-5 & kNN-10 (chunked for low RAM!)
    print("[BLIND TEST] Computing exact 18K TF-IDF neighbors for Case-RAG-5 & kNN-10...", flush=True)
    tr_x_t = node.train.T.tocsr()
    y_tr_csr = node.y.tocsr()
    preds_rag5_5k, preds_knn10_5k = [], []
    llm_rag_neighbors: dict[int, list[tuple[float, str, tuple[str, ...]]]] = {}
    llm_idx_set = set(llm_test_indices)
    chunk = 250
    for s0 in range(0, len(test_blind), chunk):
        s1 = min(len(test_blind), s0 + chunk)
        sims = (node.q[s0:s1] @ tr_x_t).toarray().astype(np.float32)
        top10 = np.argpartition(-sims, 10, axis=1)[:, :10]
        rows_ar = np.arange(s1 - s0)[:, None]
        vals10 = sims[rows_ar, top10]
        ord10 = np.argsort(-vals10, axis=1)
        top10 = top10[rows_ar, ord10]
        vals10 = np.maximum(vals10[rows_ar, ord10], 1e-4)
        for li in range(s1 - s0):
            gi = s0 + li
            idx5 = top10[li, :5]
            w5 = vals10[li, :5]
            v5 = np.asarray(w5 @ y_tr_csr[idx5], dtype=np.float32).ravel()
            preds_rag5_5k.append(list15(v5[None, :])[0])
            idx10 = top10[li, :10]
            w10 = vals10[li, :10]
            v10 = np.asarray(w10 @ y_tr_csr[idx10], dtype=np.float32).ravel()
            preds_knn10_5k.append(list15(v10[None, :])[0])
            if gi in llm_idx_set:
                llm_rag_neighbors[gi] = [
                    (float(w5[k]), clean(tr_rows[int(idx5[k])]["text"]), tr_rows[int(idx5[k])]["herbs"])
                    for k in range(5)
                ]

    # 3. PART B: Run locked 4-arm Real-LLM Blind Test (1,000 stratified cases, pre-reveal SEAL before any gold!)
    arms = ("zero_shot_llm", "case_rag_5", "archskill_v2", "archskill_v4")
    protocol = {
        "milestone": "sota-archskill-v4-20261224",
        "commit": "18b892c",
        "split": "canonical_gancao_test_stratified_1000",
        "seed": 42,
        "v4_cfg": asdict(v4_cfg),
        "policy": asdict(PolicyV2()),
        "model": "workbuddy-ai/deepseek-v4.1-flash",
    }

    need_llm = any(
        not ((OUT / f"{arm}_predictions.jsonl").exists() and (OUT / f"{arm}_sealed.json").exists())
        for arm in arms
    )
    wb_usage = {}
    if need_llm:
        wb_client, wb_traffic = engine.make_workbuddy_client(OUT / "workbuddy_blind.sqlite", workers=args.workers, max_tokens=2048)
        pool = RequestPool(wb_client, wb_traffic, args.workers, protocol, OUT / "workbuddy_requests.jsonl")
        try:
            for arm in arms:
                p_path = OUT / f"{arm}_predictions.jsonl"
                s_path = OUT / f"{arm}_sealed.json"
                if p_path.exists() and s_path.exists() and read(s_path)["sha256"] == engine.sha256_file(p_path):
                    print(f"[BLIND LLM] Reusing sealed {arm}", flush=True)
                    continue
                jobs = []
                for gi in llm_test_indices:
                    row = test_blind[gi]
                    txt = clean(row["text"])
                    if arm == "zero_shot_llm":
                        msgs = _zero_shot_messages(txt)
                        meta = {}
                    elif arm == "case_rag_5":
                        msgs = _case_rag_messages(txt, llm_rag_neighbors[gi])
                        meta = {"k": 5}
                    elif arm == "archskill_v2":
                        c1, c2 = int(id_v2[gi, 0]), int(id_v2[gi, 1])
                        sel = [active_cards[c1], active_cards[c2]]
                        w = [round(float(nw_v2[gi, 0]), 4), round(float(nw_v2[gi, 1]), 4)]
                        prompt = build_stage_c_prompt("archskill_centroid_purellm", txt, sel, [0, 1], w)
                        msgs = messages(_READER_SYSTEM_PROMPT, prompt)
                        meta = {"route_card_ids": [c["card_id"] for c in sel], "route_weights": w}
                    elif arm == "archskill_v4":
                        c1, c2 = int(out_v4_5k["indices"][gi, 0]), int(out_v4_5k["indices"][gi, 1])
                        sel = [active_cards[c1], active_cards[c2]]
                        w = [round(float(out_v4_5k["norm_weights"][gi, 0]), 4), round(float(out_v4_5k["norm_weights"][gi, 1]), 4)]
                        mode = str(out_v4_5k["modes"][gi])
                        sel_led = [ledger_by_uid.get(int(sel[0]["uid"])), ledger_by_uid.get(int(sel[1]["uid"]))]
                        prompt = build_v4_reader_prompt(txt, sel, w, mode, ledger_records=sel_led)
                        msgs = messages(_READER_SYSTEM_PROMPT, prompt)
                        meta = {"route_card_ids": [c["card_id"] for c in sel], "route_weights": w, "composition_mode": mode}
                    else:
                        raise ValueError(arm)

                    fut = pool.submit(
                        f"blind_{arm}",
                        ["blind_test_v4", arm, digest(row["case_id"])],
                        msgs,
                        lambda data: normalize_reader(data, norm),
                        (1024, 2048),
                    )
                    jobs.append((row, meta, fut))

                rows_out = []
                for row, meta, fut in jobs:
                    rows_out.append({
                        "case_id": row["case_id"],
                        "text_key": row["text_key"],
                        "doctor_id": row["doctor_id"],
                        "method": arm,
                        **fut.result(),
                        **meta,
                    })
                receipt = seal(p_path, rows_out, llm_test_ids)
                receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
                write(s_path, receipt)
                print(f"[BLIND LLM] Sealed {arm}: {len(rows_out)} cases (sha={receipt['sha256'][:12]})", flush=True)
        finally:
            wb_usage = pool.snapshot()
            write(OUT / "workbuddy_usage.json", wb_usage)
            pool.close()

    # 4. POST-SEAL SCORING BARRIER: Verify all 4 LLM seals BEFORE reading ANY test gold label!
    arm_pred_maps: dict[str, dict[str, dict]] = {}
    seals = {}
    for arm in arms:
        p_path = OUT / f"{arm}_predictions.jsonl"
        rec = read(OUT / f"{arm}_sealed.json")
        if rec["sha256"] != engine.sha256_file(p_path) or rec["ids_sha256"] != digest(llm_test_ids):
            raise ValueError(f"Blind test seal failed for {arm}")
        disk = read_rows(p_path)
        check_rows(disk, llm_test_ids)
        arm_pred_maps[arm] = {r["case_id"]: r for r in disk}
        seals[arm] = rec

    # NOW decode test gold labels (train 40% core herb mask strictly from train 18K)
    core40 = s2.core_herbs(tr_rows, threshold=0.40)
    test_gold_herbs_5k = [set(golds[r["case_id"]].herbs) for r in test_blind]

    # Score Part A (Full 5,000-case canonical blind test, Zero-API)
    z_arms = {
        "case_rag_5_vote": _score_code_arrays(preds_rag5_5k, test_gold_herbs_5k, node.vocab, core40),
        "knn_10": _score_code_arrays(preds_knn10_5k, test_gold_herbs_5k, node.vocab, core40),
        "archskill_v2_eb_damr_4": _score_code_arrays(preds_v2_5k, test_gold_herbs_5k, node.vocab, core40),
        "archskill_v4_cdm_top2": _score_code_arrays(out_top2_5k["pred"], test_gold_herbs_5k, node.vocab, core40),
        "archskill_v4_cdm_osp": _score_code_arrays(out_v4_5k["pred"], test_gold_herbs_5k, node.vocab, core40),
    }
    part_a = {
        "n": 5000,
        "v4_query_latency_ms": out_v4_5k["timing"],
        "means": {
            k: {m: round(float(np.mean(arr[i])), 4) for i, m in enumerate(KEYS)}
            for k, arr in z_arms.items()
        },
        "paired_v4_vs_v2": {},
        "paired_v4_vs_rag5": {},
        "paired_v4_vs_knn10": {},
    }
    for ref_k, out_k in (("archskill_v2_eb_damr_4", "paired_v4_vs_v2"), ("case_rag_5_vote", "paired_v4_vs_rag5"), ("knn_10", "paired_v4_vs_knn10")):
        d = {}
        for i, m in enumerate(KEYS):
            a_arr, b_arr = z_arms["archskill_v4_cdm_osp"][i], z_arms[ref_k][i]
            d[m] = {"delta": round(float(np.mean(a_arr - b_arr)), 4), "bootstrap": s2.paired_bootstrap(a_arr, b_arr, 5000, 42)}
        for x, ph in zip(d.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in d.values()])):
            x["bootstrap"]["p_holm"] = ph
        part_a[out_k] = d
    print("[BLIND 5K ZERO-API]", json.dumps(part_a["means"], ensure_ascii=False), flush=True)

    # Score Part B (Stratified 1,000-case canonical blind test, Real Frozen LLM)
    llm_rows = []
    for row in llm_test_blind:
        cid = row["case_id"]
        g_herbs = golds[cid].herbs
        item = {"case_id": cid, "doc": row["doctor_id"]}
        for arm in arms:
            item[arm] = score(arm_pred_maps[arm][cid]["herbs"], g_herbs, core40)
        llm_rows.append(item)

    part_b: dict[str, Any] = {
        "n": len(llm_rows),
        "means": {
            arm: {m: round(float(np.mean([r[arm][i] for r in llm_rows]) * 100.0), 4) for i, m in enumerate(KEYS)}
            for arm in arms
        },
        "paired": {
            "v4_vs_v2": _paired_vs(llm_rows, "archskill_v4", "archskill_v2"),
            "v4_vs_case_rag_5": _paired_vs(llm_rows, "archskill_v4", "case_rag_5"),
            "v4_vs_zero_shot": _paired_vs(llm_rows, "archskill_v4", "zero_shot_llm"),
        },
        "by_doctor_v4_vs_v2": {},
        "by_doctor_v4_vs_rag5": {},
        "doctor_level_sign_flip_p": {},
    }
    docs_sorted = sorted({r["doc"] for r in llm_rows})
    for d in docs_sorted:
        sub = [r for r in llm_rows if r["doc"] == d]
        part_b["by_doctor_v4_vs_v2"][d] = _paired_vs(sub, "archskill_v4", "archskill_v2")
        part_b["by_doctor_v4_vs_rag5"][d] = _paired_vs(sub, "archskill_v4", "case_rag_5")
    for ref_name, by_d in (("v4_vs_v2", part_b["by_doctor_v4_vs_v2"]), ("v4_vs_rag5", part_b["by_doctor_v4_vs_rag5"])):
        part_b["doctor_level_sign_flip_p"][ref_name] = {
            k: {
                "wins": sum(1 for d in docs_sorted if by_d[d][k]["delta"] > 0),
                "p_exact": _doctor_sign_flip_p([by_d[d][k]["delta"] for d in docs_sorted]),
            }
            for k in KEYS
        }
    print("[BLIND 1K REAL-LLM]", json.dumps(part_b["means"], ensure_ascii=False), flush=True)

    # 5. PART C: Independent Cross-Family Rationale Judge on all 1,000 sealed blind test cases
    part_c: dict[str, Any] = {}
    if not args.skip_judge:
        j_arms = ("archskill_v4", "archskill_v2", "case_rag_5", "zero_shot_llm")
        j_proto = {"task": "blind_test_1k_judge", "judge_model": args.judge_model}
        j_client, j_traffic = engine.make_workbuddy_client(OUT / "judge_blind.sqlite", workers=args.workers, max_tokens=384)
        j_client.model = args.judge_model
        j_pool = RequestPool(j_client, j_traffic, args.workers, j_proto, OUT / "judge_requests.jsonl")
        try:
            j_map = {
                arm: LLMRationaleJudge(_PoolJudgeAdapter(j_pool, args.judge_model), task_prefix=f"bt_{arm}")
                for arm in j_arms
            }
            jobs = [(arm, cid, fld) for arm in j_arms for cid in llm_test_ids for fld in ("syndrome", "treatment")]

            def _one(job):
                arm, cid, fld = job
                p_list = [clean(t) for t in arm_pred_maps[arm][cid][fld]]
                g_raw = golds[cid].syndrome if fld == "syndrome" else golds[cid].treatment
                g_list = [clean(t) for t in g_raw]
                return arm, cid, fld, j_map[arm].judge(cid, fld, p_list, g_list)

            scored = {arm: {cid: {} for cid in llm_test_ids} for arm in j_arms}
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for arm, cid, fld, r_j in ex.map(_one, jobs):
                    if not r_j["ok"]:
                        raise ValueError(f"Judge failed: {arm}/{cid}/{fld}")
                    scored[arm][cid][fld] = r_j
            write(OUT / "judge_blind_1k.json", scored)

            doctors_map = {r["case_id"]: r["doctor_id"] for r in llm_test_blind}
            part_c = {"judge_model": args.judge_model, "n": len(llm_test_ids), "means": {}, "paired": {}}
            for arm in j_arms:
                part_c["means"][arm] = {}
                for fld in ("syndrome", "treatment"):
                    part_c["means"][arm][fld] = {
                        "score": round(float(np.mean([scored[arm][cid][fld]["score"] * 100.0 for cid in llm_test_ids])), 2),
                        "equiv": round(float(np.mean([scored[arm][cid][fld]["equivalent"] * 100.0 for cid in llm_test_ids])), 2),
                    }
            for ctrl in ("archskill_v2", "case_rag_5", "zero_shot_llm"):
                cmp = {}
                for fld in ("syndrome", "treatment"):
                    def _recs(ak):
                        return [
                            {
                                "cid": cid,
                                "doc": doctors_map[cid],
                                "chars": sum(len(str(x)) for x in arm_pred_maps[ak][cid][fld]),
                                "items": len(arm_pred_maps[ak][cid][fld]),
                                "score": float(scored[ak][cid][fld]["score"]) * 100.0,
                                "equiv": float(scored[ak][cid][fld]["equivalent"]) * 100.0,
                            }
                            for cid in llm_test_ids
                        ]
                    ra, rb = _recs("archskill_v4"), _recs(ctrl)
                    cmp[fld] = {}
                    for m in ("score", "equiv"):
                        xa = np.array([r[m] for r in ra], dtype=float)
                        xb = np.array([r[m] for r in rb], dtype=float)
                        cmp[fld][m] = {
                            "raw": s2.paired_bootstrap(xa, xb, 5000, 42),
                            "ols": s2.ols_length_controlled(ra, rb, m, 3000, 42),
                        }
                for kind in ("raw", "ols"):
                    rps = [cmp[f][m][kind] for f in ("syndrome", "treatment") for m in ("score", "equiv")]
                    for rp, ph in zip(rps, s2.holm_adjust([v["p"] for v in rps])):
                        rp["p_holm"] = ph
                part_c["paired"][f"v4_vs_{ctrl}"] = cmp
            print("[BLIND 1K JUDGE]", json.dumps(part_c["means"], ensure_ascii=False), flush=True)
        finally:
            part_c["usage"] = j_pool.snapshot()
            j_pool.close()

    summary = {
        "protocol": protocol,
        "n_cards": len(active_cards),
        "compression_ratio": round(len(tr_rows) / len(active_cards), 1),
        "seals": seals,
        "part_a_zero_api_5k": part_a,
        "part_b_real_llm_1k": part_b,
        "part_c_judge_1k": part_c,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    write(OUT / "summary_blind_test.json", summary)

    # Render full Chinese blind-test report
    lines = [
        "# ArchSkill v4 (RSME) 规范冻结测试集（Gancao-EMR Test）一次性最终开盲评测报告",
        "",
        f"> 锁定基线：`sota-archskill-v4-20261224` (`18b892c`) · 训练库：规范 `train 18,000`（`451` 张卡，40× 压缩，推理零原例）· 严格隔离校验通过（`train/val/test` 病例与患者组 0 重叠）· 全部预测 `seal()` 落盘校验后一次性揭晓测试金标。",
        "",
        "## 1. 全量 5,000 例规范 Blind Test（零 API 离线路由对比）",
        "",
        "| 方法 | 推理驻留 | NC-F1@15 | F1@15 | P@5 | vs `v4` 差值 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for k, label, mem in (
        ("case_rag_5_vote", "Case-RAG-5 (投票)", "18,000 原始病例"),
        ("knn_10", "kNN-10", "18,000 原始病例"),
        ("archskill_v2_eb_damr_4", "ArchSkill v2 (`EB-DAMR-4`)", "451 技能卡 (0 原例)"),
        ("archskill_v4_cdm_top2", "ArchSkill v4 (`CDM-SP Top-2`)", "451 技能卡 (0 原例)"),
        ("archskill_v4_cdm_osp", "**ArchSkill v4 (`CDM-SP + OSP`)**", "**451 技能卡 (0 原例, 0.2ms)**"),
    ):
        mm = part_a["means"][k]
        lines.append(f"| {label} | {mem} | {mm['nc_f1@15']:.2f} | {mm['f1@15']:.2f} | {mm['p@5']:.2f} | — |")
    pv2_5k = part_a["paired_v4_vs_v2"]
    lines.append(
        f"\n- 全量 5,000 例配对检验（`v4` vs `v2`）：**`ΔNC = {pv2_5k['nc_f1@15']['delta']:+.2f}pp` ($p={pv2_5k['nc_f1@15']['bootstrap']['p_holm']:.4f}$)，"
        f"`ΔF1 = {pv2_5k['f1@15']['delta']:+.2f}pp` ($p={pv2_5k['f1@15']['bootstrap']['p_holm']:.4f}$)，"
        f"`ΔP@5 = {pv2_5k['p@5']['delta']:+.2f}pp` ($p={pv2_5k['p@5']['bootstrap']['p_holm']:.4f}$)**。"
    )

    lines += [
        "",
        "## 2. 分层 1,000 例规范 Blind Test（100 例/医 × 10 医，纯冻结 `DeepSeek-V4.1-Flash`）",
        "",
        "| 方法 | 推理记忆 / 压缩比 | NC-F1@15 | F1@15 | P@5 | `v4` 相对增益 (Δ pp / Holm p) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for arm, label, mem, cmp_key in (
        ("zero_shot_llm", "Zero-Shot LLM", "0", "v4_vs_zero_shot"),
        ("case_rag_5", "Case-RAG-5", "18,000 原始病例", "v4_vs_case_rag_5"),
        ("archskill_v2", "ArchSkill v2 (`EB-DAMR-4`)", "451 卡 (40×, 0 原例)", "v4_vs_v2"),
        ("archskill_v4", "**ArchSkill v4 (RSME)**", "**451 卡 (40×, 0 原例)**", None),
    ):
        mm = part_b["means"][arm]
        if cmp_key:
            p = part_b["paired"][cmp_key]
            ds = (
                f"**{p['nc_f1@15']['delta']:+.2f} / {p['f1@15']['delta']:+.2f} / {p['p@5']['delta']:+.2f}** "
                f"($p={p['nc_f1@15']['bootstrap']['p_holm']:.4f}/{p['f1@15']['bootstrap']['p_holm']:.4f}/{p['p@5']['bootstrap']['p_holm']:.4f}$)"
            )
        else:
            ds = "—"
        lines.append(f"| {label} | {mem} | {mm['nc_f1@15']:.2f} | {mm['f1@15']:.2f} | {mm['p@5']:.2f} | {ds} |")

    sf_v2 = part_b["doctor_level_sign_flip_p"]["v4_vs_v2"]
    sf_rag = part_b["doctor_level_sign_flip_p"]["v4_vs_rag5"]
    lines += [
        "",
        f"- **医生级稳健性（10 医生精确符号翻转检验）**：`v4` vs `v2` 胜医数 `NC {sf_v2['nc_f1@15']['wins']}/10 (p={sf_v2['nc_f1@15']['p_exact']})`、`F1 {sf_v2['f1@15']['wins']}/10 (p={sf_v2['f1@15']['p_exact']})`、`P@5 {sf_v2['p@5']['wins']}/10 (p={sf_v2['p@5']['p_exact']})`；"
        f"`v4` vs `Case-RAG-5` 胜医数 `NC {sf_rag['nc_f1@15']['wins']}/10 (p={sf_rag['nc_f1@15']['p_exact']})`、`F1 {sf_rag['f1@15']['wins']}/10 (p={sf_rag['f1@15']['p_exact']})`、`P@5 {sf_rag['p@5']['wins']}/10 (p={sf_rag['p@5']['p_exact']})`。",
    ]

    if part_c:
        lines += [
            "",
            f"## 3. 1,000 例规范 Blind Test 独立跨家族理法裁判（`{args.judge_model}`）",
            "",
            "| 维度 | `Zero-Shot` (分/等价%) | `Case-RAG-5` (分/等价%) | `ArchSkill v2` (分/等价%) | **`ArchSkill v4` (分/等价%)** | `v4` vs `Case-RAG-5` 原始 Δ (Holm p) | `v4` vs `Case-RAG-5` OLS Δ (Holm p) |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for fld in ("syndrome", "treatment"):
            mz = part_c["means"]["zero_shot_llm"][fld]
            mr = part_c["means"]["case_rag_5"][fld]
            m2 = part_c["means"]["archskill_v2"][fld]
            m4 = part_c["means"]["archskill_v4"][fld]
            pr = part_c["paired"]["v4_vs_case_rag_5"][fld]
            lines.append(
                f"| {fld} | {mz['score']:.2f}/{mz['equiv']:.1f} | {mr['score']:.2f}/{mr['equiv']:.1f} "
                f"| {m2['score']:.2f}/{m2['equiv']:.1f} | **{m4['score']:.2f}/{m4['equiv']:.1f}** "
                f"| {pr['score']['raw']['mean']:+.2f} ({pr['score']['raw']['p_holm']:.4f}) / eq {pr['equiv']['raw']['mean']:+.1f} ({pr['equiv']['raw']['p_holm']:.4f}) "
                f"| {pr['score']['ols']['mean']:+.2f} ({pr['score']['ols']['p_holm']:.4f}) / eq {pr['equiv']['ols']['mean']:+.1f} ({pr['equiv']['ols']['p_holm']:.4f}) |"
            )

    rep = "\n".join(lines) + "\n"
    (OUT / "report_blind_test_zh.md").write_text(rep, encoding="utf-8")
    print("\n" + rep, flush=True)


if __name__ == "__main__":
    main()
