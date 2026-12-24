"""ArchSkill v4 (RSME) Real-LLM Benchmark & Causal Ablation Runner.

Zero-confound real-LLM validation strictly on isolated train/val slices (canonical
test set 0 accesses) with atomic pre-reveal `seal()` barriers and independent
5th-family rationale Judge (`gpt-5.6-luna`):

Arms evaluated on identical unrevised `PolicyV2` skill cards:
  1. `v4_route_only`: CDM-SP + OSP routing + original S2/S3 Stage-C reader prompt
     (isolates pure routing + composition gain on frozen LLM).
  2. `v4_full`: CDM-SP + OSP routing + Grounded Tiered Synthesis + readable
     Skill Growth Ledger highlights (isolates grounded synthesis gain).

Benchmarks:
  - Tier 1 (3 doctors: 108635, 124126, 182; N=1,800; n_val=300)
  - Tier 2 Gancao (10 doctors; N=18,000; n_val=500)
  - Tier 2 PTM-Unique (N=15,000; n_val=500; PolicyV2 cards)

All paired comparisons use 5,000-resample paired bootstrap (seed=42) + Holm-Bonferroni
correction against sealed S2 v2, S3.1 v3, and S2 Case-RAG-5 predictions.
"""
from __future__ import annotations

import os
for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import _bootstrap  # noqa: F401
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rskill" / "methods"))

import analyze_s2_final as s2
from rskill.data import HerbNormalizer
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _CARD_SYSTEM_PROMPT, _READER_SYSTEM_PROMPT
from rskill.methods.archskill_llm import TrainingCase, build_stage_b_prompt, build_stage_c_prompt
from rskill.methods.archskill_scaling_v2 import PolicyV2
from rskill.methods.archskill_v4 import ArchSkillV4Stream, V4Config
from rskill.s3.archskill_v3_llm import (
    JUDGE_MODEL,
    WORK_MODEL,
    RequestPool,
    card_from_response,
    check_rows,
    clean,
    digest,
    member_evidence,
    messages,
    normalize_reader,
    read,
    score,
    seal,
)
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt

OUT = engine.ROOT / "runs" / "scaling_v4" / "v4_1_llm"
S3_OUT = engine.ROOT / "runs" / "scaling_s3" / "s3_1_llm"
KEYS = ("nc_f1@15", "f1@15", "p@5")
write = engine.atomic_write_json
read_rows = engine.read_jsonl


def _paired_vs(values: list[dict], arm_a: str, arm_b: str) -> dict[str, Any]:
    out = {}
    for i, key in enumerate(KEYS):
        a = np.array([r[arm_a][i] for r in values], dtype=float) * 100.0
        b = np.array([r[arm_b][i] for r in values], dtype=float) * 100.0
        out[key] = {
            arm_a: round(float(a.mean()), 4),
            arm_b: round(float(b.mean()), 4),
            "delta": round(float((a - b).mean()), 4),
            "bootstrap": s2.paired_bootstrap(a, b, n_boot=5000, seed=42),
        }
    for x, p in zip(out.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in out.values()])):
        x["bootstrap"]["p_holm"] = p
    return out


def _load_s3_unrevised_cards(tier: str, flow: str) -> dict[tuple[int, int], dict[str, Any]]:
    """Load exact unrevised PolicyV2 induced cards saved by S3.1 (zero reflection edits)."""
    cdir = S3_OUT / tier / flow / "cards"
    loaded: dict[tuple[int, int], dict[str, Any]] = {}
    if not cdir.is_dir():
        return loaded
    for p in sorted(cdir.glob("*.json")):
        parts = p.stem.split("_")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        obj = read(p)
        card = obj.get("card")
        if isinstance(card, dict) and card.get("edit", 0) == 0:
            loaded[(int(parts[0]), int(parts[1]))] = card
    return loaded


def _ensure_active_cards(
    *,
    tier: str,
    flow: str,
    stream: ArchSkillV4Stream,
    train_cases: list[TrainingCase],
    node,
    pool: RequestPool,
    cache_dir: Path,
    preloaded: dict[tuple[int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return unrevised induced cards for every active card in `stream.state.cards`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cards_map = dict(preloaded)
    for p in sorted(cache_dir.glob("*.json")):
        parts = p.stem.split("_")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            obj = read(p)
            if isinstance(obj.get("card"), dict):
                cards_map[(int(parts[0]), int(parts[1]))] = obj["card"]

    missing = []
    for idx, c in enumerate(stream.state.cards):
        key = (int(c.uid), int(c.refreshed))
        if key not in cards_map:
            missing.append((idx, key))

    if missing:
        from archskill_scaling_v2 import _card_x_y_matrices
        _, _, _, mx, my, _ = _card_x_y_matrices(node, stream.state.cards)
        gx = (mx @ mx.T.tocsr()).toarray().astype(np.float64)
        sy = (my @ my.T).astype(np.float64)
        members = [c.ids for c in stream.state.cards]
        pending = {}
        print(f"[{tier}/{flow}] Inducing {len(missing)} missing PolicyV2 cards...", flush=True)
        for idx, (uid, ver) in missing:
            ev = member_evidence(
                stream_name=f"{tier}_{flow}",
                card_idx=idx,
                card_uid=uid,
                card_version=ver,
                train_cases=train_cases,
                node=node,
                cards_members=members,
                m_x=mx,
                m_y=my,
                g_x=gx,
                s_y=sy,
            )
            rival = stream.state.cards[ev["rival"]["cluster"]]
            ev["rival"]["card_id"] = f"U{rival.uid:04d}"
            prompt = build_stage_b_prompt(ev, contrast=True)
            compact = build_stage_b_prompt(ev, contrast=True, compact=True)
            pending[(uid, ver)] = pool.submit(
                f"induce_{tier}_{flow}",
                [tier, flow, uid, ver],
                messages(_CARD_SYSTEM_PROMPT, prompt),
                lambda data, e=ev: card_from_response(e, data),
                (3072, 4096),
                compact,
            )
        for key, fut in pending.items():
            card = fut.result()
            cards_map[key] = card
            write(cache_dir / f"{key[0]}_{key[1]}.json", {"card": card, "digest": digest(card)})

    active = []
    for idx, c in enumerate(stream.state.cards):
        card = dict(cards_map[(int(c.uid), int(c.refreshed))])
        card["cluster"] = idx
        card["card_id"] = f"U{int(c.uid):04d}"
        active.append(card)
    return active


def _run_flow_inference(
    *,
    tier: str,
    flow: str,
    tr_rows: list[dict[str, Any]],
    va_rows_blind: list[dict[str, Any]],
    n0: int,
    steps: Sequence[int],
    pool: RequestPool,
    norm: HerbNormalizer,
    arms: Sequence[str],
    v4_cfg: V4Config,
) -> dict[str, Any]:
    flow_dir = OUT / tier / flow
    flow_dir.mkdir(parents=True, exist_ok=True)
    va_ids = [r["case_id"] for r in va_rows_blind]

    # Check if every requested arm is already sealed on disk
    all_done = all((flow_dir / f"{arm}_predictions.jsonl").exists() and (flow_dir / f"{arm}_sealed.json").exists() for arm in arms)
    if all_done and (flow_dir / "flow_meta.json").exists():
        meta = read(flow_dir / "flow_meta.json")
        for arm in arms:
            rec = read(flow_dir / f"{arm}_sealed.json")
            if rec["sha256"] != engine.sha256_file(flow_dir / f"{arm}_predictions.jsonl"):
                raise ValueError(f"Corrupted seal for {tier}/{flow}/{arm}")
        print(f"[{tier}/{flow}] Reusing sealed predictions for {list(arms)}", flush=True)
        return meta

    # Advance strictly on train rows (exact PolicyV2 step schedule matching S3.1)
    t0 = time.time()
    flow_cfg = V4Config(**{**asdict(v4_cfg), "replay_block": 64 if len(tr_rows) <= 2500 else 512})
    stream = ArchSkillV4Stream(n0=n0, policy=PolicyV2(), cfg=flow_cfg)
    full_cf = len(tr_rows) <= 2500
    for s_idx, raw_n in enumerate(steps):
        target_n = min(int(raw_n), len(tr_rows))
        is_last = (s_idx == len(steps) - 1)
        if full_cf:
            stream.advance_to(tr_rows, target_n, replay_counterfactual=True, flush=True)
        elif is_last and target_n > n0 + 512:
            stream.advance_to(tr_rows, target_n - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(tr_rows, target_n, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(tr_rows, target_n, replay_counterfactual=False, flush=True)

    # Compile case-free v4 router on blinded validation texts ONLY
    va_texts = [str(r["text"]) for r in va_rows_blind]
    node, router = stream.compile_for_queries(va_texts)
    route_out = router.route(node.q, measure_timing=True)

    # Load or induce unrevised PolicyV2 cards
    preloaded = _load_s3_unrevised_cards(tier, flow) if tier in ("tier1", "tier2_gancao") else {}
    if tier == "tier2_gancao":
        preloaded = _load_s3_unrevised_cards("tier2", "Gancao")
    train_cases = [
        TrainingCase(r["case_id"], r["text_key"], clean(r["text"]), tuple(r["herbs"]), ())
        for r in tr_rows[: len(stream.state.herbs)]
    ]
    active_cards = _ensure_active_cards(
        tier=tier,
        flow=flow,
        stream=stream,
        train_cases=train_cases,
        node=node,
        pool=pool,
        cache_dir=flow_dir / "cards",
        preloaded=preloaded,
    )

    # Build readable Skill Growth Ledger map for all active cards
    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}
    write(flow_dir / "growth_ledgers_sample.json", stream.export_readable_growth_ledgers(limit=12, deidentify=False))

    arm_receipts = {}
    for arm in arms:
        pred_path = flow_dir / f"{arm}_predictions.jsonl"
        seal_path = flow_dir / f"{arm}_sealed.json"
        if pred_path.exists() and seal_path.exists():
            rec = read(seal_path)
            if rec["sha256"] == engine.sha256_file(pred_path):
                arm_receipts[arm] = rec
                continue

        jobs = []
        for j, row in enumerate(va_rows_blind):
            c1, c2 = int(route_out["indices"][j, 0]), int(route_out["indices"][j, 1])
            nw = [round(float(route_out["norm_weights"][j, 0]), 4), round(float(route_out["norm_weights"][j, 1]), 4)]
            mode = str(route_out["modes"][j])
            sel_cards = [active_cards[c1], active_cards[c2]]
            if arm == "v4_route_only":
                prompt = build_stage_c_prompt("archskill_centroid_purellm", clean(row["text"]), sel_cards, [0, 1], nw)
            elif arm == "v4_full":
                sel_ledgers = [ledger_by_uid.get(int(sel_cards[0]["uid"])), ledger_by_uid.get(int(sel_cards[1]["uid"]))]
                prompt = build_v4_reader_prompt(clean(row["text"]), sel_cards, nw, mode, ledger_records=sel_ledgers)
            else:
                raise ValueError(f"Unknown arm: {arm}")

            ident = [tier, flow, arm, len(stream.state.herbs), digest(row["case_id"]), [digest(c) for c in sel_cards], nw]
            fut = pool.submit(
                f"{tier}_{arm}",
                ident,
                messages(_READER_SYSTEM_PROMPT, prompt),
                lambda data: normalize_reader(data, norm),
                (1024, 2048),
            )
            jobs.append((row, sel_cards, nw, mode, fut))

        rows_out = []
        for row, sel_cards, nw, mode, fut in jobs:
            pred = fut.result()
            rows_out.append({
                "case_id": row["case_id"],
                "text_key": row["text_key"],
                "doctor_id": row["doctor_id"],
                "method": arm,
                **pred,
                "route_card_ids": [c["card_id"] for c in sel_cards],
                "card_uids": [int(c["uid"]) for c in sel_cards],
                "route_weights": nw,
                "composition_mode": mode,
            })
        receipt = seal(pred_path, rows_out, va_ids)
        receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        write(seal_path, receipt)
        arm_receipts[arm] = receipt
        print(f"[{tier}/{flow}/{arm}] Sealed {len(rows_out)} predictions (sha={receipt['sha256'][:12]})", flush=True)

    meta = {
        "tier": tier,
        "flow": flow,
        "n_train": len(stream.state.herbs),
        "n_val": len(va_rows_blind),
        "n_cards": len(active_cards),
        "preloaded_cards_reused": len(active_cards) - max(0, len(active_cards) - len(preloaded)),
        "routing_timing_ms": route_out["timing"],
        "dominant_rate": round(float(np.mean([m == "dominant_primary" for m in route_out["modes"]])), 4),
        "w0_median": round(float(np.median(route_out["norm_weights"][:, 0])), 4),
        "sealed": arm_receipts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    write(flow_dir / "flow_meta.json", meta)
    return meta


def _evaluate_tier(
    *,
    tier: str,
    flows_data: list[tuple[str, list[dict], list[dict]]],
    arms: Sequence[str],
    norm: HerbNormalizer,
) -> dict[str, Any]:
    """Verify seals first, then score all arms paired against S2 v2, S3.1 v3 (if exists), and S2 Case-RAG-5."""
    all_rows = []
    has_v3 = tier in ("tier1", "tier2_gancao")

    for flow, tr_rows, va_rows in flows_data:
        flow_dir = OUT / tier / flow
        va_ids = [r["case_id"] for r in va_rows]
        arm_preds: dict[str, dict[str, dict]] = {}
        for arm in arms:
            p = flow_dir / f"{arm}_predictions.jsonl"
            rec = read(flow_dir / f"{arm}_sealed.json")
            if rec["sha256"] != engine.sha256_file(p) or rec["ids_sha256"] != digest(va_ids):
                raise ValueError(f"Seal verification failed for {tier}/{flow}/{arm}")
            disk = read_rows(p)
            check_rows(disk, va_ids)
            arm_preds[arm] = {r["case_id"]: r for r in disk}

        # Load sealed S2 v2 and Case-RAG-5 baselines
        s2_tier = "tier1" if tier == "tier1" else "tier2"
        s2_step = 1800 if tier == "tier1" else (18000 if tier == "tier2_gancao" else 15000)
        s2_stream = flow.lower()
        v2_rows = {r["case_id"]: r for r in read_rows(engine.S2_OUT / "preds" / s2_tier / s2_stream / f"archskill_v2_eb_damr_4_step{s2_step}.jsonl")}
        rag_rows = {r["case_id"]: r for r in read_rows(engine.S2_OUT / "preds" / s2_tier / s2_stream / f"case_rag_k5_step{s2_step}.jsonl")}
        v3_rows = {}
        if has_v3:
            s3_tier = "tier1" if tier == "tier1" else "tier2"
            s3_flow = "Gancao" if tier == "tier2_gancao" else flow
            v3_rows = {r["case_id"]: r for r in read_rows(S3_OUT / s3_tier / s3_flow / "predictions.jsonl")}

        cores = s2.core_herbs(tr_rows, threshold=0.40)
        for row in va_rows:
            cid = row["case_id"]
            gold = row["herbs"]
            item = {
                "case_id": cid,
                "doc": row["doctor_id"] or flow,
                "v2": score(v2_rows[cid]["herbs"], gold, cores),
                "case_rag_5": score(rag_rows[cid]["herbs"], gold, cores),
            }
            if has_v3:
                item["v3"] = score(v3_rows[cid]["herbs"], gold, cores)
            for arm in arms:
                item[arm] = score(arm_preds[arm][cid]["herbs"], gold, cores)
            all_rows.append(item)

    res: dict[str, Any] = {"tier": tier, "n": len(all_rows), "means": {}, "paired": {}}
    all_keys = ["v2", "case_rag_5"] + (["v3"] if has_v3 else []) + list(arms)
    for k in all_keys:
        res["means"][k] = {
            m: round(float(np.mean([r[k][i] for r in all_rows]) * 100.0), 4)
            for i, m in enumerate(KEYS)
        }
    for arm in arms:
        res["paired"][f"{arm}_vs_v2"] = _paired_vs(all_rows, arm, "v2")
        res["paired"][f"{arm}_vs_case_rag_5"] = _paired_vs(all_rows, arm, "case_rag_5")
        if has_v3:
            res["paired"][f"{arm}_vs_v3"] = _paired_vs(all_rows, arm, "v3")
    if "v4_full" in arms and "v4_route_only" in arms:
        res["paired"]["v4_full_vs_v4_route_only"] = _paired_vs(all_rows, "v4_full", "v4_route_only")

    docs = sorted({r["doc"] for r in all_rows})
    if len(docs) > 1 and "v4_full" in arms:
        res["by_doctor_v4_full_vs_v2"] = {
            d: _paired_vs([r for r in all_rows if r["doc"] == d], "v4_full", "v2") for d in docs
        }
        if has_v3:
            res["by_doctor_v4_full_vs_v3"] = {
                d: _paired_vs([r for r in all_rows if r["doc"] == d], "v4_full", "v3") for d in docs
            }
    return res


class _JudgeAdapter:
    def __init__(self, pool: RequestPool):
        self.pool = pool

    def chat_json(self, messages_in, *, task, sample_id, **kwargs):
        from types import SimpleNamespace

        def validate(obj):
            if (type(obj.get("equivalent")) is bool and type(obj.get("score")) in (int, float)
                    and 0 <= obj["score"] <= 1 and type(obj.get("matched_gold_count")) is int):
                return obj
            return None

        result = self.pool.submit(task, digest(sample_id), messages_in, validate, (256, 384)).result()
        return SimpleNamespace(ok=True, data=result, raw="", endpoint_id=engine.ENDPOINT_OPENCODE_GO)


def _judge_gancao_tiers(
    *,
    tier_flows: dict[str, list[tuple[str, list[dict], list[dict]]]],
    arm: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Run independent 5th-family gpt-5.6-luna Judge on sealed v4_full predictions (Tier 1 & Tier 2 Gancao)."""
    gold_all = {r["case_id"]: r for r in read_rows(engine.GC_GOLD)}
    db = OUT / "judge.sqlite"
    client, traffic = engine.make_opencode_judge_client(db, workers=36, max_tokens=256)
    slots = len(client.key_pool)
    cap = min(36, 12 * slots)
    if cap != traffic.max_limit:
        client.close()
        client, traffic = engine.make_opencode_judge_client(db, workers=cap, max_tokens=256)
    pool = RequestPool(client, traffic, cap, protocol, OUT / "judge_requests.jsonl")

    summary: dict[str, Any] = {}
    try:
        for tier in ("tier1", "tier2_gancao"):
            if tier not in tier_flows:
                continue
            s2_tier = "tier1" if tier == "tier1" else "tier2"
            s2_step = 1800 if tier == "tier1" else 18000
            preds: dict[str, dict] = {}
            raw_v2: dict[str, dict] = {}
            ref_v2: dict[str, dict] = {}
            doctors: dict[str, str] = {}
            ids: list[str] = []

            for flow, _, va_rows in tier_flows[tier]:
                p = OUT / tier / flow / f"{arm}_predictions.jsonl"
                rec = read(OUT / tier / flow / f"{arm}_sealed.json")
                if rec["sha256"] != engine.sha256_file(p):
                    raise ValueError(f"Unsealed predictions before Judge: {tier}/{flow}")
                for r in read_rows(p):
                    preds[r["case_id"]] = r
                for r in va_rows:
                    ids.append(r["case_id"])
                    doctors[r["case_id"]] = r["doctor_id"]
                raw_v2.update({r["case_id"]: r for r in read_rows(engine.S2_OUT / "preds" / s2_tier / flow.lower() / f"archskill_v2_eb_damr_4_step{s2_step}.jsonl")})
                ref_v2.update(read(engine.S2_OUT / "judge" / s2_tier / flow.lower() / f"archskill_v2_eb_damr_4_step{s2_step}.json")["per_case"])

            judge = LLMRationaleJudge(_JudgeAdapter(pool), task_prefix=f"v4_{tier}_{arm}")
            fields = ("syndrome", "treatment")

            def _one(job):
                cid, fld = job
                p_list = [clean(t) for t in preds[cid][fld]]
                g_list = [clean(t) for t in gold_all[cid].get(fld, [])]
                return cid, fld, judge.judge(cid, fld, p_list, g_list)

            scored = {cid: {} for cid in ids}
            with ThreadPoolExecutor(max_workers=pool.workers) as ex:
                for cid, fld, r_j in ex.map(_one, [(cid, f) for cid in ids for f in fields]):
                    if not r_j["ok"]:
                        raise ValueError(f"Judge failed for {cid}/{fld}")
                    scored[cid][fld] = r_j
            write(OUT / tier / f"{arm}_judge.json", scored)

            out_t = {}
            for fld in fields:
                def _recs(ratings, pred_map):
                    return [
                        {
                            "cid": cid,
                            "doc": doctors[cid],
                            "chars": sum(len(str(x)) for x in pred_map[cid][fld]),
                            "items": len(pred_map[cid][fld]),
                            "score": float(ratings[cid][fld]["score"]) * 100.0,
                            "equiv": float(ratings[cid][fld]["equivalent"]) * 100.0,
                        }
                        for cid in ids
                    ]
                a_rec, b_rec = _recs(scored, preds), _recs(ref_v2, raw_v2)
                out_t[fld] = {"n": len(ids)}
                for metric in ("score", "equiv"):
                    xa = np.array([r[metric] for r in a_rec], dtype=float)
                    xb = np.array([r[metric] for r in b_rec], dtype=float)
                    out_t[fld][metric] = {
                        "v4": round(float(xa.mean()), 4),
                        "v2": round(float(xb.mean()), 4),
                        "raw": s2.paired_bootstrap(xa, xb, 5000, 42),
                        "ols": s2.ols_length_controlled(a_rec, b_rec, metric, 3000, 42),
                    }
            for kind in ("raw", "ols"):
                rows_p = [out_t[f][m][kind] for f in fields for m in ("score", "equiv")]
                for rp, ph in zip(rows_p, s2.holm_adjust([v["p"] for v in rows_p])):
                    rp["p_holm"] = ph
            write(OUT / tier / f"{arm}_judge_summary.json", out_t)
            summary[tier] = out_t
    finally:
        write(OUT / "judge_usage.json", {**pool.snapshot(), "slots": slots})
        pool.close()
    return summary


def render_v4_llm_report(summary: dict[str, Any]) -> str:
    lines = [
        "# ArchSkill v4 (RSME) 真 LLM 全量验证与因果消融报告",
        "",
        f"> 模型：`{WORK_MODEL}`（纯冻结阅读器，`temperature=0`, `reasoning_effort=none`）· 独立裁判：`{JUDGE_MODEL}` · 规范 `test` 集 0 次读取。",
        "",
        "## 1. 主指标全景对比（`NC-F1@15 / F1@15 / P@5`，单位 %）",
        "",
        "| 层级 (n_val) | `S2 Case-RAG-5` | `S2 v2 (EB-DAMR-4)` | `S3.1 v3 (G1_B_norm_D)` | `v4 仅换路由 (CDM-SP+OSP)` | **`v4 完整版 (+锚定合成)`** | v4 完整 vs v2 (Δ pp / Holm p) | v4 完整 vs Case-RAG-5 (Δ pp) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for tier, res in summary["tiers"].items():
        m = res["means"]
        def _fmt(k):
            if k not in m:
                return "—"
            return f"{m[k]['nc_f1@15']:.2f} / {m[k]['f1@15']:.2f} / {m[k]['p@5']:.2f}"
        pv2 = res["paired"].get("v4_full_vs_v2", {})
        prag = res["paired"].get("v4_full_vs_case_rag_5", {})
        d_v2 = (
            f"**{pv2['nc_f1@15']['delta']:+.2f} / {pv2['f1@15']['delta']:+.2f} / {pv2['p@5']['delta']:+.2f}** "
            f"(p={pv2['nc_f1@15']['bootstrap']['p_holm']:.4f}/{pv2['f1@15']['bootstrap']['p_holm']:.4f}/{pv2['p@5']['bootstrap']['p_holm']:.4f})"
        ) if pv2 else "—"
        d_rag = (
            f"**{prag['nc_f1@15']['delta']:+.2f} / {prag['f1@15']['delta']:+.2f} / {prag['p@5']['delta']:+.2f}**"
        ) if prag else "—"
        lines.append(
            f"| **{tier}** ({res['n']}) | {_fmt('case_rag_5')} | {_fmt('v2')} | {_fmt('v3')} "
            f"| {_fmt('v4_route_only')} | **{_fmt('v4_full')}** | {d_v2} | {d_rag} |"
        )

    lines += ["", "## 2. 逐模块严格同卡因果拆解（Δ pp, 95% CI, Holm p）", ""]
    lines.append("| 层级 | 对照项 | Δ NC-F1@15 [95% CI] (Holm p) | Δ F1@15 [95% CI] (Holm p) | Δ P@5 [95% CI] (Holm p) |")
    lines.append("|---|---|---|---|---|")
    for tier, res in summary["tiers"].items():
        for cname in ("v4_route_only_vs_v3", "v4_full_vs_v4_route_only", "v4_full_vs_v3", "v4_full_vs_v2", "v4_full_vs_case_rag_5"):
            if cname not in res["paired"]:
                continue
            p = res["paired"][cname]
            cols = []
            for k in KEYS:
                b = p[k]["bootstrap"]
                cols.append(f"{p[k]['delta']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}] ({b['p_holm']:.4f})")
            lines.append(f"| {tier} | `{cname}` | {cols[0]} | {cols[1]} | {cols[2]} |")

    if summary.get("judge"):
        lines += ["", "## 3. 独立第五家族理法裁判 (`gpt-5.6-luna`, v4 完整版 vs S2 v2)", ""]
        lines.append("| 层级 | 维度 | 指标 | v2 | v4 完整版 | 原始 Δ (Holm p) | OLS 控制后 Δ (Holm p) |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for tier, jt in summary["judge"].items():
            for fld in ("syndrome", "treatment"):
                for metric in ("score", "equiv"):
                    x = jt[fld][metric]
                    lines.append(
                        f"| {tier} | {fld} | {metric} | {x['v2']:.2f} | **{x['v4']:.2f}** "
                        f"| {x['raw']['mean']:+.2f} ({x['raw']['p_holm']:.4f}) | {x['ols']['mean']:+.2f} ({x['ols']['p_holm']:.4f}) |"
                    )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", default="tier1,tier2_gancao,tier2_ptm")
    ap.add_argument("--arms", default="v4_route_only,v4_full")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cache_tag", default="")
    ap.add_argument("--skip_judge", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tiers_req = [t.strip() for t in args.tiers.split(",") if t.strip()]
    arms_req = [a.strip() for a in args.arms.split(",") if a.strip()]

    norm = HerbNormalizer()
    g_tr, g_va, *_ = engine.load_isolated_gancao(norm)
    p_tr, p_va = ([], [])
    if "tier2_ptm" in tiers_req:
        p_tr, p_va, *_ = engine.load_isolated_ptm(norm)

    def _norm_list(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "text_key": str(r["text_key"]),
                "doctor_id": str(r.get("doctor_id", "")),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]

    tier_flows: dict[str, list[tuple[str, list[dict], list[dict]]]] = {}
    if "tier1" in tiers_req:
        tier_flows["tier1"] = []
        for doc in engine.DOCS:
            tr, va = engine.get_tier1_doctor_split(g_tr, g_va, doc)
            tier_flows["tier1"].append((doc, _norm_list(tr[:1800]), _norm_list(va)))
    if "tier2_gancao" in tiers_req:
        tr, va = engine.get_tier2_gancao_split(g_tr, g_va, val_per_doc=50, seed=42)
        tier_flows["tier2_gancao"] = [("Gancao", _norm_list(tr), _norm_list(va))]
    if "tier2_ptm" in tiers_req:
        tr, va = engine.get_tier2_ptm_split(p_tr, p_va, val_n=500, seed=42)
        tier_flows["tier2_ptm"] = [("PTM", _norm_list(tr[:15000]), _norm_list(va))]

    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256)
    protocol = {"protocol": "ArchSkill-v4-RSME", "v4_cfg": asdict(v4_cfg), "policy": asdict(PolicyV2()), "work": WORK_MODEL, "judge": JUDGE_MODEL}

    tag_sfx = f"_{args.cache_tag}" if args.cache_tag else ""
    wb_client, wb_traffic = engine.make_workbuddy_client(OUT / f"workbuddy{tag_sfx}.sqlite", workers=args.workers, max_tokens=2048)
    pool = RequestPool(wb_client, wb_traffic, args.workers, protocol, OUT / f"workbuddy_requests{tag_sfx}.jsonl")

    flow_metas = {}
    try:
        for tier, flows in tier_flows.items():
            # PTM only needs v4_full (or all requested arms)
            tier_arms = ["v4_full"] if (tier == "tier2_ptm" and "v4_full" in arms_req) else arms_req
            steps = (100, 250, 500, 1000, 1800) if tier == "tier1" else ((500, 2000, 6000, 18000) if tier == "tier2_gancao" else (500, 2000, 5000, 15000))
            n0 = 100 if tier == "tier1" else 500
            for flow, tr_rows, va_rows in flows:
                va_blind = [{k: r[k] for k in ("case_id", "text_key", "doctor_id", "split", "text")} for r in va_rows]
                flow_metas[f"{tier}/{flow}"] = _run_flow_inference(
                    tier=tier,
                    flow=flow,
                    tr_rows=tr_rows,
                    va_rows_blind=va_blind,
                    n0=n0,
                    steps=steps,
                    pool=pool,
                    norm=norm,
                    arms=tier_arms,
                    v4_cfg=v4_cfg,
                )
    finally:
        write(OUT / f"workbuddy_usage{tag_sfx}.json", pool.snapshot())
        pool.close()

    tier_evals = {}
    for tier, flows in tier_flows.items():
        tier_arms = ["v4_full"] if (tier == "tier2_ptm" and "v4_full" in arms_req) else arms_req
        tier_evals[tier] = _evaluate_tier(tier=tier, flows_data=flows, arms=tier_arms, norm=norm)
        print(f"=== EVAL {tier} ===", json.dumps(tier_evals[tier]["means"], ensure_ascii=False), flush=True)

    judge_summary = {}
    if not args.skip_judge and "v4_full" in arms_req and any(t in tier_flows for t in ("tier1", "tier2_gancao")):
        judge_summary = _judge_gancao_tiers(tier_flows=tier_flows, arm="v4_full", protocol=protocol)

    summary = {
        "protocol": protocol,
        "elapsed_sec": round(time.time() - t_all, 2),
        "flows": flow_metas,
        "tiers": tier_evals,
        "judge": judge_summary,
    }
    write(OUT / f"summary_v4_1{tag_sfx}.json", summary)
    report = render_v4_llm_report(summary)
    (OUT / f"report_v4_1{tag_sfx}_zh.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
