"""Staged, crash-safe, high-concurrency S2 Real-LLM Fixed-Budget Knowledge Scaling runner.

Stages:
  tier1_fast            : ArchSkill v2 (EB-DAMR-4 + Centroid ablation) + Zero-Shot + Casebook-25 + Case-RAG-5
                          on 3 doctors (108635/124126/182) at N={100,250,500,1000,1800}.
  tier2_fast            : ArchSkill v2 (EB-DAMR-4 + Centroid) + Zero-Shot + Casebook-25 + Case-RAG-5
                          on Gancao 10-doc (500->18000, 500-case val) & PTM-Unique (500->15000, 500-case val).
  tier1_evolving        : Outer-parallel 3 doctors × 5 evolving baselines (ReasoningBank, Faithful ACE,
                          DC-Cu, TF-GRPO, ExpeL) resuming P1 step_500 -> 1000 -> 1800 (Faithful ACE 0->1800).
  tier2_budget_matched  : Budget-matched ReasoningBank (500 updates) & Faithful ACE (500 updates)
                          on Gancao 18,000 & PTM 15,000.
  calibrate_judge       : 100-case calibration of 1-call combined gpt-5.6-luna judge vs Route 2 2-call judge.
  judge_s2              : Independent gpt-5.6-luna judge on key S2 checkpoints (Tier 1 N=500/1800, Tier 2 Gancao N=500/18000).
  report                : Score all sealed predictions, paired cluster-bootstrap + Holm, and render Chinese report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import CaseRAGBaseline, CasebookBaseline, ZeroShotLLMBaseline, estimate_tokens, select_kmeans_prototypes
from rskill.data import HerbNormalizer
from rskill.llm import CostLedger, MockRSkillLLM
from rskill.metrics import LLMRationaleJudge
from rskill.methods.base import LocalSentenceTransformerEmbedder, TfidfSVDEmbedder
from rskill.methods.dynamic_cheatsheet import DynamicCheatsheetAgent
from rskill.methods.expel import ExpeLAgent
from rskill.methods.reasoning_bank import ReasoningBankAgent
from rskill.methods.training_free_grpo import TrainingFreeGRPOAgent
from rskill.s2.archskill_v2 import ArchSkillV2Runner, TIER1_POLICY, TIER2_PARETO_POLICY
from rskill.s2.combined_judge import CombinedRationaleJudge, calibration_stats
from rskill.s2.engine import (
    DOCS,
    P1_OUT,
    S2_OUT,
    AdaptiveTrafficController,
    atomic_write_json,
    atomic_write_jsonl,
    build_memory_state,
    get_tier1_doctor_split,
    get_tier2_gancao_split,
    get_tier2_ptm_split,
    load_isolated_gancao,
    load_isolated_ptm,
    make_opencode_judge_client,
    make_workbuddy_client,
    parallel_map,
    read_jsonl,
    to_case_gold,
    to_case_input,
)
from rskill.stats import cluster_paired_bootstrap, holm_bonferroni

TIER1_STEPS = (100, 250, 500, 1000, 1800)
TIER2_GANCAO_STEPS = (500, 2000, 6000, 18000)
TIER2_PTM_STEPS = (500, 2000, 5000, 15000)


def _mock_llm(ledger: CostLedger) -> MockRSkillLLM:
    def handler(messages: Any, task: str, sid: str) -> dict[str, Any]:
        if "induce" in task:
            return {
                "card_id": "U0000",
                "title": "模拟辨证技能卡一",
                "routing_summary": "患者常见咳嗽咯痰、纳差乏力、舌淡苔白、脉细滑，以肺脾气虚为主。",
                "indications": ["咳嗽气短", "纳差乏力", "舌淡苔白"],
                "differential_boundaries": ["与燥热伤肺相鉴别", "与阴虚火旺相鉴别"],
                "abduced_syndrome": ["肺脾气虚证"],
                "abduced_treatment": ["益气健脾", "化痰止咳"],
                "formula_rationale": "以益气健脾为主，佐以理气化痰。",
                "core_herbs_with_roles": [],
                "conditional_modifications": [],
                "textbook_traps": [],
            }
        if "combined_judge" in task:
            return {
                "syndrome": {"equivalent": True, "score": 0.85, "matched_gold_count": 1, "reason": "mock"},
                "treatment": {"equivalent": True, "score": 0.80, "matched_gold_count": 1, "reason": "mock"},
            }
        if "reflect" in task:
            return {"error_analysis": "mock", "bullet_tags": [], "candidate_insights": [{"section": "核心用药与高频配伍", "content": f"模拟规则{sid[-6:]}"}]}
        if "curat" in task and "ace" in task:
            return {"operations": [{"op": "ADD", "section": "核心用药与高频配伍", "content": f"核心配伍规律{sid[-6:]}"}]}
        if "curat" in task:
            return {"cheatsheet": "<cheatsheet>\n- 常用益气健脾药对：黄芪、党参、白术、茯苓。\n</cheatsheet>"}
        if "distill" in task:
            return {"items": [{"title": "模拟记忆", "description": "适用气虚证", "content": "优先使用黄芪党参白术茯苓"}]}
        if "expel" in task and "update" in task:
            return {"operations": [{"op": "ADD", "text": f"肺脾气虚常加黄芪白术{sid[-4:]}"}]}
        if "semantic_adv" in task:
            return {"semantic_advantage": "高分采样命中核心益气药群"}
        if "exp_update" in task:
            return {"operations": [{"op": "ADD", "content": f"核心经验{sid[-4:]}"}]}
        return {
            "syndrome": ["肺脾气虚证"],
            "treatment": ["益气健脾", "化痰止咳"],
            "formula": ["补中益气汤"],
            "herbs": ["黄芪", "党参", "白术", "茯苓", "甘草", "陈皮", "半夏", "桔梗", "紫苏", "杏仁", "枳壳", "厚朴", "神曲", "麦芽", "当归"],
            "reasoning": "模拟辨证开方。",
        }

    return MockRSkillLLM(handler, ledger=ledger, max_live_calls=1000000, endpoint_id="mock_s2")


def _pred_file(out_root: Path, tier: str, stream: str, method: str, step: int) -> Path:
    return out_root / "preds" / tier / stream / f"{method}_step{step}.jsonl"


def _snap_file(out_root: Path, tier: str, stream: str, method: str, step: int) -> Path:
    return out_root / "snapshots" / tier / stream / method / f"step_{step}.json"


def _prediction_to_row(pred, case_row: Mapping[str, Any], method: str, step: int) -> dict[str, Any]:
    return {
        "case_id": str(case_row["case_id"]),
        "text_key": str(case_row["text_key"]),
        "doctor_id": str(case_row.get("doctor_id", "")),
        "method": method,
        "step": int(step),
        "ok": bool(pred.ok),
        "syndrome": list(pred.syndrome),
        "treatment": list(pred.treatment),
        "formula": list(pred.formula),
        "herbs": list(pred.herbs),
        "reasoning": str(pred.reasoning or ""),
        "prompt_tokens": int((pred.meta or {}).get("prompt_tokens", 0) or 0),
        "meta": dict(pred.meta or {}),
    }


def _eval_agent_val_parallel(
    agent,
    val_rows: Sequence[Mapping[str, Any]],
    memory,
    *,
    method: str,
    step: int,
    workers: int,
) -> list[dict[str, Any]]:
    prev_eval = getattr(agent, "is_eval_mode", False)
    if hasattr(agent, "is_eval_mode"):
        agent.is_eval_mode = True
    try:
        def one(row):
            ci = to_case_input(row)
            pred = agent.predict(ci, memory)
            return _prediction_to_row(pred, row, method, step)

        return parallel_map(one, val_rows, workers=workers)
    finally:
        if hasattr(agent, "is_eval_mode"):
            agent.is_eval_mode = prev_eval


def _try_import_p1_pred(out_root: Path, doc: str, method: str, step: int, expected_val: Sequence[Mapping[str, Any]]) -> bool:
    """Import verified P1 prediction file for Tier 1 step <= 500 to avoid redundant API calls."""
    dest = _pred_file(out_root, "tier1", doc, method, step)
    if dest.is_file():
        return True
    p1_name = "zero_shot_llm_val.jsonl" if method == "zero_shot_llm" else f"{method}_step{step}_val.jsonl"
    src = P1_OUT / "preds" / doc / p1_name
    if not src.is_file():
        return False
    rows = read_jsonl(src)
    exp_ids = [r["case_id"] for r in expected_val]
    by_id = {str(r["case_id"]): r for r in rows}
    if set(by_id) != set(exp_ids):
        return False
    norm = HerbNormalizer()
    imported = []
    for vrow in expected_val:
        r = by_id[vrow["case_id"]]
        imported.append({
            "case_id": vrow["case_id"],
            "text_key": vrow["text_key"],
            "doctor_id": doc,
            "method": method,
            "step": int(step),
            "ok": bool(r.get("ok", True)),
            "syndrome": list(r.get("syndrome") or []),
            "treatment": list(r.get("treatment") or []),
            "formula": list(r.get("formula") or []),
            "herbs": norm.normalize_list(r.get("herbs") or []),
            "reasoning": str(r.get("reasoning") or ""),
            "prompt_tokens": int((r.get("meta") or {}).get("prompt_tokens", 0) or 0),
            "imported_from_p1": str(src.relative_to(ROOT)),
        })
    atomic_write_jsonl(dest, imported)
    return True


def run_fast_stream(
    *,
    tier: str,
    stream: str,
    tr: Sequence[dict[str, Any]],
    va: Sequence[dict[str, Any]],
    steps: Sequence[int],
    n0: int,
    policy,
    llm,
    out_root: Path,
    workers: int,
    reuse_p1: bool = False,
) -> dict[str, Any]:
    """Run ArchSkill v2 (EB-DAMR-4 + Centroid ablation), Zero-Shot, Casebook-25, Case-RAG-5."""
    t0 = time.monotonic()
    norm = HerbNormalizer()
    stats: dict[str, Any] = {"tier": tier, "stream": stream, "steps": {}}

    # 1. Zero-Shot LLM (step-invariant, stored once at steps[0])
    zs_dest = _pred_file(out_root, tier, stream, "zero_shot_llm", 0)
    if not zs_dest.is_file():
        if not (reuse_p1 and _try_import_p1_pred(out_root, stream, "zero_shot_llm", 0, va)):
            zs = ZeroShotLLMBaseline(llm, task_name=f"s2_{tier}_{stream}_zero_shot", normalizer=norm)
            mem0 = build_memory_state([])
            rows_zs = _eval_agent_val_parallel(zs, va, mem0, method="zero_shot_llm", step=0, workers=workers)
            atomic_write_jsonl(zs_dest, rows_zs)
            print(f"[S2][{tier}][{stream}] zero_shot_llm sealed ({len(rows_zs)} rows)", flush=True)

    # 2. ArchSkill v2 runner (incremental O(ΔC) across checkpoints!)
    arch_runner = ArchSkillV2Runner(
        f"{tier}_{stream}",
        llm,
        n0=n0,
        policy=policy,
        cache_dir=out_root / "archskill_v2_cards",
        normalizer=norm,
        workers=workers,
    )

    for nominal in steps:
        n = min(int(nominal), len(tr))
        prefix = tr[:n]
        step_meta: dict[str, Any] = {"n": n}

        # 2a. ArchSkill v2 advance + induce ONLY new/refined cards
        audit = arch_runner.advance_to(tr, n)
        active_cards, _, ind_meta = arch_runner.ensure_cards_induced()
        step_meta["archskill_v2_audit"] = audit
        step_meta["archskill_v2_induce"] = ind_meta

        for router in ("eb_damr_4", "centroid"):
            mname = f"archskill_v2_{router}"
            dest = _pred_file(out_root, tier, stream, mname, nominal)
            if not dest.is_file():
                rows = arch_runner.predict_val(va, active_cards, router=router, step_tag=nominal)
                atomic_write_jsonl(dest, rows)
                print(
                    f"[S2][{tier}][{stream}] {mname:22s} N={n:5d} C={audit['n_cards']:3d} "
                    f"ok={ind_meta['cards_ok']}/{ind_meta['n_cards']} new_ind={ind_meta['newly_induced']:3d} sealed ({len(rows)} rows)",
                    flush=True,
                )

        # 2b. Casebook-25 & Case-RAG Top-5 on identical training prefix
        mem = build_memory_state(prefix)
        for mname in ("casebook_25", "case_rag_k5"):
            dest = _pred_file(out_root, tier, stream, mname, nominal)
            if dest.is_file():
                continue
            if reuse_p1 and nominal <= 500 and _try_import_p1_pred(out_root, stream, mname, nominal, va):
                continue
            if mname == "casebook_25":
                if len(prefix) <= 600:
                    idxs = select_kmeans_prototypes([to_case_input(r) for r in prefix], 25, random_state=42, n_init=10)
                else:
                    # Fast CountSketch k-means prototype selection matching S1 for N>=1000
                    from archskill_scaling import csr as _csr, kmeans as _km, projected as _proj, terms as _terms, unit as _unit
                    lex: dict[str, int] = {}
                    feats = [tuple(lex.setdefault(t, len(lex)) for t in _terms(r["text"])) for r in prefix]
                    xm = _csr(feats, len(lex))
                    idf = np.log((len(prefix) + 1.0) / (1.0 + np.asarray(xm.sum(axis=0)).ravel())) + 1.0
                    sk = _proj(_unit(xm.multiply(idf)))
                    labs, ctrs = _km(sk, 25, seed=42)
                    idxs = sorted(int(np.flatnonzero(labs == j)[np.argmax(sk[np.flatnonzero(labs == j)] @ ctrs[j])]) for j in range(25))
                pool_ids = [prefix[i]["case_id"] for i in idxs]
                cb = CasebookBaseline(llm, pool_case_ids=pool_ids, task_name=f"s2_{tier}_{stream}_cb25_s{nominal}", normalizer=norm)
                rows = _eval_agent_val_parallel(cb, va, mem, method=mname, step=nominal, workers=workers)
            else:
                rag = CaseRAGBaseline(llm, k=5, task_name=f"s2_{tier}_{stream}_rag5_s{nominal}", normalizer=norm)
                # Pre-warm TF-IDF index on main thread before multithreaded val inference.
                if va:
                    rag._index.query(to_case_input(va[0]), mem, k=5)
                rows = _eval_agent_val_parallel(rag, va, mem, method=mname, step=nominal, workers=workers)
            atomic_write_jsonl(dest, rows)
            print(f"[S2][{tier}][{stream}] {mname:22s} N={n:5d} sealed ({len(rows)} rows)", flush=True)

        stats["steps"][str(nominal)] = step_meta

    stats["elapsed_s"] = round(time.monotonic() - t0, 2)
    atomic_write_json(out_root / "meta" / f"{tier}_{stream}_fast.json", stats)
    return stats


def _make_embedder(mock: bool, cache_dir: Path):
    if mock:
        return TfidfSVDEmbedder()
    # Only use local Qwen3-Embedding-0.6B when CUDA GPU is available (CPU is ~8s/text);
    # otherwise use fast, deterministic char-ngram TfidfSVDEmbedder (~2ms/text).
    try:
        import torch
        if torch.cuda.is_available():
            emb = LocalSentenceTransformerEmbedder(
                model_name="Qwen/Qwen3-Embedding-0.6B",
                cache_file=cache_dir / "qwen3_emb_cache.npz",
            )
            emb.embed(["测试病历"])
            return emb
    except Exception as exc:
        print(f"[S2][WARN] LocalSentenceTransformerEmbedder fallback to TfidfSVD: {exc}", flush=True)
    return TfidfSVDEmbedder()


def run_evolving_stream(
    *,
    tier: str,
    stream: str,
    method: str,
    tr: Sequence[dict[str, Any]],
    va: Sequence[dict[str, Any]],
    steps: Sequence[int],
    llm,
    out_root: Path,
    val_workers: int = 8,
    reuse_p1_step500: bool = False,
    budget_cap_updates: int | None = None,
    mock: bool = False,
) -> dict[str, Any]:
    """Run one online evolving baseline across checkpoints with atomic checkpoint resume."""
    from rskill.s2.faithful_ace import FaithfulBoundedACEAgent

    t0 = time.monotonic()
    norm = HerbNormalizer()
    if method == "reasoning_bank":
        agent = ReasoningBankAgent(llm, embedder=_make_embedder(mock, out_root / "caches"), normalizer=norm)
    elif method == "faithful_ace":
        agent = FaithfulBoundedACEAgent(llm, max_bullets=80, semantic_dedup_cosine=0.62, normalizer=norm)
    elif method == "dynamic_cheatsheet":
        agent = DynamicCheatsheetAgent(llm, curator_max_tokens=8192, max_cheatsheet_chars=3000, normalizer=norm)
    elif method == "training_free_grpo":
        agent = TrainingFreeGRPOAgent(llm, group_size=4, rollout_workers=1 if mock else 4, normalizer=norm)
    elif method == "expel":
        agent = ExpeLAgent(llm, normalizer=norm)
    else:
        raise ValueError(f"unknown evolving method: {method}")

    # Determine starting step via latest saved S2 snapshot OR P1 step_500 snapshot!
    start_step = 0
    # Check existing S2 snapshots first (clean crash resume!)
    snap_dir = out_root / "snapshots" / tier / stream / method
    if snap_dir.is_dir():
        existing = []
        for p in snap_dir.glob("step_*.json"):
            try:
                existing.append((int(p.stem.split("_")[1]), p))
            except Exception:
                pass
        if existing:
            s_num, s_path = max(existing)
            snap = json.loads(s_path.read_text(encoding="utf-8"))
            agent.load_state(snap["state"])
            if method == "dynamic_cheatsheet" and agent.max_cheatsheet_chars is not None and len(agent.cheatsheet) > agent.max_cheatsheet_chars:
                agent.cheatsheet = agent.cheatsheet[: agent.max_cheatsheet_chars]
            agent.steps_seen = int(snap["step"])
            start_step = int(snap["step"])
            print(f"[S2][{tier}][{stream}][{method}] resumed S2 snapshot step={start_step}", flush=True)

    # Otherwise, on Tier 1 for methods matching P1, import P1 step_500 snapshot & step<=500 preds!
    if start_step == 0 and reuse_p1_step500 and method in ("reasoning_bank", "dynamic_cheatsheet", "training_free_grpo", "expel"):
        p1_snap = P1_OUT / "snapshots" / stream / method / "step_500.json"
        if p1_snap.is_file():
            snap = json.loads(p1_snap.read_text(encoding="utf-8"))
            agent.load_state(snap["state"])
            agent.steps_seen = 500
            start_step = 500
            for prev_s in (100, 250, 500):
                _try_import_p1_pred(out_root, stream, method, prev_s, va)
            atomic_write_json(_snap_file(out_root, tier, stream, method, 500), snap)
            print(f"[S2][{tier}][{stream}][{method}] loaded P1 step_500 snapshot!", flush=True)

    # Build training MemoryState up to start_step (strictly train rows, no rationale).
    mem = build_memory_state(tr[:start_step])

    # Optional uniform sub-sampling for Tier 2 budget-matched evolving baselines (e.g. 500 updates across 18K).
    n_max = min(int(steps[-1]), len(tr))
    if budget_cap_updates is not None and budget_cap_updates < n_max:
        active_indices = set(np.linspace(0, n_max - 1, budget_cap_updates, dtype=int).tolist())
    else:
        active_indices = None

    step_set = {min(int(s), len(tr)): int(s) for s in steps}
    checkpoint_every = 100

    for idx in range(start_step, n_max):
        row = tr[idx]
        ci = to_case_input(row)
        cg = to_case_gold(row)
        if active_indices is None or idx in active_indices:
            pred = agent.predict(ci, mem)
            agent.update(mem, ci, pred, cg)
        else:
            mem.add(ci, cg, include_rationale=False)
            agent.steps_seen += 1

        step_now = idx + 1
        # Periodic crash-safe checkpoint every 100 steps or at eval checkpoint
        if (step_now % checkpoint_every == 0) or (step_now in step_set):
            snap_payload = {
                "method": method,
                "tier": tier,
                "stream": stream,
                "step": step_now,
                "entry_count": agent.memory_entry_count(),
                "est_tokens": estimate_tokens(agent.render_memory_text()),
                "state": agent.export_state(),
            }
            atomic_write_json(_snap_file(out_root, tier, stream, method, step_now), snap_payload)
            if step_now % 200 == 0 and step_now not in step_set:
                print(
                    f"[S2][{tier}][{stream}][{method}] progress step={step_now}/{n_max} "
                    f"entries={snap_payload['entry_count']} tok={snap_payload['est_tokens']}",
                    flush=True,
                )

        if step_now in step_set:
            nominal = step_set[step_now]
            dest = _pred_file(out_root, tier, stream, method, nominal)
            if not dest.is_file():
                rows = _eval_agent_val_parallel(agent, va, mem, method=method, step=nominal, workers=val_workers)
                atomic_write_jsonl(dest, rows)
                print(
                    f"[S2][{tier}][{stream}][{method}] EVAL N={step_now} sealed "
                    f"(entries={agent.memory_entry_count()}, mem_tok={estimate_tokens(agent.render_memory_text())})",
                    flush=True,
                )

    return {
        "tier": tier,
        "stream": stream,
        "method": method,
        "final_step": n_max,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "entries": agent.memory_entry_count(),
        "mem_tokens": estimate_tokens(agent.render_memory_text()),
    }


def _score_herbs_pred(pred_herbs: Sequence[str], gold_herbs: Sequence[str], resident: set[str]) -> dict[str, float]:
    p = list(dict.fromkeys(pred_herbs))[:15]
    g = set(gold_herbs)
    hits = len(set(p) & g)
    f15 = (2.0 * hits / (15.0 + len(g))) if g else 0.0
    p5 = len(set(p[:5]) & g) / 5.0
    a, b = set(p) - resident, g - resident
    den = len(a) + len(b)
    nc15 = (2.0 * len(a & b) / den) if den else 1.0
    return {"f1@15": f15, "nc_f1@15": nc15, "p@5": p5}


def _core_herbs(train_rows: Sequence[Mapping[str, Any]], threshold: float = 0.4) -> set[str]:
    freq = Counter(h for r in train_rows for h in set(r["herbs"]))
    n = max(1, len(train_rows))
    return {h for h, cnt in freq.items() if (cnt / float(n)) >= threshold}


def run_calibrate_judge(out_root: Path, *, mock: bool = False, workers: int = 16) -> dict[str, Any]:
    """Calibrate 1-call combined gpt-5.6-luna judge against Route 2 sealed 2-call judge on 100 cases."""
    r2_root = ROOT / "runs/route2_teachability"
    gold_path = ROOT / "data/gancao_emr_rskill/p1_3doc_val_rationale_gold.jsonl"
    gold = {r["case_id"]: r for r in read_jsonl(gold_path)}

    # Sample 100 stratified cases across the 3 doctors (34 + 33 + 33) from deepseek/archskill_centroid_purellm
    # and qwen3.8-flash/archskill_centroid (already sealed in Route 2!).
    samples = []
    two_call: dict[str, Any] = {}
    quotas = {"108635": 34, "124126": 33, "182": 33}
    for doc, qn in quotas.items():
        pred_p = r2_root / "preds/qwen3.8-flash/archskill_centroid" / f"{doc}.jsonl"
        judge_p = r2_root / "judge/qwen3.8-flash/archskill_centroid" / f"{doc}.json"
        if not (pred_p.is_file() and judge_p.is_file()):
            raise FileNotFoundError(f"missing Route 2 calibration files for {doc}")
        preds = read_jsonl(pred_p)[:qn]
        jdata = json.loads(judge_p.read_text(encoding="utf-8"))["per_case"]
        for row in preds:
            cid = str(row["case_id"])
            samples.append(row)
            two_call[cid] = jdata[cid]

    ledger = CostLedger()
    if mock:
        llm = _mock_llm(ledger)
    else:
        llm, _ = make_opencode_judge_client(out_root / "caches/judge_calibration.sqlite", workers=workers, ledger=ledger)
    judge = CombinedRationaleJudge(llm, task_prefix="s2_cal_combined_judge")

    def one(row):
        cid = str(row["case_id"])
        g = gold[cid]
        res = judge.judge_pair(cid, row.get("syndrome") or [], g["syndrome"], row.get("treatment") or [], g["treatment"])
        return cid, res

    pairs = parallel_map(one, samples, workers=1 if mock else workers)
    combined = {cid: res for cid, res in pairs}
    stats = calibration_stats(combined, two_call)
    out = {"calibration": stats, "ledger": ledger.summary()}
    atomic_write_json(out_root / "judge_calibration.json", out)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return out


def run_judge_s2(
    out_root: Path,
    *,
    tier: str,
    step: int,
    methods: Sequence[str],
    docs: Sequence[str],
    mock: bool = False,
    workers: int = 16,
) -> dict[str, Any]:
    """Standard 2-call `gpt-5.6-luna` LLMRationaleJudge with field-level parallelism (100% Route 2 parity)."""
    tr_gc, va_gc, gold_rat = load_isolated_gancao()
    ledger = CostLedger()
    traffic = None
    if mock:
        llm = _mock_llm(ledger)
    else:
        llm, traffic = make_opencode_judge_client(
            out_root / "caches/judge_s2_gpt56_luna.sqlite",
            workers=workers,
            ledger=ledger,
            max_tokens=256,
        )
    judge = LLMRationaleJudge(llm, task_prefix="s2_gpt56_luna")

    streams = list(docs) if tier == "tier1" else ["gancao"]
    summary: dict[str, Any] = {}
    for m in methods:
        step_key = 0 if m == "zero_shot_llm" else int(step)
        summary[m] = {}
        for stream in streams:
            pred_path = _pred_file(out_root, tier, stream, m, step_key)
            if not pred_path.is_file():
                print(f"[S2][JUDGE] skip missing pred: {pred_path}", flush=True)
                continue
            dest = out_root / "judge" / tier / stream / f"{m}_step{step_key}.json"
            if dest.is_file():
                existing = json.loads(dest.read_text(encoding="utf-8"))
                summary[m][stream] = existing["summary"]
                continue

            preds = read_jsonl(pred_path)
            jobs = []
            for row in preds:
                cid = str(row["case_id"])
                if cid not in gold_rat:
                    continue
                g = gold_rat[cid]
                jobs.append((cid, "syndrome", list(row.get("syndrome") or []), list(g.get("syndrome") or [])))
                jobs.append((cid, "treatment", list(row.get("treatment") or []), list(g.get("treatment") or [])))

            def _one(job):
                cid, field, p_terms, g_terms = job
                return cid, field, judge.judge(cid, field, p_terms, g_terms)

            t0 = time.monotonic()
            results = parallel_map(_one, jobs, workers=1 if mock else workers)
            per_case: dict[str, dict[str, Any]] = {}
            for cid, field, val in results:
                per_case.setdefault(cid, {})[field] = val

            # Compute summary + output length stats for length-controlled audit
            stats: dict[str, Any] = {}
            for field in ("syndrome", "treatment"):
                entries = [pc[field] for pc in per_case.values() if field in pc]
                valid = [e for e in entries if e.get("ok", True)]
                lens = [sum(len(str(t)) for t in (r.get(field) or [])) for r in preds if str(r["case_id"]) in per_case]
                cnts = [len(r.get(field) or []) for r in preds if str(r["case_id"]) in per_case]
                stats[field] = {
                    "n": len(valid),
                    "equiv_rate": round(float(np.mean([bool(e.get("equivalent")) for e in valid])) * 100, 2) if valid else 0.0,
                    "score_mean": round(float(np.mean([float(e.get("score", 0.0)) for e in valid])) * 100, 2) if valid else 0.0,
                    "avg_chars": round(float(np.mean(lens)), 1) if lens else 0.0,
                    "avg_items": round(float(np.mean(cnts)), 2) if cnts else 0.0,
                }
            payload = {
                "tier": tier,
                "stream": stream,
                "method": m,
                "step": step_key,
                "n": len(per_case),
                "summary": stats,
                "per_case": per_case,
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            atomic_write_json(dest, payload)
            summary[m][stream] = stats
            print(
                f"[S2][JUDGE] {tier}/{stream}/{m}@step{step_key}: "
                f"syn={stats['syndrome']['score_mean']:.2f}({stats['syndrome']['equiv_rate']:.1f}%) "
                f"trt={stats['treatment']['score_mean']:.2f}({stats['treatment']['equiv_rate']:.1f}%) "
                f"[{payload['elapsed_s']:.1f}s]",
                flush=True,
            )

    out = {"tier": tier, "step": step, "summary": summary, "ledger": ledger.summary(), "traffic": traffic.snapshot() if traffic else {}}
    atomic_write_json(out_root / f"judge_summary_{tier}_step{step}.json", out)
    return out


def run_report(out_root: Path) -> dict[str, Any]:
    """Score all sealed S2 prediction files and render Markdown + JSON summary."""
    tr_gc, va_gc, _ = load_isolated_gancao()
    tr_ptm, va_ptm = load_isolated_ptm()

    summary: dict[str, Any] = {"tier1": {}, "tier2": {}}
    md: list[str] = ["# S2 Real-LLM Fixed-Budget Knowledge Scaling 报告\n"]

    # Tier 1: 3 doctors
    t1_methods = sorted({
        p.stem.rsplit("_step", 1)[0]
        for d in DOCS
        for p in (out_root / "preds/tier1" / d).glob("*.jsonl")
    }) if (out_root / "preds/tier1").is_dir() else []

    if t1_methods:
        md.append("## 1. Tier 1：三医生扩展曲线（100 → 1,800，300 例 P1 固定验证集均值，NC-F1@15 / F1@15 %）\n")
        md.append("| 方法 | Step 100 | Step 250 | Step 500 | Step 1000 | Step 1800 (NC / F1 / P@5) | Avg Prompt Tok |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        doc_splits = {d: get_tier1_doctor_split(tr_gc, va_gc, d) for d in DOCS}
        for m in t1_methods:
            summary["tier1"][m] = {}
            cells = []
            last_tok = 0.0
            for st in TIER1_STEPS:
                step_key = 0 if m == "zero_shot_llm" else st
                doc_ncs, doc_f1s, doc_p5s, doc_toks = [], [], [], []
                for d in DOCS:
                    pf = _pred_file(out_root, "tier1", d, m, step_key)
                    if not pf.is_file():
                        continue
                    tr_d, va_d = doc_splits[d]
                    n_eff = min(st, len(tr_d))
                    res_core = _core_herbs(tr_d[:n_eff], 0.4)
                    gold_map = {r["case_id"]: r["herbs"] for r in va_d}
                    rows = read_jsonl(pf)
                    sc = [_score_herbs_pred(r["herbs"], gold_map[r["case_id"]], res_core) for r in rows]
                    doc_ncs.append(float(np.mean([x["nc_f1@15"] for x in sc])))
                    doc_f1s.append(float(np.mean([x["f1@15"] for x in sc])))
                    doc_p5s.append(float(np.mean([x["p@5"] for x in sc])))
                    doc_toks.append(float(np.mean([r.get("prompt_tokens", 0) for r in rows])))
                if doc_ncs:
                    nc_m, f1_m, p5_m, tk_m = np.mean(doc_ncs)*100, np.mean(doc_f1s)*100, np.mean(doc_p5s)*100, np.mean(doc_toks)
                    summary["tier1"][m][str(st)] = {
                        "n_docs": len(doc_ncs),
                        "nc_f1@15": round(float(nc_m), 2),
                        "f1@15": round(float(f1_m), 2),
                        "p@5": round(float(p5_m), 2),
                        "prompt_tokens": round(float(tk_m), 1),
                    }
                    tag_d = "" if len(doc_ncs) == 3 else f" ({len(doc_ncs)}/3)"
                    cells.append(f"{nc_m:.2f} / {f1_m:.2f} / {p5_m:.2f}{tag_d}" if st == 1800 else f"{nc_m:.2f}{tag_d}")
                    last_tok = float(tk_m)
                else:
                    cells.append("—")
            md.append(f"| {m} | " + " | ".join(cells) + f" | {last_tok:.0f} |")

    # Tier 2: Gancao 10-doc + PTM-Unique
    for t2_name, steps_t2, loader in (
        ("gancao", TIER2_GANCAO_STEPS, lambda: get_tier2_gancao_split(tr_gc, va_gc)),
        ("ptm", TIER2_PTM_STEPS, lambda: get_tier2_ptm_split(tr_ptm, va_ptm)),
    ):
        pdir = out_root / "preds/tier2" / t2_name
        if not pdir.is_dir():
            continue
        t2_methods = sorted({p.stem.rsplit("_step", 1)[0] for p in pdir.glob("*.jsonl")})
        if not t2_methods:
            continue
        tr_t2, va_t2 = loader()
        gold_map = {r["case_id"]: r["herbs"] for r in va_t2}
        summary["tier2"][t2_name] = {}
        md.append(f"\n## 2. Tier 2 ({t2_name.upper()}): 500 例隔离验证集扩展曲线（NC-F1@15 / F1@15 %）\n")
        md.append("| 方法 | " + " | ".join(f"N={s}" for s in steps_t2) + " | Avg Prompt Tok |")
        md.append("|---|" + "---:|" * (len(steps_t2) + 1))
        for m in t2_methods:
            summary["tier2"][t2_name][m] = {}
            cells = []
            last_tok = 0.0
            for st in steps_t2:
                step_key = 0 if m == "zero_shot_llm" else st
                pf = _pred_file(out_root, "tier2", t2_name, m, step_key)
                if not pf.is_file():
                    cells.append("—")
                    continue
                n_eff = min(st, len(tr_t2))
                res_core = _core_herbs(tr_t2[:n_eff], 0.4)
                rows = read_jsonl(pf)
                sc = [_score_herbs_pred(r["herbs"], gold_map[r["case_id"]], res_core) for r in rows]
                nc_m = float(np.mean([x["nc_f1@15"] for x in sc])) * 100
                f1_m = float(np.mean([x["f1@15"] for x in sc])) * 100
                p5_m = float(np.mean([x["p@5"] for x in sc])) * 100
                tk_m = float(np.mean([r.get("prompt_tokens", 0) for r in rows]))
                summary["tier2"][t2_name][m][str(st)] = {"nc_f1@15": round(nc_m, 2), "f1@15": round(f1_m, 2), "p@5": round(p5_m, 2), "prompt_tokens": round(tk_m, 1)}
                cells.append(f"{nc_m:.2f} ({f1_m:.2f})" if st == steps_t2[-1] else f"{nc_m:.2f}")
                last_tok = tk_m
            md.append(f"| {m} | " + " | ".join(cells) + f" | {last_tok:.0f} |")

    atomic_write_json(out_root / "summary_s2.json", summary)
    (out_root / "report_s2_zh.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("tier1_fast", "tier2_fast", "tier1_evolving", "tier2_budget_matched", "calibrate_judge", "judge_s2", "report"))
    ap.add_argument("--out", type=Path, default=S2_OUT)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--judge_workers", type=int, default=16)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--methods", type=str, default="reasoning_bank,faithful_ace,dynamic_cheatsheet,training_free_grpo,expel")
    ap.add_argument("--docs", type=str, default="108635,124126,182")
    ap.add_argument("--tier", type=str, default="tier1")
    ap.add_argument("--step", type=int, default=1800)
    ap.add_argument("--max_step", type=int, default=0)
    ap.add_argument("--no_p1_reuse", action="store_true")
    args = ap.parse_args()

    out_root = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    if args.stage == "report":
        run_report(out_root)
        return
    if args.stage == "calibrate_judge":
        run_calibrate_judge(out_root, mock=args.mock, workers=args.judge_workers)
        return
    if args.stage == "judge_s2":
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        docs = [d.strip() for d in args.docs.split(",") if d.strip()]
        run_judge_s2(out_root, tier=args.tier, step=args.step, methods=methods, docs=docs, mock=args.mock, workers=args.judge_workers)
        return

    ledger = CostLedger()
    shared_traffic = None
    if args.mock:
        llm = _mock_llm(ledger)
    else:
        llm, shared_traffic = make_workbuddy_client(
            out_root / f"caches/wb_{args.stage}.sqlite",
            workers=args.workers,
            ledger=ledger,
        )

    if args.stage == "tier1_fast":
        tr_gc, va_gc, _ = load_isolated_gancao()
        docs = [d.strip() for d in args.docs.split(",") if d.strip()]
        # Run all 3 doctors concurrently sharing the global 24-32w WorkBuddy traffic pool!
        per_doc_w = max(1, args.workers // max(1, len(docs)))
        with ThreadPoolExecutor(max_workers=len(docs)) as outer:
            futs = {}
            for doc in docs:
                tr_d, va_d = get_tier1_doctor_split(tr_gc, va_gc, doc)
                futs[outer.submit(
                    run_fast_stream,
                    tier="tier1", stream=doc, tr=tr_d, va=va_d, steps=TIER1_STEPS,
                    n0=100, policy=TIER1_POLICY, llm=llm, out_root=out_root,
                    workers=1 if args.mock else per_doc_w, reuse_p1=not args.no_p1_reuse,
                )] = doc
            for fut in as_completed(futs):
                fut.result()

    elif args.stage == "tier2_fast":
        tr_gc, va_gc, _ = load_isolated_gancao()
        tr_ptm, va_ptm = load_isolated_ptm()
        tr_g2, va_g2 = get_tier2_gancao_split(tr_gc, va_gc)
        tr_p2, va_p2 = get_tier2_ptm_split(tr_ptm, va_ptm)
        per_stream_w = max(1, args.workers // 2)
        with ThreadPoolExecutor(max_workers=2) as outer:
            f1 = outer.submit(
                run_fast_stream,
                tier="tier2", stream="gancao", tr=tr_g2, va=va_g2, steps=TIER2_GANCAO_STEPS,
                n0=500, policy=TIER2_PARETO_POLICY, llm=llm, out_root=out_root,
                workers=1 if args.mock else per_stream_w, reuse_p1=False,
            )
            f2 = outer.submit(
                run_fast_stream,
                tier="tier2", stream="ptm", tr=tr_p2, va=va_p2, steps=TIER2_PTM_STEPS,
                n0=500, policy=TIER2_PARETO_POLICY, llm=llm, out_root=out_root,
                workers=1 if args.mock else per_stream_w, reuse_p1=False,
            )
            f1.result()
            f2.result()

    elif args.stage == "tier1_evolving":
        tr_gc, va_gc, _ = load_isolated_gancao()
        docs = [d.strip() for d in args.docs.split(",") if d.strip()]
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        t1_steps = tuple(s for s in TIER1_STEPS if args.max_step <= 0 or s <= args.max_step)
        jobs = [(d, m) for d in docs for m in methods]
        # Outer matrix parallelism: all (doc × method) streams run simultaneously sharing the WorkBuddy pool!
        with ThreadPoolExecutor(max_workers=1 if args.mock else len(jobs)) as outer:
            futs = {}
            for doc, m in jobs:
                tr_d, va_d = get_tier1_doctor_split(tr_gc, va_gc, doc)
                # Dedicated per-stream SQLite cache prevents write contention across parallel streams!
                if args.mock:
                    stream_llm = llm
                else:
                    stream_llm, _ = make_workbuddy_client(
                        out_root / f"caches/wb_t1_{doc}_{m}.sqlite",
                        workers=args.workers,
                        ledger=ledger,
                        traffic=shared_traffic,
                    )
                futs[outer.submit(
                    run_evolving_stream,
                    tier="tier1", stream=doc, method=m, tr=tr_d, va=va_d, steps=t1_steps,
                    llm=stream_llm, out_root=out_root, val_workers=1 if args.mock else 4,
                    reuse_p1_step500=not args.no_p1_reuse, mock=args.mock,
                )] = (doc, m)
            for fut in as_completed(futs):
                doc, m = futs[fut]
                res = fut.result()
                print(f"[S2][DONE] tier1/{doc}/{m}: {res}", flush=True)

    elif args.stage == "tier2_budget_matched":
        tr_gc, va_gc, _ = load_isolated_gancao()
        tr_ptm, va_ptm = load_isolated_ptm()
        tr_g2, va_g2 = get_tier2_gancao_split(tr_gc, va_gc)
        tr_p2, va_p2 = get_tier2_ptm_split(tr_ptm, va_ptm)
        specs = [
            ("gancao", tr_g2, va_g2, TIER2_GANCAO_STEPS, "reasoning_bank"),
            ("gancao", tr_g2, va_g2, TIER2_GANCAO_STEPS, "faithful_ace"),
            ("ptm", tr_p2, va_p2, TIER2_PTM_STEPS, "reasoning_bank"),
            ("ptm", tr_p2, va_p2, TIER2_PTM_STEPS, "faithful_ace"),
        ]
        with ThreadPoolExecutor(max_workers=1 if args.mock else len(specs)) as outer:
            futs = {}
            for sname, tr_s, va_s, steps_s, m in specs:
                if args.mock:
                    stream_llm = llm
                else:
                    stream_llm, _ = make_workbuddy_client(
                        out_root / f"caches/wb_t2_{sname}_{m}.sqlite",
                        workers=args.workers,
                        ledger=ledger,
                        traffic=shared_traffic,
                    )
                futs[outer.submit(
                    run_evolving_stream,
                    tier="tier2", stream=sname, method=m, tr=tr_s, va=va_s, steps=steps_s,
                    llm=stream_llm, out_root=out_root, val_workers=1 if args.mock else 6,
                    reuse_p1_step500=False, budget_cap_updates=500, mock=args.mock,
                )] = (sname, m)
            for fut in as_completed(futs):
                res = fut.result()
                print(f"[S2][DONE] tier2_budget/{res['stream']}/{res['method']}: {res}", flush=True)

    meta = {"stage": args.stage, "ledger": ledger.summary(), "traffic": shared_traffic.snapshot() if shared_traffic else {}}
    atomic_write_json(out_root / f"run_meta_{args.stage}.json", meta)
    run_report(out_root)


if __name__ == "__main__":
    main()
