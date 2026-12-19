#!/usr/bin/env python3
"""P1 Single-Doctor Stream Experiment Runner (supports both 1-doctor×100 smoke and full 3-doctor×500 P1).

Strict invariants:
  - Never touches `test` split.
  - Sequential online training (`workers=1`) via `OnlineEngine`: predict -> flush+fsync -> reveal -> update.
  - Evolving methods NEVER receive hidden physician rationales (syndrome/treatment/formula/disease) during training.
  - Saves full memory snapshots to `<out_dir>/snapshots/<doctor_id>/<method>/step_<k>.json`.
  - Independent methods can run concurrently across threads with isolated SQLite WAL caches and CostLedgers.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import (
    CaseRAGBaseline,
    GlobalFrequentBaseline,
    KNNVotingBaseline,
    ZeroShotLLMBaseline,
)
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.engine import OnlineEngine
from rskill.llm import CostLedger, MockRSkillLLM, RSkillLLMClient
from rskill.methods import (
    GENERAL_METHODS,
    LocalSentenceTransformerEmbedder,
    TfidfSVDEmbedder,
    build_evolving_method,
)
from rskill.metrics import LLMRationaleJudge, evaluate_predictions
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni

REFERENCE_METHODS: tuple[str, ...] = (
    "global_freq",
    "knn_k5",
    "knn_k10",
    "zero_shot_llm",
    "case_rag_k5",
    "case_rag_k10",
    "oracle_syn_trt",
    "oracle_syn_trt_formula",
)

NON_ORACLE_LLM_METHODS: tuple[str, ...] = (
    "zero_shot_llm",
    "case_rag_k5",
    "case_rag_k10",
) + GENERAL_METHODS


def _mock_handler(messages: list[dict[str, str]], task: str, sample_id: str) -> dict[str, Any]:
    if "rationale_judge" in task or task.startswith("judge_"):
        return {"equivalent": True, "score": 0.75, "matched_gold_count": 1, "reason": "mock equivalent"}
    if "rationalize" in task:
        return {
            "reasoning": "风寒/风热犯肺，配伍柴胡黄芩甘草辛夷疏风通窍。",
            "inferred_syndrome": ["风寒袭肺证"],
            "inferred_treatment": ["疏风通窍"],
            "inferred_formula": ["小柴胡汤"],
        }
    if task.startswith("expel_update"):
        return {"operations": [{"op": "ADD", "text": f"高频核心配伍柴胡黄芩甘草({sample_id[-4:]})"}]}
    if task == "dynamic_cheatsheet_curate":
        return {"cheatsheet": f"<cheatsheet>\n- 核心药：柴胡、黄芩、甘草、紫苏梗、蝉蜕 ({sample_id[-4:]})\n</cheatsheet>"}
    if task == "ace_generate":
        return {
            "bullet_ids": ["B001"],
            "reasoning": "疏风宣肺通窍",
            "syndrome": ["风寒袭肺证"],
            "treatment": ["疏风宣肺"],
            "formula": ["小柴胡汤"],
            "herbs": ["柴胡", "甘草", "黄芩", "紫苏梗", "蝉蜕", "辛夷"],
        }
    if task == "ace_reflect":
        return {
            "error_analysis": "保留柴胡黄芩甘草核心药对。",
            "bullet_tags": [{"id": "B001", "tag": "helpful"}],
            "candidate_insights": [{"section": "核心用药与高频配伍", "content": "鼻鼽咳嗽多用柴胡黄芩甘草。"}],
        }
    if task == "ace_curate":
        return {"operations": [{"op": "ADD", "section": "核心用药与高频配伍", "content": f"核心配伍柴胡黄芩甘草({sample_id[-4:]})"}]}
    if task.startswith("hypogenic_gen"):
        return {"hypotheses": [f"常见鼻鼽咳嗽优先考虑柴胡黄芩甘草紫苏梗蝉蜕({sample_id[-4:]})"]}
    if task == "htt_induce":
        return {
            "rules": [
                {
                    "if_pattern": "咳嗽鼻塞流涕",
                    "condition_keywords": ["咳嗽", "鼻塞"],
                    "then_herbs": ["柴胡", "黄芩", "甘草"],
                    "rationale": "和解疏风",
                }
            ]
        }
    if task == "training_free_grpo_sem_adv":
        return {"semantic_advantage": "高分采样命中柴胡黄芩甘草。"}
    if task == "training_free_grpo_exp_update":
        return {"operations": [{"op": "ADD", "content": f"优先保留柴胡黄芩甘草紫苏梗({sample_id[-4:]})"}]}
    if task.startswith("reasoning_bank_distill"):
        return {
            "items": [
                {
                    "title": f"疏风和解策略{sample_id[-3:]}",
                    "description": "鼻鼽/咳嗽优先柴胡黄芩甘草",
                    "content": "遇鼻塞咳嗽症状，核心主药优选柴胡、黄芩、甘草、紫苏梗、蝉蜕。",
                }
            ]
        }
    return {
        "reasoning": "辨证施治",
        "syndrome": ["风寒袭肺证"],
        "treatment": ["疏风宣肺"],
        "formula": ["小柴胡汤"],
        "herbs": ["柴胡", "甘草", "黄芩", "紫苏梗", "蝉蜕", "杏仁"],
    }


def _make_llm(
    *,
    mock: bool,
    base_url: str,
    model: str,
    cache_path: Path,
    max_tokens: int,
    temperature: float,
    ledger: CostLedger,
):
    if mock:
        return MockRSkillLLM(handler=_mock_handler, ledger=ledger)
    return RSkillLLMClient(
        base_url=base_url,
        model=model,
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=120,
        max_retries=4,
        rate_limit_cooldown=10.0,
        ledger=ledger,
    )


def _ledger_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    ta = after["totals"]
    tb = before["totals"]
    return {
        "calls": int(ta["calls"] - tb["calls"]),
        "live_calls": int(ta["live_calls"] - tb["live_calls"]),
        "cache_hits": int(ta["cache_hits"] - tb["cache_hits"]),
        "retries": int(ta["retries"] - tb["retries"]),
        "errors": int(ta["errors"] - tb["errors"]),
        "prompt_tokens": int(ta["prompt_tokens"] - tb["prompt_tokens"]),
        "completion_tokens": int(ta["completion_tokens"] - tb["completion_tokens"]),
        "total_tokens": int(ta["total_tokens"] - tb["total_tokens"]),
        "api_elapsed_seconds": round(float(ta["elapsed_seconds"] - tb["elapsed_seconds"]), 3),
    }


def _run_evolving_method_for_doctor(
    method_name: str,
    doctor_id: str,
    train_stream: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    checkpoints: list[int],
    *,
    out_dir: Path,
    norm: HerbNormalizer,
    shared_embedder: Any,
    mock: bool,
    base_url: str,
    model: str,
    max_tokens: int,
    eval_workers: int,
) -> dict[int, dict[str, Any]]:
    """Run one evolving method sequentially along train_stream, freezing & evaluating each checkpoint."""
    max_step = max(checkpoints)
    ckpt_set = sorted(set(checkpoints))
    cache_path = out_dir / "caches" / f"{doctor_id}_{method_name}.sqlite"
    ledger = CostLedger()
    llm = _make_llm(
        mock=mock,
        base_url=base_url,
        model=model,
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=0.0,
        ledger=ledger,
    )

    extra_kwargs: dict[str, Any] = {}
    if method_name == "training_free_grpo":
        extra_kwargs["rollout_workers"] = 1 if mock else 4
        extra_kwargs["update_batch_size"] = 5
    agent = build_evolving_method(
        method_name,
        llm,
        normalizer=norm,
        embedder=shared_embedder if method_name == "reasoning_bank" else None,
        **extra_kwargs,
    )

    engine = OnlineEngine(fsync=True)
    mem = MemoryState()
    gold_store_train = GoldStore(golds)
    train_pred_path = out_dir / "train_preds" / doctor_id / f"{method_name}_train.jsonl"

    # Check if all checkpoint snapshots already exist (for clean resume)
    snap_dir = out_dir / "snapshots" / doctor_id / method_name
    meta_dir = out_dir / "meta" / doctor_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    train_stats_by_ckpt: dict[int, dict[str, Any]] = {}
    all_snaps_exist = all((snap_dir / f"step_{k}.json").exists() for k in ckpt_set)
    if all_snaps_exist:
        print(f"  [{doctor_id}][{method_name}] Reusing existing snapshots for steps {ckpt_set}", flush=True)
        for k in ckpt_set:
            mp = meta_dir / f"{method_name}_step{k}_train_meta.json"
            if mp.exists():
                train_stats_by_ckpt[k] = json.loads(mp.read_text(encoding="utf-8"))
            else:
                train_stats_by_ckpt[k] = {"train_wall_sec": 0.0, "train_cost": {}}
    else:
        # Run strictly sequential online training from step 1..max_step, snapshotting at each checkpoint
        if train_pred_path.exists():
            train_pred_path.unlink()
        t_train_start = time.monotonic()
        led_start = ledger.summary()
        step_prev = 0
        for k in ckpt_set:
            chunk = train_stream[step_prev:k]
            agent.set_eval_mode(False)
            engine.run(
                chunk,
                gold_store_train,
                agent,
                mem,
                train_pred_path,
                update=True,
                workers=1,
                resume=False,
            )
            snap_path = snap_dir / f"step_{k}.json"
            snap = agent.save_snapshot(snap_path, step=k)
            led_now = ledger.summary()
            t_elapsed = round(time.monotonic() - t_train_start, 2)
            t_meta = {
                "step": k,
                "train_wall_sec": t_elapsed,
                "train_cost": _ledger_delta(led_now, led_start),
                "memory_entry_count": snap["entry_count"],
                "memory_char_count": snap["char_count"],
                "memory_est_tokens": snap["est_tokens"],
            }
            (meta_dir / f"{method_name}_step{k}_train_meta.json").write_text(
                json.dumps(t_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            train_stats_by_ckpt[k] = t_meta
            step_prev = k
            print(
                f"  [{doctor_id}][{method_name}] Train step={k} done in {t_elapsed:.1f}s | "
                f"calls={t_meta['train_cost']['calls']} tok={t_meta['train_cost']['total_tokens']} | "
                f"mem_entries={snap['entry_count']} mem_tok={snap['est_tokens']}",
                flush=True,
            )

    # Evaluate each frozen checkpoint on the fixed val_cases
    results_by_ckpt: dict[int, dict[str, Any]] = {}
    for k in ckpt_set:
        snap_path = snap_dir / f"step_{k}.json"
        snap = agent.load_snapshot_file(snap_path)
        agent.set_eval_mode(True)

        # Build clean frozen MemoryState up to step k (strictly without rationales)
        eval_mem = MemoryState()
        for c in train_stream[:k]:
            eval_mem.add(c, golds[c.case_id], include_rationale=False)
        eval_mem.assert_disjoint_from(val_cases)

        # Pre-warm any internal retriever/embeddings on main thread before eval ThreadPool
        if hasattr(agent, "_ensure_embeddings"):
            agent._ensure_embeddings()
        if hasattr(agent, "_retriever"):
            agent._retriever._ensure()
        if hasattr(agent, "_success_ret"):
            agent._success_ret._ensure()
            agent._all_ret._ensure()

        ev_led_before = ledger.summary()
        t_ev0 = time.monotonic()
        pred_file = out_dir / "preds" / doctor_id / f"{method_name}_step{k}_val.jsonl"
        preds, _ = engine.run(
            val_cases,
            GoldStore(golds),
            agent,
            eval_mem,
            pred_file,
            update=False,
            workers=1 if mock else eval_workers,
            resume=True,
        )
        ev_wall = round(time.monotonic() - t_ev0, 2)
        ev_cost = _ledger_delta(ledger.summary(), ev_led_before)

        ev_meta_path = meta_dir / f"{method_name}_step{k}_eval_meta.json"
        # Preserve original live cost if resumed completely from JSONL
        if ev_cost["calls"] == 0 and ev_meta_path.exists():
            saved_ev = json.loads(ev_meta_path.read_text(encoding="utf-8"))
            ev_cost = saved_ev.get("eval_cost", ev_cost)
            ev_wall = saved_ev.get("eval_wall_sec", ev_wall)
        else:
            ev_meta_path.write_text(
                json.dumps({"eval_wall_sec": ev_wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        results_by_ckpt[k] = {
            "preds": preds,
            "train_meta": train_stats_by_ckpt[k],
            "eval_wall_sec": ev_wall,
            "eval_cost": ev_cost,
            "snapshot_path": str(snap_path.relative_to(ROOT)).replace("\\", "/"),
            "snapshot_summary": {
                "entry_count": snap["entry_count"],
                "char_count": snap["char_count"],
                "est_tokens": snap["est_tokens"],
            },
        }
        print(
            f"  [{doctor_id}][{method_name}] Eval step={k} done in {ev_wall:.1f}s | "
            f"eval_calls={ev_cost['calls']} tok={ev_cost['total_tokens']}",
            flush=True,
        )

    if hasattr(llm, "close"):
        llm.close()
    return results_by_ckpt


def _run_reference_baselines_for_doctor(
    doctor_id: str,
    train_stream: list[CaseInput],
    val_cases: list[CaseInput],
    golds: dict[str, CaseGold],
    checkpoints: list[int],
    *,
    out_dir: Path,
    norm: HerbNormalizer,
    mock: bool,
    base_url: str,
    model: str,
    max_tokens: int,
    eval_workers: int,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Run all 8 reference baselines at each checkpoint."""
    ckpt_set = sorted(set(checkpoints))
    engine = OnlineEngine(fsync=True)
    meta_dir = out_dir / "meta" / doctor_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    oracle_hints = {
        c.case_id: {
            "syndrome": list(golds[c.case_id].syndrome),
            "treatment": list(golds[c.case_id].treatment),
            "formula": list(golds[c.case_id].formula),
        }
        for c in val_cases
    }

    out: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in REFERENCE_METHODS}

    # Checkpoint-invariant LLM baselines (zero_shot_llm, oracle_syn_trt, oracle_syn_trt_formula)
    invariant_arms = [
        ("zero_shot_llm", None),
        ("oracle_syn_trt", "syndrome_treatment"),
        ("oracle_syn_trt_formula", "syndrome_treatment_formula"),
    ]
    empty_mem = MemoryState()
    for arm_name, omode in invariant_arms:
        ledger = CostLedger()
        llm = _make_llm(
            mock=mock,
            base_url=base_url,
            model=model,
            cache_path=out_dir / "caches" / f"{doctor_id}_{arm_name}.sqlite",
            max_tokens=max_tokens,
            temperature=0.0,
            ledger=ledger,
        )
        agent = ZeroShotLLMBaseline(
            llm,
            normalizer=norm,
            oracle_mode=omode,
            oracle_hints=oracle_hints if omode is not None else None,
            task_name=arm_name,
            temperature=0.0,
        )
        t0 = time.monotonic()
        pred_file = out_dir / "preds" / doctor_id / f"{arm_name}_val.jsonl"
        preds, _ = engine.run(
            val_cases,
            GoldStore(golds),
            agent,
            empty_mem,
            pred_file,
            update=False,
            workers=1 if mock else eval_workers,
            resume=True,
        )
        wall = round(time.monotonic() - t0, 2)
        ev_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
        mp = meta_dir / f"{arm_name}_eval_meta.json"
        if ev_cost["calls"] == 0 and mp.exists():
            saved = json.loads(mp.read_text(encoding="utf-8"))
            ev_cost = saved.get("eval_cost", ev_cost)
            wall = saved.get("eval_wall_sec", wall)
        else:
            mp.write_text(json.dumps({"eval_wall_sec": wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if hasattr(llm, "close"):
            llm.close()
        for k in ckpt_set:
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": 0, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": ev_cost,
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": 0, "char_count": 0, "est_tokens": 0},
            }
        print(f"  [{doctor_id}][{arm_name}] Done in {wall:.1f}s | calls={ev_cost['calls']} tok={ev_cost['total_tokens']}", flush=True)

    # Checkpoint-dependent reference baselines: global_freq, knn_k5, knn_k10, case_rag_k5, case_rag_k10
    for k in ckpt_set:
        mem = MemoryState()
        for c in train_stream[:k]:
            mem.add(c, golds[c.case_id], include_rationale=False)
        mem.assert_disjoint_from(val_cases)

        # Non-LLM baselines
        for arm_name, agent in [
            ("global_freq", GlobalFrequentBaseline(top_k=15)),
            ("knn_k5", KNNVotingBaseline(k=5, top_k=15, weighted=True)),
            ("knn_k10", KNNVotingBaseline(k=10, top_k=15, weighted=True)),
        ]:
            t0 = time.monotonic()
            pred_file = out_dir / "preds" / doctor_id / f"{arm_name}_step{k}_val.jsonl"
            preds, _ = engine.run(val_cases, GoldStore(golds), agent, mem, pred_file, update=False, workers=1, resume=True)
            wall = round(time.monotonic() - t0, 3)
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": k, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": {"calls": 0, "live_calls": 0, "cache_hits": 0, "retries": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_elapsed_seconds": 0.0},
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": k, "char_count": 0, "est_tokens": 0},
            }

        # Case-RAG k=5 & k=10
        for rag_k in (5, 10):
            arm_name = f"case_rag_k{rag_k}"
            ledger = CostLedger()
            llm = _make_llm(
                mock=mock,
                base_url=base_url,
                model=model,
                cache_path=out_dir / "caches" / f"{doctor_id}_{arm_name}.sqlite",
                max_tokens=max_tokens,
                temperature=0.0,
                ledger=ledger,
            )
            agent = CaseRAGBaseline(llm, k=rag_k, normalizer=norm, task_name=arm_name, temperature=0.0)
            agent._index.ensure(mem)
            t0 = time.monotonic()
            pred_file = out_dir / "preds" / doctor_id / f"{arm_name}_step{k}_val.jsonl"
            preds, _ = engine.run(
                val_cases,
                GoldStore(golds),
                agent,
                mem,
                pred_file,
                update=False,
                workers=1 if mock else eval_workers,
                resume=True,
            )
            wall = round(time.monotonic() - t0, 2)
            ev_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
            mp = meta_dir / f"{arm_name}_step{k}_eval_meta.json"
            if ev_cost["calls"] == 0 and mp.exists():
                saved = json.loads(mp.read_text(encoding="utf-8"))
                ev_cost = saved.get("eval_cost", ev_cost)
                wall = saved.get("eval_wall_sec", wall)
            else:
                mp.write_text(json.dumps({"eval_wall_sec": wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if hasattr(llm, "close"):
                llm.close()
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": k, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": ev_cost,
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": k, "char_count": 0, "est_tokens": 0},
            }
            print(f"  [{doctor_id}][{arm_name}@step{k}] Done in {wall:.1f}s | calls={ev_cost['calls']} tok={ev_cost['total_tokens']}", flush=True)

    return out


def _run_llm_judge_for_arm(
    doctor_id: str,
    arm_name: str,
    step_k: int,
    val_cases: list[CaseInput],
    preds: dict[str, Prediction],
    golds: dict[str, CaseGold],
    *,
    out_dir: Path,
    mock: bool,
    base_url: str,
    model: str,
    workers: int,
) -> dict[str, Any]:
    """Run LLMRationaleJudge (syndrome & treatment) with 1-retry JSON repair and disk persistence."""
    judge_file = out_dir / "judge" / doctor_id / f"{arm_name}_step{step_k}.json"
    judge_file.parent.mkdir(parents=True, exist_ok=True)
    group_by_cid = {c.case_id: c.text_key for c in val_cases}

    if judge_file.exists():
        saved = json.loads(judge_file.read_text(encoding="utf-8"))
        if len(saved.get("per_case", {})) == len(val_cases):
            return saved

    ledger = CostLedger()
    llm = _make_llm(
        mock=mock,
        base_url=base_url,
        model=model,
        cache_path=out_dir / "caches" / f"{doctor_id}_judge_{arm_name}.sqlite",
        max_tokens=384,
        temperature=0.0,
        ledger=ledger,
    )
    judge = LLMRationaleJudge(llm, task_prefix=f"judge_{arm_name}")
    t0 = time.monotonic()

    def _one(c: CaseInput) -> tuple[str, dict[str, Any], dict[str, Any]]:
        p = preds[c.case_id]
        g = golds[c.case_id]
        rs = judge.judge(f"{arm_name}:s{step_k}:{c.case_id}", "syndrome", p.syndrome, g.syndrome)
        rt = judge.judge(f"{arm_name}:s{step_k}:{c.case_id}", "treatment", p.treatment, g.treatment)
        return c.case_id, rs, rt

    per_case: dict[str, dict[str, Any]] = {}
    jw = 1 if mock else workers
    if jw > 1:
        with ThreadPoolExecutor(max_workers=jw) as pool:
            for cid, rs, rt in pool.map(_one, val_cases):
                per_case[cid] = {"syndrome": rs, "treatment": rt}
    else:
        for c in val_cases:
            cid, rs, rt = _one(c)
            per_case[cid] = {"syndrome": rs, "treatment": rt}

    wall = round(time.monotonic() - t0, 2)
    cost = ledger.summary()["totals"]
    if hasattr(llm, "close"):
        llm.close()

    syn_eq = {cid: (1.0 if d["syndrome"]["equivalent"] else 0.0) for cid, d in per_case.items()}
    syn_sc = {cid: float(d["syndrome"]["score"]) for cid, d in per_case.items()}
    trt_eq = {cid: (1.0 if d["treatment"]["equivalent"] else 0.0) for cid, d in per_case.items()}
    trt_sc = {cid: float(d["treatment"]["score"]) for cid, d in per_case.items()}

    payload = {
        "syndrome_equiv_rate": cluster_bootstrap_ci(syn_eq, group_by_cid, n_boot=5000, seed=42),
        "syndrome_score": cluster_bootstrap_ci(syn_sc, group_by_cid, n_boot=5000, seed=42),
        "treatment_equiv_rate": cluster_bootstrap_ci(trt_eq, group_by_cid, n_boot=5000, seed=42),
        "treatment_score": cluster_bootstrap_ci(trt_sc, group_by_cid, n_boot=5000, seed=42),
        "ok_rate_syndrome": sum(1 for d in per_case.values() if d["syndrome"]["ok"]) / float(len(val_cases)),
        "ok_rate_treatment": sum(1 for d in per_case.values() if d["treatment"]["ok"]) / float(len(val_cases)),
        "repaired_syndrome": sum(1 for d in per_case.values() if d["syndrome"].get("repaired")),
        "repaired_treatment": sum(1 for d in per_case.values() if d["treatment"].get("repaired")),
        "shortcuts_syndrome": sum(1 for d in per_case.values() if d["syndrome"].get("shortcut")),
        "shortcuts_treatment": sum(1 for d in per_case.values() if d["treatment"].get("shortcut")),
        "wall_sec": wall,
        "cost": cost,
        "per_case": per_case,
    }
    tmp = judge_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(judge_file)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/p1_smoke")
    ap.add_argument("--split_manifest", default="data/gancao_emr_rskill/p1_single_doctor_splits.json")
    ap.add_argument("--doctors", default="", help="Comma-separated doctor IDs; empty = smoke_doctor (first doctor only)")
    ap.add_argument("--checkpoints", default="100", help="Comma-separated checkpoint steps, e.g. 100 or 100,250,500")
    ap.add_argument("--methods", default="", help="Optional comma-separated subset of evolving methods (default: all 8)")
    ap.add_argument("--base_url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--model", default="workbuddy-ai/deepseek-v4.1-flash")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--method_workers", type=int, default=8, help="Number of evolving methods to run in parallel")
    ap.add_argument("--eval_workers", type=int, default=4, help="Parallel eval workers per method")
    ap.add_argument("--judge_workers", type=int, default=10, help="Parallel LLM Judge workers")
    ap.add_argument("--embedder", choices=("qwen3", "tfidf_svd"), default="tfidf_svd")
    ap.add_argument("--no_llm_judge", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    t_global_start = time.monotonic()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.split_manifest).read_text(encoding="utf-8"))
    if args.doctors.strip():
        target_doctors = [d.strip() for d in args.doctors.split(",") if d.strip()]
    else:
        target_doctors = [manifest["meta"]["smoke_doctor"]]
    checkpoints = sorted({int(x.strip()) for x in args.checkpoints.split(",") if x.strip()})
    evolving_list = (
        [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.methods.strip()
        else list(GENERAL_METHODS)
    )

    print(
        f"[P1] Starting run | out_dir={out_dir} | doctors={target_doctors} | checkpoints={checkpoints} | "
        f"model={args.model} | mock={args.mock} | method_workers={args.method_workers}",
        flush=True,
    )

    norm = HerbNormalizer.from_repo(
        aliases_path=ROOT / "kb" / "herb_aliases.json",
        ptm_herbs_path=ROOT / "data" / "raw" / "PTM" / "data" / "herbs_contains.txt",
    )
    gc_cases, gc_golds = load_gancao_emr(ROOT / "data" / "raw" / "gancao_tcm_instruct", normalizer=norm)
    canon_splits = apply_saved_splits(gc_cases, ROOT / "data" / "gancao_emr_rskill" / "splits.json")
    train_by_id = {c.case_id: c for c in canon_splits["train"]}
    val_by_id = {c.case_id: c for c in canon_splits["val"]}

    # Shared embedder for ReasoningBank (loaded once if qwen3)
    if args.mock or args.embedder == "tfidf_svd":
        shared_embedder = TfidfSVDEmbedder(n_components=128)
    else:
        shared_embedder = LocalSentenceTransformerEmbedder(
            "Qwen/Qwen3-Embedding-0.6B",
            cache_file=out_dir / "qwen3_embedding_cache.npz",
        )

    final_report: dict[str, Any] = {
        "config": {
            "out_dir": str(out_dir),
            "model": args.model,
            "base_url": args.base_url,
            "max_tokens": args.max_tokens,
            "doctors": target_doctors,
            "checkpoints": checkpoints,
            "evolving_methods": evolving_list,
            "reference_methods": list(REFERENCE_METHODS),
            "embedder": shared_embedder.name,
            "mock": args.mock,
            "method_workers": args.method_workers,
            "eval_workers": args.eval_workers,
            "judge_workers": args.judge_workers,
        },
        "doctors": {},
    }

    for doc_id in target_doctors:
        t_doc0 = time.monotonic()
        d_info = manifest["doctors"][doc_id]
        train_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][: max(checkpoints)]]
        val_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
        # Compute doctor's full canonical train active herb vocabulary (constant across checkpoints)
        doc_train_full = [c for c in canon_splits["train"] if c.doctor_id == doc_id]
        doc_vocab = {h for c in doc_train_full for h in gc_golds[c.case_id].herbs}
        global_vocab_size = len({h for c in canon_splits["train"] for h in gc_golds[c.case_id].herbs})

        print(
            f"\n=== Doctor {doc_id} | train_stream={len(train_stream)} | val={len(val_cases)} | "
            f"doc_active_vocab={len(doc_vocab)} ===",
            flush=True,
        )

        # 1. Run all 8 reference baselines
        t_ref0 = time.monotonic()
        ref_out = _run_reference_baselines_for_doctor(
            doc_id,
            train_stream,
            val_cases,
            gc_golds,
            checkpoints,
            out_dir=out_dir,
            norm=norm,
            mock=args.mock,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            eval_workers=max(args.eval_workers, 8) if not args.mock else 1,
        )
        ref_wall = round(time.monotonic() - t_ref0, 2)
        print(f"  [{doc_id}] All 8 reference baselines finished in {ref_wall:.1f}s", flush=True)

        # 2. Run all 8 evolving methods (concurrent across methods, strictly sequential inside each method!)
        t_evo0 = time.monotonic()
        evo_out: dict[str, dict[int, dict[str, Any]]] = {}
        mw = 1 if args.mock else min(args.method_workers, len(evolving_list))
        if mw > 1:
            with ThreadPoolExecutor(max_workers=mw) as pool:
                fut_map = {
                    pool.submit(
                        _run_evolving_method_for_doctor,
                        m,
                        doc_id,
                        train_stream,
                        val_cases,
                        gc_golds,
                        checkpoints,
                        out_dir=out_dir,
                        norm=norm,
                        shared_embedder=shared_embedder,
                        mock=args.mock,
                        base_url=args.base_url,
                        model=args.model,
                        max_tokens=args.max_tokens,
                        eval_workers=args.eval_workers,
                    ): m
                    for m in evolving_list
                }
                for fut in as_completed(fut_map):
                    m = fut_map[fut]
                    evo_out[m] = fut.result()
        else:
            for m in evolving_list:
                evo_out[m] = _run_evolving_method_for_doctor(
                    m,
                    doc_id,
                    train_stream,
                    val_cases,
                    gc_golds,
                    checkpoints,
                    out_dir=out_dir,
                    norm=norm,
                    shared_embedder=shared_embedder,
                    mock=args.mock,
                    base_url=args.base_url,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    eval_workers=args.eval_workers,
                )
        evo_wall = round(time.monotonic() - t_evo0, 2)
        print(f"  [{doc_id}] All {len(evolving_list)} evolving methods finished in {evo_wall:.1f}s (parallel={mw})", flush=True)

        # Combine all 16 methods
        all_methods_order = list(REFERENCE_METHODS) + list(evolving_list)
        combined: dict[str, dict[int, dict[str, Any]]] = {}
        combined.update(ref_out)
        combined.update(evo_out)

        # 3. Evaluate metrics, run LLMRationaleJudge on all non-oracle LLM methods, compute paired Holm tests
        doc_ckpts_report: dict[str, Any] = {}
        group_by_cid = {c.case_id: c.text_key for c in val_cases}

        for k in checkpoints:
            eval_by_method: dict[str, dict[str, Any]] = {}
            judge_by_method: dict[str, dict[str, Any]] = {}

            for m in all_methods_order:
                rec = combined[m][k]
                ev = evaluate_predictions(
                    val_cases,
                    rec["preds"],
                    gc_golds,
                    active_vocab_size=len(doc_vocab),
                    k=5,
                    n_boot=5000,
                    seed=42,
                )
                eval_by_method[m] = ev

            if not args.no_llm_judge:
                t_j0 = time.monotonic()
                judge_targets = [m for m in NON_ORACLE_LLM_METHODS if m in combined]
                print(f"  [{doc_id}][step={k}] Running LLMRationaleJudge on {len(judge_targets)} methods...", flush=True)
                for m in judge_targets:
                    j_res = _run_llm_judge_for_arm(
                        doc_id,
                        m,
                        k,
                        val_cases,
                        combined[m][k]["preds"],
                        gc_golds,
                        out_dir=out_dir,
                        mock=args.mock,
                        base_url=args.base_url,
                        model=args.model,
                        workers=args.judge_workers,
                    )
                    judge_by_method[m] = j_res
                    print(
                        f"    Judge[{m}] SynEquiv={j_res['syndrome_equiv_rate']['mean']*100:.1f}% "
                        f"(sc={j_res['syndrome_score']['mean']*100:.1f}%) | "
                        f"TrtEquiv={j_res['treatment_equiv_rate']['mean']*100:.1f}% "
                        f"(sc={j_res['treatment_score']['mean']*100:.1f}%) | "
                        f"ok=({j_res['ok_rate_syndrome']*100:.0f}%,{j_res['ok_rate_treatment']*100:.0f}%) "
                        f"rep=({j_res['repaired_syndrome']},{j_res['repaired_treatment']})",
                        flush=True,
                    )
                judge_wall = round(time.monotonic() - t_j0, 2)
                print(f"  [{doc_id}][step={k}] All LLM Judge calls finished in {judge_wall:.1f}s", flush=True)
            else:
                judge_wall = 0.0

            # Primary Holm-Bonferroni contrasts: each of the 8 evolving methods vs zero_shot_llm AND vs case_rag_k5
            contrasts: dict[str, dict[str, Any]] = {}
            for ref_arm in ("zero_shot_llm", "case_rag_k5"):
                contrasts[f"evolving_vs_{ref_arm}"] = {}
                for metric in ("p@5", "f1@5", "ndcg@5"):
                    raw_c = {}
                    pvals = {}
                    for m in evolving_list:
                        la = {cid: eval_by_method[m]["per_case"][cid][metric] for cid in group_by_cid}
                        rb = {cid: eval_by_method[ref_arm]["per_case"][cid][metric] for cid in group_by_cid}
                        res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
                        raw_c[m] = res
                        pvals[m] = res["p_value"]
                    for m, apv in holm_bonferroni(pvals).items():
                        raw_c[m]["p_holm"] = apv
                    contrasts[f"evolving_vs_{ref_arm}"][metric] = raw_c

                if judge_by_method and ref_arm in judge_by_method:
                    for fld, subk in (("syndrome", "score"), ("syndrome", "equivalent"), ("treatment", "score"), ("treatment", "equivalent")):
                        cname = f"judge_{fld}_{subk}"
                        raw_c = {}
                        pvals = {}
                        for m in evolving_list:
                            if m not in judge_by_method:
                                continue
                            la = {cid: float(judge_by_method[m]["per_case"][cid][fld][subk]) for cid in group_by_cid}
                            rb = {cid: float(judge_by_method[ref_arm]["per_case"][cid][fld][subk]) for cid in group_by_cid}
                            res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
                            raw_c[m] = res
                            pvals[m] = res["p_value"]
                        for m, apv in holm_bonferroni(pvals).items():
                            raw_c[m]["p_holm"] = apv
                        contrasts[f"evolving_vs_{ref_arm}"][cname] = raw_c

            # Also key reference contrasts
            ref_pairs = [
                ("case_rag_k5", "zero_shot_llm"),
                ("case_rag_k10", "zero_shot_llm"),
                ("case_rag_k5", "knn_k5"),
                ("case_rag_k10", "knn_k10"),
                ("oracle_syn_trt", "zero_shot_llm"),
                ("oracle_syn_trt_formula", "zero_shot_llm"),
            ]
            ref_contrasts = {}
            for a, b in ref_pairs:
                la = {cid: eval_by_method[a]["per_case"][cid]["p@5"] for cid in group_by_cid}
                rb = {cid: eval_by_method[b]["per_case"][cid]["p@5"] for cid in group_by_cid}
                ref_contrasts[f"{a}_vs_{b}"] = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
            contrasts["reference_p@5"] = ref_contrasts

            methods_summary: dict[str, Any] = {}
            for m in all_methods_order:
                rec = combined[m][k]
                j_clean = (
                    {jk: jv for jk, jv in judge_by_method[m].items() if jk != "per_case"}
                    if m in judge_by_method
                    else None
                )
                methods_summary[m] = {
                    "metrics": eval_by_method[m]["summary"],
                    "judge": j_clean,
                    "train_meta": rec["train_meta"],
                    "eval_wall_sec": rec["eval_wall_sec"],
                    "eval_cost": rec["eval_cost"],
                    "snapshot_path": rec["snapshot_path"],
                    "snapshot_summary": rec["snapshot_summary"],
                }

            doc_ckpts_report[str(k)] = {
                "step": k,
                "n_train": k,
                "n_val": len(val_cases),
                "doc_active_vocab_size": len(doc_vocab),
                "global_vocab_size": global_vocab_size,
                "judge_wall_sec": judge_wall,
                "methods": methods_summary,
                "contrasts": contrasts,
            }

        final_report["doctors"][doc_id] = {
            "doctor_id": doc_id,
            "reference_wall_sec": ref_wall,
            "evolving_parallel_wall_sec": evo_wall,
            "total_doctor_wall_sec": round(time.monotonic() - t_doc0, 2),
            "checkpoints": doc_ckpts_report,
        }

    final_report["total_wall_sec"] = round(time.monotonic() - t_global_start, 2)
    res_path = out_dir / "results.json"
    tmp = res_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(res_path)
    print(f"\n[P1 DONE] Saved full results to {res_path} in {final_report['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
