#!/usr/bin/env python3
"""P1 Single-Doctor Stream Experiment Runner (supports both 1-doctor smoke and full 3-doctor×500 P1).

Upgraded Protocol (v2 — Full P1):
  - All 18 methods:
      * 10 reference baselines:
          global_freq, knn_k5, knn_k10 (top_k=20),
          zero_shot_llm, zero_shot_profile (Top-30 train[:step]),
          case_rag_k5, case_rag_k5_profile (Top-30 train[:step] + same 5 neighbors),
          case_rag_k10, oracle_syn_trt, oracle_syn_trt_formula
      * 8 general self-evolution methods:
          star_rationale, expel, dynamic_cheatsheet, ace, hypogenic, htt,
          training_free_grpo, reasoning_bank
  - All LLM methods enforce >=15 ordered canonical herbs; non-LLM baselines output top-20.
  - Full prescription metrics (P@5, F1@5/10/15, NDCG@5, MacroR@5, Cov@5, mean_pred_len, ge15_rate),
    case-specific NonCore P/R/F1@15 (primary >=40% + sensitivity >=30% & >=50%),
    per-case ΔF1@15 + Win/Tie/Loss vs same-checkpoint global_freq,
    triple-baseline cluster bootstrap + Holm-Bonferroni contrasts (vs zero_shot_llm, case_rag_k5, zero_shot_profile),
    and case-level Pearson r / Spearman rho between prescription F1@15 and LLMRationaleJudge syndrome score.
  - Faithfulness fixes:
      * Persistent `finish_reason` + truncation auditing in LLMResponse / SQLite cache / CostLedger.
      * ACE uncapped natural growth (`max_bullets=None`) + lexical near-duplicate dedup.
      * DC-Cu fixed with explicit prompt length ceiling (`<=2,800` chars) and hard `finish_reason=="length"`
        interception + single compacting retry (`:retry_compact`), using the configured WorkBuddy-first
        endpoint route (`reasoning_effort='none'`, `max_tokens=4096`).
      * ReasoningBank supports dense `BAAI/bge-m3` via HTTP tunnel (`HTTPEmbedder`) or deterministic `TfidfSVDEmbedder`.
  - Priority resume (`--resume_priority`):
      1) `ace` remaining val evals (skipping completed 500-step snapshots)
      2) `training_free_grpo` remaining train & evals
      3) `reasoning_bank` remaining train & evals
      4) Missing `LLMRationaleJudge` on all completed non-Oracle LLM methods above
      5) Fixed `dynamic_cheatsheet` from step 0 -> 500 + evals + Judge
      6) B1 (`ExpeL` 3-arm: `expel_full` reused + `expel_insights_only` + `expel_retrieval_only`) &
         B2 (`ReasoningBank` 2-arm: `reasoning_bank_items_only` reused + `reasoning_bank_items_plus_source`)
         at `step=max(checkpoints)` (default 500) + their `LLMRationaleJudge`
      7) Low-budget LLM case-reading references (`casebook_{10,25,50}` + `case_rag_k5_pool_{10,25,50}`)
         strictly over A2 k-means prototype pools (`3 doctors x 100 val x 6 arms = 1,800` calls, no Judge)
      8) Pre-generate zero-shot `d0` drafts for each doctor's `train[:max(checkpoints)]` stream
         (`3 doctors x 500 train = 1,500` calls on the configured endpoint route, strictly label-blind `CaseInput` only,
         no Judge, NO DiffSkill online run), persisted per-case to `d0_drafts/<doctor_id>_train<N>_d0.jsonl`
         for future P3 DiffSkill reuse.
      9) `stage9_diffskill_smoke`: Strictly scoped to doctor `108635` x first `100` train cases + `100` val
         cases (reusing Stage 8 train `d0` drafts & cached `zero_shot_llm` val predictions as `d0_cache`).
         Evaluates both `diffskill` (LLM apply + LLMRationaleJudge) and `diffskill_programmatic`
         (reusing the exact `step=100` library snapshot, 0 secondary LLM calls), exports per-batch
         `batch_diagnostics` and up to 5 top accepted skills with `in_sample`/`out_of_sample` stats,
         and records `full_diffskill_executed: false`.
  - Strict invariants:
      * Never touches `test` split.
      * Sequential online training (`workers=1`) via `OnlineEngine`: predict -> flush+fsync -> reveal -> update.
      * Evolving methods and doctor-profile baselines NEVER read future train/val or hidden physician rationales.
      * Preserves all checkpoint memory snapshots to `<out_dir>/snapshots/<doctor_id>/<method>/step_{100,250,500}.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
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
    CasebookBaseline,
    CaseRAGBaseline,
    CaseRAGPoolBaseline,
    GlobalFrequentBaseline,
    KNNVotingBaseline,
    ZeroShotLLMBaseline,
    memory_records_tokens,
    select_kmeans_prototype_cases,
)
from rskill.data import HerbNormalizer, apply_saved_splits, load_gancao_emr
from rskill.engine import OnlineEngine
from rskill.llm import (
    DEFAULT_LLM_KEYS_ENV_FILE,
    ENDPOINT_AUTO_DUAL,
    ENDPOINT_MAGPIE_WORKBUDDY,
    ENDPOINT_OPENCODE_GO,
    CostLedger,
    DualEndpointLLMClient,
    DualEndpointUnavailableError,
    EndpointQuotaExhaustedError,
    MockRSkillLLM,
    RSkillLLMClient,
    resolve_endpoint_settings,
    summarize_prediction_endpoints,
)
from rskill.methods import (
    GENERAL_METHODS,
    ExpeLAgent,
    HTTPEmbedder,
    LocalSentenceTransformerEmbedder,
    ReasoningBankAgent,
    TfidfSVDEmbedder,
    TriggerSynonymTable,
    build_diffskill_agent,
    build_evolving_method,
    load_d0_cache_jsonl,
)
from rskill.metrics import (
    LLMRationaleJudge,
    case_level_correlation,
    compute_core_herbs,
    evaluate_predictions,
    paired_win_tie_loss,
)
from rskill.schema import CaseGold, CaseInput, GoldStore, MemoryState, Prediction
from rskill.stats import cluster_bootstrap_ci, cluster_paired_bootstrap, holm_bonferroni

REFERENCE_METHODS: tuple[str, ...] = (
    "global_freq",
    "knn_k5",
    "knn_k10",
    "zero_shot_llm",
    "zero_shot_profile",
    "case_rag_k5",
    "case_rag_k5_profile",
    "case_rag_k10",
    "oracle_syn_trt",
    "oracle_syn_trt_formula",
)

NON_ORACLE_LLM_METHODS: tuple[str, ...] = (
    "zero_shot_llm",
    "zero_shot_profile",
    "case_rag_k5",
    "case_rag_k5_profile",
    "case_rag_k10",
) + GENERAL_METHODS

# Strict budget-priority resume order (configured WorkBuddy-first endpoint routing)
STAGE7_BUDGETS: tuple[int, ...] = (10, 25, 50)
STAGE7_ARMS: tuple[str, ...] = (
    "casebook_10",
    "casebook_25",
    "casebook_50",
    "case_rag_k5_pool_10",
    "case_rag_k5_pool_25",
    "case_rag_k5_pool_50",
)

STAGE9_DOCTOR: str = "108635"
STAGE9_MAX_TRAIN: int = 100
STAGE9_ARMS: tuple[str, ...] = ("diffskill", "diffskill_programmatic")
STAGE9_REF_BASELINES: tuple[str, ...] = ("zero_shot_llm", "zero_shot_profile", "case_rag_k5", "expel", "knn_k10")

RESUME_PRIORITY_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("stage0_completed_refs_and_methods", ("star_rationale", "expel", "hypogenic", "htt")),
    ("stage1_ace_eval", ("ace",)),
    ("stage2_training_free_grpo", ("training_free_grpo",)),
    ("stage3_reasoning_bank", ("reasoning_bank",)),
    ("stage4_judge_non_dc", ()),
    ("stage5_dynamic_cheatsheet_fresh", ("dynamic_cheatsheet",)),
    (
        "stage6_b1_b2_ablations",
        ("expel_insights_only", "expel_retrieval_only", "reasoning_bank_items_plus_source"),
    ),
    ("stage7_low_budget_llm", STAGE7_ARMS),
    ("stage8_train_d0_drafts", ("zero_shot_d0_train",)),
    ("stage9_diffskill_smoke", STAGE9_ARMS),
)

STAGE6_B1_ARMS: tuple[str, ...] = ("expel_full", "expel_insights_only", "expel_retrieval_only")
STAGE6_B2_ARMS: tuple[str, ...] = ("reasoning_bank_items_only", "reasoning_bank_items_plus_source")

MOCK_16_HERBS = [
    "柴胡", "甘草", "黄芩", "紫苏梗", "蝉蜕", "辛夷", "白芷", "苍耳子",
    "防风", "半夏", "陈皮", "茯苓", "白术", "薏苡仁", "杏仁", "桔梗",
]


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
            "herbs": list(MOCK_16_HERBS),
        }
    if task == "ace_reflect":
        return {
            "error_analysis": "保留柴胡黄芩甘草核心药对。",
            "bullet_tags": [{"id": "B001", "tag": "helpful"}],
            "candidate_insights": [{"section": "核心用药与高频配伍", "content": f"鼻鼽咳嗽多用柴胡黄芩甘草({sample_id[-4:]})。"}],
        }
    if task == "ace_curate":
        return {"operations": [{"op": "ADD", "section": "核心用药与高频配伍", "content": f"核心配伍柴胡黄芩甘草与特定加减({sample_id[-5:]})"}]}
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
    if task.endswith("_propose"):
        user_txt = messages[-1]["content"] if messages else ""
        m_case = re.search(r"\[病例\s+([^\]]+)\]\s*\n病历原文\s*x：([^\n]+)", user_txt)
        src_cid = m_case.group(1).strip() if m_case else ""
        src_text = m_case.group(2).strip() if m_case else ""
        clause = ""
        for cand_kw in ("咳嗽", "鼻塞", "流涕", "咽痒", "咽痛", "打鼾", "鼻痒", "喷嚏", "舌红", "苔白", "脉浮"):
            if cand_kw in src_text:
                clause = cand_kw
                break
        if not clause:
            zh_tokens = re.findall(r"[\u4e00-\u9fff]{2,4}", src_text)
            clause = zh_tokens[0] if zh_tokens else "咳嗽"
        return {
            "proposals": [
                {
                    "action": "CREATE",
                    "target_skill_id": "",
                    "source_case_id": src_cid,
                    "trigger": {"logic": "all_of", "clauses": [clause]},
                    "rationale": {
                        "syndrome": ["风寒袭肺证"],
                        "treatment": ["疏风宣肺"],
                        "explanation": f"模拟提案：遇{clause}以辛夷替桔梗。",
                    },
                    "base_formula": ["小柴胡汤"],
                    "ops": [
                        {"op": "REPLACE", "from_herb": "桔梗", "to_herb": "辛夷", "reason": "疏风通窍"},
                    ],
                }
            ]
        }
    if task.endswith("_contrastive_refine"):
        user_txt = messages[-1]["content"] if messages else ""
        m_pos = re.search(r"-\s*正例\s+([^：]+)：病历=([^\|]+)", user_txt)
        src_cid = m_pos.group(1).strip() if m_pos else ""
        src_text = m_pos.group(2).strip() if m_pos else ""
        zh_tokens = re.findall(r"[\u4e00-\u9fff]{2,4}", src_text)
        clause = zh_tokens[0] if zh_tokens else "咳嗽"
        return {
            "source_case_id": src_cid,
            "trigger": {"logic": "all_of", "clauses": [clause]},
            "reason": "模拟对比细化",
        }
    if task.endswith("_apply"):
        return {
            "reasoning": "结合差分技能微调处方",
            "syndrome": ["风寒袭肺证"],
            "treatment": ["疏风宣肺"],
            "formula": ["小柴胡汤"],
            "herbs": list(MOCK_16_HERBS),
            "applied_ops": [
                {"skill_id": "DS001", "op": "REPLACE", "from_herb": "桔梗", "to_herb": "辛夷", "adopted": True}
            ],
        }
    return {
        "reasoning": "辨证施治",
        "syndrome": ["风寒袭肺证"],
        "treatment": ["疏风宣肺"],
        "formula": ["小柴胡汤"],
        "herbs": list(MOCK_16_HERBS),
    }


_PROGRESS_LOCK = threading.Lock()
_RUN_PROGRESS: dict[str, Any] = {
    "stage": "init",
    "doctor_id": "",
    "method": "",
    "step": 0,
    "updated_at": "",
}


def _set_progress(*, stage: str | None = None, doctor_id: str | None = None, method: str | None = None, step: int | None = None) -> None:
    with _PROGRESS_LOCK:
        if stage is not None:
            _RUN_PROGRESS["stage"] = str(stage)
        if doctor_id is not None:
            _RUN_PROGRESS["doctor_id"] = str(doctor_id)
        if method is not None:
            _RUN_PROGRESS["method"] = str(method)
        if step is not None:
            _RUN_PROGRESS["step"] = int(step)
        _RUN_PROGRESS["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()


def _snapshot_progress() -> dict[str, Any]:
    with _PROGRESS_LOCK:
        return dict(_RUN_PROGRESS)


def _write_paused_checkpoint(
    out_dir: Path,
    exc: EndpointQuotaExhaustedError | DualEndpointUnavailableError,
    *,
    args: argparse.Namespace,
    target_doctors: list[str],
    checkpoints: list[int],
) -> Path:
    """Persist exact pause state atomically without disturbing JSONL/snapshot/SQLite artifacts."""
    preds_summary: dict[str, dict[str, int]] = {}
    preds_root = out_dir / "preds"
    if preds_root.exists():
        for doc_dir in sorted(preds_root.iterdir()):
            if not doc_dir.is_dir():
                continue
            doc_counts: dict[str, int] = {}
            for jf in sorted(doc_dir.glob("*.jsonl")):
                doc_counts[jf.name] = sum(1 for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip())
            preds_summary[doc_dir.name] = doc_counts
    snaps_summary: dict[str, list[str]] = {}
    snaps_root = out_dir / "snapshots"
    if snaps_root.exists():
        for doc_dir in sorted(snaps_root.iterdir()):
            if not doc_dir.is_dir():
                continue
            snaps_summary[doc_dir.name] = sorted(
                str(p.relative_to(snaps_root)).replace("\\", "/") for p in doc_dir.rglob("step_*.json")
            )
    payload = {
        "status": "paused_endpoint_unavailable",
        "paused_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "endpoint": getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
        "failed_endpoint_id": exc.endpoint_id,
        "consecutive_429": exc.consecutive_429,
        "completed_cached_calls": exc.completed_cached_calls,
        "total_live_calls": exc.total_live_calls,
        "keys_tried": exc.keys_tried,
        "total_keys": exc.total_keys,
        "last_error": exc.last_error,
        "cursor": _snapshot_progress(),
        "target_doctors": list(target_doctors),
        "checkpoints": list(checkpoints),
        "persisted_preds_rows": preds_summary,
        "persisted_snapshots": snaps_summary,
        "endpoint_router": DualEndpointLLMClient.routing_snapshot(),
    }
    pause_path = out_dir / "paused_checkpoint.json"
    tmp = pause_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(pause_path)
    return pause_path


def _run_measured_stage(
    stage_name: str,
    stage_path: Path,
    *,
    args: argparse.Namespace,
    run_stage: Any,
) -> dict[str, Any]:
    """Run one resume-priority stage and append measured endpoint/cache telemetry."""
    previous_runs: list[dict[str, Any]] = []
    if stage_path.exists():
        try:
            previous = json.loads(stage_path.read_text(encoding="utf-8"))
            previous_runs = list(previous.get("endpoint_router_runs", []))
        except (OSError, json.JSONDecodeError, AttributeError):
            previous_runs = []

    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    t0 = time.monotonic()
    DualEndpointLLMClient.reset_routing_window()
    payload = run_stage()
    snapshot = DualEndpointLLMClient.routing_snapshot()
    run_meta = {
        "stage": stage_name,
        "started_at_utc": started_at,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "routing_mode": getattr(args, "routing_mode", "concurrent"),
        "scheduler": snapshot,
    }
    payload["routing_mode"] = run_meta["routing_mode"]
    payload["endpoint_router"] = snapshot
    payload["endpoint_router_runs"] = [*previous_runs, run_meta]
    tmp = stage_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(stage_path)
    return payload


def _make_llm(
    *,
    mock: bool,
    base_url: str,
    model: str,
    cache_path: Path,
    max_tokens: int,
    temperature: float,
    ledger: CostLedger,
    endpoint: str = ENDPOINT_MAGPIE_WORKBUDDY,
    extra_body: dict[str, Any] | None = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    env_file: str | Path | None = None,
    max_live_calls: int | None = None,
    routing_mode: str = "concurrent",
):
    ep = str(endpoint or ENDPOINT_MAGPIE_WORKBUDDY).strip()
    if mock:
        return MockRSkillLLM(
            handler=_mock_handler,
            ledger=ledger,
            max_live_calls=max_live_calls,
            endpoint_id=f"mock:{ep}",
        )
    if ep == ENDPOINT_OPENCODE_GO:
        return RSkillLLMClient.from_endpoint(
            ENDPOINT_OPENCODE_GO,
            cache_path=cache_path,
            env_file=env_file,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=180,
            max_retries=8,
            rate_limit_cooldown=12.0,
            consecutive_429_threshold=6,
            max_live_calls=max_live_calls,
            extra_body=extra_body,
            ledger=ledger,
        )
    if ep == ENDPOINT_AUTO_DUAL:
        wb_cli = RSkillLLMClient.from_endpoint(
            ENDPOINT_MAGPIE_WORKBUDDY,
            base_url=base_url,
            model=model,
            cache_path=cache_path,
            env_file=env_file,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=180,
            max_retries=8,
            rate_limit_cooldown=12.0,
            consecutive_429_threshold=6,
            max_live_calls=max_live_calls,
            extra_body=extra_body,
            ledger=ledger,
        )
        go_cli = RSkillLLMClient.from_endpoint(
            ENDPOINT_OPENCODE_GO,
            cache_path=cache_path,
            env_file=env_file,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=180,
            max_retries=8,
            rate_limit_cooldown=12.0,
            consecutive_429_threshold=6,
            max_live_calls=max_live_calls,
            extra_body=extra_body,
            ledger=ledger,
        )
        return DualEndpointLLMClient(
            [wb_cli, go_cli], ledger=ledger, routing_mode=routing_mode
        )
    return RSkillLLMClient(
        endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        env_file=env_file,
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=180,
        max_retries=8,
        rate_limit_cooldown=12.0,
        consecutive_429_threshold=6,
        max_live_calls=max_live_calls,
        extra_body=extra_body,
        ledger=ledger,
    )


def _ledger_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    ta = after["totals"]
    tb = before["totals"]
    calls = int(ta["calls"] - tb["calls"])
    trunc = int(ta.get("truncated_calls", 0) - tb.get("truncated_calls", 0))
    fr_after = dict(ta.get("finish_reasons") or {})
    fr_before = dict(tb.get("finish_reasons") or {})
    fr_delta: dict[str, int] = {}
    for k in set(fr_after) | set(fr_before):
        v = int(fr_after.get(k, 0)) - int(fr_before.get(k, 0))
        if v > 0:
            fr_delta[k] = v
    ep_after = dict(ta.get("endpoints") or {})
    ep_before = dict(tb.get("endpoints") or {})
    ep_delta: dict[str, int] = {}
    for k in set(ep_after) | set(ep_before):
        v = int(ep_after.get(k, 0)) - int(ep_before.get(k, 0))
        if v > 0:
            ep_delta[k] = v
    return {
        "calls": calls,
        "live_calls": int(ta["live_calls"] - tb["live_calls"]),
        "cache_hits": int(ta["cache_hits"] - tb["cache_hits"]),
        "retries": int(ta["retries"] - tb["retries"]),
        "errors": int(ta["errors"] - tb["errors"]),
        "truncated_calls": trunc,
        "truncation_rate": round(trunc / float(calls), 6) if calls > 0 else 0.0,
        "finish_reasons": fr_delta,
        "endpoints": ep_delta,
        "prompt_tokens": int(ta["prompt_tokens"] - tb["prompt_tokens"]),
        "completion_tokens": int(ta["completion_tokens"] - tb["completion_tokens"]),
        "reasoning_tokens": int(ta.get("reasoning_tokens", 0) - tb.get("reasoning_tokens", 0)),
        "total_tokens": int(ta["total_tokens"] - tb["total_tokens"]),
        "api_elapsed_seconds": round(float(ta["elapsed_seconds"] - tb["elapsed_seconds"]), 3),
    }


def _merge_costs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    calls = int(a.get("calls", 0)) + int(b.get("calls", 0))
    trunc = int(a.get("truncated_calls", 0)) + int(b.get("truncated_calls", 0))
    fr: dict[str, int] = dict(a.get("finish_reasons") or {})
    for k, v in (b.get("finish_reasons") or {}).items():
        fr[k] = int(fr.get(k, 0)) + int(v)
    ep: dict[str, int] = dict(a.get("endpoints") or {})
    for k, v in (b.get("endpoints") or {}).items():
        ep[k] = int(ep.get(k, 0)) + int(v)
    return {
        "calls": calls,
        "live_calls": int(a.get("live_calls", 0)) + int(b.get("live_calls", 0)),
        "cache_hits": int(a.get("cache_hits", 0)) + int(b.get("cache_hits", 0)),
        "retries": int(a.get("retries", 0)) + int(b.get("retries", 0)),
        "errors": int(a.get("errors", 0)) + int(b.get("errors", 0)),
        "truncated_calls": trunc,
        "truncation_rate": round(trunc / float(calls), 6) if calls > 0 else 0.0,
        "finish_reasons": fr,
        "endpoints": ep,
        "prompt_tokens": int(a.get("prompt_tokens", 0)) + int(b.get("prompt_tokens", 0)),
        "completion_tokens": int(a.get("completion_tokens", 0)) + int(b.get("completion_tokens", 0)),
        "reasoning_tokens": int(a.get("reasoning_tokens", 0)) + int(b.get("reasoning_tokens", 0)),
        "total_tokens": int(a.get("total_tokens", 0)) + int(b.get("total_tokens", 0)),
        "api_elapsed_seconds": round(
            float(a.get("api_elapsed_seconds", 0.0)) + float(b.get("api_elapsed_seconds", 0.0)), 3
        ),
    }


class _OfflineLegacyReplayWrapper:
    """Read-only legacy WorkBuddy cache replayer for already-persisted training steps on resume.

    Strict invariants:
      - NEVER issues live HTTP calls to WorkBuddy (`wb_replay` has `max_live_calls=0`).
      - ONLY used during `update=True` replay of cases already present in `train_preds/*.jsonl`.
      - Falls through to `live_llm` (e.g. `opencode_go`) ONLY when a partial crash left an
        unfinished post-prediction `update()` call uncached.
    """

    def __init__(self, wb_replay: RSkillLLMClient, live_llm: Any, ledger: CostLedger) -> None:
        self._wb = wb_replay
        self._live = live_llm
        self._ledger = ledger
        self.endpoint_id = getattr(live_llm, "endpoint_id", "")
        self.model = getattr(live_llm, "model", "")
        self.replayed_hits = 0

    def chat_json(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        sid = kwargs.get("sample_id") if kwargs.get("sample_id") is not None else kwargs.get("sample_key")
        cached_res, _ = self._wb.lookup_cache(messages, sample_id=sid)
        if cached_res is not None:
            self.replayed_hits += 1
            self._ledger.record(
                str(kwargs.get("task", "replay")),
                cached=True,
                ok=cached_res.ok,
                retries=0,
                usage=cached_res.usage,
                elapsed=0.0,
                finish_reason=cached_res.finish_reason,
                endpoint_id=cached_res.endpoint_id or ENDPOINT_MAGPIE_WORKBUDDY,
            )
            return cached_res
        return self._live.chat_json(messages, **kwargs)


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
    dc_curator_mode: str = "magpie_long",
    dc_curator_max_tokens: int = 4096,
    shared_opencode_client: Any = None,
    endpoint: str = ENDPOINT_MAGPIE_WORKBUDDY,
    env_file: str | Path | None = None,
    grpo_rollout_workers: int = 4,
    routing_mode: str = "concurrent",
) -> dict[int, dict[str, Any]]:
    """Run one evolving method sequentially along train_stream, freezing & evaluating each checkpoint."""
    ckpt_set = sorted(set(checkpoints))
    cache_path = out_dir / "caches" / f"{doctor_id}_{method_name}.sqlite"
    ledger = CostLedger()
    main_extra_body = {"reasoning_effort": "none"} if not mock else None
    llm = _make_llm(
        mock=mock,
        base_url=base_url,
        model=model,
        cache_path=cache_path,
        max_tokens=max_tokens,
        temperature=0.0,
        ledger=ledger,
        endpoint=endpoint,
        env_file=env_file,
        routing_mode=routing_mode,
        extra_body=main_extra_body,
    )

    curator_llm = None
    curator_ledger: CostLedger | None = None
    curator_provider = endpoint
    own_curator_llm = False
    extra_kwargs: dict[str, Any] = {}
    if method_name == "training_free_grpo":
        extra_kwargs["rollout_workers"] = 1 if mock else max(1, int(grpo_rollout_workers))
        extra_kwargs["update_batch_size"] = 5
    elif method_name == "ace":
        extra_kwargs["max_bullets"] = None  # Uncapped natural Playbook growth
    elif method_name == "dynamic_cheatsheet":
        extra_kwargs["max_cheatsheet_chars"] = None  # Explicit prompt length cap + hard finish_reason=length guard
        extra_kwargs["curator_max_tokens"] = dc_curator_max_tokens
        curator_ledger = CostLedger()
        curator_llm = _make_llm(
            mock=mock,
            base_url=base_url,
            model=model,
            cache_path=out_dir / "caches" / f"{doctor_id}_dynamic_cheatsheet_curator.sqlite",
            max_tokens=dc_curator_max_tokens,
            temperature=0.0,
            ledger=curator_ledger,
            endpoint=endpoint,
            env_file=env_file,
            routing_mode=routing_mode,
            extra_body={"reasoning_effort": "none"} if not mock else None,
        )
        own_curator_llm = True
        curator_provider = f"{endpoint}_long"
        extra_kwargs["curator_llm"] = curator_llm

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

    snap_dir = out_dir / "snapshots" / doctor_id / method_name
    meta_dir = out_dir / "meta" / doctor_id
    meta_dir.mkdir(parents=True, exist_ok=True)

    train_stats_by_ckpt: dict[int, dict[str, Any]] = {}

    # Find highest already-completed checkpoint for clean crash-resume
    done_ckpts = [k for k in ckpt_set if (snap_dir / f"step_{k}.json").exists()]
    if len(done_ckpts) == len(ckpt_set):
        print(f"  [{doctor_id}][{method_name}] Reusing existing snapshots for steps {ckpt_set}", flush=True)
        for k in ckpt_set:
            mp = meta_dir / f"{method_name}_step{k}_train_meta.json"
            if mp.exists():
                train_stats_by_ckpt[k] = json.loads(mp.read_text(encoding="utf-8"))
            else:
                train_stats_by_ckpt[k] = {"train_wall_sec": 0.0, "train_cost": {}}
    else:
        step_prev = 0
        cum_wall_prev = 0.0
        cum_main_cost_prev: dict[str, Any] = _ledger_delta(CostLedger().summary(), CostLedger().summary())
        cum_cur_cost_prev: dict[str, Any] = _ledger_delta(CostLedger().summary(), CostLedger().summary())

        # Resume from latest contiguous saved checkpoint if present
        for k in ckpt_set:
            if (snap_dir / f"step_{k}.json").exists():
                step_prev = k
                mp = meta_dir / f"{method_name}_step{k}_train_meta.json"
                if mp.exists():
                    tm = json.loads(mp.read_text(encoding="utf-8"))
                    train_stats_by_ckpt[k] = tm
                    cum_wall_prev = float(tm.get("train_wall_sec", 0.0))
                    cum_main_cost_prev = dict(tm.get("main_train_cost") or tm.get("train_cost") or cum_main_cost_prev)
                    cum_cur_cost_prev = dict(tm.get("curator_train_cost") or cum_cur_cost_prev)
                else:
                    train_stats_by_ckpt[k] = {"train_wall_sec": 0.0, "train_cost": {}}
            else:
                break

        if step_prev > 0:
            agent.load_snapshot_file(snap_dir / f"step_{step_prev}.json")
            for c in train_stream[:step_prev]:
                mem.add(c, golds[c.case_id], include_rationale=False)
            print(f"  [{doctor_id}][{method_name}] Resuming training from step={step_prev} -> {ckpt_set[-1]}", flush=True)
        else:
            # Starting fresh from step 0; keep train_pred_path if mid-first-checkpoint crash occurred
            pass

        t_train_start = time.monotonic()
        led_start = ledger.summary()
        cur_led_start = curator_ledger.summary() if curator_ledger is not None else None

        existing_train_ids: set[str] = set()
        if train_pred_path.exists():
            for ln in train_pred_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    existing_train_ids.add(str(json.loads(ln)["case_id"]))

        wb_replay_client: RSkillLLMClient | None = None
        if not mock and endpoint != ENDPOINT_MAGPIE_WORKBUDDY and existing_train_ids and cache_path.exists():
            wb_replay_client = RSkillLLMClient(
                endpoint_id=ENDPOINT_MAGPIE_WORKBUDDY,
                base_url=base_url,
                model=model,
                cache_path=cache_path,
                max_live_calls=0,
                ledger=ledger,
            )

        for k in ckpt_set:
            if k <= step_prev:
                continue
            chunk = train_stream[step_prev:k]
            agent.set_eval_mode(False)
            # Split chunk into already-persisted replay prefix vs fresh steps so replay hits
            # offline legacy WorkBuddy cache (0 live WorkBuddy calls, 0 wasted Go calls)
            replay_end = 0
            while replay_end < len(chunk) and chunk[replay_end].case_id in existing_train_ids:
                replay_end += 1
            if replay_end > 0:
                replay_sub = chunk[:replay_end]
                _set_progress(doctor_id=doctor_id, method=f"{method_name}:replay", step=step_prev)
                orig_llm = agent.llm
                replay_wrap = (
                    _OfflineLegacyReplayWrapper(wb_replay_client, orig_llm, ledger)
                    if wb_replay_client is not None
                    else None
                )
                if replay_wrap is not None:
                    agent.llm = replay_wrap
                try:
                    engine.run(
                        replay_sub,
                        gold_store_train,
                        agent,
                        mem,
                        train_pred_path,
                        update=True,
                        workers=1,
                        resume=True,
                    )
                finally:
                    agent.llm = orig_llm
                hits = replay_wrap.replayed_hits if replay_wrap is not None else 0
                print(
                    f"    [{doctor_id}][{method_name}] Replayed {replay_end} persisted steps "
                    f"({step_prev}->{step_prev + replay_end}) | offline_wb_cache_hits={hits} | "
                    f"mem_entries={agent.memory_entry_count()}",
                    flush=True,
                )

            fresh_chunk = chunk[replay_end:]
            # Progress slices of 25 cases for live progress monitoring while preserving strict sequentiality
            slice_sz = 25
            for pos in range(0, len(fresh_chunk), slice_sz):
                sub = fresh_chunk[pos : pos + slice_sz]
                _set_progress(doctor_id=doctor_id, method=method_name, step=step_prev + replay_end + pos)
                engine.run(
                    sub,
                    gold_store_train,
                    agent,
                    mem,
                    train_pred_path,
                    update=True,
                    workers=1,
                    resume=True,
                )
                cur_step = step_prev + replay_end + pos + len(sub)
                _set_progress(doctor_id=doctor_id, method=method_name, step=cur_step)
                if cur_step < k:
                    el = round(cum_wall_prev + (time.monotonic() - t_train_start), 1)
                    print(
                        f"    [{doctor_id}][{method_name}] progress {cur_step}/{ckpt_set[-1]} "
                        f"(elapsed={el:.1f}s, mem_entries={agent.memory_entry_count()})",
                        flush=True,
                    )

            snap_path = snap_dir / f"step_{k}.json"
            snap = agent.save_snapshot(snap_path, step=k)
            main_delta = _merge_costs(cum_main_cost_prev, _ledger_delta(ledger.summary(), led_start))
            if curator_ledger is not None and cur_led_start is not None:
                cur_delta = _merge_costs(cum_cur_cost_prev, _ledger_delta(curator_ledger.summary(), cur_led_start))
                total_cost = _merge_costs(main_delta, cur_delta)
            else:
                cur_delta = _ledger_delta(CostLedger().summary(), CostLedger().summary())
                total_cost = main_delta

            t_elapsed = round(cum_wall_prev + (time.monotonic() - t_train_start), 2)
            t_meta = {
                "step": k,
                "train_wall_sec": t_elapsed,
                "train_cost": total_cost,
                "main_train_cost": main_delta,
                "curator_train_cost": cur_delta,
                "curator_provider": curator_provider if method_name == "dynamic_cheatsheet" else "magpie",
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
                f"calls={total_cost['calls']} trunc={total_cost['truncated_calls']} tok={total_cost['total_tokens']} | "
                f"mem_entries={snap['entry_count']} mem_tok={snap['est_tokens']}",
                flush=True,
            )

        if wb_replay_client is not None:
            wb_replay_client.close()

    # Evaluate each frozen checkpoint on the fixed val_cases
    results_by_ckpt: dict[int, dict[str, Any]] = {}
    for k in ckpt_set:
        snap_path = snap_dir / f"step_{k}.json"
        snap = agent.load_snapshot_file(snap_path)
        agent.set_eval_mode(True)

        eval_mem = MemoryState()
        for c in train_stream[:k]:
            eval_mem.add(c, golds[c.case_id], include_rationale=False)
        eval_mem.assert_disjoint_from(val_cases)

        pred_file = out_dir / "preds" / doctor_id / f"{method_name}_step{k}_val.jsonl"
        already_done = pred_file.exists() and len(_load_preds_map(pred_file)) >= len(val_cases)
        if not already_done:
            if hasattr(agent, "_ensure_embeddings"):
                agent._ensure_embeddings()
            if hasattr(agent, "_retriever"):
                agent._retriever._ensure()
            if hasattr(agent, "_success_ret"):
                agent._success_ret._ensure()
                agent._all_ret._ensure()

        ev_led_before = ledger.summary()
        t_ev0 = time.monotonic()
        _set_progress(doctor_id=doctor_id, method=f"{method_name}:eval", step=k)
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
        if ev_cost["calls"] == 0 and ev_meta_path.exists():
            saved_ev = json.loads(ev_meta_path.read_text(encoding="utf-8"))
            ev_cost = saved_ev.get("eval_cost", ev_cost)
            ev_wall = saved_ev.get("eval_wall_sec", ev_wall)
        else:
            ev_meta_path.write_text(
                json.dumps({"eval_wall_sec": ev_wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        # Supplement eval truncation count directly from persisted Prediction.meta (survives resume)
        eval_trunc_preds = sum(
            1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length"
        )
        results_by_ckpt[k] = {
            "preds": preds,
            "train_meta": train_stats_by_ckpt[k],
            "eval_wall_sec": ev_wall,
            "eval_cost": ev_cost,
            "eval_truncated_preds": eval_trunc_preds,
            "endpoint_counts": summarize_prediction_endpoints(preds),
            "snapshot_path": str(snap_path.relative_to(ROOT)).replace("\\", "/"),
            "snapshot_summary": {
                "entry_count": snap["entry_count"],
                "char_count": snap["char_count"],
                "est_tokens": snap["est_tokens"],
            },
        }
        print(
            f"  [{doctor_id}][{method_name}] Eval step={k} done in {ev_wall:.1f}s | "
            f"eval_calls={ev_cost['calls']} trunc={eval_trunc_preds} tok={ev_cost['total_tokens']}",
            flush=True,
        )

    if hasattr(llm, "close"):
        llm.close()
    if own_curator_llm and curator_llm is not None and hasattr(curator_llm, "close"):
        curator_llm.close()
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
    endpoint: str = ENDPOINT_MAGPIE_WORKBUDDY,
    env_file: str | Path | None = None,
    routing_mode: str = "concurrent",
) -> dict[str, dict[int, dict[str, Any]]]:
    """Run all 10 reference baselines at each checkpoint."""
    ckpt_set = sorted(set(checkpoints))
    engine = OnlineEngine(fsync=True)
    meta_dir = out_dir / "meta" / doctor_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    extra_body = {"reasoning_effort": "none"} if not mock else None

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
        _set_progress(doctor_id=doctor_id, method=arm_name, step=0)
        ledger = CostLedger()
        llm = _make_llm(
            mock=mock,
            base_url=base_url,
            model=model,
            cache_path=out_dir / "caches" / f"{doctor_id}_{arm_name}.sqlite",
            max_tokens=max_tokens,
            temperature=0.0,
            ledger=ledger,
            endpoint=endpoint,
            env_file=env_file,
            routing_mode=routing_mode,
            extra_body=extra_body,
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
        eval_trunc_preds = sum(
            1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length"
        )
        ep_counts = summarize_prediction_endpoints(preds)
        for k in ckpt_set:
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": 0, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": ev_cost,
                "eval_truncated_preds": eval_trunc_preds,
                "endpoint_counts": ep_counts,
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": 0, "char_count": 0, "est_tokens": 0},
            }
        print(f"  [{doctor_id}][{arm_name}] Done in {wall:.1f}s | calls={ev_cost['calls']} trunc={eval_trunc_preds} tok={ev_cost['total_tokens']}", flush=True)

    # Checkpoint-dependent reference baselines:
    #   non-LLM: global_freq, knn_k5, knn_k10 (top_k=20)
    #   LLM: zero_shot_profile, case_rag_k5, case_rag_k5_profile, case_rag_k10
    for k in ckpt_set:
        mem = MemoryState()
        for c in train_stream[:k]:
            mem.add(c, golds[c.case_id], include_rationale=False)
        mem.assert_disjoint_from(val_cases)

        for arm_name, agent in [
            ("global_freq", GlobalFrequentBaseline(top_k=20)),
            ("knn_k5", KNNVotingBaseline(k=5, top_k=20, weighted=True)),
            ("knn_k10", KNNVotingBaseline(k=10, top_k=20, weighted=True)),
        ]:
            t0 = time.monotonic()
            pred_file = out_dir / "preds" / doctor_id / f"{arm_name}_step{k}_val.jsonl"
            preds, _ = engine.run(val_cases, GoldStore(golds), agent, mem, pred_file, update=False, workers=1, resume=True)
            wall = round(time.monotonic() - t0, 3)
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": k, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": _ledger_delta(CostLedger().summary(), CostLedger().summary()),
                "eval_truncated_preds": 0,
                "endpoint_counts": summarize_prediction_endpoints(preds),
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": k, "char_count": 0, "est_tokens": 0},
            }

        # Checkpoint-dependent LLM reference baselines
        ckpt_llm_specs = [
            ("zero_shot_profile", lambda llm_c: ZeroShotLLMBaseline(llm_c, normalizer=norm, include_doctor_profile=True, profile_top_n=30, task_name="zero_shot_profile", temperature=0.0)),
            ("case_rag_k5", lambda llm_c: CaseRAGBaseline(llm_c, k=5, normalizer=norm, include_doctor_profile=False, task_name="case_rag_k5", temperature=0.0)),
            ("case_rag_k5_profile", lambda llm_c: CaseRAGBaseline(llm_c, k=5, normalizer=norm, include_doctor_profile=True, profile_top_n=30, task_name="case_rag_k5_profile", temperature=0.0)),
            ("case_rag_k10", lambda llm_c: CaseRAGBaseline(llm_c, k=10, normalizer=norm, include_doctor_profile=False, task_name="case_rag_k10", temperature=0.0)),
        ]
        for arm_name, builder in ckpt_llm_specs:
            _set_progress(doctor_id=doctor_id, method=arm_name, step=k)
            ledger = CostLedger()
            llm = _make_llm(
                mock=mock,
                base_url=base_url,
                model=model,
                cache_path=out_dir / "caches" / f"{doctor_id}_{arm_name}.sqlite",
                max_tokens=max_tokens,
                temperature=0.0,
                ledger=ledger,
                endpoint=endpoint,
                env_file=env_file,
                routing_mode=routing_mode,
                extra_body=extra_body,
            )
            agent = builder(llm)
            if hasattr(agent, "_index"):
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
            eval_trunc_preds = sum(
                1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length"
            )
            out[arm_name][k] = {
                "preds": preds,
                "train_meta": {"step": k, "train_wall_sec": 0.0, "train_cost": {}, "memory_entry_count": k, "memory_char_count": 0, "memory_est_tokens": 0},
                "eval_wall_sec": wall,
                "eval_cost": ev_cost,
                "eval_truncated_preds": eval_trunc_preds,
                "endpoint_counts": summarize_prediction_endpoints(preds),
                "snapshot_path": "",
                "snapshot_summary": {"entry_count": k, "char_count": 0, "est_tokens": 0},
            }
            print(f"  [{doctor_id}][{arm_name}@step{k}] Done in {wall:.1f}s | calls={ev_cost['calls']} trunc={eval_trunc_preds} tok={ev_cost['total_tokens']}", flush=True)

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
    endpoint: str = ENDPOINT_MAGPIE_WORKBUDDY,
    env_file: str | Path | None = None,
    routing_mode: str = "concurrent",
) -> dict[str, Any]:
    """Run LLMRationaleJudge (syndrome & treatment) with 1-retry JSON repair and disk persistence."""
    file_tag = f"{arm_name}_invariant.json" if arm_name == "zero_shot_llm" else f"{arm_name}_step{step_k}.json"
    judge_file = out_dir / "judge" / doctor_id / file_tag
    judge_file.parent.mkdir(parents=True, exist_ok=True)
    group_by_cid = {c.case_id: c.text_key for c in val_cases}

    if judge_file.exists():
        saved = json.loads(judge_file.read_text(encoding="utf-8"))
        if len(saved.get("per_case", {})) == len(val_cases):
            return saved

    _set_progress(doctor_id=doctor_id, method=f"judge:{arm_name}", step=step_k)
    ledger = CostLedger()
    llm = _make_llm(
        mock=mock,
        base_url=base_url,
        model=model,
        cache_path=out_dir / "caches" / f"{doctor_id}_judge_{arm_name}.sqlite",
        max_tokens=384,
        temperature=0.0,
        ledger=ledger,
        endpoint=endpoint,
        env_file=env_file,
        routing_mode=routing_mode,
        extra_body={"reasoning_effort": "none"} if not mock else None,
    )
    judge = LLMRationaleJudge(llm, task_prefix=f"judge_{arm_name}")
    t0 = time.monotonic()

    sid_prefix = f"{arm_name}:inv" if arm_name == "zero_shot_llm" else f"{arm_name}:s{step_k}"

    def _one(c: CaseInput) -> tuple[str, dict[str, Any], dict[str, Any]]:
        p = preds[c.case_id]
        g = golds[c.case_id]
        rs = judge.judge(f"{sid_prefix}:{c.case_id}", "syndrome", p.syndrome, g.syndrome)
        rt = judge.judge(f"{sid_prefix}:{c.case_id}", "treatment", p.treatment, g.treatment)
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


def _run_single_doctor(
    doc_id: str,
    *,
    manifest: dict[str, Any],
    train_by_id: dict[str, CaseInput],
    val_by_id: dict[str, CaseInput],
    canon_train: list[CaseInput],
    gc_golds: dict[str, CaseGold],
    checkpoints: list[int],
    evolving_list: list[str],
    out_dir: Path,
    norm: HerbNormalizer,
    shared_embedder: Any,
    shared_opencode_client: Any,
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any], dict[int, dict[str, dict[str, float]]], dict[int, dict[str, dict[str, float]]]]:
    """Run all 18 methods, metrics, judge, and statistical tests for one doctor."""
    t_doc0 = time.monotonic()
    d_info = manifest["doctors"][doc_id]
    train_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][: max(checkpoints)]]
    val_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
    doc_train_full = [c for c in canon_train if c.doctor_id == doc_id]
    doc_vocab = {h for c in doc_train_full for h in gc_golds[c.case_id].herbs}
    global_vocab_size = len({h for c in canon_train for h in gc_golds[c.case_id].herbs})

    # Compute fixed doctor resident core herbs on FULL canonical train (primary) & verify consistency with train[:500]
    full_herb_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
    stream500_herb_lists = [gc_golds[c.case_id].herbs for c in train_stream]
    core_by_thr: dict[str, set[str]] = {}
    core_info: dict[str, Any] = {
        "n_doc_train_full": len(doc_train_full),
        "n_doc_train_stream": len(train_stream),
        "thresholds": {},
    }
    for thr in (0.30, 0.40, 0.50):
        tk = f"{thr:.2f}"
        c_full, prev_full = compute_core_herbs(full_herb_lists, threshold=thr)
        c_500, prev_500 = compute_core_herbs(stream500_herb_lists, threshold=thr)
        core_by_thr[tk] = c_full
        jacc_500 = len(c_full & c_500) / float(max(1, len(c_full | c_500)))
        core_info["thresholds"][tk] = {
            "count_full": len(c_full),
            "herbs_full": sorted(c_full, key=lambda h: (-prev_full[h], h)),
            "prevalence_full": {h: round(prev_full[h], 4) for h in sorted(c_full, key=lambda h: (-prev_full[h], h))},
            "count_stream": len(c_500),
            "herbs_stream": sorted(c_500, key=lambda h: (-prev_500[h], h)),
            "jaccard_full_vs_stream": round(jacc_500, 4),
            "only_in_full": sorted(c_full - c_500),
            "only_in_stream": sorted(c_500 - c_full),
        }

    print(
        f"\n=== Doctor {doc_id} | train_stream={len(train_stream)} | val={len(val_cases)} | "
        f"doc_vocab={len(doc_vocab)} | core@40%={len(core_by_thr['0.40'])} herbs ===",
        flush=True,
    )

    # 1. Reference baselines (10 methods)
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
        eval_workers=max(args.eval_workers, 6) if not args.mock else 1,
        endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
        env_file=getattr(args, "env_file", None),
    )
    ref_wall = round(time.monotonic() - t_ref0, 2)
    print(f"  [{doc_id}] All {len(REFERENCE_METHODS)} reference baselines finished in {ref_wall:.1f}s", flush=True)

    # 2. Evolving methods (8 methods)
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
                    dc_curator_mode=args.dc_curator_mode,
                    dc_curator_max_tokens=args.dc_curator_max_tokens,
                    shared_opencode_client=shared_opencode_client,
                    endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                    env_file=getattr(args, "env_file", None),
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
                dc_curator_mode=args.dc_curator_mode,
                dc_curator_max_tokens=args.dc_curator_max_tokens,
                shared_opencode_client=shared_opencode_client,
                endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                env_file=getattr(args, "env_file", None),
            )
    evo_wall = round(time.monotonic() - t_evo0, 2)
    print(f"  [{doc_id}] All {len(evolving_list)} evolving methods finished in {evo_wall:.1f}s (parallel={mw})", flush=True)

    all_methods_order = list(REFERENCE_METHODS) + list(evolving_list)
    combined: dict[str, dict[int, dict[str, Any]]] = {}
    combined.update(ref_out)
    combined.update(evo_out)

    # 3. Evaluate metrics, LLMRationaleJudge, paired contrasts, win/tie/loss, and case-level correlations
    doc_ckpts_report: dict[str, Any] = {}
    group_by_cid = {c.case_id: c.text_key for c in val_cases}
    # For pooled cross-doctor correlations
    pooled_f1_15: dict[int, dict[str, dict[str, float]]] = {k: {} for k in checkpoints}
    pooled_syn_sc: dict[int, dict[str, dict[str, float]]] = {k: {} for k in checkpoints}
    cached_zs_judge: dict[str, Any] | None = None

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
                core_herbs=core_by_thr["0.40"],
                core_herbs_by_threshold=core_by_thr,
                n_boot=5000,
                seed=42,
            )
            eval_by_method[m] = ev
            pooled_f1_15[k][m] = {f"{doc_id}:{cid}": ev["per_case"][cid]["f1@15"] for cid in group_by_cid}

        if not args.no_llm_judge:
            t_j0 = time.monotonic()
            judge_targets = [m for m in NON_ORACLE_LLM_METHODS if m in combined]
            print(f"  [{doc_id}][step={k}] Running LLMRationaleJudge on {len(judge_targets)} methods...", flush=True)
            for m in judge_targets:
                if m == "zero_shot_llm" and cached_zs_judge is not None:
                    j_res = cached_zs_judge
                else:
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
                        endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                        env_file=getattr(args, "env_file", None),
                        routing_mode=getattr(args, "routing_mode", "concurrent"),
                    )
                    if m == "zero_shot_llm":
                        cached_zs_judge = j_res
                judge_by_method[m] = j_res
                pooled_syn_sc[k][m] = {
                    f"{doc_id}:{cid}": float(j_res["per_case"][cid]["syndrome"]["score"]) for cid in group_by_cid
                }
                print(
                    f"    Judge[{doc_id}][s{k}][{m}] SynEquiv={j_res['syndrome_equiv_rate']['mean']*100:.1f}% "
                    f"(sc={j_res['syndrome_score']['mean']*100:.1f}%) | "
                    f"TrtEquiv={j_res['treatment_equiv_rate']['mean']*100:.1f}% "
                    f"(sc={j_res['treatment_score']['mean']*100:.1f}%) | "
                    f"ok=({j_res['ok_rate_syndrome']*100:.0f}%,{j_res['ok_rate_treatment']*100:.0f}%)",
                    flush=True,
                )
            judge_wall = round(time.monotonic() - t_j0, 2)
            print(f"  [{doc_id}][step={k}] Judge done in {judge_wall:.1f}s", flush=True)
        else:
            judge_wall = 0.0

        # Per-case ΔF1@15 + Win/Tie/Loss vs same-checkpoint global_freq for ALL 18 methods
        gf_f1_15 = {cid: eval_by_method["global_freq"]["per_case"][cid]["f1@15"] for cid in group_by_cid}
        vs_global_freq: dict[str, Any] = {}
        for m in all_methods_order:
            m_f1_15 = {cid: eval_by_method[m]["per_case"][cid]["f1@15"] for cid in group_by_cid}
            vs_global_freq[m] = paired_win_tie_loss(m_f1_15, gf_f1_15, group_by_cid, n_boot=5000, seed=42)

        # Case-level correlation: prescription F1@15 vs LLMRationaleJudge syndrome score
        f1_vs_syn_corr: dict[str, Any] = {}
        for m, j_res in judge_by_method.items():
            x = {cid: eval_by_method[m]["per_case"][cid]["f1@15"] for cid in group_by_cid}
            y = {cid: float(j_res["per_case"][cid]["syndrome"]["score"]) for cid in group_by_cid}
            f1_vs_syn_corr[m] = case_level_correlation(x, y)

        # Triple-baseline Holm-Bonferroni contrasts:
        # Compare all non-reference-self methods (all 8 evolving + key baselines) vs zero_shot_llm, case_rag_k5, zero_shot_profile
        contrasts: dict[str, dict[str, Any]] = {}
        for ref_arm in ("zero_shot_llm", "case_rag_k5", "zero_shot_profile"):
            contrasts[f"evolving_vs_{ref_arm}"] = {}
            for metric in ("p@5", "f1@5", "f1@15", "noncore_f1@15", "ndcg@5"):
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

            # Also all 18 methods vs ref_arm (Holm-Bonferroni across all non-self methods)
            contrasts[f"all_vs_{ref_arm}"] = {}
            targets_all = [m for m in all_methods_order if m != ref_arm]
            for metric in ("p@5", "f1@15", "noncore_f1@15"):
                raw_c = {}
                pvals = {}
                for m in targets_all:
                    la = {cid: eval_by_method[m]["per_case"][cid][metric] for cid in group_by_cid}
                    rb = {cid: eval_by_method[ref_arm]["per_case"][cid][metric] for cid in group_by_cid}
                    res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
                    raw_c[m] = res
                    pvals[m] = res["p_value"]
                for m, apv in holm_bonferroni(pvals).items():
                    raw_c[m]["p_holm"] = apv
                contrasts[f"all_vs_{ref_arm}"][metric] = raw_c

            if judge_by_method and ref_arm in judge_by_method:
                targets_j = [m for m in judge_by_method if m != ref_arm]
                raw_c = {}
                pvals = {}
                for m in targets_j:
                    la = {cid: float(judge_by_method[m]["per_case"][cid]["syndrome"]["score"]) for cid in group_by_cid}
                    rb = {cid: float(judge_by_method[ref_arm]["per_case"][cid]["syndrome"]["score"]) for cid in group_by_cid}
                    res = cluster_paired_bootstrap(la, rb, group_by_cid, n_boot=5000, seed=42)
                    raw_c[m] = res
                    pvals[m] = res["p_value"]
                for m, apv in holm_bonferroni(pvals).items():
                    raw_c[m]["p_holm"] = apv
                contrasts[f"all_vs_{ref_arm}"]["judge_syndrome_score"] = raw_c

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
                "vs_global_freq_f1@15": vs_global_freq[m],
                "corr_f1@15_vs_syn_score": f1_vs_syn_corr.get(m),
                "judge": j_clean,
                "train_meta": rec["train_meta"],
                "eval_wall_sec": rec["eval_wall_sec"],
                "eval_cost": rec["eval_cost"],
                "eval_truncated_preds": rec.get("eval_truncated_preds", 0),
                "endpoint_counts": rec.get("endpoint_counts") or summarize_prediction_endpoints(rec["preds"]),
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

    doc_report = {
        "doctor_id": doc_id,
        "core_herbs_info": core_info,
        "reference_wall_sec": ref_wall,
        "evolving_parallel_wall_sec": evo_wall,
        "total_doctor_wall_sec": round(time.monotonic() - t_doc0, 2),
        "checkpoints": doc_ckpts_report,
    }
    return doc_id, doc_report, pooled_f1_15, pooled_syn_sc


def _load_preds_map(path: Path) -> dict[str, Prediction]:
    out: dict[str, Prediction] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = Prediction.from_dict(json.loads(ln))
        out[p.case_id] = p
    return out


def _run_stage6_ablations(
    target_doctors: list[str],
    ablation_step: int,
    *,
    manifest: dict[str, Any],
    train_by_id: dict[str, CaseInput],
    val_by_id: dict[str, CaseInput],
    canon_train: list[CaseInput],
    gc_golds: dict[str, CaseGold],
    out_dir: Path,
    norm: HerbNormalizer,
    shared_embedder: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Stage 6: B1 (ExpeL 3-arm) & B2 (ReasoningBank 2-arm) ablations at step=ablation_step + Judge.

    Uses the configured endpoint route (or --mock); 0 extra calls for reused base arms
    (`expel_full` -> `expel`, `reasoning_bank_items_only` -> `reasoning_bank`).
    """
    t0 = time.monotonic()
    engine = OnlineEngine(fsync=True)
    extra_body = {"reasoning_effort": "none"} if not args.mock else None
    print(
        f"\n>>> [Stage 6] Running B1 (ExpeL 3-arm) & B2 (ReasoningBank 2-arm) ablations at step={ablation_step} "
        f"across doctors={target_doctors}",
        flush=True,
    )

    per_doc_report: dict[str, Any] = {}
    pooled_groups: dict[str, str] = {}
    pooled_per_case: dict[str, dict[str, dict[str, float]]] = {}

    for doc_id in target_doctors:
        d_info = manifest["doctors"][doc_id]
        tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][:ablation_step]]
        va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
        doc_train_full = [c for c in canon_train if c.doctor_id == doc_id]
        doc_vocab = {h for c in doc_train_full for h in gc_golds[c.case_id].herbs}
        full_herb_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
        core_by_thr = {f"{thr:.2f}": compute_core_herbs(full_herb_lists, threshold=thr)[0] for thr in (0.30, 0.40, 0.50)}

        eval_mem = MemoryState()
        for c in tr_stream:
            # Strictly include_rationale=False: NEVER expose doctor hidden syndrome/treatment/formula!
            eval_mem.add(c, gc_golds[c.case_id], include_rationale=False)
        eval_mem.assert_disjoint_from(va_cases)

        grp = {c.case_id: c.text_key for c in va_cases}
        for c in va_cases:
            pooled_groups[f"{doc_id}:{c.case_id}"] = f"{doc_id}:{c.text_key}"

        meta_dir = out_dir / "meta" / doc_id
        meta_dir.mkdir(parents=True, exist_ok=True)
        doc_arms: dict[str, Any] = {}
        doc_evals: dict[str, dict[str, Any]] = {}
        doc_judges: dict[str, dict[str, Any]] = {}

        def _eval_and_judge_arm(
            arm_label: str,
            preds: dict[str, Prediction],
            *,
            reused_from: str | None = None,
            eval_cost: dict[str, Any] | None = None,
            eval_wall_sec: float = 0.0,
            snapshot_path: str = "",
        ) -> None:
            ev = evaluate_predictions(
                va_cases,
                preds,
                gc_golds,
                active_vocab_size=len(doc_vocab),
                k=5,
                core_herbs=core_by_thr["0.40"],
                core_herbs_by_threshold=core_by_thr,
                n_boot=5000,
                seed=42,
            )
            doc_evals[arm_label] = ev
            pooled_per_case.setdefault(arm_label, {})
            for cid, row in ev["per_case"].items():
                pooled_per_case[arm_label][f"{doc_id}:{cid}"] = row

            j_clean = None
            if not args.no_llm_judge:
                judge_arm_key = reused_from if reused_from else arm_label
                j_res = _run_llm_judge_for_arm(
                    doc_id,
                    judge_arm_key,
                    ablation_step,
                    va_cases,
                    preds,
                    gc_golds,
                    out_dir=out_dir,
                    mock=args.mock,
                    base_url=args.base_url,
                    model=args.model,
                    workers=args.judge_workers,
                    endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                    env_file=getattr(args, "env_file", None),
                )
                doc_judges[arm_label] = j_res
                j_clean = {jk: jv for jk, jv in j_res.items() if jk != "per_case"}

            doc_arms[arm_label] = {
                "reused_from": reused_from,
                "snapshot_path": snapshot_path,
                "eval_wall_sec": eval_wall_sec,
                "eval_cost": eval_cost or _ledger_delta(CostLedger().summary(), CostLedger().summary()),
                "eval_truncated_preds": sum(
                    1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length"
                ),
                "endpoint_counts": summarize_prediction_endpoints(preds),
                "metrics": ev["summary"],
                "judge": j_clean,
            }

        # --- B1: ExpeL 3-arm at step=ablation_step ---
        expel_snap = out_dir / "snapshots" / doc_id / "expel" / f"step_{ablation_step}.json"
        if expel_snap.exists():
            expel_snap_rel = str(expel_snap.relative_to(ROOT)).replace("\\", "/") if expel_snap.is_relative_to(ROOT) else str(expel_snap)
            base_expel_pf = out_dir / "preds" / doc_id / f"expel_step{ablation_step}_val.jsonl"
            base_expel_preds = _load_preds_map(base_expel_pf)
            if len(base_expel_preds) == len(va_cases):
                _eval_and_judge_arm("expel_full", base_expel_preds, reused_from="expel", snapshot_path=expel_snap_rel)
                print(f"  [Stage6][{doc_id}][expel_full] Reused existing expel@step{ablation_step} (0 extra calls)", flush=True)

            for amode in ("insights_only", "retrieval_only"):
                arm_name = f"expel_{amode}"
                _set_progress(stage="stage6_b1_b2_ablations", doctor_id=doc_id, method=arm_name, step=ablation_step)
                ledger = CostLedger()
                llm = _make_llm(
                    mock=args.mock,
                    base_url=args.base_url,
                    model=args.model,
                    cache_path=out_dir / "caches" / f"{doc_id}_{arm_name}.sqlite",
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    ledger=ledger,
                    endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                    env_file=getattr(args, "env_file", None),
                    extra_body=extra_body,
                )
                agent = ExpeLAgent(llm, ablation_mode=amode, normalizer=norm, temperature=0.0)
                agent.load_snapshot_file(expel_snap)
                agent.set_eval_mode(True)
                agent._success_ret._ensure()
                agent._all_ret._ensure()

                t_a0 = time.monotonic()
                pred_file = out_dir / "preds" / doc_id / f"{arm_name}_step{ablation_step}_val.jsonl"
                preds, _ = engine.run(
                    va_cases,
                    GoldStore(gc_golds),
                    agent,
                    eval_mem,
                    pred_file,
                    update=False,
                    workers=1 if args.mock else args.eval_workers,
                    resume=True,
                )
                wall = round(time.monotonic() - t_a0, 2)
                ev_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
                mp = meta_dir / f"{arm_name}_step{ablation_step}_eval_meta.json"
                if ev_cost["calls"] == 0 and mp.exists():
                    saved = json.loads(mp.read_text(encoding="utf-8"))
                    ev_cost = saved.get("eval_cost", ev_cost)
                    wall = saved.get("eval_wall_sec", wall)
                else:
                    mp.write_text(json.dumps({"eval_wall_sec": wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if hasattr(llm, "close"):
                    llm.close()

                _eval_and_judge_arm(arm_name, preds, eval_cost=ev_cost, eval_wall_sec=wall, snapshot_path=expel_snap_rel)
                print(
                    f"  [Stage6][{doc_id}][{arm_name}@step{ablation_step}] Done in {wall:.1f}s | "
                    f"calls={ev_cost['calls']} F1@15={doc_evals[arm_name]['summary']['f1@15']*100:.2f}% "
                    f"NC_F1@15={doc_evals[arm_name]['summary']['noncore_f1@15']*100:.2f}%",
                    flush=True,
                )

        # --- B2: ReasoningBank 2-arm at step=ablation_step ---
        rb_snap = out_dir / "snapshots" / doc_id / "reasoning_bank" / f"step_{ablation_step}.json"
        if rb_snap.exists():
            rb_snap_rel = str(rb_snap.relative_to(ROOT)).replace("\\", "/") if rb_snap.is_relative_to(ROOT) else str(rb_snap)
            base_rb_pf = out_dir / "preds" / doc_id / f"reasoning_bank_step{ablation_step}_val.jsonl"
            base_rb_preds = _load_preds_map(base_rb_pf)
            if len(base_rb_preds) == len(va_cases):
                _eval_and_judge_arm(
                    "reasoning_bank_items_only",
                    base_rb_preds,
                    reused_from="reasoning_bank",
                    snapshot_path=rb_snap_rel,
                )
                print(
                    f"  [Stage6][{doc_id}][reasoning_bank_items_only] Reused existing reasoning_bank@step{ablation_step} (0 extra calls)",
                    flush=True,
                )

            arm_name = "reasoning_bank_items_plus_source"
            _set_progress(stage="stage6_b1_b2_ablations", doctor_id=doc_id, method=arm_name, step=ablation_step)
            ledger = CostLedger()
            llm = _make_llm(
                mock=args.mock,
                base_url=args.base_url,
                model=args.model,
                cache_path=out_dir / "caches" / f"{doc_id}_{arm_name}.sqlite",
                max_tokens=args.max_tokens,
                temperature=0.0,
                ledger=ledger,
                endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                env_file=getattr(args, "env_file", None),
                extra_body=extra_body,
            )
            agent_rb = ReasoningBankAgent(
                llm,
                embedder=shared_embedder,
                ablation_mode="items_plus_source",
                normalizer=norm,
                temperature=0.0,
            )
            agent_rb.load_snapshot_file(rb_snap)
            agent_rb.set_eval_mode(True)
            agent_rb._ensure_embeddings()

            t_b0 = time.monotonic()
            pred_file = out_dir / "preds" / doc_id / f"{arm_name}_step{ablation_step}_val.jsonl"
            preds, _ = engine.run(
                va_cases,
                GoldStore(gc_golds),
                agent_rb,
                eval_mem,
                pred_file,
                update=False,
                workers=1 if args.mock else args.eval_workers,
                resume=True,
            )
            wall = round(time.monotonic() - t_b0, 2)
            ev_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
            mp = meta_dir / f"{arm_name}_step{ablation_step}_eval_meta.json"
            if ev_cost["calls"] == 0 and mp.exists():
                saved = json.loads(mp.read_text(encoding="utf-8"))
                ev_cost = saved.get("eval_cost", ev_cost)
                wall = saved.get("eval_wall_sec", wall)
            else:
                mp.write_text(json.dumps({"eval_wall_sec": wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if hasattr(llm, "close"):
                llm.close()

            _eval_and_judge_arm(arm_name, preds, eval_cost=ev_cost, eval_wall_sec=wall, snapshot_path=rb_snap_rel)
            print(
                f"  [Stage6][{doc_id}][{arm_name}@step{ablation_step}] Done in {wall:.1f}s | "
                f"calls={ev_cost['calls']} F1@15={doc_evals[arm_name]['summary']['f1@15']*100:.2f}% "
                f"NC_F1@15={doc_evals[arm_name]['summary']['noncore_f1@15']*100:.2f}%",
                flush=True,
            )

        # Paired contrasts within doctor
        doc_contrasts: dict[str, Any] = {}
        pairs = [
            ("expel_insights_only", "expel_full"),
            ("expel_retrieval_only", "expel_full"),
            ("expel_insights_only", "expel_retrieval_only"),
            ("reasoning_bank_items_plus_source", "reasoning_bank_items_only"),
        ]
        for left_m, right_m in pairs:
            if left_m in doc_evals and right_m in doc_evals:
                doc_contrasts[f"{left_m}_vs_{right_m}"] = {
                    met: cluster_paired_bootstrap(
                        {cid: doc_evals[left_m]["per_case"][cid][met] for cid in grp},
                        {cid: doc_evals[right_m]["per_case"][cid][met] for cid in grp},
                        grp,
                        n_boot=5000,
                        seed=42,
                    )
                    for met in ("p@5", "f1@15", "noncore_f1@15")
                }

        per_doc_report[doc_id] = {
            "step": ablation_step,
            "arms": doc_arms,
            "contrasts": doc_contrasts,
        }

    # Pooled summary & paired contrasts across target_doctors
    pooled_summary: dict[str, Any] = {}
    for arm_label, pc_map in pooled_per_case.items():
        if len(pc_map) == len(pooled_groups) and pooled_groups:
            pooled_summary[arm_label] = {
                met: cluster_bootstrap_ci({cid: pc_map[cid][met] for cid in pooled_groups}, pooled_groups, n_boot=5000, seed=42)
                for met in ("p@5", "f1@15", "noncore_p@15", "noncore_r@15", "noncore_f1@15")
            }

    pooled_contrasts: dict[str, Any] = {}
    for left_m, right_m in (
        ("expel_insights_only", "expel_full"),
        ("expel_retrieval_only", "expel_full"),
        ("expel_insights_only", "expel_retrieval_only"),
        ("reasoning_bank_items_plus_source", "reasoning_bank_items_only"),
    ):
        if left_m in pooled_summary and right_m in pooled_summary:
            pooled_contrasts[f"{left_m}_vs_{right_m}"] = {
                met: cluster_paired_bootstrap(
                    {cid: pooled_per_case[left_m][cid][met] for cid in pooled_groups},
                    {cid: pooled_per_case[right_m][cid][met] for cid in pooled_groups},
                    pooled_groups,
                    n_boot=5000,
                    seed=42,
                )
                for met in ("p@5", "f1@15", "noncore_f1@15")
            }

    # Apply Holm separately to the B1 three-pair family and B2 single-pair family per metric.
    b1_contrast_names = [name for name in pooled_contrasts if name.startswith("expel_")]
    b2_contrast_names = [name for name in pooled_contrasts if name.startswith("reasoning_bank_")]
    for met in ("p@5", "f1@15", "noncore_f1@15"):
        b1_p = {
            name: float(pooled_contrasts[name][met]["p_value"])
            for name in b1_contrast_names
            if met in pooled_contrasts[name]
        }
        for name, adjusted in holm_bonferroni(b1_p).items():
            pooled_contrasts[name][met]["p_holm"] = adjusted
            pooled_contrasts[name][met]["holm_family"] = f"B1 pairwise {met} (3 planned contrasts)"
        b2_p = {
            name: float(pooled_contrasts[name][met]["p_value"])
            for name in b2_contrast_names
            if met in pooled_contrasts[name]
        }
        for name, adjusted in holm_bonferroni(b2_p).items():
            pooled_contrasts[name][met]["p_holm"] = adjusted
            pooled_contrasts[name][met]["holm_family"] = f"B2 pairwise {met} (1 planned contrast)"

    stage6_payload = {
        "ablation_step": ablation_step,
        "doctors": target_doctors,
        "b1_arms": list(STAGE6_B1_ARMS),
        "b2_arms": list(STAGE6_B2_ARMS),
        "wall_sec": round(time.monotonic() - t0, 2),
        "pooled_summary": pooled_summary,
        "pooled_contrasts": pooled_contrasts,
        "per_doctor": per_doc_report,
    }
    s6_path = out_dir / "stage6_ablations.json"
    tmp = s6_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stage6_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(s6_path)
    print(f"[Stage 6 DONE] Saved B1/B2 ablation results to {s6_path} in {stage6_payload['wall_sec']:.1f}s", flush=True)
    return stage6_payload


def _run_stage7_low_budget_llm(
    target_doctors: list[str],
    base_step: int,
    *,
    manifest: dict[str, Any],
    train_by_id: dict[str, CaseInput],
    val_by_id: dict[str, CaseInput],
    canon_train: list[CaseInput],
    gc_golds: dict[str, CaseGold],
    out_dir: Path,
    norm: HerbNormalizer,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Stage 7: Low-budget LLM case-reading references strictly over A2 k-means prototype pools.

    Runs `casebook_{10,25,50}` (no retrieval, full m prototypes in prompt) and
    `case_rag_k5_pool_{10,25,50}` (TF-IDF k=5 restricted strictly to those m prototypes).
    Uses the configured endpoint route (`reasoning_effort="none"`, `max_tokens=1024`, 0 Judge).
    Fully crash-resumable per-case via independent JSONL files and SQLite caches.
    """
    t0 = time.monotonic()
    engine = OnlineEngine(fsync=True)
    extra_body = {"reasoning_effort": "none"} if not args.mock else None
    print(
        f"\n>>> [Stage 7] Running low-budget LLM references {list(STAGE7_ARMS)} at base_step={base_step} "
        f"across doctors={target_doctors} (no Judge)",
        flush=True,
    )

    per_doc_report: dict[str, Any] = {}
    pooled_groups: dict[str, str] = {}
    pooled_per_case: dict[str, dict[str, dict[str, float]]] = {}
    pooled_ref_per_case: dict[str, dict[str, dict[str, float]]] = {"global_freq": {}, "zero_shot_profile": {}}
    pooled_mem_tokens: dict[str, list[int]] = {arm: [] for arm in STAGE7_ARMS}
    pooled_mem_tokens_clip: dict[str, list[int]] = {arm: [] for arm in STAGE7_ARMS}
    pooled_prompt_toks: dict[str, list[float]] = {arm: [] for arm in STAGE7_ARMS}
    pooled_comp_toks: dict[str, list[float]] = {arm: [] for arm in STAGE7_ARMS}

    eval_metrics_list = (
        "p@5",
        "f1@5",
        "f1@10",
        "f1@15",
        "ndcg@5",
        "noncore_p@15",
        "noncore_r@15",
        "noncore_f1@15",
        "noncore_0.30_f1@15",
        "noncore_0.50_f1@15",
    )
    contrast_metrics = ("p@5", "f1@15", "noncore_f1@15", "noncore_0.30_f1@15", "noncore_0.50_f1@15")

    for doc_id in target_doctors:
        d_info = manifest["doctors"][doc_id]
        tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][:base_step]]
        va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
        doc_train_full = [c for c in canon_train if c.doctor_id == doc_id]
        doc_vocab = {h for c in doc_train_full for h in gc_golds[c.case_id].herbs}
        full_herb_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
        core_by_thr = {f"{thr:.2f}": compute_core_herbs(full_herb_lists, threshold=thr)[0] for thr in (0.30, 0.40, 0.50)}

        grp = {c.case_id: c.text_key for c in va_cases}
        for c in va_cases:
            pooled_groups[f"{doc_id}:{c.case_id}"] = f"{doc_id}:{c.text_key}"

        meta_dir = out_dir / "meta" / doc_id
        meta_dir.mkdir(parents=True, exist_ok=True)

        # Load reference predictions (global_freq & zero_shot_profile) at base_step for paired tests
        doc_ref_evals: dict[str, dict[str, Any]] = {}
        for ref_name in ("global_freq", "zero_shot_profile"):
            rpf = out_dir / "preds" / doc_id / f"{ref_name}_step{base_step}_val.jsonl"
            rpreds = _load_preds_map(rpf)
            if len(rpreds) == len(va_cases):
                rev = evaluate_predictions(
                    va_cases,
                    rpreds,
                    gc_golds,
                    active_vocab_size=len(doc_vocab),
                    k=5,
                    core_herbs=core_by_thr["0.40"],
                    core_herbs_by_threshold=core_by_thr,
                    n_boot=5000,
                    seed=42,
                )
                doc_ref_evals[ref_name] = rev
                for cid, row in rev["per_case"].items():
                    pooled_ref_per_case[ref_name][f"{doc_id}:{cid}"] = row

        # Pre-select A2 k-means prototype pools deterministically for m in (10, 25, 50)
        pools_by_m: dict[int, tuple[list[CaseInput], MemoryState, int, int]] = {}
        proto_manifest: dict[str, Any] = {}
        for m in STAGE7_BUDGETS:
            proto_cases = select_kmeans_prototype_cases(tr_stream, m)
            proto_mem = MemoryState()
            for c in proto_cases:
                # Strictly include_rationale=False: NEVER expose hidden syndrome/treatment/formula!
                proto_mem.add(c, gc_golds[c.case_id], include_rationale=False)
            proto_mem.assert_disjoint_from(va_cases)
            mem_tok_full = memory_records_tokens(proto_mem.records(), clipped=False)
            mem_tok_clip = memory_records_tokens(proto_mem.records(), clipped=True)
            pools_by_m[m] = (proto_cases, proto_mem, mem_tok_full, mem_tok_clip)
            proto_manifest[str(m)] = {
                "budget_m": m,
                "actual_pool_size": len(proto_cases),
                "memory_tokens": mem_tok_full,
                "memory_tokens_clipped": mem_tok_clip,
                "prototype_case_ids": [c.case_id for c in proto_cases],
            }

        arm_specs: list[tuple[str, str, int]] = [
            ("casebook_10", "casebook", 10),
            ("casebook_25", "casebook", 25),
            ("casebook_50", "casebook", 50),
            ("case_rag_k5_pool_10", "case_rag_pool", 10),
            ("case_rag_k5_pool_25", "case_rag_pool", 25),
            ("case_rag_k5_pool_50", "case_rag_pool", 50),
        ]

        doc_arms: dict[str, Any] = {}
        doc_evals: dict[str, dict[str, Any]] = {}

        for arm_name, kind, m in arm_specs:
            proto_cases, proto_mem, mem_tok_full, mem_tok_clip = pools_by_m[m]
            pool_ids = [c.case_id for c in proto_cases]
            _set_progress(stage="stage7_low_budget_llm", doctor_id=doc_id, method=arm_name, step=base_step)

            ledger = CostLedger()
            llm = _make_llm(
                mock=args.mock,
                base_url=args.base_url,
                model=args.model,
                cache_path=out_dir / "caches" / f"{doc_id}_{arm_name}.sqlite",
                max_tokens=args.max_tokens,
                temperature=0.0,
                ledger=ledger,
                endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                env_file=getattr(args, "env_file", None),
                extra_body=extra_body,
            )
            if kind == "casebook":
                agent = CasebookBaseline(
                    llm,
                    pool_case_ids=pool_ids,
                    normalizer=norm,
                    task_name=arm_name,
                    temperature=0.0,
                )
            else:
                agent = CaseRAGPoolBaseline(
                    llm,
                    k=5,
                    pool_case_ids=pool_ids,
                    normalizer=norm,
                    task_name=arm_name,
                    temperature=0.0,
                )
                agent._index.ensure(proto_mem)

            t_a0 = time.monotonic()
            pred_file = out_dir / "preds" / doc_id / f"{arm_name}_step{base_step}_val.jsonl"
            preds, _ = engine.run(
                va_cases,
                GoldStore(gc_golds),
                agent,
                proto_mem,
                pred_file,
                update=False,
                workers=1 if args.mock else args.eval_workers,
                resume=True,
            )
            wall = round(time.monotonic() - t_a0, 2)
            ev_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
            mp = meta_dir / f"{arm_name}_step{base_step}_eval_meta.json"
            if ev_cost["calls"] == 0 and mp.exists():
                saved = json.loads(mp.read_text(encoding="utf-8"))
                ev_cost = saved.get("eval_cost", ev_cost)
                wall = saved.get("eval_wall_sec", wall)
            else:
                mp.write_text(
                    json.dumps({"eval_wall_sec": wall, "eval_cost": ev_cost}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            if hasattr(llm, "close"):
                llm.close()

            ev = evaluate_predictions(
                va_cases,
                preds,
                gc_golds,
                active_vocab_size=len(doc_vocab),
                k=5,
                core_herbs=core_by_thr["0.40"],
                core_herbs_by_threshold=core_by_thr,
                n_boot=5000,
                seed=42,
            )
            doc_evals[arm_name] = ev
            pooled_per_case.setdefault(arm_name, {})
            for cid, row in ev["per_case"].items():
                pooled_per_case[arm_name][f"{doc_id}:{cid}"] = row

            p_toks = [int(p.meta.get("prompt_tokens", 0) or 0) for p in preds.values()]
            c_toks = [int(p.meta.get("completion_tokens", 0) or 0) for p in preds.values()]
            mean_pt = float(sum(p_toks)) / float(max(1, len(p_toks)))
            mean_ct = float(sum(c_toks)) / float(max(1, len(c_toks)))
            pooled_mem_tokens[arm_name].append(mem_tok_full)
            pooled_mem_tokens_clip[arm_name].append(mem_tok_clip)
            pooled_prompt_toks[arm_name].append(mean_pt)
            pooled_comp_toks[arm_name].append(mean_ct)

            eval_trunc = sum(
                1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length"
            )
            vs_gf = None
            if "global_freq" in doc_ref_evals:
                vs_gf = paired_win_tie_loss(
                    {cid: ev["per_case"][cid]["f1@15"] for cid in grp},
                    {cid: doc_ref_evals["global_freq"]["per_case"][cid]["f1@15"] for cid in grp},
                    grp,
                    n_boot=5000,
                    seed=42,
                )

            doc_arms[arm_name] = {
                "kind": kind,
                "budget_m": m,
                "actual_pool_size": len(proto_cases),
                "memory_tokens": mem_tok_full,
                "memory_tokens_clipped": mem_tok_clip,
                "mean_prompt_tokens": round(mean_pt, 1),
                "mean_completion_tokens": round(mean_ct, 1),
                "eval_wall_sec": wall,
                "eval_cost": ev_cost,
                "eval_truncated_preds": eval_trunc,
                "endpoint_counts": summarize_prediction_endpoints(preds),
                "metrics": ev["summary"],
                "vs_global_freq_f1@15": vs_gf,
            }
            print(
                f"  [Stage7][{doc_id}][{arm_name}] Done in {wall:.1f}s | mem_tok={mem_tok_full} | "
                f"calls={ev_cost['calls']} trunc={eval_trunc} | "
                f"F1@15={ev['summary']['f1@15']*100:.2f}% NC_F1@15={ev['summary']['noncore_f1@15']*100:.2f}%",
                flush=True,
            )

        # Per-doctor paired contrasts vs global_freq & zero_shot_profile + casebook vs case_rag_pool
        doc_contrasts: dict[str, Any] = {}
        for ref_name in ("global_freq", "zero_shot_profile"):
            if ref_name not in doc_ref_evals:
                continue
            ref_pc = doc_ref_evals[ref_name]["per_case"]
            doc_contrasts[f"vs_{ref_name}"] = {}
            for met in contrast_metrics:
                raw_c: dict[str, Any] = {}
                pvals: dict[str, float] = {}
                for arm_name in STAGE7_ARMS:
                    res = cluster_paired_bootstrap(
                        {cid: doc_evals[arm_name]["per_case"][cid][met] for cid in grp},
                        {cid: ref_pc[cid][met] for cid in grp},
                        grp,
                        n_boot=5000,
                        seed=42,
                    )
                    raw_c[arm_name] = res
                    pvals[arm_name] = res["p_value"]
                for arm_name, apv in holm_bonferroni(pvals).items():
                    raw_c[arm_name]["p_holm"] = apv
                doc_contrasts[f"vs_{ref_name}"][met] = raw_c

        doc_contrasts["casebook_vs_case_rag_pool"] = {}
        for m in STAGE7_BUDGETS:
            cb_arm = f"casebook_{m}"
            rag_arm = f"case_rag_k5_pool_{m}"
            doc_contrasts["casebook_vs_case_rag_pool"][f"m{m}"] = {
                met: cluster_paired_bootstrap(
                    {cid: doc_evals[cb_arm]["per_case"][cid][met] for cid in grp},
                    {cid: doc_evals[rag_arm]["per_case"][cid][met] for cid in grp},
                    grp,
                    n_boot=5000,
                    seed=42,
                )
                for met in ("f1@15", "noncore_f1@15")
            }

        per_doc_report[doc_id] = {
            "base_step": base_step,
            "prototypes": proto_manifest,
            "arms": doc_arms,
            "contrasts": doc_contrasts,
        }

    # Pooled summary & paired contrasts across target_doctors
    pooled_summary: dict[str, Any] = {}
    for arm_name in STAGE7_ARMS:
        pc_map = pooled_per_case.get(arm_name, {})
        if len(pc_map) == len(pooled_groups) and pooled_groups:
            pooled_summary[arm_name] = {
                "memory_tokens_mean": float(sum(pooled_mem_tokens[arm_name])) / float(max(1, len(pooled_mem_tokens[arm_name]))),
                "memory_tokens_clipped_mean": float(sum(pooled_mem_tokens_clip[arm_name])) / float(max(1, len(pooled_mem_tokens_clip[arm_name]))),
                "mean_prompt_tokens": round(
                    float(sum(pooled_prompt_toks[arm_name])) / float(max(1, len(pooled_prompt_toks[arm_name]))), 1
                ),
                "mean_completion_tokens": round(
                    float(sum(pooled_comp_toks[arm_name])) / float(max(1, len(pooled_comp_toks[arm_name]))), 1
                ),
                "metrics": {
                    met: cluster_bootstrap_ci({cid: pc_map[cid][met] for cid in pooled_groups}, pooled_groups, n_boot=5000, seed=42)
                    for met in eval_metrics_list
                },
            }

    pooled_contrasts: dict[str, Any] = {}
    for ref_name in ("global_freq", "zero_shot_profile"):
        ref_pc = pooled_ref_per_case[ref_name]
        if len(ref_pc) != len(pooled_groups) or not pooled_groups:
            continue
        pooled_contrasts[f"vs_{ref_name}"] = {}
        for met in contrast_metrics:
            raw_c = {}
            pvals = {}
            for arm_name in STAGE7_ARMS:
                if arm_name not in pooled_summary:
                    continue
                res = cluster_paired_bootstrap(
                    {cid: pooled_per_case[arm_name][cid][met] for cid in pooled_groups},
                    {cid: ref_pc[cid][met] for cid in pooled_groups},
                    pooled_groups,
                    n_boot=5000,
                    seed=42,
                )
                raw_c[arm_name] = res
                pvals[arm_name] = res["p_value"]
            for arm_name, apv in holm_bonferroni(pvals).items():
                raw_c[arm_name]["p_holm"] = apv
            pooled_contrasts[f"vs_{ref_name}"][met] = raw_c
        pooled_contrasts[f"vs_{ref_name}"]["win_tie_loss_f1@15"] = {
            arm_name: paired_win_tie_loss(
                {cid: pooled_per_case[arm_name][cid]["f1@15"] for cid in pooled_groups},
                {cid: ref_pc[cid]["f1@15"] for cid in pooled_groups},
                pooled_groups,
                n_boot=5000,
                seed=42,
            )
            for arm_name in STAGE7_ARMS
            if arm_name in pooled_summary
        }

    pooled_contrasts["casebook_vs_case_rag_pool"] = {}
    for m in STAGE7_BUDGETS:
        cb_arm = f"casebook_{m}"
        rag_arm = f"case_rag_k5_pool_{m}"
        if cb_arm in pooled_summary and rag_arm in pooled_summary:
            pooled_contrasts["casebook_vs_case_rag_pool"][f"m{m}"] = {
                met: cluster_paired_bootstrap(
                    {cid: pooled_per_case[cb_arm][cid][met] for cid in pooled_groups},
                    {cid: pooled_per_case[rag_arm][cid][met] for cid in pooled_groups},
                    pooled_groups,
                    n_boot=5000,
                    seed=42,
                )
                for met in ("f1@15", "noncore_f1@15")
            }

    stage7_payload = {
        "base_step": base_step,
        "doctors": target_doctors,
        "budgets": list(STAGE7_BUDGETS),
        "arms": list(STAGE7_ARMS),
        "judge_skipped": True,
        "wall_sec": round(time.monotonic() - t0, 2),
        "pooled_summary": pooled_summary,
        "pooled_contrasts": pooled_contrasts,
        "per_doctor": per_doc_report,
    }
    s7_path = out_dir / "stage7_low_budget_llm.json"
    tmp = s7_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stage7_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(s7_path)
    print(f"[Stage 7 DONE] Saved low-budget LLM results to {s7_path} in {stage7_payload['wall_sec']:.1f}s", flush=True)
    return stage7_payload


def _run_stage8_train_d0_drafts(
    target_doctors: list[str],
    n_train: int,
    *,
    manifest: dict[str, Any],
    train_by_id: dict[str, CaseInput],
    gc_golds: dict[str, CaseGold],
    out_dir: Path,
    norm: HerbNormalizer,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Stage 8: Pre-generate label-blind zero-shot `d0` drafts for each doctor's `train[:n_train]`.

    Uses the configured endpoint route (`temperature=0.0`, `max_tokens=1024`, `reasoning_effort="none"`,
    0 Judge) and passes ONLY `CaseInput` with an empty `MemoryState` (0 label leakage).
    Persists per-case to `d0_drafts/<doctor_id>_train<n_train>_d0.jsonl` with an independent SQLite
    cache for full crash-resume support. Strictly generates `d0` drafts ONLY (never runs DiffSkill).
    """
    t0 = time.monotonic()
    engine = OnlineEngine(fsync=True)
    extra_body = {"reasoning_effort": "none"} if not args.mock else None
    draft_dir = out_dir / "d0_drafts"
    draft_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n>>> [Stage 8] Generating label-blind zero-shot train d0 drafts (n_train={n_train}) "
        f"across doctors={target_doctors} (configured endpoint route, 0 Judge, NO DiffSkill)",
        flush=True,
    )

    per_doc: dict[str, Any] = {}
    total_cases = 0
    total_ok = 0
    total_trunc = 0
    total_calls = 0

    for doc_id in target_doctors:
        d_info = manifest["doctors"][doc_id]
        tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][:n_train]]
        assert all(c.split == "train" for c in tr_stream), "Stage 8 accepts strictly train split cases!"

        cache_path = out_dir / "caches" / f"{doc_id}_stage8_train{n_train}_d0.sqlite"
        draft_path = draft_dir / f"{doc_id}_train{n_train}_d0.jsonl"
        meta_dir = out_dir / "meta" / doc_id
        meta_dir.mkdir(parents=True, exist_ok=True)

        _set_progress(stage="stage8_train_d0_drafts", doctor_id=doc_id, method="zero_shot_d0_train", step=n_train)
        ledger = CostLedger()
        llm = _make_llm(
            mock=args.mock,
            base_url=args.base_url,
            model=args.model,
            cache_path=cache_path,
            max_tokens=args.max_tokens,
            temperature=0.0,
            ledger=ledger,
            endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
            env_file=getattr(args, "env_file", None),
            extra_body=extra_body,
        )
        agent = ZeroShotLLMBaseline(
            llm,
            normalizer=norm,
            oracle_mode=None,
            include_doctor_profile=False,
            task_name="diffskill_d0_train",
            temperature=0.0,
        )
        empty_mem = MemoryState()
        t_d0 = time.monotonic()
        preds, _ = engine.run(
            tr_stream,
            GoldStore(gc_golds),
            agent,
            empty_mem,
            draft_path,
            update=False,
            workers=1 if args.mock else args.eval_workers,
            resume=True,
        )
        wall = round(time.monotonic() - t_d0, 2)
        d_cost = _ledger_delta(ledger.summary(), CostLedger().summary())
        mp = meta_dir / f"stage8_train{n_train}_d0_meta.json"
        if d_cost["calls"] == 0 and mp.exists():
            saved = json.loads(mp.read_text(encoding="utf-8"))
            d_cost = saved.get("cost", d_cost)
            wall = saved.get("wall_sec", wall)
        else:
            mp.write_text(
                json.dumps({"wall_sec": wall, "cost": d_cost}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if hasattr(llm, "close"):
            llm.close()

        n_ok = sum(1 for p in preds.values() if p.ok)
        n_trunc = sum(1 for p in preds.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length")
        lens = [len(list(dict.fromkeys(p.herbs))) for p in preds.values() if p.ok]
        mean_len = float(sum(lens)) / float(max(1, len(lens)))
        ge15 = sum(1 for ln in lens if ln >= 15) / float(max(1, len(preds)))

        total_cases += len(tr_stream)
        total_ok += n_ok
        total_trunc += n_trunc
        total_calls += int(d_cost.get("calls", 0))

        rel_draft = str(draft_path.relative_to(ROOT)).replace("\\", "/") if draft_path.is_relative_to(ROOT) else str(draft_path)
        rel_cache = str(cache_path.relative_to(ROOT)).replace("\\", "/") if cache_path.is_relative_to(ROOT) else str(cache_path)
        per_doc[doc_id] = {
            "n_train": len(tr_stream),
            "n_persisted": len(preds),
            "n_ok": n_ok,
            "ok_rate": round(n_ok / float(max(1, len(tr_stream))), 4),
            "mean_pred_len": round(mean_len, 2),
            "ge15_rate": round(ge15, 4),
            "truncated_preds": n_trunc,
            "wall_sec": wall,
            "cost": d_cost,
            "endpoint_counts": summarize_prediction_endpoints(preds),
            "draft_path": rel_draft,
            "cache_path": rel_cache,
        }
        print(
            f"  [Stage8][{doc_id}] Done {len(preds)}/{len(tr_stream)} d0 drafts in {wall:.1f}s | "
            f"ok={n_ok}/{len(tr_stream)} trunc={n_trunc} mean_len={mean_len:.1f} | path={rel_draft}",
            flush=True,
        )

    stage8_payload = {
        "n_train_per_doc": n_train,
        "doctors": target_doctors,
        "total_cases": total_cases,
        "total_ok": total_ok,
        "total_truncated": total_trunc,
        "total_calls": total_calls,
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "reasoning_effort": "none",
        "opencode_disabled": getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY) == ENDPOINT_MAGPIE_WORKBUDDY,
        "judge_skipped": True,
        "diffskill_executed": False,
        "wall_sec": round(time.monotonic() - t0, 2),
        "per_doctor": per_doc,
    }
    s8_path = out_dir / "stage8_train_d0_drafts.json"
    tmp = s8_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stage8_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(s8_path)
    print(f"[Stage 8 DONE] Saved train d0 draft manifest to {s8_path} in {stage8_payload['wall_sec']:.1f}s", flush=True)
    return stage8_payload


def _run_stage9_diffskill_smoke(
    target_doctors: list[str],
    stage8_n_train: int,
    checkpoints: list[int],
    *,
    manifest: dict[str, Any],
    train_by_id: dict[str, CaseInput],
    val_by_id: dict[str, CaseInput],
    canon_train: list[CaseInput],
    gc_golds: dict[str, CaseGold],
    out_dir: Path,
    norm: HerbNormalizer,
    shared_embedder: Any,
    args: argparse.Namespace,
    smoke_doctor: str = STAGE9_DOCTOR,
    n_train_limit: int = STAGE9_MAX_TRAIN,
    batch_size: int = 20,
) -> dict[str, Any]:
    """Stage 9: DiffSkill 108635 x 100-train smoke validation (strictly after Stage 8).

    Strictly scoped to doctor `108635` x first `100` train cases + fixed `100` val cases:
      - Reuses Stage 8 persisted `d0_drafts/108635_train<N>_d0.jsonl` as train `d0_cache` (0 re-gen).
      - Reuses persisted `preds/108635/zero_shot_llm_val.jsonl` as val `d0_cache` (0 re-gen).
      - Evaluates BOTH `diffskill` (LLM apply + LLMRationaleJudge) and `diffskill_programmatic`
        (reusing the exact same `step=100` library snapshot, 0 secondary LLM calls).
      - Exports full primary metrics, ΔF1@15 + Win/Tie/Loss vs global_freq, Holm-Bonferroni paired
        contrasts vs zero_shot_llm / zero_shot_profile / case_rag_k5 / expel / knn_k10, per-batch
        `batch_diagnostics`, and up to 5 top accepted skills with `in_sample` & `out_of_sample` stats.
      - Explicitly records `full_diffskill_executed: false` (NEVER runs 3-doctor x 500 full DiffSkill).
    """
    t0 = time.monotonic()
    s9_path = out_dir / "stage9_diffskill_smoke.json"
    if smoke_doctor not in target_doctors or smoke_doctor not in manifest.get("doctors", {}):
        skipped_payload = {
            "skipped": True,
            "reason": f"smoke_doctor_{smoke_doctor}_not_in_target_doctors",
            "doctor_id": smoke_doctor,
            "full_diffskill_executed": False,
            "wall_sec": round(time.monotonic() - t0, 2),
        }
        tmp = s9_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(skipped_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(s9_path)
        return skipped_payload

    doc_id = smoke_doctor
    d_info = manifest["doctors"][doc_id]
    n_train = min(int(n_train_limit), int(stage8_n_train), len(d_info["train_case_ids"]))
    tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][:n_train]]
    va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
    assert all(c.split == "train" for c in tr_stream), "Stage 9 training accepts strictly train split!"
    assert all(c.split == "val" for c in va_cases), "Stage 9 evaluation accepts strictly val split!"

    doc_train_full = [c for c in canon_train if c.doctor_id == doc_id]
    doc_vocab = {h for c in doc_train_full for h in gc_golds[c.case_id].herbs}
    full_herb_lists = [gc_golds[c.case_id].herbs for c in doc_train_full]
    core_by_thr: dict[str, set[str]] = {
        f"{thr:.2f}": compute_core_herbs(full_herb_lists, threshold=thr)[0] for thr in (0.30, 0.40, 0.50)
    }
    group_by_cid = {c.case_id: c.text_key for c in va_cases}

    # Locate Stage 8 train d0 drafts & cached zero_shot_llm val predictions (zero duplicate d0 calls!)
    train_d0_candidates = [
        out_dir / "d0_drafts" / f"{doc_id}_train{stage8_n_train}_d0.jsonl",
        out_dir / "d0_drafts" / f"{doc_id}_train500_d0.jsonl",
        out_dir / "d0_drafts" / f"{doc_id}_train{n_train}_d0.jsonl",
    ]
    train_d0_path = next((p for p in train_d0_candidates if p.exists()), train_d0_candidates[0])
    val_d0_path = out_dir / "preds" / doc_id / "zero_shot_llm_val.jsonl"

    train_d0_map = load_d0_cache_jsonl(train_d0_path)
    val_d0_map = load_d0_cache_jsonl(val_d0_path)
    combined_d0_cache: dict[str, Prediction] = {}
    combined_d0_cache.update(train_d0_map)
    combined_d0_cache.update(val_d0_map)

    train_d0_hits = sum(1 for c in tr_stream if c.case_id in train_d0_map)
    val_d0_hits = sum(1 for c in va_cases if c.case_id in val_d0_map)

    syn_path = ROOT / "kb" / "tcm_trigger_synonyms.json"
    syn_table = TriggerSynonymTable.load(syn_path)

    print(
        f"\n>>> [Stage 9] DiffSkill smoke validation | doctor={doc_id} | n_train={n_train} | n_val={len(va_cases)} | "
        f"d0_cache(train={train_d0_hits}/{n_train}, val={val_d0_hits}/{len(va_cases)}) | full_diffskill_executed=False",
        flush=True,
    )

    engine = OnlineEngine(fsync=True)
    extra_body = {"reasoning_effort": "none"} if not args.mock else None
    meta_dir = out_dir / "meta" / doc_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots" / doc_id / "diffskill"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"step_{n_train}.json"

    # 1. Train `diffskill` on 108635 train[:n_train] (or resume from existing snapshot)
    _set_progress(stage="stage9_diffskill_smoke", doctor_id=doc_id, method="diffskill", step=0)
    train_ledger = CostLedger()
    llm_main = _make_llm(
        mock=args.mock,
        base_url=args.base_url,
        model=args.model,
        cache_path=out_dir / "caches" / f"{doc_id}_stage9_diffskill_smoke.sqlite",
        max_tokens=args.max_tokens,
        temperature=0.0,
        ledger=train_ledger,
        endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
        env_file=getattr(args, "env_file", None),
        extra_body=extra_body,
    )
    agent_llm = build_diffskill_agent(
        "diffskill",
        llm_main,
        normalizer=norm,
        embedder=shared_embedder,
        batch_size=batch_size,
        d0_cache=combined_d0_cache,
        synonym_table=syn_table,
    )

    train_meta_path = meta_dir / f"diffskill_step{n_train}_train_meta.json"
    if snap_path.exists():
        snap = agent_llm.load_snapshot_file(snap_path)
        train_meta = (
            json.loads(train_meta_path.read_text(encoding="utf-8"))
            if train_meta_path.exists()
            else {"step": n_train, "train_wall_sec": 0.0, "train_cost": {}}
        )
        print(f"  [Stage9][{doc_id}] Reusing existing snapshot {snap_path.name} (active={snap['entry_count']})", flush=True)
    else:
        mem_tr = MemoryState()
        train_pred_path = out_dir / "train_preds" / doc_id / f"diffskill_step{n_train}_train.jsonl"
        t_tr0 = time.monotonic()
        led_tr0 = train_ledger.summary()
        agent_llm.set_eval_mode(False)
        engine.run(
            tr_stream,
            GoldStore(gc_golds),
            agent_llm,
            mem_tr,
            train_pred_path,
            update=True,
            workers=1,
            resume=True,
        )
        tr_wall = round(time.monotonic() - t_tr0, 2)
        tr_cost = _ledger_delta(train_ledger.summary(), led_tr0)
        snap = agent_llm.save_snapshot(snap_path, step=n_train)
        train_meta = {
            "step": n_train,
            "train_wall_sec": tr_wall,
            "train_cost": tr_cost,
            "memory_entry_count": snap["entry_count"],
            "memory_char_count": snap["char_count"],
            "memory_est_tokens": snap["est_tokens"],
        }
        train_meta_path.write_text(json.dumps(train_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            f"  [Stage9][{doc_id}][diffskill] Train step={n_train} done in {tr_wall:.1f}s | "
            f"calls={tr_cost['calls']} active_skills={snap['entry_count']} "
            f"pending={len(agent_llm.pending_validation_pool)}",
            flush=True,
        )

    # Frozen eval memory strictly from train[:n_train] (NEVER hidden rationales, disjoint from val!)
    eval_mem = MemoryState()
    for c in tr_stream:
        eval_mem.add(c, gc_golds[c.case_id], include_rationale=False)
    eval_mem.assert_disjoint_from(va_cases)

    # 2a. Evaluate Arm 1: `diffskill` (apply_mode="llm")
    agent_llm.load_snapshot_file(snap_path)
    agent_llm.set_eval_mode(True)
    ev_led0 = train_ledger.summary()
    t_ev0 = time.monotonic()
    pred_file_llm = out_dir / "preds" / doc_id / f"diffskill_step{n_train}_val.jsonl"
    preds_llm, _ = engine.run(
        va_cases,
        GoldStore(gc_golds),
        agent_llm,
        eval_mem,
        pred_file_llm,
        update=False,
        workers=1 if args.mock else args.eval_workers,
        resume=True,
    )
    ev_wall_llm = round(time.monotonic() - t_ev0, 2)
    ev_cost_llm = _ledger_delta(train_ledger.summary(), ev_led0)
    ev_meta_llm_path = meta_dir / f"diffskill_step{n_train}_eval_meta.json"
    if ev_cost_llm["calls"] == 0 and ev_meta_llm_path.exists():
        saved_ev = json.loads(ev_meta_llm_path.read_text(encoding="utf-8"))
        ev_cost_llm = saved_ev.get("eval_cost", ev_cost_llm)
        ev_wall_llm = saved_ev.get("eval_wall_sec", ev_wall_llm)
    else:
        ev_meta_llm_path.write_text(
            json.dumps({"eval_wall_sec": ev_wall_llm, "eval_cost": ev_cost_llm}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if hasattr(llm_main, "close"):
        llm_main.close()

    # 2b. Evaluate Arm 2: `diffskill_programmatic` reusing the EXACT same step=n_train snapshot (0 secondary LLM calls)
    prog_ledger = CostLedger()
    llm_prog = _make_llm(
        mock=args.mock,
        base_url=args.base_url,
        model=args.model,
        cache_path=out_dir / "caches" / f"{doc_id}_stage9_diffskill_prog.sqlite",
        max_tokens=args.max_tokens,
        temperature=0.0,
        ledger=prog_ledger,
        endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
        env_file=getattr(args, "env_file", None),
        extra_body=extra_body,
    )
    agent_prog = build_diffskill_agent(
        "diffskill_programmatic",
        llm_prog,
        normalizer=norm,
        embedder=shared_embedder,
        batch_size=batch_size,
        d0_cache=combined_d0_cache,
        synonym_table=syn_table,
    )
    agent_prog.load_snapshot_file(snap_path)
    agent_prog.set_eval_mode(True)
    t_ep0 = time.monotonic()
    pred_file_prog = out_dir / "preds" / doc_id / f"diffskill_programmatic_step{n_train}_val.jsonl"
    preds_prog, _ = engine.run(
        va_cases,
        GoldStore(gc_golds),
        agent_prog,
        eval_mem,
        pred_file_prog,
        update=False,
        workers=1,
        resume=True,
    )
    ev_wall_prog = round(time.monotonic() - t_ep0, 3)
    ev_cost_prog = _ledger_delta(prog_ledger.summary(), CostLedger().summary())
    if hasattr(llm_prog, "close"):
        llm_prog.close()

    # 3. Evaluate both arms with full primary metrics (3 core thresholds)
    arm_preds: dict[str, dict[str, Prediction]] = {
        "diffskill": preds_llm,
        "diffskill_programmatic": preds_prog,
    }
    arm_evals: dict[str, dict[str, Any]] = {}
    for arm_name, pmap in arm_preds.items():
        arm_evals[arm_name] = evaluate_predictions(
            va_cases,
            pmap,
            gc_golds,
            active_vocab_size=len(doc_vocab),
            k=5,
            core_herbs=core_by_thr["0.40"],
            core_herbs_by_threshold=core_by_thr,
            n_boot=5000,
            seed=42,
        )

    # 4. Run LLMRationaleJudge on `diffskill` (syndrome & treatment alignment)
    judge_clean: dict[str, Any] | None = None
    corr_f1_syn: dict[str, Any] | None = None
    if not args.no_llm_judge:
        j_res = _run_llm_judge_for_arm(
            doc_id,
            "diffskill",
            n_train,
            va_cases,
            preds_llm,
            gc_golds,
            out_dir=out_dir,
            mock=args.mock,
            base_url=args.base_url,
            model=args.model,
            workers=args.judge_workers,
            endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
            env_file=getattr(args, "env_file", None),
        )
        judge_clean = {jk: jv for jk, jv in j_res.items() if jk != "per_case"}
        x_f1 = {cid: arm_evals["diffskill"]["per_case"][cid]["f1@15"] for cid in group_by_cid}
        y_syn = {cid: float(j_res["per_case"][cid]["syndrome"]["score"]) for cid in group_by_cid}
        corr_f1_syn = case_level_correlation(x_f1, y_syn)

    # 5. Load reference baselines at aligned step (`ref_step`) for ΔF1@15 W/T/L & Holm contrasts
    ref_step = n_train if n_train in checkpoints else min(checkpoints, key=lambda ck: abs(ck - n_train))
    ref_evals: dict[str, dict[str, Any]] = {}
    ref_summary: dict[str, Any] = {}
    for ref_name in ("global_freq",) + STAGE9_REF_BASELINES:
        rf = (
            out_dir / "preds" / doc_id / "zero_shot_llm_val.jsonl"
            if ref_name == "zero_shot_llm"
            else out_dir / "preds" / doc_id / f"{ref_name}_step{ref_step}_val.jsonl"
        )
        rmap = _load_preds_map(rf)
        if len(rmap) == len(va_cases):
            rev = evaluate_predictions(
                va_cases,
                rmap,
                gc_golds,
                active_vocab_size=len(doc_vocab),
                k=5,
                core_herbs=core_by_thr["0.40"],
                core_herbs_by_threshold=core_by_thr,
                n_boot=5000,
                seed=42,
            )
            ref_evals[ref_name] = rev
            ref_summary[ref_name] = rev["summary"]

    vs_gf_by_arm: dict[str, Any] = {}
    if "global_freq" in ref_evals:
        gf_f1 = {cid: ref_evals["global_freq"]["per_case"][cid]["f1@15"] for cid in group_by_cid}
        for arm_name in STAGE9_ARMS:
            a_f1 = {cid: arm_evals[arm_name]["per_case"][cid]["f1@15"] for cid in group_by_cid}
            vs_gf_by_arm[arm_name] = paired_win_tie_loss(a_f1, gf_f1, group_by_cid, n_boot=5000, seed=42)

    contrast_metrics = ("p@5", "f1@5", "f1@10", "f1@15", "noncore_f1@15", "ndcg@5")
    contrasts: dict[str, Any] = {}
    for ref_name in STAGE9_REF_BASELINES:
        if ref_name not in ref_evals:
            continue
        ref_pc = ref_evals[ref_name]["per_case"]
        contrasts[f"vs_{ref_name}"] = {}
        for met in contrast_metrics:
            raw_c: dict[str, Any] = {}
            pvals: dict[str, float] = {}
            for arm_name in STAGE9_ARMS:
                res = cluster_paired_bootstrap(
                    {cid: arm_evals[arm_name]["per_case"][cid][met] for cid in group_by_cid},
                    {cid: ref_pc[cid][met] for cid in group_by_cid},
                    group_by_cid,
                    n_boot=5000,
                    seed=42,
                )
                raw_c[arm_name] = res
                pvals[arm_name] = res["p_value"]
            for arm_name, apv in holm_bonferroni(pvals).items():
                raw_c[arm_name]["p_holm"] = apv
            contrasts[f"vs_{ref_name}"][met] = raw_c

    contrasts["diffskill_vs_programmatic"] = {
        met: cluster_paired_bootstrap(
            {cid: arm_evals["diffskill"]["per_case"][cid][met] for cid in group_by_cid},
            {cid: arm_evals["diffskill_programmatic"]["per_case"][cid][met] for cid in group_by_cid},
            group_by_cid,
            n_boot=5000,
            seed=42,
        )
        for met in contrast_metrics
    }

    # 6. Top <= 5 accepted skills with full trigger/rationale/ops/in_sample/out_of_sample stats
    top_skills_raw = agent_llm.library.active_skills()[:5]
    top_accepted_skills = [
        {
            "skill_id": sk.skill_id,
            "trigger": sk.trigger.to_dict(),
            "rationale": sk.rationale.to_dict(),
            "base_formula": list(sk.base_formula),
            "ops": [op.to_dict() for op in sk.ops],
            "prototypes": list(sk.prototypes),
            "source_batch_id": int(sk.source_batch_id),
            "source_case_ids": list(sk.source_case_ids),
            "stats": sk.stats.to_dict(),
            "rendered_text": sk.render_text(include_stats=True),
        }
        for sk in top_skills_raw
    ]

    rel_snap = str(snap_path.relative_to(ROOT)).replace("\\", "/") if snap_path.is_relative_to(ROOT) else str(snap_path)
    llm_trunc = sum(1 for p in preds_llm.values() if str(p.meta.get("finish_reason", "")).strip().lower() == "length")
    llm_trig_rate = sum(1 for p in preds_llm.values() if p.meta.get("triggered_skill_ids")) / float(max(1, len(preds_llm)))
    prog_trig_rate = sum(1 for p in preds_prog.values() if p.meta.get("triggered_skill_ids")) / float(max(1, len(preds_prog)))
    prog_sec_calls = sum(1 for p in preds_prog.values() if p.meta.get("secondary_llm_called"))

    stage9_payload = {
        "doctor_id": doc_id,
        "n_train": n_train,
        "n_val": len(va_cases),
        "ref_step": ref_step,
        "batch_size": batch_size,
        "full_diffskill_executed": False,
        "opencode_disabled": getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY) == ENDPOINT_MAGPIE_WORKBUDDY,
        "d0_cache_stats": {
            "train_d0_path": str(train_d0_path.relative_to(ROOT)).replace("\\", "/") if train_d0_path.is_relative_to(ROOT) else str(train_d0_path),
            "val_d0_path": str(val_d0_path.relative_to(ROOT)).replace("\\", "/") if val_d0_path.is_relative_to(ROOT) else str(val_d0_path),
            "train_d0_loaded": train_d0_hits,
            "val_d0_loaded": val_d0_hits,
        },
        "arms": {
            "diffskill": {
                "apply_mode": "llm",
                "metrics": arm_evals["diffskill"]["summary"],
                "vs_global_freq_f1@15": vs_gf_by_arm.get("diffskill"),
                "judge": judge_clean,
                "corr_f1@15_vs_syn_score": corr_f1_syn,
                "train_meta": train_meta,
                "eval_wall_sec": ev_wall_llm,
                "eval_cost": ev_cost_llm,
                "eval_truncated_preds": llm_trunc,
                "endpoint_counts": summarize_prediction_endpoints(preds_llm),
                "triggered_case_rate": round(llm_trig_rate, 4),
                "snapshot_path": rel_snap,
            },
            "diffskill_programmatic": {
                "apply_mode": "programmatic",
                "metrics": arm_evals["diffskill_programmatic"]["summary"],
                "vs_global_freq_f1@15": vs_gf_by_arm.get("diffskill_programmatic"),
                "eval_wall_sec": ev_wall_prog,
                "eval_cost": ev_cost_prog,
                "endpoint_counts": summarize_prediction_endpoints(preds_prog),
                "secondary_llm_calls": prog_sec_calls,
                "triggered_case_rate": round(prog_trig_rate, 4),
                "snapshot_path": rel_snap,
            },
        },
        "reference_metrics": ref_summary,
        "contrasts": contrasts,
        "batch_diagnostics": list(agent_llm.batch_diagnostics),
        "top_accepted_skills": top_accepted_skills,
        "library_audit": {
            "active_skill_count": len(agent_llm.library.active_skills()),
            "pending_pool_size": len(agent_llm.library.pending_validation_pool),
            "retired_skill_count": len(agent_llm.library.retired_skills),
            "audit_counters": dict(agent_llm.library.audit_counters),
            "verifier_config": agent_llm.verifier_config.to_dict(),
        },
        "wall_sec": round(time.monotonic() - t0, 2),
    }

    tmp = s9_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stage9_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(s9_path)
    print(
        f"[Stage 9 DONE] Saved DiffSkill smoke results to {s9_path} in {stage9_payload['wall_sec']:.1f}s | "
        f"diffskill F1@15={arm_evals['diffskill']['summary']['f1@15']*100:.2f}% "
        f"NC_F1@15={arm_evals['diffskill']['summary']['noncore_f1@15']*100:.2f}% | "
        f"programmatic F1@15={arm_evals['diffskill_programmatic']['summary']['f1@15']*100:.2f}% "
        f"NC_F1@15={arm_evals['diffskill_programmatic']['summary']['noncore_f1@15']*100:.2f}% | "
        f"active_skills={len(agent_llm.library.active_skills())}",
        flush=True,
    )
    return stage9_payload


def _build_endpoint_provenance_summary(final_report: dict[str, Any]) -> dict[str, Any]:
    """Aggregate prediction endpoint provenance across stages, methods, checkpoints, and doctors."""
    totals: dict[str, int] = {}
    rows: list[dict[str, Any]] = []

    def _add(stage: str, doctor_id: str, method: str, step: int | str, ep_counts: dict[str, int]) -> None:
        if not ep_counts:
            return
        for ep, cnt in ep_counts.items():
            totals[ep] = totals.get(ep, 0) + int(cnt)
        rows.append(
            {
                "stage": stage,
                "doctor_id": doctor_id,
                "method": method,
                "step": step,
                "endpoint_counts": dict(ep_counts),
            }
        )

    for doc_id, doc_rep in (final_report.get("doctors") or {}).items():
        for step_k, ck_rep in (doc_rep.get("checkpoints") or {}).items():
            for method, m_rep in (ck_rep.get("methods") or {}).items():
                _add("core_18", doc_id, method, step_k, dict(m_rep.get("endpoint_counts") or {}))

    s6 = final_report.get("stage6_ablations") or {}
    for doc_id, drep in (s6.get("per_doctor") or {}).items():
        step_k = drep.get("step", "")
        for arm_name, arep in (drep.get("arms") or {}).items():
            _add("stage6_ablations", doc_id, arm_name, step_k, dict(arep.get("endpoint_counts") or {}))

    s7 = final_report.get("stage7_low_budget_llm") or {}
    for doc_id, drep in (s7.get("per_doctor") or {}).items():
        step_k = drep.get("base_step", "")
        for arm_name, arep in (drep.get("arms") or {}).items():
            _add("stage7_low_budget_llm", doc_id, arm_name, step_k, dict(arep.get("endpoint_counts") or {}))

    s8 = final_report.get("stage8_train_d0_drafts") or {}
    for doc_id, drep in (s8.get("per_doctor") or {}).items():
        _add("stage8_train_d0_drafts", doc_id, "zero_shot_d0_train", drep.get("n_train", ""), dict(drep.get("endpoint_counts") or {}))

    s9 = final_report.get("stage9_diffskill_smoke") or {}
    if s9 and not s9.get("skipped"):
        doc_id = str(s9.get("doctor_id", ""))
        step_k = s9.get("n_train", "")
        for arm_name, arep in (s9.get("arms") or {}).items():
            _add("stage9_diffskill_smoke", doc_id, arm_name, step_k, dict(arep.get("endpoint_counts") or {}))

    return {"totals_by_endpoint": totals, "by_stage_method_doctor": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="runs/p1_full")
    ap.add_argument("--split_manifest", default="data/gancao_emr_rskill/p1_single_doctor_splits.json")
    ap.add_argument("--doctors", default="", help="Comma-separated doctor IDs; empty = smoke_doctor")
    ap.add_argument("--checkpoints", default="100,250,500", help="Comma-separated checkpoint steps")
    ap.add_argument("--methods", default="", help="Optional comma-separated subset of evolving methods (default: all 8)")
    ap.add_argument(
        "--endpoint",
        choices=(ENDPOINT_MAGPIE_WORKBUDDY, ENDPOINT_OPENCODE_GO, ENDPOINT_AUTO_DUAL),
        default=ENDPOINT_MAGPIE_WORKBUDDY,
        help="LLM endpoint provider: magpie_workbuddy (default), opencode_go, or auto_dual",
    )
    ap.add_argument(
        "--env_file",
        default=str(DEFAULT_LLM_KEYS_ENV_FILE),
        help="Optional local .env file for OPENCODE_GO_* keys (never logged or written to artifacts)",
    )
    ap.add_argument("--base_url", default="http://127.0.0.1:3425/v1")
    ap.add_argument("--model", default="workbuddy-ai/deepseek-v4.1-flash")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--dc_curator_mode", choices=("magpie_long",), default="magpie_long")
    ap.add_argument("--dc_curator_max_tokens", type=int, default=4096)
    ap.add_argument(
        "--resume_priority",
        action="store_true",
        help="Run strictly in 9-stage budget priority order across all doctors (ACE eval -> GRPO -> ReasoningBank -> Judge -> fixed DC-Cu -> Stage 6 B1/B2 ablations -> Stage 7 low-budget LLM -> Stage 8 train d0 drafts -> Stage 9 DiffSkill 108635x100 smoke)",
    )
    ap.add_argument(
        "--max_stage",
        type=int,
        default=9,
        choices=range(1, 10),
        help="With --resume_priority, stop cleanly after completing this stage (1..9, default 9)",
    )
    ap.add_argument("--doctor_workers", type=int, default=1, help="Number of doctors to run concurrently")
    ap.add_argument("--method_workers", type=int, default=8, help="Number of evolving methods in parallel per doctor")
    ap.add_argument("--eval_workers", type=int, default=4, help="Parallel eval workers per method")
    ap.add_argument("--grpo_rollout_workers", type=int, default=4, help="Parallel rollout workers per GRPO step")
    ap.add_argument("--judge_workers", type=int, default=8, help="Parallel LLM Judge workers")
    ap.add_argument("--embedder", choices=("bge_m3_http", "qwen3", "tfidf_svd"), default="tfidf_svd")
    ap.add_argument("--embed_endpoint", default="http://127.0.0.1:18432/embed")
    ap.add_argument("--no_llm_judge", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    # Validate endpoint configuration early when live opencode_go / auto_dual is requested
    resolved_model_display = args.model
    resolved_url_display = args.base_url
    if not args.mock and args.endpoint in {ENDPOINT_OPENCODE_GO, ENDPOINT_AUTO_DUAL}:
        go_cfg = resolve_endpoint_settings(ENDPOINT_OPENCODE_GO, env_file=args.env_file)
        if not go_cfg["api_keys"]:
            raise RuntimeError("OPENCODE_GO_API_KEYS is empty; cannot start opencode_go endpoint")
        if args.endpoint == ENDPOINT_OPENCODE_GO:
            resolved_model_display = go_cfg["model"]
            resolved_url_display = go_cfg["base_url"]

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
        f"[P1] Starting run | out_dir={out_dir} | endpoint={args.endpoint} | doctors={target_doctors} | checkpoints={checkpoints} | "
        f"model={resolved_model_display} | dc_curator={args.dc_curator_mode}({args.dc_curator_max_tokens}) | "
        f"embedder={args.embedder} | doctor_workers={args.doctor_workers} | method_workers={args.method_workers} | mock={args.mock}",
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

    # Shared embedder for ReasoningBank
    if args.mock or args.embedder == "tfidf_svd":
        shared_embedder = TfidfSVDEmbedder(n_components=128)
    elif args.embedder == "bge_m3_http":
        shared_embedder = HTTPEmbedder(
            endpoint=args.embed_endpoint,
            model_name="BAAI/bge-m3",
            cache_file=out_dir / "bge_m3_embedding_cache.npz",
        )
    else:
        shared_embedder = LocalSentenceTransformerEmbedder(
            "Qwen/Qwen3-Embedding-0.6B",
            cache_file=out_dir / "qwen3_embedding_cache.npz",
        )

    # Stage 6–9 share the configured endpoint router and process-wide concurrency limits.
    shared_opencode_client = None

    final_report: dict[str, Any] = {
        "config": {
            "out_dir": str(out_dir),
            "endpoint": args.endpoint,
            "routing_mode": getattr(args, "routing_mode", "concurrent"),
            "model": resolved_model_display,
            "base_url": resolved_url_display,
            "max_tokens": args.max_tokens,
            "dc_curator_mode": args.dc_curator_mode,
            "dc_curator_max_tokens": args.dc_curator_max_tokens,
            "opencode_disabled": args.endpoint == ENDPOINT_MAGPIE_WORKBUDDY,
            "resume_priority": bool(args.resume_priority),
            "doctors": target_doctors,
            "checkpoints": checkpoints,
            "evolving_methods": evolving_list,
            "reference_methods": list(REFERENCE_METHODS),
            "embedder": shared_embedder.name,
            "mock": args.mock,
            "doctor_workers": args.doctor_workers,
            "method_workers": args.method_workers,
            "eval_workers": args.eval_workers,
            "judge_workers": args.judge_workers,
        },
        "doctors": {},
        "pooled_correlations": {},
    }

    try:
        _execute_p1_pipeline(
            args=args,
            out_dir=out_dir,
            manifest=manifest,
            target_doctors=target_doctors,
            checkpoints=checkpoints,
            evolving_list=evolving_list,
            train_by_id=train_by_id,
            val_by_id=val_by_id,
            canon_train=canon_splits["train"],
            gc_golds=gc_golds,
            norm=norm,
            shared_embedder=shared_embedder,
            shared_opencode_client=shared_opencode_client,
            final_report=final_report,
            t_global_start=t_global_start,
        )
    except (EndpointQuotaExhaustedError, DualEndpointUnavailableError) as exc:
        pause_path = _write_paused_checkpoint(
            out_dir,
            exc,
            args=args,
            target_doctors=target_doctors,
            checkpoints=checkpoints,
        )
        print(
            f"\n[P1 PAUSED — ENDPOINTS UNAVAILABLE] {exc}\n"
            f"  Cursor: {_snapshot_progress()}\n"
            f"  Saved pause checkpoint atomically to {pause_path} (all completed JSONL/snapshots/SQLite preserved).",
            flush=True,
        )
        sys.exit(42)


def _execute_p1_pipeline(
    *,
    args: argparse.Namespace,
    out_dir: Path,
    manifest: dict[str, Any],
    target_doctors: list[str],
    checkpoints: list[int],
    evolving_list: list[str],
    train_by_id: dict[str, CaseInput],
    val_by_id: dict[str, CaseInput],
    canon_train: list[CaseInput],
    gc_golds: dict[str, CaseGold],
    norm: HerbNormalizer,
    shared_embedder: Any,
    shared_opencode_client: Any,
    final_report: dict[str, Any],
    t_global_start: float,
) -> None:
    if args.resume_priority:
        print(
            "[P1 PRIORITY RESUME] Executing strictly in 9-stage budget-priority order across all doctors:\n"
            "  Stage 0: Verify/load 10 reference baselines & completed (star_rationale, expel, hypogenic, htt)\n"
            "  Stage 1: ace remaining val evals\n"
            "  Stage 2: training_free_grpo remaining train & val evals\n"
            "  Stage 3: reasoning_bank (BAAI/bge-m3) remaining train & val evals\n"
            "  Stage 4: LLMRationaleJudge for all 12 non-DC non-Oracle LLM methods\n"
            "  Stage 5: Fixed dynamic_cheatsheet (step 0 -> 500 + val evals + Judge)\n"
            f"  Stage 6: B1 (ExpeL 3-arm) & B2 (ReasoningBank 2-arm) ablations at step={max(checkpoints)} + Judge\n"
            f"  Stage 7: Low-budget LLM references (casebook_{{10,25,50}} + case_rag_k5_pool_{{10,25,50}}) at step={max(checkpoints)} (no Judge)\n"
            f"  Stage 8: Zero-shot train[:{max(checkpoints)}] d0 drafts (configured endpoint route, 0 Judge, NO DiffSkill)\n"
            f"  Stage 9: DiffSkill smoke on doctor 108635 x first {min(STAGE9_MAX_TRAIN, max(checkpoints))} train + 100 val (diffskill + diffskill_programmatic, full_diffskill_executed=False)\n",
            flush=True,
        )
        dw = 1 if args.mock else min(args.doctor_workers, len(target_doctors))

        def _pre_run_stage(stage_label: str, methods_subset: list[str]) -> None:
            active = [m for m in methods_subset if m in evolving_list]
            if not active:
                return
            _set_progress(stage=stage_label)
            print(f"\n>>> [{stage_label}] methods={active} across doctors={target_doctors}", flush=True)

            def _one_doc_methods(doc_id: str) -> None:
                d_info = manifest["doctors"][doc_id]
                tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][: max(checkpoints)]]
                va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
                for m in active:
                    _run_evolving_method_for_doctor(
                        m,
                        doc_id,
                        tr_stream,
                        va_cases,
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
                        dc_curator_mode=args.dc_curator_mode,
                        dc_curator_max_tokens=args.dc_curator_max_tokens,
                        shared_opencode_client=None,
                        endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                        env_file=getattr(args, "env_file", None),
                        grpo_rollout_workers=getattr(args, "grpo_rollout_workers", 4),
                    )

            if dw > 1:
                with ThreadPoolExecutor(max_workers=dw) as dpool:
                    for fut in [dpool.submit(_one_doc_methods, d) for d in target_doctors]:
                        fut.result()
            else:
                for d in target_doctors:
                    _one_doc_methods(d)

        # Stage 0: Ensure all 10 reference baselines & 4 completed methods exist
        _set_progress(stage="stage0_references")
        print("\n>>> [Stage 0] Verifying 10 reference baselines across all doctors", flush=True)
        for doc_id in target_doctors:
            d_info = manifest["doctors"][doc_id]
            tr_stream = [train_by_id[cid] for cid in d_info["train_case_ids"][: max(checkpoints)]]
            va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
            _run_reference_baselines_for_doctor(
                doc_id,
                tr_stream,
                va_cases,
                gc_golds,
                checkpoints,
                out_dir=out_dir,
                norm=norm,
                mock=args.mock,
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                eval_workers=max(args.eval_workers, 4) if not args.mock else 1,
                endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                env_file=getattr(args, "env_file", None),
            )
        _pre_run_stage("Stage 0b (already-done evolving)", ["star_rationale", "expel", "hypogenic", "htt"])
        max_stage = int(getattr(args, "max_stage", 9))
        # Stage 1: ACE remaining val evals
        _pre_run_stage("Stage 1 (ACE remaining val evals)", ["ace"])
        if max_stage <= 1:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 1 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        # Stage 2: Training-Free GRPO remaining train & val evals
        _pre_run_stage("Stage 2 (Training-Free GRPO)", ["training_free_grpo"])
        if max_stage <= 2:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 2 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        # Stage 3: ReasoningBank (BAAI/bge-m3) remaining train & val evals
        _pre_run_stage("Stage 3 (ReasoningBank)", ["reasoning_bank"])
        if max_stage <= 3:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 3 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return

        # Stage 4: LLMRationaleJudge for all 12 non-DC non-Oracle LLM methods BEFORE starting DC-Cu
        if not args.no_llm_judge:
            _set_progress(stage="stage4_judge_non_dc")
            non_dc_judge_arms = [
                m for m in NON_ORACLE_LLM_METHODS
                if m != "dynamic_cheatsheet" and (m in REFERENCE_METHODS or m in evolving_list)
            ]
            print(f"\n>>> [Stage 4] Running LLMRationaleJudge for {len(non_dc_judge_arms)} non-DC LLM methods", flush=True)
            for doc_id in target_doctors:
                d_info = manifest["doctors"][doc_id]
                va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
                for m in non_dc_judge_arms:
                    ck_list = [checkpoints[0]] if m == "zero_shot_llm" else checkpoints
                    for k in ck_list:
                        pf = (
                            out_dir / "preds" / doc_id / f"{m}_val.jsonl"
                            if m == "zero_shot_llm"
                            else out_dir / "preds" / doc_id / f"{m}_step{k}_val.jsonl"
                        )
                        if not pf.exists():
                            continue
                        preds_map = {
                            Prediction.from_dict(json.loads(ln)).case_id: Prediction.from_dict(json.loads(ln))
                            for ln in pf.read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        }
                        if len(preds_map) == len(va_cases):
                            j_res = _run_llm_judge_for_arm(
                                doc_id,
                                m,
                                k,
                                va_cases,
                                preds_map,
                                gc_golds,
                                out_dir=out_dir,
                                mock=args.mock,
                                base_url=args.base_url,
                                model=args.model,
                                workers=args.judge_workers,
                                endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                                env_file=getattr(args, "env_file", None),
                            )
                            print(
                                f"  [Stage4][{doc_id}][{m}@s{k}] SynEquiv={j_res['syndrome_equiv_rate']['mean']*100:.1f}% "
                                f"TrtEquiv={j_res['treatment_equiv_rate']['mean']*100:.1f}% "
                                f"wall={j_res['wall_sec']:.1f}s",
                                flush=True,
                            )
        if max_stage <= 4:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 4 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return

        # Stage 5 (LAST of core 18 methods): Fixed Dynamic Cheatsheet (step 0 -> 500 + val evals + Judge)
        _pre_run_stage("Stage 5 (Fixed Dynamic Cheatsheet)", ["dynamic_cheatsheet"])
        if not args.no_llm_judge and "dynamic_cheatsheet" in evolving_list:
            _set_progress(stage="stage5_dc_judge")
            for doc_id in target_doctors:
                d_info = manifest["doctors"][doc_id]
                va_cases = [val_by_id[cid] for cid in d_info["val_case_ids"]]
                for k in checkpoints:
                    pf = out_dir / "preds" / doc_id / f"dynamic_cheatsheet_step{k}_val.jsonl"
                    if not pf.exists():
                        continue
                    preds_map = _load_preds_map(pf)
                    if len(preds_map) == len(va_cases):
                        j_res = _run_llm_judge_for_arm(
                            doc_id,
                            "dynamic_cheatsheet",
                            k,
                            va_cases,
                            preds_map,
                            gc_golds,
                            out_dir=out_dir,
                            mock=args.mock,
                            base_url=args.base_url,
                            model=args.model,
                            workers=args.judge_workers,
                            endpoint=getattr(args, "endpoint", ENDPOINT_MAGPIE_WORKBUDDY),
                            env_file=getattr(args, "env_file", None),
                        )
                        print(
                            f"  [Stage5-Judge][{doc_id}][dynamic_cheatsheet@s{k}] "
                            f"SynEquiv={j_res['syndrome_equiv_rate']['mean']*100:.1f}% "
                            f"TrtEquiv={j_res['treatment_equiv_rate']['mean']*100:.1f}%",
                            flush=True,
                        )
        if max_stage <= 5:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 5 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        print("\n>>> [Stage 5b] Aggregating complete 18-method results & final DC-Cu Judge (before Stage 6)", flush=True)

    pooled_f1_all: dict[int, dict[str, dict[str, float]]] = {k: {} for k in checkpoints}
    pooled_syn_all: dict[int, dict[str, dict[str, float]]] = {k: {} for k in checkpoints}

    dw = 1 if args.mock else min(args.doctor_workers, len(target_doctors))
    if dw > 1:
        with ThreadPoolExecutor(max_workers=dw) as dpool:
            futs = [
                dpool.submit(
                    _run_single_doctor,
                    doc_id,
                    manifest=manifest,
                    train_by_id=train_by_id,
                    val_by_id=val_by_id,
                    canon_train=canon_train,
                    gc_golds=gc_golds,
                    checkpoints=checkpoints,
                    evolving_list=evolving_list,
                    out_dir=out_dir,
                    norm=norm,
                    shared_embedder=shared_embedder,
                    shared_opencode_client=shared_opencode_client,
                    args=args,
                )
                for doc_id in target_doctors
            ]
            for fut in as_completed(futs):
                doc_id, doc_rep, pf1, psyn = fut.result()
                final_report["doctors"][doc_id] = doc_rep
                for k in checkpoints:
                    for m, d in pf1[k].items():
                        pooled_f1_all[k].setdefault(m, {}).update(d)
                    for m, d in psyn[k].items():
                        pooled_syn_all[k].setdefault(m, {}).update(d)
    else:
        for doc_id in target_doctors:
            _, doc_rep, pf1, psyn = _run_single_doctor(
                doc_id,
                manifest=manifest,
                train_by_id=train_by_id,
                val_by_id=val_by_id,
                canon_train=canon_train,
                gc_golds=gc_golds,
                checkpoints=checkpoints,
                evolving_list=evolving_list,
                out_dir=out_dir,
                norm=norm,
                shared_embedder=shared_embedder,
                shared_opencode_client=shared_opencode_client,
                args=args,
            )
            final_report["doctors"][doc_id] = doc_rep
            for k in checkpoints:
                for m, d in pf1[k].items():
                    pooled_f1_all[k].setdefault(m, {}).update(d)
                for m, d in psyn[k].items():
                    pooled_syn_all[k].setdefault(m, {}).update(d)

    # Pooled case-level correlation (F1@15 vs Judge syndrome score across all doctors)
    for k in checkpoints:
        final_report["pooled_correlations"][str(k)] = {
            m: case_level_correlation(pooled_f1_all[k][m], pooled_syn_all[k][m])
            for m in sorted(pooled_syn_all[k])
            if m in pooled_f1_all[k]
        }

    # Stage 6 (strictly after Stage 1-5 & DC-Cu Judge): B1 (ExpeL 3-arm) & B2 (ReasoningBank 2-arm) ablations
    # Stage 7 (strictly after Stage 6): Low-budget LLM case-reading references (casebook_{10,25,50} + case_rag_k5_pool_{10,25,50}, no Judge)
    # Stage 8 (strictly after Stage 7): Zero-shot train[:max(checkpoints)] d0 draft pre-generation (NO DiffSkill run!)
    if args.resume_priority:
        max_stage = int(getattr(args, "max_stage", 9))
        pre_stage6_router = DualEndpointLLMClient.routing_snapshot()
        final_report["pre_stage6_endpoint_router"] = pre_stage6_router
        final_report["stage6_ablations"] = _run_measured_stage(
            "stage6_ablations",
            out_dir / "stage6_ablations.json",
            args=args,
            run_stage=lambda: {
                **_run_stage6_ablations(
                    target_doctors,
                    max(checkpoints),
                    manifest=manifest,
                    train_by_id=train_by_id,
                    val_by_id=val_by_id,
                    canon_train=canon_train,
                    gc_golds=gc_golds,
                    out_dir=out_dir,
                    norm=norm,
                    shared_embedder=shared_embedder,
                    args=args,
                ),
                "pre_stage6_endpoint_router": pre_stage6_router,
            },
        )
        if max_stage <= 6:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 6 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        final_report["stage7_low_budget_llm"] = _run_measured_stage(
            "stage7_low_budget_llm",
            out_dir / "stage7_low_budget_llm.json",
            args=args,
            run_stage=lambda: _run_stage7_low_budget_llm(
                target_doctors,
                max(checkpoints),
                manifest=manifest,
                train_by_id=train_by_id,
                val_by_id=val_by_id,
                canon_train=canon_train,
                gc_golds=gc_golds,
                out_dir=out_dir,
                norm=norm,
                args=args,
            ),
        )
        if max_stage <= 7:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 7 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        final_report["stage8_train_d0_drafts"] = _run_measured_stage(
            "stage8_train_d0_drafts",
            out_dir / "stage8_train_d0_drafts.json",
            args=args,
            run_stage=lambda: _run_stage8_train_d0_drafts(
                target_doctors,
                max(checkpoints),
                manifest=manifest,
                train_by_id=train_by_id,
                gc_golds=gc_golds,
                out_dir=out_dir,
                norm=norm,
                args=args,
            ),
        )
        if max_stage <= 8:
            print(f"\n[P1 STAGE STOP] Completed up to Stage 8 in {time.monotonic() - t_global_start:.1f}s", flush=True)
            return
        final_report["stage9_diffskill_smoke"] = _run_measured_stage(
            "stage9_diffskill_smoke",
            out_dir / "stage9_diffskill_smoke.json",
            args=args,
            run_stage=lambda: _run_stage9_diffskill_smoke(
                target_doctors,
                max(checkpoints),
                checkpoints,
                manifest=manifest,
                train_by_id=train_by_id,
                val_by_id=val_by_id,
                canon_train=canon_train,
                gc_golds=gc_golds,
                out_dir=out_dir,
                norm=norm,
                shared_embedder=shared_embedder,
                args=args,
            ),
        )

    final_report["endpoint_provenance"] = _build_endpoint_provenance_summary(final_report)

    if shared_opencode_client is not None:
        final_report["opencode_ledger"] = shared_opencode_client.ledger.summary()
        if hasattr(shared_opencode_client, "close"):
            shared_opencode_client.close()
    else:
        final_report["opencode_ledger"] = {"totals": {"calls": 0, "live_calls": 0, "total_tokens": 0}}

    final_report["total_wall_sec"] = round(time.monotonic() - t_global_start, 2)
    res_path = out_dir / "results.json"
    tmp = res_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(res_path)
    print(f"\n[P1 DONE] Saved full results to {res_path} in {final_report['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
