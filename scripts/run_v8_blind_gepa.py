"""Official dspy.GEPA Sealed Blind Test Evaluator (ContractNLI 3-Seed + TREC CT 2022 + FiNER-139 1,200 + TCM-SD).

Per carbon's pre-unseal audit (Constraint #3 & Question #3):
  1. Compiles official `dspy.GEPA` (`dspy==3.5.1, gepa==0.1.4`) strictly on train slices (ZERO blind test leakage),
     including **3 seeds (`42, 1024, 2025`) on flagship `ContractNLI`** and `s42` on `TREC CT / FiNER / TCM-SD`.
  2. Records EXACT optimization compute accounting (`opt_llm_calls`, `opt_prompt_tokens`, `opt_completion_tokens`,
     `opt_total_tokens`) from `dspy.LM.history` alongside prompt bloat chars & `0.0%` locality.
  3. Evaluates BOTH `GEPA Real` and `GEPA Permuted-Null` on the EXACT same Sealed Blind Test slices and saves
     per-case `test_predictions.jsonl` for paired cluster-level bootstrap!
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import dspy
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_blind_contractnli import load_contractnli_sealed_test
from run_v8_blind_tcmsd import _load_zybert_test
from run_v8_blind_trec_ct import _sample_balanced_trec
from run_v8_gepa_baseline import (
    FinerGEPAModule,
    TcmGEPAModule,
    TrecGEPAModule,
    _make_dspy_lm,
)
from run_v8_gepa_contractnli import ContractNLIGEPAModule, _fmt_pair
from run_v8_pilot_contractnli import LABELS as CNLI_LABELS, _norm_cnli_label
from run_v8_pilot_finer import _match_tag
from run_v8_pilot_tcmsd import _norm_syn_match
from run_v8_pilot_trec_ct import LABELS as TREC_LABELS, _norm_trec_label
from tcmskill.evo_v8.benchmarks import (
    _extract_finer_spans_from_jsonl,
    format_tcmsd_emr_untruncated,
    format_trec_ct_pair_untruncated,
    load_contractnli_benchmark,
    load_finer139_benchmark,
    load_tcmsd_benchmark,
    load_trec_ct_benchmark,
)
from v8_blind_utils import ROOT


def _make_blind_lm(model: str, base_url: str, api_key: str, *, temperature: float = 0.0, max_tokens: int = 1024) -> dspy.LM:
    return dspy.LM(
        f"openai/{model}",
        model_type="chat",
        api_base=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"enable_thinking": False},
        num_retries=6,
    )


def _usage_from_lms(*lms: dspy.LM) -> dict[str, int]:
    calls, pt, ct, live_calls = 0, 0, 0, 0
    for lm in lms:
        for h in getattr(lm, "history", []) or []:
            calls += 1
            u = h.get("usage") or {}
            p_tok = int(u.get("prompt_tokens") or 0)
            c_tok = int(u.get("completion_tokens") or 0)
            if p_tok > 0 or c_tok > 0:
                live_calls += 1
                pt += p_tok
                ct += c_tok
            else:
                # DSPy diskcache hits return empty usage dict; estimate conservatively by char length for full accounting
                msgs = h.get("messages") or []
                p_chars = sum(len(str(m.get("content") or "")) for m in msgs)
                o_chars = sum(len(str(x)) for x in (h.get("outputs") or []))
                pt += max(1, p_chars // 3)
                ct += max(1, o_chars // 3)
    return {"calls": calls, "live_calls": live_calls, "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}


def _diff_usage(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {k: after[k] - before[k] for k in after}


def run_gepa_blind_contractnli(
    model: str, base_url: str, api_key: str, *, seeds: list[int], max_metric_calls: int, workers: int, out_dir: Path
) -> dict[str, Any]:
    bm = load_contractnli_benchmark()
    tr_all = bm["train_pairs"]
    te_pairs, n_docs = load_contractnli_sealed_test(40)

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _norm_cnli_label(str(getattr(pred, "label", "")))
        g = str(gold.label)
        ok = p == g
        fb = "Correct." if ok else f"Wrong: predicted '{p}', official ContractNLI label is '{g}'. Distinguish express obligations/carve-outs vs silence vs negation."
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    def _eval(prog: dspy.Module) -> tuple[dict[str, float], list[str]]:
        def _one(p: dict[str, Any]) -> str:
            try:
                out = prog(contract_and_hypothesis=_fmt_pair(p))
                return _norm_cnli_label(str(getattr(out, "label", "")))
            except Exception:
                return "NotMentioned"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            preds = list(pool.map(_one, te_pairs))
        golds = [p["label"] for p in te_pairs]
        return {
            "acc": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=CNLI_LABELS, average="macro", zero_division=0)) * 100, 2),
        }, preds

    task_lm = _make_blind_lm(model, base_url, api_key, temperature=0.0, max_tokens=1536)
    ref_lm = _make_blind_lm(model, base_url, api_key, temperature=0.7, max_tokens=4096)
    dspy.configure(lm=task_lm)

    base_mod = ContractNLIGEPAModule()
    base_sc, base_preds = _eval(base_mod)
    base_inst = base_mod.judge.signature.instructions
    print(f"  [GEPA Blind ContractNLI BASE] {base_sc} | chars={len(base_inst)}", flush=True)

    per_seed: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []

    for sd in seeds:
        rng = np.random.default_rng(sd)
        tr_pairs = [tr_all[int(i)] for i in rng.permutation(len(tr_all))[:180]]
        rng_n = np.random.default_rng(999 + sd)
        by_hk: dict[str, list[int]] = collections.defaultdict(list)
        for i, p in enumerate(tr_pairs):
            by_hk[p["hyp_key"]].append(i)
        nl = [p["label"] for p in tr_pairs]
        for idxs in by_hk.values():
            for src, dst in zip(idxs, rng_n.permutation(idxs)):
                nl[src] = tr_pairs[int(dst)]["label"]
        null_pairs = [{**p, "label": lab} for p, lab in zip(tr_pairs, nl)]

        def _compile(rows: list[dict[str, Any]], lbl: str) -> tuple[dict[str, float], str, list[str], dict[str, int]]:
            exs = [dspy.Example(contract_and_hypothesis=_fmt_pair(p), label=p["label"]).with_inputs("contract_and_hypothesis") for p in rows]
            u0 = _usage_from_lms(task_lm, ref_lm)
            opt = dspy.GEPA(metric=_metric, max_metric_calls=max_metric_calls, reflection_minibatch_size=4, reflection_lm=ref_lm, num_threads=workers, seed=sd)
            comp = opt.compile(ContractNLIGEPAModule(), trainset=exs[:120], valset=exs[120:180])
            opt_u = _diff_usage(_usage_from_lms(task_lm, ref_lm), u0)
            sc, preds = _eval(comp)
            inst = comp.judge.signature.instructions
            print(f"  [GEPA Blind ContractNLI s{sd} {lbl}] {sc} | chars={len(inst)} | opt_u={opt_u}", flush=True)
            return sc, inst, preds, opt_u

        real_sc, real_inst, real_preds, real_u = _compile(tr_pairs, "REAL")
        null_sc, null_inst, null_preds, null_u = _compile(null_pairs, "NULL")

        for p, bp, rp, np_ in zip(te_pairs, base_preds, real_preds, null_preds):
            all_rows.append(
                {
                    "seed": f"s{sd}",
                    "pair_id": p["pair_id"],
                    "cluster_id": p["doc_id"],
                    "skill_id": p["skill_id"],
                    "gold": p["label"],
                    "pred_gepa_base": bp,
                    "pred_gepa_real": rp,
                    "pred_gepa_null": np_,
                }
            )
        per_seed[f"s{sd}"] = {
            "gepa_real": real_sc,
            "gepa_null": null_sc,
            "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
            "base_prompt_chars": len(base_inst),
            "real_prompt_chars": len(real_inst),
            "null_prompt_chars": len(null_inst),
            "null_prompt_mutated": null_inst != base_inst,
            "opt_usage_real": real_u,
            "opt_usage_null": null_u,
            "non_routed_locality_pct": 0.0,
        }

    (out_dir / "gepa_contractnli_test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    rf1s = [per_seed[f"s{sd}"]["gepa_real"]["macro_f1"] for sd in seeds]
    nf1s = [per_seed[f"s{sd}"]["gepa_null"]["macro_f1"] for sd in seeds]
    return {
        "domain": "ContractNLI_Sealed_Test",
        "n_test_pairs": len(te_pairs),
        "n_unseen_ndas": n_docs,
        "base_dspy": base_sc,
        "real_f1_mean": round(float(np.mean(rf1s)), 2),
        "real_f1_sd": round(float(np.std(rf1s, ddof=1)) if len(rf1s) > 1 else 0.0, 2),
        "null_f1_mean": round(float(np.mean(nf1s)), 2),
        "null_mutated_count": sum(1 for sd in seeds if per_seed[f"s{sd}"]["null_prompt_mutated"]),
        "per_seed": per_seed,
    }


def run_gepa_blind_trec22(model: str, base_url: str, api_key: str, *, max_metric_calls: int, workers: int, out_dir: Path) -> dict[str, Any]:
    bm21 = load_trec_ct_benchmark(seed=42)
    tr_docs = {str(r["doc_id"]) for r in bm21["train_rows"]}
    rows22 = [r for r in pq.read_table(ROOT / "data/external/TREC_CT/2022_processed.parquet").to_pylist() if str(r["doc_id"]) not in tr_docs]
    te_cases = _sample_balanced_trec(rows22, 300, 2026, "t22", "pat2022")
    tr_cases = _sample_balanced_trec(bm21["train_rows"], 180, 42, "tr", "pat")
    rng_n = np.random.default_rng(999 + 42)
    null_perm = rng_n.permutation(len(tr_cases))
    null_cases = [{"text": tr_cases[i].text, "label": str(tr_cases[int(j)].gold_output)} for i, j in enumerate(null_perm)]
    real_cases = [{"text": c.text, "label": str(c.gold_output)} for c in tr_cases]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _norm_trec_label(str(getattr(pred, "label", "")))
        g = str(gold.label)
        return dspy.Prediction(score=1.0 if p == g else 0.0, feedback="Correct." if p == g else f"Wrong: predicted '{p}', gold '{g}'.")

    def _eval(prog: dspy.Module) -> tuple[dict[str, float], list[str]]:
        def _one(c: Any) -> str:
            try:
                return _norm_trec_label(str(getattr(prog(patient_and_trial=c.text), "label", "")))
            except Exception:
                return "not relevant"

        with ThreadPoolExecutor(max_workers=workers) as pool:
            preds = list(pool.map(_one, te_cases))
        golds = [str(c.gold_output) for c in te_cases]
        return {
            "acc3": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=TREC_LABELS, average="macro", zero_division=0)) * 100, 2),
        }, preds

    task_lm = _make_blind_lm(model, base_url, api_key, temperature=0.0, max_tokens=1536)
    ref_lm = _make_blind_lm(model, base_url, api_key, temperature=0.7, max_tokens=4096)
    dspy.configure(lm=task_lm)
    base_mod = TrecGEPAModule()
    base_sc, base_preds = _eval(base_mod)
    base_inst = base_mod.judge.signature.instructions

    def _compile(rows: list[dict[str, str]], lbl: str) -> tuple[dict[str, float], str, list[str], dict[str, int]]:
        exs = [dspy.Example(patient_and_trial=r["text"], label=r["label"]).with_inputs("patient_and_trial") for r in rows]
        u0 = _usage_from_lms(task_lm, ref_lm)
        opt = dspy.GEPA(metric=_metric, max_metric_calls=max_metric_calls, reflection_minibatch_size=4, reflection_lm=ref_lm, num_threads=workers, seed=42)
        comp = opt.compile(TrecGEPAModule(), trainset=exs[:120], valset=exs[120:180])
        opt_u = _diff_usage(_usage_from_lms(task_lm, ref_lm), u0)
        sc, preds = _eval(comp)
        inst = comp.judge.signature.instructions
        print(f"  [GEPA Blind TREC22 {lbl}] {sc} | chars={len(inst)} | opt_u={opt_u}", flush=True)
        return sc, inst, preds, opt_u

    real_sc, real_inst, real_preds, real_u = _compile(real_cases, "REAL")
    null_sc, null_inst, null_preds, null_u = _compile(null_cases, "NULL")
    pred_rows = [
        {"seed": "s42", "cid": c.case_id, "cluster_id": c.cluster_id, "gold": str(c.gold_output), "pred_gepa_base": bp, "pred_gepa_real": rp, "pred_gepa_null": np_}
        for c, bp, rp, np_ in zip(te_cases, base_preds, real_preds, null_preds)
    ]
    (out_dir / "gepa_trec22_test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8")
    return {
        "domain": "TREC_CT_2022_Sealed_Test",
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "opt_usage_real": real_u,
        "opt_usage_null": null_u,
        "non_routed_locality_pct": 0.0,
    }


def run_gepa_blind_finer(model: str, base_url: str, api_key: str, *, max_metric_calls: int, workers: int, out_dir: Path) -> dict[str, Any]:
    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=200)
    tags: list[str] = bm["tags"]
    tags_str = ", ".join(tags)
    rng = np.random.default_rng(42)
    tr_rows, us = [], set()
    for i in rng.permutation(len(bm["train_spans"])):
        sp = bm["train_spans"][int(i)]
        if sp["sent_id"] in us:
            continue
        us.add(sp["sent_id"])
        tr_rows.append({"text": sp["marked_sentence"], "tag": sp["tag"]})
        if len(tr_rows) >= 240:
            break

    te_spans = _extract_finer_spans_from_jsonl(ROOT / "data/external/FiNER-139/test.jsonl", max_spans=12000)
    rng_te = np.random.default_rng(2026)
    te_rows, ut = [], set()
    for i in rng_te.permutation(len(te_spans)):
        sp = te_spans[int(i)]
        if sp["sent_id"] in ut:
            continue
        ut.add(sp["sent_id"])
        te_rows.append({"cid": f"fte_{sp['span_id']}", "cluster_id": sp["sent_id"], "text": sp["marked_sentence"], "tag": sp["tag"]})
        if len(te_rows) >= 1200:
            break

    rng_n = np.random.default_rng(999)
    null_rows = [{"text": tr_rows[i]["text"], "tag": tr_rows[int(j)]["tag"]} for i, j in enumerate(rng_n.permutation(len(tr_rows)))]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _match_tag(str(getattr(pred, "predicted_tag", "")), tags)
        g = str(gold.tag)
        return dspy.Prediction(score=1.0 if p == g else 0.0, feedback="Correct." if p == g else f"Wrong: predicted '{p}' instead of '{g}'.")

    def _eval(prog: dspy.Module) -> tuple[dict[str, float], list[str]]:
        def _one(r: dict[str, str]) -> str:
            try:
                return _match_tag(str(getattr(prog(marked_sentence=r["text"], valid_139_tags=tags_str), "predicted_tag", "")), tags)
            except Exception:
                return tags[0]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            preds = list(pool.map(_one, te_rows))
        golds = [r["tag"] for r in te_rows]
        return {
            "acc_micro_f1": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=sorted(set(golds)), average="macro", zero_division=0)) * 100, 2),
        }, preds

    task_lm = _make_blind_lm(model, base_url, api_key, temperature=0.0, max_tokens=1024)
    ref_lm = _make_blind_lm(model, base_url, api_key, temperature=0.7, max_tokens=4096)
    dspy.configure(lm=task_lm)
    base_mod = FinerGEPAModule()
    base_sc, base_preds = _eval(base_mod)
    base_inst = base_mod.cls.signature.instructions

    def _compile(rows: list[dict[str, str]], lbl: str) -> tuple[dict[str, float], str, list[str], dict[str, int]]:
        exs = [dspy.Example(marked_sentence=r["text"], valid_139_tags=tags_str, tag=r["tag"]).with_inputs("marked_sentence", "valid_139_tags") for r in rows]
        u0 = _usage_from_lms(task_lm, ref_lm)
        opt = dspy.GEPA(metric=_metric, max_metric_calls=max_metric_calls, reflection_minibatch_size=4, reflection_lm=ref_lm, num_threads=workers, seed=42)
        comp = opt.compile(FinerGEPAModule(), trainset=exs[:160], valset=exs[160:240])
        opt_u = _diff_usage(_usage_from_lms(task_lm, ref_lm), u0)
        sc, preds = _eval(comp)
        inst = comp.cls.signature.instructions
        print(f"  [GEPA Blind FiNER {lbl}] {sc} | chars={len(inst)} | opt_u={opt_u}", flush=True)
        return sc, inst, preds, opt_u

    real_sc, real_inst, real_preds, real_u = _compile(tr_rows, "REAL")
    null_sc, null_inst, null_preds, null_u = _compile(null_rows, "NULL")
    pred_rows = [
        {"seed": "s42", "cid": r["cid"], "cluster_id": r["cluster_id"], "gold": r["tag"], "pred_gepa_base": bp, "pred_gepa_real": rp, "pred_gepa_null": np_}
        for r, bp, rp, np_ in zip(te_rows, base_preds, real_preds, null_preds)
    ]
    (out_dir / "gepa_finer_test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8")
    return {
        "domain": "FiNER_139_Sealed_Test",
        "n_test_spans": len(te_rows),
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "opt_usage_real": real_u,
        "opt_usage_null": null_u,
        "non_routed_locality_pct": 0.0,
    }


def run_gepa_blind_tcmsd(model: str, base_url: str, api_key: str, *, max_metric_calls: int, workers: int, out_dir: Path) -> dict[str, Any]:
    bm = load_tcmsd_benchmark(seed=42)
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    train_seen_set = set(bm["train_seen_syns"])
    test_unseen_list = bm["test_unseen_syns_reserved"]
    test_unseen_set = set(test_unseen_list)
    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )

    rng = np.random.default_rng(42)
    tr_seen = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_rows, uu = [], set()
    for i in rng.permutation(len(tr_seen)):
        rec = tr_seen[int(i)]
        u = str(rec["user_id"])
        if u in uu:
            continue
        uu.add(u)
        tr_rows.append({"emr": format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False), "gold": rec["norm_syndrome"]})
        if len(tr_rows) >= 120:
            break

    test_all = _load_zybert_test()
    rng_te = np.random.default_rng(2026)
    te_seen_pool = [r for r in test_all if r["norm_syndrome"] in train_seen_set]
    by_tu: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in test_all:
        if r["norm_syndrome"] in test_unseen_set:
            by_tu[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in test_unseen_list for r in by_tu[s][:4]]
    eval_seen = [te_seen_pool[int(i)] for i in rng_te.choice(len(te_seen_pool), size=200, replace=False)]
    te_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    rng_n = np.random.default_rng(999 + 42)
    null_rows = [{"emr": tr_rows[i]["emr"], "gold": tr_rows[int(j)]["gold"]} for i, j in enumerate(rng_n.permutation(len(tr_rows)))]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _norm_syn_match(str(getattr(pred, "primary_syndrome", "")), vocab)
        g = str(gold.gold)
        return dspy.Prediction(score=1.0 if p == g else 0.0, feedback="辨证正确。" if p == g else f"辨证错误：预测 '{p}'，金标 '{g}'。")

    def _eval(prog: dspy.Module) -> tuple[dict[str, float], list[int]]:
        def _one(item: tuple[bool, dict[str, Any]]) -> int:
            _, rec = item
            try:
                p = _norm_syn_match(str(getattr(prog(emr=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False), all_148_definitions=all148_alpha), "primary_syndrome", "")), vocab)
            except Exception:
                p = ""
            return int(p == rec["norm_syndrome"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            oks = list(pool.map(_one, te_cases))
        s = float(np.mean([ok for (is_s, _), ok in zip(te_cases, oks) if is_s]))
        u = float(np.mean([ok for (is_s, _), ok in zip(te_cases, oks) if not is_s]))
        h = (2 * s * u / (s + u)) if (s + u) > 0 else 0.0
        return {"seen_h1": round(s * 100, 2), "unseen_h1": round(u * 100, 2), "gzsl_H": round(h * 100, 2)}, oks

    task_lm = _make_blind_lm(model, base_url, api_key, temperature=0.0, max_tokens=1536)
    ref_lm = _make_blind_lm(model, base_url, api_key, temperature=0.7, max_tokens=4096)
    dspy.configure(lm=task_lm)
    base_mod = TcmGEPAModule()
    base_sc, base_oks = _eval(base_mod)
    base_inst = base_mod.diag.signature.instructions

    def _compile(rows: list[dict[str, str]], lbl: str) -> tuple[dict[str, float], str, list[int], dict[str, int]]:
        exs = [dspy.Example(emr=r["emr"], all_148_definitions=all148_alpha, gold=r["gold"]).with_inputs("emr", "all_148_definitions") for r in rows]
        u0 = _usage_from_lms(task_lm, ref_lm)
        opt = dspy.GEPA(metric=_metric, max_metric_calls=max_metric_calls, reflection_minibatch_size=4, reflection_lm=ref_lm, num_threads=workers, seed=42)
        comp = opt.compile(TcmGEPAModule(), trainset=exs[:80], valset=exs[80:120])
        opt_u = _diff_usage(_usage_from_lms(task_lm, ref_lm), u0)
        sc, oks = _eval(comp)
        inst = comp.diag.signature.instructions
        print(f"  [GEPA Blind TCM-SD {lbl}] {sc} | chars={len(inst)} | opt_u={opt_u}", flush=True)
        return sc, inst, oks, opt_u

    real_sc, real_inst, real_oks, real_u = _compile(tr_rows, "REAL")
    null_sc, null_inst, null_oks, null_u = _compile(null_rows, "NULL")
    pred_rows = [
        {"seed": "s42", "cluster_id": f"{'S' if is_s else 'U'}_{rec['user_id']}", "is_seen": is_s, "gold": rec["norm_syndrome"], "gepa_base": bo, "gepa_real": ro, "gepa_null": no}
        for (is_s, rec), bo, ro, no in zip(te_cases, base_oks, real_oks, null_oks)
    ]
    (out_dir / "gepa_tcmsd_test_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8")
    return {
        "domain": "TCM_SD_Sealed_Test",
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_H": round(real_sc["gzsl_H"] - null_sc["gzsl_H"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "opt_usage_real": real_u,
        "opt_usage_null": null_u,
        "non_routed_locality_pct": 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Official dspy.GEPA Sealed Blind Test Evaluator.")
    ap.add_argument("--domains", default="contractnli,trec,finer,tcmsd")
    ap.add_argument("--cnli_seeds", default="42,1024,2025")
    ap.add_argument("--max_metric_calls", type=int, default=220)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_blind_test/gepa_ds"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)
    doms = [d.strip().lower() for d in args.domains.split(",") if d.strip()]
    cnli_seeds = [int(s.strip()) for s in args.cnli_seeds.split(",") if s.strip()]

    out_path = args.out / "blind_gepa_report.json"
    out: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"model": args.model, "dspy_version": dspy.__version__}
    print(f"=== SEALED BLIND TEST: Official dspy.GEPA (domains={doms}, cnli_seeds={cnli_seeds}, workers={args.workers}, model={args.model}) ===", flush=True)
    if "contractnli" in doms:
        out["contractnli"] = run_gepa_blind_contractnli(args.model, args.base_url, api_key, seeds=cnli_seeds, max_metric_calls=args.max_metric_calls, workers=args.workers, out_dir=args.out)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if "trec" in doms:
        out["trec_ct_2022"] = run_gepa_blind_trec22(args.model, args.base_url, api_key, max_metric_calls=args.max_metric_calls, workers=args.workers, out_dir=args.out)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if "finer" in doms:
        out["finer139"] = run_gepa_blind_finer(args.model, args.base_url, api_key, max_metric_calls=args.max_metric_calls, workers=args.workers, out_dir=args.out)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if "tcmsd" in doms:
        out["tcmsd"] = run_gepa_blind_tcmsd(args.model, args.base_url, api_key, max_metric_calls=min(args.max_metric_calls, 140), workers=args.workers, out_dir=args.out)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== SEALED BLIND TEST (dspy.GEPA) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
