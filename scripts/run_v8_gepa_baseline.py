"""Official dspy.GEPA Baseline Across TREC CT, TCM-SD, and FiNER-139 (Real + Permuted-Null + Locality).

Uses official `dspy.GEPA` (DSPy 3.5.1 + gepa 0.1.4) with textual `GEPAFeedbackMetric`,
same backbone (`deepseek-v4.1-flash`, `enable_thinking=False`), same training stream slices
(NO dev or sealed test leakage!), and measures:
  1. Real-Stream Dev Performance (`Macro-F1 / Acc / GZSL H`)
  2. Permuted-Label Null Stream (`True Label-Driven Evolution Gain = Real - Null` + bogus prompt mutation check)
  3. Evolved Instruction Bloat & Non-Routed Locality (`0%` for shared global predictor prompt vs our `100%`)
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
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_pilot_finer import _match_tag
from run_v8_pilot_tcmsd import _norm_syn_match
from run_v8_pilot_trec_ct import LABELS as TREC_LABELS, _norm_trec_label
from tcmskill.evo_v8.benchmarks import (
    format_tcmsd_emr_untruncated,
    format_trec_ct_pair_untruncated,
    load_finer139_benchmark,
    load_tcmsd_benchmark,
    load_trec_ct_benchmark,
)


def _make_dspy_lm(model: str, base_url: str, api_key: str, *, temperature: float = 0.0, max_tokens: int = 256) -> dspy.LM:
    return dspy.LM(
        f"openai/{model}",
        api_base=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body={"enable_thinking": False},
        num_retries=8,
    )


# ---------------------------------------------------------------------------
# 1. TREC Clinical Trials 2021 (Official 2-Stage Modular dspy.GEPA)
# ---------------------------------------------------------------------------
class TrecEligibilitySig(dspy.Signature):
    """Evaluate a patient vignette against ClinicalTrials.gov eligibility criteria and classify strictly into
    'not relevant', 'possibly relevant', or 'definitely relevant'."""

    patient_and_trial: str = dspy.InputField(desc="Full patient vignette and trial eligibility criteria")
    criterion_analysis: str = dspy.OutputField(desc="Concise audit of diagnosis, stage, prior therapy, exclusions, and missing info")
    label: str = dspy.OutputField(desc="Exactly one of: not relevant | possibly relevant | definitely relevant")


class TrecGEPAModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.judge = dspy.Predict(TrecEligibilitySig)

    def forward(self, patient_and_trial: str) -> dspy.Prediction:
        return self.judge(patient_and_trial=patient_and_trial)


def run_gepa_trec(model: str, base_url: str, api_key: str, *, max_metric_calls: int, num_threads: int) -> dict[str, Any]:
    bm = load_trec_ct_benchmark(seed=42)

    def _sample_bal(rows: list[dict[str, Any]], n_tot: int, seed_s: int) -> list[dict[str, str]]:
        rng_s = np.random.default_rng(seed_s)
        by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            by_l[str(r["Label"]).strip().lower()].append(r)
        picked: list[dict[str, Any]] = []
        for lbl in TREC_LABELS:
            pool = by_l[lbl]
            idxs = rng_s.choice(len(pool), size=min(n_tot // 3, len(pool)), replace=False)
            picked.extend(pool[int(i)] for i in idxs)
        perm = rng_s.permutation(len(picked))
        return [{"text": format_trec_ct_pair_untruncated(picked[int(i)]), "label": str(picked[int(i)]["Label"]).strip().lower()} for i in perm]

    tr_rows = _sample_bal(bm["train_rows"], 180, 42)
    dv_rows = _sample_bal(bm["dev_rows"], 150, 1024)
    rng_n = np.random.default_rng(999 + 42)
    null_perm = rng_n.permutation(len(tr_rows))
    null_rows = [{"text": tr_rows[i]["text"], "label": tr_rows[int(j)]["label"]} for i, j in enumerate(null_perm)]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _norm_trec_label(str(getattr(pred, "label", "")))
        g = str(gold.label)
        ok = p == g
        fb = "Correct." if ok else f"Wrong: predicted '{p}' but official TREC label is '{g}'. Calibrate eligibility vs exclusion/missing-info boundary."
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    def _eval_prog(prog: dspy.Module) -> dict[str, float]:
        def _one(r: dict[str, str]) -> str:
            try:
                out = prog(patient_and_trial=r["text"])
                return _norm_trec_label(str(getattr(out, "label", "")))
            except Exception:
                return "not relevant"

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            preds = list(pool.map(_one, dv_rows))
        golds = [r["label"] for r in dv_rows]
        return {
            "acc3": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=TREC_LABELS, average="macro", zero_division=0)) * 100, 2),
        }

    task_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.0, max_tokens=1024)
    ref_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.7, max_tokens=2048)
    dspy.configure(lm=task_lm)

    base_mod = TrecGEPAModule()
    base_sc = _eval_prog(base_mod)
    base_inst = base_mod.judge.signature.instructions

    def _compile_stream(rows: list[dict[str, str]], label: str) -> tuple[dict[str, float], str]:
        exs = [dspy.Example(patient_and_trial=r["text"], label=r["label"]).with_inputs("patient_and_trial") for r in rows]
        tr_ex, va_ex = exs[:120], exs[120:180]
        opt = dspy.GEPA(
            metric=_metric,
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=4,
            reflection_lm=ref_lm,
            num_threads=num_threads,
            seed=42,
        )
        compiled = opt.compile(TrecGEPAModule(), trainset=tr_ex, valset=va_ex)
        sc = _eval_prog(compiled)
        inst = compiled.judge.signature.instructions
        print(f"  [GEPA TREC {label}] {sc} | prompt_chars={len(inst)} (base={len(base_inst)})", flush=True)
        return sc, inst

    real_sc, real_inst = _compile_stream(tr_rows, "REAL")
    null_sc, null_inst = _compile_stream(null_rows, "NULL")
    return {
        "domain": "TREC_CT_2021",
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "non_routed_locality_pct": 0.0,  # Global shared module instruction affects 100% of cases
        "real_instruction_preview": real_inst[:400],
        "null_instruction_preview": null_inst[:400],
    }


# ---------------------------------------------------------------------------
# 2. FiNER-139 (Official dspy.GEPA on 139 US-GAAP XBRL Tags)
# ---------------------------------------------------------------------------
class FinerTagSig(dspy.Signature):
    """Classify the bracketed [[ numeric span ]] in an SEC 10-K/10-Q sentence into its exact US-GAAP XBRL tag
    from the valid_139_tags list."""

    marked_sentence: str = dspy.InputField(desc="Full SEC sentence with target numeric span in [[ ... ]]")
    valid_139_tags: str = dspy.InputField(desc="Comma-separated list of all 139 valid US-GAAP XBRL tags")
    predicted_tag: str = dspy.OutputField(desc="Single exact tag name from valid_139_tags")


class FinerGEPAModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cls = dspy.Predict(FinerTagSig)

    def forward(self, marked_sentence: str, valid_139_tags: str) -> dspy.Prediction:
        return self.cls(marked_sentence=marked_sentence, valid_139_tags=valid_139_tags)


def run_gepa_finer(model: str, base_url: str, api_key: str, *, max_metric_calls: int, num_threads: int) -> dict[str, Any]:
    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=2500)
    tags: list[str] = bm["tags"]
    tags_str = ", ".join(tags)
    rng = np.random.default_rng(42)
    tr_perm = rng.permutation(len(bm["train_spans"]))
    tr_rows, used_s = [], set()
    for i in tr_perm:
        sp = bm["train_spans"][int(i)]
        if sp["sent_id"] in used_s:
            continue
        used_s.add(sp["sent_id"])
        tr_rows.append({"text": sp["marked_sentence"], "tag": sp["tag"]})
        if len(tr_rows) >= 240:
            break
    va_perm = rng.permutation(len(bm["val_spans"]))
    dv_rows, used_v = [], set()
    for i in va_perm:
        sp = bm["val_spans"][int(i)]
        if sp["sent_id"] in used_v:
            continue
        used_v.add(sp["sent_id"])
        dv_rows.append({"text": sp["marked_sentence"], "tag": sp["tag"]})
        if len(dv_rows) >= 400:
            break

    rng_n = np.random.default_rng(999)
    n_perm = rng_n.permutation(len(tr_rows))
    null_rows = [{"text": tr_rows[i]["text"], "tag": tr_rows[int(j)]["tag"]} for i, j in enumerate(n_perm)]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _match_tag(str(getattr(pred, "predicted_tag", "")), tags)
        g = str(gold.tag)
        ok = p == g
        fb = "Correct." if ok else f"Wrong: predicted '{p}' instead of '{g}'. Distinguish subtle US-GAAP accounting definitions."
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    def _eval_prog(prog: dspy.Module) -> dict[str, float]:
        def _one(r: dict[str, str]) -> str:
            try:
                out = prog(marked_sentence=r["text"], valid_139_tags=tags_str)
                return _match_tag(str(getattr(out, "predicted_tag", "")), tags)
            except Exception:
                return tags[0]

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            preds = list(pool.map(_one, dv_rows))
        golds = [r["tag"] for r in dv_rows]
        present = sorted(set(golds))
        return {
            "acc": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=present, average="macro", zero_division=0)) * 100, 2),
        }

    task_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.0, max_tokens=512)
    ref_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.7, max_tokens=2048)
    dspy.configure(lm=task_lm)
    base_mod = FinerGEPAModule()
    base_sc = _eval_prog(base_mod)
    base_inst = base_mod.cls.signature.instructions

    def _compile(rows: list[dict[str, str]], lbl: str) -> tuple[dict[str, float], str]:
        exs = [dspy.Example(marked_sentence=r["text"], valid_139_tags=tags_str, tag=r["tag"]).with_inputs("marked_sentence", "valid_139_tags") for r in rows]
        opt = dspy.GEPA(
            metric=_metric,
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=4,
            reflection_lm=ref_lm,
            num_threads=num_threads,
            seed=42,
        )
        comp = opt.compile(FinerGEPAModule(), trainset=exs[:160], valset=exs[160:240])
        sc = _eval_prog(comp)
        inst = comp.cls.signature.instructions
        print(f"  [GEPA FiNER {lbl}] {sc} | prompt_chars={len(inst)} (base={len(base_inst)})", flush=True)
        return sc, inst

    real_sc, real_inst = _compile(tr_rows, "REAL")
    null_sc, null_inst = _compile(null_rows, "NULL")
    return {
        "domain": "FiNER_139",
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "non_routed_locality_pct": 0.0,
        "real_instruction_preview": real_inst[:400],
        "null_instruction_preview": null_inst[:400],
    }


# ---------------------------------------------------------------------------
# 3. TCM-SD (Official 2-Stage Modular dspy.GEPA on 148 Syndromes GZSL)
# ---------------------------------------------------------------------------
class TcmSyndromeSig(dspy.Signature):
    """Given an untruncated TCM inpatient EMR and all 148 standard syndrome definitions (alphabetical order),
    first identify key TCM syndrome elements (病位/病性证素), then output the single most accurate standard syndrome name."""

    emr: str = dspy.InputField(desc="Full untruncated TCM inpatient EMR")
    all_148_definitions: str = dspy.InputField(desc="All 148 national standard TCM syndrome definitions")
    syndrome_elements: str = dspy.OutputField(desc="Key atomic location & nature syndrome elements")
    primary_syndrome: str = dspy.OutputField(desc="Exact standard syndrome name from the 148 definitions")


class TcmGEPAModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.diag = dspy.Predict(TcmSyndromeSig)

    def forward(self, emr: str, all_148_definitions: str) -> dspy.Prediction:
        return self.diag(emr=emr, all_148_definitions=all_148_definitions)


def run_gepa_tcmsd(model: str, base_url: str, api_key: str, *, max_metric_calls: int, num_threads: int) -> dict[str, Any]:
    bm = load_tcmsd_benchmark(seed=42)
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    train_seen_set = set(bm["train_seen_syns"])
    dev_unseen_list = bm["dev_unseen_syns"]
    dev_unseen_set = set(dev_unseen_list)
    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )

    rng = np.random.default_rng(42)
    tr_seen = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_perm = rng.permutation(len(tr_seen))
    tr_rows, used_u = [], set()
    for i in tr_perm:
        rec = tr_seen[int(i)]
        u = str(rec["user_id"])
        if u in used_u:
            continue
        used_u.add(u)
        tr_rows.append({"emr": format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False), "gold": rec["norm_syndrome"]})
        if len(tr_rows) >= 120:
            break

    rng_ev = np.random.default_rng(42)
    dv_seen_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set]
    by_us: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_all"]:
        if r["norm_syndrome"] in dev_unseen_set:
            by_us[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in dev_unseen_list for r in by_us[s][:4]]
    s_idx = rng_ev.choice(len(dv_seen_pool), size=100, replace=False)
    eval_seen = [dv_seen_pool[int(i)] for i in s_idx]
    dv_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    rng_n = np.random.default_rng(999 + 42)
    n_perm = rng_n.permutation(len(tr_rows))
    null_rows = [{"emr": tr_rows[i]["emr"], "gold": tr_rows[int(j)]["gold"]} for i, j in enumerate(n_perm)]

    def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None, pred_name: Any = None, pred_trace: Any = None) -> dspy.Prediction:
        p = _norm_syn_match(str(getattr(pred, "primary_syndrome", "")), vocab)
        g = str(gold.gold)
        ok = p == g
        fb = "辨证正确。" if ok else f"辨证错误：预测 '{p}'，金标 '{g}'。请区分核心病位病性证素边界，勿泛化误伤其他证候。"
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    def _eval_prog(prog: dspy.Module) -> dict[str, float]:
        def _one(item: tuple[bool, dict[str, Any]]) -> tuple[bool, int]:
            is_s, rec = item
            try:
                out = prog(emr=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False), all_148_definitions=all148_alpha)
                p = _norm_syn_match(str(getattr(out, "primary_syndrome", "")), vocab)
            except Exception:
                p = ""
            return is_s, int(p == rec["norm_syndrome"])

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            rows = list(pool.map(_one, dv_cases))
        s = float(np.mean([x[1] for x in rows if x[0]]))
        u = float(np.mean([x[1] for x in rows if not x[0]]))
        h = (2 * s * u / (s + u)) if (s + u) > 0 else 0.0
        return {"seen_h1": round(s * 100, 2), "unseen_h1": round(u * 100, 2), "gzsl_H": round(h * 100, 2)}

    task_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.0, max_tokens=1024)
    ref_lm = _make_dspy_lm(model, base_url, api_key, temperature=0.7, max_tokens=2048)
    dspy.configure(lm=task_lm)
    base_mod = TcmGEPAModule()
    base_sc = _eval_prog(base_mod)
    base_inst = base_mod.diag.signature.instructions

    def _compile(rows: list[dict[str, str]], lbl: str) -> tuple[dict[str, float], str]:
        exs = [dspy.Example(emr=r["emr"], all_148_definitions=all148_alpha, gold=r["gold"]).with_inputs("emr", "all_148_definitions") for r in rows]
        opt = dspy.GEPA(
            metric=_metric,
            max_metric_calls=max_metric_calls,
            reflection_minibatch_size=4,
            reflection_lm=ref_lm,
            num_threads=num_threads,
            seed=42,
        )
        comp = opt.compile(TcmGEPAModule(), trainset=exs[:80], valset=exs[80:120])
        sc = _eval_prog(comp)
        inst = comp.diag.signature.instructions
        print(f"  [GEPA TCM-SD {lbl}] {sc} | prompt_chars={len(inst)} (base={len(base_inst)})", flush=True)
        return sc, inst

    real_sc, real_inst = _compile(tr_rows, "REAL")
    null_sc, null_inst = _compile(null_rows, "NULL")
    return {
        "domain": "TCM_SD",
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_H": round(real_sc["gzsl_H"] - null_sc["gzsl_H"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "non_routed_locality_pct": 0.0,
        "real_instruction_preview": real_inst[:400],
        "null_instruction_preview": null_inst[:400],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Official dspy.GEPA Baseline (Real + Permuted-Null + Locality).")
    ap.add_argument("--domains", default="trec,finer,tcmsd")
    ap.add_argument("--max_metric_calls", type=int, default=220)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_gepa_baseline"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)
    doms = [d.strip().lower() for d in args.domains.split(",") if d.strip()]

    print(f"=== OFFICIAL dspy.GEPA BASELINE (dspy={dspy.__version__}, model={args.model}, budget={args.max_metric_calls}) ===", flush=True)
    out: dict[str, Any] = {"model": args.model, "dspy_version": dspy.__version__, "max_metric_calls": args.max_metric_calls}
    if "trec" in doms:
        out["trec_ct"] = run_gepa_trec(args.model, args.base_url, api_key, max_metric_calls=args.max_metric_calls, num_threads=args.workers)
    if "finer" in doms:
        out["finer139"] = run_gepa_finer(args.model, args.base_url, api_key, max_metric_calls=args.max_metric_calls, num_threads=args.workers)
    if "tcmsd" in doms:
        out["tcmsd"] = run_gepa_tcmsd(args.model, args.base_url, api_key, max_metric_calls=min(args.max_metric_calls, 140), num_threads=min(args.workers, 6))
    (args.out / "gepa_baseline_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== OFFICIAL dspy.GEPA BASELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
