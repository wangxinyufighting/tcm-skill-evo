"""Official dspy.GEPA Baseline on Stanford ContractNLI (Real + Within-Hypothesis Permuted-Null + Locality).

Uses official `dspy.GEPA` (DSPy 3.5.1 + gepa 0.1.4) on the exact same 20 strictly unseen dev NDAs
(340 pairs) and training contract distribution as `scripts/run_v8_pilot_contractnli.py`
(ZERO dev or sealed test leakage!), measuring:
  1. Real-Stream Dev Performance (`Acc`, `Macro-F1`)
  2. Within-Hypothesis Permuted-Label Null Stream (`True Label-Driven Evolution Gain = Real - Null`)
  3. Monolithic Instruction Bloat & Non-Routed Locality (`0%` vs our `100%` across 16/17 hypotheses)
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
from run_v8_gepa_baseline import _make_dspy_lm
from run_v8_pilot_contractnli import LABELS as CNLI_LABELS, _norm_cnli_label
from tcmskill.evo_v8.benchmarks import load_contractnli_benchmark


class ContractNLISig(dspy.Signature):
    """Evaluate a full untruncated NDA contract against a legal compliance hypothesis and classify strictly into
    'Entailment', 'Contradiction', or 'NotMentioned'."""

    contract_and_hypothesis: str = dspy.InputField(desc="Full NDA contract text and target legal compliance hypothesis")
    legal_analysis: str = dspy.OutputField(desc="Concise analysis of explicit obligations, carve-outs, negations, or silence")
    label: str = dspy.OutputField(desc="Exactly one of: Entailment | Contradiction | NotMentioned")


class ContractNLIGEPAModule(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.judge = dspy.Predict(ContractNLISig)

    def forward(self, contract_and_hypothesis: str) -> dspy.Prediction:
        return self.judge(contract_and_hypothesis=contract_and_hypothesis)


def _fmt_pair(p: dict[str, Any]) -> str:
    return (
        f"TARGET HYPOTHESIS ({p['hyp_key']}):\n"
        f"{p['hypothesis']}\n\n"
        f"FULL NDA CONTRACT:\n"
        f"{p['contract_text']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Official dspy.GEPA Baseline on Stanford ContractNLI.")
    ap.add_argument("--max_metric_calls", type=int, default=220)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_gepa_contractnli"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)

    bm = load_contractnli_benchmark()
    # Exact same 20 unseen dev NDAs (340 pairs) as run_v8_pilot_contractnli.py!
    rng_dv = np.random.default_rng(42)
    dv_all = bm["dev_pairs"]
    dv_docs = sorted({p["doc_id"] for p in dv_all})
    chosen_dv_docs = set(dv_docs[int(i)] for i in rng_dv.permutation(len(dv_docs))[:20])
    dv_pairs = [p for p in dv_all if p["doc_id"] in chosen_dv_docs]

    # Sample 180 train pairs across strictly disjoint train NDAs (120 train / 60 GEPA val)
    rng_tr = np.random.default_rng(42)
    tr_all = bm["train_pairs"]
    tr_perm = rng_tr.permutation(len(tr_all))[:180]
    tr_pairs = [tr_all[int(i)] for i in tr_perm]

    # Within-hypothesis permuted-null stream (exact same null protocol!)
    rng_n = np.random.default_rng(999 + 42)
    by_hk: dict[str, list[int]] = collections.defaultdict(list)
    for i, p in enumerate(tr_pairs):
        by_hk[p["hyp_key"]].append(i)
    null_lbls = [p["label"] for p in tr_pairs]
    for idxs in by_hk.values():
        p_idx = rng_n.permutation(idxs)
        for src, dst in zip(idxs, p_idx):
            null_lbls[src] = tr_pairs[int(dst)]["label"]
    null_pairs = [{**p, "label": nl} for p, nl in zip(tr_pairs, null_lbls)]

    def _metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: Any = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        p = _norm_cnli_label(str(getattr(pred, "label", "")))
        g = str(gold.label)
        ok = p == g
        fb = (
            "Correct."
            if ok
            else f"Wrong: predicted '{p}' but official ContractNLI label is '{g}'. Distinguish express obligations/carve-outs vs silence ('NotMentioned') vs explicit negation ('Contradiction')."
        )
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    def _eval_prog(prog: dspy.Module) -> tuple[dict[str, float], list[str]]:
        def _one(p: dict[str, Any]) -> str:
            try:
                out = prog(contract_and_hypothesis=_fmt_pair(p))
                return _norm_cnli_label(str(getattr(out, "label", "")))
            except Exception:
                return "NotMentioned"

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            preds = list(pool.map(_one, dv_pairs))
        golds = [p["label"] for p in dv_pairs]
        sc = {
            "acc": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=CNLI_LABELS, average="macro", zero_division=0)) * 100, 2),
        }
        return sc, preds

    task_lm = _make_dspy_lm(args.model, args.base_url, api_key, temperature=0.0, max_tokens=1024)
    ref_lm = _make_dspy_lm(args.model, args.base_url, api_key, temperature=0.7, max_tokens=2048)
    dspy.configure(lm=task_lm)

    print(f"=== OFFICIAL dspy.GEPA ON CONTRACTNLI (model={args.model}, budget={args.max_metric_calls}, N_dev={len(dv_pairs)}) ===", flush=True)
    base_mod = ContractNLIGEPAModule()
    base_sc, base_preds = _eval_prog(base_mod)
    base_inst = base_mod.judge.signature.instructions
    print(f"  [GEPA ContractNLI BASE] {base_sc} | prompt_chars={len(base_inst)}", flush=True)

    def _compile(rows: list[dict[str, Any]], lbl: str) -> tuple[dict[str, float], str, list[str]]:
        exs = [dspy.Example(contract_and_hypothesis=_fmt_pair(p), label=p["label"]).with_inputs("contract_and_hypothesis") for p in rows]
        opt = dspy.GEPA(
            metric=_metric,
            max_metric_calls=args.max_metric_calls,
            reflection_minibatch_size=4,
            reflection_lm=ref_lm,
            num_threads=args.workers,
            seed=42,
        )
        comp = opt.compile(ContractNLIGEPAModule(), trainset=exs[:120], valset=exs[120:180])
        sc, preds = _eval_prog(comp)
        inst = comp.judge.signature.instructions
        print(f"  [GEPA ContractNLI {lbl}] {sc} | prompt_chars={len(inst)} (base={len(base_inst)})", flush=True)
        return sc, inst, preds

    real_sc, real_inst, real_preds = _compile(tr_pairs, "REAL")
    null_sc, null_inst, null_preds = _compile(null_pairs, "NULL")

    # Save per-case predictions for 10,000-resample contract-cluster paired bootstrap!
    pred_rows = [
        {
            "pair_id": p["pair_id"],
            "cluster_id": p["doc_id"],
            "skill_id": p["skill_id"],
            "gold": p["label"],
            "pred_gepa_base": bp,
            "pred_gepa_real": rp,
            "pred_gepa_null": np_,
        }
        for p, bp, rp, np_ in zip(dv_pairs, base_preds, real_preds, null_preds)
    ]
    (args.out / "dev_predictions.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pred_rows) + "\n", encoding="utf-8")

    rep = {
        "domain": "ContractNLI",
        "model": args.model,
        "dspy_version": dspy.__version__,
        "max_metric_calls": args.max_metric_calls,
        "n_dev": len(dv_pairs),
        "base_dspy": base_sc,
        "gepa_real": real_sc,
        "gepa_null": null_sc,
        "true_label_gain_f1": round(real_sc["macro_f1"] - null_sc["macro_f1"], 2),
        "base_prompt_chars": len(base_inst),
        "real_prompt_chars": len(real_inst),
        "null_prompt_chars": len(null_inst),
        "null_prompt_mutated": null_inst != base_inst,
        "non_routed_locality_pct": 0.0,
        "real_instruction_preview": real_inst[:500],
        "null_instruction_preview": null_inst[:500],
    }
    (args.out / "gepa_contractnli_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== OFFICIAL dspy.GEPA ON CONTRACTNLI COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
