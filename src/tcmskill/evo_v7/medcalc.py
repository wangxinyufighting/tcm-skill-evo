from __future__ import annotations

import collections
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .schema import (
    PATCH_OPERATORS,
    ClinicalSkill,
    FrozenRoutingKey,
    SkillLibrary,
    TypedPatch,
)

SOFA_OFFICIAL_DOC = (
    "The Sequential Organ Failure Assessment (SOFA) Score (0 to 24 points) sums 6 organ system scores (0-4 points each):\n"
    "1. Respiration (PaO2/FiO2, mmHg): >=400 = 0; <400 = +1; <300 = +2; <200 with respiratory support (mechanical ventilation/CPAP) = +3; <100 with respiratory support = +4.\n"
    "2. Coagulation (Platelets, x10^3/uL): >=150 = 0; <150 = +1; <100 = +2; <50 = +3; <20 = +4.\n"
    "3. Liver (Bilirubin, mg/dL): <1.2 = 0; 1.2-1.9 = +1; 2.0-5.9 = +2; 6.0-11.9 = +3; >=12.0 = +4.\n"
    "4. Cardiovascular (MAP or vasopressors in mcg/kg/min): MAP >=70 = 0; MAP <70 = +1; Dopamine <=5 or Dobutamine (any dose) = +2; "
    "Dopamine >5 OR Epinephrine <=0.1 OR Norepinephrine <=0.1 = +3; Dopamine >15 OR Epinephrine >0.1 OR Norepinephrine >0.1 = +4.\n"
    "5. Central Nervous System (Glasgow Coma Scale): 15 = 0; 13-14 = +1; 10-12 = +2; 6-9 = +3; <6 = +4.\n"
    "6. Renal (Creatinine mg/dL or Urine Output mL/day): <1.2 = 0; 1.2-1.9 = +1; 2.0-3.4 = +2; 3.5-4.9 or UO <500 = +3; >=5.0 or UO <200 = +4.\n"
    "Missing/unmentioned organ parameters default to normal (0 points)."
)

MEDCALC_STAGE1_SYS = """You are a meticulous clinical information extraction specialist.
Read the patient note, the clinical calculation question, the official reference specification (`official_specification`), and any verified `operational_grounding_patches` (STRICTLY follow every operational grounding rule that applies!).
Your task in Stage 1 is to extract EVERY required input variable with its exact numeric/boolean value, normalized unit (explicitly converting µmol/L, mmol/L, lbs, inches, °F, etc. per spec & patches), and verbatim quote from the patient note (or `"not_mentioned"` if absent).
Return ONLY a valid JSON object (no markdown fences):
{"variables": [{"name": "var_name", "raw_value": "...", "normalized_value": "...", "unit": "...", "quote": "verbatim quote or not_mentioned"}], "applied_patches": ["brief note on applied grounding rules"]}"""

MEDCALC_STAGE2_POT_SYS = """You are a clinical calculation programming specialist.
Using the Stage-1 extracted variables (`stage1_variables`), the official clinical specification (`official_specification`), and any verified `operational_grounding_patches` (STRICTLY obey every edge-case, clamp, rounding order, and missing-value default!), write a clean, self-contained Python snippet (`code`) assigning the final answer to variable `answer` (float/int, or date/weeks string if date calculator).
Use ONLY standard library Python (`math`, `datetime`). Do NOT print anything extra.
Return ONLY a valid JSON object (no markdown fences):
{"code": "import math\\n...\\nanswer = ..."}"""

MEDCALC_REFLECT_UNIVERSAL_SYS = """You are a clinical NLP & medical informatics expert auditing failed clinical calculations from a training stream.
Below are real failure cases across multiple clinical calculators where an LLM + official formula doc + Python execution STILL got the wrong answer (`pred != gt`), together with the gold clinical explanation (`gt_explanation_excerpt`).
Distill 1 to 3 **CROSS-TASK TRANSFERABLE (`scope: "universal"`) typed operational grounding patches** that fix recurring EMR-to-formula grounding failures (such as unit conversions, negation handling, missing-value clinical defaults, temporal qualifiers, or multi-step rounding/clamp conventions) WITHOUT referencing any single patient or overfitting to one calculator!
Allowed `operator` values:
  - "add_extraction_rule"
  - "add_condition_or_exception"
  - "update_default_or_threshold"
  - "add_differential_criterion"
Also tag each patch honestly with `convention_tag`:
  - "spec_faithful": true clinical extraction / unit / standard medical convention consistent with official specs;
  - "benchmark_convention": quirk specific to benchmark grading or missing-field defaults.
Return ONLY a valid JSON object (no markdown fences):
{"patches": [{"operator": "...", "trigger_condition": "concise condition (<=18 words)", "instruction": "concise actionable rule (<=45 words)", "convention_tag": "spec_faithful or benchmark_convention"}]}"""

MEDCALC_REFLECT_SPECIFIC_SYS = """You are a clinical calculation specialist auditing failed training cases for ONE specific clinical calculator (`calculator_name`).
Compare the model's wrong predictions against the training gold explanations (`gt_explanation_excerpt`).
Propose 1 to 2 concise **task-specific typed operational grounding patches** (`scope: "task_specific"`) that fix the exact extraction pitfall, missing-value default, unit conversion, or formula boundary clamp causing errors on this calculator.
Allowed `operator` values: "add_extraction_rule", "add_condition_or_exception", "update_default_or_threshold", "add_differential_criterion".
Tag `convention_tag` honestly as `"spec_faithful"` or `"benchmark_convention"`.
Return ONLY a valid JSON object (no markdown fences):
{"patches": [{"operator": "...", "trigger_condition": "concise condition (<=18 words)", "instruction": "concise actionable rule (<=45 words)", "convention_tag": "spec_faithful or benchmark_convention"}]}"""


def _lcp(strs: list[str]) -> str:
    if not strs:
        return ""
    s1, s2 = min(strs), max(strs)
    for i, c in enumerate(s1):
        if i >= len(s2) or c != s2[i]:
            return s1[:i]
    return s1


def _clean_doc_prefix(raw_lcp: str) -> str:
    txt = raw_lcp.strip()
    for marker in ("The patient's ", "The patient ", "Here, ", "In this case", "Given that the patient"):
        idx = txt.rfind(marker)
        if idx > 80:
            txt = txt[:idx].strip()
    return txt


def safe_exec_python(code: str, timeout_s: float = 4.0) -> tuple[Any, str]:
    """Execute model-generated Python snippet in an isolated subprocess with short timeout."""
    if not code or not isinstance(code, str):
        return None, "empty_code"
    wrapper = (
        "import json, math, datetime\n"
        "answer = None\n"
        f"{code}\n"
        "if isinstance(answer, (int, float)) and not isinstance(answer, bool):\n"
        "    out = float(answer)\n"
        "elif answer is None:\n"
        "    out = None\n"
        "else:\n"
        "    out = str(answer)\n"
        "print(json.dumps({'answer': out}))\n"
    )
    tf_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(wrapper)
            tf_path = tf.name
        proc = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            return None, f"runtime_err: {proc.stderr.strip()[:100]}"
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return None, "no_stdout"
        obj = json.loads(lines[-1])
        val = obj.get("answer")
        if val is None:
            return None, "none_val"
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None, "nan_inf"
        return val, "ok"
    except Exception as exc:
        return None, f"exec_exc: {str(exc)[:100]}"
    finally:
        if tf_path:
            Path(tf_path).unlink(missing_ok=True)


def parse_numeric(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, str):
        m = re.search(r"-?\d+(?:\.\d+)?", val.replace(",", ""))
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def grade_medcalc_prediction(pred: Any, row: dict[str, Any]) -> bool:
    """Official MedCalc-Bench-v1.2 grading: [Lower Limit, Upper Limit] for decimals, exact match for int/date."""
    if pred is None:
        return False
    out_t = str(row.get("Output Type", "")).strip().lower()
    gt_str = str(row["Ground Truth Answer"]).strip()
    if out_t == "date":
        p_str = str(pred).strip()
        if p_str == gt_str:
            return True
        m_gt = re.findall(r"\d+", gt_str)
        m_pr = re.findall(r"\d+", p_str)
        return bool(m_gt and m_pr and [int(x) for x in m_gt] == [int(x) for x in m_pr])
    p_num = parse_numeric(pred)
    if p_num is None:
        return False
    gt = float(gt_str)
    if out_t == "integer":
        return abs(p_num - gt) < 1e-6 or round(p_num) == round(gt)
    lo = float(row["Lower Limit"]) if row.get("Lower Limit") else gt * 0.95
    hi = float(row["Upper Limit"]) if row.get("Upper Limit") else gt * 1.05
    if lo > hi:
        lo, hi = hi, lo
    return (lo - 1e-5) <= p_num <= (hi + 1e-5)


def make_medcalc_skill_id(calc_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", calc_name.strip().lower()).strip("_")[:42]
    return f"mc_{slug}"


def build_medcalc_splits(
    train_csv_path: Path,
    *,
    seed: int = 42,
    n_holdout_calcs: int = 18,
) -> dict[str, Any]:
    """Build strictly Note-ID-isolated & calculator-isolated splits purely from `train_data_11_18_final.csv`.

    Returns:
      - `calc_set_a`: 37 training calculators (split by Note ID into `doc_pool`, `reflect_a`, `gate_a`)
      - `calc_set_b`: 18 UNSEEN held-out calculators (stratified across RealPMC/Synthetic/Template;
        split by Note ID into `doc_pool_b`, `stream_train_b`, `dev_eval_b`)
      - `official_docs`: verbatim official MDCalc formula preamble per calculator extracted strictly from `doc_pool`!
    """
    with train_csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    by_calc: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for r in rows:
        by_calc[r["Calculator Name"]].append(r)

    # Stratified split of 55 calculators into Calc Set A (37) and Held-Out Calc Set B (18)
    by_nt: dict[str, list[str]] = collections.defaultdict(list)
    for cn in sorted(by_calc.keys()):
        by_nt[by_calc[cn][0]["Note Type"]].append(cn)

    rng = np.random.default_rng(seed)
    set_b_calcs: set[str] = set()
    # Target proportional split across Extracted(30)->10, Synthetic(14)->5, Template(11)->3 = 18
    targets = {"Extracted": 10, "Synthetic": 5, "Template": 3}
    for nt, cns in sorted(by_nt.items()):
        perm = rng.permutation(len(cns))
        k = min(targets.get(nt, 3), len(cns))
        for idx in perm[:k]:
            set_b_calcs.add(cns[int(idx)])
    set_a_calcs = sorted(set(by_calc.keys()) - set_b_calcs)
    set_b_sorted = sorted(set_b_calcs)

    official_docs: dict[str, str] = {}
    reflect_a: list[dict[str, str]] = []
    gate_a: list[dict[str, str]] = []
    stream_train_b: list[dict[str, str]] = []
    dev_eval_b: list[dict[str, str]] = []
    same_calc_pools: dict[str, list[dict[str, str]]] = {}

    for cn in sorted(by_calc.keys()):
        rs = by_calc[cn]
        by_note: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
        for r in rs:
            by_note[r["Note ID"]].append(r)
        nids = sorted(by_note.keys())
        perm = rng.permutation(len(nids))
        n_nids = len(nids)
        # First 10 distinct Note IDs (or 25%) form doc_pool for verbatim official formula LCP
        n_doc = min(15, max(4, int(n_nids * 0.20)))
        doc_nids = [nids[int(k)] for k in perm[:n_doc]]
        rest_nids = [nids[int(k)] for k in perm[n_doc:]]
        doc_rows = [by_note[nid][0] for nid in doc_nids]

        if "SOFA" in cn:
            official_docs[cn] = SOFA_OFFICIAL_DOC
        else:
            exps = [r["Ground Truth Explanation"] for r in doc_rows]
            pref = _clean_doc_prefix(_lcp(exps))
            if len(pref) < 40:
                pref = " ".join(exps[0].split(". ")[:2])
            official_docs[cn] = pref

        same_calc_pools[cn] = doc_rows
        cut = max(1, len(rest_nids) // 2)
        first_half = [by_note[nid][0] for nid in rest_nids[:cut]]
        second_half = [by_note[nid][0] for nid in rest_nids[cut:]]

        if cn in set_b_calcs:
            stream_train_b.extend(first_half)
            dev_eval_b.extend(second_half)
        else:
            reflect_a.extend(first_half)
            gate_a.extend(second_half)

    return {
        "calc_set_a": set_a_calcs,
        "calc_set_b": set_b_sorted,
        "official_docs": official_docs,
        "reflect_a": reflect_a,
        "gate_a": gate_a,
        "stream_train_b": stream_train_b,
        "dev_eval_b": dev_eval_b,
        "same_calc_pools": same_calc_pools,
    }


def compile_base_medcalc_library(official_docs: dict[str, str]) -> SkillLibrary:
    """Build initial `Compiled_NoEvo` SkillLibrary strictly from verbatim official MDCalc specs (0 patches)."""
    lib = SkillLibrary(domain="medcalc")
    for cn, doc in sorted(official_docs.items()):
        sid = make_medcalc_skill_id(cn)
        lib.add_skill(
            ClinicalSkill(
                skill_id=sid,
                domain="medcalc",
                routing_key=FrozenRoutingKey(key_id=sid, domain="medcalc", canonical_name=cn),
                official_spec=doc,
            )
        )
    return lib


class MedCalcExecutor:
    """DomainExecutor implementation for MedCalc-Bench-v1.2 (2-Stage Operational Grounding + Python Sandbox)."""

    domain = "medcalc"

    def __init__(
        self,
        call_llm_fn: Callable[[str, dict[str, Any], str], Any],
        *,
        workers: int = 6,
        include_universal: bool = True,
        include_task_specific: bool = True,
        include_benchmark_conventions: bool = True,
    ):
        self.call_llm = call_llm_fn
        self.workers = max(1, int(workers))
        self.include_universal = bool(include_universal)
        self.include_task_specific = bool(include_task_specific)
        self.include_benchmark_conventions = bool(include_benchmark_conventions)
        self.last_details: dict[str, dict[str, Any]] = {}

    def case_id(self, case: dict[str, Any]) -> str:
        return str(case["Row Number"])

    def cluster_key(self, case: dict[str, Any]) -> str:
        return str(case["Note ID"])

    def skill_id_for_case(self, case: dict[str, Any]) -> str:
        return make_medcalc_skill_id(case["Calculator Name"])

    def permute_labels(self, cases: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
        """Pre-registered MedCalc Null: permute answers strictly WITHIN the same calculator."""
        rng = np.random.default_rng(seed)
        by_c: dict[str, list[int]] = collections.defaultdict(list)
        for i, c in enumerate(cases):
            by_c[c["Calculator Name"]].append(i)
        out = [dict(c) for c in cases]
        for cn, idxs in by_c.items():
            if len(idxs) < 2:
                continue
            perm = rng.permutation(idxs)
            for dst, src in zip(idxs, perm):
                out[int(dst)]["Ground Truth Answer"] = cases[int(src)]["Ground Truth Answer"]
                out[int(dst)]["Lower Limit"] = cases[int(src)].get("Lower Limit", "")
                out[int(dst)]["Upper Limit"] = cases[int(src)].get("Upper Limit", "")
                out[int(dst)]["Ground Truth Explanation"] = cases[int(src)].get("Ground Truth Explanation", "")
        return out

    def predict_one(self, case: dict[str, Any], library: SkillLibrary, *, tag: str) -> dict[str, Any]:
        sid = self.skill_id_for_case(case)
        ctx = library.render_skill_context(
            sid,
            include_universal=self.include_universal,
            include_task_specific=self.include_task_specific,
            include_benchmark_conventions=self.include_benchmark_conventions,
        )
        ctx_hash = library.prompt_sha256(
            sid,
            include_universal=self.include_universal,
            include_task_specific=self.include_task_specific,
            include_benchmark_conventions=self.include_benchmark_conventions,
        )[:10]

        # Stage 1: Operational extraction grounded by skill & verified patches (ZERO truncation!)
        p1: dict[str, Any] = {
            "calculator_name": case["Calculator Name"],
            "question": case["Question"],
            "official_specification": ctx["official_specification"],
            "patient_note": str(case["Patient Note"]),
        }
        if "operational_grounding_patches" in ctx:
            p1["operational_grounding_patches"] = ctx["operational_grounding_patches"]
        r1 = self.call_llm(MEDCALC_STAGE1_SYS, p1, f"mc_v7_s1:{ctx_hash}:{case['Row Number']}")
        vars_out = r1.data.get("variables") if (r1.ok and isinstance(r1.data, dict)) else []

        # Stage 2: Code execution (supports deterministic code_override for L3 clinician hot-edits!)
        sk = library.skills[sid]
        active_code = sk.active_code()
        p2: dict[str, Any] = {
            "calculator_name": case["Calculator Name"],
            "question": case["Question"],
            "stage1_variables": vars_out,
            "official_specification": ctx["official_specification"],
            "patient_note": str(case["Patient Note"]),
        }
        if "operational_grounding_patches" in ctx:
            p2["operational_grounding_patches"] = ctx["operational_grounding_patches"]
        if active_code:
            p2["mandatory_formula_code_override"] = active_code

        r2 = self.call_llm(MEDCALC_STAGE2_POT_SYS, p2, f"mc_v7_s2:{ctx_hash}:{case['Row Number']}")
        code = r2.data.get("code") if (r2.ok and isinstance(r2.data, dict)) else ""
        pred, status = safe_exec_python(code)
        ok = grade_medcalc_prediction(pred, case)
        return {
            "cid": str(case["Row Number"]),
            "calc": case["Calculator Name"],
            "note_type": case.get("Note Type", ""),
            "gt": case["Ground Truth Answer"],
            "pred": pred,
            "correct": ok,
            "status": status,
            "stage1_vars": vars_out,
        }

    def evaluate_cases(self, cases: list[dict[str, Any]], library: SkillLibrary, *, tag: str) -> dict[str, float]:
        if not cases:
            return {}
        if self.workers > 1 and len(cases) > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                dets = list(pool.map(lambda c: self.predict_one(c, library, tag=tag), cases))
        else:
            dets = [self.predict_one(c, library, tag=tag) for c in cases]
        scores: dict[str, float] = {}
        for det in dets:
            self.last_details[det["cid"]] = det
            scores[det["cid"]] = 1.0 if det["correct"] else 0.0
        return scores


def reflect_medcalc_patches(
    failed_cases: list[dict[str, Any]],
    details_by_cid: dict[str, dict[str, Any]],
    call_llm_fn: Callable[[str, dict[str, Any], str], Any],
    *,
    scope: str,
    target_skill_id: str | None = None,
    batch_id: str = "r1",
    max_examples: int = 8,
) -> list[TypedPatch]:
    """Harvest typed operational grounding patches strictly from failed `train` cases."""
    if not failed_cases:
        return []
    sample = failed_cases[:max_examples]
    bundles = []
    trig_ids = tuple(str(c["Row Number"]) for c in failed_cases)
    for c in sample:
        cid = str(c["Row Number"])
        det = details_by_cid.get(cid, {})
        bundles.append({
            "calculator": c["Calculator Name"],
            "note_type": c.get("Note Type", ""),
            "question": str(c["Question"])[:180],
            "model_extracted_vars": det.get("stage1_vars", [])[:8],
            "model_pred": det.get("pred"),
            "gold_answer": c["Ground Truth Answer"],
            "gt_explanation_excerpt": str(c.get("Ground Truth Explanation", ""))[-360:],
        })

    if scope == "universal":
        pl = {"scope": "universal", "n_failed": len(failed_cases), "failure_samples": bundles}
        resp = call_llm_fn(MEDCALC_REFLECT_UNIVERSAL_SYS, pl, f"mc_v7_ref_u:{batch_id}")
    else:
        cname = sample[0]["Calculator Name"]
        pl = {"calculator_name": cname, "n_failed": len(failed_cases), "failure_samples": bundles}
        resp = call_llm_fn(MEDCALC_REFLECT_SPECIFIC_SYS, pl, f"mc_v7_ref_s:{target_skill_id}:{batch_id}")

    out: list[TypedPatch] = []
    if not resp.ok or not isinstance(resp.data, dict):
        return out
    for i, raw in enumerate(resp.data.get("patches") or [], 1):
        if not isinstance(raw, dict):
            continue
        op = str(raw.get("operator") or "").strip()
        if op not in PATCH_OPERATORS or op == "deprecate_rule":
            continue
        tc = str(raw.get("trigger_condition") or "").strip()[:120]
        ins = str(raw.get("instruction") or "").strip()[:240]
        ctag = str(raw.get("convention_tag") or "spec_faithful").strip()
        if ctag not in ("spec_faithful", "benchmark_convention"):
            ctag = "spec_faithful"
        if not tc or not ins:
            continue
        pid = f"{'u' if scope == 'universal' else target_skill_id}_{batch_id}_{i:02d}"
        out.append(
            TypedPatch(
                patch_id=pid,
                operator=op,
                scope=scope,
                target_skill_id=None if scope == "universal" else target_skill_id,
                trigger_condition=tc,
                instruction=ins,
                convention_tag=ctag,
                source="llm_error_reflection",
                trigger_case_ids=trig_ids,
            )
        )
    return out
