"""Supplemental paired inference, restricted to the fixed P1 validation cohort.

No experiment imports, caches, global split, raw data or gold store. Only the
fixed P1 manifest, validation predictions, Judge scores and aggregate checks
are needed. No case identifiers are emitted, even for validation failures.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rskill.metrics import _dedup_ordered  # noqa: E402
from rskill.stats import holm_bonferroni  # noqa: E402

RUN = ROOT / "runs" / "p1_full"
MANIFEST = ROOT / "data/gancao_emr_rskill/p1_single_doctor_splits.json"
N, BOOT, SEED = 100, 5000, 42
INVARIANT = {"zero_shot_llm", "oracle_syn_trt", "oracle_syn_trt_formula"}
NO_JUDGE = {"global_freq", "knn_k5", "knn_k10", "oracle_syn_trt", "oracle_syn_trt_formula"}
JUDGE = {
    "syndrome_equiv_rate": ("syndrome", "equivalent"),
    "syndrome_score": ("syndrome", "score"),
    "treatment_equiv_rate": ("treatment", "equivalent"),
    "treatment_score": ("treatment", "score"),
}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _coverage(top_five: list[list[str]], draws: np.ndarray, vocab: int) -> np.ndarray:
    # A herb contributes once iff any sampled cluster contains it. Repeated
    # cases and overlapping lists cannot contribute twice to a union.
    locations = defaultdict(list)
    for i, herbs in enumerate(top_five):
        for herb in herbs:
            locations[herb].append(i)
    present = np.zeros(draws.shape, dtype=bool)
    present[np.arange(len(draws))[:, None], draws] = True
    sizes = np.zeros(len(draws), dtype=int)
    for indices in locations.values():
        sizes += present[:, indices].any(axis=1)
    return np.r_[len(locations), sizes] / max(1, vocab)


def _verified(values: np.ndarray, expected: float) -> np.ndarray:
    require(np.isfinite(values).all() and
            math.isclose(values[0], expected, rel_tol=0, abs_tol=1e-12),
            "Point estimate differs from the original doctor summary")
    return values


def _doctor(doc, step, methods, checkpoint, ids, draws):
    """Return arrays with observed statistic at index zero, then paired replicates."""
    output = {"cov@5": {}, **{key: {} for key in JUDGE}}
    vocab = checkpoint["doc_active_vocab_size"]
    for method in methods:
        item = checkpoint["methods"][method]
        summary = item["metrics"]
        require(summary["n_cases"] == summary["n_clusters"] == N and
                summary["active_vocab_size"] == vocab > 0, "Invalid validation summary")
        stem = method if method in INVARIANT else f"{method}_step{step}"
        predictions = {}
        with (RUN / "preds" / doc / f"{stem}_val.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line, object_pairs_hook=_unique)
                cid = row["case_id"]
                require(cid not in predictions, "Duplicate prediction")
                predictions[cid] = _dedup_ordered(row["herbs"])[:5] if row["ok"] else []
        require(predictions.keys() == set(ids), "Validation predictions do not align")
        cov = _coverage([predictions[c] for c in ids], draws, vocab)
        require(round(cov[0] * vocab) == summary["unique_herbs@5"], "Coverage mismatch")
        output["cov@5"][method] = _verified(cov, summary["cov@5"])

        if method in NO_JUDGE:
            require(not item.get("judge"), "Unexpected Judge arm")
            continue
        name = stem + ("_invariant" if method == "zero_shot_llm" else "")
        cases = _read(RUN / "judge" / doc / f"{name}.json")["per_case"]
        require(cases.keys() == set(ids), "Validation Judge scores do not align")
        for key, (field, subkey) in JUDGE.items():
            stored = item["judge"][key]
            require(stored["n_cases"] == stored["n_clusters"] == N, "Invalid Judge sample size")
            vals = np.array([cases[c][field][subkey] for c in ids], dtype=float)
            require(np.all((vals >= 0) & (vals <= 1)), "Invalid Judge score")
            if subkey == "equivalent":
                require(np.all((vals == 0) | (vals == 1)), "Nonbinary equivalence")
            series = np.r_[vals.mean(), vals[draws].mean(axis=1)]
            output[key][method] = _verified(series, stored["mean"])
    return output


def _paired(series: np.ndarray) -> dict:
    # Same centered two-sided test and percentile interval as rskill.stats,
    # applied to precomputed paired contrasts (including nonlinear coverage).
    diff, boot = series[0], series[1:]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    extreme = np.count_nonzero(np.abs(boot - diff) >= abs(diff) - 1e-15)
    return dict(difference=diff, ci95_low=lo, ci95_high=hi, p_value=(1 + extreme) / (BOOT + 1))


def _contrasts(step, arms, baselines, evolving):
    for key in ("cov@5", *JUDGE):
        for baseline in baselines:
            targets = [m for m in arms[0][key] if m != baseline]
            differences = {m: np.stack([a[key][m] - a[key][baseline] for a in arms]) for m in targets}
            for stratum in range(4):
                scope = f"doctor_{stratum}" if stratum else "macro"
                n = N if stratum else 3 * N
                for family, members in (("all_vs_", targets), ("evolving_vs_", evolving)):
                    # Never replace a stored doctor-level family with a new simulation.
                    if stratum and key != "cov@5" and (key == "syndrome_score" or family == "evolving_vs_"):
                        continue
                    tests = {}
                    for m in members:
                        d = differences[m]
                        tests[m] = _paired(d[stratum - 1] if stratum else d.mean(axis=0))
                    adjusted = holm_bonferroni({m: t["p_value"] for m, t in tests.items()})
                    for method, test in tests.items():
                        yield dict(scope=scope, checkpoint=step, baseline=baseline,
                                   contrast_family=family + baseline, holm_size=len(tests),
                                   metric=key, method=method, **test, p_holm=adjusted[method],
                                   n_cases=n, n_clusters=n, n_boot=BOOT, seed=SEED)


def supplement(data, docs, steps, methods, baselines, evolving):
    """Called only with the fixed constants of build_p1_full_stage9_report."""
    manifest = _read(MANIFEST)["doctors"]
    cohorts = []
    seen = set()
    for doc in docs:
        info = manifest[doc]
        ids = sorted(info["val_case_ids"])
        require(info["n_val_fixed"] == info["unique_val_text_keys"] == len(ids) == len(set(ids)) == N,
                "Singleton validation clusters are required")
        require(not seen.intersection(ids), "Validation cohorts overlap")
        seen.update(ids)
        cohorts.append(ids)
    require(len(seen) == 3 * N, "Incomplete validation cohorts")
    # One independent block per doctor, shared across every method, baseline,
    # metric and checkpoint. Within a stratum each case is a singleton cluster.
    draws = np.random.default_rng(SEED).integers(0, N, size=(3, BOOT, N))
    rows = []
    for step in steps:
        arms = [_doctor(doc, step, methods, data["doctors"][doc]["checkpoints"][str(step)], ids, block)
                for doc, ids, block in zip(docs, cohorts, draws)]
        rows.extend(_contrasts(step, arms, baselines, evolving))
    return rows
