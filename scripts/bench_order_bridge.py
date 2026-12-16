"""Prespecify display-order sensitivity and equal weighting, with separate ranking and scoring steps."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import order_bridge
from audit_scoped import recount
from bench_bridge import ids_to_names, match, plan, programs, publish, source
from compare_case_skills import paired_ci
from eval_motifs import labels
from eval_scoped import ROW, row_scores
from hba_cases import freeze
from order_bridge import (
    DOCS,
    FOLDS,
    ORDERS,
    PAPER,
    ROOT,
    RUN,
    bridge,
    make,
    materialize,
)

from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

PRESENTATIONS = ("initial", *ORDERS)
TREATMENTS = ("agent", "hidden")
CONDITIONS = (*PRESENTATIONS, "average")
KEYS = ("p5", "p20", "tail5")


def combined_outputs(domain, bank, entries):
    """One uniform vote per learned program, applied before ranking. No fitting or selection."""
    masks = bridge.conditions(bank, domain)
    signals = bridge.signals(bank)
    deltas = {k: signals[v]*a if a else np.zeros_like(bank["score"]) for k, (v, a) in bridge.ACTIONS.items()}
    out, policies = {}, {k: programs(entries[k]) for k in PRESENTATIONS}
    for arm in TREATMENTS:
        shifts = [bridge.execute(deltas, masks, policies[order][arm]) for order in PRESENTATIONS]
        for order, delta in zip(PRESENTATIONS, shifts, strict=True):
            out[order+"_"+arm] = bridge.rank(bank, delta)
        out["average_"+arm] = bridge.rank(bank, np.mean(shifts, axis=0))
    return out


def predict(study, main, other, signature):
    past, rows, _, _ = source(study, "test")
    if any(r.target for r in rows):
        raise ValueError("expected blinded records")
    seen = {text_key(c.text) for c in past}
    pos = [i for i, r in enumerate(rows) if text_key(r.text) in seen]
    ranks, invalid = {}, None
    for domain in ("read", "repeat"):
        cases, bank = make(study, domain, "test")
        expected = rows if domain == "read" else [rows[i] for i in pos]
        if plan(cases) != plan(expected):
            raise ValueError("different case order")
        materialize(study, domain, "test", cases, bank)
        entries = dict(other["studies"][study][domain], initial=main["studies"][study][domain])
        output = combined_outputs(domain, bank, entries)
        if domain == "read":
            ranks, invalid = output, bank["invalid"]
        else:
            if not np.array_equal(invalid[pos], bank["invalid"]):
                raise ValueError("different invalid cases")
            for k in ranks:
                ranks[k][pos] = output[k]
    result = {}
    for arm, value in ranks.items():
        rank = ids_to_names(rows, value, invalid)
        publish(RUN / study / "test" / arm, rows, rank, score=False, arm=arm, lock=signature)
        result[arm] = digest(rank)
    return result


def rankings(study, rows, signature):
    if any(r.target for r in rows):
        raise ValueError("test already revealed")
    refs = read_json(DOCS / "forecasts.json")["rankings"][study]
    out = {}
    for order in CONDITIONS:
        for method in TREATMENTS:
            arm = order+"_"+method
            path = RUN / study / "test" / arm / "predictions.json"
            if read_json(path)["metadata"] != {"arm": arm, "lock": signature}:
                raise ValueError("different policy")
            out[arm] = match(path, rows)
            if order == "initial" and digest(out[arm]) != refs[method]:
                raise ValueError("changed original skills")
    for name in ("keep", "grid", "pilot", "partition"):
        out[name] = match(ROOT / study / "test" / name / "predictions.json", rows)
        if digest(out[name]) != refs[name]:
            raise ValueError("changed fixed control")
    return out


def compare(values, groups, repeats):
    pairs = {k: (k+"_agent", k+"_hidden") for k in CONDITIONS}
    pairs.update({"average_vs_"+k: ("average_agent", k) for k in ("initial_agent", "keep", "grid", "pilot", "partition")})
    results = {}
    deltas = {k: values[a]-values[b] for k, (a, b) in pairs.items()}
    # Average of differences across three fixed displays, distinct from averaging votes at inference.
    deltas["display_mean"] = np.mean([deltas[k] for k in PRESENTATIONS], axis=0)
    estimates = np.hstack(list(deltas.values()))
    limits = paired_ci(groups, estimates, repeats=repeats)
    for i, (name, data) in enumerate(deltas.items()):
        results[name] = {key: {"delta": float(data[:, j].mean()), "ci95": limits[i*len(KEYS)+j].tolist()}
                         for j, key in enumerate(KEYS)}
    return results


def score(signed):
    summary = {"submitted": digest(signed), "studies": {}}
    groups, values = [], []
    prior = read_json(DOCS / "scores.json")
    if prior["submitted"] != digest(read_json(DOCS / "submitted.json")):
        raise ValueError("unverified primary report")
    for study in FOLDS:
        past, blind, _, _ = source(study, "test")
        predictions = rankings(study, blind, signed["policy"])
        if {k: digest(v) for k, v in predictions.items()} != signed["rankings"][study]:
            raise ValueError("modified forecast")
        rows = labels(study)
        primary = prior["hba"]["runs"][study]
        if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != primary["targets"]:
            raise ValueError("different references")
        head = {h for h, _ in Counter(h for c in past for h in c.herbs).most_common(20)}
        groups.extend(text_key(c.text) for c in rows)
        metrics, brief, errors = {}, {}, []
        gold = [(c.key, set(c.herbs)) for c in rows]
        for arm, ranks in predictions.items():
            matrix = row_scores(rows, ranks, head)
            brief[arm] = matrix[:, [0, 2, -1]]
            m = metrics[arm] = dict(zip(ROW, matrix.mean(0).tolist(), strict=True))
            check, _ = recount(ranks, gold, head)
            errors.extend(abs(m[k]-check[k]) for k in check)
            ref = arm.removeprefix("initial_")
            if ref in primary["scores"] and primary["scores"][ref] != m:
                raise ValueError("inconsistent reference score")
        if not max(errors) < 1.e-10:
            raise ValueError("recount mismatch")
        summary["studies"][study] = {"targets": primary["targets"], "n": len(rows), "scores": metrics,
                                     "audit": {"max_error": max(errors), "checked": len(errors)}}
        values.append(brief)
    pooled = {k: np.vstack([v[k] for v in values]) for k in values[0]}
    summary.update(groups=len(set(groups)), scores={k: dict(zip(KEYS, v.mean(0).tolist(), strict=True))
                                                   for k, v in pooled.items()},
                   effects=compare(pooled, groups, 10000))
    freeze(PAPER / "scores.json", summary)
    print({k: round(v["p5"]*100, 4) for k, v in summary["scores"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("forecast", "score"))
    args = p.parse_args()
    main, other = (read_json(p / "lock.json") for p in (DOCS, PAPER))
    if (digest(main) != other["source"] or digest(main) != read_json(DOCS / "forecasts.json")["lock"]
            or other["script"] != digest(Path(order_bridge.__file__).read_text(encoding="utf8"))
            or read_json(PAPER / "audit.json") != {"lock": digest(other), "requests": 0, "cache_hits": 100}):
        raise ValueError("different learned policies")
    spec = {"lock": digest(other), "code": digest(Path(__file__).read_text(encoding="utf8")),
            "primary": digest(read_json(DOCS / "forecasts.json")), "bootstrap": 10000}
    signature = digest(spec)
    if args.command == "forecast":
        records = {}
        for study in FOLDS:
            created = predict(study, main, other, signature)
            _, blind, _, _ = source(study, "test")
            records[study] = {k: digest(v) for k, v in rankings(study, blind, signature).items()}
            if any(records[study][k] != v for k, v in created.items()):
                raise ValueError("persistence mismatch")
            print("sealed", study, len(records[study]), flush=True)
        freeze(PAPER / "submitted.json", {"spec": spec, "policy": signature, "rankings": records})
    else:
        signed = read_json(PAPER / "submitted.json")
        if signed["spec"] != spec or signed["policy"] != signature or set(signed["rankings"]) != set(FOLDS):
            raise ValueError("wrong policy")
        score(signed)


if __name__ == "__main__":
    main()
