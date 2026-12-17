"""Seal all selected combination controls, then compare on the previously used cases."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import capacity_fragments as capacity
import numpy as np
from compare_case_skills import match
from composition_cases import PRIMARY, fresh
from eval_motifs import labels
from eval_scoped import paired, row_scores
from fragment_inputs import DOCS, ROOT, STUDIES, freeze, load
from scoped_policy import ids_to_names

from tcm_evo.caseskills import phrase
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

KEYS = ("p5", "tail5")
FAMILIES = ("uniform", "gated")


def selected(spec):
    return sorted({0, spec["grid"]} | {row[-1] for k in FAMILIES for row in spec[k]})


def restore(study, rows, name, signed):
    prior = match(ROOT / study / "test" / name / "predictions.json", rows)
    if digest(prior) != signed["rankings"][name]:
        raise ValueError("different reference")
    return prior


def starting(study, rows, bank, signed):
    prev = restore(study, rows, "base", signed)
    base = phrase.rank(bank, phrase.BASE)
    idx = {h: j for j, h in enumerate(rows[0].vocabulary)}
    for i in np.flatnonzero(bank["repeat"] & ~bank["invalid"]):
        base[i] = [idx[h] for h in prev[rows[i].key]]
    if ids_to_names(rows, base, bank["invalid"]) != prev:
        raise ValueError("different baseline")
    return base


def submit(study, spec, signed, rules):
    _, rows, bank = load(study, "test")
    base = starting(study, rows, bank, signed)
    root = ROOT / study / "capacity" / "test"
    ids = selected(spec)
    if digest(read_json(ROOT / study / "test/evidence.json")) != signed["inputs"]:
        raise ValueError("changed signals")
    with directory_lock(root):
        signature = capacity.seal(root, rows, bank, [rules[j] for j in ids], fixed=base)
    return {"ids": ids, "submission": signature, "n": len(rows)}


def score(study, spec, signed, seal, rules, previous):
    past, blind, bank = load(study, "test")
    root = ROOT / study / "capacity" / "test"
    rec = read_json(root / "plan.json")
    if (seal["ids"] != selected(spec) or rec["rules"] != [rules[j] for j in seal["ids"]]
            or rec["plan"] != plan(blind) or digest(rec) != seal["submission"]):
        raise ValueError("inconsistent test plans")
    pred = restore(study, blind, "agent", signed)
    base = starting(study, blind, bank, signed)
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    if digest([(c.cid, c.herbs) for c in rows]) != previous["targets"] or plan(rows) != plan(blind):
        raise ValueError("different cases")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    values = np.vstack(list(capacity.measure(root, rows, bank, seal["submission"], fixed=base, frequent=head)))
    if len(values) != len(seal["ids"]) or np.any(values[:, bank["repeat"]] != values[:1, bank["repeat"]]):
        raise ValueError("inconsistent replays")
    look = dict(zip(seal["ids"], values, strict=True))
    a = row_scores(rows, pred, head)[:, [0, -1]]
    data = {"base": look[0]/5, "agent": a, "grid": look[spec["grid"]]/5}
    for arm in ("base", "agent"):
        if not np.allclose(data[arm].mean(0), [previous["scores"][arm][k] for k in KEYS], atol=1e-12, rtol=0.):
            raise ValueError("did not reproduce primary study")
    trials = {}
    for k in FAMILIES:
        panels = np.stack([look[path[-1]] for path in spec[k]])
        trials[k] = panels.sum(axis=1)
        data[k] = panels.mean(axis=0)/5
    return groups, data, trials


def summarize(groups, data, trials, *, ci):
    summary = {"n": len(groups), "groups": len(set(groups)), "means": {}, "trials": {}}
    for arm, matrix in data.items():
        summary["means"][arm] = dict(zip(KEYS, matrix.mean(0).tolist(), strict=True))
    for k, totals in trials.items():
        ref = np.rint(data["agent"].sum(axis=0)*5).astype(int)
        summary["trials"][k] = {"hits": totals.tolist(), "better": (totals > ref).sum(axis=0).tolist(),
                                "equal": (totals == ref).sum(axis=0).tolist()}
    if ci:
        summary["deltas"] = paired(groups, data, "agent", KEYS, 10000)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("submit", "score"))
    args = p.parse_args()
    lock = read_json(DOCS / "capacity_lock.json")
    submitted = read_json(DOCS / "submitted.json")
    rules = capacity.menu()
    if (digest(rules) != lock["rules"] or submitted["lock"] != lock["lock"]
            or lock["lock"] != digest(read_json(DOCS / "lock.json"))):
        raise ValueError("changed programs")
    policy = {"lock": digest(lock), "source": digest(submitted),
              "code": {f.name: digest(f.read_text(encoding="utf8")) for f in (Path(__file__), Path(capacity.__file__))}}
    path = DOCS / "capacity_submitted.json"
    if args.action == "submit":
        records = {s: submit(s, lock["studies"][s], submitted["studies"][s], rules) for s in STUDIES}
        if path.exists() and read_json(path)["records"] != records:
            raise ValueError("changed sealed rankings")
        freeze(DOCS / "capacity_checked.json", {"policy": policy, "records": records})
        return
    payload = read_json(DOCS / "capacity_checked.json")
    if payload["records"] != read_json(path)["records"]:
        raise ValueError("changed sealed rankings")
    if payload["policy"] != policy or set(payload["records"]) != set(STUDIES):
        raise ValueError("missing or changed comparisons")
    main_scores = read_json(DOCS / "scores.json")
    if main_scores["submitted"] != digest(submitted):
        raise ValueError("unverified source")
    result = {"signed": digest(payload), "primary": digest(main_scores)}
    cohorts = []
    for study in STUDIES:
        ref = main_scores["hba"]["runs"][study] if study.isdigit() else main_scores[study]
        out = score(study, lock["studies"][study], submitted["studies"][study], payload["records"][study],
                    rules, ref)
        result[study] = summarize(*out, ci=not study.isdigit())
        if study.isdigit():
            cohorts.append(out)
        print(study, {k: round(v["p5"]*100, 3) for k, v in result[study]["means"].items()}, flush=True)
    groups = [v for g, _, _ in cohorts for v in g]
    data = {k: np.vstack([v[k] for _, v, _ in cohorts]) for k in cohorts[0][1]}
    hits = {k: np.sum([t[k] for _, _, t in cohorts], axis=0) for k in FAMILIES}
    result["hba"] = summarize(groups, data, hits, ci=True)
    freeze(DOCS / "capacity.json", result)
    print("pooled", result["hba"]["means"])


if __name__ == "__main__":
    main()
