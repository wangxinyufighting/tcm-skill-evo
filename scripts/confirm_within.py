"""Offline policy replay on the frozen proposal stream. No new model calls or changed proposals."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from composition_cases import PRIMARY, fresh
from eval_bridge import KEYS
from eval_motifs import labels
from eval_scoped import paired, row_scores
from learn_within import (
    DOCS,
    PRIOR,
    ROOT,
    STUDIES,
    cases,
    freeze,
    inputs,
    reopen,
    within,
)
from scoped_policy import ids_to_names

from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

FOLDER = DOCS / "confirmation"
STRATEGIES = ("original", "confirm", "tail", "both")
CONTROLS = ("parent", "agent", "hidden", "first", "grid", "old_grid", "zero")


def gain(windows, selected, old):
    return [[w[selected][j]-w[old][j] for j in (0, 1)] for w in windows]


def screen(decisions, counts, option):
    """Only assess original winners. A veto changes future comparisons to the retained incumbent."""
    if option not in STRATEGIES or len(counts) != 8 or len(decisions) != 3:
        raise ValueError("unknown screen or incomplete course")
    accepted, log = "parent", []
    for stage, decision in enumerate(decisions, 1):
        new = decision["selected"]
        if new == decision["incumbent"]:
            continue
        gate = counts[stage*2-1:stage*2+1]
        check = counts[stage*2+1]
        delta = gain(gate, new, accepted)
        verify = gain([check], new, accepted)[0]
        keep = min(v[0] for v in delta) >= 0 and sum(v[0] for v in delta) > 0
        if option in ("confirm", "both"):
            keep &= verify[0] >= 0
        if option in ("tail", "both"):
            keep &= sum(v[1] for v in delta) >= 0
        log.append({"stage": stage, "old": accepted, "new": new, "gate": delta, "next": verify, "pass": keep})
        if keep:
            accepted = new
    if option == "original" and accepted != decisions[-1]["selected"]:
        raise ValueError("did not reproduce original")
    return {"selected": accepted, "trials": log}


def practice(root, study, mode, spec, windows, head):
    state = read_json(ROOT / study / mode / "state.json")
    if digest(state) != spec["state"]:
        raise ValueError("changed learning")
    counts = []
    for i, (group, h) in enumerate(zip(windows, state["history"], strict=True)):
        file = root / study / mode / f"rollouts/{i:02d}.json"
        trial = read_json(file)
        if digest(trial) != h["submission"] or trial["plan"] != plan(group):
            raise ValueError("missing or changed forecasts")
        if digest([(r.cid, r.herbs) for r in group]) != h["targets"]:
            raise ValueError("modified references")
        ids = {name: j for j, name in enumerate(group[0].vocabulary)}
        targets = [{ids[v] for v in r.herbs} for r in group]
        common = {ids[v] for v in head}
        values = {}
        for k, order in trial["rankings"].items():
            if k != "parent" and not k.startswith("r"):
                continue
            hits = [set(a[:5]) & y for a, y in zip(order, targets, strict=True)]
            values[k] = [sum(map(len, hits)), sum(len(v-common) for v in hits)]
            if values[k][0] != h["totals"][k][0]:
                raise ValueError("practice recount")
        counts.append(values)
    return {k: screen(state["decisions"], counts, k) for k in STRATEGIES}


def selection(root):
    lock, scores = (read_json(DOCS / (k+".json")) for k in ("lock", "scores"))
    out = {}
    for s in STUDIES:
        past, rows, _, _ = cases(s, "practice")
        head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
        windows = [[rows[j] for j in pos] for pos in schedule(rows, 8)]
        out[s] = {m: practice(root, s, m, lock["studies"][s][m], windows, head) for m in reopen.MODES}
        print(s, [v["selected"] for v in out[s]["shown"].values()], flush=True)
    return {"lock": digest(lock), "scores": digest(scores), "code": digest(Path(__file__).read_text(encoding="utf8")),
            "studies": out}


def forecasts(study, selected, lock, previous, create):
    if create:
        past, rows, env = inputs(study, "test")
    else:
        past, rows, _, _ = cases(study, "test")
    if any(r.target for r in rows):
        raise ValueError("expected blind inputs")
    folder = ROOT / study / "test"
    source = {"parent": PRIOR / study / "test/agent", "old_grid": PRIOR / study / "test/grid"}
    out = {k: match(source.get(k, folder / k) / "predictions.json", rows) for k in CONTROLS}
    for k in CONTROLS:
        if digest(out[k]) != previous["studies"][study]["rankings"][k]:
            raise ValueError("different published control")
    for m, items in selected["studies"][study].items():
        for condition, spec in items.items():
            ref = "agent" if m == "shown" else "hidden"
            name = m+"_"+condition
            dest = ROOT / study / "confirmation" / name
            if create:
                rule = lock["studies"][study][m]["rules"][spec["selected"]]
                pred = ids_to_names(rows, within.rank(env, rule), env["invalid"])
                for i in np.flatnonzero(env["repeat"]):
                    key = rows[i].key
                    pred[key] = out["parent"][key]
                publish(dest, rows, pred, score=False, policy=digest(selected), arm=name)
            ranking = match(dest / "predictions.json", rows)
            if condition == "original" and out[ref] != ranking:
                raise ValueError("changed original policy")
            if any(sorted(ranking[k]) != sorted(v) for k, v in out["parent"].items()):
                raise ValueError("changed twenty")
            if condition != "original":
                out[name] = ranking
    return past, rows, out


def evaluate(study, past, blind, ranks, original):
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    if plan(rows) != plan(blind) or digest([(r.cid, r.herbs) for r in rows]) != original["targets"]:
        raise ValueError("changed evaluation")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    values = {k: row_scores(rows, v, head)[:, [0, 2, -1]] for k, v in ranks.items()}
    means = {k: dict(zip(KEYS, v.mean(0).tolist(), strict=True)) for k, v in values.items()}
    for k in CONTROLS:
        if any(abs(means[k][j]-original["scores"][k][j]) > 1e-10 for j in KEYS):
            raise ValueError("changed comparator")
    result = {"n": len(rows), "means": means}
    if not study.isdigit():
        result["deltas"] = paired(groups, values, "agent", KEYS, 10000)
    return result, groups, values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("select", "submit", "score"))
    p.add_argument("--replay", type=Path, default=ROOT)
    a = p.parse_args()
    if a.command == "select":
        freeze(FOLDER / "decisions.json", selection(a.replay))
        return
    selected = read_json(FOLDER / "decisions.json")
    lock, signed, scores = (read_json(DOCS / (k+".json")) for k in ("lock", "submitted", "scores"))
    if (selected["lock"] != digest(lock) or selected["scores"] != digest(scores) or signed["lock"] != digest(lock)
            or scores["submitted"] != digest(signed)
            or selected["code"] != digest(Path(__file__).read_text(encoding="utf8"))):
        raise ValueError("different source")
    submit = a.command == "submit"
    spec = {"selection": digest(selected), "studies": {}}
    sealed = None if submit else read_json(FOLDER / "submitted.json")
    results, runs, groups, slices = {}, {}, [], []
    for study in STUDIES:
        past, rows, ranks = forecasts(study, selected, lock, signed, submit)
        record = {k: digest(v) for k, v in ranks.items()}
        spec["studies"][study] = record
        print(study, len(record), flush=True)
        if submit:
            continue
        if sealed["selection"] != spec["selection"] or record != sealed["studies"][study]:
            raise ValueError("uncommitted forecast")
        previous = scores["hba"]["runs"][study] if study.isdigit() else scores[study]
        item, ids, brief = evaluate(study, past, rows, ranks, previous)
        if study.isdigit():
            runs[study] = item
            groups.extend(ids)
            slices.append(brief)
        else:
            results[study] = item
    if submit:
        freeze(FOLDER / "submitted.json", spec)
        return
    matrix = {k: np.vstack([v[k] for v in slices]) for k in slices[0]}
    results["hba"] = {"runs": runs, "deltas": paired(groups, matrix, "agent", KEYS, 10000),
                      "means": {k: dict(zip(KEYS, v.mean(0).tolist(), strict=True)) for k, v in matrix.items()}}
    freeze(FOLDER / "scores.json", {"submission": digest(spec), **results})


if __name__ == "__main__":
    main()
