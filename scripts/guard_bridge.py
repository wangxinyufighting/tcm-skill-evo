"""Replay terminal rules against their own defaults on the never-admitted last training window."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import recount
from bench_bridge import (
    DOCS,
    ROOT,
    STUDIES,
    bridge,
    domains,
    ids_to_names,
    make,
    match,
    materialize,
    source,
)
from bench_order_bridge import FOLDS, PAPER, PRESENTATIONS, RUN
from compare_case_skills import paired_ci
from eval_bridge import KEYS, PRIMARY, ROW, fresh, labels, row_scores
from hba_cases import freeze

from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

OUT = ROOT / "guard"
REPORT = DOCS / "guard"


def contributions(history, name, card):
    """First-match effects relative to this program's default, with disjoint contributions."""
    stats = history["effects"]
    diff = np.subtract(stats[name], stats[card["default"]])
    clauses = card["exceptions"]
    if not clauses:
        if diff.any():
            raise ValueError("empty program changed rankings")
        return []
    if len(clauses) > 2:
        raise ValueError("expected at most two exceptions")
    index = 1 + bridge.SCOPES.index(clauses[0]["when"])
    if stats[name][index] != stats[clauses[0]["use"]][index]:
        raise ValueError("misaligned first condition")
    first, remaining = diff[index], diff[0]-diff[index]
    if len(clauses) == 1 and remaining.any():
        raise ValueError("marginal does not equal total")
    return [first.tolist(), remaining.tolist()][:len(clauses)]


def screen(card, evidence):
    if len(evidence) != len(card["exceptions"]):
        raise ValueError("missing support")
    revised = []
    for rule, (front, twenty) in zip(card["exceptions"], evidence, strict=True):
        ok = front > 0 and 16*front+twenty > 0
        # Preserve precedence. Removing the rule could hand its cases to a different exception.
        revised.append(dict(rule, use=rule["use"] if ok else card["default"]))
    return dict(card, exceptions=revised)


def check(state, entry):
    history, decisions = state["history"], state["decisions"]
    if (digest(state) != entry["state"] or decisions != entry["decisions"]
            or len(history) != 2*len(decisions)+2):
        raise ValueError("different trials")
    name = decisions[-1]["selected"]
    if name != history[-1]["active"]:
        raise ValueError("incorrect timing")
    card = entry["rules"][name]
    evidence = contributions(history[-1], name, card)
    admission = []
    if name != "keep":
        j = next(i for i, d in enumerate(decisions) if d["selected"] == name)
        admission = [contributions(h, name, card) for h in history[2*j+1:2*j+3]]
        if not all(h["active"] == decisions[j]["incumbent"] for h in history[2*j+1:2*j+3]):
            raise ValueError("incorrect control")
    return {"trial": entry["state"], "name": name, "source": card, "guarded": screen(card, evidence),
            "admission": admission, "last": evidence, "holdout": history[-1]["submission"]}


def orders(study):
    return PRESENTATIONS if study in FOLDS else ("initial",)


def policy(order_runs):
    primary, extra = (read_json(p / "lock.json") for p in (DOCS, PAPER))
    signed, rerun = (read_json(p / "submitted.json") for p in (DOCS, PAPER))
    if (digest(primary) != signed["lock"] or digest(extra) != rerun["spec"]["lock"]
            or digest(primary) != extra["source"] or digest(primary) != read_json(DOCS / "audit.json")["lock"]
            or digest(extra) != read_json(PAPER / "audit.json")["lock"]):
        raise ValueError("missing earlier commitments")
    for file in (Path(bridge.__file__), Path(__file__).with_name("learn_bridge.py")):
        if primary["code"][file.name] != digest(file.read_text(encoding="utf8")):
            raise ValueError("changed transfer training source")
    stats = {}
    for study in STUDIES:
        stats[study] = {}
        for domain in domains(study):
            by_order = {}
            for order in orders(study):
                entry = (primary["studies"][study][domain] if order == "initial"
                         else extra["studies"][study][domain][order])
                folder = (ROOT if order == "initial" else order_runs / order) / study / domain
                by_order[order] = {mode: check(read_json(folder / mode / "state.json"), entry[mode])
                                   for mode in bridge.CHANNELS}
            stats[study][domain] = by_order
    return {"plans": stats, "original": digest(signed), "display": digest(rerun), "bootstrap": 10000,
            "code": digest(Path(__file__).read_text(encoding="utf8"))}


def actions(domain, entry, bank):
    masks, choices = bridge.conditions(bank, domain), bridge.tools(bank)
    out = {}
    for order, channels in entry.items():
        for mode, card in channels.items():
            prefix = order+"_"+mode+"_"
            for variant in ("source", "guarded"):
                out[prefix+variant] = bridge.execute(choices, masks, card[variant])
            out[prefix+"default"] = choices[card["source"]["default"]].copy()
    return out


def predict(study, past, rows, lock):
    if any(c.target for c in rows):
        raise ValueError("unblinded")
    seen = {text_key(c.text) for c in past}
    pos = [i for i, c in enumerate(rows) if text_key(c.text) in seen]
    out, invalid = {}, None
    if bool(pos) != ("repeat" in domains(study)):
        raise ValueError("invalid course assignment")
    for domain in domains(study):
        cases, bank = make(study, domain, "test")
        if plan(cases) != plan(rows if domain == "read" else [rows[i] for i in pos]):
            raise ValueError("invalid cases")
        materialize(study, domain, "test", cases, bank)
        data = actions(domain, lock["plans"][study][domain], bank)
        if domain == "read":
            out, invalid = data, bank["invalid"]
        else:
            if not np.array_equal(invalid[pos], bank["invalid"]):
                raise ValueError("different invalid cases")
            for key in out:
                out[key][pos] = data[key]
    for key, value in out.items():
        rank = ids_to_names(rows, value, invalid)
        publish(OUT / study / key, rows, rank, score=False, lock=digest(lock), name=key)


def gather(study, rows, lock):
    if any(c.target for c in rows):
        raise ValueError("unblinded")
    main = read_json(DOCS / "submitted.json")["studies"][study]["rankings"]
    other = read_json(PAPER / "submitted.json")["rankings"]
    ranks = {}
    for order in orders(study):
        for mode in bridge.CHANNELS:
            ref = "agent" if mode == "shown" else "hidden"
            prefix = order+"_"+mode+"_"
            for variant in ("source", "guarded", "default"):
                key = prefix+variant
                path = OUT / study / key / "predictions.json"
                if read_json(path)["metadata"] != {"lock": digest(lock), "name": key}:
                    raise ValueError("different policy")
                ranks[key] = match(path, rows)
            expected = main[ref] if order == "initial" else other[study][order+"_"+ref]
            if digest(ranks[prefix+"source"]) != expected:
                raise ValueError("different input policy")
    if digest(ranks["initial_shown_default"]) != main["uniform"]:
        raise ValueError("changed default policy")
    for key in ("grid", "all_context", "keep"):
        ranks[key] = match(ROOT / study / "test" / key / "predictions.json", rows)
        if digest(ranks[key]) != main[key]:
            raise ValueError("changed comparison")
    return ranks


def paired(groups, scores, displays, count):
    # Pair scores by row before clustering so a display repeat never counts as an independent row.
    subset = {}
    for mode in bridge.CHANNELS:
        for variant in ("source", "guarded", "default"):
            name = mode+"_"+variant
            subset[name] = np.mean([scores[o+"_"+name] for o in displays], axis=0)
    for k in ("grid", "all_context", "keep"):
        subset[k] = scores[k]
    pairs = ["shown_source", "shown_default", "hidden_guarded", "grid", "all_context", "keep"]
    diff = np.hstack([subset["shown_guarded"] - subset[k] for k in pairs])
    lower, upper = paired_ci(groups, diff, repeats=count).T
    effects = {}
    for i, ref in enumerate(pairs):
        effects[ref] = {}
        for j, key in enumerate(KEYS):
            p = i*len(KEYS)+j
            effects[ref][key] = {"delta": float(diff[:, p].mean()), "ci95": [float(lower[p]), float(upper[p])]}
    return {"means": {k: dict(zip(KEYS, a.mean(0).tolist(), strict=True)) for k, a in subset.items()},
            "deltas": effects, "displays": list(displays), "n": len(groups), "groups": len(set(groups))}


def evaluate(study, past, rows, predictions):
    gold = fresh("test", blind=False) if study == PRIMARY else labels(study)
    book = read_json(DOCS / "scores.json")
    prior = book["hba"]["runs"][study] if study in FOLDS else book[study]
    if plan(rows) != plan(gold) or digest([(r.cid, r.herbs) for r in gold]) != prior["targets"]:
        raise ValueError("changed targets")
    head = {h for h, _ in Counter(h for c in past for h in c.herbs).most_common(20)}
    ids = [c.group if study == "sdpr" else text_key(c.text) for c in gold]
    keys = [(c.key, set(c.herbs)) for c in gold]
    brief, metrics, errors = {}, {}, []
    for k, ranks in predictions.items():
        matrix = row_scores(gold, ranks, head)
        metrics[k] = dict(zip(ROW, matrix.mean(0).tolist(), strict=True))
        brief[k] = matrix[:, [0, 2, -1]]
        check_metrics, _ = recount(ranks, keys, head)
        errors.extend(abs(metrics[k][m]-v) for m, v in check_metrics.items())
    if not max(errors) < 1.e-10:
        raise ValueError("bad recount")
    for k, name in (("initial_shown_source", "agent"), ("initial_hidden_source", "hidden"),
                    ("initial_shown_default", "uniform"), ("grid", "grid")):
        if any(metrics[k][v] != prior["scores"][name][v] for v in ROW):
            raise ValueError("changed benchmark")
    return ids, brief, {"n": len(gold), "targets": prior["targets"], "scores": metrics,
                        "audit": {"max_error": max(errors), "checked": len(errors)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("predict", "score"))
    p.add_argument("--order-run", type=Path, default=RUN)
    a = p.parse_args()
    lock = policy(a.order_run)
    path = REPORT / "submitted.json"
    if a.job == "predict":
        freeze(REPORT / "policy.json", lock)
        signatures = {}
        for study in STUDIES:
            past, rows, _, _ = source(study, "test")
            predict(study, past, rows, lock)
            signatures[study] = {k: digest(v) for k, v in gather(study, rows, lock).items()}
            print("sealed", study, len(signatures[study]), flush=True)
        freeze(path, {"policy": digest(lock), "rankings": signatures})
        return
    signed = read_json(path)
    if (lock != read_json(REPORT / "policy.json") or signed["policy"] != digest(lock)
            or set(signed["rankings"]) != set(STUDIES)):
        raise ValueError("incomplete commitment")
    report = {"submitted": digest(signed), "studies": {}}
    pooled, groups = [], []
    for study in STUDIES:
        past, rows, _, _ = source(study, "test")
        ranks = gather(study, rows, lock)
        if {k: digest(v) for k, v in ranks.items()} != signed["rankings"][study]:
            raise ValueError("changed forecast")
        keys, brief, entry = evaluate(study, past, rows, ranks)
        if study in FOLDS:
            pooled.append(brief)
            groups.extend(keys)
        else:
            entry["effects"] = paired(keys, brief, orders(study), lock["bootstrap"])
        report["studies"][study] = entry
        print(study, {k: round(100*v["p5"], 4) for k, v in entry["scores"].items()
                      if k.startswith("initial_shown")}, flush=True)
    matrix = {k: np.vstack([b[k] for b in pooled]) for k in pooled[0]}
    report["hba"] = paired(groups, matrix, PRESENTATIONS, lock["bootstrap"])
    report["initial"] = paired(groups, matrix, ("initial",), lock["bootstrap"])
    freeze(REPORT / "scores.json", report)


if __name__ == "__main__":
    main()
