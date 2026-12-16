"""Matched accounting and conditional execution. No search or fallback to the better arm."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from audit_scoped import author, recount
from bench_motifs import (
    DOCS,
    build,
    ids_to_names,
    policy,
    simple,
    source,
    transfer_scale,
    verified,
)
from check_sdpr_metrics import original_metrics, references
from compare_case_skills import match
from eval_motifs import edit_effect, labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from hba_cases import freeze
from learn_interventions import ALL, OUT, REPORT, compare

from tcm_evo.caseskills import (
    consensus,
    interventions,
    local_actions,
    readings,
    slot_edits,
)
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows, publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("agent", "first", "second", "proposal", "front", "back")


def export(dest):
    answers = {}
    with sqlite3.connect((OUT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, raw in db.execute("SELECT key,value FROM responses"):
            record = json.loads(raw)
            fields = record["data"]
            if record["ok"] and (set(fields) != {"skills"} or not isinstance(fields["skills"], list) or
                                 any(set(c) != {"view", "when", "why", "front", "back"} or
                                     len(json.dumps(c)) > 4000 for c in fields["skills"])):
                raise ValueError("unknown answer schema")
            answers[key] = fields if record["ok"] else None
    freeze(dest / "answers.json", answers)


def lock():
    before = read_json(DOCS / "lock.json")
    signed = read_json(DOCS / "submitted.json")
    if policy() != before or digest(before) != signed["lock"]:
        raise ValueError("control drift")
    result = {"question": "change only the four subgroup feedback cells, keep the full-list examples",
              "primary": "paired P@5 against accounting on the same grouped test, exploratory reuse",
              "prior": digest(signed), "bootstrap": 10000, "studies": {},
              "code": {p.name: digest(p.read_text(encoding="utf8")) for p in
                       [Path(__file__), Path(__file__).with_name("learn_interventions.py"),
                        Path(interventions.__file__)]}}
    for study in ALL:
        state = read_json(OUT / study / "state.json")
        if state["config"]["contrast"] != result["code"]["interventions.py"]:
            raise ValueError("different intervention")
        result["studies"][study] = compare(study, state)
    return result


def predict(study, frozen):
    rows, bank = build(study, "test")
    folder = OUT / study / "test"
    ref = frozen["studies"][study]
    decisions = ref["decisions"]
    invalid = bank["invalid"]
    if any(c.target for c in rows):
        raise ValueError("unexpected targets")

    def commit(arm, values):
        rank = ids_to_names(rows, values, invalid)
        publish(folder / arm, rows, rank, score=False, study=study, arm=arm, policy=digest(frozen))

    steps = {"agent": decisions, "first": decisions[:1], "second": decisions[:2],
             "proposal": simple([ref["proposal"]]) if ref["proposal"] else []}
    for part in slot_edits.PARTS:
        steps[part] = [{"rules": {part: d["rules"][part]}} for d in decisions if part in d["rules"]]
    for arm in ARMS:
        values = slot_edits.rank(bank, steps[arm])
        commit(arm, values)
        if study == "sdpr" and arm == "agent":
            past, _, draft, cache = source(study, "test")
            signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, signals, draft)
            scores = transfer_scale(env, np.where(invalid[:, None], bank["id"][:, :20], values))
            info = readings.associations(past, rows, scores)
            rule = read_json(DOCS / "lock.json")["studies"][study]["joint"]
            commit("agent_joint", consensus.order(scores, info, rule, invalid))
    freeze(folder / "pool.json", {"plan": digest(plan(rows)), "pool": digest(bank["id"].tolist())})
    print(study, "saved", flush=True)


def collect(study, rows, frozen):
    prior = read_json(DOCS / "submitted.json")
    old, signed, _ = verified(study, rows, prior["lock"])
    if signed != prior["studies"][study]:
        raise ValueError("changed controls")
    folder = OUT / study / "test"
    if read_json(folder / "pool.json") != {"plan": digest(plan(rows)), "pool": signed["pool"]}:
        raise ValueError("different shortlist")
    ranks = {("accounting_"+k if k in (*ARMS, "agent_joint") else k): v for k, v in old.items()}
    for arm in ARMS + (("agent_joint",) if study == "sdpr" else ()):
        file = folder / arm / "predictions.json"
        if read_json(file)["metadata"] != {"study": study, "arm": arm, "policy": digest(frozen)}:
            raise ValueError("changed method")
        ranks[arm] = match(file, rows)
    return ranks, {"rankings": {k: digest(v) for k, v in ranks.items()}, "pool": signed["pool"]}


def diagnoses(studies):
    records = []
    for name, entry in studies.items():
        for i in slot_edits.ASK:
            pair = entry["history"][i]["comparison"]
            for v, by_k in pair["accounting"].items():
                for k, counts in by_k.items():
                    new = pair["execution"][v][k]
                    if counts["all"] != new["all"]:
                        raise ValueError("full prediction changed")
                    for role in interventions.ROLES:
                        records.append((name, i, v, k, role, counts[role], new[role]))
    out = {}
    for key, selected in [("all", records), ("initial", [x for x in records if x[1] == 0])]:
        out[key] = {}
        for k in ("5", "20"):
            usable = [r for r in selected if r[3] == k]
            a, b = np.array([r[-2:] for r in usable]).T
            out[key][k] = {"n": len(a), "opposite": int((a*b < 0).sum()),
                           "positive": int((a > 0).sum()), "false_positive": int(((a > 0) & (b <= 0)).sum()),
                           "mae": float(abs(a-b).mean())}
    return out

def evaluate(study, frozen, expected):
    past, blind, _, _ = source(study, "test")
    ranks, signed = collect(study, blind, frozen)
    if signed != expected:
        raise ValueError("changed submission")
    rows = labels(study)
    if plan(rows) != plan(blind):
        raise ValueError("changed inputs")
    head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
    before = read_json(DOCS / "scores.json")
    old = before["hba"]["runs"][study] if study in before["hba"]["runs"] else before[study]
    if digest([(c.cid, c.herbs) for c in rows]) != old["targets"]:
        raise ValueError("changed references")
    keys = [(r.key, set(r.herbs)) for r in rows]
    out = {"n": len(rows), "targets": old["targets"], "scores": {}, "edits": {}}
    errors, multi, brief = [], {}, {}
    for arm, pred in ranks.items():
        scores = row_scores(rows, pred, head)
        result = dict(zip(ROW, scores.mean(0).tolist(), strict=True))
        other, _ = recount(pred, keys, head)
        errors.extend(abs(v-result[k]) for k, v in other.items())
        brief[arm] = scores[:, [0, 2, -1]]
        if study == "sdpr":
            metric = metric_rows(rows, pred, ks=(5, 20))
            multi[arm] = np.asarray([[r[k] for k in MULTI] for r in metric])
            result.update(dict(zip(MULTI, multi[arm].mean(0).tolist(), strict=True)))
        if arm not in (*ARMS, "agent_joint") and result != old["scores"][arm.removeprefix("accounting_")]:
            raise ValueError("previous result changed")
        out["scores"][arm] = result
    if not max(errors) < 1e-10:
        raise ValueError("scoring error")
    out["audit"] = {"n": len(errors), "max_error": max(errors)}
    for k in ("accounting_agent", "first", "hidden", "base", "best_fixed"):
        out["edits"][k] = edit_effect(rows, ranks[k], ranks["agent"])
    groups = [c.group if study == "sdpr" else text_key(c.text) for c in rows]
    if study in ("grouped", "sdpr"):
        out["deltas"] = paired(groups, brief, "agent", ("p5", "p20", "tail5"), frozen["bootstrap"])
    if study == "sdpr":
        out["multi"] = paired(groups, multi, "agent_joint", MULTI, frozen["bootstrap"])
        original = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        test = references(DEFAULT_DATA / "test_id.txt")
        out["upstream"] = {k: author(rows, ranks[k], out["scores"][k], original, test)
                           for k in ("agent", "agent_joint")}
    print(study, [round(out["scores"][k]["p5"]*100, 3) for k in ("accounting_agent", "agent", "first")], flush=True)
    return out, groups, brief


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("lock", "predict", "commit", "score"))
    parser.add_argument("--docs", type=Path, default=REPORT)
    a = parser.parse_args()
    frozen = lock()
    if a.job == "lock":
        export(a.docs)
        freeze(a.docs / "lock.json", frozen)
        print(diagnoses(frozen["studies"]))
    if read_json(a.docs / "lock.json") != frozen:
        raise ValueError("protocol drift")
    print(digest(frozen), flush=True)
    if a.job == "predict":
        for study in ALL:
            predict(study, frozen)
    if a.job == "commit":
        manifest = {}
        for study in ALL:
            _, signed = collect(study, source(study, "test")[1], frozen)
            manifest[study] = signed
            print(study, len(signed["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(frozen), "studies": manifest})
    if a.job == "score":
        submitted = read_json(a.docs / "submitted.json")
        if digest(frozen) != submitted["lock"] or set(submitted["studies"]) != set(ALL):
            raise ValueError("incomplete experiment")
        out = {"submitted": digest(submitted), "feedback": diagnoses(frozen["studies"])}
        scores, keys, contrasts = {}, [], []
        for study in ALL:
            result, groups, values = evaluate(study, frozen, submitted["studies"][study])
            if study in ("grouped", "sdpr"):
                out[study] = result
            else:
                scores[study] = result
                keys.extend(groups)
                contrasts.append(values)
        out["hba"] = {"runs": scores, **combined(scores, keys, contrasts, frozen["bootstrap"])}
        freeze(a.docs / "scores.json", out)


if __name__ == "__main__":
    main()
