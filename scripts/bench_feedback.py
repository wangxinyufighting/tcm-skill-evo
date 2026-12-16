"""Check the two feedback ablations and bind new predictions to the previous blind rankings."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_procedure as parent
import numpy as np
from audit_procedure import retention
from check_motifs import install_record
from compare_case_skills import match
from feedback_cases import DOCS, ROOT, STUDIES, build, domains, fc, restore
from hba_cases import freeze
from scoped_policy import ids_to_names

from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

BASELINES = ("agent", "hidden", "grid")
ARMS = (*BASELINES, *fc.ARMS)


def export(doc):
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        replies = {}
        for key, raw in db.execute("SELECT key,value FROM responses"):
            result = json.loads(raw)
            answer = result["data"]
            if result["ok"] and (set(answer) != {"skills"} or not isinstance(answer["skills"], list)
                                 or any(set(s) != {"why", "default", "exceptions"} or len(json.dumps(s)) > 4000
                                        for s in answer["skills"])):
                raise ValueError("unrecognized reply")
            replies[key] = answer if result["ok"] else None
    freeze(doc / "answers.json", replies)


def verify(folder, ref, domain, arm):
    state = read_json(folder / "state.json")
    if read_json(folder / "channel.json") != {"domain": domain, "arm": arm,
                                              "algorithm": digest(Path(fc.__file__).read_text(encoding="utf8"))}:
        raise ValueError("different intervention")
    info = parent.check(state, domain, "shown")
    if ref["config"] != state["config"]:
        raise ValueError("different training input")
    for i, (old, h) in enumerate(zip(ref["history"], state["history"], strict=True)):
        if (old["targets"] != h["targets"] or old["support"] != h["support"] or
                any(h["totals"][k] != old["totals"][k] or h["effects"][k] != old["effects"][k]
                    for k in fc.mem.menu(domain))):
            raise ValueError("changed training stream")
        for k, sub in (("submission", "rollouts"), ("feedback", "feedback")):
            if k in h and digest(read_json(folder / sub / f"{i:02d}.json")) != h[k]:
                raise ValueError("changed trial")
    return {**info, "retention": retention(state, domain, True)}


def study_lock(path, study, prior):
    states = {}
    for domain in domains(study):
        before = parent.ROOT / study / domain
        ref = read_json(before / "shown/state.json")
        if digest(ref) != prior[domain]["shown"]["state"]:
            raise ValueError("unexpected parent")
        states[domain] = {arm: verify(path / study / domain / arm, ref, domain, arm) for arm in fc.ARMS}
    return states


def policy(path):
    previous = read_json(parent.DOCS / "lock.json")
    if previous != parent.policy():
        raise ValueError("unverified parent")
    files = [Path(__file__), Path(fc.__file__), Path(__file__).with_name("eval_feedback.py"),
             Path(__file__).with_name("feedback_cases.py")]
    return {"parent": digest(previous), "bootstrap": 10000, "model": previous["model"],
            "source": {f.name: digest(f.read_text(encoding="utf8")) for f in files},
            "primary": "HBA mean P@5: full minus table, full minus examples",
            "studies": {s: study_lock(path, s, previous["studies"][s]) for s in STUDIES}}


def execute(domain, bank, new, prior):
    api = fc.mem.DOMAINS[domain]
    ops = {k: api.rank(bank, v) for k, v in fc.mem.menu(domain).items()}
    masks = api.bands(bank)
    cards = {k: v for k, v in parent.plans(prior).items() if k in BASELINES}
    for arm, spec in new.items():
        cards[arm] = spec["programs"][spec["decisions"][-1]["selected"]]
    return {k: fc.mem.execute(ops, masks, card) for k, card in cards.items()}


def predict(study, lock):
    rows, bank = build(study, "test")
    past, blind, _, _ = parent.source(study, "test")
    if plan(rows) != plan(blind) or any(c.target for c in rows):
        raise ValueError("not blinded")
    old = read_json(parent.DOCS / "lock.json")["studies"][study]
    ref = read_json(parent.DOCS / "submitted.json")
    if ref["lock"] != lock["parent"]:
        raise ValueError("changed prior rankings")
    entry = lock["studies"][study]
    general = execute("read", bank, entry["read"], old["read"])
    known = {text_key(r.text) for r in past}
    index = [i for i, r in enumerate(rows) if text_key(r.text) in known]
    if "repeat" in entry:
        sub, data = restore(study, "test")
        if plan(sub) != plan([rows[i] for i in index]) or not np.array_equal(bank["id"][index], data["id"]):
            raise ValueError("replay routed to different cases")
        alt = execute("repeat", data, entry["repeat"], old["repeat"])
        for k in ARMS:
            general[k][index] = alt[k]
    elif index:
        raise ValueError("unexpected overlap")
    for k in ARMS:
        prediction = ids_to_names(rows, general[k], bank["invalid"])
        if k in BASELINES and digest(prediction) != ref["studies"][study]["rankings"][k]:
            raise ValueError("failed to reproduce original policy")
        publish(ROOT / study / "test" / k, rows, prediction, score=False, policy=digest(lock), study=study, arm=k)
    print(study, len(rows), len(index), flush=True)


def collect(study, rows, lock):
    values = {}
    for k in ARMS:
        path = ROOT / study / "test" / k / "predictions.json"
        if read_json(path)["metadata"] != {"arm": k, "study": study, "policy": digest(lock)}:
            raise ValueError("unbound method")
        values[k] = match(path, rows)
    return values, {"plan": digest(plan(rows)), "rankings": {k: digest(v) for k, v in values.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    if (a.job == "audit") != bool(a.replay) or (a.restore and not a.replay):
        p.error("audit requires --replay, with optional --restore")
    lock = policy(a.replay or ROOT)
    if a.job == "lock":
        export(a.docs)
        freeze(a.docs / "lock.json", lock)
    if lock != read_json(a.docs / "lock.json"):
        raise ValueError("policy changed")
    print("verified", digest(lock), flush=True)
    if a.restore:
        for study in STUDIES:
            for name in domains(study):
                for arm in fc.ARMS:
                    folder = Path(study) / name / arm
                    for f in (a.replay / folder).rglob("*.json"):
                        install_record(f, ROOT / f.relative_to(a.replay))
    if a.job == "predict":
        for s in STUDIES:
            predict(s, lock)
    if a.job == "commit":
        signed = {s: collect(s, parent.source(s, "test")[1], lock)[1] for s in STUDIES}
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": signed})


if __name__ == "__main__":
    main()
