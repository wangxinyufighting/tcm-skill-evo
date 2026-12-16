"""Freeze and run all local decisions. Only training labels are decoded in this file."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_readings import comparison_files
from compare_case_skills import match
from hba_cases import freeze
from learn_scoped import DOCS, EXP, STUDIES, cohort

from tcm_evo.caseskills import consensus, credit, exchange, readings
from tcm_evo.caseskills import local_actions as act
from tcm_evo.caseskills import local_learning as learner
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

HBA = DOCS.parent / "hba/lock.json"
SDPR = DOCS.parent / "readings/lock_sdpr.json"
BASIC = ("agent", "first", "second", "masked", "proposal", "always", "sham", "uniform",
         "fixed_single", "fixed_pair", "fixed_mix", "probe_best")
TRAINED = ("LR", "text_knn10", "text_knn50")
OLD_SDPR = ("DeepSeek", "RAG", "LR", "kNN50", "MLkNN", "SDPR", "SMGCN42", "V8")
SPLITS = ("valid", "test")


def export(path, target):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        answers = {}
        for key, data in db.execute("SELECT key,value FROM responses"):
            raw = json.loads(data)
            obj = raw["data"]
            if raw["ok"]:
                if set(obj) != {"skills"} or not isinstance(obj["skills"], list):
                    raise ValueError("unrecognized reply")
                for c in obj["skills"]:
                    if set(c) != {"lesson", "scope", "front", "back"} or len(json.dumps(c)) > 4000:
                        raise ValueError("unrecognized field in training export")
            answers[key] = obj if raw["ok"] else None
    freeze(target, answers)


def decision(state, masked):
    cfg, history = state["config"], state["history"]
    if (len(history) != 8 or len(state["proposals"]) != 3 or state["pending"] or cfg["masked"] != masked
            or cfg["prompt"] != digest(learner.PROMPT) or cfg["probes"] != act.PROBES):
        raise ValueError("incomplete curriculum")
    active = []
    for i, h in enumerate(history):
        if h["active"] != [step["key"] for step in active]:
            raise ValueError("unexpected deployed skill")
        if i in learner.DECIDE:
            trial = learner.choose(history[i-1:i+1], state["proposals"][i//2-1], i//2)
            if trial:
                active.append(trial)
            if h.get("adopt") != (trial["key"] if trial else None):
                raise ValueError("invalid promotion")
    if active != state["adopted"]:
        raise ValueError("final policy mismatch")
    return active


def lesson_summary(folder, study):
    shown, hidden = [read_json(folder / name / "state.json") for name in ("shown", "masked")]
    if dict(shown["config"], masked=True) != hidden["config"]:
        raise ValueError("different practice examples or interventions")
    steps = decision(shown, False)
    probes = {k: sum(learner.utility(h["totals"][k]) for h in shown["history"]) for k in act.PROBES}
    initial = list(shown["proposals"][0].values())
    out = {"shown": steps, "masked": decision(hidden, True), "first_proposal": initial[0] if initial else None,
           "probe_best": max(probes, key=probes.get), "states": [digest(shown), digest(hidden)],
           "practice": {k: v["history"] for k, v in (("shown", shown), ("masked", hidden))}}
    if study == "sdpr":
        out["joint"] = read_json(SDPR)["programs"]["original"]["joint"]
    else:
        out["previous"] = read_json(HBA)["runs"][study]["programs"]["agent"]
    return out


def build(root):
    code = [Path(m.__file__) for m in (act, learner, readings, credit, consensus, exchange)]
    code += [Path(__file__).with_name(s) for s in ("learn_scoped.py", "scoped_policy.py", "eval_scoped.py")]
    code += [Path(__file__).with_name(s) for s in ("hba_cases.py", "compare_case_skills.py")]
    return {"primary": "HBA-Net validation folds, five-fold mean per-row P@5, agent",
            "secondary": "previously observed HBA-Net and SDPR tests, exploratory",
            "sdpr_composition": "apply previously learned joint policy separately on the uniform score scale",
            "model": MODEL, "bootstrap": 10000, "prior": [digest(read_json(f)) for f in (HBA, SDPR)],
            "studies": {s: lesson_summary(root / s, s) for s in STUDIES},
            "code": {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in code}}


def predictions(env, programs, keys):
    base = act.order(env, act.ROOT)
    steps = programs["shown"]
    yield "uniform", base
    for name, probe in (("fixed_single", "single"), ("fixed_pair", "pair"), ("fixed_mix", "mix"),
                        ("probe_best", programs["probe_best"])):
        yield name, act.order(env, act.PROBES[probe])
    proposal = programs["first_proposal"]
    yield "proposal", act.replace_ranks(env, base, proposal) if proposal else base
    for label, plan_steps, mode in (("first", [s for s in steps if s["stage"] == 1], "agent"),
                                   ("second", [s for s in steps if s["stage"] <= 2], "agent"),
                                   ("agent", steps, "agent"), ("masked", programs["masked"], "agent"),
                                   ("always", steps, "always"), ("sham", steps, "sham")):
        yield label, act.enact(env, base, plan_steps, keys, mode=mode)[0]


def transfer_scale(env, ranks):
    """Monotone transport of the original score gaps to the new order, with unchanged unranked order."""
    p = env["p"]
    raw = p+1.2*env["x"]*(.13/(p+.03))**.32+env["draft"]
    ordered = np.argsort(-raw, axis=1, kind="stable")
    scores = np.take_along_axis(raw, ordered, axis=1)
    mask = np.ones_like(raw, bool)
    np.put_along_axis(mask, ranks, False, axis=1)
    kept = ordered[np.take_along_axis(mask, ordered, axis=1)].reshape(len(ranks), -1)
    result = np.empty_like(scores)
    np.put_along_axis(result, np.hstack((ranks, kept)), scores, axis=1)
    return result


def ids_to_names(rows, rank, invalid):
    result = {}
    for r, values, empty in zip(rows, rank, invalid, strict=True):
        if not empty and (len(values) != 20 or len(set(values)) != 20 or min(values) < 0):
            raise ValueError("unexpected nonempty rank")
        names = [] if empty else [r.vocabulary[i] for i in values]
        if result.setdefault(r.key, names) != names:
            raise ValueError("conflicting ranks for same input")
    return result


def forecast(exp, lock, study, which):
    entry = lock["studies"][study]
    past, rows, draft, folder = cohort(exp, study, which)
    if any(r.target for r in rows):
        raise ValueError("expected blind cases")
    if study == "sdpr":
        ref = read_json(SDPR)
        if (digest(plan(rows)) != ref["queries"][which]
                or digest(past[0].vocabulary) != ref["vocab"]):
            raise ValueError("changed SDPR input")
    elif digest(read_json(exp / "hba/dataset.json")) != digest(read_json(HBA)["dataset"]):
        raise ValueError("changed HBA-Net data")
    path = exp / "scoped" / study / which
    signals = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    env = act.environment(past, rows, signals, draft)
    invalid = env.get("invalid", np.zeros(len(rows), bool))
    summary = {}

    def commit(label, matrix):
        rank = ids_to_names(rows, matrix, invalid)
        publish(path / label, rows, rank, score=False, policy=digest(lock), arm=label, study=study)
        summary[label] = digest(rank)

    if study != "sdpr":
        commit("previous", exchange.predict(signals, entry["previous"]))
    for label, matrix in predictions(env, entry, [r.key for r in rows]):
        commit(label, matrix)
        if study == "sdpr" and label in ("uniform", "agent"):
            scores = transfer_scale(env, matrix)
            association = readings.associations(past, rows, scores)
            commit(label+"_joint", consensus.order(scores, association, entry["joint"], invalid))
    fired = [act.scope(env, step["card"]["scope"]).tolist() for step in entry["shown"] if step["stage"] > 1]
    freeze(path / "frozen.json", {"masks": fired, "hashes": summary, "plan": digest(plan(rows))})
    print("committed", study, which, len(rows), len(summary), flush=True)


def files(exp, study, split):
    path = exp / "scoped" / study / split
    extra = ("agent_joint", "uniform_joint") if study == "sdpr" else ("previous",)
    internal = {k: path / k / "predictions.json" for k in BASIC+extra}
    if study == "sdpr":
        refs = comparison_files(exp, "original", split)
        external = {k: refs[k] for k in OLD_SDPR}
        external.update({k: exp / "readings/original" / split / k / "predictions.json"
                         for k in ("reader", "joint")})
    else:
        base = exp / "hba" / study if split == "test" else path
        external = {k: base / "controls" / k / "predictions.json" for k in TRAINED}
    return internal, external


def verify(exp, study, which, rows, policy_sha):
    path = exp / "scoped" / study / which
    frozen = read_json(path / "frozen.json")
    main, external = files(exp, study, which)
    if frozen["plan"] != digest(plan(rows)) or set(frozen["hashes"]) != set(main):
        raise ValueError("missing rankings or changed cases")
    signed = {}
    if study == "sdpr":
        old = read_json(SDPR.parent / ("original_"+which) / "comparison.json")["rankings"]
        signed = {k: old[k] for k in external}
    elif which == "test":
        old = read_json(HBA.parent / "submitted.json")["rankings"][study]
        signed = {k: old[k] for k in external}
        signed["previous"] = old["agent"]
        signed["uniform"] = old["uniform"]
    forecasts = {}
    for k, file in {**main, **external}.items():
        rank = match(file, rows)
        checksum = digest(rank)
        if k in signed and checksum != signed[k]:
            raise ValueError(f"previous submissions have changed for {k}")
        if k in main and (checksum != frozen["hashes"][k] or read_json(file)["metadata"] != {
                "policy": policy_sha, "arm": k, "study": study}):
            raise ValueError("replaced submission")
        forecasts[k] = rank
    return forecasts, frozen["masks"]


def submission(forecasts, masks):
    return {"rankings": {k: digest(rank) for k, rank in forecasts.items()}, "activations": digest(masks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    parser.add_argument("--exp", type=Path, default=EXP)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--studies", choices=STUDIES, nargs="+", default=STUDIES)
    a = parser.parse_args()
    if a.source and a.job != "audit":
        parser.error("alternative training trajectories only allowed for audit")
    path = a.exp / "scoped"
    policy = build(a.source or path)
    if a.job == "lock":
        export(path / "learning.sqlite", a.docs / "answers.json")
        freeze(a.docs / "lock.json", policy)
    if read_json(a.docs / "lock.json") != policy:
        raise ValueError("experiment signature mismatch")
    print("verified", digest(policy), flush=True)
    if a.job == "predict":
        for study in a.studies:
            for which in SPLITS:
                forecast(a.exp, policy, study, which)
    if a.job == "commit":
        before = {}
        for study in STUDIES:
            for which in SPLITS:
                _, rows, _, _ = cohort(a.exp, study, which)
                forecasts, masks = verify(a.exp, study, which, rows, digest(policy))
                before[f"{study}_{which}"] = submission(forecasts, masks)
                del forecasts
                print(study, which, len(rows), "verified", flush=True)
        freeze(a.docs / "submitted.json", {"policy": digest(policy), "studies": before})


if __name__ == "__main__":
    main()
