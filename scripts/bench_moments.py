"""Lock case-authored joint reading programs, matched controls and all test lists."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_compositions as earlier
import numpy as np
from compare_case_skills import match
from composition_cases import source
from hba_cases import freeze
from moment_cases import OUT, PREVIOUS, REPORT, STUDIES, build
from scoped_policy import ids_to_names, transfer_scale

from tcm_evo.caseskills import (
    compositions,
    consensus,
    local_actions,
    moments,
    readings,
    slot_edits,
)
from tcm_evo.caseskills import moment_rules as rules
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json


def export(path):
    replies = {}
    with sqlite3.connect((OUT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, raw in db.execute("SELECT key,value FROM responses"):
            response = json.loads(raw)
            item = response["data"]
            if response["ok"] and (set(item) != {"skills"} or not isinstance(item["skills"], list) or
                                    any(set(c) != {"why", *rules.BANDS} or len(json.dumps(c)) > 4000
                                        for c in item["skills"])):
                raise ValueError("unrecognized training response")
            replies[key] = item if response["ok"] else None
    freeze(path, replies)


def check(state, mode):
    history = state["history"]
    if (len(history) != 8 or len(state["proposals"]) != 3 or state["config"]["mode"] != mode or
            state["config"]["algorithm"] != digest(Path(rules.__file__).read_text(encoding="utf8"))):
        raise ValueError("invalid record")
    programs = {"base": rules.BASE}
    decisions, active = [], "base"
    for i, h in enumerate(history):
        if h["active"] != active or set(h["totals"]) != set(rules.PROBES) | set(programs):
            raise ValueError("missing or retroactive arm")
        if sum(h["support"]) != h["n"]:
            raise ValueError("changed groups")
        for k, values in h["totals"].items():
            diff = [x-y for x, y in zip(values, h["totals"]["base"], strict=True)]
            if h["effects"][k][0] != diff or np.sum(h["effects"][k][1:], axis=0).tolist() != diff:
                raise ValueError("inconsistent effects")
        if i in slot_edits.ADOPT:
            chosen = compositions.choose(history[i-1:i+1], state["proposals"][i//2-1], active)
            decisions.append(chosen)
            active = chosen["selected"]
        if i in slot_edits.ASK:
            programs.update(state["proposals"][i//2])
    if decisions != state["decisions"]:
        raise ValueError("changed admissions")
    return {"state": digest(state), "programs": programs, "decisions": decisions,
            "first_offer": next(iter(state["proposals"][0]), "base")}


def selection(path):
    states = {k: read_json(path / k / "state.json") for k in rules.MODES}
    result = {k: check(v, k) for k, v in states.items()}
    shown, hidden = states["shown"], states["hidden"]
    if dict(hidden["config"], mode="shown") != shown["config"]:
        raise ValueError("different grouping or input")
    for a, b in zip(shown["history"], hidden["history"], strict=True):
        if a["targets"] != b["targets"] or any(a["effects"][k] != b["effects"][k] for k in rules.PROBES):
            raise ValueError("different case evidence")
    effects = {k: np.sum([h["effects"][k] for h in shown["history"]], axis=0).tolist() for k in rules.PROBES}
    result["support"] = np.sum([h["support"] for h in shown["history"]], axis=0).tolist()
    result["effects"] = effects
    result["grid"] = max(effects, key=lambda k: 16*effects[k][0][0]+effects[k][0][1])
    return result


def policy(path=OUT):
    modules = (rules, moments, compositions, consensus, local_actions, readings, slot_edits, earlier)
    files = [Path(m.__file__) for m in modules]
    files.extend(Path(__file__).with_name(k+".py") for k in
                 ("learn_moments", "moment_cases", "bench_moments", "eval_moments", "composition_cases",
                  "eval_scoped", "eval_motifs", "audit_scoped", "scoped_policy", "compare_case_skills"))
    previous = read_json(PREVIOUS / "submitted.json")
    data = {"primary": "exploratory five HBA partitions per-row P@5 vs earlier_agent, hidden, grid and pilot",
            "secondary": "two previous text groups, SDPR, growth and uniform execution",
            "previous": digest(previous), "model": MODEL, "bootstrap": 10000,
            "code": {f.name: digest(f.read_text(encoding="utf8")) for f in files}, "studies": {}}
    for study in STUDIES:
        entry = selection(path / study)
        entry["inputs"] = {part: digest(read_json(OUT / study / part / "moments.json"))
                           for part in ("practice", "test")}
        if study == "sdpr":
            entry["joint"] = read_json(PREVIOUS / "lock.json")["studies"][study]["joint"]
        data["studies"][study] = entry
    return data


def arms(entry):
    a, b = entry["shown"], entry["hidden"]
    first, second, final = [a["programs"][d["selected"]] for d in a["decisions"]]
    programs = {"first": first, "second": second, "agent": final, "offer": a["programs"][a["first_offer"]],
                "hidden": b["programs"][b["decisions"][-1]["selected"]], "base": rules.BASE,
                "grid": rules.PROBES[entry["grid"]], "pilot": rules.PILOT,
                "long1": rules.PROBES["long1_1"], "long3": rules.PROBES["long3_1"],
                "cross": rules.PROBES["cross_1"]}
    programs.update({"all_"+k: rules.uniform(final[k]) for k in rules.BANDS})
    return programs


def vote(bank):
    # All-prefix kernel smoothing, with the same support and shortlist but no learned program.
    score = bank["prior"] + bank["long3"]/(bank["long3_mass"]+.05)
    ids = slot_edits.sort_ids(bank, score)
    ids[bank["invalid"]] = -1
    return ids


def predict(study, lock):
    rows, bank = build(study, "test")
    folder = OUT / study / "test"
    entry = lock["studies"][study]
    sha = digest(lock)
    invalid = bank["invalid"]

    def commit(k, matrix):
        pred = ids_to_names(rows, matrix, invalid)
        publish(folder / k, rows, pred, score=False, study=study, arm=k, policy=sha)

    commit("vote", vote(bank))
    for name, card in arms(entry).items():
        matrix = rules.rank(bank, card)
        commit(name, matrix)
        if study == "sdpr" and name == "agent":
            past, _, draft, cache = source(study, "test")
            inputs = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, inputs, draft)
            score = transfer_scale(env, np.where(invalid[:, None], bank["id"][:, :20], matrix))
            data = readings.associations(past, rows, score)
            commit("agent_joint", consensus.order(score, data, entry["joint"], invalid))
    freeze(folder / "partition.json", {"plan": digest(plan(rows)), "pool": digest(bank["id"].tolist()),
                                       "bands": {k: v.tolist() for k, v in rules.bands(bank).items()}})
    print("saved", study, len(rows), flush=True)


def collect(study, rows, lock):
    path = OUT / study / "test"
    entry = lock["studies"][study]
    sha = digest(lock)
    prev_lock = read_json(PREVIOUS / "lock.json")
    prior = read_json(PREVIOUS / "submitted.json")
    if prior["lock"] != digest(prev_lock) or lock["previous"] != digest(prior):
        raise ValueError("changed controls")
    old, receipt, pool = earlier.collect(study, rows, prev_lock)
    if receipt != prior["studies"][study]:
        raise ValueError("unverified previous rankings")
    ranks = {}
    for k in ("agent", "hidden", "best_fixed", "together", "LR", "text_knn50",
              "DeepSeek", "RAG", "MLkNN", "SDPR", "SMGCN42", "agent_joint", "old_hidden"):
        if k in old:
            ranks["earlier_"+k if k in ("agent", "hidden", "agent_joint") else k] = old[k]
    names = [*arms(entry), "vote"]
    if study == "sdpr":
        names.append("agent_joint")
    for k in names:
        file = path / k / "predictions.json"
        if read_json(file)["metadata"] != {"study": study, "arm": k, "policy": sha}:
            raise ValueError("changed method")
        ranks[k] = match(file, rows)
    if ranks["base"] != old["half"]:
        raise ValueError("starting ranks changed")
    with np.load(path / "moments.npz", allow_pickle=False) as features:
        masks = rules.bands(features)
    groups = {k: v.tolist() for k, v in masks.items()}
    partition = {"plan": digest(plan(rows)), "pool": receipt["pool"], "bands": groups}
    if read_json(path / "partition.json") != partition:
        raise ValueError("changed case partition")
    for i, row in enumerate(rows):
        key, = [k for k in rules.BANDS if masks[k][i]]
        if ranks["agent"][row.key] != ranks["all_"+key][row.key]:
            raise ValueError("nonlocal execution")
    return ranks, {"partition": digest(partition), "rankings": {k: digest(v) for k, v in ranks.items()}}, pool, masks



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    p.add_argument("--docs", type=Path, default=REPORT)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    a = p.parse_args()
    if a.replay and a.job != "audit":
        p.error("use audit for replay")
    lock = policy(a.replay or OUT)
    if a.job == "lock":
        export(a.docs / "answers.json")
        freeze(a.docs / "lock.json", lock)
    if read_json(a.docs / "lock.json") != lock:
        raise ValueError("changed policy")
    print("verified", digest(lock), flush=True)
    if a.job == "predict":
        for study in a.studies:
            predict(study, lock)
    if a.job == "commit":
        entries = {}
        for study in STUDIES:
            rows = source(study, "test")[1]
            _, entries[study], _, _ = collect(study, rows, lock)
            print(study, len(entries[study]["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": entries})


if __name__ == "__main__":
    main()
