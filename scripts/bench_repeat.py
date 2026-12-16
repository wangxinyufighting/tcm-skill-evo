"""Freeze the repeated-indication lesson and check unchanged unexposed predictions."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from composition_cases import source
from hba_cases import freeze
from moment_cases import OUT, REPORT, build
from repeat_cases import ACTIVE, DOCS, EXP, ROOT
from repeat_inputs import restore
from scoped_policy import files, ids_to_names, transfer_scale

from tcm_evo.caseskills import (
    compositions,
    consensus,
    local_actions,
    moment_rules,
    moments,
    readings,
)
from tcm_evo.caseskills import repeat_rules as rules
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json


def export(path):
    replies = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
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
    if (len(history) != 6 or len(state["proposals"]) != 2 or state["config"]["mode"] != mode or
            state["config"]["algorithm"] != digest(Path(rules.__file__).read_text(encoding="utf8"))):
        raise ValueError("invalid record")
    programs = {"base": rules.PROBES["base"]}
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
        if i in rules.ADOPT:
            chosen = compositions.choose(history[i-1:i+1], state["proposals"][i//2-1], active)
            decisions.append(chosen)
            active = chosen["selected"]
        if i in rules.ASK:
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


def policy(path=ROOT):
    modules = (rules, compositions, moment_rules, moments, consensus, readings, local_actions)
    sources = [Path(m.__file__) for m in modules]
    sources.extend(Path(__file__).with_name(n+".py") for n in (
        "repeat_cases", "repeat_inputs", "learn_repeat", "bench_repeat", "eval_repeat", "scoped_policy",
        "eval_scoped", "audit_scoped", "compare_case_skills"))
    result = {"primary": "five previously evaluated HBA splits: per-row P@5 vs previous, hidden, fixed_route",
              "secondary": "affected subset, first admission, grid, uniform mask and SDPR", "bootstrap": 10000,
              "previous": digest(read_json(REPORT / "submitted.json")), "model": MODEL,
              "code": {f.name: digest(f.read_text(encoding="utf8")) for f in sources}, "studies": {}}
    for study in ACTIVE:
        entry = selection(path / study)
        folder = ROOT / study
        entry["inputs"] = {k: digest(read_json(folder / k / "record.json")) for k in ("practice", "test")}
        entry["exercise"] = digest(read_json(folder / "practice/split.json"))
        if study == "sdpr":
            entry["joint"] = read_json(REPORT / "lock.json")["studies"]["sdpr"]["joint"]
        result["studies"][study] = entry
    return result


def arms(entry):
    a, b = entry["shown"], entry["hidden"]
    first, last = [a["programs"][d["selected"]] for d in a["decisions"]]
    result = {"agent": last, "hidden": b["programs"][b["decisions"][-1]["selected"]],
              "first": first, "offer": a["programs"][a["first_offer"]], "grid": rules.PROBES[entry["grid"]]}
    result.update({k: rules.PROBES[k] for k in ("mask", "reset", "plus", "minus", "blend")})
    for k in rules.BANDS:
        result["all_"+k] = rules.uniform(last[k])
    return result


def earlier(study, rows, lock):
    previous = read_json(REPORT / "submitted.json")
    if digest(previous) != lock["previous"]:
        raise ValueError("previous submission changed")
    signed = previous["studies"][study]["rankings"]
    directory = OUT / study / "test"
    shared = ["agent", "grid", "hidden", "pilot", "cross", "base"]
    if study == "sdpr":
        shared.append("agent_joint")
    paths = {k: directory / k / "predictions.json" for k in shared}
    more = ("LR", "DeepSeek", "RAG", "SDPR", "MLkNN", "SMGCN42") if study == "sdpr" else ("LR", "text_knn50")
    external = files(EXP, study, "test")[1]
    paths.update({k: external[k] for k in more})
    result = {}
    for k, path in paths.items():
        rank = match(path, rows)
        if digest(rank) != signed[k]:
            raise ValueError("corrupted control")
        result["previous" if k == "agent" else ("old_"+k if k in shared else k)] = rank
    return result


def predict(study, lock):
    past, rows, draft, cache = source(study, "test")
    if any(c.target for c in rows):
        raise ValueError("unsealed cases")
    exposed, bank = restore(study, "test")
    known = {text_key(c.text) for c in past}
    affected = [i for i, c in enumerate(rows) if text_key(c.text) in known]
    if plan(exposed) != plan([rows[i] for i in affected]):
        raise ValueError("exposed subset changed")
    entry = lock["studies"][study]
    old = earlier(study, rows, lock)
    folder = ROOT / study / "test"
    sha = digest(lock)

    def save(name, original, edits):
        new = ids_to_names(exposed, edits, bank["invalid"])
        publish(folder / name, rows, {**original, **new}, score=False, study=study, arm=name, policy=sha)

    check_ranks = ids_to_names(exposed, rules.rank(bank, rules.PROBES["base"]), bank["invalid"])
    if any(old["previous"][k] != v for k, v in check_ranks.items()):
        raise ValueError("incumbent changed")
    for k, card in arms(entry).items():
        edits = rules.rank(bank, card)
        save(k, old["previous"], edits)
        if k == "reset":
            save("fixed_route", old["old_grid"], edits)
        if k == "agent" and study == "sdpr":
            _, all_data = build(study, "test")
            signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, signals, draft)
            full = all_data["id"][:, :20].copy()
            full[affected] = np.where(bank["invalid"][:, None], bank["id"][:, :20], edits)
            score = transfer_scale(env, full)
            info = readings.associations(past, rows, score)
            joint = consensus.order(score, info, entry["joint"], all_data["invalid"])
            save("agent_joint", old["old_agent_joint"], [joint[i] for i in affected])
    freeze(folder / "exposed.json", {"plan": digest(plan(rows)), "indices": affected})
    print(study, len(affected), "recurrent cases", flush=True)


def collect(study, rows, lock):
    ranks = earlier(study, rows, lock)
    path = ROOT / study / "test"
    exposure = read_json(path / "exposed.json")
    exposed, _ = restore(study, "test")
    if exposure["plan"] != digest(plan(rows)) or plan(exposed) != plan([rows[i] for i in exposure["indices"]]):
        raise ValueError("different inputs")
    exposed_keys = {r.key for r in exposed}
    names = [*arms(lock["studies"][study]), "fixed_route"]
    if study == "sdpr":
        names.append("agent_joint")
    sha = digest(lock)
    for key in names:
        file = path / key / "predictions.json"
        if read_json(file)["metadata"] != {"study": study, "arm": key, "policy": sha}:
            raise ValueError("changed policy")
        rank = match(file, rows)
        ref = {"fixed_route": "old_grid", "agent_joint": "old_agent_joint"}.get(key, "previous")
        if any(rank[k] != v for k, v in ranks[ref].items() if k not in exposed_keys):
            raise ValueError("edited a novel indication")
        ranks[key] = rank
    mask = np.zeros(len(rows), dtype=bool)
    mask[exposure["indices"]] = True
    return ranks, {"exposure": digest(exposure), "rankings": {k: digest(v) for k, v in ranks.items()}}, mask



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=ACTIVE, default=ACTIVE)
    a = p.parse_args()
    if a.replay and a.job != "audit":
        p.error("use audit for replay")
    lock = policy(a.replay or ROOT)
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
        for study in ACTIVE:
            rows = source(study, "test")[1]
            _, entries[study], _ = collect(study, rows, lock)
            print(study, len(entries[study]["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": entries})


if __name__ == "__main__":
    main()
