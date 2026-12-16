"""Freeze the named skills, score-free paired controls and complete held-out rankings."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from composition_cases import EXP, PRIMARY, source
from composition_cases import ROOT as COMPOSITIONS
from hba_cases import freeze
from learn_procedure import DOCS, ROOT, STUDIES, build, domains, mem, restore
from moment_cases import OUT as GENERAL
from moment_cases import REPORT
from repeat_cases import ACTIVE
from repeat_cases import DOCS as PREVIOUS
from repeat_cases import ROOT as REPEATED
from scoped_policy import files, ids_to_names, transfer_scale

from tcm_evo.caseskills import (
    compositions,
    consensus,
    local_actions,
    moment_rules,
    readings,
    repeat_rules,
)
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("agent", "hidden", "first", "offer", "uniform", "grid", "no_replay", "no_read")


def export(path):
    replies = {}
    with sqlite3.connect((ROOT / "learning.sqlite").resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, raw in db.execute("SELECT key,value FROM responses"):
            response = json.loads(raw)
            item = response["data"]
            if response["ok"] and (set(item) != {"skills"} or not isinstance(item["skills"], list) or
                                    any(set(c) != {"why", "default", "exceptions"} or len(json.dumps(c)) > 4000
                                        for c in item["skills"])):
                raise ValueError("unrecognized training response")
            replies[key] = item if response["ok"] else None
    freeze(path, replies)


def check(state, domain, mode):
    n = 6 if domain == "repeat" else 8
    cfg = state["config"]
    if (cfg["domain"] != domain or cfg["mode"] != mode or len(state["history"]) != n or
            len(state["proposals"]) != n//2-1 or cfg["algorithm"] != digest(Path(mem.__file__).read_text("utf8"))):
        raise ValueError("incomplete record")
    programs = {"base": mem.default("base")}
    decisions, active = [], "base"
    history = state["history"]
    for i, h in enumerate(history):
        if h["active"] != active or set(h["totals"]) != set(mem.menu(domain)) | set(programs):
            raise ValueError("retroactive change")
        for k, v in h["effects"].items():
            counts = np.subtract(h["totals"][k], h["totals"]["base"]).tolist()
            if counts != v[0] or np.sum(v[1:], axis=0).tolist() != counts:
                raise ValueError("inconsistent action outcome")
        if i and i % 2 == 0:
            chosen = compositions.choose(history[i-1:i+1], state["proposals"][i//2-1], active)
            decisions.append(chosen)
            active = chosen["selected"]
        if i < n-2 and i % 2 == 0:
            programs.update(state["proposals"][i//2])
    if decisions != state["decisions"]:
        raise ValueError("incorrect admission")
    return {"state": digest(state), "decisions": decisions, "programs": programs,
            "offer": next(iter(state["proposals"][0]), "base")}


def selection(path, domain, reference):
    states = {k: read_json(path / k / "state.json") for k in mem.MODES}
    result = {k: check(v, domain, k) for k, v in states.items()}
    shown, hidden = states["shown"], states["hidden"]
    if dict(hidden["config"], mode="shown") != shown["config"]:
        raise ValueError("changed evidence")
    for a, b in zip(shown["history"], hidden["history"], strict=True):
        if a["targets"] != b["targets"] or any(a["effects"][k] != b["effects"][k] for k in mem.menu(domain)):
            raise ValueError("changed controls")
    effects = {k: np.sum([h["effects"][k] for h in shown["history"]], axis=0).tolist() for k in mem.menu(domain)}
    if any(reference["effects"][k] != v for k, v in effects.items()):
        raise ValueError("different historical probe")
    result["grid"] = max(effects, key=lambda k: 16*effects[k][0][0]+effects[k][0][1])
    return result


def policy(path=ROOT):
    modules = (mem, compositions, moment_rules, repeat_rules, consensus, readings, local_actions)
    sources = [Path(m.__file__) for m in modules]
    sources.extend(Path(__file__).with_name(k+".py") for k in (
        "learn_procedure", "bench_procedure", "eval_procedure", "moment_cases", "repeat_inputs",
        "scoped_policy", "compare_case_skills", "eval_scoped", "audit_scoped"))
    prior = {"read": read_json(REPORT / "lock.json"), "repeat": read_json(PREVIOUS / "lock.json")}
    result = {"primary": "HBA five tests / per-row P@5 vs previous, hidden, fixed_route, grid",
              "secondary": "two grouped partitions, repeated subset, SDPR, growth and branch interventions",
              "code": {f.name: digest(f.read_text(encoding="utf8")) for f in sources}, "model": MODEL,
              "bootstrap": 10000, "studies": {}, "parents": {k: digest(v) for k, v in prior.items()}}
    for study in STUDIES:
        item = {}
        for name in domains(study):
            ref = prior[name]["studies"][study]
            item[name] = selection(path / study / name, name, ref)
            folder = GENERAL if name == "read" else REPEATED
            meta = "moments.json" if name == "read" else "record.json"
            if digest(read_json(folder / study / "test" / meta)) != ref["inputs"]["test"]:
                raise ValueError("changed test input")
        if study == "sdpr":
            item["joint"] = prior["read"]["studies"][study]["joint"]
        result["studies"][study] = item
    return result


def plans(entry):
    a, b = entry["shown"], entry["hidden"]
    primary = a["programs"][a["decisions"][-1]["selected"]]
    return {"agent": primary, "first": a["programs"][a["decisions"][0]["selected"]],
            "offer": a["programs"][a["offer"]], "hidden": b["programs"][b["decisions"][-1]["selected"]],
            "uniform": mem.default(primary["default"]), "grid": mem.default(entry["grid"])}


def run_programs(entry, name, bank):
    api = mem.DOMAINS[name]
    actions = {k: api.rank(bank, v) for k, v in mem.menu(name).items()}
    masks = api.bands(bank)
    return {k: mem.execute(actions, masks, v) for k, v in plans(entry).items()}


def reference(study, rows, lock):
    old = {}
    for kind, docs in (("read", REPORT), ("repeat", PREVIOUS)):
        if kind not in domains(study):
            continue
        signed = read_json(docs / "submitted.json")
        if signed["lock"] != lock["parents"][kind]:
            raise ValueError("unverified parent")
        folder = (GENERAL if kind == "read" else REPEATED) / study / "test"
        signatures = signed["studies"][study]["rankings"]
        choices = {"agent": "original", "cross": "cross", "pilot": "pilot"} if kind == "read" else {
            "agent": "previous", "hidden": "previous_hidden", "fixed_route": "fixed_route", "mask": "mask"}
        if study == "sdpr" and kind == "repeat":
            choices["agent_joint"] = "previous_joint"
        paths = {k: folder / k / "predictions.json" for k in choices}
        if kind == "read":
            keys = ("LR", "SDPR", "MLkNN", "SMGCN42", "RAG", "DeepSeek") if study == "sdpr" else ("LR", "text_knn50")
            if study in ACTIVE:
                controls = files(EXP, study, "test")[1]
            else:
                root = COMPOSITIONS if study == PRIMARY else GENERAL.parent / "motifs"
                controls = {k: root / study / "test/controls" / k / "predictions.json" for k in keys}
            paths.update({k: controls[k] for k in keys})
        for k, path in paths.items():
            ranks = match(path, rows)
            if digest(ranks) != signatures[k]:
                raise ValueError("changed previous results")
            old[choices.get(k, k)] = ranks
    if study not in ACTIVE:
        old["previous"] = old["original"]
    return old


def predict(study, lock):
    rows, bank = build(study, "test")
    past, blind, draft, cache = source(study, "test")
    if any(c.target for c in rows) or plan(rows) != plan(blind):
        raise ValueError("unexpected targets")
    old = reference(study, rows, lock)
    seen = {text_key(c.text) for c in past}
    index = [i for i, c in enumerate(rows) if text_key(c.text) in seen]
    item = lock["studies"][study]
    general = run_programs(item["read"], "read", bank)
    if study in ACTIVE:
        exposed, sub = restore(study, "test")
        if plan(exposed) != plan([rows[i] for i in index]) or not np.array_equal(sub["id"], bank["id"][index]):
            raise ValueError("different exception pool")
        repeated = run_programs(item["repeat"], "repeat", sub)
    elif index:
        raise ValueError("unexpected repeated indication")
    folder = ROOT / study / "test"
    sha = digest(lock)
    invalid = bank["invalid"]

    def save(k, pred):
        publish(folder / k, rows, pred, score=False, policy=sha, arm=k, study=study)

    for k in ARMS:
        if k in ("no_replay", "no_read"):
            continue
        matrix = general[k].copy()
        if index:
            matrix[index] = repeated[k]
        pred = ids_to_names(rows, matrix, invalid)
        save(k, pred)
        if k != "agent":
            continue
        keys = {rows[i].key for i in index}
        save("no_read", {key: v if key in keys else old["previous"][key] for key, v in pred.items()})
        save("no_replay", {key: old["previous"][key] if key in keys else v for key, v in pred.items()})
        if study == "sdpr":
            signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, signals, draft)
            score = transfer_scale(env, np.where(invalid[:, None], bank["id"][:, :20], matrix))
            cues = readings.associations(past, rows, score)
            joint = consensus.order(score, cues, item["joint"], invalid)
            save("agent_joint", ids_to_names(rows, joint, invalid))
    freeze(folder / "queries.json", {"plan": digest(plan(rows)), "exposed": index})
    print("committed", study, len(index), flush=True)


def collect(study, rows, lock):
    ranks = reference(study, rows, lock)
    folder = ROOT / study / "test"
    sha = digest(lock)
    for k in ARMS + (("agent_joint",) if study == "sdpr" else ()):
        file = folder / k / "predictions.json"
        if read_json(file)["metadata"] != {"policy": sha, "arm": k, "study": study}:
            raise ValueError("changed method")
        ranks[k] = match(file, rows)
    exposure = read_json(folder / "queries.json")
    if exposure["plan"] != digest(plan(rows)):
        raise ValueError("changed cases")
    mask = np.zeros(len(rows), bool)
    mask[exposure["exposed"]] = True
    for i, c in enumerate(rows):
        for arm, indicator in (("no_read", mask[i]), ("no_replay", not mask[i])):
            if ranks[arm][c.key] != ranks["agent" if indicator else "previous"][c.key]:
                raise ValueError("nonlocal effect")
    return ranks, {"queries": digest(exposure), "rankings": {k: digest(v) for k, v in ranks.items()}}, mask



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--replay", type=Path)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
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
        for study in STUDIES:
            rows = source(study, "test")[1]
            _, entries[study], _ = collect(study, rows, lock)
            print(study, len(entries[study]["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": entries})


if __name__ == "__main__":
    main()
