"""Build blinded forecasts for new cases, recurring cases and the original SDPR consensus."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_readings import comparison_files
from compare_case_skills import match
from composition_cases import EXP, source
from hba_cases import freeze
from learn_bridge import OLDER, PARENT, bridge, domains, make, materialize
from lock_bridge import DOCS, ROOT, STUDIES, policy
from scoped_policy import files, ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, readings
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

JOINT = ("agent", "grid", "partition", "hidden", "pilot")
ARMS = ("keep", "agent", "grid", "partition", "hidden", "first", "offer", "uniform", "rotated",
        "pilot", "all_context", "positive")
EXTENDED = DOCS.parent / "readings/extended_test/comparison.json"


def rotate(card):
    """Ablate condition semantics while preserving action choices and exception order."""
    rules = []
    for r in card["exceptions"]:
        axis, level = r["when"].split("_")
        value = bridge.LEVELS[(bridge.LEVELS.index(level)+1) % len(bridge.LEVELS)]
        rules.append(dict(r, when=axis+"_"+value))
    return dict(card, exceptions=rules)


def programs(entry):
    shown, hidden = entry["shown"], entry["hidden"]
    a = shown["rules"][shown["decisions"][-1]["selected"]]
    return {"keep": bridge.base(), "agent": a, "grid": entry["grid"], "partition": entry["partition"],
            "hidden": hidden["rules"][hidden["decisions"][-1]["selected"]],
            "first": shown["rules"][shown["decisions"][0]["selected"]], "offer": shown["rules"][shown["offer"]],
            "uniform": bridge.base(a["default"]), "rotated": rotate(a),
            "all_context": bridge.base("context3"), "positive": bridge.base("positive3")}


def infer(entry, domain, bank):
    output, masks = bridge.tools(bank), bridge.conditions(bank, domain)
    result = {k: bridge.execute(output, masks, card) for k, card in programs(entry).items()}
    # Continuous attenuation from the disclosed training exploration, never eligible for promotion.
    scale = 1.5/np.sqrt(1.+10*bank["support"]) if domain == "read" else 1.5
    result["pilot"] = bridge.rank(bank, scale*bridge.signals(bank)["context"])
    return result


def expected(study):
    return ARMS + ("no_read", "no_repeat") + (tuple(k+"_joint" for k in JOINT) if study == "sdpr" else ())


def predict(study, lock):
    past, blind, draft, cache = source(study, "test")
    rows, bank = make(study, "read", "test")
    if plan(rows) != plan(blind) or any(c.target for c in blind):
        raise ValueError("unsealed inputs")
    materialize(study, "read", "test", rows, bank)
    spec = lock["studies"][study]
    general = infer(spec["read"], "read", bank)
    seen = {text_key(c.text) for c in past}
    pos = [i for i, c in enumerate(rows) if text_key(c.text) in seen]
    if "repeat" in domains(study):
        sub, extra = make(study, "repeat", "test")
        materialize(study, "repeat", "test", sub, extra)
        if (plan(sub) != plan([rows[i] for i in pos]) or not np.array_equal(bank["id"][pos], extra["id"])
                or not np.array_equal(bank["invalid"][pos], extra["invalid"])):
            raise ValueError("different recurring subset")
        special = infer(spec["repeat"], "repeat", extra)
        for k in ARMS:
            general[k][pos] = special[k]
    elif pos:
        raise ValueError("text crossed partition")
    mask = np.zeros((len(rows), 1), bool)
    mask[pos] = True
    general.update(no_read=np.where(mask, general["agent"], general["keep"]),
                   no_repeat=np.where(mask, general["keep"], general["agent"]))
    invalid = bank["invalid"]
    if study == "sdpr":
        joint = read_json(PARENT / "lock.json")["studies"][study]["joint"]
        signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
        env = local_actions.environment(past, rows, signals, draft)
        for k in JOINT:
            raw = np.where(invalid[:, None], bank["id"][:, :20], general[k])
            scores = transfer_scale(env, raw)
            cues = readings.associations(past, rows, scores)
            general[k+"_joint"] = consensus.order(scores, cues, joint, invalid)
    path = ROOT / study / "test"
    for k in expected(study):
        pred = ids_to_names(rows, general[k], invalid)
        if k == "keep" and digest(pred) != parent_ranks(study)["agent"]:
            raise ValueError("frozen parent did not reproduce")
        publish(path / k, rows, pred, score=False, policy=digest(lock), arm=k, study=study)
    freeze(path / "queries.json", {"plan": digest(plan(rows)), "recurring": pos})
    print("forecast", study, len(rows), len(pos), flush=True)


def parent_ranks(study):
    signed = read_json(PARENT / "submitted.json")
    if signed["lock"] != digest(read_json(PARENT / "lock.json")):
        raise ValueError("invalid parent submission")
    return signed["studies"][study]["rankings"]


def controls(study, rows):
    prior = parent_ranks(study)
    folder = OLDER / study / "test"
    result = {}
    inherited = {"grid": "previous_grid", "hidden": "previous_hidden"}
    if study == "sdpr":
        inherited["agent_joint"] = "previous_joint"
    for k, name in inherited.items():
        rank = match(folder / k / "predictions.json", rows)
        if digest(rank) != prior[k]:
            raise ValueError("modified prior control")
        result[name] = rank
    if study == "sdpr":
        references = files(EXP, study, "test")[1]
        for k in ("LR", "SDPR", "MLkNN", "SMGCN42", "RAG", "DeepSeek"):
            rank = match(references[k], rows)
            if digest(rank) != prior[k]:
                raise ValueError("changed SDPR reference")
            result[k] = rank
        expanded = read_json(EXTENDED)
        refs = comparison_files(EXP, "extended", "test")
        for k in ("LR_plus", "RAG_plus", "kNN50_plus", "MLkNN_plus"):
            rank = match(refs[k], rows)
            if expanded["n_train"] != 70021 or digest(rank) != expanded["rankings"][k]:
                raise ValueError("changed extended reference")
            result[k] = rank
    else:
        ctrl = ROOT / study / "controls"
        meta = read_json(ctrl / "inputs.json")
        ids = read_json(ctrl / "rankings.json")
        if digest(meta) != ids["inputs"] or meta["plan"] != digest(plan(rows)):
            raise ValueError("different extended training control")
        for k, name in (("LR", "LR_plus"), ("text_knn50", "kNN50_plus")):
            file = ctrl / k / "predictions.json"
            if digest(read_json(file)) != ids["outputs"][k]:
                raise ValueError("changed text control")
            result[name] = match(file, rows)
    return result


def collect(study, past, rows, lock):
    if any(c.target for c in rows):
        raise ValueError("collect before reveal")
    folder = ROOT / study / "test"
    out = controls(study, rows)
    for k in expected(study):
        file = folder / k / "predictions.json"
        if read_json(file)["metadata"] != {"policy": digest(lock), "arm": k, "study": study}:
            raise ValueError("different forecast signature")
        out[k] = match(file, rows)
    if digest(out["keep"]) != parent_ranks(study)["agent"]:
        raise ValueError("different baseline")
    seen = {text_key(r.text) for r in past}
    repeated = np.asarray([text_key(c.text) in seen for c in rows])
    queries = read_json(folder / "queries.json")
    if queries != {"plan": digest(plan(rows)), "recurring": np.flatnonzero(repeated).tolist()}:
        raise ValueError("changed dispatch")
    for i, c in enumerate(rows):
        for k, take in (("no_read", repeated[i]), ("no_repeat", not repeated[i])):
            if out[k][c.key] != out["agent" if take else "keep"][c.key]:
                raise ValueError("intervention affected unintended rows")
    records = {name: digest(read_json(ROOT / study / name / "test.json")) for name in domains(study)}
    return out, {"queries": digest(queries), "inputs": records, "rankings": {k: digest(v) for k, v in out.items()}}, repeated


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("predict", "commit"))
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    a = p.parse_args()
    lock = read_json(a.docs / "lock.json")
    if lock != policy():
        raise ValueError("changed learning")
    if a.job == "predict":
        for study in a.studies:
            predict(study, lock)
        return
    if read_json(a.docs / "audit.json")["lock"] != digest(lock):
        raise ValueError("missing replay verification")
    signatures = {}
    for study in STUDIES:
        past, rows, _, _ = source(study, "test")
        _, signatures[study], _ = collect(study, past, rows, lock)
        print(study, len(signatures[study]["rankings"]), flush=True)
    freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": signatures})


if __name__ == "__main__":
    main()
