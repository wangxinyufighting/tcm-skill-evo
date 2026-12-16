"""Commit every policy and all its held-out predictions prior to opening the outcomes."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from hba_cases import freeze
from motif_cases import ALL, DOCS, EXP, ROOT, build, source
from scoped_policy import files, ids_to_names, transfer_scale

from tcm_evo.caseskills import consensus, local_actions, motifs, readings, slot_edits
from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

PRIOR = DOCS.parent / "scoped"
PROGRAMS = ("agent", "first", "second", "hidden", "proposal", "front", "back", "best_fixed")
CONTROLS = ("LR", "text_knn10", "text_knn50")


def export(out):
    answers = {}
    cache = ROOT / "learning.sqlite"
    with sqlite3.connect(cache.resolve().as_uri()+"?mode=ro", uri=True) as db:
        for key, raw in db.execute("SELECT key,value FROM responses"):
            reply = json.loads(raw)
            data = reply["data"]
            if reply["ok"] and (set(data) != {"skills"} or not isinstance(data["skills"], list) or
                                any(set(c) != {"view", "when", "why", "front", "back"} or len(json.dumps(c)) > 4000
                                    for c in data["skills"])):
                raise ValueError("unexpected training export")
            answers[key] = data if reply["ok"] else None
    freeze(out, answers)


def check(state, hidden):
    history = state["history"]
    if (len(history) != 8 or state["config"]["hidden"] != hidden or state["pending"] or
            len(state["proposals"]) != 3 or
            state["config"]["algorithm"] != digest(Path(slot_edits.__file__).read_text(encoding="utf8"))):
        raise ValueError("incomplete trajectory")
    rebuilt = []
    for i, h in enumerate(history):
        if h["active"] != [s["selected"] for s in rebuilt]:
            raise ValueError("retroactive promotion")
        if i in slot_edits.ADOPT:
            rebuilt.append(slot_edits.choose(history[i-1:i+1], state["proposals"][i//2-1], i//2))
    if rebuilt != state["decisions"]:
        raise ValueError("incorrect selection")
    return rebuilt


def decision(folder):
    a, b = (read_json(folder / k / "state.json") for k in ("shown", "hidden"))
    if dict(a["config"], hidden=True) != b["config"]:
        raise ValueError("nonidentical exposures")
    # Probes in a challenge are relative to the then-deployed skill. Select fixed controls
    # from a separate replay on the original scores, never from their later conditional gains.
    return {"shown": check(a, False), "hidden": check(b, True), "states": [digest(a), digest(b)],
            "proposal": next(iter(a["proposals"][0].values()), None),
            "history": {k: s["history"] for k, s in (("shown", a), ("hidden", b))}}


def simple(cards):
    return [{"rules": {"front": c, "back": c}} for c in cards]


def control(study, artifact):
    """Lock stationary alternatives on practice only, after all practice records have been revealed."""
    rows, bank = build(study, "practice")
    choices = {k: slot_edits.rank(bank, simple(v)) for k, v in slot_edits.PROBES.items()}
    folder = ROOT / study
    submitted = {"plan": plan(rows), "ranks": {k: v.tolist() for k, v in choices.items()}}
    freeze(folder / "fixed.json", submitted)
    truth, hits = slot_edits.reveal(rows, choices)
    counts = {k: v.sum(0).tolist() for k, v in hits.items()}
    result = {"submission": digest(submitted), "truth": truth, "counts": counts,
              "winner": max(counts, key=lambda k: 16*counts[k][0]+counts[k][1]),
              "practice": digest(read_json(folder / "practice/signals.json"))}
    if counts["base"] != np.sum([h["totals"]["base"] for h in artifact["history"]["shown"]], axis=0).tolist():
        raise ValueError("changed practice ranking")
    freeze(folder / "choice.json", result)
    return result


def policy(root=ROOT):
    sources = [Path(m.__file__) for m in (slot_edits, motifs, readings, consensus, local_actions)]
    sources.extend(Path(__file__).with_name(n+".py") for n in
                   ("learn_motifs", "motif_cases", "bench_motifs", "eval_motifs",
                    "scoped_policy", "eval_scoped", "compare_case_skills"))
    result = {"primary": "grouped test per-row P@5: agent vs first, hidden and best_fixed",
              "secondary": "HBA-Net five tests and original SDPR test, previously evaluated",
              "code": {f.name: digest(f.read_text(encoding="utf8")) for f in sources},
              "dataset": read_json(ROOT / "grouped/data.json"), "model": MODEL, "bootstrap": 10000,
              "previous": digest(read_json(PRIOR / "submitted.json")), "studies": {}}
    for study in ALL:
        folder = ROOT / study
        entry = decision(root / study)
        entry["fixed"] = read_json(folder / "choice.json")
        entry["input"] = digest(read_json(folder / "test/signals.json"))
        if study == "sdpr":
            entry["joint"] = read_json(PRIOR / "lock.json")["studies"]["sdpr"]["joint"]
        result["studies"][study] = entry
    return result


def policies(item):
    decisions = item["shown"]
    yield "agent", decisions
    yield "first", decisions[:1]
    yield "second", decisions[:2]
    yield "hidden", item["hidden"]
    yield "proposal", simple([item["proposal"]]) if item["proposal"] else []
    for part in ("front", "back"):
        yield part, [{"rules": {part: d["rules"][part]}} for d in decisions if part in d["rules"]]
    yield "best_fixed", simple(slot_edits.PROBES[item["fixed"]["winner"]])
    for name, cards in slot_edits.PROBES.items():
        yield name, simple(cards)


def forecasts(study, lock):
    folder = ROOT / study / "test"
    rows, bank = build(study, "test")
    item = lock["studies"][study]
    if any(r.target for r in rows) or digest(read_json(folder / "signals.json")) != item["input"]:
        raise ValueError("changed test queries")
    sha = digest(lock)
    invalid = bank["invalid"]

    def write(k, values):
        pred = ids_to_names(rows, values, invalid)
        publish(folder / k, rows, pred, score=False, policy=sha, arm=k, study=study)

    for name, steps in policies(item):
        matrix = slot_edits.rank(bank, steps)
        write(name, matrix)
        if study == "sdpr" and name == "agent":
            past, _, draft, cache = source(study, "test")
            signals = readings.hydrate(readings.compile_books(cache, past, [], rows), slice(None))
            env = local_actions.environment(past, rows, signals, draft)
            scores = transfer_scale(env, np.where(invalid[:, None], bank["id"][:, :20], matrix))
            evidence = readings.associations(past, rows, scores)
            write("agent_joint", consensus.order(scores, evidence, item["joint"], invalid))
    freeze(folder / "queries.json", {"plan": digest(plan(rows)), "pool": digest(bank["id"].tolist())})
    print("committed", study, len(rows), flush=True)


def verified(study, rows, sha):
    folder = ROOT / study / "test"
    names = PROGRAMS + tuple(slot_edits.PROBES)
    if study == "sdpr":
        names += ("agent_joint",)
    with np.load(folder / "signals.npz", allow_pickle=False) as source_bank:
        pool = source_bank["id"]
    if read_json(folder / "queries.json") != {"plan": digest(plan(rows)), "pool": digest(pool.tolist())}:
        raise ValueError("different queries")
    ranks = {}
    for k in names:
        path = folder / k / "predictions.json"
        if read_json(path)["metadata"] != {"policy": sha, "arm": k, "study": study}:
            raise ValueError("wrong method")
        ranks[k] = match(path, rows)
    if study == "grouped":
        for key in CONTROLS:
            ranks[key] = match(folder / "controls" / key / "predictions.json", rows)
    else:
        signed = read_json(PRIOR / "submitted.json")["studies"][study+"_test"]["rankings"]
        internal, external = files(EXP, study, "test")
        paths = {**internal, **external}
        extra = ["DeepSeek", "RAG", "MLkNN", "SDPR", "SMGCN42", "LR", "agent_joint"] if study == "sdpr" else CONTROLS
        for key in ("agent", "probe_best", *extra):
            other = match(paths[key], rows)
            if digest(other) != signed[key]:
                raise ValueError("changed earlier control")
            name = {"agent": "previous", "agent_joint": "previous_joint", "probe_best": "previous_fixed"}.get(key, key)
            ranks[name] = other
        if digest(ranks["base"]) != signed["fixed_mix"]:
            raise ValueError("unexpected starting program")
    submitted = {"pool": digest(pool.tolist()), "rankings": {k: digest(v) for k, v in ranks.items()}}
    return ranks, submitted, pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=("lock", "audit", "predict", "commit"))
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--studies", choices=ALL, nargs="+", default=ALL)
    a = parser.parse_args()
    if a.replay and a.job != "audit":
        parser.error("replay is only for audit")
    if a.job == "lock":
        export(a.docs / "answers.json")
        for study in ALL:
            control(study, decision(ROOT / study))
    lock = policy(a.replay or ROOT)
    if a.job == "lock":
        freeze(a.docs / "lock.json", lock)
    if lock != read_json(a.docs / "lock.json"):
        raise ValueError("learning trace or configuration mismatch")
    print("verified", digest(lock), flush=True)
    if a.job == "predict":
        for study in a.studies:
            forecasts(study, lock)
    if a.job == "commit":
        signed = {}
        for study in ALL:
            rows = source(study, "test")[1]
            _, submission, _pool = verified(study, rows, digest(lock))
            signed[study] = submission
            print(study, len(submission["rankings"]), flush=True)
        freeze(a.docs / "submitted.json", {"lock": digest(lock), "studies": signed})


if __name__ == "__main__":
    main()
