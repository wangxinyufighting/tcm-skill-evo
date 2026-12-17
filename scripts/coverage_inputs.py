"""Attach auxiliary readings for PTM-only labels without changing shared evidence or incumbent scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import texts
from compare_case_skills import match
from fragment_inputs import (
    DOCS,
    ROOT,
    STUDIES,
    cases,
    freeze,
    hashes,
    load,
    store_arrays,
)
from project_fragment_vocab import DIRECTORY, REPORTS

from tcm_evo.caseskills import phrase, readings
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

TASKS = tuple(s for s in STUDIES if s != "sdpr")


def matrix():
    stamp = read_json(REPORTS / "matrix.json")
    universe = texts()
    cfg = stamp["config"]
    if (cfg["queries"] != digest(universe) or cfg["recovery"] != digest(read_json(DOCS / "vocabulary.json"))
            or any(e >= 2e-6 for v in stamp["views"].values() for e in v["errors"].values())):
        raise ValueError("different evidence")
    terms = {}
    for mode, spec in stamp["views"].items():
        with np.load(DIRECTORY / (mode+".npz"), allow_pickle=False) as data:
            obs = dict(data)
        if hashes(obs) != spec["values"]:
            raise ValueError("damaged projection")
        if mode in readings.MODES:
            terms[mode] = obs["change"][:, 1:]
            if mode == "span":
                terms["rate"] = obs["prior"][1:]
        else:
            terms.update({k: v[:, 1:] for k, v in obs.items()})
    values = {"direct": 1.5*sum(terms[k] for k in readings.MODES)/3,
              "joint": .15*sum(terms[k] for k in ("near3", "near4", "long3", "long4")),
              "bg": .675*terms["rate"]}
    return cfg["columns"][1:], {t: j for j, t in enumerate(universe)}, values


def inherit(study, rows, bank, part):
    prev = read_json(DOCS / "lock.json")["studies"][study]["shown"]
    if part == "practice":
        state = read_json(ROOT / study / "shown/state.json")
        if digest(state) != prev["state"]:
            raise ValueError("different incumbent")
        parts = [(w, h["active"]) for w, h in zip(schedule(rows, 8), state["history"], strict=True)]
    else:
        parts = [(list(range(len(rows))), prev["decisions"][-1]["selected"])]
    score = bank["uniform"].copy()
    for pos, name in parts:
        env = partial(bank, pos)
        terms, masks = phrase.signals(env)
        rule = prev["rules"][name]
        value = score[pos]
        for tool, cond, w in rule["steps"]:
            value += (phrase.SCALES[tool]*w)*terms[tool]*masks[cond]
        score[pos] = value
        actual = phrase.slot_edits.sort_ids(env, value)
        actual[env["invalid"]] = -1
        if not np.array_equal(actual, phrase.rank(env, rule)):
            raise ValueError("different parent score")
    rank = phrase.slot_edits.sort_ids(bank, score)
    rank[bank["invalid"]] = -1
    if part == "practice":
        for i, (pos, name) in enumerate(parts):
            rollout = read_json(ROOT / study / "shown" / f"rollouts/{i:02d}.json")
            if (digest(rollout) != state["history"][i]["submission"]
                    or rank[pos].tolist() != rollout["rankings"][name]):
                raise ValueError("original practice mismatch")
    else:
        signed = read_json(DOCS / "submitted.json")["studies"][study]
        prior = match(ROOT / study / "test/agent/predictions.json", rows)
        idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
        if digest(prior) != signed["rankings"]["agent"]:
            raise ValueError("different submission")
        for i, r in enumerate(rows):
            expected = [idx[h] for h in prior[r.key]] or [-1]*20
            if bank["repeat"][i]:
                rank[i] = expected
            if rank[i].tolist() != expected:
                raise ValueError("original test mismatch")
    return score, rank


def attach(study, part, projection=None):
    past, rows, bank = load(study, part)
    root = DIRECTORY / study / part
    file, info = root / "bank.npz", root / "bank.json"
    meta = {"matrix": digest(read_json(REPORTS / "matrix.json")), "parent": hashes(bank),
            "rows": digest(plan(rows)), "part": part, "study": study, "script": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(root):
        if info.exists():
            with np.load(file, allow_pickle=False) as data:
                b = dict(data)
            if {"meta": meta, "hashes": hashes(b)} != read_json(info):
                raise ValueError("changed evidence")
            return rows, b
        score, anchor = inherit(study, rows, bank, part)
        names, lookup, values = projection or matrix()
        _, targets, draft, folder = cases(study, part)
        if plan(targets) != plan(rows) or draft is not None or len(rows[0].vocabulary) != 811:
            raise ValueError("native PTM only")
        ids = np.array([rows[0].vocabulary.index(h) for h in names])
        cols = np.broadcast_to(ids, (len(rows), len(ids)))
        by_text = [lookup[r.text] for r in rows]
        core = np.zeros(cols.shape, np.float32)
        files = readings.compile_books(folder, past, [], rows)
        for mode in readings.MODES:
            with np.load(files["original_"+mode], allow_pickle=False) as data:
                if mode == "span":
                    prior = data["prior"][ids]
                core += data["change"][:, ids]
        basic = 1.375*prior+1.2*(core/3)*(.13/(prior+.03))**.32
        location = np.full(len(rows[0].vocabulary), -1, dtype=int)
        location[ids] = np.arange(len(ids))
        b = {"id": bank["id"], "score": score, "base": anchor, "new": cols.copy(), "basic": basic,
             "invalid": bank["invalid"], "repeat": bank["repeat"], "where": location[bank["id"]],
             "direct": values["direct"][by_text], "joint": values["joint"][by_text],
             "bg": np.broadcast_to(values["bg"], cols.shape).copy()}
        store_arrays(file, b)
        freeze(info, {"meta": meta, "hashes": hashes(b)})
        return rows, b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("practice", "test"))
    opt = p.parse_args()
    terms = matrix()
    for s in TASKS:
        batch, arrays = attach(s, opt.part, terms)
        print(s, opt.part, len(batch), digest(hashes(arrays)), flush=True)
