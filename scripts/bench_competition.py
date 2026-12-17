"""Seal all competition program rankings and their fixed and agent baselines."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_disagreement import JOINT, joint
from learn_competition import DOCS, ROOT, STUDIES, c, run, source
from lock_competition import PRIOR, lock
from pilot_middle import freeze, hashes, store_arrays
from renewal_inputs import test_inputs
from scoped_policy import ids_to_names

from tcm_evo.caseskills.renewal import validate
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.io import digest, directory_lock, read_json


def programs(card):
    fixed = c.fixed()

    def selected(mode="shown", stage=-1, matched=False):
        group = card[mode]
        name = group["matched"] if matched else group["track"][stage]["selected"]
        return (fixed | c.offers(group["offers"]))[name]

    return {"agent": selected(), "prior": fixed["keep"], "hidden": selected("hidden"),
            "first": selected(stage=0), "second": selected(stage=1), "matched": selected(matched=True),
            "hidden_matched": selected("hidden", matched=True), "pilot": fixed[c.PILOT],
            "grid": fixed[card["grid"]], "online": fixed[card["fixed"]["selected"]],
            "no_pairs": selected(), "plain": selected()}


def code():
    paths = [Path(__file__), Path(__file__).with_name("eval_competition.py")]
    return {p.name: digest(p.read_text(encoding="utf8")) for p in paths}


def collect(study, rows, book):
    if any(row.target or row.split != "test" for row in rows):
        raise ValueError("expected blind rows")
    folder = ROOT / study / "test"
    with np.load(folder / "final.npz", allow_pickle=False) as saved:
        outputs = dict(saved)
    rules = programs(book["studies"][study])
    extra = {k+"_joint" for k in JOINT} if study == "sdpr" else set()
    if set(outputs) != set(rules) | extra:
        raise ValueError("missing submissions")
    invalid = (outputs["prior"] == -1).all(1)
    pool = np.sort(outputs["prior"])
    for label, rank in outputs.items():
        # The separately reported consensus runs over the full SDPR vocabulary.
        if label in extra:
            valid = rank[~invalid]
            if ((rank[invalid] != -1).any() or valid.min() < 0 or valid.max() >= len(rows[0].vocabulary)
                    or (np.diff(np.sort(valid), axis=1) == 0).any()):
                raise ValueError("invalid consensus ranking")
        elif not np.array_equal(np.sort(rank), pool):
            raise ValueError("changed candidate pool")
    ranks = {k: ids_to_names(rows, v, invalid) for k, v in outputs.items()}
    ref = read_json(PRIOR / "submitted.json")["studies"][study]
    signatures = {k: digest(v) for k, v in ranks.items()}
    if (digest(plan(rows)) != ref["plan"] or signatures["prior"] != ref["rankings"]["agent"]
            or (extra and signatures["prior_joint"] != ref["rankings"]["agent_joint"])):
        raise ValueError("different upstream baseline")
    return ranks, {"plan": digest(plan(rows)), "n": len(rows), "rankings": signatures,
                   "rules": digest(rules), "arrays": hashes(outputs)}


def export(study, book):
    folder = ROOT / "trials" / study / "shown"
    training = source(study, "practice")
    state, memory = run(*training, folder, None, "shown")
    if digest(state) != book["studies"][study]["shown"]["state"]:
        raise ValueError("changed memory")
    rows, bank, frequency = source(study, "test")
    verify_split(training[0], rows)
    validate(rows, bank)
    view = c.evidence(memory, rows, bank, frequency)
    rules = programs(book["studies"][study])
    data = {k: c.execute(view, rule, no_pairs=(k == "no_pairs"), plain=(k == "plain")) for k, rule in rules.items()}
    if study == "sdpr":
        past, _, _, _ = test_inputs(study)
        joint(past, rows, data)
    path = ROOT / study / "test"
    with directory_lock(path):
        if not (path / "submission.json").exists():
            store_arrays(path / "final.npz", data)
        _, record = collect(study, rows, book)
        if record["arrays"] != hashes(data):
            raise ValueError("changed submission")
        freeze(path / "submission.json", {"lock": digest(book), "plan": plan(rows), "receipt": record})
    print(study, len(rows), len(data), flush=True)
    return record


if __name__ == "__main__":
    book = read_json(DOCS / "lock.json")
    if lock(ROOT / "trials") != book:
        raise ValueError("different learning phase")
    reports = {s: export(s, book) for s in STUDIES}
    freeze(DOCS / "submitted.json", {"lock": digest(book), "studies": reports, "code": code()})
