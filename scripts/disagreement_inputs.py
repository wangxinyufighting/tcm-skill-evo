"""Evidence fixed by the parent study and transfer to an earlier validation ranking."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from hba_cases import BASE, SEEDS
from hba_cases import cases as hba
from learn_scoped import DOCS as EARLY
from learn_scoped import EXP
from register_evidence import support
from register_inputs import DOCS as PARENT
from register_inputs import ROOT as BEFORE
from register_inputs import STUDIES, cases, freeze, hashes, histories
from reopen_auxiliary import store_arrays

from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

ROOT = BEFORE.parent / "disagreement"
DOCS = PARENT.parent / "disagreement"
VALID = [str(s)+"_valid" for s in SEEDS]
TASKS = [*STUDIES, *VALID]


def initial(study):
    seed = int(study.split("_")[0])
    past = hba(BASE, seed, "train", blind=False)
    rows = hba(BASE, seed, "valid")
    if any(c.target for c in rows):
        raise ValueError("not blind")
    reference = read_json(EARLY / "submitted.json")["studies"][study]["rankings"]["agent"]
    predicted = match(EXP / "scoped" / str(seed) / "valid/agent/predictions.json", rows)
    if digest(predicted) != reference:
        raise ValueError("unverified transfer comparator")
    ids = {h: i for i, h in enumerate(rows[0].vocabulary)}
    base = np.array([[ids[h] for h in predicted[r.key]] for r in rows], dtype=np.int16)
    seen = {text_key(c.text) for c in past}
    return past, rows, base, np.array([text_key(c.text) in seen for c in rows])


def prepare():
    outside = histories()[811]
    for study in VALID:
        past, rows, base, repeat = initial(study)
        folder = ROOT / study
        with directory_lock(folder):
            if not (folder / "support.json").exists():
                bank = support(past, outside, rows)
                bank.update(base=base, repeat=repeat)
                meta = {"queries": digest(plan(rows)), "hashes": hashes(bank),
                        "aux": digest([(r.cid, r.text, r.herbs) for r in outside]),
                        "history": digest([(r.cid, r.key, r.herbs) for r in past]),
                        "code": digest(Path(__file__).read_text(encoding="utf8"))}
                store_arrays(folder / "support.npz", bank)
                freeze(folder / "support.json", meta)
            print(study, len(rows), repeat.sum(), flush=True)


def load(study, practice=False):
    if study in VALID and not practice:
        folder = ROOT / study
        past, rows, base, repeat = initial(study)
        info = read_json(folder / "support.json")
        if (info["history"] != digest([(r.cid, r.key, r.herbs) for r in past]) or info["queries"] != digest(plan(rows))
                or info["code"] != digest(Path(__file__).read_text(encoding="utf8"))):
            raise ValueError("different inputs")
    elif study in STUDIES:
        part = "practice" if practice else "test"
        folder = BEFORE / study / part
        info = read_json(folder / "support.json")
        signed = read_json(PARENT / ("lock.json" if practice else "submitted.json"))["studies"][study]
        past, rows, _, _ = cases(study, part)
        entry = read_json(folder / "start.json")
        if (digest(info) != signed["practice" if practice else "inputs"] or info["config"]["start"] != digest(entry)
                or entry["queries"] != digest(plan(rows)) or entry["training"] != digest([(c.cid, c.key, c.herbs)
                                                                                         for c in past])):
            raise ValueError("changed inputs")
    else:
        raise ValueError("unrecognized cohort")
    with np.load(folder / "support.npz", allow_pickle=False) as file:
        bank = dict(file)
    if (hashes(bank) != info["hashes"] or (not practice and any(c.target for c in rows))
            or (study in VALID and (not np.array_equal(bank["base"], base)
                                    or not np.array_equal(bank["repeat"], repeat)))):
        raise ValueError("unverified evidence")
    return past, rows, bank, digest(info)


if __name__ == "__main__":
    prepare()
