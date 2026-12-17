"""Build a disjoint outside list and reproduce the signed 48-candidate starting scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bridge_inputs import BOOK as OLD_BOOK
from composition_cases import source
from eval_case_skills import draft_input
from learn_bridge import PARENT as OLD
from learn_bridge import ROOT as PRIOR
from learn_bridge import STUDIES, active, inherited
from moment_cases import OUT, PREVIOUS, PRIMARY, old
from moment_cases import ROOT as FIRST
from reopen_auxiliary import (
    BOOK,
    EXP,
    MODES,
    PARENT,
    ROOT,
    SMOOTH,
    freeze,
    hashes,
    store_arrays,
    texts,
)

from tcm_evo.caseskills import moments, readings
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, Record, load, mapping
from tcm_evo.caseskills.local_learning import partial
from tcm_evo.caseskills.reading_stream import array_hash, schedule
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

WIDTH = 48
ADD = 16


def cases(study, part):
    if study != "sdpr" or part != "test":
        return source(study, part)
    # Restore from the label-free text sidecar. Never open test_id.txt before sealing.
    past = load(DEFAULT_DATA, "train", EXP / "inputs")
    sidecar = read_json(EXP / "inputs/test.json")
    rows = []
    for i in range(len(sidecar)):
        key = f"test_{i}"
        row = sidecar[key]
        if set(row) != {"cues", "text"}:
            raise ValueError("expected only blind text")
        rows.append(Record(key, "test", tuple(row["cues"]), "", past[0].vocabulary, row["text"]))
    drafts = draft_input(EXP / "text_holdout/test/bare/predictions.json", rows)
    return past, rows, readings.draft_terms(rows, drafts, past[0].vocabulary), EXP / "scoped/sdpr/test/evidence"


def parent_bank(study, part, past, rows, proof):
    path = (FIRST if study == PRIMARY else old.ROOT) / study / part
    info = read_json(path / "signals.json")
    if digest(info) != read_json(PREVIOUS / "lock.json")["studies"][study]["inputs"][part]:
        raise ValueError("changed evidence")
    with np.load(path / "signals.npz", allow_pickle=False) as data:
        bank = dict(data)
    if hashes(bank) != info["hashes"]:
        raise ValueError("changed readings")
    bank.update(moments.cached(OUT / study / part, past, rows, bank["id"]))
    programs = read_json(OLD / "lock.json")["studies"][study]["read"]["shown"]
    score = np.empty_like(bank["score"])
    if part == "practice":
        for i, positions in enumerate(schedule(rows, 8)):
            name = active(programs, i)
            score[positions] = inherited(partial(bank, positions), "read", programs["programs"][name])
    else:
        name = programs["decisions"][-1]["selected"]
        score[:] = inherited(bank, "read", programs["programs"][name])
    if (digest(plan(rows)) != proof["rows"] or score.shape != (len(rows), WIDTH)
            or array_hash(score) != proof["hashes"]["score"]
            or any(array_hash(bank[k]) != proof["hashes"][k] for k in ("id", "invalid", "prior"))):
        raise ValueError("different competence before each window")
    return bank, score


def auxiliary(rows):
    vocab, universe = mapping(DEFAULT_DATA / "herb_mapping.txt"), texts()
    old = read_json(PARENT / "lock.json")["auxiliary"]
    stamp = read_json(BOOK / "inputs.json")
    if (stamp["auxiliary"] != digest(old) or digest(universe) != old["queries"] or digest(vocab) != old["vocab"]
            or any(c.vocabulary != rows[0].vocabulary for c in rows)):
        raise ValueError("incompatible auxiliary universe")
    lookup, index = {t: i for i, t in enumerate(universe)}, {h: i for i, h in enumerate(vocab)}
    ids = np.asarray([lookup[c.text] for c in rows])
    cols = np.array([index.get(h, -1) for h in rows[0].vocabulary])

    def select(value):
        result = value[ids[:, None], cols]
        result[:, cols < 0] = 0
        return result

    result = {}
    for k in readings.MODES:
        file = OLD_BOOK / (k+".npz")
        if readings._sha(file) != old["views"][k]["sha256"]:
            raise ValueError("different text readings")
        with np.load(file, allow_pickle=False) as data:
            x = select(data["change"])
            if k == "span":
                result["direct"] = x
                result["freq"] = np.where(cols < 0, 0., data["prior"][cols])
            else:
                result["direct"] += x
    result["direct"] /= 3
    for view in MODES:
        info = read_json(BOOK / (view+".json"))
        with np.load(BOOK / (view+".npz"), allow_pickle=False) as data:
            if info["inputs"] != digest(stamp):
                raise ValueError("different data lineage")
            for power in SMOOTH:
                key = view+str(power)
                change = data[key]
                if array_hash(change) != info["values"][key]:
                    raise ValueError("changed high-order evidence")
                result[key] = select(change)
    return result


def extend(past, rows, draft, folder, bank, initial, aux):
    original = readings.hydrate(readings.compile_books(folder, past, [], rows), slice(None))
    prior = original["original_prior"]
    direct = sum(original["original_"+k] for k in readings.MODES)/3
    # Only first-pass evidence is available for an outside label. Its rank must still beat an incumbent.
    basic = prior+1.2*direct*(.13/(prior+.03))**.32
    if draft is not None:
        basic += .09*draft["linear"]+.035*draft["reciprocal"]
    outside = aux["direct"]+.2*aux["freq"]
    proposal = basic+1.5*outside+.5*(aux["near3"]+aux["long3"])
    np.put_along_axis(proposal, bank["id"], -np.inf, axis=1)
    extra = np.argsort(-proposal, axis=1, kind="stable")[:, :ADD].astype(np.int32)
    ids = np.concatenate([bank["id"], extra], axis=1)
    if (len(prior) < ids.shape[1] or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
            or np.any(ids < 0) or np.any(ids >= len(prior))):
        raise ValueError("invalid shortlist")
    def subset(x):
        return np.take_along_axis(np.broadcast_to(x, direct.shape), ids, axis=1)
    score = subset(basic)
    score[:, :WIDTH] = initial
    out = {"id": ids, "score": score, "prior": subset(prior), "invalid": bank["invalid"],
           **{k: subset(v) for k, v in aux.items()}}
    for view in MODES:
        for power, strength in SMOOTH.items():
            key = view+str(power)
            x = bank[key]/(bank[key+"_mass"]+strength)
            out["main_"+key] = np.pad(x, ((0, 0), (0, ADD)))
    seen = {text_key(r.text) for r in past}
    out["repeat"] = np.array([text_key(r.text) in seen for r in rows])
    return out


def metadata(study, part, past, rows):
    if part not in ("practice", "test") or not rows:
        raise ValueError("missing split")
    verify_split(past, rows)
    if part == "practice" and any(c.split != "train" for c in rows):
        raise ValueError("training only")
    if part == "test" and any(c.split != "test" or c.target for c in rows):
        raise ValueError("expected blind inputs")
    proof = read_json(PRIOR / study / "read" / (part+".json"))
    if part == "practice":
        signed = read_json(PARENT / "lock.json")["studies"][study]["read"]["inputs"]
    else:
        signed = read_json(PARENT / "submitted.json")["studies"][study]["inputs"]["read"]
    if digest(proof) != signed or digest(plan(rows)) != proof["rows"]:
        raise ValueError("unverified parent")
    return {"study": study, "part": part, "source": digest(Path(__file__).read_text(encoding="utf8")),
            "plan": proof["rows"], "parent": signed, "columns": digest(rows[0].vocabulary),
            "prefix": digest([(c.cid, c.key, c.herbs) for c in past]),
            "auxiliary": {k: digest(read_json(BOOK / (k+".json"))) for k in MODES}}


def build(study, part):
    past, rows, draft, folder = cases(study, part)
    config = metadata(study, part, past, rows)
    dest = ROOT / study / part
    with directory_lock(dest):
        meta, path = dest / "bank.json", dest / "bank.npz"
        if not meta.exists():
            proof = read_json(PRIOR / study / "read" / (part+".json"))
            bank, score = parent_bank(study, part, past, rows, proof)
            result = extend(past, rows, draft, folder, bank, score, auxiliary(rows))
            if part == "practice" and result["repeat"].any():
                raise ValueError("practice text seen in prefix")
            store_arrays(path, result)
            freeze(meta, {"config": config, "values": hashes(result)})
        else:
            with np.load(path, allow_pickle=False) as loaded:
                result = dict(loaded)
            if {"config": config, "values": hashes(result)} != read_json(meta):
                raise ValueError("different or corrupt observations")
    return rows, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    p.add_argument("--parts", nargs="+", choices=("practice", "test"), default=["practice", "test"])
    args = p.parse_args()
    for part in args.parts:
        for s in args.studies:
            rows, bank = build(s, part)
            print(s, part, bank["id"].shape, int(bank["repeat"].sum()), flush=True)
