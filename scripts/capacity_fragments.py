"""Additional controls for the size of the search space in the phrase experiment."""
from __future__ import annotations

import itertools
import random

import _bootstrap  # noqa: F401
import numpy as np
from fragment_inputs import DOCS, ROOT, STUDIES, freeze, hashes, load, store_arrays

from tcm_evo.caseskills import phrase
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, directory_lock, read_json

SEEDS = 64
GRID = 577
BATCH = 64


def menu():
    """Static signed grid. Additional draws explore the same conditions as the agent."""
    rules = list(phrase.PROBES.values())
    for n in (2, 3):
        for tools in itertools.combinations(phrase.SCALES, n):
            for signs in itertools.product((-1, 1), repeat=n):
                rules.append(phrase.skill(*zip(tools, ["all"]*n, signs, strict=True)))
    if len(rules) != GRID:
        raise ValueError("changed vocabulary")
    options = list(itertools.product(phrase.SCALES, phrase.CONDITIONS))
    for seed in range(SEEDS):
        rng = random.Random(8421+seed)
        seen = set()
        while len(seen) < 12:
            pairs = rng.sample(options, rng.randint(1, 3))
            steps = [(k, gate, rng.choice((-2., -1., -.5, .5, 1., 2.))) for k, gate in pairs]
            key = tuple(sorted(steps))
            if key not in seen:
                rules.append(phrase.skill(*steps))
                seen.add(key)
    return rules


def seal(folder, rows, bank, rules, fixed=None):
    prepared = phrase.signals(bank)
    chunks = []
    for start in range(0, len(rules), BATCH):
        batch = rules[start:start+BATCH]
        ranks = np.empty((len(batch), len(rows), 20), dtype=np.int16)
        for j, rule in enumerate(batch):
            ranks[j] = phrase.rank(bank, rule, prepared)
            if fixed is not None:
                ranks[j, bank["repeat"]] = fixed[bank["repeat"]]
        path = folder / f"{start:04d}.npz"
        block = {"ranks": ranks}
        meta = hashes(block)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if hashes(dict(data)) != meta:
                    raise ValueError("conflicting ranks")
        else:
            store_arrays(path, block)
        chunks.append(meta)
    rec = {"plan": plan(rows), "bank": hashes(bank), "rules": rules, "chunks": chunks}
    freeze(folder / "plan.json", rec)
    return digest(rec)


def measure(folder, rows, bank, signature, *, fixed=None, frequent=None):
    rec = read_json(folder / "plan.json")
    if signature != digest(rec) or rec["plan"] != plan(rows) or rec["bank"] != hashes(bank):
        raise ValueError("unexpected submission")
    names = {h: j for j, h in enumerate(rows[0].vocabulary)}
    y = np.zeros((len(rows), len(names)), bool)
    head = np.zeros_like(y)
    if frequent is None:
        if bank["repeat"].any():
            raise ValueError("need the full training head for inherited predictions")
        np.put_along_axis(head, bank["id"], bank["head"], 1)
    else:
        head[:, [names[h] for h in frequent]] = True
        if not np.array_equal(np.take_along_axis(head, bank["id"], 1), bank["head"]):
            raise ValueError("different training head")
    for i, r in enumerate(rows):
        y[i, [names[h] for h in r.herbs]] = True
    expected = np.sort(bank["id"], axis=1)
    expected[bank["invalid"]] = -1
    repeated = bank["repeat"]
    if repeated.any():
        if fixed is None:
            raise ValueError("need committed repeat rankings")
        expected[repeated] = np.sort(fixed[repeated], axis=1)
    for i, meta in enumerate(rec["chunks"]):
        with np.load(folder / f"{i*BATCH:04d}.npz", allow_pickle=False) as data:
            block = dict(data)
        if hashes(block) != meta or (np.sort(block["ranks"], axis=2) != expected[None]).any():
            raise ValueError("modified ranking or labels")
        if repeated.any() and (block["ranks"][:, repeated] != fixed[None, repeated]).any():
            raise ValueError("different inherited rankings")
        ids = block["ranks"][:, :, :5]
        ok = np.take_along_axis(y[None], ids, 2) & (ids >= 0)
        tail = ok & ~np.take_along_axis(head[None], ids, 2)
        yield np.stack([m.sum(2, dtype=np.int8) for m in (ok, tail)], axis=2)


def select(totals):
    mean = totals[:GRID].sum(axis=1)
    winner = max(range(GRID), key=lambda i: tuple(mean[i]))

    def trial(indices):
        active = 0
        path = []
        for stage in range(3):
            offers = indices[4*stage:4*stage+4]
            records = [{"active": active, "totals": totals[:, w]} for w in (2*stage+1, 2*stage+2)]
            active = phrase.choose(records, offers, active)["selected"]
            path.append(active)
        return path

    uniform = [trial(random.Random(38001+i).sample(range(1, GRID), 12)) for i in range(SEEDS)]
    gated = [trial(range(start, start+12)) for start in range(GRID, GRID+12*SEEDS, 12)]
    return {"grid": winner, "gain": (mean[winner]-mean[0]).tolist(), "uniform": uniform, "gated": gated}


def practice(study, spec, rules):
    _, rows, bank = load(study, "practice")
    phrase.validate(rows, bank)
    root = ROOT / study / "capacity" / "practice"
    state = read_json(ROOT / study / "shown/state.json")
    if digest(state) != spec["shown"]["state"]:
        raise ValueError("different learning log")
    windows = schedule(rows, 8)
    with directory_lock(root):
        signature = seal(root, rows, bank, rules)
        values = np.vstack([np.stack([a[:, w].sum(axis=1) for w in windows], axis=1)
                            for a in measure(root, rows, bank, signature)])
        for i, (pos, record) in enumerate(zip(windows, state["history"], strict=True)):
            if (digest([(rows[j].cid, rows[j].herbs) for j in pos]) != record["targets"]
                    or any(values[j, i].tolist() != record["totals"][k] for j, k in enumerate(phrase.PROBES))):
                raise ValueError("probe replay mismatch")
        store_arrays(root / "totals.npz", {"values": values})
    stats = select(values)
    return {**stats, "rule": rules[stats["grid"]], "submission": signature, "totals": hashes({"values": values})}


def main():
    lock = read_json(DOCS / "lock.json")
    rules = menu()
    studies = {}
    for s in STUDIES:
        entry = practice(s, lock["studies"][s], rules)
        studies[s] = entry
        print(s, entry["gain"], entry["rule"], flush=True)
    freeze(DOCS / "capacity_lock.json", {"lock": digest(lock), "rules": digest(rules), "n": len(rules),
                                        "seeds": SEEDS, "studies": studies})


if __name__ == "__main__":
    main()
