"""Submit all signed predictions before scoring. Restore both versions' label ledgers independently."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from bench_disagreement import JOINT, joint
from renewal_inputs import (
    DOCS,
    PRIOR,
    ROOT,
    STUDIES,
    freeze,
    hashes,
    store_arrays,
    test_inputs,
)
from renewal_scale import restore
from scoped_policy import ids_to_names

from tcm_evo.caseskills import renewal as r
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, directory_lock, read_json

CONTROLS = ("prior", "stale", "refresh", "hidden", "restart", "online", "grid", "pilot")


def memories(study, card):
    rows, bank, signature = restore(study, "practice")
    proof = read_json(ROOT / study / "practice/proof.json")
    if signature != card["evidence"]:
        raise ValueError("wrong training records")
    vocab = rows[0].vocabulary
    prior = read_json(ROOT / study / "practice/anchor.json")
    if prior["hashes"] != hashes(bank):
        raise ValueError("missing ranking")
    book = {k: r.Ledger(vocab) for k in ("old", "new")}
    for i, pos in enumerate(schedule(rows, 8)):
        group = [rows[j] for j in pos]
        if digest([(c.cid, c.herbs) for c in group]) != proof["source"]["targets"][i]:
            raise ValueError("wrong revealed training labels")
        gold = encoded(group, {h: j for j, h in enumerate(vocab)}).astype(bool)
        book["old"].add(group, bank["old"][pos], r.ordinal(len(group)), gold)
        book["new"].add(group, bank["new"][pos], bank["confidence"][pos], gold)
        if i == 3:
            frozen = book["old"].summarize()
    data = {v: ledger.summarize() for v, ledger in book.items()}
    if digest({v: {k: a.tolist() for k, a in mem.items()} for v, mem in data.items()}) != card["memory"]:
        raise ValueError("wrong final label evidence")
    return dict(data, frozen=frozen)


def methods(card):
    probes = r.probes()

    def chosen(mode="shown", i=-1, field="choices"):
        key = card[mode][field][i]["selected"]
        return {**probes, **{k: v for b in card[mode]["offers"] for k, v in b.items()}}[key]

    agent, first = chosen(), chosen(i=0)
    nocond = r.rule(*[[a, b, c, d, "all"] for a, b, c, d, _ in agent["steps"]])
    return {"agent": agent, "prior": probes["keep"], "grid": probes[card["grid"]], "pilot": probes[r.PILOT],
            "online": probes[card["online"][-1]["selected"]], "hidden": chosen("hidden"), "restart": chosen("restart"),
            "matched": chosen(field="matched"), "hidden_matched": chosen("hidden", field="matched"),
            "restart_matched": chosen("restart", field="matched"), "retain": chosen(field="retain"),
            "stale": first, "refresh": first, "old_more": first, "second": chosen(i=1), "no_gate": nocond,
            "ordinal": agent, "permuted": agent, "new_only": agent}


def permutation(memory):
    # Do not change the number or type of cases available to the policy.
    # Shuffle label identities only within blocks of similar appearance counts.
    order = np.argsort(memory["count"], kind="stable")
    perm = np.arange(len(order))
    for i in range(0, len(order), 20):
        block = order[i:i+20]
        perm[block] = np.roll(block, len(block)//2)
    return perm


def rankings(bank, rules, memories):
    base, confidence, repeat = (bank[k] for k in ("new", "confidence", "repeat"))
    perm = permutation(memories["new"])
    out = {}
    for name, rule in rules.items():
        old = memories["old"]
        live = memories[{"stale": "frozen", "old_more": "old"}.get(name, "new")]
        if name == "new_only":
            old = live
        if name == "permuted":
            live, old = [{k: v[perm] for k, v in item.items()} for item in (live, old)]
        scale = r.ordinal(len(base)) if name == "ordinal" else confidence
        applied = r.rank(base, scale, repeat, live, old, rule)
        if not np.array_equal(np.sort(base), np.sort(applied)) or not np.array_equal(base[repeat], applied[repeat]):
            raise ValueError("invalid change")
        out[name] = applied
    return out


def collect(study, rows, lock):
    if any(row.target or row.split != "test" for row in rows):
        raise ValueError("unblinded input")
    folder = ROOT / study / "test"
    with np.load(folder / "final.npz", allow_pickle=False) as saved:
        data = dict(saved)
    rules = methods(lock["studies"][study])
    extra = {k+"_joint" for k in JOINT} if study == "sdpr" else set()
    if set(data) != set(rules) | extra:
        raise ValueError("missing submissions")
    invalid = (data["prior"] == -1).all(axis=1)
    ranks = {k: ids_to_names(rows, v, invalid) for k, v in data.items()}
    record = read_json(PRIOR / "submitted.json")["studies"][study]
    if (digest(plan(rows)) != record["plan"] or digest(ranks["prior"]) != record["rankings"]["agent"]
            or (study == "sdpr" and digest(ranks["prior_joint"]) != record["rankings"]["agent_joint"])):
        raise ValueError("different control")
    return ranks, {"plan": digest(plan(rows)), "n": len(rows), "rankings": {k: digest(v) for k, v in ranks.items()},
                   "rules": digest(rules), "inputs": digest(read_json(folder / "anchor.json")), "arrays": hashes(data)}


def main():
    lock = read_json(DOCS / "lock.json")
    if (lock["parent"] != digest(read_json(PRIOR / "submitted.json")) or set(lock["studies"]) != set(STUDIES)
            or read_json(DOCS / "audit.json")["lock"] != digest(lock)
            or lock["code"]["renewal.py"] != digest(Path(r.__file__).read_text(encoding="utf8"))):
        raise ValueError("unverified policy")
    records = {}
    for s in STUDIES:
        card = lock["studies"][s]
        ledgers = memories(s, card)
        rows, bank, _ = restore(s, "test")
        r.validate(rows, bank)
        data = rankings(bank, methods(card), ledgers)
        if s == "sdpr":
            past, _, _, _ = test_inputs(s)
            joint(past, rows, data)
        root = ROOT / s / "test"
        with directory_lock(root):
            file = root / "final.npz"
            if not file.exists():
                store_arrays(file, data)
            _, record = collect(s, rows, lock)
            if record["arrays"] != hashes(data):
                raise ValueError("changed submission")
            freeze(root / "submission.json", {"lock": digest(lock), "plan": plan(rows), "receipt": record})
        records[s] = record
        print(s, len(rows), len(record["rankings"]), flush=True)
    freeze(DOCS / "submitted.json", {"lock": digest(lock), "studies": records,
                                    "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
