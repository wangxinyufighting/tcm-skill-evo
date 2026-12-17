"""Verify all 120 probe rankings window by window and trace when a program ceases to help."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from conditional_inputs import DOCS, ROOT, STUDIES, freeze, hashes

from tcm_evo.caseskills import differential as d
from tcm_evo.caseskills.reading_stream import array_hash
from tcm_evo.io import digest, read_json


def validate_pilot():
    pilot = read_json(DOCS / "pilot.json")
    counts = {}
    for mode in d.MODES:
        path = ROOT / "trials/42" / mode
        state = read_json(path / "state.json")
        runs = []
        for i, row in enumerate(pilot["history"]):
            folder = ROOT / "pilot" / str(i)
            before = read_json(folder / "commit.json")
            with np.load(folder / "probes.npz", allow_pickle=False) as saved:
                arrays = dict(saved)
            file = path / f"rollouts/{i:02d}.json"
            after = read_json(file)
            if (digest(file.read_text(encoding="utf8")) != state["history"][i]["submission"]
                    or digest(before) != row["receipt"] or hashes(arrays) != before["arrays"]
                    or set(arrays) != set(d.probes()) or before["plan"] != after["plan"]):
                raise ValueError("mismatched pilot inputs")
            for key, original in arrays.items():
                restored = np.asarray(after["rankings"][after["key"][key]], dtype=original.dtype)
                if array_hash(restored) != after["key"][key] or not np.array_equal(original, restored):
                    raise ValueError(f"different operation: {key} in {i}")
            runs.append([len(before["plan"]), len(arrays)])
        counts[mode] = runs
    return counts


def track(folder, mode, card):
    state = read_json(folder / mode / "state.json")
    if digest(state) != card["state"]:
        raise ValueError("changed trajectory")
    pairs = []
    outcomes = []
    for i, selection in enumerate(card["choices"], 1):
        obs = read_json(folder / mode / f"feedback/{2*i-1:02d}.json")
        pairs.append(len(obs["packet"].get("成对病例", [])))
        k = selection["selected"]
        if k != "keep":
            stats = [row["stats"][k] for row in state["history"][2*i:]]
            outcomes.append({"stage": i, "selected": k, "admission": [z[2:] for z in stats[:2]],
                             "next": [z[2:] for z in stats[2:4]]})
    return {"pairs": pairs, "outcomes": outcomes}


def main():
    from argparse import ArgumentParser

    p = ArgumentParser(description=__doc__)
    p.add_argument("--check-pilot", action="store_true")
    args = p.parse_args()
    check = validate_pilot()
    print(check, flush=True)
    if args.check_pilot:
        return
    lock = read_json(DOCS / "lock.json")
    studies = {}
    for s in STUDIES:
        record = lock["studies"][s]
        studies[s] = {k: track(ROOT / "trials" / s, k, record[k]) for k in d.MODES}
    freeze(DOCS / "audit.json", {"code": digest(Path(__file__).read_text(encoding="utf8")),
                                 "lock": digest(lock), "verified": check, "studies": studies})


if __name__ == "__main__":
    main()
