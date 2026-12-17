"""Account for lost corrections at the level of individual labels, with no new predictions."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from paired_disagreement import (
    ARMS,
    BASE,
    DOCS,
    EARLY,
    FOLDER,
    SEEDS,
    freeze,
    hba,
    matrices,
)

from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, read_json


def trace(early, current, gold):
    result = {}
    rows = np.arange(len(gold))

    def inside(rank, target, size):
        return np.any(rank[:, :size] == target[:, None], axis=1)

    for k in ARMS[1:]:
        stats = {}
        outcomes = []
        for name, rank, other in (("early", early, current), ("current", current, early)):
            replacement, incumbent = rank[k][:, 4], rank["hold"][:, 4]
            gain = gold[rows, replacement].astype(int)-gold[rows, incumbent].astype(int)
            if not np.all(inside(rank["hold"], replacement, 13)):
                raise ValueError("out of range")
            outcomes.append(gain)
            for label, flag, target in (("win", 1, replacement), ("loss", -1, incumbent)):
                mask = gain == flag
                prefix = name+"_"+label
                stats[prefix] = int(mask.sum())
                for j in (5, 13, 20):
                    stats[f"{prefix}_in_other_{j}"] = int((mask & inside(other["hold"], target, j)).sum())
        a, b = outcomes
        stats["both_win"] = int(((a == 1) & (b == 1)).sum())
        stats["both_loss"] = int(((a == -1) & (b == -1)).sum())
        stats["reversal"] = int(((a == 1) & (b == -1)).sum())
        result[k] = stats
    return result


def main():
    signed = read_json(DOCS / "paired_submission.json")
    new = read_json(DOCS / "submitted.json")
    lock = read_json(DOCS / "lock.json")
    early = read_json(EARLY / "submitted.json")["studies"]
    proof = read_json(DOCS / "scores.json")
    if digest(new) != signed["submitted"] or digest(lock) != signed["lock"] or proof["submitted"] != digest(new):
        raise ValueError("wrong stage")
    counts = {}
    for seed in map(str, SEEDS):
        if not (FOLDER / seed / "ranks.npz").is_file():
            raise ValueError("requires frozen rankings")
        receipt, blind, previous, current = matrices(seed, lock, new, early)
        if signed["plans"][seed] != receipt:
            raise ValueError("unverified rankings")
        rows = hba(BASE, int(seed), "test", blind=False)
        if (plan(rows) != plan(blind) or digest([(r.cid, r.herbs) for r in rows])
                != proof["hba"]["runs"][seed]["targets"]):
            raise ValueError("changed references")
        y = encoded(rows, {h: i for i, h in enumerate(rows[0].vocabulary)})
        counts[seed] = trace(previous, current, y)
        print(seed, flush=True)
    aggregate = {}
    for k in ARMS[1:]:
        total = Counter()
        for result in counts.values():
            total.update(result[k])
        aggregate[k] = dict(total)
    freeze(DOCS / "transitions.json", {"submitted": digest(signed), "counts": counts, "total": aggregate,
                                       "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
