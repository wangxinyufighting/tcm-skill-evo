"""Post hoc paired decomposition of reallocating head slots and changing within-group order."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import paired_ci
from eval_motifs import labels
from renewal_inputs import (
    DOCS,
    ROOT,
    STUDIES,
    freeze,
    hashes,
    store_arrays,
    test_inputs,
)

from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("agent", "hidden", "restart", "grid", "online", "pilot", "ordinal", "permuted", "stale", "refresh")
KEYS = ("total", "head5", "other5", "slots", "count_only", "order_only", "interaction", "allocation", "ordering")
FOLDS = [v for v in STUDIES if v.isdigit()]


def cross(source, priority, head):
    """Use source's group sequence and priority's order within each group."""
    if (source < 0).any() or not np.array_equal(np.sort(source), np.sort(priority)):
        raise ValueError("mismatched candidates")
    # Stable group sort, then place the new order into the old positions.
    goal = np.argsort(head[source], axis=1, kind="stable")
    order = np.argsort(head[priority], axis=1, kind="stable")
    out = np.empty_like(source)
    np.put_along_axis(out, goal, np.take_along_axis(priority, order, axis=1), 1)
    if not np.array_equal(head[out], head[source]):
        raise ValueError("group composition changed")
    return out


def blind(study, ref):
    past, rows, _, _ = test_inputs(study)
    names = {h for h, _ in Counter(x for c in past for x in c.herbs).most_common(20)}
    head = np.array([h in names for h in rows[0].vocabulary])
    folder = ROOT / study / "test"
    with np.load(folder / "final.npz", allow_pickle=False) as src:
        ranks = dict(src)
    if hashes(ranks) != ref["arrays"] or digest(plan(rows)) != ref["plan"] or any(r.target for r in rows):
        raise ValueError("different study")
    base = ranks["prior"]
    outputs = {}
    for k in ARMS:
        outputs[k+"_order"] = cross(base, ranks[k], head)
        outputs[k+"_count"] = cross(ranks[k], base, head)
    file = folder / "swaps.npz"
    if not file.exists():
        store_arrays(file, outputs)
    else:
        with np.load(file, allow_pickle=False) as old:
            if hashes(dict(old)) != hashes(outputs):
                raise ValueError("changed proposals")
    proof = {"plan": plan(rows), "head": head.tolist(), "ranks": hashes(outputs)}
    freeze(folder / "swaps.json", proof)
    return rows, head, {**ranks, **outputs}, digest(proof)


def effects(rows, head, ranks, prior):
    y = encoded(rows, {h: i for i, h in enumerate(rows[0].vocabulary)})
    top = {k: a[:, :5] for k, a in ranks.items()}
    hit = {k: np.take_along_axis(y, v, 1) for k, v in top.items()}
    totals = {k: a.sum(1).astype(int) for k, a in hit.items()}
    base = totals["prior"]
    matrix = {}
    movements = {}
    for k in ARMS:
        delta = totals[k]-base
        count, order = (totals[k+"_"+key]-base for key in ("count", "order"))
        interaction = delta-count-order
        slots = head[top[k]].sum(1)-head[top["prior"]].sum(1)
        high = (hit[k]*head[top[k]]).sum(1).astype(int)-(hit["prior"]*head[top["prior"]]).sum(1).astype(int)
        if int(delta.sum()) != prior["changes"][k]["net"]:
            raise ValueError("new main effect")
        matrix[k] = np.column_stack((delta, high, delta-high, slots, count, order, interaction,
                                     count+.5*interaction, order+.5*interaction))
        movements[k] = {name: [int(m.sum()), int(slots[m].sum()), int(high[m].sum()), int((delta-high)[m].sum())]
                        for name, m in (("more", slots > 0), ("same", slots == 0), ("less", slots < 0))}
    return matrix, movements


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    saved = read_json(DOCS / "submitted.json")
    sig = {"source": digest(saved), "studies": {}, "code": digest(Path(__file__).read_text(encoding="utf8"))}
    path = DOCS / "swaps.json"
    if args.score:
        signed = read_json(path)
        if signed["code"] != sig["code"] or signed["source"] != sig["source"] or set(signed["studies"]) != set(FOLDS):
            raise ValueError("missing crossover submissions")
        results = read_json(DOCS / "scores.json")
        if results["submitted"] != sig["source"]:
            raise ValueError("different study")
    groups, data, runs = [], [], {}
    for study in FOLDS:
        inputs, head, ranks, receipt = blind(study, saved["studies"][study])
        sig["studies"][study] = receipt
        print(study, receipt, flush=True)
        if args.score:
            if signed["studies"][study] != receipt:
                raise ValueError("unsubmitted forecasts")
            rows = labels(study)
            orig = results["hba"]["runs"][study]
            if plan(inputs) != plan(rows) or digest([(r.cid, r.herbs) for r in rows]) != orig["targets"]:
                raise ValueError("changed references")
            block, movement = effects(rows, head, ranks, orig)
            groups.extend(text_key(c.text) for c in rows)
            data.append(np.hstack(list(block.values())))
            runs[study] = {"moves": movement, "effects": {k: dict(zip(KEYS, v.sum(0).tolist(), strict=True))
                                                         for k, v in block.items()}}
    freeze(path, sig)
    if not args.score:
        return
    matrix = np.vstack(data)/5
    ci = paired_ci(groups, matrix, repeats=10000)
    summary = {k: {} for k in ARMS}
    for i, value in enumerate(matrix.mean(axis=0)):
        a, m = divmod(i, len(KEYS))
        summary[ARMS[a]][KEYS[m]] = {"delta": float(value), "ci95": ci[i].tolist(),
                                     "net": sum(v["effects"][ARMS[a]][KEYS[m]] for v in runs.values())}
    freeze(DOCS / "allocation.json", {"submitted": digest(sig), "results": summary,
                                      "runs": runs, "n": len(groups), "groups": len(set(groups))})


if __name__ == "__main__":
    main()
