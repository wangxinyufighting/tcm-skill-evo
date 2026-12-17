"""Post hoc diagnostics of the frozen outcomes, without any new predictions or selection."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import numpy as np
from bench_outpatient import DOCS, checked, m, o
from lock_outpatient import key
from outpatient_history import history

from tcm_evo.io import digest, read_json

ARMS = ("agent", "hidden", "nearest", "context", "history", "no_balance", "error_history", "mlp16",
        "mlp8", "logistic", "ptm_route", "ptm_cross")


def diagnose(rows, prefix, train, y, ranks):
    known = {key(r) for r in prefix}
    overlap = np.array([key(r) in known for r in rows])
    short = np.array([len(m.normalize(r.hpi)) < 30 for r in rows])
    _, idx, size = np.unique([r.patient for r in rows], return_inverse=True, return_counts=True)
    buckets = np.argsort(-train.sum(0), kind="stable").argsort()
    bands = {"first20": buckets < 20, "next80": (buckets >= 20) & (buckets < 100), "rest": buckets >= 100}
    # Counts alone for small cells. No case identifiers, row-level examples or text.
    strata = {"overlap": overlap, "novel": ~overlap, "once": size[idx] == 1, "two_three": size[idx] <= 3,
              "four_plus": size[idx] >= 4, "short": short, "long": ~short}
    strata["two_three"] &= size[idx] > 1
    fields, indicators = {}, {}
    for arm in ARMS:
        chosen = ranks[arm][:, :5]
        flag = np.zeros_like(y)
        np.put_along_axis(flag, chosen, True, axis=1)
        indicators[arm] = flag
        received = flag & y
        hits = received.sum(1)
        result = {"hits": int(hits.sum()),
                  "bands": {k: {"hits": int(received[:, group].sum()), "slots": int(flag[:, group].sum())}
                            for k, group in bands.items()},
                  "groups": {k: int(hits[group].sum()) for k, group in strata.items()}}
        if arm != "agent":
            agent = indicators["agent"]
            delta = (agent & y).sum(1)-hits
            patient_delta = np.bincount(idx, weights=delta)
            result.update({"added": int((agent & y & ~flag).sum()), "lost": int((flag & y & ~agent).sum()),
                           "changed_slots": int((flag & ~agent).sum()),
                           "patient_wins": int((patient_delta > 0).sum()),
                           "patient_losses": int((patient_delta < 0).sum()),
                           "equal_patient_delta": float(np.mean(patient_delta/size)/5),
                           "different_rows": int((flag != agent).any(1).sum())})
        fields[arm] = result
    return {"arms": fields, "targets": {k: int(y[:, group].sum()) for k, group in bands.items()},
            "groups": {k: int(mask.sum()) for k, mask in strata.items()}}


def main():
    scores = read_json(DOCS / "scores.json")
    stamp, parts = checked()
    if stamp != scores["submitted"]:
        raise ValueError("changed scores")
    prefix, train, _, _ = history()
    result = {"scores": digest(scores), "splits": {}}
    for split, (folder, rows, receipt, _) in parts.items():
        y, ranks = o.reveal(folder, rows, receipt)
        record = diagnose(rows, prefix, train, y, ranks)
        if any(v["hits"] != scores["splits"][split]["scores"][k]["5"]["hits"]
               for k, v in record["arms"].items()):
            raise ValueError("recount failed")
        result["splits"][split] = record
    o.freeze(DOCS / "diagnosis.json", result)
    print(digest(result))


if __name__ == "__main__":
    main()
