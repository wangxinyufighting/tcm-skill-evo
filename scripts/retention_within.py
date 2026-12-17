"""Post-hoc audit of head versus tail and the first unused window after every promotion."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from learn_within import DOCS, PARENT, PRIOR, ROOT, STUDIES, freeze

from tcm_evo.io import digest, read_json


def trajectory(state, lock):
    if digest(state) != lock["state"] or state["decisions"] != lock["decisions"]:
        raise ValueError("changed log")
    history, out = state["history"], []
    for stage, d in enumerate(state["decisions"], 1):
        old, new = d["incumbent"], d["selected"]
        if new == old:
            continue
        p = 2*stage
        changes = []
        for h in history[p-1:p+2]:
            changes.append([h["totals"][new][j]-h["totals"][old][j] for j in (0, 1)])
        if (changes[:2] != [list(pair) for pair in zip(d["trials"][new]["front"], d["trials"][new]["tail"],
                                                       strict=True)] or history[p+1]["active"] != new):
            raise ValueError("inconsistent admission")
        out.append({"stage": stage, "old": old, "new": new, "gate": changes[:2], "next": changes[2],
                    "gate_n": history[p-1]["n"]+history[p]["n"], "next_n": history[p+1]["n"]})
    return out


def split_hits(report):
    """Integer correct slots. The training head is redefined inside each split."""
    out = {}
    for k, item in report["edits"].items():
        delta = report["scores"]["agent"]["tail5"]-report["scores"][k]["tail5"]
        tail = round(delta*5*report["n"])
        out[k] = {"head": item["5"]["net"]-tail, "tail": tail}
    return out


def main():
    result = {}
    for name, docs, path in (("reopen", PARENT, PRIOR), ("within", DOCS, ROOT)):
        lock, scores, submitted = (read_json(docs / f"{k}.json") for k in ("lock", "scores", "submitted"))
        if submitted["lock"] != digest(lock) or scores["submitted"] != digest(submitted):
            raise ValueError("unsigned source")
        study = {"scores": digest(scores), "runs": {}}
        for s in STUDIES:
            data = scores["hba"]["runs"][s] if s.isdigit() else scores[s]
            study["runs"][s] = {"hits": split_hits(data)}
            for mode in ("shown", "hidden"):
                log = read_json(path / s / mode / "state.json")
                study["runs"][s][mode] = trajectory(log, lock["studies"][s][mode])
        result[name] = study
    freeze(DOCS / "retention.json", result)


if __name__ == "__main__":
    main()
