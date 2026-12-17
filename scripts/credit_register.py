"""Post hoc error analysis using only signed parent and agent forecasts."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from eval_motifs import labels
from register_inputs import DOCS, ROOT, cases, freeze, hashes

from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, read_json


def credits(study, mode, state):
    src = read_json(ROOT / study / mode / "state.json")
    if digest(src) != state["state"]:
        raise ValueError("different proposal history")
    history = src["history"]
    changes = []
    for change in state["changes"]:
        lane, i = change["lane"], change["window"]
        trial = history[i-2:i+1]
        new, old = [[h["scores"][lane][change[key]] for h in trial] for key in ("new", "old")]
        diffs = [a[3]-b[3] for a, b in zip(new, old, strict=True)]
        if min(diffs[:2]) < 0 or sum(diffs[:2]) <= 0 or diffs[-1] != change["next"]:
            raise ValueError("incorrect promotion")
        changes.append({**change, "previous": old, "admitted": new, "paired": diffs})
    return changes


def inspect(study, signed, result):
    _, blind, _, _ = cases(study, "test")
    folder = ROOT / study / "test"
    info = read_json(folder / "support.json")
    with np.load(folder / "support.npz", allow_pickle=False) as f:
        e = dict(f)
    with np.load(folder / "submitted.npz", allow_pickle=False) as f:
        ranks = dict(f)
    if (digest(info) != signed["inputs"] or info["hashes"] != hashes(e) or signed["arrays"] != hashes(ranks)
            or digest(plan(blind)) != signed["plan"] or not np.array_equal(e["base"], ranks["base"])):
        raise ValueError("different predictions")
    rows = labels(study)
    if plan(blind) != plan(rows) or result["targets"] != digest([(c.cid, c.herbs) for c in rows]):
        raise ValueError("different labels")
    y = encoded(rows, {h: i for i, h in enumerate(rows[0].vocabulary)})
    old, new = ranks["base"][:, 4], ranks["agent"][:, 4]
    ii = np.arange(len(rows))
    changed = old != new
    gaps = {k: e[k][ii, new]-e[k][ii, old] for k in ("p2", "p4", "p8")}
    source = (ranks["base"][:, 5:13] == new[:, None]).argmax(1)+6
    def summarize(mask):
        take = mask & changed
        a, b = y[ii[take], new[take]], y[ii[take], old[take]]
        return {"n": int(take.sum()), "in": int(a.sum()), "out": int(b.sum()),
                "only_in": int(((a == 1) & (b == 0)).sum()), "only_out": int(((b == 1) & (a == 0)).sum()),
                "net": int(a.sum()-b.sum()), "average_gap": {k: float(v[take].mean()) if take.any() else None
                                                            for k, v in gaps.items()}}
    masks = {"all": changed, "both": (gaps["p2"] >= 0) & (gaps["p4"] >= 0),
             "near": source <= 8, "higher_frequency": e["counts"][new] > e["counts"][old],
             "short": np.array([len(r.text) <= 10 for r in rows]), "light": e["mass8"] < .01}
    masks.update({"not_"+k: ~v for k, v in masks.items() if k != "all"})
    outcome = {k: summarize(m) for k, m in masks.items()}
    totals = result["edits"]["all"]
    if any(outcome["all"][k] != totals.get(field, 0) for k, field in
           (("n", "front"), ("in", "front_in"), ("out", "front_out"))):
        raise ValueError("mismatched edits")
    return outcome


def main():
    lock, signed, scores = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted", "scores"))
    if digest(lock) != signed["lock"] or digest(signed) != scores["submitted"]:
        raise ValueError("missing submission")
    studies = {}
    for name, result in scores["hba"]["runs"].items():
        state = lock["studies"][name]
        changes = {k: credits(name, k, state[k]) for k in ("shown", "hidden")}
        data = inspect(name, signed["studies"][name], result)
        studies[name] = {"history": changes, "front": data}
        print(name, data["all"], flush=True)
    freeze(DOCS / "diagnosis.json", {"scores": digest(scores), "studies": studies,
                                     "code": digest(Path(__file__).read_text(encoding="utf8"))})


if __name__ == "__main__":
    main()
