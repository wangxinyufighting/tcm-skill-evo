"""Diagnose the source of concentrated misses and compare local with full history on training only."""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from register_inputs import DOCS, ROOT, freeze, hashes, histories, inputs
from reopen_auxiliary import store_arrays
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest, read_json

PATTERNS = {"all": ".", "use": "用于", "enumerate": "、", "pulse": "舌|脉", "terms": "性|炎|综合征|感染|癌|肿瘤",
            "formal": "之|者|亦|其|诸|凡|不已", "mark": "[；：]", "number": r"\d", "rx": "[方散汤丸]"}


def reporting(past):
    freq = Counter(h for c in past for h in c.herbs)
    table = {}
    for k, pattern in PATTERNS.items():
        group = [r for r in past if re.search(pattern, r.text)]
        table[k] = [len(group), sum(len(c.herbs) for c in group),
                    sum(any(freq[h] <= 10 for h in c.herbs) for c in group)]
    # Standardize the other rows to the exact label count and text length bins seen in the marked group.
    pairs = defaultdict(lambda: [[0, 0], [0, 0]])
    for c in past:
        row = pairs[len(c.herbs), len(c.text)//10][int("用于" in c.text)]
        row[0] += 1
        row[1] += int(any(freq[h] <= 10 for h in c.herbs))
    usable = [pair for pair in pairs.values() if all(a for a, _ in pair)]
    n = sum(x for _, (x, _) in usable)
    est = sum(x*b/a for (a, b), (x, _) in usable)
    return {"raw": table, "overlap": n, "observed": sum(y for _, (_, y) in usable), "expected": est}


def exercise(past, aux, rows, anchor, pattern):
    history = [*past, *aux]
    use = re.compile(pattern).search
    pos = [i for i, r in enumerate(rows) if use(r.text)]
    group = [rows[i] for i in pos]
    idx = {h: i for i, h in enumerate(rows[0].vocabulary)}
    counts = encoded(past, idx).sum(0)
    rare = (counts >= 1) & (counts <= 10)
    labels = csr_matrix(encoded(history, idx))
    base = anchor[pos]
    scores = np.zeros((len(pos), len(idx)), np.float32)
    np.put_along_axis(scores, base, (.5/(1+np.arange(20)/4))[None], axis=1)
    choices = {"base": base}
    local = [i for i, r in enumerate(history) if use(r.text)]
    for source, select in (("local", local), ("all", list(range(len(history))))):
        vec = TfidfVectorizer(ngram_range=(1, 4), min_df=2, binary=True, dtype=np.float32)
        x = vec.fit_transform(history[i].text for i in select)
        z = vec.transform(r.text for r in group)
        y = labels[select].T.tocsr()
        prior = np.asarray(y.sum(1)).ravel()/len(select)
        readings = {"prior": prior[None, :]}
        for start in range(0, len(pos), 64):
            sl = slice(start, start+64)
            sim = (z[sl] @ x.T).toarray()
            for d, m in ((2, .2), (3, .03), (4, .005), (6, .001)):
                weight = sim**d
                val = ((y @ weight.T).T+prior*m)/(weight.sum(axis=1, keepdims=True)+m)
                if str(d) not in readings:
                    readings[str(d)] = np.zeros_like(scores)
                readings[str(d)][sl] = val
        for name, bank in readings.items():
            for weight in (.5, 2, 10):
                key = f"{source}_{name}_{weight}"
                choices[key] = np.argsort(-(scores+weight*bank), axis=1, kind="stable")[:, :20]
    path = ROOT / "patterns" / digest(pattern)
    store_arrays(path / "rankings.npz", choices)
    proof = {"plan": plan(group), "rankings": hashes(choices)}
    freeze(path / "plan.json", proof)
    truth = encoded(group, idx)
    results = {}
    for name, ids in choices.items():
        ok = np.take_along_axis(truth, ids, axis=1)
        results[name] = [int(ok[:, :5].sum()), int(ok.sum()), int((ok*rare[ids]).sum())]
    return {"n": len(pos), "gold": int(truth.sum()), "rare": int((truth*rare).sum()), "n_local": len(local),
            "submission": digest(proof), "hits": results}


def reproduction(rows, study):
    root = ROOT / study / "practice"
    with np.load(root / "support.npz", allow_pickle=False) as file:
        bank = dict(file)
    if (hashes(bank) != read_json(root / "support.json")["hashes"]
            or digest(plan(rows)) != read_json(root / "start.json")["queries"]):
        raise ValueError("different evidence")
    slots = bank["base"]
    pos = np.arange(len(rows))
    seen = np.zeros_like(bank["p2"], bool)
    np.put_along_axis(seen, slots, True, 1)
    p, q = bank["p2"], bank["p4"]
    metrics = {"2": p, "4": q, "8": bank["p8"], "mix": (q+p)*.5, "res": q-.5*bank["rates"],
               "delta": q-.75*p, "anti": 2*p-q}
    attrs, proof = {}, {}
    for key, val in metrics.items():
        old = np.take_along_axis(val, slots, 1)
        for depth, scope in [(5, "in"), (20, "all"), (20, "low"), (20, "rare")]:
            if scope == "in":
                target = slots[pos, np.argmax(old[:, 5:13], 1)+5]
            else:
                cand = np.where(~seen, val, -100.)
                counts = bank["counts"]
                if scope != "all":
                    cand[:, (counts < 1) | (counts > (10 if scope == "rare" else 100))] = -100.
                target = cand.argmax(1)
            for weak in (0, 1):
                start = depth-(2 if depth == 5 else 5)
                seat = start+np.argmin(old[:, start:depth], 1) if weak else np.full(len(rows), depth-1)
                orig = slots[pos, seat]
                new = slots.copy()
                if scope == "in":
                    new[pos, (new == target[:, None]).argmax(1)] = orig
                new[pos, seat] = target
                name = key+"_"+scope+str(weak)
                attrs[name] = (orig, target, val[pos, target]-val[pos, orig])
                proof[name] = new
    path = root / "probe"
    store_arrays(path / "lists.npz", proof)
    meta = {"queries": plan(rows), "forecasts": hashes(proof)}
    freeze(path / "plan.json", meta)
    truth = encoded(rows, {h: i for i, h in enumerate(rows[0].vocabulary)})
    result = {}
    for name, (old, new, gap) in attrs.items():
        gain = truth[pos, new]-truth[pos, old]
        result[name] = [[int(test.sum()), int(truth[pos, new][test].sum()), int(gain[test].sum())]
                        for test in [gap >= level for level in (-1., 0., .1, .2, .3)]]
    return {"submission": digest(meta), "tests": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", default="42", choices=["42"])
    s = p.parse_args().study
    history = histories()
    past, outside, batch, base, _ = inputs(s, "practice", history)
    report = {"prefix": reporting(past), "auxiliary": reporting(history[753]),
              "code": digest(Path(__file__).read_text(encoding="utf8")), "swaps": reproduction(batch, s)}
    print(report["prefix"], flush=True)
    report["subgroups"] = {pat: exercise(past, outside, batch, base, pat) for pat in
                           ("用于", "炎|性|癌|感染|综合征|肿瘤|用于", "、", "者|其|之|诸|亦", "舌|脉")}
    freeze(DOCS / "practice.json", report)
