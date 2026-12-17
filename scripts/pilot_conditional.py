"""Use one practice stream to check whether strings distinguishing same-ID cases have predictive value."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from renewal_inputs import DOCS as PREVIOUS
from renewal_inputs import ROOT as OLD
from renewal_inputs import cases, freeze, hashes, store_arrays
from renewal_scale import restore

from tcm_evo.caseskills import conditional
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.caseskills.transfer import encoded, plan
from tcm_evo.io import digest

DOCS = PREVIOUS.parent / "conditional"
ROOT = OLD.parent / "conditional"


def main():
    past, _, _, _ = cases("42", "practice")
    rows, bank, proof = restore("42", "practice")
    if (bank["new"] < 0).any():
        raise ValueError("invalid start")
    evidence = conditional.contrast(past, rows, bank["new"])
    if evidence["repeat"].any():
        raise ValueError("not new")
    code = {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(conditional.__file__))}
    report = {"source": proof, "code": code, "evidence": hashes(evidence), "history": [], "n": len(rows)}
    vocab = {v: i for i, v in enumerate(rows[0].vocabulary)}
    for i, pos in enumerate(schedule(rows, 8)):
        group = [rows[j] for j in pos]
        base, score = bank["new"][pos], bank["confidence"][pos]
        ranks = {"keep": base}
        for k, v in evidence.items():
            if k in ("n", "repeat"):
                continue
            for scale in (-1., -.3, .3, 1., 3.):
                order = np.argsort(-(score+scale*v[pos]), axis=1, kind="stable")
                ranks[f"{k}_{scale}"] = np.take_along_axis(base, order, 1)
        root = ROOT / "pilot" / str(i)
        signature = {"plan": plan(group), "arrays": hashes(ranks)}
        store_arrays(root / "probes.npz", ranks)
        freeze(root / "commit.json", signature)
        y = encoded(group, vocab)
        hits = {k: int(np.take_along_axis(y, v[:, :5], 1).sum()) for k, v in ranks.items()}
        report["history"].append({"receipt": digest(signature), "hits": hits})
    freeze(DOCS / "pilot.json", report)
    counts = {k: [z["hits"][k]-z["hits"]["keep"] for z in report["history"]] for k in hits}
    print(sorted(counts.items(), key=lambda x: -sum(x[1]))[:5])


if __name__ == "__main__":
    main()
