"""Check for frequency displacement in the native PTM training stream, without opening a test set."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from outpatient_baselines import mlp
from renewal_inputs import DOCS as PREVIOUS
from renewal_inputs import ROOT as OLD
from renewal_inputs import cases, freeze, hashes, store_arrays
from renewal_scale import restore
from sklearn.feature_extraction.text import TfidfVectorizer

from tcm_evo.caseskills.reading_stream import array_hash, schedule
from tcm_evo.caseskills.transfer import encoded, plan, verify_split
from tcm_evo.io import digest, directory_lock, read_json

ROOT = OLD.parent / "middle"
DOCS = PREVIOUS.parent / "middle"
SEEDS = ("42", "3407", "1234", "2024", "777")


def fit(past, y, query):
    verify_split(past, query)
    if any(c.target for c in query):
        raise ValueError("unblinded")
    vec = TfidfVectorizer(binary=True, analyzer="char", ngram_range=(1, 3), dtype=np.float32, min_df=5)
    x = vec.fit_transform(c.text for c in past)
    q = vec.transform(c.text for c in query)
    return mlp(x, y, q)


def bands(y):
    k = np.argsort(-y.sum(0), kind="stable").argsort()
    return {"first20": k < 20, "next80": (k >= 20) & (k < 100), "rest": k >= 100}


def counts(positions, truth, group):
    inside = group[positions]
    valid = inside & np.take_along_axis(truth, positions, axis=1)
    return {"hits": int(valid.sum()), "slots": int(inside.sum())}


def native(seed, past, rows, bank, proof):
    verify_split(past, rows)
    if any(r.split != "train" for r in rows) or (bank["new"] < 0).any():
        raise ValueError("need complete training orders")
    blind = [replace(c, target="") for c in rows]
    ids = {h: j for j, h in enumerate(past[0].vocabulary)}
    if any(c.vocabulary != past[0].vocabulary for c in rows):
        raise ValueError("different vocabulary")
    y = encoded(past, ids).astype(bool)
    script = Path(__file__)
    info = {"inputs": digest(plan(blind)), "past": digest(plan(past)), "known": array_hash(y),
            "parent": proof, "code": {f.name: digest(f.read_text(encoding="utf8"))
                                     for f in (script, script.with_name("outpatient_baselines.py"))}}
    folder = ROOT / seed / "practice"
    with directory_lock(folder):
        rankings, meta = folder / "models.npz", folder / "receipt.json"
        if not meta.exists():
            model = fit(past, y, blind)
            store_arrays(rankings, {"incumbent": bank["new"], "early": bank["old"], **model})
            freeze(meta, {**info, "hashes": hashes({"incumbent": bank["new"], "early": bank["old"], **model})})
        with np.load(rankings, allow_pickle=False) as f:
            outputs = dict(f)
        signature = read_json(meta)
        if signature != {**info, "hashes": hashes(outputs)} or not np.array_equal(outputs["incumbent"], bank["new"]):
            raise ValueError("uncommitted output")
        if any(v.shape != (len(rows), 20) or v.min() < 0 or v.max() >= len(ids)
               or (np.diff(np.sort(v), axis=1) == 0).any() for v in outputs.values()):
            raise ValueError("invalid rankings")
        truth = encoded(rows, ids).astype(bool)
        masks = bands(y)
        report = {"past": len(past), "n": len(rows), "vocab": len(ids), "receipt": digest(signature),
                  "feedback": array_hash(truth), "groups": {}}
        batches = schedule(rows, 8)
        for label, mask in masks.items():
            totals = {"references": int(truth[:, mask].sum())}
            for name, rankings in outputs.items():
                totals[name] = {str(k): counts(rankings[:, :k], truth, mask) for k in (5, 20)}
                totals[name]["windows"] = [counts(rankings[w, :5], truth[w], mask)["hits"] for w in batches]
            report["groups"][label] = totals
        freeze(DOCS / (seed+".json"), report)
        return report


def run(seed):
    past, _, _, _ = cases(seed, "practice")
    rows, bank, proof = restore(seed, "practice")
    out = native(seed, past, rows, bank, proof)
    print(seed, out["past"], out["n"], {k: [v[name]["5"]["hits"] for name in
          ("incumbent", "early", "mlp8", "mlp16")] for k, v in out["groups"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, default=SEEDS)
    for seed in parser.parse_args().seeds:
        run(seed)
