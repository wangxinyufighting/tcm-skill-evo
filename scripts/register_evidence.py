"""Compete the old shortlist against label support from punctuation-preserving text cues."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from register_inputs import ROOT, STUDIES, freeze, hashes, histories, inputs
from reopen_auxiliary import store_arrays
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from tcm_evo.caseskills.transfer import encoded, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, directory_lock, read_json

POWERS = {2: .2, 4: .005, 8: .0001}


def support(history, aux, rows, *, batch=64):
    past = [*history, *aux]
    verify_split(past, rows)
    if not history or not rows or batch < 1 or any(r.vocabulary != rows[0].vocabulary for r in [*past, *rows]):
        raise ValueError("unmatched vocabulary or empty stream")
    if {text_key(c.text) for c in aux}.intersection(text_key(c.text) for c in [*history, *rows]):
        raise ValueError("outside evidence includes primary text")
    idx = {h: j for j, h in enumerate(rows[0].vocabulary)}
    labels = csr_matrix(encoded(past, idx))
    main = np.asarray(labels[:len(history)].sum(0)).ravel()
    prior = np.asarray(labels.sum(0)).ravel()/len(past)
    vec = TfidfVectorizer(analyzer="char", binary=True, ngram_range=(1, 4), min_df=2, dtype=np.float32)
    try:
        x = vec.fit_transform(r.text for r in past)
        z = vec.transform(r.text for r in rows)
    except ValueError as exc:
        if not any(s in str(exc) for s in ("empty vocabulary", "After pruning", "max_df corresponds")):
            raise
        x, z = (csr_matrix((len(cases), 0), dtype=np.float32) for cases in (past, rows))
    targets = labels.T.tocsr()
    result = {"counts": main, "rates": prior}
    for p in POWERS:
        result[f"p{p}"] = np.empty((len(rows), len(idx)), np.float32)
        result[f"mass{p}"] = np.empty(len(rows), np.float32)
    for start in range(0, len(rows), batch):
        sl = slice(start, start+batch)
        kernel = (z[sl] @ x.T).toarray()
        for p, m in POWERS.items():
            # Repeated squaring gives sums over pairs, quadruples and octuples of shared cues.
            np.square(kernel, out=kernel)
            mass = kernel.sum(1)
            result[f"p{p}"][sl] = ((targets @ kernel.T).T + m*prior)/(m+mass[:, None])
            result[f"mass{p}"][sl] = mass
    return result


def build(study, part, aux=None):
    folder = ROOT / study / part
    file = folder / "support.npz"
    meta = folder / "support.json"
    if aux is None:
        aux = histories()
    past, extra, rows, base, repeat = inputs(study, part, aux)
    cfg = {"source": digest(Path(__file__).read_text(encoding="utf8")), "start": digest(read_json(folder / "start.json")),
           "training": digest([(r.cid, r.herbs) for r in extra])}
    with directory_lock(folder):
        if not meta.exists():
            bank = support(past, extra, rows)
            bank.update(base=base, repeat=repeat)
            store_arrays(file, bank)
            freeze(meta, {"config": cfg, "hashes": hashes(bank)})
        else:
            with np.load(file, allow_pickle=False) as reader:
                bank = dict(reader)
            if read_json(meta) != {"config": cfg, "hashes": hashes(bank)}:
                raise ValueError("corrupt support table")
    return rows, bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("practice", "test"))
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = parser.parse_args()
    auxiliary = histories()
    for s in args.studies:
        group, b = build(s, args.part, auxiliary)
        print(s, args.part, len(group), b["p2"].shape, flush=True)
        del group, b
