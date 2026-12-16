"""Prepare HBA-Net's group-aware PTM partitions with row-aligned text and sealed labels."""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import _bootstrap  # noqa: F401
from align_sdpr import read
from credit_case_skills import controls

from tcm_evo.caseskills.benchmark import Record
from tcm_evo.caseskills.evolve import stream_order, windows
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import clean_text
from tcm_evo.io import digest, read_json, save_json

SEEDS = (42, 3407, 1234, 2024, 777)
BASE = Path("runs/exp/hba")
ROOT = Path("runs/upstream/HBA_Net")
SOURCE = "ea41febe2b629f0ac20f146a8a42bdc30e600a217f6459303a7ae480e3d661bd"
DATA = "6c447b7f23cbfd49a7548b4a74c72ca156a6833b882ecb0f5aed820637cfcb6d"


def pinned(file, expected):
    raw = file.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected HBA-Net source {file}")
    return raw


def align_names(dataset, ids, names, field):
    """The released strings are a permutation/relabeling of PTM IDs, not their raw names."""
    links = {}
    for row, ref in zip(dataset, ids, strict=True):
        if not ref or len(ref) != len(set(ref)):
            raise ValueError("empty or repeated label")
        for i, label in zip(ref, row[field], strict=True):
            if not 0 <= i < len(names) or links.setdefault(i, label) != label:
                raise ValueError("inconsistent relabeling")
    if len(set(links.values())) != len(names) or len(set(names)) != len(names):
        raise ValueError("non-bijective vocabulary")
    return {"ids": len(links), "same": sum(links[i] == h for i, h in enumerate(names)),
            "previous_nonzero": sum(links[i] == names[i-1] for i in range(1, len(names))),
            "mapping": digest([links[i] for i in range(len(names))])}


def prepare(ptm, root, out):
    src = pinned(root / "src/split_utils.py", SOURCE)
    namespace = {}
    exec(compile(src, "pinned_split_utils.py", "exec"), namespace)  # noqa: S102 — verified upstream source
    file = root / "data/ptm/ptm_data.json"
    pinned(file, DATA)
    records = read_json(file)
    syms, herbs = (read(ptm / (key+"_contains.txt")) for key in ("symptom", "herbs"))
    s, h = ([[int(i) for i in row.split()] for row in read(ptm / ("pre_"+k+".txt"))]
            for k in ("symptoms", "herbs"))
    meta = {"n": len(records), "source": SOURCE, "data": DATA, "seeds": {},
            "symptom": align_names(records, s, syms, "symptom"), "herb": align_names(records, h, herbs, "herb")}
    ss, hh = (re.compile("|".join(map(re.escape, vocab))) for vocab in (syms, herbs))
    rows = (line.split("\t") for line in read(ptm / "prescriptions.txt"))
    pairs = (r for r in rows if len(r) == 2 and ss.search(r[0]) and hh.search(r[1]))
    inputs = []
    for i, ((text, rx), a, b) in enumerate(zip(pairs, s, h, strict=True)):
        if a != [j for j, word in enumerate(syms) if word in text] or b != [
                j for j, word in enumerate(herbs) if word in rx]:
            raise ValueError("PTM row mismatch")
        desc = clean_text(text) or text.strip()
        if not desc:
            raise ValueError("empty indication")
        inputs.append([f"ptm_{i}", [syms[j] for j in a], desc])
    meta.update(inputs=digest(inputs), vocab=digest(herbs))
    save_json(out / "vocab.json", herbs)
    save_json(out / "inputs.json", inputs)
    for seed in SEEDS:
        parts = namespace["group_split"](records, seed)
        indices_flat = sorted(i for part in parts for i in part)
        if namespace["straddle_check"](records, parts) or indices_flat != list(range(len(inputs))):
            raise ValueError("invalid split")
        audit = {}
        for name, indices in zip(("train", "valid", "test"), parts, strict=True):
            labels = [" ".join(map(str, h[i])) for i in indices]
            path = out / str(seed)
            save_json(path / f"{name}_ids.json", indices)
            save_json(path / f"{name}_labels.json", labels)
            audit[name] = {"n": len(indices), "ids": digest(indices), "labels": digest(labels)}
        meta["seeds"][str(seed)] = audit
    save_json(out / "dataset.json", meta)
    print(meta["n"], meta["symptom"], meta["herb"], flush=True)


def cases(base, seed, split, *, blind=True):
    info = read_json(base / "dataset.json")
    audit = info["seeds"][str(seed)][split]
    inputs = read_json(base / "inputs.json")
    vocab = tuple(read_json(base / "vocab.json"))
    path = base / str(seed)
    ids = read_json(path / f"{split}_ids.json")
    if digest(ids) != audit["ids"] or digest(inputs) != info["inputs"] or digest(vocab) != info["vocab"]:
        raise ValueError("changed HBA-Net input")
    labels = [""]*len(ids)
    if not blind:
        labels = read_json(path / f"{split}_labels.json")
        if digest(labels) != audit["labels"]:
            raise ValueError("changed HBA-Net references")
    return [Record(inputs[i][0], split, tuple(inputs[i][1]), y, vocab, inputs[i][2])
            for i, y in zip(ids, labels, strict=True)]


def partition(train):
    # The practice and evidence sets cannot share normalized indications.
    practice, prefix = windows(stream_order(train, 731), 4096, len(train))
    return prefix, practice


def freeze(path, data):
    if path.exists() and read_json(path) != data:
        raise ValueError(f"conflicting submission {path}")
    save_json(path, data)


def seed_cases(base, seed, initial):
    """One common prior guess, explicitly without input-specific information."""
    path = base / str(seed)
    past, _ = partition(cases(base, seed, "train"))
    if not initial or len(initial) != len(set(initial)) or len(initial) > 20:
        raise ValueError("invalid initial prior")
    cold = {"plan": plan(past), "constant_ranking_for_all": initial}
    freeze(path / "prior.json", cold)
    labeled, practice = partition(cases(base, seed, "train", blind=False))
    if plan(labeled) != cold["plan"]:
        raise ValueError("inconsistent first forecasts")
    freeze(path / "evidence.json", {"commit": digest(cold), "n": len(labeled),
                                    "reveal": digest([(c.cid, c.herbs) for c in labeled])})
    return labeled, practice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["prepare", "controls"])
    parser.add_argument("--ptm", type=Path, default=Path("data/raw/PTM/data"))
    parser.add_argument("--exp", type=Path, default=BASE)
    args = parser.parse_args()
    if args.job == "prepare":
        prepare(args.ptm, ROOT, args.exp)
    else:
        for seed in SEEDS:
            path = args.exp / str(seed) / "controls"
            controls(cases(args.exp, seed, "train", blind=False), cases(args.exp, seed, "test"), path)
            print(seed, "controls frozen", flush=True)


if __name__ == "__main__":
    main()
