"""One-off supervised record linkage for SDPR. Export input text only, never an inference-time join."""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.data.dataset import clean_text, text_key
from tcm_evo.io import save_json


def read(path):
    return path.read_text(encoding="utf-8").splitlines()


def ids(line, vocab):
    return tuple(sorted(vocab[int(i)] for i in line.split()))


def signature(cues, herbs):
    return tuple(sorted(cues)), tuple(sorted(herbs))


def ptm_index(ptm):
    """Verify PTM substring tokenization against both preprocessed ID lists in raw order."""
    syms, herbs = (read(ptm / f) for f in ("symptom_contains.txt", "herbs_contains.txt"))
    symptoms = re.compile("|".join(re.escape(s) for s in syms if s))
    ingredients = re.compile("|".join(re.escape(h) for h in herbs if h))
    rows = (r.split("\t") for r in read(ptm / "prescriptions.txt"))
    kept = (r for r in rows if len(r) == 2 and symptoms.search(r[0]) and ingredients.search(r[1]))
    index = defaultdict(list)
    for (desc, rx), s, h in zip(kept, read(ptm / "pre_symptoms.txt"), read(ptm / "pre_herbs.txt"), strict=True):
        key = ids(s, syms), ids(h, herbs)
        if key != signature([v for v in syms if v and v in desc], [v for v in herbs if v and v in rx]):
            raise ValueError("unexpected PTM preprocessing or row order")
        index[key].append(clean_text(desc) or desc.strip())
    return index


def align(index, data, out):
    seen, train_texts, audit = set(), set(), {}
    for split in ("train", "valid", "test"):
        inputs, ambiguous, repeated, multiple = {}, [], [], 0
        for c in load(data, split):
            key = signature(c.cues, c.herbs)
            if key in seen:
                raise ValueError("duplicate symptom/prescription signature across or within splits")
            seen.add(key)
            matches = index.get(key)
            if not matches:
                raise ValueError(f"no PTM match for {c.cid}")
            text = matches[0]
            inputs[c.cid] = {"text": text, "cues": c.cues}
            multiple += len(matches) > 1
            if len(set(matches)) > 1:
                ambiguous.append(c.cid)
            if split == "train":
                train_texts.add(text_key(text))
            elif text_key(text) in train_texts:
                repeated.append(c.cid)
        audit[split] = {"rows": len(inputs), "multi_match": multiple, "ambiguous": ambiguous,
                        "seen_text": repeated, "unique_text": len({text_key(i["text"]) for i in inputs.values()})}
        save_json(out / f"{split}.json", inputs)
        print(split, {k: len(v) if isinstance(v, list) else v for k, v in audit[split].items()}, flush=True)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptm", type=Path, default=Path("data/raw/PTM/data"))
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    audit = align(ptm_index(args.ptm), args.data, args.out)
    paths = [args.ptm / f for f in ("prescriptions.txt", "pre_symptoms.txt", "pre_herbs.txt",
                                      "symptom_contains.txt", "herbs_contains.txt")]
    paths += [args.data / f for f in ("sym_mapping.txt", "herb_mapping.txt",
                                       "train_id.txt", "valid_id.txt", "test_id.txt")]
    audit["sha256"] = {f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in paths}
    save_json(args.out / "audit.json", audit)


if __name__ == "__main__":
    main()
