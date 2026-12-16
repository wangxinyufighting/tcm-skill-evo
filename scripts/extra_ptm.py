"""Prepare a separate PTM vocabulary-shift check, never added to training or official scores."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from align_sdpr import ptm_index, signature

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, mapping
from tcm_evo.data.dataset import text_key
from tcm_evo.io import atomic_text, digest, read_json, save_json


def select(index, official, symptoms, herbs):
    """Supervised preparation only. One unambiguous new description per unused signature."""
    reserved = {text_key(d) for sig in official for d in index[sig]}
    order = {t: i for i, t in enumerate(symptoms)}
    labels = {h: i for i, h in enumerate(herbs)}
    counts = Counter()
    rows = []
    for (terms, gold), descriptions in index.items():
        if (terms, gold) in official:
            continue
        counts["outside"] += 1
        if not set(terms) <= order.keys():
            counts["unseen_symptom"] += 1
            continue
        known = set(gold) & labels.keys()
        if not known or len(known) == len(gold):
            counts["not_partial"] += 1
            continue
        if signature(terms, known) in official:
            counts["projected_overlap"] += 1
            continue
        if len(set(descriptions)) != 1:
            counts["ambiguous"] += 1
            continue
        if text_key(descriptions[0]) in reserved:
            counts["shared_text"] += 1
            continue
        # Symptom IDs are sorted for this subset, which has no SDPR row order.
        cues = sorted(terms, key=order.__getitem__)
        sid = " ".join(str(order[t]) for t in cues)
        hid = " ".join(map(str, sorted(labels[h] for h in known)))
        rows.append(({"text": descriptions[0], "cues": cues}, sid + "\t" + hid))
        counts["kept"] += 1
        counts["known_labels"] += len(known)
        counts["excluded_labels"] += len(gold)-len(known)
    counts["distinct_text"] = len({text_key(x["text"]) for x, _ in rows})
    return rows, dict(counts)


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def prepare(data, ptm, inputs, out):
    audit = read_json(inputs / "audit.json")
    for path in [ptm / f for f in audit["sha256"] if (ptm / f).is_file()] + [
            data / f for f in audit["sha256"] if (data / f).is_file()]:
        if sha(path) != audit["sha256"][path.name]:
            raise ValueError("changed inputs")
    official = {signature(c.cues, c.herbs) for s in ("train", "valid", "test") for c in load(data, s)}
    index = ptm_index(ptm)
    rows, counts = select(index, official, mapping(data / "sym_mapping.txt"), mapping(data / "herb_mapping.txt"))
    descriptions = {f"test_{i}": x for i, (x, _) in enumerate(rows)}
    target = out / "data/test_id.txt"
    if data.resolve() == target.parent.resolve() or inputs.resolve() == (out / "inputs").resolve():
        raise ValueError("must use separate files")
    # Only this preparation step sees outcomes before forecasting. No string from the
    # prescription or matching process is exported into the description file.
    for name in ("sym_mapping.txt", "herb_mapping.txt", "train_id.txt"):
        atomic_text(out / "data" / name, (data / name).read_text(encoding="utf8"))
    save_json(out / "inputs/train.json", read_json(inputs / "train.json"))
    save_json(out / "inputs/test.json", descriptions)
    atomic_text(target, "".join(line+"\n" for _, line in rows))
    audit = {"test": {"seen_text": [], "ambiguous": []}, "counts": counts,
             "sha256": {**audit["sha256"], "test_id.txt": sha(target)},
             "signal": digest(descriptions), "official": digest(sorted(official))}
    save_json(out / "inputs/audit.json", audit)
    print(counts, audit["signal"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--ptm", type=Path, default=Path("data/raw/PTM/data"))
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.ptm, args.texts, args.out)
