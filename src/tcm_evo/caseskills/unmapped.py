"""A raw PTM stream outside the symptom vocabulary, isolated by normalized indication."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

from ..data.dataset import clean_text, text_key
from ..io import atomic_text, digest, read_json, save_json
from .benchmark import Record, mapping


class Unmapped(Record):
    """No keyword is injected into the prompt. Group uncertainty by normalized description."""
    @cached_property
    def group(self):
        return text_key(self.text)


def stream_split(group):
    return "test" if int(group[:8], 16) % 10 == 0 else "train"


def prepare(ptm: Path, data: Path, out: Path):
    vocab = mapping(data / "herb_mapping.txt")
    words = (ptm / "symptom_contains.txt").read_text(encoding="utf8").splitlines()
    if not words or "" in words:
        raise ValueError("invalid symptom list")
    known = re.compile("|".join(map(re.escape, words)))
    raw = (ptm / "prescriptions.txt").read_text(encoding="utf8")
    pairs = [line.split("\t") for line in raw.splitlines() if line.count("\t") == 1]
    # Deny every indication with a PTM keyword, including eligible rows not used by SDPR.
    excluded = {text_key(t) for t, _ in pairs if known.search(t)}
    groups, seen, counts = set(), set(), Counter()
    partitions = {"train": [], "test": []}
    for desc, rx in pairs:
        if known.search(desc):
            counts["recognized"] += 1
            continue
        text = clean_text(desc)
        group = text_key(text)
        if not text or group == text_key(""):
            counts["empty_text"] += 1
            continue
        if group in excluded:
            counts["overlap"] += 1
            continue
        labels = tuple(i for i, h in enumerate(vocab) if h in rx)
        if not labels:
            counts["unscorable"] += 1
            continue
        if (group, labels) in seen:
            counts["duplicate"] += 1
            continue
        seen.add((group, labels))
        groups.add(group)
        partitions[stream_split(group)].append([text, " ".join(map(str, labels))])
    audit = {"well_formed": len(pairs), "excluded": dict(counts), "groups": len(groups),
             "vocabulary": digest(vocab), "symptoms": digest(words),
             "raw_lf": hashlib.sha256(raw.encode("utf8")).hexdigest()}
    for split, rows in partitions.items():
        audit[split] = {"n": len(rows), "groups": len({text_key(t) for t, _ in rows}),
                        "inputs": digest([t for t, _ in rows]), "sha256": digest(rows)}
        save_json(out / f"{split}_text.json", [t for t, _ in rows])
        atomic_text(out / f"{split}_labels.txt", "".join(labels + "\n" for _, labels in rows))
    save_json(out / "audit.json", audit)
    return audit


def unmapped(out, vocab, split, *, blind=False):
    if split not in {"train", "test"}:
        raise ValueError("unknown split")
    audit = read_json(out / "audit.json")
    texts = read_json(out / f"{split}_text.json")
    if digest(vocab) != audit["vocabulary"] or digest(texts) != audit[split]["inputs"]:
        raise ValueError("changed vocabulary or inputs")
    if blind:
        labels = [""] * len(texts)
    else:
        labels = (out / f"{split}_labels.txt").read_text(encoding="utf8").splitlines()
        if digest(list(zip(texts, labels, strict=True))) != audit[split]["sha256"]:
            raise ValueError("changed targets")
    rows = [Unmapped(f"raw_{split}_{i}", split, (), labels[i], vocab, t) for i, t in enumerate(texts)]
    if any(stream_split(c.group) != split for c in rows):
        raise ValueError("wrong normalized indication group")
    return rows
