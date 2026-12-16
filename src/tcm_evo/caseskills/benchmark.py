"""Native SDPR IDs only. Preserve the authors' exact ordered symptom group and GT tie break."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..io import digest, read_json, save_json

DEFAULT_DATA = Path("runs/upstream/SDPR/data/Herb")


@dataclass(frozen=True)
class Record:
    cid: str
    split: str
    cues: tuple[str, ...]
    target: str
    vocabulary: tuple[str, ...]
    text: str = ""

    @property
    def herbs(self) -> tuple[str, ...]:
        ids = tuple(map(int, self.target.split()))
        if not ids or len(ids) != len(set(ids)) or not all(0 <= i < len(self.vocabulary) for i in ids):
            raise ValueError(f"invalid labels in {self.cid}")
        return tuple(self.vocabulary[i] for i in ids)

    @property
    def group(self) -> str:
        return " ".join(self.cues)

    @property
    def key(self) -> str:
        return digest((self.group, self.text)) if self.text else self.group


def mapping(path: Path) -> tuple[str, ...]:
    rows = [r.split() for r in path.read_text(encoding="utf8").splitlines()]
    labels = {int(i): name for name, i in rows}
    if len(set(labels.values())) != len(rows) or set(labels) != set(range(len(rows))):
        raise ValueError(f"expected bijective contiguous IDs in {path}")
    return tuple(labels[i] for i in range(len(rows)))


def load(root: Path, split: str, texts: Path | None = None) -> list[Record]:
    if split not in ("train", "valid", "test"):
        raise ValueError(split)
    symptoms = mapping(root / "sym_mapping.txt")
    herbs = mapping(root / "herb_mapping.txt")
    descriptions = read_json(texts / f"{split}.json") if texts else {}
    cases = []
    for i, line in enumerate((root / f"{split}_id.txt").read_text(encoding="utf8").splitlines()):
        inputs, target = line.strip().split("\t")
        ids = tuple(map(int, inputs.split()))
        if not ids or len(ids) != len(set(ids)) or not all(0 <= j < len(symptoms) for j in ids):
            raise ValueError(f"invalid symptoms in {split} row {i}")
        cid = f"{split}_{i}"
        cues = tuple(symptoms[j] for j in ids)
        text = ""
        if texts:
            entry = descriptions[cid]
            text = entry["text"]
            if not text.strip() or list(cues) != entry["cues"]:
                raise ValueError(f"misaligned text for {cid}")
        cases.append(Record(cid, split, cues, target, herbs, text))
    return cases


def queries(rows):
    return {c.key: c.cues for c in rows}


def metric_rows(rows, rankings, ks=(5, 10, 20), head=(), *, extended=False):
    """Report per-row and SDPR repeat=1 (choose the first max-hit reference at each K)."""
    groups = defaultdict(list)
    refs = []
    for case in rows:
        labels = case.herbs
        gold = (set(labels), labels)
        groups[case.group].append(gold)
        refs.append(gold)
    result = []
    discounts = [1/math.log2(j+2) for j in range(20)]
    if extended and max(ks) > len(discounts):
        raise ValueError("the SDPR evaluation uses at most twenty ranks")
    for case, gold in zip(rows, refs):
        pred = rankings[case.key]
        if len(set(pred)) != len(pred):
            raise ValueError("duplicate predictions")
        record = {}
        for k in ks:
            top = set(pred[:k])
            # No empty reference in SDPR. Ties include the zero-hit case.
            best = max(groups[case.group], key=lambda g: len(top & g[0]))
            for prefix, (ref, ordered) in (("row", gold), ("sdpr", best)):
                hits = len(top & ref)
                record[f"{prefix}_p{k}"] = hits / k
                record[f"{prefix}_r{k}"] = hits / len(ref)
                record[f"{prefix}_f{k}"] = 2 * hits / (k + len(ref))
                if extended:
                    dcg = math.fsum(discounts[j] for j, h in enumerate(pred[:k]) if h in ref)
                    # The authors sort the relevance vector within the top 20 for IDCG.
                    available = len(set(pred[:20]) & ref) if prefix == "sdpr" else len(ref)
                    ideal = math.fsum(discounts[:min(k, available)])
                    record[f"{prefix}_ndcg{k}"] = dcg/ideal if ideal else 0.
                    if prefix == "sdpr":
                        positions = {h: j for j, h in enumerate(pred[:k])}
                        record[f"sdpr_rmrr{k}"] = math.fsum(
                            1/(1+abs(j-positions[h])) for j, h in enumerate(ordered) if h in positions
                        ) / len(ref)
            record[f"row_tail{k}"] = len((top & gold[0]).difference(head)) / k
        result.append(record)
    return result


def average(records):
    return {key: math.fsum(row[key] for row in records) / len(records) for key in records[0]}


def publish(out, rows, rankings, *, score=True, **metadata):
    """Persist the complete frozen arm before any evaluation reference is decoded."""
    keys = queries(rows)
    if set(rankings) != set(keys):
        raise ValueError("incomplete or extra prediction keys")
    artifact = {"split": rows[0].split, "cases": digest([(r.cid, r.key) for r in rows]),
                "rankings": rankings, "metadata": metadata}
    path = Path(out) / "predictions.json"
    if path.exists() and read_json(path) != artifact:
        raise ValueError(f"conflicting frozen predictions at {path}")
    save_json(path, artifact)
    if not score:
        return None
    summary = average(metric_rows(rows, rankings))
    summary = {key: value for key, value in summary.items() if "tail" not in key}
    save_json(path.with_name("scores.json"), summary)
    print(Path(out).name, {k: round(v, 5) for k, v in summary.items()}, flush=True)
    return summary
