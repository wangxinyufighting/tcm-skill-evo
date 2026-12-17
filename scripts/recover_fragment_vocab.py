"""Audit absent auxiliary labels using only the original committed training rows."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from bridge_inputs import BASE, training
from fragment_inputs import DOCS, ROOT, freeze

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, mapping
from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.caseskills.unmapped import stream_split, unmapped
from tcm_evo.data.dataset import clean_text, text_key
from tcm_evo.io import digest, read_json

BOOK = ROOT / "vocabulary"
PTM = Path("data/raw/PTM/data")
AUX = ROOT.parent / "unmapped"


def expand(rows, vocab, source, keywords):
    """Keep the first (text group, old labels) record, exactly as in the original auxiliary corpus."""
    verify_split(rows, [])
    old = rows[0].vocabulary
    if not set(old) < set(vocab) or len(set(vocab)) != len(vocab) or any(c.vocabulary != old for c in rows):
        raise ValueError("different source vocabulary")
    lookup = {(text_key(c.text), frozenset(c.herbs)): c for c in rows}
    allowed = {g for g, _ in lookup}
    if len(lookup) != len(rows) or any(stream_split(g) != "train" for g in allowed):
        raise ValueError("not the original training partition")
    added = set(vocab)-set(old)
    known = re.compile("|".join(map(re.escape, keywords)))
    by_name = {h: i for i, h in enumerate(vocab)}
    results = {}
    conflicts = set()
    for line in source:
        if line.count("\t") != 1:
            continue
        raw, _, prescription = line.partition("\t")
        if known.search(raw):
            continue
        text = clean_text(raw)
        group = text_key(text)
        if group not in allowed:
            continue
        names = frozenset(h for h in old if h in prescription)
        record = lookup.get((group, names))
        if record is None:
            continue
        more = frozenset(h for h in added if h in prescription)
        target = " ".join(map(str, sorted(by_name[h] for h in names | more)))
        if record.cid in results:
            if results[record.cid].target != target:
                conflicts.add(record.cid)
            continue
        if record.text != text:
            raise ValueError("different canonical record")
        results[record.cid] = replace(record, vocabulary=vocab, target=target)
    if len(results) != len(rows):
        raise ValueError("incomplete recovery")
    return [results[c.cid] for c in rows], conflicts


def recover():
    old = mapping(DEFAULT_DATA / "herb_mapping.txt")
    vocab = tuple(read_json(BASE / "vocab.json"))
    if digest(vocab) != read_json(DOCS.parent / "hba/lock.json")["dataset"]["vocab"]:
        raise ValueError("different PTM vocabulary")
    blind = unmapped(AUX, old, "train", blind=True)
    common = read_json(BASE / "42/prior.json")["constant_ranking_for_all"]
    cold = list(dict.fromkeys(h for h in [*common, *vocab] if h in vocab))[:20]
    if len(cold) != 20:
        raise ValueError("invalid common prior")
    submission = {"plan": plan(blind), "vocab": digest(vocab), "constant_ranking_for_all": cold}
    freeze(BOOK / "prior.json", submission)
    audit = read_json(AUX / "audit.json")
    rows = training()
    raw = (PTM / "prescriptions.txt").read_text(encoding="utf8")
    terms = (PTM / "symptom_contains.txt").read_text(encoding="utf8").splitlines()
    if (plan(rows) != plan(blind) or hashlib.sha256(raw.encode("utf8")).hexdigest() != audit["raw_lf"]
            or digest(terms) != audit["symptoms"]):
        raise ValueError("different source")
    result, conflicts = expand(rows, vocab, raw.splitlines(), terms)
    extension = set(vocab)-set(old)
    extra = Counter(h for r in result for h in r.herbs if h in extension)
    if (plan(result) != plan(blind) or any(set(c.herbs)-extension != set(r.herbs)
                                          for c, r in zip(result, rows, strict=True))):
        raise ValueError("changed original labels")
    artifact = [[c.cid, c.target] for c in result]
    freeze(BOOK / "targets.json", artifact)
    return {"n": len(rows), "old": len(old), "full": len(vocab), "old_count": sum(len(r.herbs) for r in rows),
            "new_count": sum(extra.values()), "affected": sum(bool(set(c.herbs) & extension) for c in result),
            "ambiguous": len(conflicts), "ambiguous_ids": digest(sorted(conflicts)),
            "counts": {h: extra[h] for h in sorted(extension)}, "prior": digest(submission),
            "source": digest(audit), "targets": digest(artifact)}


if __name__ == "__main__":
    report = recover()
    print({k: v for k, v in report.items() if isinstance(v, int)})
    freeze(DOCS / "vocabulary.json", report)
