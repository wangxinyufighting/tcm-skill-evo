"""Account for same-label reallocations within ID groups, without selecting a new prediction."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import paired_ci
from conditional_inputs import DOCS, ROOT, freeze, hashes
from hba_cases import BASE, SEEDS, cases

from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json

ARMS = ("agent", "hidden", "unconditional", "grid", "online", "pilot", "renewal", "old_online", "no_local", "second")
FIELDS = ("net", "balanced", "residual")
COUNTS = ("pairs", "added", "removed", "positive_in", "positive_out", "eligible", "mixed", "low", "high")


def movements(rows, original, revised):
    """Record only signed changes that occurred, grouping without looking at the outcomes."""
    if original.shape != revised.shape or original.shape != (len(rows), 20) or any(c.target for c in rows):
        raise ValueError("unmatched or open inputs")
    if not np.array_equal(np.sort(original), np.sort(revised)):
        raise ValueError("different lists")
    groups = defaultdict(lambda: [[], []])
    for j, row in enumerate(rows):
        before, after = set(original[j, :5]), set(revised[j, :5])
        for i in after-before:
            groups[row.cues, int(i)][0].append(j)
        for i in before-after:
            groups[row.cues, int(i)][1].append(j)
    return groups


def measure(groups, targets):
    """Match a random subset of the larger side within each (study, signature, label) stratum."""
    stats = dict.fromkeys(COUNTS, 0)
    effects = np.zeros((len(targets), 3))
    for (_, tag), (added, removed) in groups.items():
        a, b = len(added), len(removed)
        q = min(a, b)
        stats["pairs"] += q
        stats["eligible"] += 1
        stats["mixed"] += int(q > 0)
        for key, selected, n, sign in (("positive_in", added, a, 1), ("positive_out", removed, b, -1)):
            if not n:
                continue
            values = np.array([tag in targets[j] for j in selected], dtype=int)
            hits = int(values.sum())
            stats[key] += hits
            stats["added" if sign > 0 else "removed"] += n
            low, high = max(0, q-n+hits), min(q, hits)
            stats["low"] += low if sign > 0 else -high
            stats["high"] += high if sign > 0 else -low
            effects[selected, 0] += sign*values
            effects[selected, 1] += sign*values*(q/n)
    effects[:, 2] = effects[:, 0]-effects[:, 1]
    return stats, effects


def main():
    signed, results = [read_json(DOCS / (k+".json")) for k in ("submitted", "scores")]
    if digest(signed) != results["submitted"]:
        raise ValueError("different prior")
    report = {"code": digest(Path(__file__).read_text(encoding="utf8")),
              "scored": digest(results), "studies": {}, "summary": {}}
    ids, parts = [], []
    for seed in SEEDS:
        name = str(seed)
        blind = cases(BASE, seed, "test")
        receipt = signed["studies"][name]
        with np.load(ROOT / name / "test/final.npz", allow_pickle=False) as saved:
            bank = dict(saved)
        if digest(plan(blind)) != receipt["plan"] or hashes(bank) != receipt["arrays"]:
            raise ValueError("different ranks")
        groups = {k: movements(blind, bank["prior"], bank[k]) for k in ARMS}
        rows = cases(BASE, seed, "test", blind=False)
        source = results["hba"]["runs"][name]
        if digest([(r.cid, r.herbs) for r in rows]) != source["targets"] or plan(rows) != plan(blind):
            raise ValueError("different outcomes")
        ids.extend(digest(c.cues) for c in rows)
        gold = [set(map(int, r.target.split())) for r in rows]
        record, values = {}, []
        for k in ARMS:
            stats, effect = measure(groups[k], gold)
            previous = source["changes"][k]
            if not (stats["positive_in"] == previous["added"] and stats["positive_out"] == previous["removed"]
                    and stats["added"] == stats["removed"] == previous["swaps"]):
                raise ValueError("mismatched replacement counts")
            record[k] = {**stats, **dict(zip(FIELDS, effect.sum(0).tolist(), strict=True))}
            values.append(effect)
        report["studies"][name] = record
        parts.append(np.hstack(values))
    matrix = np.vstack(parts)/5
    ci = paired_ci(ids, matrix)
    report.update(n=len(ids), clusters=len(set(ids)))
    for i, key in enumerate(ARMS):
        sums = {f: sum(row[key][f] for row in report["studies"].values()) for f in (*COUNTS, *FIELDS)}
        sums["ci95"] = {field: ci[i*len(FIELDS)+idx].tolist() for idx, field in enumerate(FIELDS)}
        report["summary"][key] = sums
    freeze(DOCS / "exchanges.json", report)
    print(report["summary"]["agent"])


if __name__ == "__main__":
    main()
