"""Post hoc exposure audit: identical indications can have different reference sets."""
from __future__ import annotations

from collections import defaultdict

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from composition_cases import PRIMARY, fresh, source
from eval_motifs import labels
from hba_cases import freeze
from moment_cases import OUT, REPORT, STUDIES

from tcm_evo.caseskills.transfer import plan, verify_split
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

ARMS = ("agent", "base", "grid", "all_mid", "hidden")


def history(past, blind):
    verify_split(past, blind)
    index = defaultdict(set)
    for c in past:
        index[text_key(c.text)].add(frozenset(c.herbs))
    return [index.get(text_key(c.text), set()) for c in blind]


def rows_by_status(study, receipt, recorded):
    past, blind, _, _ = source(study, "test")
    bank = history(past, blind)
    folder = OUT / study / "test"
    partition = read_json(folder / "partition.json")
    if digest(partition) != receipt["partition"] or partition["plan"] != digest(plan(blind)):
        raise ValueError("changed condition")
    ranks = {}
    for k in ARMS:
        ranks[k] = match(folder / k / "predictions.json", blind)
        if digest(ranks[k]) != receipt["rankings"][k]:
            raise ValueError("unverified rankings")
    rows = fresh("test", blind=False) if study == PRIMARY else labels(study)
    if plan(rows) != plan(blind) or digest([(c.cid, c.herbs) for c in rows]) != recorded["targets"]:
        raise ValueError("outcome mismatch")
    result = defaultdict(list)
    for i, c in enumerate(rows):
        status = "new"
        y = frozenset(c.herbs)
        if bank[i]:
            status = "same_set" if y in bank[i] else "other_set"
        band, = [k for k, mask in partition["bands"].items() if mask[i]]
        hits = [len(y.intersection(ranks[k][c.key][:5])) for k in ARMS]
        for key in ("all", band):
            result[(key, status)].append(hits)
    return result


def summarize(parts):
    audit = defaultdict(dict)
    for key in ("all", "weak", "mid", "rich"):
        for status in ("new", "same_set", "other_set"):
            matrix = [v for part in parts for v in part.get((key, status), [])]
            if not matrix:
                continue
            values = dict(zip(ARMS, np.sum(matrix, axis=0).tolist(), strict=True))
            audit[key][status] = {"n": len(matrix), "hits": values,
                                  "net_over_base": {k: v-values["base"] for k, v in values.items()}}
    return dict(audit)


def main():
    signed, scored = [read_json(REPORT / f"{k}.json") for k in ("submitted", "scores")]
    if digest(signed) != scored["submitted"]:
        raise ValueError("different study")
    output = {"scores": digest(scored)}
    pooled = []
    for study in STUDIES:
        record = scored["hba"]["runs"][study] if study.isdigit() else scored[study]
        part = rows_by_status(study, signed["studies"][study], record)
        summary = summarize([part])
        for key in ("weak", "mid", "rich"):
            if sum(v["net_over_base"]["agent"] for v in summary[key].values()) != (
                    record["bands"][key]["net5_over_base"]["agent"]):
                raise ValueError("inconsistent per-band audit")
        if study.isdigit():
            pooled.append(part)
        else:
            output[study] = summary
        print(study, "verified", flush=True)
    output["hba"] = summarize(pooled)
    freeze(REPORT / "exposure.json", output)


if __name__ == "__main__":
    main()
