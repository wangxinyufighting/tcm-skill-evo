"""Seal all agent and policy forecasts before waiting for the slower supervised controls."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from bench_bridge import DOCS, ROOT, expected, parent_ranks
from hba_cases import freeze

from tcm_evo.io import digest, read_json


def seal():
    key = digest(read_json(DOCS / "lock.json"))
    if read_json(DOCS / "audit.json")["lock"] != key:
        raise ValueError("training replay mismatch")
    hashes = {}
    for study in read_json(DOCS / "lock.json")["studies"]:
        hashes[study] = {}
        plan_hash = None
        for name in expected(study):
            data = read_json(ROOT / study / "test" / name / "predictions.json")
            if (data["metadata"] != {"policy": key, "study": study, "arm": name}
                    or data["split"] != "test" or not data["rankings"]):
                raise ValueError("forecast metadata mismatch")
            if plan_hash is None:
                plan_hash = digest(data["cases"])
            if digest(data["cases"]) != plan_hash:
                raise ValueError("different test order")
            hashes[study][name] = digest(data["rankings"])
        if hashes[study]["keep"] != parent_ranks(study)["agent"]:
            raise ValueError("changed starting point")
    freeze(DOCS / "forecasts.json", {"lock": key, "rankings": hashes})
    print("sealed", sum(len(s) for s in hashes.values()), digest(hashes))


if __name__ == "__main__":
    seal()
