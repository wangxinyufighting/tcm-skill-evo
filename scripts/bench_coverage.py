"""Seal coverage interventions under the same incomplete starting policy."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
from compare_case_skills import match
from coverage_inputs import DIRECTORY, DOCS, REPORTS, TASKS, attach, freeze
from scoped_policy import ids_to_names

from tcm_evo.caseskills import coverage
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.io import digest, read_json


def programs(entry):
    def final(mode, index=-1):
        state = entry[mode]
        return state["rules"][state["decisions"][index]["selected"]]

    agent = final("shown")
    return {**coverage.PROBES, "agent": agent, "hidden": final("hidden"), "first": final("shown", 0),
            "grid": coverage.PROBES[entry["grid"]], "closed": dict(agent, cost=None),
            "agent_unconditional": dict(agent, when="all"), "agent_no_evidence": dict(agent, w=[0., 0., 0.])}


def collect(study, blind, lock):
    spec = lock["studies"][study]
    anchor = read_json(DOCS / "submitted.json")["studies"][study]
    folder = DIRECTORY / study / "test"
    missing = set(read_json(REPORTS / "matrix.json")["config"]["columns"][1:])
    data = {}
    for name in programs(spec):
        path = folder / name / "predictions.json"
        if read_json(path)["metadata"] != {"policy": digest(lock), "study": study, "arm": name}:
            raise ValueError("different forecasts")
        data[name] = match(path, blind)
    if digest(data["base"]) != anchor["rankings"]["agent"]:
        raise ValueError("changed incumbent")
    for predictions in data.values():
        for key, old in data["base"].items():
            new = predictions[key]
            shared = [h for h in old if h not in missing]
            if ([h for h in new if h not in missing] != shared[:sum(h not in missing for h in new)]
                    or len(new) != len(old) or len(new) != len(set(new))):
                raise ValueError("changed shared ordering")
    return data, {"n": len(blind), "inputs": digest(read_json(folder / "bank.json")),
                  "rankings": {k: digest(v) for k, v in data.items()}}


def main():
    lock = read_json(REPORTS / "lock.json")
    if (digest(lock) != read_json(REPORTS / "audit.json")["lock"]
            or lock["parent"] != digest(read_json(DOCS / "submitted.json"))
            or lock["matrix"] != digest(read_json(REPORTS / "matrix.json"))
            or lock["code"]["coverage.py"] != digest(Path(coverage.__file__).read_text(encoding="utf8"))):
        raise ValueError("unverified evidence")
    records = {}
    for s in TASKS:
        rows, env = attach(s, "test")
        if any(v.target for v in rows):
            raise ValueError("unsealed cases")
        for arm, program in programs(lock["studies"][s]).items():
            raw = coverage.rank(env, program)
            if (raw[env["repeat"]] != env["base"][env["repeat"]]).any():
                raise ValueError("changed repeated text")
            pred = ids_to_names(rows, raw, env["invalid"])
            publish(DIRECTORY / s / "test" / arm, rows, pred, score=False, policy=digest(lock), study=s, arm=arm)
        _, records[s] = collect(s, rows, lock)
        print(s, len(rows), len(records[s]["rankings"]), flush=True)
    freeze(REPORTS / "submitted.json", {"code": digest(Path(__file__).read_text(encoding="utf8")),
                                        "lock": digest(lock), "studies": records})


if __name__ == "__main__":
    main()
