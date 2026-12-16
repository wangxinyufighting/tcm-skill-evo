"""Audit recorded trajectories and effect reversals after admission."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from audit_compositions import aggregate, progression
from bench_moments import OUT, REPORT, STUDIES, policy, rules
from check_motifs import install_record
from hba_cases import freeze

from tcm_evo.io import digest, read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=REPORT)
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()
    lock = read_json(a.docs / "lock.json")
    if policy(a.replay) != lock:
        raise ValueError("changed training")
    report = {"lock": digest(lock), "studies": {}, "averages": {}}
    for study in STUDIES:
        data = {}
        for mode in rules.MODES:
            file = a.replay / study / mode / "state.json"
            state = read_json(file)
            for i, h in enumerate(state["history"]):
                payload = read_json(file.parent / "rollouts" / f"{i:02d}.json")
                if digest(payload) != h["submission"]:
                    raise ValueError("modified ranking")
                if "feedback" in h:
                    packet = read_json(file.parent / "feedback" / f"{i:02d}.json")
                    if digest(packet) != h["feedback"]:
                        raise ValueError("changed feedback")
            data[mode] = progression(state)
            if a.restore:
                install_record(file, OUT / study / mode / "state.json")
        report["studies"][study] = data
    for mode in rules.MODES:
        report["averages"][mode] = aggregate([x[mode] for x in report["studies"].values()])
    freeze(a.docs / "audit.json", report)
    print("verified", digest(lock), flush=True)


if __name__ == "__main__":
    main()
