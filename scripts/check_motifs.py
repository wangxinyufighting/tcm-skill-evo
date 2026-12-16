"""Audit offline training against the published trajectories without test predictions or live access."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from bench_motifs import ALL, DOCS, ROOT, control, decision

from tcm_evo.io import atomic_text, read_json


def install_record(src, path):
    if path.exists():
        if read_json(path) != read_json(src):
            raise ValueError(f"conflicting record at {path}")
    else:
        atomic_text(path, src.read_text(encoding="utf8"))


def audit(replay, docs, studies, restore=False):
    lock = read_json(docs / "lock.json")
    for study in studies:
        folder = replay / study
        expected = lock["studies"][study]
        actual = decision(folder)
        if actual != {k: expected[k] for k in actual}:
            raise ValueError(f"changed training outcome for {study}")
        if restore:
            # The matched feedback study also checks the initial, unmodified prompt.
            if control(study, actual) != expected["fixed"]:
                raise ValueError("different stationary comparison")
            for branch in ("shown", "hidden"):
                path = ROOT / study / branch / "state.json"
                src = folder / branch / "state.json"
                install_record(src, path)
            packet = "shown/feedback/00.json"
            install_record(folder / packet, ROOT / study / packet)
        print("verified", study, expected["states"][0], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--docs", type=Path, default=DOCS)
    p.add_argument("--studies", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--restore", action="store_true",
                   help="also reproduce fixed comparisons and install verified inference states in empty folders")
    a = p.parse_args()
    audit(a.replay, a.docs, a.studies, a.restore)


if __name__ == "__main__":
    main()
