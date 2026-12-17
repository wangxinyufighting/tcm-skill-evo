"""Seal blind outputs for all conditions before scoring any of them."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import consult, exam

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    agent = consult.client(args.out / "learning.sqlite", args.workers)
    first = consult.client(args.out / "validation.sqlite", args.workers)
    try:
        receipt = exam.examine(agent, first, args.out)
        print(receipt["receipt"])
    finally:
        agent.close()
        first.close()
