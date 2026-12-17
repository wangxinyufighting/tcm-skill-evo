"""Freeze a separate symptom-concept transfer check on the public TCMEval-SDT training file."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import concepts, consult

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    concepts.data(args.out, download=True)
    llm = consult.client(args.out / "quiz.sqlite", args.workers)
    try:
        concepts.submit(args.out, llm)
    finally:
        llm.close()
