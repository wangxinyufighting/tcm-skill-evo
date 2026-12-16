"""Evolve executable skills from the aligned training stream only."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.caseskills.evolve import run
from tcm_evo.caseskills.replay import Replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--drafts", type=int, default=32)
    p.add_argument("--stop", type=int)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--revised", action="store_true")
    variant.add_argument("--gated", action="store_true")
    variant.add_argument("--center", action="store_true")
    variant.add_argument("--errors", action="store_true")
    variant.add_argument("--repair", action="store_true")
    variant.add_argument("--transfer", action="store_true")
    variant.add_argument("--practice", action="store_true")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--cache", type=Path)
    source.add_argument("--replay", type=Path, help="prompt-keyed generated responses, strictly offline")
    args = p.parse_args()
    rows = load(args.data, "train", args.texts)
    llm = Replay(args.replay) if args.replay else magpie(args.cache or args.out / "cache.sqlite", args.workers)
    try:
        run(rows, args.out, llm, seed=args.seed, size=args.size, drafts=args.drafts,
            stop=args.stop, revised=args.revised, gated=args.gated, center=args.center, errors=args.errors,
            repair=args.repair, transfer=args.transfer, practice=args.practice)
        print(llm.usage_snapshot())
    finally:
        llm.close()


if __name__ == "__main__":
    main()
