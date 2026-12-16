"""Compact a dedicated training cache into hash-keyed JSON for offline replication."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.replay import compact

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    compact(args.cache, args.out)
