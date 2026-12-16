"""Grow a separate DeepSeek skill on each PTM training split. No per-case LLM at evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from hba_cases import BASE, SEEDS, seed_cases

from tcm_evo.caseskills import exchange, readings
from tcm_evo.caseskills.agent import forecast, magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest


def learn(base, client, seed, prior, target=None):
    past, rows = seed_cases(base, seed, prior)
    folder = base / str(seed)
    tables = readings.compile_books(folder / "practice", past, [], rows)
    env = readings.hydrate(tables, slice(None))
    root = (target / str(seed)) if target else folder
    states = {}
    for key in ("shown", "hidden"):
        state = exchange.run(rows, env, root / key, client, masked=key == "hidden")
        states[key] = digest(state)
    print(seed, states, flush=True)
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, default=BASE)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if bool(args.replay) != bool(args.target) or (args.target and args.target.exists() and any(args.target.iterdir())):
        parser.error("offline checks require replay and an empty target, online learning needs neither")
    client = Replay(args.replay) if args.replay else magpie(args.exp / "training.sqlite", workers=1)
    try:
        prior = forecast(client, exchange.COLD)
        for seed in SEEDS:
            learn(args.exp, client, seed, prior, args.target)
        print(client.usage_snapshot(), flush=True)
    finally:
        if not args.replay:
            client.close()


if __name__ == "__main__":
    main()
