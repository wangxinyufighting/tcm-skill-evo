"""Study how a frozen agent learns to read different text cues from prequential case feedback."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from eval_case_skills import draft_input

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.caseskills.consensus import run as run_consensus
from tcm_evo.caseskills.reading_stream import environment, run
from tcm_evo.caseskills.readings import compile_books
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import initialize, outside_partition, plan, prefix
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import digest, read_json


def training(exp, *, setup=False):
    base = exp / "unmapped"
    past, inherited, future = prefix(load(DEFAULT_DATA, "train", exp / "inputs"), exp)
    raw = unmapped(base, past[0].vocabulary, "train")
    if setup:
        print(initialize(past, raw, inherited, base))
    warm = read_json(base / "raw_plan.json")
    state = read_json(base / "raw_state.json")
    if (state["rollout"] != digest(warm) or warm["plan"] != plan(raw) or warm["rank"] != inherited
            or warm["prefix"] != digest([(c.cid, c.key, c.herbs) for c in past])
            or warm["vocabulary"] != digest(past[0].vocabulary) or len(warm["predictions"]) != len(raw)):
        raise ValueError("invalid auxiliary rollout")
    outside, new = outside_partition(raw)
    return past, future, outside, new, inherited


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["warm", "prepare", "learn", "joint"])
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--domain", choices=["original", "extended", "unmapped"], default="original")
    p.add_argument("--masked", action="store_true")
    p.add_argument("--replay", type=Path)
    p.add_argument("--stop", type=int)
    p.add_argument("--rotation", type=int, choices=[0, 2, 4], default=0)
    args = p.parse_args()
    past, future, outside, new, inherited = training(args.exp, setup=args.job == "warm")
    if args.job == "warm":
        return
    folder = args.exp / "readings"
    domain = args.domain
    original_only = args.job in ("learn", "joint") and domain == "original"
    files = compile_books(folder / "train", past, [] if original_only else outside, future + new)
    if args.job == "prepare":
        return
    if args.job == "joint" and domain == "unmapped":
        p.error("no symptom groups are available")
    if domain == "unmapped":
        rows, subset = new, slice(len(future), None)
        drafts = draft_input(args.exp / "unmapped/practice/bare/predictions.json", new)
    else:
        rows, subset = future, slice(0, len(future))
        drafts = draft_input(args.exp / "forward/bare/predictions.json",
                             [replace(c, split="forward") for c in future])
    env = environment(files, past, rows, drafts, inherited, domain, subset)
    study = folder / f"rotation{args.rotation}" if args.rotation else folder
    target = study / (domain + ("_masked" if args.masked else ""))
    client = Replay(args.replay) if args.replay else magpie(folder / "learner.sqlite", 1)
    try:
        if args.job == "joint":
            # Isolate the group skill. Both arms build on the same unmasked reading trajectories.
            state = run_consensus(past, rows, env, study / domain, target / "joint", client,
                                  masked=args.masked, stop=args.stop)
        else:
            state = run(rows, env, inherited, domain, target, client, masked=args.masked, stop=args.stop,
                        rotation=args.rotation)
        print("selection", state["active"], state["cards"].get(state["active"]), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
