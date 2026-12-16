"""Rebuild training drafts, skill proposals, and all choices offline. No evaluation labels."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from eval_case_skills import draft_input
from learn_readings import training

from tcm_evo.caseskills import consensus, reading_stream, readings
from tcm_evo.caseskills.agent import forecast
from tcm_evo.caseskills.evolve import draft_question
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, read_json


def offline(rows, client):
    return {key: forecast(client, draft_question(c)) for key, c in {r.key: r for r in rows}.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--report", type=Path, default=Path("docs/case_skills/readings"))
    p.add_argument("--target", type=Path, required=True, help="new empty directory to audit the whole trajectory")
    p.add_argument("--scope", choices=["sdpr", "unmapped"], default="sdpr")
    args = p.parse_args()
    if args.target.exists() and any(args.target.iterdir()):
        p.error("use an empty directory to avoid skipping model calls")
    transfer = args.scope == "unmapped"
    lock = read_json(args.report / f"lock_{args.scope}.json")
    past, future, outside, new, rule = training(args.exp)
    rows = new if transfer else future
    files = readings.compile_books(args.exp / "readings/train", past, outside, future+new)
    answers = Replay(args.report / "training_answers.json")
    if transfer:
        drafts = offline(new, answers)
        actual = draft_input(args.exp / "unmapped/practice/bare/predictions.json", new)
    else:
        drafts = offline(future, Replay(args.report.parent / "credit_responses.json"))
        actual = draft_input(args.exp / "forward/bare/predictions.json", [replace(c, split="forward") for c in rows])
    if drafts != actual:
        raise ValueError("training drafts have changed")
    for domain, states in lock["states"].items():
        subset = slice(len(future), None) if transfer else slice(0, len(future))
        env = reading_stream.environment(files, past, rows, drafts, rule, domain, subset)
        rebuilt = {}
        for rotation in (0, 2, 4):
            for masked in (False, True):
                folder = args.target / (f"rotation{rotation}" if rotation else "") / (domain+("_masked" if masked else ""))
                key = (f"rotation{rotation}" + ("_masked" if masked else "")
                       if rotation else ("hidden" if masked else "shown"))
                state = reading_stream.run(rows, env, rule, domain, folder, answers, masked=masked, rotation=rotation)
                rebuilt[key] = digest(state)
                if not transfer and not rotation:
                    trial = consensus.run(past, rows, env, args.target / domain, folder / "joint", answers, masked=masked)
                    rebuilt["joint_hidden" if masked else "joint"] = digest(trial)
        if rebuilt != states:
            raise ValueError(f"different offline state in {domain}")
        print("verified", domain, len(rebuilt), answers.usage_snapshot(), flush=True)


if __name__ == "__main__":
    main()
