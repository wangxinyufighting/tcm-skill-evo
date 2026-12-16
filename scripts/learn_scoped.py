"""Relearn local skills on five PTM splits and the original SDPR training cases."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from credit_case_skills import controls
from eval_case_skills import draft_input
from hba_cases import SEEDS, cases, seed_cases

from tcm_evo.caseskills import local_actions as act
from tcm_evo.caseskills import local_learning as learner
from tcm_evo.caseskills import readings
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import prefix
from tcm_evo.io import digest, read_json

STUDIES = [str(s) for s in SEEDS]+["sdpr"]
DOCS = Path("docs/case_skills/scoped")
EXP = Path("runs/exp")


def cohort(exp, study, which):
    """The HBA-Net validation fold is the new endpoint. The previously examined tests are secondary."""
    practice = which == "practice"
    if study == "sdpr":
        base = load(DEFAULT_DATA, "train", exp / "inputs")
        if practice:
            past, _, rows = prefix(base, exp)
            drafts = draft_input(exp / "forward/bare/predictions.json",
                                 [replace(c, split="forward") for c in rows])
        else:
            past = base
            rows = [replace(c, target="") for c in load(DEFAULT_DATA, which, exp / "inputs")]
            source = "text_llm" if which == "valid" else "text_holdout"
            drafts = draft_input(exp / source / which / "bare/predictions.json", rows)
        draft = readings.draft_terms(rows, drafts, past[0].vocabulary)
        folder = exp / "scoped" / study / which / "evidence"
    else:
        seed = int(study)
        hba = exp / "hba"
        if practice:
            prior = read_json(hba / study / "prior.json")["constant_ranking_for_all"]
            past, rows = seed_cases(hba, seed, prior)
            folder = hba / study / "practice"
        else:
            past, rows = cases(hba, seed, "train", blind=False), cases(hba, seed, which)
            folder = (hba / study / "evaluation" if which == "test" else
                      exp / "scoped" / study / "valid" / "evidence")
        draft = None
    return past, rows, draft, folder


def prepare(exp, study, which):
    past, rows, draft, folder = cohort(exp, study, which)
    files = readings.compile_books(folder, past, [], rows)
    env = act.environment(past, rows, readings.hydrate(files, slice(None)), draft)
    return rows, env


def training(exp, root, study, client):
    rows, env = prepare(exp, study, "practice")
    for name in ("shown", "masked"):
        result = learner.run(rows, env, root / study / name, client, masked=name == "masked")
        print(study, name, digest(result), [c["key"] for c in result["adopted"]], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["controls", "learn", "replay", "prepare"])
    parser.add_argument("--exp", type=Path, default=EXP)
    parser.add_argument("--docs", type=Path, default=DOCS)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=STUDIES)
    args = parser.parse_args()
    exp = args.exp
    root = exp / "scoped"
    if args.job == "replay":
        if not args.target or (args.target.exists() and any(args.target.iterdir())):
            parser.error("please specify a fresh replay directory")
        client = Replay(args.docs / "answers.json")
        root = args.target
    elif args.job == "learn":
        client = magpie(root / "learning.sqlite", workers=1)
    else:
        for study in args.studies:
            if study == "sdpr":
                continue
            past, rows, _, folder = cohort(exp, study, "valid")
            if args.job == "controls":
                controls(past, rows, folder.parent / "controls")
            else:
                readings.compile_books(folder, past, [], rows)
        return
    try:
        for study in args.studies:
            training(exp, root, study, client)
        print(client.usage_snapshot(), flush=True)
    finally:
        if args.job == "learn":
            client.close()


if __name__ == "__main__":
    main()
