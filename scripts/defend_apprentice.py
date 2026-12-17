"""Critique the learned notebook on training material and freeze a narrower, separately tested edition."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import cases, concepts, consult, defense, stream
from tcm_evo.io import digest, read_json


def study(root, llm):
    batches, dev = cases.cohort()
    if len(read_json(root / "lessons/state.json")["steps"]) != len(batches):
        raise ValueError("incomplete learning phase")
    book, history, progress = stream.learn(batches, None, root / "lessons")
    tested = defense.defend(llm, book["active"], history)
    cards = tested["active"]
    folder = root / "defense"
    cases.freeze(folder / "review.json", tested)
    print({key: (key in cards, [t["errors"] for t in trace]) for key, trace in tested["logs"].items()}, flush=True)
    outputs = llm.map(lambda r: consult.consult(llm, r, list(cards.values())), dev)
    stamp = cases.seal(folder, dev, cards, {"defended": outputs})
    quiz = concepts.questions(root)
    answers = llm.map(lambda q: concepts.answer(llm, q, cards), quiz)
    cases.freeze(folder / "quiz.json", {"queries": digest(quiz), "predictions": answers})
    receipt = {"practice": digest(progress), "review": digest(tested), "dev": stamp,
               "quiz": digest(read_json(folder / "quiz.json")), "code": sources()}
    cases.freeze(folder / "submission.json", receipt)
    print(len(outputs), len(answers), digest(receipt))


def sources():
    return {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(defense.__file__))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    agent = consult.client(args.out / "learning.sqlite", args.workers)
    try:
        study(args.out, agent)
    finally:
        agent.close()
