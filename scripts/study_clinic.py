"""Predict first, reveal the teaching cases, then assess transfer to independent prompts."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401
from replay_apprentice import Replay

from tcm_evo.apprentice import cases, consult
from tcm_evo.clinic import corpus, course, indexed, method, readback, tutorial

ROOT = Path("runs/clinic/v1")


def execute(args):
    root = args.out
    train, _ = corpus.panel("train")
    exam, _ = corpus.panel("exam")
    cases.isolate(train, exam)
    if args.stage == "method":
        course.lesson(root, train, Replay)
        with closing(consult.client(root / "method.sqlite", args.workers)) as agent:
            method.study(root, train, agent)
    elif args.stage == "index":
        _, archive, _ = course.lesson(root, train, Replay)
        with closing(Replay(root / "readback.sqlite")) as previous:
            book, log = readback.study(root, train, previous)
        with closing(consult.client(root / "indexed.sqlite", args.workers)) as agent:
            updated, events = indexed.recover(root, train, archive, book, log, agent)
            print("revisited", len(events), "added", len(updated)-len(book))
    elif args.stage == "readback":
        course.lesson(root, train, Replay)
        with closing(consult.client(root / "readback.sqlite", args.workers)) as agent:
            readback.study(root, train, agent)
    elif args.stage == "learn":
        with closing(consult.client(root / "learn.sqlite", args.workers)) as agent:
            tutorial.learn(root, train, agent)
    else:
        for arm in args.arms:
            file = ("" if args.stage == "exam" else "ptm_")+arm+".sqlite"
            with closing(consult.client(root / file, args.workers)) as agent:
                print(course.run(root, args.stage, arm, agent, Replay, args.source), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "learn", "readback", "index", "method", "exam", "ptm"])
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=course.ARCHIVE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--arms", nargs="+", choices=course.ARM, default=course.ARM)
    args = p.parse_args()
    if args.stage == "fetch":
        for key in corpus.SOURCES:
            corpus.source(key, fetch=True)
    else:
        execute(args)
