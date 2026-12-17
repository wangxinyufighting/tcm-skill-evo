"""Rebuild clinical curricula and submissions from read-only local response caches in a clean directory."""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import _bootstrap  # noqa: F401
from audit_clinic import audit
from replay_apprentice import Replay
from report_clinic import ARMS, REPORTS, freeze, score
from study_clinic import ROOT

from tcm_evo.clinic import corpus, course, indexed, method, readback
from tcm_evo.io import read_json


def rebuild(source, target, archive, subjects):
    # Take consistent snapshots, including any local SQLite WAL pages.
    caches = {"learn", "readback", "indexed", "method"}
    for subject in subjects:
        caches.update(("" if subject == "exam" else "ptm_")+arm for arm in ARMS[subject])
    for name in sorted(caches):
        p = source / (name+".sqlite")
        with closing(sqlite3.connect(p.resolve().as_uri()+"?mode=ro", uri=True)) as old, closing(
                sqlite3.connect(target / p.name)) as copy:
            old.backup(copy)
    train, _ = corpus.panel("train")
    _, facts, _ = course.lesson(target, train, Replay)
    with closing(Replay(target / "readback.sqlite")) as model:
        book, log = readback.study(target, train, model)
    with closing(Replay(target / "indexed.sqlite")) as model:
        indexed.recover(target, train, facts, book, log, model)
    with closing(Replay(target / "method.sqlite")) as model:
        method.study(target, train, model)
    count = 0
    for subject in subjects:
        for arm in ARMS[subject]:
            name = ("" if subject == "exam" else "ptm_")+arm
            with closing(Replay(target / (name+".sqlite"))) as model:
                course.run(target, subject, arm, model, Replay, archive)
                count += model.calls
    for folder in ("rounds", "readback", "citations", "method", *subjects):
        for p in (target / folder).rglob("*.json"):
            if read_json(p) != read_json(source / p.relative_to(target)):
                raise ValueError("different file "+str(p.relative_to(target)))
    print("Matched", count, "assessment replies and all intermediate learning records.")


def replay(source, archive, subjects, reports):
    with TemporaryDirectory(prefix="clinic-") as name:
        target = Path(name)
        rebuild(source, target, archive, subjects)
        out = target / "reports"
        for subject in subjects:
            freeze(target, archive, subject, out)
            score(target, archive, subject, out)
            audit(subject, target, archive, out)
        for p in out.rglob("*"):
            if p.is_file() and p.read_text(encoding="utf8") != (reports/p.relative_to(out)).read_text(encoding="utf8"):
                raise ValueError("different report "+str(p.relative_to(out)))
        print("Matched every published summary for", *subjects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=course.ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--subject", choices=["exam", "ptm", "all"], default="all")
    args = parser.parse_args()
    replay(args.out, args.source, list(ARMS) if args.subject == "all" else [args.subject], args.reports)
