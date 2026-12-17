"""Rebuild a run in a temporary directory using only matching local responses. No network fallback."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import _bootstrap  # noqa: F401
from defend_apprentice import study
from report_apprentice import report

from tcm_evo.apprentice import cases, concepts, consult, exam, stream
from tcm_evo.io import digest, read_json
from tcm_evo.llm.client import JSONResult


class Replay:
    def __init__(self, cache):
        self.db = sqlite3.connect(cache.resolve().as_uri()+"?mode=ro", uri=True)
        self.calls = 0

    def close(self):
        self.db.close()

    def map(self, fn, items):
        return list(map(fn, items))

    def chat_json(self, messages, *, temperature, task, sample_key):
        payload = {"model": consult.MODEL, "messages": messages, "temperature": temperature,
                   "max_tokens": 4096, "reasoning_effort": "none"}
        key = digest({"protocol": 1, "base_url": consult.URL, "payload": payload,
                      "sample_key": sample_key, "task": task})
        row = self.db.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
        if not row:
            raise RuntimeError(f"missing {task} response {key}")
        self.calls += 1
        return JSONResult.from_dict(json.loads(row[0]))


def replay(source, expected):
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory()))
        agents = [stack.enter_context(closing(Replay(source / (name+".sqlite"))))
                  for name in ("learning", "validation", "quiz")]
        main, first, quiz = agents
        stream.learn(cases.cohort()[0], main, root / "lessons")
        exam.examine(main, first, root)
        (root / "public").mkdir()
        shutil.copyfile(source / "public" / concepts.NAME, root / "public" / concepts.NAME)
        concepts.submit(root, quiz)
        study(root, main)
        out = root / "reports"
        for stage, names in (("freeze", ("book", "submission")), ("score", ("results", "audit"))):
            report(stage, root, out)
            for name in names:
                if read_json(out / (name+".json")) != read_json(expected / (name+".json")):
                    raise ValueError("different artifact: "+name)
        print("matched all four reports", sum(a.calls for a in agents), "cached responses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, default=cases.DOCS)
    args = p.parse_args()
    replay(args.out, args.reports)
