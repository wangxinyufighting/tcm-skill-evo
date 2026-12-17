"""Cross-source transfers. No score, gold text or diagnosis from the target enters these functions."""
from __future__ import annotations

import re
from contextlib import closing
from pathlib import Path

from ..apprentice import cases
from ..io import read_json
from . import corpus, indexed, method, readback, sitting, tutorial

ARM = ("blank", "early", "final", "rag", "revised", "indexed", "guide")
ARCHIVE = Path("../tcm-skill-evo-case-skills/runs")


def projection(source):
    records = read_json(source / "exp/inputs/valid.json")
    unique, rows, expand = {}, [], []
    for i in range(len(records)):
        cid = f"valid_{i}"
        item = records[cid]
        if set(item) != {"cues", "text"} or not item["text"] or re.search(r"某|验案|医院|姓名|电话|地址|@|\d", item["text"]):
            raise ValueError("unexpected validation material")
        row = cases.Observation(cid, "valid", item["text"])
        if row.key not in unique:
            unique[row.key] = len(unique)
        if unique[row.key] < len(expand) and rows[expand[unique[row.key]]].text != row.text:
            raise ValueError("different source text with same normalized key")
        if unique[row.key] == len(expand):
            expand.append(i)
        rows.append(row)
    return rows, [rows[i] for i in expand], [unique[r.key] for r in rows]


def lesson(root, train, replay, stop=None):
    with closing(replay(root / "learn.sqlite")) as model:
        return tutorial.learn(root, train, model, stop=stop)


def examples(archive, rows, limit=3):
    def tokens(s):
        s = re.sub(r"\W", "", s)
        return set(s) | {s[i:i+2] for i in range(len(s)-1)}

    refs = {cid: tokens(r["摘录"]) for cid, r in archive.items()}
    result = []
    for r in rows:
        if r.cid in refs:
            raise ValueError("self retrieval")
        cues = tokens(r.text)

        def distance(k, cues=cues):
            return -len(cues & refs[k])/max(1, len(cues | refs[k])), k

        ids = sorted(refs, key=distance)[:limit]
        result.append({k: archive[k] for k in ids})
    return result


def materials(root, arm, train, rows, replay):
    cases.isolate(train, rows)
    if arm == "blank":
        return [[]]*len(rows)
    if arm not in ARM:
        raise ValueError("unknown arm")
    book, archive, _ = lesson(root, train, replay, 3 if arm == "early" else None)
    if arm in ("revised", "indexed"):
        with closing(replay(root / "readback.sqlite")) as model:
            book, log = readback.study(root, train, model)
        if arm == "indexed":
            with closing(replay(root / "indexed.sqlite")) as model:
                book, _ = indexed.recover(root, train, archive, book, log, model)
    if arm == "guide":
        with closing(replay(root / "method.sqlite")) as model:
            book, _ = method.study(root, train, model)
    if arm == "rag":
        return examples(archive, rows)
    return [book]*len(rows)


def run(root, subject, arm, llm, replay, source=ARCHIVE):
    train, _ = corpus.panel("train")
    if subject == "exam":
        rows, menu = corpus.panel("exam")
    elif subject == "ptm":
        _, rows, _ = projection(source)
        menu = {}
    else:
        raise ValueError(subject)
    refs = materials(root, arm, train, rows, replay)
    return sitting.sit(root / subject / arm, rows, menu, refs, llm, arm)
