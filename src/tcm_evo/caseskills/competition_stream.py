"""Prequential competition skills. Recover the co-exposure memory only from sealed earlier windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json
from . import competition as c
from . import encounters
from .agent import checkpoint, request
from .differential_stream import submit
from .local_learning import partial
from .reading_stream import array_hash, schedule
from .renewal import judge, validate
from .transfer import plan, verify_split


def run(rows, bank, frequency, folder, client, mode, stop=8):
    verify_split(rows, [])
    validate(rows, bank)
    vocab = rows[0].vocabulary
    if (mode not in c.MODES or not 0 <= stop <= 8 or bank["repeat"].any()
            or frequency.shape != (len(vocab),) or not np.isin(frequency, [0, 1, 2]).all()):
        raise ValueError("invalid training stream")
    memory = encounters.Encounters(vocab)
    folds = schedule(rows, 8)
    signature = {"plan": digest(plan(rows)), "inputs": {k: array_hash(v) for k, v in bank.items()},
                 "frequency": array_hash(frequency), "mode": mode, "windows": digest(folds), "vocab": digest(vocab),
                 "code": {p.name: digest(p.read_text(encoding="utf8"))
                          for p in (Path(__file__), Path(c.__file__), Path(encounters.__file__))}}
    with directory_lock(folder):
        path = folder / "state.json"
        state = read_json(path) if path.exists() else {"signature": signature, "history": [], "offers": [], "choices": []}
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (signature != state["signature"] or len(history) > 8 or len(offers) != min(3, len(history)//2)
                or len(choices) != max(0, len(history)//2-1)):
            raise ValueError("changed stream")
        for i, pos in enumerate(folds[:stop]):
            group = [rows[j] for j in pos]
            view = c.evidence(memory, group, partial(bank, pos), frequency)
            rules = c.fixed() | c.offers(offers[:i//2])
            active = "keep" if i < 4 else choices[i//2-2]["selected"]
            ranks = {k: c.execute(view, rule) for k, rule in rules.items()}
            stamp = submit(folder / f"rollouts/{i:02d}.json", group, rules, ranks, active, i < len(history))
            y, target, stats = judge(group, ranks, {h: j for j, h in enumerate(vocab)})
            memory.add(group, ranks["keep"], y)
            best = max(c.fixed(), key=lambda k: stats[k][-1])
            item = {"n": len(group), "active": active, "submission": stamp, "targets": digest(target),
                    "stats": stats, "examples": {"tool": best, "cases": c.examples(group, view, ranks[best], y)}}
            after = folder / f"feedback/{i:02d}.json"
            if i < len(history):
                if i in (1, 3, 5):
                    item["response"] = digest(read_json(after))
                if item != history[i]:
                    raise ValueError("changed feedback")
                continue
            history.append(item)
            if i in (3, 5, 7):
                choices.append(c.choose(history, c.offers(offers)))
            if i in (1, 3, 5):
                payload = c.packet(mode, history, offers, choices)
                answer = request(client, c.PROMPT, payload, "competition")
                response = {"packet": payload, "ok": answer.ok, "data": answer.data}
                checkpoint(after, response)
                item["response"] = digest(response)
                offers.append(c.parse(answer, i//2+1))
            checkpoint(path, state)
    return state, memory
