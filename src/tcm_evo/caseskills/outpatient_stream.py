"""Review the last patient block, revise a bounded program, and test only on later patients."""
from __future__ import annotations

from pathlib import Path

from ..io import digest, directory_lock, read_json
from . import outpatient as o
from . import outpatient_rules as r
from .agent import checkpoint, request
from .outpatient_memory import top
from .reading_stream import array_hash

MODES = ("shown", "hidden")


def candidates(offers):
    return {name: rule for batch in offers for name, rule in batch.items()}


def run(windows, source, folder, client, mode, stop=8):
    if len(windows) != 8 or mode not in MODES or not 0 <= stop <= 8:
        raise ValueError("wrong schedule")
    seen = []
    for batch in windows:
        o.patient_check(seen, batch)
        seen.extend(batch)
    o.patient_check(seen, [])
    signature = {"plan": [o.plan(w) for w in windows], "mode": mode,
                 "code": {p.name: digest(p.read_text(encoding="utf8")) for p in
                          (Path(__file__), Path(r.__file__), Path(o.__file__))}}
    with directory_lock(folder):
        file = folder / "state.json"
        state = read_json(file) if file.exists() else {"signature": signature, "history": [], "offers": [], "choices": []}
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (signature != state["signature"] or len(history) > 8 or len(choices) != len(history)//2
                or len(offers) > 4 or len(offers) not in {len(choices), len(choices)+1}):
            raise ValueError("incompatible state")
        for i, rows in enumerate(windows[:stop]):
            generation = i//2
            if i % 2 == 0 and len(offers) == generation:
                info = r.packet(mode, history, offers, choices)
                response = request(client, r.PROMPT, info, "outpatient")
                offer = r.parse(response, generation)
                proof = {"packet": digest(info), "parsed": digest(offer), "ok": response.ok}
                checkpoint(folder / f"proposals/{generation}.json", proof)
                offers.append(offer)
                checkpoint(file, state)
            active = "context" if generation == 0 else choices[generation-1]["selected"]
            table, stamp = source(rows, i)
            rules = {**r.probes(), **candidates(offers[:generation+1])}
            ranks = {k: top(r.execute(table, rule)) for k, rule in rules.items()}
            directory = folder / f"windows/{i}"
            receipt = o.submit(directory, rows, ranks, {"evidence": stamp, "policy": rules, "active": active})
            y, saved = o.reveal(directory, rows, receipt)
            item = {"n": len(rows), "active": active, "evidence": stamp, "receipt": receipt, "answers": array_hash(y),
                    "results": r.evaluate(rows, y, saved, table)}
            if i < len(history):
                if item != history[i]:
                    raise ValueError("changed outcomes")
                continue
            history.append(item)
            if i % 2:
                choices.append(r.approve(history, candidates(offers)))
            checkpoint(file, state)
    return state
