"""Learn a versioned, human-readable notebook in a succession of blind PTM exercises."""
from __future__ import annotations

from pathlib import Path

from ..io import digest, directory_lock, read_json, save_json
from . import cases, consult, inquiry, notebook


def version():
    paths = [Path(__file__), *(Path(m.__file__) for m in (cases, consult, notebook, inquiry))]
    return {p.name: digest(p.read_text(encoding="utf8")) for p in paths}


def learn(batches, llm, folder, *, stop=None, path=cases.FILE, pilot=False):
    rows = [r for batch in batches for r in batch]
    cases.isolate(rows, [])
    if not batches or not all(batches):
        raise ValueError("empty stream")
    sig = {"code": version(), "model": consult.MODEL, "pilot": pilot,
           "windows": [digest([r.to_dict() for r in b]) for b in batches]}
    with directory_lock(folder):
        file = folder / "state.json"
        progress = read_json(file) if file.exists() else {"signature": sig, "steps": []}
        steps = progress["steps"]
        if progress["signature"] != sig or len(steps) > len(batches):
            raise ValueError("different stream")
        history = []
        library = {"active": {}, "counter": 0}
        for step, batch in enumerate(batches[:stop], 1):
            directory = folder / str(step)
            if step <= len(steps):
                known = steps[step-1]
                stamp = known["sealed"]
            else:
                cards = list(library["active"].values())
                guesses = llm.map(lambda r, cards=cards: consult.consult(llm, r, cards), batch)
                stamp = cases.seal(directory, batch, library, {"practice": guesses})
            if read_json(directory / "sealed.json").get("policy") != digest(library):
                raise ValueError("different prior notebook")
            targets, forecasts = cases.reveal(directory, batch, stamp, path)
            cases.append_history(history, batch, targets)
            if step <= len(steps):
                after = read_json(directory / "after.json")
                if known != {"sealed": stamp, "answers": digest(targets), "review": digest(after)}:
                    raise ValueError("changed training record")
                library = after["library"]
                continue
            review = notebook.review if pilot else inquiry.review
            library, changes, attempts = review(llm, history, library, forecasts["practice"], step)
            consult.separate(library, history)
            after = {"library": library, "changes": changes, "attempts": attempts}
            cases.freeze(directory / "after.json", after)
            steps.append({"sealed": stamp, "answers": digest(targets), "review": digest(after)})
            save_json(file, progress)
            print(step, len(history), sum(r["ok"] for r in forecasts["practice"]),
                  [(k["编号"], k["操作"], k["版本"]) for k in changes],
                  [a["errors"] for a in attempts], flush=True)
        return library, history, progress
