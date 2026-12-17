"""Freeze the actual versions, quote checks and forecasts. No validation answers here."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from defend_apprentice import sources as defense_sources

from tcm_evo.apprentice import cases, concepts, consult, defense, exam, inquiry, stream
from tcm_evo.io import digest, read_json


def snapshot(base):
    batches, dev = cases.cohort()
    final, history, progress = stream.learn(batches, None, base / "lessons")
    timeline, archive, versions = [], {}, {}
    for turn, batch in enumerate(batches, 1):
        folder = base / "lessons" / str(turn)
        step = progress["steps"][turn-1]
        sealed, after = (read_json(folder / (k+".json")) for k in ("sealed", "after"))
        if digest(after) != step["review"] or digest(sealed) != step["sealed"]:
            raise ValueError("changed exercises")
        recent = []
        for _ in batch:
            j = len(archive)
            key = f"A{j+1:02d}"
            recent.append(key)
            archive[key] = {"主治": history[j]["case"]["text"], "原方": history[j]["herbs"]}
        changes = []
        for v in after["changes"]:
            sid = v["编号"]
            if v["版本"] != versions.get(sid, 0)+1:
                raise ValueError("version gap")
            # Do not publish speculative retrospective statements as an account of the initial forecast.
            note = {k: val for k, val in v.items() if k not in ("复盘自述未核实", "本轮原判")}
            d = dict(note, 动作="新增" if sid not in versions else sid, 复盘=v["复盘自述未核实"])
            inquiry.check_reason(d, archive, recent, ["新增", *versions])
            if v["已核对方药"]:
                positive = [a for a, _ in v["支持"]]
                subset = {k: archive[k] for k in [*positive, v["对照"][0]]}
                inquiry.check_design(v, subset, positive)
            versions[sid] = v["版本"]
            changes.append(note)
        predictions = sealed["predictions"]["practice"]
        used = [v for v in predictions if v["ok"] and v["辨证立法"]["采用"]]
        timeline.append({"round": turn, "n": len(batch), "receipt": step["sealed"],
                         "valid": sum(p["ok"] for p in predictions), "used": len(used), "changes": changes,
                         "declined": sum(bool(x["errors"]) for x in after["attempts"])})
    if {k: v["版本"] for k, v in final["active"].items()} != versions:
        raise ValueError("different active versions")
    publication = {"model": consult.MODEL, "course": timeline, "state": digest(progress),
                   "versions": versions, "cases": len(history)}
    draft = read_json(base / "assessment/submission.json")
    plans = read_json(base / "assessment/sealed.json")
    if (draft["receipt"] != digest(plans) or draft["plan"] != digest([r.to_dict() for r in dev])
            or draft["state"] != digest(progress) or draft["final"] != digest(final["active"])
            or draft["code"] != digest(Path(exam.__file__).read_text(encoding="utf8"))
            or draft["methods"] != {k: digest(v) for k, v in plans["predictions"].items()}):
        raise ValueError("different forecasts")
    quiz = read_json(base / "concepts/submission.json")
    if (quiz["cards"] != draft["final"] or quiz["receipt"] != digest(read_json(base / "concepts/sealed.json"))
            or quiz["code"] != digest(Path(concepts.__file__).read_text(encoding="utf8"))):
        raise ValueError("different transfer exercise")
    folder = base / "defense"
    challenge = read_json(folder / "submission.json")
    reviewed = read_json(folder / "review.json")
    transfer = read_json(folder / "quiz.json")
    if (challenge["practice"] != digest(progress) or reviewed["prior"] != digest(final["active"])
            or challenge["review"] != digest(reviewed) or challenge["code"] != defense_sources()
            or challenge["dev"] != digest(read_json(folder / "sealed.json")) or challenge["quiz"] != digest(transfer)
            or transfer["queries"] != quiz["questions"] or len(transfer["predictions"]) != quiz["n"]):
        raise ValueError("defense not bound to original notebook")
    for key, card in reviewed["active"].items():
        defense.check(card, archive)
        if card["来源版本"] != versions[key] or card["编号"] != key:
            raise ValueError("stale note")
    publication["defended"] = reviewed["active"]
    publication["deferred"] = sorted(set(versions)-set(reviewed["active"]))
    sources = [Path(__file__), Path(__file__).with_name("score_apprentice.py")]
    signed = {"book": digest(publication), "ptm": draft, "quiz": quiz, "defense": challenge,
              "code": {**stream.version(), **{p.name: digest(p.read_text(encoding="utf8")) for p in sources}}}
    return publication, signed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    book, signed = snapshot(args.out)
    cases.freeze(cases.DOCS / "book.json", book)
    cases.freeze(cases.DOCS / "submission.json", signed)
    print(book["versions"], signed["ptm"]["n"], signed["quiz"]["n"], digest(signed))
