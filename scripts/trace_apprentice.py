"""Publish a separate trace of the training-only follow-up. Never combine with the earlier scores."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import cases, consult, reread, stream
from tcm_evo.io import digest, read_json


def inventory():
    import json

    rows, any_or = 0, 0
    with cases.FILE.open(encoding="utf8") as handle:
        for line in handle:
            r = cases.project(json.loads(line))
            if r.split == "train":
                rows += 1
                any_or += int("或" in r.text)
    train, dev = cases.cohort()
    return {"train": rows, "train_with_or": any_or,
            "first_four_with_or": sum("或" in r.text for batch in train for r in batch),
            "dev_with_or": sum("或" in r.text for r in dev)}


def trace(base, work, reports):
    original = read_json(reports / "submission.json")
    batches, _ = cases.cohort()
    old, _, prior = stream.learn(batches, None, base / "lessons")
    if digest(prior) != original["ptm"]["state"]:
        raise ValueError("different study")
    following = reread.continuation()
    if len(read_json(work / "state.json")["steps"]) != len(following)+1:
        raise ValueError("finish exercise before reporting")
    _, history, state = reread.follow(None, base, work)
    active = old["active"]
    start = sum(map(len, batches))
    steps = []
    for n, rows in enumerate([[], *following]):
        target = work / str(n)
        review = read_json(target / "review.json")
        predictions = read_json(target / "sealed.json")["predictions"]["study"] if rows else []
        latest = [f"A{i:02d}" for i in range(start+1, start+1+len(rows))]
        start += len(rows)
        records = {f"A{i:02d}": {"主治": h["case"]["text"], "原方": h["herbs"]}
                   for i, h in enumerate(history[:start], 1)}
        changes, audit = {}, {}
        for key, event in review["events"].items():
            if event["prior"] != digest(active[key]):
                raise ValueError("wrong prior")
            current = review["active"].get(key)
            attempts = event["attempts"]
            repaired = event["rewrites"]
            audit[key] = {"attempt_errors": [s["errors"] for s in attempts],
                          "rewrite_errors": [s["errors"] for s in repaired]}
            if current is None:
                audit[key]["status"] = "搁置" if not attempts[-1]["errors"] else "未通过"
                continue
            if current["版本"] == active[key]["版本"]:
                audit[key]["status"] = "保留" if not attempts[-1]["errors"] else "修订未通过"
                continue
            old_ids = reread.readings(active[key])
            sources = {k: records[k] for k in old_ids+latest}
            multi = [k for k in old_ids if len(reread.passages(records[k]["主治"])) > 1]
            reread.check(dict(current, 动作="改写"), sources, old_ids, latest, multi, allow_reflection=True)
            if current["版本"] != active[key]["版本"]+1 or current["编号"] != key:
                raise ValueError("version gap")
            check = {key: dict(current)}
            consult.separate({"active": check}, history[:start])
            if check[key] != current:
                raise ValueError("missing separation")
            audit[key]["status"] = "改写"
            changes[key] = current
        applied = [{"source": case, "decision": p["辨证立法"]["采用"], "pattern": p["辨证立法"]["证候"],
                    "principle": p["辨证立法"]["治法"]}
                   for case, p in zip(latest, predictions, strict=True) if p["ok"] and p["辨证立法"]["采用"]]
        steps.append({"read": start, "seal": state["steps"][n]["seal"], "exercise": len(rows),
                      "valid": sum(p["ok"] for p in predictions), "applications": applied,
                      "review": audit, "changes": changes})
        active = review["active"]
    return {"base": digest(original), "run": digest(state), "code": state["signature"]["source"],
            "inventory": inventory(), "rounds": steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    result = trace(args.out, args.work, args.reports)
    cases.freeze(args.reports / "study.json", result)
    print([(v["read"], v["valid"], len(v["applications"])) for v in result["rounds"]], digest(result))
