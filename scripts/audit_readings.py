"""Verify prospective selection, export training-only responses and tabulate skill growth."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import _bootstrap  # noqa: F401
from learn_readings import training

from tcm_evo.caseskills import consensus, reading_stream
from tcm_evo.caseskills.replay import contents
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import atomic_text, digest, read_json, save_json


def export(root, target, *, include_raw):
    """Never package the prompts or any held-out draft. Export even rejected proposals for exact replay."""
    types = [{"lesson", "read", "focus", "cut", "gain", "power", "draft", "first", "group"},
             {"lesson", "amount", "mix", "shrink", "minimum", "margin"}]
    db = sqlite3.connect((root / "readings/learner.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    replies = {}
    try:
        for key, value in db.execute("SELECT key,value FROM responses ORDER BY key"):
            obj = json.loads(value)
            if not obj["ok"]:
                replies[key] = None
                continue
            fields = obj["data"]
            if (set(fields) != {"skills"} or not isinstance(fields["skills"], list)
                    or not all(isinstance(item, dict) and set(item) in types for item in fields["skills"])):
                raise ValueError("unknown fields in training reply")
            for item in fields["skills"]:
                if "group" in item and set(item["group"]) != {"kind", "amount", "shrink"}:
                    raise ValueError("unexpected nested action")
                if len(json.dumps(item, ensure_ascii=False)) > 3000:
                    raise ValueError("unexpectedly long training answer")
            replies[key] = fields
    finally:
        db.close()
    if include_raw:
        raw = contents(root / "unmapped/practice/cache.sqlite")
        if set(replies) & set(raw):
            raise ValueError("duplicated keys across caches")
        replies.update(raw)
    lines = [json.dumps(k)+":"+json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
             for k, v in sorted(replies.items())]
    atomic_text(target, "{\n"+",\n".join(lines)+"\n}\n")
    print("training responses", len(replies), flush=True)


def inspect(folder, rows, domain, joint=False):
    state = read_json(folder / "state.json")
    folds = reading_stream.schedule(rows)
    rotation = 0 if joint else state["config"].get("rotation", 0)
    folds = folds[rotation:] + folds[:rotation]
    initial = "reader" if joint else "start"
    active, cards, ledger, keys, history = initial, {}, [], set(), []
    if not joint and digest(folds) != state["config"]["schedule"]:
        raise ValueError("changed schedule")
    for i, (group, entry) in enumerate(zip(folds, state["history"], strict=True)):
        trial = read_json(folder / "rollouts" / f"{i:02d}.json")
        batch = [rows[j] for j in group]
        if (len(batch) != entry["n"] or trial["active"] != active or entry["active"] != active
                or trial["plan"] != plan(batch) or digest(trial) != entry["rollout"]):
            raise ValueError("invalid trial order")
        if joint:
            parent = folder.parent.parent / domain
            base = read_json(parent / "rollouts" / f"{i:02d}.json")
            if trial["base"] != digest(base) or trial["rankings"]["reader"] != base["rankings"][base["active"]]:
                raise ValueError("historical parent overwritten")
        reveal, scores, _, _ = reading_stream.summarize(batch, trial["rankings"], rows[0].vocabulary)
        if (entry["reveal"] != reveal or entry["totals"] != {k: scores[k] for k in [initial, *cards]}
                or any(trial["programs"][k] != v for k, v in cards.items())):
            raise ValueError("inconsistent predictions, labels or gains")
        ledger.append(entry)
        previous = active
        if joint:
            active = consensus.choose(ledger, previous)
        else:
            active = reading_stream.promote(ledger, previous, domain)
        if entry["selected"] != active:
            raise ValueError("promotion without prospective evidence")
        number = 0
        if i < len(folds)-2:
            from tcm_evo.caseskills.recipes import parse
            from tcm_evo.llm.client import JSONResult

            event = read_json(folder / "feedback" / f"{i:02d}.json")
            if entry["feedback"] != digest(event) or event["packet"]["提案历史" if not joint else "先前方案"] != cards:
                raise ValueError("changed learning history")
            reply = JSONResult(event["response"], ok=event["ok"])
            proposed = consensus.proposals(reply, keys) if joint else parse(reply, domain, keys)
            for item in proposed:
                prefix = "g" if joint else "v"
                cards[f"{prefix}{len(cards)+1:02d}"] = item
            number = len(proposed)
        history.append({"active": previous, "selected": active, "new": number, "cases": len(group),
                        "base": scores[initial], "deployed": scores[previous]})
    if state["cards"] != cards or state["active"] != active:
        raise ValueError("final choice does not follow from the trace")
    delta = [sum(row["deployed"][j]-row["base"][j] for row in history) for j in range(3)]
    return {"state": digest(state), "history": history, "valid_proposals": len(cards),
            "online_delta_pp": reading_stream.percent(delta, len(rows)), "active": active, "skill": cards.get(active)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, default=Path("runs/exp/readings/report"))
    p.add_argument("--scope", choices=["sdpr", "unmapped"], default="sdpr")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    _, future, _, new, _ = training(args.exp)
    audits = {}
    transfer = args.scope == "unmapped"
    for domain in (["unmapped"] if transfer else ["original", "extended"]):
        rows = new if transfer else future
        for r in ("", "rotation2", "rotation4"):
            for mask in ("", "_masked"):
                folder = args.exp / "readings" / r / (domain+mask)
                label = (domain+mask)+("/"+r if r else "")
                audits[label] = inspect(folder, rows, domain)
                if not transfer and not r:
                    audits[label+"/joint"] = inspect(folder / "joint", rows, domain, True)
    for name, row in audits.items():
        print(name, row["valid_proposals"], row["active"], row["online_delta_pp"], flush=True)
    save_json(args.out / f"practice_{args.scope}.json", audits)
    if args.export:
        export(args.exp, args.out / "training_answers.json", include_raw=transfer)


if __name__ == "__main__":
    main()
