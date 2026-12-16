"""Evaluate frozen procedures on aligned text, keeping identical bare DeepSeek drafts."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.agent import MODEL
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.counterexample import Counterexamples, learn
from tcm_evo.caseskills.evolve import settings, stream_order, windows
from tcm_evo.caseskills.program import Notebook
from tcm_evo.caseskills.revision import apply_rules
from tcm_evo.io import digest, read_json, save_json

# Fixed statistical controls designed by the researcher. Never offered to the learner as arms.
STATIC = {
    "count": {"evidence": "C/N", "rank": "A/(W+1)"},
    "smoothed": {"evidence": "(C-N*P)/(N+10)",
                 "rank": "P+A/sqrt(W+2)+0.25*B/(1+Y)+0.25*X+0.10*D"},
}


def draft_input(path, rows):
    obj = read_json(path)
    if (obj["cases"] != digest([(r.cid, r.key) for r in rows])
            or obj["metadata"]["model"] != MODEL or obj["metadata"]["k"] != 0
            or obj["split"] != rows[0].split or set(obj["rankings"]) != {r.key for r in rows}):
        raise ValueError(f"expected complete bare same-split forecasts in {path}")
    return obj["rankings"]


def replay(train, folder):
    state = read_json(folder / "state.json")
    cfg = state["config"]
    if cfg != settings(train, cfg["seed"], cfg["cold"], cfg["size"], cfg["drafts"],
                       cfg["protocol"] == 2, cfg["protocol"] >= 3, cfg["protocol"] >= 4,
                       cfg["protocol"] == 5, cfg["protocol"] >= 6, cfg["protocol"] >= 7, cfg["protocol"] == 8):
        raise ValueError("different training inputs or protocol")
    groups = stream_order(train, cfg["seed"])
    book = (Counterexamples if cfg["protocol"] >= 5 else Notebook)(train[0].vocabulary)
    for i, (batch, item) in enumerate(zip(windows(groups, cfg["cold"], cfg["size"]), state["history"], strict=True)):
        artifact = read_json(folder / "rollouts" / f"{i:03d}.json")
        if (digest(artifact) != item["rollout"]
                or artifact["plan"] != [{"cid": c.cid, "key": c.key} for c in batch]):
            raise ValueError("invalid pre-reveal artifact")
        reveals = [(c.cid, c.herbs) for c in batch]
        if digest(reveals) != item["reveal"]:
            raise ValueError("training data mismatch")
        for c, (_, herbs) in zip(batch, reveals):
            learn(book, c, herbs, artifact["arms"][0])
        if item["skill"]:
            if item["skill"] != artifact["candidates"][item["winner"]]:
                raise ValueError("skill does not match the pre-reveal artifact")
            skill = dict(item["skill"])
            if item.get("repair"):
                if item["repair"] not in artifact["repairs"]:
                    raise ValueError("unverified repair skill")
                skill["repair"] = item["repair"]
            if item.get("practised"):
                if item["practised"] not in artifact["practice"]:
                    raise ValueError("unverified practised skill")
                skill["repair"] = item["practised"]
            yield item["step"], book, skill, artifact.get("terminology", {})


def paired_inputs(rows):
    """A fixed permutation redirects only memory. Draft and herb vocabulary remain identical."""
    cases = {c.key: c for c in rows}
    keys = sorted(cases)
    random.Random(1234).shuffle(keys)
    return {k: (cases[p].text, cases[p].cues) for k, p in zip(keys, keys[1:] + keys[:1])}


def freeze(book, skill, rows, drafts, arms, first=None, rules=None):
    rankings = {k: {} for k in arms}
    perm = paired_inputs(rows)
    for key, row in {c.key: c for c in rows}.items():
        draft = drafts.get(key, [])
        raw = book.evidence(row, draft)
        obs = apply_rules(book, raw, draft, rules)
        for arm in arms:
            if drafts and not draft and arm not in ("memory", "keywords", "count"):
                pred = []
            elif arm in STATIC:
                pred = book.execute(STATIC[arm], raw)
            elif arm == "no_repair":
                pred = book.execute({k: v for k, v in skill.items() if k != "repair"}, obs)
            elif arm in ("agent", "memory"):
                pred = book.execute(skill, obs, use_draft=arm == "agent")
            elif arm == "first":
                pred = book.execute(first, obs)
            elif arm == "no_edits":
                pred = book.execute(skill, raw)
            elif arm == "no_errors":
                signals, d, r, cells = obs
                neutral = dict(signals, M=signals["N"]*signals["U"], F=signals["N"]*signals["V"])
                pred = book.execute(skill, (neutral, d, r, cells))
            elif arm == "keywords":
                pred = book.execute(skill, book.evidence(row, text=False))
            elif arm in ("placebo", "same_pool"):
                swapped = book.evidence(row, draft, placebo=perm[key])
                pool = book.execute(skill, obs) if arm == "same_pool" else None
                pred = book.execute(skill, apply_rules(book, swapped, draft, rules), restrict=pool)
            else:
                raise ValueError(arm)
            rankings[arm][key] = pred
    return rankings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--drafts", type=Path)
    p.add_argument("--lock", type=Path, help="verify the frozen validation selection before scoring")
    p.add_argument("--curve", action="store_true")
    args = p.parse_args()
    if args.curve and args.split != "valid":
        p.error("growth curves use validation only")
    train, rows = [load(args.data, s, args.texts) for s in ("train", args.split)]
    if args.lock:
        locked = read_json(args.lock)
        expected = locked["development"][locked["method"]]
        if (args.split != "test" or not args.drafts
                or digest(read_json(args.run / "state.json")) != expected["state_sha256"]
                or digest(read_json(args.drafts)) != locked["test_bare_sha256"]
                or read_json(args.texts / "audit.json")["sha256"] != locked["sources"]
                or any(digest(read_json(args.texts / f"{s}.json")) != sha
                       for s, sha in locked["signal_sha256"].items())):
            raise ValueError("training, test inputs, or bare forecasts differ from the frozen selection")
    out = args.out / args.split
    drafts = draft_input(args.drafts, rows) if args.drafts else {}
    first = None
    for n, book, skill, rules in replay(train, args.run):
        if first is None:
            first = skill
        if n != len(train) and not args.curve:
            continue
        if args.lock and (skill != locked["library"]["program"] or rules != locked["library"]["rules"]):
            raise ValueError("different frozen program or terminology")
        arms = ["agent"] if drafts else ["memory"]
        if n == len(train):
            arms += ["first", "keywords", "placebo"]
            if drafts:
                arms.extend(["memory", "same_pool", *STATIC])
                if skill.get("errors") or skill.get("repair"):
                    arms.append("no_errors")
                if skill.get("repair"):
                    arms.append("no_repair")
                if rules:
                    arms.append("no_edits")
        ranks = freeze(book, skill, rows, drafts, arms, first, rules)
        for arm, predictions in ranks.items():
            name = arm if n == len(train) else f"{arm}_{n}"
            procedure = first if arm == "first" else STATIC.get(arm, skill)
            if arm == "no_repair":
                procedure = {k: v for k, v in skill.items() if k != "repair"}
            publish(out / name, rows, predictions, step=n, procedure=procedure,
                    invalid=sum(not pred for pred in predictions.values()))
    if first is None or n != len(train):
        raise ValueError("no complete evolved library")
    save_json(out / "summary.json", {"step": n, "program": skill, "rules": rules, "cells": len(book.support),
                                     "reusable": sum(v >= 3 for v in book.support.values())})


if __name__ == "__main__":
    main()
