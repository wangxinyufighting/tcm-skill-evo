"""Repeat the validation-only, four-cell prompt audit with interleaved requests at T=0."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from attribute_case_skills import precision
from eval_case_skills import draft_input, replay
from probe_case_skills import instructions, restore

from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.credit import ROUTE, rank, routed_cards, signals
from tcm_evo.caseskills.evolve import stream_order
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, directory_lock, read_json, save_json

CONDITIONS = ("guided_feedback", "guided_empty", "schema_feedback", "schema_empty")


def collect(packet, client, copies=8):
    slots = []
    rng = random.Random(42)
    for i in range(copies):
        order = list(CONDITIONS)
        rng.shuffle(order)
        draws = {}
        for name in order:
            role = ROUTE if name.startswith("guided") else instructions()
            data = packet if name.endswith("feedback") else {}
            messages = [{"role": "system", "content": role},
                        {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
            result = client.chat_json(messages, temperature=0, sample_key=f"repeat-{i}", task="credit")
            cards = routed_cards(result)
            draws[name] = {"rank": cards[0]["rank"] if cards else None, "valid": len(cards)}
        slots.append(draws)
        print(i+1, [draws[k]["valid"] for k in CONDITIONS], flush=True)
    return slots


def intervals(groups, outcomes, repeats=10000):
    """Resample prompt blocks and symptom groups, then take the Cartesian product."""
    _, idx, size = np.unique(groups, return_inverse=True, return_counts=True)
    slots = outcomes.shape[0]
    sums = np.zeros((len(size), slots, outcomes.shape[-1]))
    np.add.at(sums, idx, outcomes.transpose(1, 0, 2))
    rng = np.random.default_rng(42)
    effects = []
    for start in range(0, repeats, 128):
        n = min(128, repeats-start)
        draws = rng.integers(len(size), size=(n, len(size)))
        weight = np.vstack([np.bincount(d, minlength=len(size)) for d in draws])
        totals = (weight @ sums.reshape(len(size), -1)).reshape(n, slots, -1)
        samples = rng.integers(slots, size=(n, slots))
        effects.append(totals[np.arange(n)[:, None], samples].mean(1)/(weight @ size[:, None]))
    return np.percentile(np.concatenate(effects), [2.5, 97.5], axis=0).T


def measure(rows, slots, predictions):
    if not slots or not rows or any(c.split != "valid" for c in rows):
        raise ValueError("validation-only study")
    cell_stats = {}
    scores = {}
    for name in CONDITIONS:
        series = np.vstack([precision(rows, pred[name]) for pred in predictions])
        means = series.mean(1)
        values = [slot[name]["rank"] for slot in slots]
        cell_stats[name] = {"mean": float(means.mean()), "p5": means.tolist(),
                            "empty": values.count(None), "distinct": len({digest(v) for v in values if v})}
        scores[name] = series
    a, b, c, d = [scores[name] for name in CONDITIONS]
    effects = {"feedback": (a-b+c-d)/2, "hints": (a-c+b-d)/2,
               "feedback_guided": a-b, "feedback_schema": c-d, "interaction": a-b-c+d}
    bounds = intervals([c.group for c in rows], np.stack(list(effects.values()), axis=-1))
    return {"split": "valid", "rows": len(rows), "blocks": len(slots), "temperature": 0,
            "bootstrap": 10000, "sampling": "request block x ordered symptom group",
            "strategy": "first valid rule, 0 when no valid rule, no validation selection",
            "slot_sha256": digest(slots), "cells": cell_stats,
            "effects": {k: {"delta": float(v.mean()), "ci95": ci.tolist()}
                        for (k, v), ci in zip(effects.items(), bounds, strict=True)}}


def run(exp, root, slots):
    train, valid = [load(DEFAULT_DATA, s, exp / "inputs") for s in ("train", "valid")]
    drafts = draft_input(exp / "text_llm/valid/bare/predictions.json", valid)
    past = [c for g in stream_order(train, 42) for c in g]
    for _, book, inherited, _ in replay(train, exp / "practice"):
        pass
    queries = list({c.key: c for c in valid}.values())
    env = signals(book, past, queries, inherited, drafts)
    predictions = []
    for i, slot in enumerate(slots):
        saved = {}
        for name, rule in slot.items():
            pred = rank(book, rule, env, queries, drafts) if rule["rank"] else {c.key: [] for c in queries}
            publish(root / str(i) / name, valid, pred, score=False, rule=rule, block=i)
            saved[name] = pred
        predictions.append(saved)
    return measure(valid, slots, predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    args = p.parse_args()
    root = args.exp / "repeat"
    with directory_lock(root):
        packet = restore(read_json(args.exp / "routed/feedback/006.json")["packet"])
        client = Replay(args.replay) if args.replay else magpie(root / "cache.sqlite", 1)
        try:
            slots = collect(packet, client)
        finally:
            client.close()
        save_json(root / "slots.json", slots)
        result = run(args.exp, root, slots)
        save_json(args.out, result)
        print(result["effects"])
