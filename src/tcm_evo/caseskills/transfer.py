"""Warm start at a committed training prefix, before either of the two later windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json, save_json
from .credit import evidence, incidence, route
from .evolve import stream_order, windows

PREFIX = 10


def plan(rows):
    return [{"cid": c.cid, "key": c.key} for c in rows]


def outside_partition(rows):
    """No order from the source book. Keep normalized indications intact on both sides."""
    chunks = list(windows(stream_order(rows, 20261217), 3200, len(rows)))
    if len(chunks) != 2:
        raise ValueError("need a full auxiliary stream")
    future, past = chunks
    verify_split(past, future)
    return past, future


def verify_split(past, incoming):
    seen = {c.cid for c in past}
    if len(seen) != len(past) or any(c.split != "train" for c in past):
        raise ValueError("only distinct, revealed training rows are allowed")
    if seen.intersection(c.cid for c in incoming) or len({c.cid for c in incoming}) != len(incoming):
        raise ValueError("self exposure or repeated row ID")


def prefix(train, root: Path):
    batches = list(windows(stream_order(train, 42), 64, 2048))
    prior = read_json(root / "routed/state.json")["history"][:PREFIX]
    source = []
    for i, (rows, item) in enumerate(zip(batches[:PREFIX], prior, strict=True)):
        payload = read_json(root / "routed/rollouts" / f"{i:03d}.json")
        if (digest(payload) != item["rollout"] or plan(rows) != payload["plan"]
                or not all(c.key in payload["arms"][0] for c in rows)):
            raise ValueError("changed pre-reveal record")
        if item["reveal"] != digest([(c.cid, c.herbs) for c in rows]):
            raise ValueError("changed prefix labels")
        source.extend(rows)
    last = prior[-1]
    if last["step"] != len(source) or not last["selected"]:
        raise ValueError("missing historical champion")
    rule = last["selected"]["rank"]
    if {rule[k]["source"] for k in ("rich", "brief")} != {"Q"}:
        raise ValueError("this transfer experiment uses the prior Q procedure")
    return source, rule, [c for batch in batches[PREFIX:] for c in batch]


def encoded(past, ids):
    y = np.zeros((len(past), len(ids)), np.float32)
    for i, c in enumerate(past):
        y[i, [ids[h] for h in c.herbs]] = 1
    return y


def warm_scores(past, rows, rule):
    """Execute the previously adopted program without drafts on new train descriptions."""
    verify_split(past, rows)
    if not past or any(c.split != "train" for c in rows):
        raise ValueError("need an exclusively training stream")
    if {text_key(c.text) for c in past}.intersection(text_key(c.text) for c in rows):
        raise ValueError("duplicate normalized input across streams")
    idx = {h: i for i, h in enumerate(past[0].vocabulary)}
    prior = (encoded(past, idx).sum(0)+.1)/(len(past)+1)
    scores = np.empty((len(rows), len(idx)), np.float32)
    z = None
    for sl, vocab, tables in evidence(past, {c.cid for c in past}, idx):
        if z is None:
            z = incidence(rows, vocab)
            width = np.asarray(z.sum(1))
        env = {"W": width, "P": prior[sl], "Q": (z @ tables[-1])/np.sqrt(width+2), "D": 0, "R": 0}
        scores[:, sl] = route(rule, env)
    return scores


def initialize(past, incoming, rule, folder):
    verify_split(past, incoming)
    if any(c.split != "train" for c in incoming):
        raise ValueError("auxiliary stream must be train")
    with directory_lock(folder):
        out = folder / "raw_plan.json"
        target = folder / "raw_state.json"
        signature = {"plan": plan(incoming), "rank": rule, "prefix": digest([(c.cid, c.key, c.herbs) for c in past]),
                     "vocabulary": digest(past[0].vocabulary)}
        if target.exists():
            state = read_json(target)
            rollout = read_json(out)
            if state["rollout"] != digest(rollout) or any(rollout[k] != v for k, v in signature.items()):
                raise ValueError("inconsistent warm rollout")
        else:
            scores = warm_scores(past, incoming, rule)
            best = []
            for i in range(0, len(scores), 512):
                best.extend(np.argsort(-scores[i:i+512], kind="stable")[:, :20].tolist())
            rollout = dict(signature, predictions=best)
            save_json(out, rollout)
        idx = {h: i for i, h in enumerate(past[0].vocabulary)}
        revealed = [(c.cid, c.herbs) for c in incoming]
        hits = [len(set(r[:5]).intersection(idx[h] for h in herbs))
                for r, (_, herbs) in zip(rollout["predictions"], revealed, strict=True)]
        result = {"rollout": digest(rollout), "reveal": digest(revealed), "n": len(incoming),
                  "top5_hits": sum(hits), "row_p5": sum(hits)/(5*len(hits))}
        if target.exists() and state != result:
            raise ValueError("raw label or score drift")
        save_json(target, result)
        return result
