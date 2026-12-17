"""Prospective trials of ordinal disagreement rules with two paired comparators."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import disagreement as d
from .agent import checkpoint, request
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split


def packet(mode, group, env, ranks, hits, history, offers, choices):
    board = {"轮次": len(offers)+1, "旧提案": offers, "探针": list(d.probes())}
    if mode == "hidden":
        return board
    stats = {k: [h["baseline"][k] for h in history if k in h["baseline"]] for k in ranks}
    examples = []
    for view in d.SOURCES:
        original, challenger = env["base"][:, 4], env[view]
        delta = hits["audit_"+view]-hits["keep"]
        for sign in (1, -1):
            for agree in (True, False):
                gap = env[view+"_gap"]
                ids = np.flatnonzero((delta == sign) & ((gap >= 0).all(axis=1) == agree))
                if not len(ids):
                    continue
                j = ids[np.argmax(gap[ids, :].mean(1))]
                words = group[j].vocabulary
                examples.append([group[j].text[:70], [round(float(x), 3) for x in gap[j]],
                                 "up" if env[view+"_up"][j] else "down", view, sign,
                                 words[challenger[j]], words[original[j]]])
    return dict(board, 逐窗对原判=stats, 当前采用=[c["selected"] for c in choices], 成败末列为换入及原判=examples)


def run(rows, bank, path, client, mode):
    verify_split(rows, [])
    if mode not in d.MODES or bank["repeat"].any():
        raise ValueError("invalid training episode")
    features = d.features(rows, bank)
    windows = schedule(rows, 8)
    signature = {"mode": mode, "windows": digest(windows), "vocab": digest(rows[0].vocabulary),
                 "inputs": digest(plan(rows)), "evidence": {k: array_hash(v) for k, v in bank.items()},
                 "source": {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(d.__file__))}}
    with directory_lock(path):
        file = path / "state.json"
        state = read_json(file) if file.exists() else {"signature": signature, "history": [], "offers": [], "choices": []}
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (state["signature"] != signature or len(history) > 8 or len(offers) != sum(i < len(history) for i in (0, 2, 4))
                or len(choices) != sum(i < len(history) for i in (2, 4, 6))):
            raise ValueError("inconsistent state")
        for i, pos in enumerate(windows):
            group = [rows[j] for j in pos]
            env = {k: v[pos] for k, v in features.items()}
            active = "keep" if i < 3 else choices[(i-3)//2]["selected"]
            rules = d.probes()
            for batch in offers[:min(3, (i+1)//2)]:
                rules.update(batch)
            rules.update({"audit_"+k: d.skill((k, -1., -1., -1., "any")) for k in d.SOURCES})
            ranks = {k: d.apply(env, v) for k, v in rules.items()}
            before, after = path / f"rollouts/{i:02d}.json", path / f"feedback/{i:02d}.json"
            payload = {"plan": plan(group), "active": active, "rules": rules,
                       "rankings": {k: v.tolist() for k, v in ranks.items()}}
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if before.exists():
                if before.read_text(encoding="utf8") != raw:
                    raise ValueError("changed pre-reveal records")
            elif i < len(history):
                raise ValueError("missing committed forecasts")
            else:
                atomic_text(before, raw)
            targets, hits = d.score(group, ranks)
            item = {"n": len(group), "submission": digest(raw), "active": active, "labels": digest(targets),
                    "baseline": d.compare(ranks, hits, "keep"), "relative": d.compare(ranks, hits, active)}
            if i < len(history):
                if i in (0, 2, 4):
                    item["answer"] = digest(read_json(after))
                if item != history[i]:
                    raise ValueError("changed evidence")
                continue
            history.append(item)
            if i in (2, 4, 6):
                choices.append(d.choose(history[-2:], offers[i//2-1], active))
            if i in (0, 2, 4):
                data = packet(mode, group, env, ranks, hits, history, offers, choices)
                answer = request(client, d.PROMPT, data, "disagreement")
                response = {"packet": data, "ok": answer.ok, "data": answer.data}
                checkpoint(after, response)
                item["answer"] = digest(response)
                offers.append(d.parse(answer, len(offers)+1))
            checkpoint(file, state)
    return state
