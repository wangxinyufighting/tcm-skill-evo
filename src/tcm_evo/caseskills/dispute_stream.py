"""Prospective, per-position validation of self-authored proposals."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import disputes as d
from .agent import checkpoint, request
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

MODES = ("shown", "hidden")
START = {lane: "keep" for lane in d.LANES}


def options(offers):
    return {lane: {**d.probes(lane), **{k: v for batch in offers for k, v in batch[lane].items()}}
            for lane in d.LANES}


def choose(history, batch, current):
    if len(history) != 2 or any(h["active"] != current for h in history):
        raise ValueError("wrong challenger period")
    chosen, results = {}, {}
    for lane, incumbent in current.items():
        outcomes = [h["scores"][lane] for h in history]
        trials = {k: [scores[k][3]-scores[incumbent][3] for scores in outcomes] for k in batch[lane]}
        accepted = [k for k, pair in trials.items() if min(pair) >= 0 and sum(pair) > 0]
        chosen[lane] = max(accepted, key=lambda k: (sum(trials[k]), min(trials[k])), default=incumbent)
        results[lane] = trials
    return {"incumbent": current, "selected": chosen, "trials": results}


def run_trial(block, rules, active):
    ranks = {}
    changes = {}
    for lane in d.LANES:
        changes[lane] = {}
        for name, rule in rules[lane].items():
            move = block.recipe(lane, rule)
            changes[lane][name] = move
            ranks[lane+"/"+name] = block.combine({lane: move})
    ranks["deployed"] = block.combine({k: changes[k][v] for k, v in active.items()})
    return ranks, changes


def read_scores(group, block, changes):
    vocab = {h: j for j, h in enumerate(group[0].vocabulary)}
    y = np.zeros((len(group), len(vocab)), bool)
    targets = [(c.cid, c.herbs) for c in group]
    for i, (_, names) in enumerate(targets):
        y[i, [vocab[h] for h in names]] = True
    scores = {}
    idx = np.arange(len(group))
    for lane, versions in changes.items():
        scores[lane] = {}
        old = block.base[:, d.SLOTS[lane]]
        for name, target in versions.items():
            mask = (old != target) & block.valid
            new = int((mask & y[idx, target]).sum())
            lost = int((mask & y[idx, old]).sum())
            scores[lane][name] = [int(mask.sum()), new, lost, new-lost]
    return digest(targets), scores, y


def describe(group, block, y, changes):
    """Reveal common wording in failures and distinguish a pool miss from a bad order."""
    rare = (block.counts > 0) & (block.counts <= 10)
    covered = np.zeros_like(y)
    np.put_along_axis(covered, block.base, True, 1)
    covered[block.base[:, 0] < 0] = False
    miss = np.any(y & ~covered & rare, axis=1)
    support = defaultdict(list)
    for i, row in enumerate(group):
        text = row.text
        for w in sorted({text[j:j+l] for l in (1, 2, 3) for j in range(len(text)-l+1)}):
            support[w].append(i)
    cuts = {k: [len(v), int(miss[v].sum())] for k, v in support.items() if len(v) >= 5}
    best = sorted(cuts, key=lambda k: -cuts[k][1]/(cuts[k][0]+12))[:12]
    tokens = {k: cuts[k] for k in best if cuts[k][1] > 0}
    examples, idx = {}, np.arange(len(group))
    for lane in d.LANES:
        old = block.base[:, d.SLOTS[lane]]
        for name, move in changes[lane].items():
            gain = y[idx, move].astype(int)-y[idx, old].astype(int)
            for sign, tag in ((1, "得"), (-1, "失")):
                key = lane+tag
                eligible = np.flatnonzero((gain == sign) & block.valid)
                if not eligible.size or key in examples:
                    continue
                i = int(eligible[0])
                v = group[i].vocabulary
                examples[key] = [name, group[i].text[:100], v[move[i]], v[old[i]], int(sign > 0), int(sign < 0)]
    return {"例数": len(group), "稀有漏检例数": int(miss.sum()), "片段及例数和稀有漏检例数": tokens, "换位": examples}


def packet(mode, group, block, y, changes, history, decisions, offers):
    data = {"轮次": len(offers)+1, "探针名称为读法加门槛": {lane: list(d.probes(lane)) for lane in d.LANES},
            "过去技能": offers}
    if mode == "hidden":
        return data
    evidence = {}
    for lane in d.LANES:
        panel = {}
        for name in changes[lane]:
            scores = [h["scores"][lane][name] for h in history if name in h["scores"][lane]]
            panel[name] = [*np.sum(scores, axis=0).tolist(), [v[3] for v in scores]]
        evidence[lane] = panel
    return dict(data, 统计=evidence, 最新窗口=describe(group, block, y, changes),
                历次验收=[x["selected"] for x in decisions])


def stream(rows, bank, path, client, mode, stop=8):
    verify_split(rows, [])
    if mode not in MODES or bank["repeat"].any() or not 0 <= stop <= 8:
        raise ValueError("invalid exercise")
    actions = d.prepare(rows, bank)
    windows = schedule(rows, 8)
    stamp = {"mode": mode, "queries": digest(plan(rows)), "windows": digest(windows),
             "vocabulary": digest(rows[0].vocabulary), "arrays": {k: array_hash(v) for k, v in bank.items()},
             "source": {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(d.__file__))}}
    with directory_lock(path):
        file = path / "state.json"
        state = read_json(file) if file.exists() else {"stamp": stamp, "history": [], "decisions": [], "offers": []}
        history, decisions, offers = (state[k] for k in ("history", "decisions", "offers"))
        if (stamp != state["stamp"] or len(history) > 8 or len(offers) != sum(i < len(history) for i in (0, 2, 4))
                or len(decisions) != sum(i < len(history) for i in (2, 4, 6))):
            raise ValueError("changed history")
        for i, pos in enumerate(windows[:stop]):
            group, block = [rows[j] for j in pos], actions.positions(pos)
            active = START if i < 3 else decisions[(i-3)//2]["selected"]
            rules = options(offers[:min(3, (i+1)//2)])
            ranks, changes = run_trial(block, rules, active)
            before = path / f"rollouts/{i:02d}.json"
            after = path / f"feedback/{i:02d}.json"
            record = {"plan": plan(group), "active": active, "policies": rules,
                      "rankings": {k: rank.tolist() for k, rank in ranks.items()}}
            raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            if before.exists():
                if raw != before.read_text(encoding="utf8"):
                    raise ValueError("different pre-reveal trial")
            elif i < len(history):
                raise ValueError("missing trial")
            else:
                atomic_text(before, raw)
            targets, totals, y = read_scores(group, block, changes)
            item = {"active": active, "n": len(group), "submission": digest(raw), "targets": targets, "scores": totals}
            if i < len(history):
                if "response" in history[i]:
                    item["response"] = digest(read_json(after))
                if item != history[i]:
                    raise ValueError("different trial outcome")
                continue
            history.append(item)
            if i in (2, 4, 6):
                decisions.append(choose(history[-2:], offers[i//2-1], active))
            if i in (0, 2, 4):
                data = packet(mode, group, block, y, changes, history, decisions, offers)
                reply = request(client, d.PROMPT, data, "disputes")
                response = {"prompt": data, "ok": reply.ok, "data": reply.data}
                checkpoint(after, response)
                item["response"] = digest(response)
                offers.append(d.parse(reply, len(offers)+1, set(rows[0].vocabulary)))
            checkpoint(file, state)
    return state
