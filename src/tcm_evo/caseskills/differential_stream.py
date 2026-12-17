"""Prospective, paired feedback for text disambiguation on a common symptom signature."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import differential as d
from .agent import checkpoint, request
from .local_learning import partial
from .reading_stream import array_hash, schedule
from .renewal import judge, validate
from .transfer import plan, verify_split


def examples(rows, bank, y):
    base = bank["new"]
    out = []
    seen = set()
    for group in sorted(d.groups_for(rows), key=len, reverse=True):
        if len(group) < 2:
            continue
        best = None
        for j in group:
            for k in range(3, 8):
                tag = base[j, k]
                if tag < 0 or tag in seen or not y[j, tag]:
                    continue
                for l in group:
                    if y[l, tag] or rows[j].text == rows[l].text:
                        continue
                    positions = np.flatnonzero(base[l] == tag)
                    if not len(positions):
                        continue
                    m = int(positions[0])
                    score = (int(k >= 5 and m < 5), -abs(k-5)-abs(m-4))
                    if best is None or score > best[0]:
                        best = (score, j, k, l, m, int(tag))
                    break
        if best is None:
            continue
        _, j, k, l, m, tag = best
        seen.add(tag)

        def row(i, p):
            features = ("within_single_20", "within_mean_20", "global_mean_20", "difference_peak_2")
            return [rows[i].text[:75], p+1, [round(float(bank[key][i, p]), 4) for key in features]]

        out.append([rows[j].group, rows[j].vocabulary[tag], row(j, k), row(l, m)])
        if len(out) == 5:
            break
    return out


def packet(mode, history, offers, choices, group, bank, y):
    info = {"阶段": len(offers)+1, "以往提案": offers}
    if mode == "hidden":
        return info
    table = {}
    for name in history[-1]["stats"]:
        trials = [row["stats"][name] for row in history if name in row["stats"]]
        gains = [v[2] for v in trials]
        table[name] = [sum(gains), round(sum(v[3] for v in trials), 2), gains]
    top = sorted(d.probes(), key=lambda k: -(table[k][0]+.5*table[k][1]))
    names = list(dict.fromkeys([*top[:10], *top[-5:], *[k for batch in offers for k in batch]]))
    info.update({"反馈_工具名后附倍数": {k: table[k] for k in names}, "验收": choices,
                 "样例格式": "症状、标签、正例、反例。各示原文、原名次、[within_single_20,within_mean_20,global_mean_20,difference_peak_2]",
                 "成对病例": examples(group, bank, y)})
    return info


def submit(path, group, rules, ranks, active, replay):
    unique, keys = {}, {}
    for k, v in ranks.items():
        fingerprint = array_hash(v)
        if fingerprint not in unique:
            unique[fingerprint] = v.tolist()
        keys[k] = fingerprint
    record = {"plan": plan(group), "active": active, "rules": rules, "key": keys, "rankings": unique}
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    if path.exists():
        if path.read_text(encoding="utf8") != raw:
            raise ValueError("changed pre-reveal plan")
    elif replay:
        raise ValueError("missing pre-reveal plan")
    else:
        atomic_text(path, raw)
    return digest(raw)


def run(rows, bank, folder, client, mode, stop=8):
    verify_split(rows, [])
    validate(rows, bank)
    if mode not in d.MODES or not 0 <= stop <= 8 or bank["repeat"].any():
        raise ValueError("unexpected training role")
    windows = schedule(rows, 8)
    vocab = rows[0].vocabulary
    sig = {"plan": digest(plan(rows)), "arrays": {k: array_hash(v) for k, v in bank.items()},
           "mode": mode, "windows": digest(windows), "vocab": digest(vocab),
           "code": {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(d.__file__))}}
    with directory_lock(folder):
        path = folder / "state.json"
        state = read_json(path) if path.exists() else {"signature": sig, "history": [], "offers": [], "choices": []}
        history, offers, choices = (state[k] for k in ("history", "offers", "choices"))
        if (state["signature"] != sig or len(history) > 8 or len(offers) != min(3, len(history)//2)
                or len(choices) != max(0, len(history)//2-1)):
            raise ValueError("changed stream")
        for i, pos in enumerate(windows[:stop]):
            group = [rows[j] for j in pos]
            current = partial(bank, pos)
            rules = d.probes()
            for batch in offers[:i//2]:
                rules.update(batch)
            active = "keep" if i < 4 else choices[i//2-2]["selected"]
            ranks = {k: d.execute(current, program) for k, program in rules.items()}
            stamp = submit(folder / f"rollouts/{i:02d}.json", group, rules, ranks, active, i < len(history))
            y, target, stats = judge(group, ranks, {h: p for p, h in enumerate(vocab)})
            item = {"n": len(group), "active": active, "submission": stamp, "targets": digest(target),
                    "stats": d.assignment(group, y, ranks, stats)}
            after = folder / f"feedback/{i:02d}.json"
            if i < len(history):
                if i in (1, 3, 5):
                    item["response"] = digest(read_json(after))
                if item != history[i]:
                    raise ValueError("different feedback")
                continue
            history.append(item)
            if i in (3, 5, 7):
                choices.append(d.decide(history, offers[i//2-1], active))
            if i in (1, 3, 5):
                data = packet(mode, history, offers, choices, group, current, y)
                answer = request(client, d.PROMPT, data, "differential")
                response = {"packet": data, "ok": answer.ok, "data": answer.data}
                checkpoint(after, response)
                item["response"] = digest(response)
                offers.append(d.parse(answer, i//2+1))
            checkpoint(path, state)
    return state
