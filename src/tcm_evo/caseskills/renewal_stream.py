"""Two signed predictions per case, one version switch and prospective repair trials."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import renewal as r
from .agent import checkpoint, request
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

VERSIONS = ("old", "new")


def panel(history, version, visible):
    result = {}
    for name in visible:
        values = [h[version][name] for h in history if name in h[version]]
        result[name] = [*np.sum(values, axis=0).tolist(), [v[-1] for v in values]]
    return result


def examples(group, forecasts, y, live, archive, allow):
    out = []
    base = forecasts["keep"]
    seen = set()

    def entry(idx):
        def value(memory):
            return round(float(memory["score1"][idx]/(memory["count"][idx]+100)), 4)
        return [group[j].vocabulary[idx], int(y[j, idx]), value(archive) if allow else None, value(live)]

    for name in (r.PILOT, "rank_1_100_2.0", "score_0_100_2.0"):
        variant = forecasts[name]
        diff = (np.take_along_axis(y, variant[:, :5], 1).sum(1)-np.take_along_axis(y, base[:, :5], 1).sum(1))
        for win in (True, False):
            for j in np.flatnonzero(diff > 0 if win else diff < 0):
                if j in seen:
                    continue
                seen.add(j)
                a, b = variant[j, :5], base[j, :5]
                out.append([name, group[j].text[:80], [entry(i) for i in a if i not in b],
                            [entry(i) for i in b if i not in a]])
                break
    return out


def packet(mode, group, history, offers, decisions, candidates, y, memory):
    version = "old" if not offers else "new"
    reset = mode == "restart" and bool(offers)
    allow = version == "new" and not reset
    data = {"阶段": len(offers)+1, "允许比较旧版": allow,
            "阶段说明": "初次归纳" if version == "old" else ("仅看当前版" if reset else "上游排名器已升级"),
            "已有草案": offers[1:] if reset else offers,
            "固定试验命名": "参照_病例校正_收缩_倍数，条件为all"}
    if mode == "hidden":
        return data
    available = [k for k in candidates[version] if not (reset and k.startswith("r1_"))]
    data["当前试验"] = panel(history, version, available)
    data["最近正负例"] = examples(group, candidates[version], y, memory[version], memory["old"], allow)
    data["采用"] = [v["selected"] for v in (decisions[1:] if reset else decisions)]
    if allow:
        previous = panel(history, "old", available)
        # Identical operations can become obsolete. Compare early and current on matched rows.
        data["旧版同例净增"] = {k: v[2] for k, v in previous.items()}
    return data


def active_at(mode, decisions, window):
    if window < 4 or (mode == "restart" and window < 6):
        return "keep"
    return decisions[window//2-2]["selected"]


def book(offers, i):
    result = r.probes()
    for group in offers[:i//2]:
        result.update(group)
    return result


def persist(path, group, active, rules, ranks, i, old):
    arrays = {}
    slots = {}
    for version, data in ranks.items():
        slots[version] = {}
        for k, matrix in data.items():
            key = array_hash(matrix)
            if key not in arrays:
                arrays[key] = matrix.tolist()
            slots[version][k] = key
    record = {"plan": plan(group), "active": active, "deployed": "old" if i < 4 else "new",
              "rules": rules, "by_version": slots, "rankings": arrays}
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    if path.exists():
        if raw != path.read_text(encoding="utf8"):
            raise ValueError("changed blind submission")
    elif old:
        raise ValueError("missing trial")
    else:
        atomic_text(path, raw)
    return digest(raw), len(arrays)*len(group)


def run(rows, bank, folder, client, mode, stop=8):
    verify_split(rows, [])
    r.validate(rows, bank)
    if mode not in r.MODES or "old" not in bank or not 0 <= stop <= 8:
        raise ValueError("wrong schedule or training role")
    windows = schedule(rows, 8)
    vocab = rows[0].vocabulary
    signature = {"mode": mode, "vocab": digest(vocab), "plan": digest(plan(rows)), "windows": digest(windows),
                 "arrays": {k: array_hash(v) for k, v in bank.items()},
                 "code": {p.name: digest(p.read_text(encoding="utf8")) for p in (Path(__file__), Path(r.__file__))}}
    ledgers = {v: r.Ledger(vocab) for v in VERSIONS}
    with directory_lock(folder):
        file = folder / "state.json"
        state = read_json(file) if file.exists() else {"signature": signature, "history": [], "offers": [], "choices": []}
        history, offers, decisions = (state[k] for k in ("history", "offers", "choices"))
        if (state["signature"] != signature or len(history) > 8 or len(offers) != min(3, len(history)//2)
                or len(decisions) != max(0, len(history)//2-1)):
            raise ValueError("different policy or incomplete history")
        for i, pos in enumerate(windows[:stop]):
            group = [rows[j] for j in pos]
            if any(ledger.ids.intersection(x.cid for x in group) for ledger in ledgers.values()):
                raise ValueError("self exposure")
            before, after = folder / f"rollouts/{i:02d}.json", folder / f"feedback/{i:02d}.json"
            base = {v: bank[v][pos] for v in VERSIONS}
            scores = {"old": r.ordinal(len(group)), "new": bank["confidence"][pos]}
            memory = {v: ledgers[v].summarize() for v in VERSIONS}
            rules = book(offers, i)
            active = active_at(mode, decisions, i)
            repeat = np.zeros(len(group), bool)
            ranks = {v: {k: r.rank(base[v], scores[v], repeat, memory[v], memory["old"], rule)
                         for k, rule in rules.items()} for v in VERSIONS}
            stamp, n = persist(before, group, active, rules, ranks, i, i < len(history))
            y, targets, old = r.judge(group, ranks["old"], {h: j for j, h in enumerate(vocab)})
            item = {"n": len(group), "active": active, "trials": 2*len(group)*len(rules), "saved": n,
                    "submission": stamp, "targets": digest(targets), "old": old, "new": r.results(ranks["new"], y)}
            for v in VERSIONS:
                ledgers[v].add(group, base[v], scores[v], y)
            if i < len(history):
                if i in (1, 3, 5):
                    item["response"] = digest(read_json(after))
                if item != history[i]:
                    raise ValueError("different history")
                continue
            history.append(item)
            if i in (3, 5, 7):
                version = "old" if i == 3 else "new"
                trials = [t[version] for t in history[-2:]]
                decisions.append(r.decide(trials, offers[i//2-1], active))
            if i in (1, 3, 5):
                data = packet(mode, group, history, offers, decisions, ranks, y, memory)
                reply = request(client, r.PROMPT, data, "renewal")
                result = {"packet": data, "ok": reply.ok, "data": reply.data}
                checkpoint(after, result)
                item["response"] = digest(result)
                offers.append(r.parse(reply, i//2+1, data["允许比较旧版"]))
            checkpoint(file, state)
        if stop == 8:
            entries = {v: {k: a.tolist() for k, a in ledger.summarize().items()} for v, ledger in ledgers.items()}
            path = folder / "memory.json"
            if path.exists() and read_json(path) != entries:
                raise ValueError("different memory")
            if not path.exists():
                checkpoint(path, entries)
    return state
