"""Same-evidence trials of executable reading skills, with prospective double comparisons."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .readings import associations, draft_terms, hydrate
from .recipes import PROMPT, fixed, forecast, identity, methods, parse, starter
from .transfer import plan, verify_split

PROTOCOL = 1


def schedule(rows, n=6):
    """Group identical normalized texts AND identical symptom groups before allocating folds."""
    ids, owners = list(range(len(rows))), {}

    def find(i):
        while ids[i] != i:
            ids[i] = ids[ids[i]]
            i = ids[i]
        return i

    for i, c in enumerate(rows):
        keys = [("text", text_key(c.text))]
        if c.cues:
            keys.append(("group", c.group))
        for k in keys:
            ids[find(i)] = find(owners.setdefault(k, i))
    components = defaultdict(list)
    for i in range(len(rows)):
        components[find(i)].append(i)
    if len(components) < n:
        raise ValueError("insufficient unrelated groups")
    ordered = sorted(components.values(), key=lambda group: (-len(group), digest([rows[i].cid for i in group])))
    batches = [[] for _ in range(n)]
    for group in ordered:
        min(batches, key=len).extend(group)
    return [sorted(part) for part in batches]


def environment(files, past, rows, drafts, rule, domain, subset):
    verify_split(past, rows)
    if set(drafts) != {c.key for c in rows}:
        raise ValueError("exactly one draft per input is required")
    selected = {k: files[k] for k in methods(domain)}
    env = hydrate(selected, subset)
    if any(env[name].shape != (len(rows), len(past[0].vocabulary)) for name in methods(domain)):
        raise ValueError("bad alignment")
    env.update(draft_terms(rows, drafts, past[0].vocabulary))
    env["start"] = starter(env, rule)
    if domain != "unmapped":
        env.update(associations(past, rows, env["start"]))
    return env


def probes(domain):
    result = {key: fixed({key: 1}) for key in methods(domain)}
    if domain != "unmapped":
        for kind in ("average", "conditioned"):
            result["original_span+"+kind] = fixed({"original_span": 1}, kind=kind, amount=.8, shrink=40)
    return result


def summarize(batch, predictions, vocab):
    """Decode references only after the complete window has been durably published."""
    idx = {h: j for j, h in enumerate(vocab)}
    labels = [(c.cid, c.herbs) for c in batch]
    gold = [{idx[h] for h in herbs} for _, herbs in labels]
    refs = defaultdict(list)
    for i, c in enumerate(batch):
        refs[c.group].append(gold[i])
    scores, hits = {}, {}
    for name, rank in predictions.items():
        if len(rank) != len(batch):
            raise ValueError("missing predictions")
        counts = []
        for row, c, target in zip(rank, batch, gold, strict=True):
            top = set(row[:5])
            counts.append([len(top & target), len(set(row[:20]) & target),
                           max(len(top & candidate) for candidate in refs[c.group])])
        hits[name] = counts
        scores[name] = np.asarray(counts, np.int64).sum(0).tolist()
    return digest(labels), scores, hits, gold


def percent(totals, n):
    return [round(100*x/(k*n), 4) for x, k in zip(totals, [5, 20, 5], strict=True)]


def advantage(new, old, domain):
    """Integer numerator of 0.65*P5 + 0.20*P20 + 0.15*M5, or 0.80*P5 + 0.20*P20."""
    a, b, c = (v-u for v, u in zip(new, old, strict=True))
    return 16*a+b if domain == "unmapped" else 13*a+b+3*c


def promote(ledger, active, domain):
    """A candidate challenges both references on the SAME post-birth future cases."""
    best, best_gain = active, 0
    for name in ledger[-1]["totals"]:
        if name == active or not name.startswith("v"):
            continue
        paired = [h for h in ledger if {active, name} <= h["totals"].keys()]
        if len(paired) < 2:
            continue
        n = sum(r["n"] for r in paired)
        margins = []
        for ref in dict.fromkeys([active, "start"]):
            values = [advantage(h["totals"][name], h["totals"][ref], domain) for h in paired]
            delta5 = sum(h["totals"][name][0]-h["totals"][ref][0] for h in paired)
            if delta5 < 0 or sum(values) <= 0 or sum(x > 0 for x in values) < 2:
                break
            margins.append(sum(values)/(n+1000))
        else:
            if min(margins) > best_gain:
                best, best_gain = name, min(margins)
    return best


def packet(batch, data, scores, hits, gold, selected, state, domain, masked):
    vocab = batch[0].vocabulary
    info = {"阅读方法名": methods(domain),
            "任务": "无症状词的主治，禁用同症经验" if domain == "unmapped" else "有症状词的主治",
            "起点": state["rule"], "本轮": len(state["history"]), "本轮例数": len(batch)}
    info["单项探测条件"] = ("均为gain=1.2 power=0.32 draft=0.09 first=0.035，仅使用该阅读方法。"
                         "名称带加号时额外启用相应同症经验，amount=0.8 shrink=40。探测本身不能晋升。")
    info["检验"] = ("至少在两批后来病例上超过部署程序和起点，累计逐行R5也不得下降。"
                  "综合权重按R5、R20、M5依次为"+("80%、20%、0%" if domain == "unmapped" else "65%、20%、15%"))
    if masked:
        return dict(info, 提案历史=state["cards"], 说明="此组屏蔽观察到的结果。请独立提出三个程序。")
    champion = data["active"]
    results = {name: percent(x, len(batch)) for name, x in scores.items()}
    top = sorted(scores, key=lambda k: -advantage(scores[k], scores[champion], domain))
    examples = []
    for name in top[:3]:
        delta = [new[0]-base[0] for new, base in zip(hits[name], hits[champion], strict=True)]
        best = max(range(len(batch)), key=delta.__getitem__)
        worst = min(range(len(batch)), key=delta.__getitem__)
        for i in [best, worst]:
            if not delta[i]:
                continue
            def names(key, index=i):
                return [vocab[h] for h in data["rankings"][key][index][:5]]
            examples.append([name, delta[i], batch[i].text[:100], names(champion), names(name),
                             [vocab[h] for h in sorted(gold[i])[:20]]])
    results_history = [{k: percent(v, h["n"]) for k, v in h["totals"].items()}
                       for h in state["history"][:-1]]
    return dict(info, 本次部署=champion, 下次部署=selected, 提案历史=state["cards"],
                本次各程序得分依次为R5和R20和M5=results, 历次新程序与起点得分=results_history,
                程序与净增个数及主治及本次部署及新预测及真值=examples)


def run(rows, env, rule, domain, out: Path, llm, *, masked=False, stop=None, folds=6, rotation=0):
    verify_split([], rows)
    if not rows or any(c.split != "train" or bool(c.cues) != (domain != "unmapped") for c in rows):
        raise ValueError("ineligible training cohort")
    groups = schedule(rows, folds)
    if not 0 <= rotation < folds:
        raise ValueError("invalid first window")
    groups = groups[rotation:] + groups[:rotation]
    config = {"agent": digest(PROMPT), "domain": domain, "version": PROTOCOL, "probes": probes(domain),
              "inputs": digest(plan(rows)), "schedule": digest(groups), "n": folds, "masked": masked,
              "vocabulary": digest(rows[0].vocabulary), "start": digest(rule),
              "evidence": {name: array_hash(values) for name, values in env.items()}}
    if rotation:
        config["rotation"] = rotation
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {
            "config": config, "rule": rule, "active": "start", "cards": {}, "history": []}
        if state["config"] != config or len(state["history"]) > folds:
            raise ValueError("changed skill experiment")
        for i, ids in enumerate(groups):
            if stop is not None and i >= stop:
                break
            batch = [rows[j] for j in ids]
            dest = out / "rollouts" / f"{i:02d}.json"
            if i < len(state["history"]):
                stored = read_json(dest)
                record = state["history"][i]
                if digest(stored) != record["rollout"] or stored["plan"] != plan(batch):
                    raise ValueError("changed forecast")
                if digest([(c.cid, c.herbs) for c in batch]) != record["reveal"]:
                    raise ValueError("changed feedback labels")
                if "feedback" in record and digest(read_json(out / "feedback" / f"{i:02d}.json")) != record["feedback"]:
                    raise ValueError("changed practice")
                continue
            active = state["active"]
            part = {k: v if k.endswith("_prior") else v[ids] for k, v in env.items()}
            arms = {"start": None, **state["cards"], **config["probes"]}
            rankings = {k: forecast(part, skill) for k, skill in arms.items()}
            data = {"plan": plan(batch), "active": active, "programs": arms, "rankings": rankings}
            if dest.exists() and read_json(dest) != data:
                raise ValueError("uncommitted trial no longer matches")
            save_json(dest, data)
            reveal, scores, hits, gold = summarize(batch, rankings, batch[0].vocabulary)
            totals = {k: scores[k] for k in ("start", *state["cards"])}
            entry = {"rollout": digest(data), "reveal": reveal, "n": len(batch), "totals": totals, "active": active}
            state["history"].append(entry)
            selected = promote(state["history"], active, domain)
            state["active"] = entry["selected"] = selected
            if i < folds-2:
                info = packet(batch, data, scores, hits, gold, selected, state, domain, masked)
                reply = request(llm, PROMPT, info, "reading")
                feedback = {"packet": info, "response": reply.data, "ok": reply.ok}
                entry["feedback"] = digest(feedback)
                save_json(out / "feedback" / f"{i:02d}.json", feedback)
                known = {identity(s) for s in state["cards"].values()}
                for skill in parse(reply, domain, known):
                    state["cards"][f"v{len(state['cards'])+1:02d}"] = skill
            checkpoint(path, state)
            print(domain, i, len(batch), active, percent(totals[active], len(batch)),
                  selected, len(state["cards"]), flush=True)
    return state


def array_hash(values):
    import hashlib

    h = hashlib.sha256(str((values.dtype.str, values.shape)).encode())
    h.update(np.ascontiguousarray(values).view(np.uint8))
    return h.hexdigest()
