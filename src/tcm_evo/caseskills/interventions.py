"""Compare full-list accounting to executing a condition as its own intervention."""
from __future__ import annotations

import copy
from pathlib import Path

from ..io import digest, directory_lock, read_json, save_json
from . import slot_edits as slots
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

ROLES = ("direct", "indirect", "rare", "common")
FIELD = "本窗相对原版的各项换位"


def contrasts(env, decisions):
    """Same deployment and multiplier as the all-candidate probe. Vary only the gate."""
    out = {}
    for view in slots.UNIT:
        for role in ROLES:
            rule = dict(slots.single(view), when=role)
            change = {"rules": {part: rule for part in slots.PARTS}}
            out[f"{view}/{role}"] = slots.rank(env, [*decisions, change])
    return out


def count(gold, before, after, depth):
    entered, displaced = 0, 0
    for ref, a, b in zip(gold, before, after, strict=True):
        old, new = set(a[:depth]), set(b[:depth])
        entered += len((new-old) & ref)
        displaced += len((old-new) & ref)
    return [entered, displaced, entered-displaced]


def corrected(packet, group, output):
    """Keep timing, key order, examples and instructions fixed. Change only the gated counts."""
    result = copy.deepcopy(packet)
    idx = {h: j for j, h in enumerate(group[0].vocabulary)}
    gold = [{idx[h] for h in c.herbs} for c in group]
    before = output["_/_"]
    for view in slots.UNIT:
        for k in (5, 20):
            item = result[FIELD][view][str(k)]
            if item["all"] != count(gold, before, output[view], k):
                raise ValueError("incorrect all-candidate accounting")
            for role in ROLES:
                item[role] = count(gold, before, output[f"{view}/{role}"], k)
    return result


def evidence(packet):
    return {v: {k: {g: value[2] for g, value in cell.items()}
                for k, cell in item.items()} for v, item in packet[FIELD].items()}


def run(rows, bank, out: Path, client, *, stop=None):
    """Mirror the frozen slot protocol. Persist every extra forecast in the same transaction."""
    verify_split(rows, [])
    if not rows or not all(len(x) == len(rows) for x in bank.values()):
        raise ValueError("unaligned training rows")
    windows = schedule(rows, 8)
    cfg = {"source": digest(plan(rows)), "vocab": digest(rows[0].vocabulary), "windows": digest(windows),
           "bank": {k: array_hash(v) for k, v in bank.items()}, "hidden": False,
           "algorithm": digest(Path(slots.__file__).read_text(encoding="utf8")),
           "contrast": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {
            "config": cfg, "history": [], "decisions": [], "pending": {}, "proposals": []}
        history, decisions, proposals = state["history"], state["decisions"], state["proposals"]
        if state["config"] != cfg or len(history) > 8:
            raise ValueError("changed contrast protocol")
        for i, ids in enumerate(windows):
            if stop is not None and i >= stop:
                break
            group = [rows[j] for j in ids]
            file = out / "rollouts" / f"{i:02d}.json"
            memo = out / "feedback" / f"{i:02d}.json"
            if i < len(history):
                if digest(read_json(file)) != history[i]["submission"]:
                    raise ValueError("changed forecasts")
                if digest([(r.cid, r.herbs) for r in group]) != history[i]["targets"]:
                    raise ValueError("changed outcomes")
                if i in slots.ASK and digest(read_json(memo)) != history[i]["feedback"]:
                    raise ValueError("changed feedback")
                continue
            env = partial(bank, ids)
            pending = state["pending"]
            output = slots.trials(env, decisions, pending)
            if i in slots.ASK:
                output.update(contrasts(env, decisions))
            payload = {"plan": plan(group), "deployed": list(decisions), "pending": pending,
                       "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != payload:
                raise ValueError("cannot replace committed predictions")
            save_json(file, payload)
            targets, hits = reveal(group, output)
            item = {"n": len(group), "active": [d["selected"] for d in decisions], "targets": targets,
                    "submission": digest(payload), "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i in slots.ADOPT:
                decisions.append(slots.choose(history[-2:], pending, i//2))
                state["pending"] = {}
            if i in slots.ASK:
                old = slots.feedback(group, env, output, history, decisions, proposals, False)
                packet = corrected(old, group, output)
                item["comparison"] = {"accounting": evidence(old), "execution": evidence(packet)}
                response = request(client, slots.PROMPT, packet, "slot_edits")
                record = {"packet": packet, "ok": response.ok, "data": response.data}
                save_json(memo, record)
                item["feedback"] = digest(record)
                state["pending"] = slots.parse(response, len(proposals)+1)
                proposals.append(state["pending"])
            checkpoint(path, state)
        return state
