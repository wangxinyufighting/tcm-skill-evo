"""Agent-written policies for a training history with incomplete vocabulary coverage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import compositions, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

PROMPT = """你从方书训练病例中编写补全证据的技能，只研究原始标签复原，不给诊疗建议。先前智能体已排出二十项。辅助历史只标了主任务811个标签中的753个，现在严格保持历史病例不变，按主任务标准重建其余58列的历史支持。它们不一定稀有。不能记忆病例、药名或标签ID。
一份技能指定三个系数w、一个条件when和一个池外成本cost。只有这58列可以调整，原池内保留原分，池外从主任务的初读分起步。三种可加读数已按旧程序缩放，依次为D（局部文字）、J（多片段联合支持）、B（辅助背景率）。D和J有正负。三个倍数均在0到2之间，全1是等同原有尺度。when为all、positive（D或J至少一个正）或agree（两者都正）。条件不满足时不改变池内分，也不引入池外项。cost取null表示只修订池内，或-0.10到0.40的数值表示允许池外项参与，池外分减去此值。
若有成绩，每项是相对原排序的前五净命中、前二十净命中、逐窗前五净命中。样例依次为训练原文、换入和挤出，1为命中。提案从下一窗才验证。只有后两窗前五分别不亏、合计改善且合计前二十不亏才可晋升。依次比较前五、前二十、较弱单窗前五。每轮提出四份不同完整程序，结合正反例和已有经验，未给反馈则按定义独立假设。只返回JSON {"skills":[{"w":[1,1,1],"when":"all","cost":0,"why":"一句可检验的假设"}]}。"""


def rule(d=1., j=1., b=1., when="all", cost=0., why="control"):
    return {"w": [d, j, b], "when": when, "cost": cost, "why": why}


PROBES = {"base": rule(0., 0., 0., cost=None), "inside": rule(cost=None), "full": rule(),
          "direct": rule(j=0.), "joint": rule(d=0.), "no_rate": rule(b=0.),
          "positive": rule(when="positive"), "agree": rule(when="agree"),
          "costly": rule(cost=.1), "main": rule(0., 0., 0.)}


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    result, seen = {}, set()
    for v in reply.data["skills"][:4]:
        if (not isinstance(v, dict) or set(v) != set(PROBES["full"]) or v["when"] not in ("all", "positive", "agree")
                or not isinstance(v["w"], list) or len(v["w"]) != 3 or not isinstance(v["why"], str)
                or not 1 <= len(v["why"].strip()) <= 400):
            continue
        try:
            w = [number(x, 0., 2.) for x in v["w"]]
            cost = None if v["cost"] is None else number(v["cost"], -.1, .4)
        except (ValueError, TypeError, OverflowError):
            continue
        key = (*w, v["when"], cost)
        if key not in seen:
            result[f"r{stage}_{len(result)+1}"] = rule(*w, v["when"], cost, v["why"])
            seen.add(key)
    return result


def rank(env, skill):
    ids, start = env["id"], env["score"]
    d, j, bg = env["direct"], env["joint"], env["bg"]
    a, b, q = skill["w"]
    active = {"all": np.ones_like(d, bool), "agree": (d > 0) & (j > 0),
              "positive": (d > 0) | (j > 0)}[skill["when"]]
    extra = np.where(active, a*d+b*j+q*bg, 0.)
    where = env["where"]
    inside = start + np.where(where >= 0, np.take_along_axis(extra, where, 1), 0.)
    if skill["cost"] is not None:
        r, s = np.nonzero(where >= 0)
        active[r, where[r, s]] = False
        outside = np.where(active, env["basic"]+extra-skill["cost"], -1e6)
        inside = np.hstack((inside, outside))
        ids = np.hstack((ids, env["new"]))
    out = slot_edits.sort_ids({"id": ids}, inside)
    out[env["repeat"]] = env["base"][env["repeat"]]
    out[env["invalid"]] = -1
    return out


def validate(rows, env):
    verify_split(rows, [])
    ids, new, w = (env[k] for k in ("id", "new", "where"))
    if (not rows or ids.shape != (len(rows), 20) or w.shape != ids.shape or len(new) != len(rows)
            or any(r.vocabulary != rows[0].vocabulary for r in rows) or env["repeat"].any()
            or not np.all(new == new[:1])):
        raise ValueError("invalid exercises")
    for cols in (ids, new):
        if (cols.dtype.kind not in "iu" or cols.min() < 0 or cols.max() >= len(rows[0].vocabulary)
                or np.any(np.diff(np.sort(cols, axis=1), axis=1) == 0)):
            raise ValueError("invalid candidates")
    idx = np.full(len(rows[0].vocabulary), -1, int)
    idx[new[0]] = np.arange(new.shape[1])
    if not np.array_equal(w, idx[ids]) or not np.array_equal(rank(env, PROBES["base"]), env["base"]):
        raise ValueError("wrong inherited policy")


def choose(history, proposals, current):
    if len(history) != 2 or any(item["active"] != current for item in history):
        raise ValueError("bad reference")
    trials, admitted = {}, {}
    for k in proposals:
        pair = [np.subtract(h["totals"][k], h["totals"][current]).tolist() for h in history]
        trials[k] = pair
        (p, x), (q, y) = pair
        if min(p, q) >= 0 and p+q > 0 and x+y >= 0:
            admitted[k] = (p+q, x+y, min(p, q))
    return {"incumbent": current, "trials": trials, "selected": max(admitted, key=admitted.get, default=current)}


def packet(mode, group, state, output, hits):
    data = {"轮次": len(state["offers"])+1, "探针": PROBES, "此前提案": state["offers"]}
    if mode == "hidden":
        return data
    results = {}
    for k in output:
        diffs = [np.subtract(h["totals"][k], h["totals"]["base"]) for h in state["history"] if k in h["totals"]]
        results[k] = [*np.sum(diffs, axis=0).tolist(), [int(d[0]) for d in diffs]]
    best = max(PROBES, key=lambda k: results[k][:2])
    samples = compositions.examples(group, output, hits, dict.fromkeys(("full", best)))
    return dict(data, 统计=results, 换位=samples, 历次晋升=[v["selected"] for v in state["decisions"]])

def run(rows, env, path, client, mode, *, stop=8):
    if mode not in ("shown", "hidden"):
        raise ValueError("unknown channel")
    validate(rows, env)
    windows = schedule(rows, 8)
    config = {"mode": mode, "windows": digest(windows), "rows": digest(plan(rows)),
              "vocab": digest(rows[0].vocabulary), "code": digest(Path(__file__).read_text(encoding="utf8")),
              "evidence": {k: array_hash(v) for k, v in env.items()}}
    with directory_lock(path):
        filename = path / "state.json"
        state = read_json(filename) if filename.exists() else {
            "config": config, "history": [], "offers": [], "decisions": []}
        log, offers, decisions = (state[k] for k in ("history", "offers", "decisions"))
        if (config != state["config"] or len(log) > 8 or len(offers) != sum(j < len(log) for j in (0, 2, 4))
                or len(decisions) != sum(j < len(log) for j in (2, 4, 6))):
            raise ValueError("changed course")
        for i, idx in enumerate(windows[:stop]):
            batch = [rows[j] for j in idx]
            current = "base" if i < 3 else decisions[(i-3)//2]["selected"]
            rules = {**PROBES, **{k: v for turn in offers[:min(3, (i+1)//2)] for k, v in turn.items()}}
            b = partial(env, idx)
            output = {k: rank(b, v) for k, v in rules.items()}
            record = {"plan": plan(batch), "active": current, "rules": rules,
                      "rankings": {k: values.tolist() for k, values in output.items()}}
            before = path / f"rollouts/{i:02d}.json"
            after = path / f"feedback/{i:02d}.json"
            if before.exists():
                if record != read_json(before):
                    raise ValueError("modified trial")
            elif i < len(log):
                raise ValueError("missing trial")
            else:
                atomic_text(before, json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            targets, hits = reveal(batch, output)
            entry = {"active": current, "n": len(batch), "submission": digest(record), "targets": targets,
                     "totals": {k: val.sum(0).tolist() for k, val in hits.items()}}
            if i < len(log):
                if i in (0, 2, 4):
                    entry["response"] = digest(read_json(after))
                if entry != log[i]:
                    raise ValueError("changed feedback")
                continue
            log.append(entry)
            if i in (2, 4, 6):
                decisions.append(choose(log[-2:], offers[i//2-1], current))
            if i in (0, 2, 4):
                data = packet(mode, batch, state, output, hits)
                reply = request(client, PROMPT, data, "coverage")
                record = {"prompt": data, "ok": reply.ok, "data": reply.data}
                checkpoint(after, record)
                entry["response"] = digest(record)
                offers.append(parse(reply, len(offers)+1))
            checkpoint(filename, state)
    return state
