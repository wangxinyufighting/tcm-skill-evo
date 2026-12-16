"""Let a frozen agent replace whole reading programs after prospective case trials."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from . import slot_edits as ed
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

MODES = ("curves", "unit", "hidden")
VIEWS = tuple(ed.UNIT)
PROMPT = """你是从方书病例中自主学习阅读技能的冻结智能体。只研究标签复原，不提供诊疗建议。每次从已揭晓的换位成败、反例和此前的技能试验中归纳可迁移的做法，不得记病例或药名。原程序以历史标签频率P、原文短语的直接证据X和间接共现给48个候选排序。目标为逐行前五命中优先，兼顾前二十。独立提出四个完整替代技能，不能简单叠加到现任。每个需给出简短的可检验假设。未来两个未见窗口对现任实测，前五两窗各不亏、合计净增为正才有资格晋升，择16倍前五净增加前二十净增最高的正收益者。每两窗可更改一次。可以保留有用的旧做法，主动修正失败点。
六种工具都从已揭晓病例按各自表达与标签共现统计，扣除背景并平滑，正值支持负值反对。按以下固定顺序写六个乘数。edge分句首末字与开头，shape分句长度、标点与篇幅，link距离4至13有序字对，distant距离14至26有序字对，seam跨句首字和边界，letter单字。每个乘数-0.5到1.5，0禁用，1即完整一个探测单位，内部已归一化。至少启用一个。合成增量D为乘数与各工具证据乘积之和。若D与X符号相反，D再乘conflict（0至1.5，1不区分，0忽略冲突）。最终分数固定为原程序分数+D+prior*P。prior可取-0.3到0.5，0不变，正值补偿多路证据叠加导致常见标签失势。工具可能高度相关，不能把独立净增直接相加。
探测和技能成绩相对未修改原程序。三项分别是各窗口前五净增序列、前五累计净增、前二十累计净增。探测名@后为乘数。prior为单独调整背景。病例示例为[主治摘录,换入,换出]，每项为[标签,是否正确]。邀请四种不同做法，稳健组合、互补组合、冲突处理、针对失败或频率偏差的改进。只输出JSON对象 {"skills":[{"why":"一句可检验经验","weights":[六个数],"prior":数,"conflict":数}]}。"""


def card(weights, prior=0., conflict=1., why="probe"):
    return {"weights": list(weights), "prior": prior, "conflict": conflict, "why": why}


def probes():
    rules = {"base": card([0.]*6)}
    for i, view in enumerate(VIEWS):
        for strength in (.5, 1., 1.5):
            rules[f"{view}@{strength:g}"] = card([strength if i == j else 0. for j in range(6)])
    for prior in (-.15, .15, .3):
        rules[f"prior@{prior:g}"] = card([0.]*6, prior)
    for name, strength in (("together", 1.), ("half", .5)):
        rules[name] = card([strength]*3+[0.]*3)
    return rules


PROBES = probes()
FIXED = ["base", *(k+"@1" for k in VIEWS), "together", "half"]


def parse(reply, stage):
    cards, seen = {}, set()
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return cards
    for row in reply.data["skills"][:4]:
        if not isinstance(row, dict) or set(row) != {"weights", "prior", "conflict", "why"}:
            continue
        if not isinstance(row["weights"], list) or len(row["weights"]) != len(VIEWS):
            continue
        if not isinstance(row["why"], str) or not 0 < len(row["why"].strip()) <= 400:
            continue
        try:
            w = tuple(number(v, -.5, 1.5) for v in row["weights"])
            prior = number(row["prior"], -.3, .5)
            conflict = number(row["conflict"], 0., 1.5)
        except (ValueError, TypeError, OverflowError):
            continue
        key = w, prior, conflict
        if not any(w) or key in seen:
            continue
        seen.add(key)
        cards[f"r{stage}_{len(cards)+1}"] = card(w, prior, conflict, row["why"])
    return cards


def rank(bank, item):
    base = bank["score"].copy()
    delta = np.zeros_like(base)
    for k, weight in zip(VIEWS, item["weights"], strict=True):
        if weight:
            delta += bank[k]*ed.UNIT[k]*weight
    delta[delta*bank["direct"] < 0] *= item["conflict"]
    values = base+delta+bank["prior"]*item["prior"]
    ids = ed.sort_ids(bank, values)
    ids[bank["invalid"]] = -1
    return ids


def choose(history, candidates, incumbent):
    if len(history) != 2 or any(h["active"] != incumbent for h in history):
        raise ValueError("must face incumbent twice")
    trials = {}
    for k in candidates:
        front, tail = [[h["totals"][k][i]-h["totals"][incumbent][i] for h in history] for i in range(2)]
        trials[k] = {"front": front, "tail": tail, "value": 16*sum(front)+sum(tail)}
    choices = [k for k, t in trials.items()
               if min(t["front"]) >= 0 and sum(t["front"]) > 0 and t["value"] > 0]
    selected = max(choices, key=lambda k: (trials[k]["value"], min(trials[k]["front"])), default=incumbent)
    return {"incumbent": incumbent, "selected": selected, "trials": trials}


def examples(group, ranks, hits, keys):
    sample = {}
    for key in keys:
        dif = hits[key][:, 0]-hits["base"][:, 0]
        for s, sign in (("win", 1), ("loss", -1)):
            i = int(np.argmax(dif*sign))
            if dif[i]*sign <= 0:
                continue
            row = group[i]
            old, new = [set(ranks[k][i, :5]) for k in ("base", key)]

            def items(ids, case=row):
                return [[case.vocabulary[j], int(case.vocabulary[j] in case.herbs)] for j in sorted(ids)]

            sample[key+" "+s] = [row.text[:80], items(new-old), items(old-new)]
    return sample


def packet(mode, group, ranks, hits, history, decisions, proposals):
    fact = {"轮次": len(proposals)+1, "工具顺序": VIEWS, "此前自行提出": proposals}
    if mode == "hidden":
        return dict(fact, 说明="不给成绩、样例或通过信息。只凭操作定义提出可迁移的技能。")

    def record(k):
        net = [[h["totals"][k][j]-h["totals"]["base"][j] for h in history if k in h["totals"]]
               for j in range(2)]
        return [net[0], sum(net[0]), sum(net[1])]

    unit = [k+"@1" for k in VIEWS]
    options = unit if mode == "unit" else [k for k in PROBES if "@" in k]
    return dict(fact, 已揭晓各窗行数=[h["n"] for h in history], 各工具独立探测={k: record(k) for k in options},
                技能累计实测={k: record(k) for p in proposals for k in p}, 实际晋升=[d["selected"] for d in decisions],
                最近单单位换位=examples(group, ranks, hits, unit))


def run(rows, bank, out: Path, client, *, mode="curves", stop=None):
    verify_split(rows, [])
    if mode not in MODES or not rows or not all(len(x) == len(rows) for x in bank.values()):
        raise ValueError("wrong mode or unaligned cases")
    windows = schedule(rows, 8)
    cfg = {"source": digest(plan(rows)), "vocab": digest(rows[0].vocabulary), "windows": digest(windows),
           "bank": {k: array_hash(v) for k, v in bank.items()}, "mode": mode,
           "algorithm": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "decisions": [], "proposals": []}
        history, decisions, proposals = state["history"], state["decisions"], state["proposals"]
        if state["config"] != cfg or len(history) > len(windows):
            raise ValueError("changed learning protocol")
        for i, ids in enumerate(windows):
            if stop is not None and i >= stop:
                break
            group = [rows[j] for j in ids]
            file = out / "rollouts" / f"{i:02d}.json"
            memo = out / "feedback" / f"{i:02d}.json"
            if i < len(history):
                if digest(read_json(file)) != history[i]["submission"]:
                    raise ValueError("changed submission")
                if digest([(r.cid, r.herbs) for r in group]) != history[i]["targets"]:
                    raise ValueError("changed labels")
                if i in ed.ASK and digest(read_json(memo)) != history[i]["feedback"]:
                    raise ValueError("changed feedback")
                continue
            active = decisions[-1]["selected"] if decisions else "base"
            env = partial(bank, ids)
            programs = {**PROBES, **{k: c for batch in proposals for k, c in batch.items()}}
            output = {k: rank(env, c) for k, c in programs.items()}
            payload = {"plan": plan(group), "programs": programs, "active": active,
                       "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != payload:
                raise ValueError("changed uncommitted trial")
            save_json(file, payload)
            targets, hits = reveal(group, output)
            item = {"n": len(group), "active": active, "targets": targets, "submission": digest(payload),
                    "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i in ed.ADOPT:
                decisions.append(choose(history[-2:], proposals[-1], active))
            if i in ed.ASK:
                info = packet(mode, group, output, hits, history, decisions, proposals)
                reply = request(client, PROMPT, info, "compositions")
                evidence = {"packet": info, "ok": reply.ok, "data": reply.data}
                save_json(memo, evidence)
                item["feedback"] = digest(evidence)
                proposals.append(parse(reply, len(proposals)+1))
            checkpoint(path, state)
    return state
