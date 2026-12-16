"""Induce two independently validated edits per stage from observed entries and displacements."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

PROMPT = """你是一个从历史医案中学习可执行阅读技能的冻结智能体。任务只恢复方书标签。不给临床建议。先提交排名才揭晓答案。你可以从每轮真实换入、挤出与反例中学习，不能记录特定病例或标签名。你只能操作已经圈定的48个候选。前五按front程序取，后十五从back程序依次跳过前五已选项。每一轮要独立为两段争取净命中。每次只在从未见过的后两窗里做准入，第一段按前五累计净增最高且两窗各不亏选择，然后在已选前五上对后段按前二十同样选择。新程序叠加到已通过的程序上。
阅读工具从已揭晓的历史病例中查表达和各标签共同出现的次数，扣除背景出现率，平滑后相加。正值支持、负值抑制。每条技能只读一种线索，一次可写四条不同提案。edge取各分句首末字和正文开头，shape读分句长度、标点和篇幅，link读间隔距离4到13的有序字对，distant读距离14至26的有序字对，seam读相邻三句范围内的首字和上下句边界，letter读独立的单字。权重front和back分别乘以该工具一个单位的增量，可取-0.75至1.5，0表示不改这一段。条件when作用于每个候选项，all允许所有，direct为原文支持较强的，indirect为主要靠共现或背景的，rare为历史频率低于4%的，common为其余，push只让正证据生效，brake只让负证据生效。按可迁移的换入和被挤掉的代价选条件。避免盲目重复给同一种线索加分。
探测比较的是现任基础上临时追加一个单位的效果。统计为[换入的正确个数,挤出的正确个数,净增]，按前五、前二十分开。样例里的进出记录按[名称,是否正确,直接或间接,稀有或常见]。选一个保守的提案、一个利用明显规律的提案、一个适用范围不同的提案和一个反方向或补偿漏项的提案。每条why简短说明适用条件和可检验的预期。只输出JSON对象 {"skills":[{"view":"工具名","when":"条件名","why":"依据","front":0.5,"back":1.0}]}。"""

UNIT = {"edge": .45, "shape": .45, "link": .18, "distant": .14, "seam": .36, "letter": .32}
GATES = ("all", "direct", "indirect", "common", "rare", "push", "brake")
ASK = (0, 2, 4)
ADOPT = (2, 4, 6)
PARTS = ("front", "back")


def single(view, strength=1.):
    return {"view": view, "when": "all", "front": strength, "back": strength, "why": "probe"}


PROBES = {"base": [], **{view: [single(view)] for view in UNIT},
          "together": [single(v) for v in ("edge", "shape", "link")],
          "half": [single(v, .5) for v in ("edge", "shape", "link")]}


def parse(response, stage):
    if not response.ok or not isinstance(response.data.get("skills"), list):
        return {}
    out, unique = {}, set()
    for c in response.data["skills"][:4]:
        if not isinstance(c, dict) or set(c) != {"view", "when", "why", *PARTS}:
            continue
        if not isinstance(c["view"], str) or c["view"] not in UNIT or c["when"] not in GATES:
            continue
        if not isinstance(c["why"], str) or not 0 < len(c["why"].strip()) <= 400:
            continue
        try:
            # A cached reply can have alphabetically ordered keys. Make the next prompt
            # independent of provider serialization, cache hits and training restarts.
            item = {"view": c["view"], "when": c["when"], "why": c["why"],
                    **{k: number(c[k], -.75, 1.5) for k in PARTS}}
        except (ValueError, TypeError, OverflowError):
            continue
        pair = (item["view"], item["when"], item["front"], item["back"])
        if pair in unique or not all(np.isfinite(pair[2:])) or not any(pair[2:]):
            continue
        unique.add(pair)
        out[f"p{stage}_{len(out)+1}"] = item
    return out


def direct(bank):
    return (bank["direct"] > 0) & (bank["direct"] >= 2*bank["extra"])


def shift(bank, card):
    value = bank[card["view"]]*UNIT[card["view"]]
    mask = {"all": True, "direct": direct(bank), "indirect": ~direct(bank),
            "rare": bank["prior"] < .04, "common": bank["prior"] >= .04, "push": value > 0,
            "brake": value < 0}[card["when"]]
    return value*mask


def scores(bank, library):
    values = {part: bank["score"].copy() for part in PARTS}
    for entry in library:
        for part, card in entry["rules"].items():
            values[part] += card[part]*shift(bank, card)
    return values


def sort_ids(bank, value):
    if not np.isfinite(value).all():
        raise ValueError("invalid ranking")
    return np.take_along_axis(bank["id"], np.argsort(-value, axis=1, kind="stable")[:, :20], axis=1)


def compose(front, back, invalid):
    first = front[:, :5]
    take = ~(first[:, :, None] == back[:, None, :]).any(1)
    selected = take & (take.cumsum(1) <= 15)
    answer = np.hstack((first, back[selected].reshape(len(back), 15)))
    answer[invalid] = -1
    return answer


def rank(bank, library):
    score = scores(bank, library)
    return compose(*(sort_ids(bank, score[k]) for k in PARTS), bank["invalid"])


def trials(bank, library, candidates):
    base = scores(bank, library)
    versions = {"_": [], **{k: [c] for k, c in candidates.items()},
                **{("view_"+v): c for v, c in PROBES.items() if c}}
    orders = {}
    for key, cards in versions.items():
        values = {k: v.copy() for k, v in base.items()}
        for card in cards:
            delta = shift(bank, card)
            for part in PARTS:
                values[part] += card[part]*delta
        orders[key] = [sort_ids(bank, values[k]) for k in PARTS]

    def simulate(a, b):
        return compose(orders[a][0], orders[b][1], bank["invalid"])

    options = ["_", *candidates]
    outputs = {f"{a}/{b}": simulate(a, b) for a in options for b in options}
    outputs.update({v: simulate("view_"+v, "view_"+v) for v in PROBES if v != "base"})
    outputs["base"] = rank(bank, [])
    return outputs


def choose(history, pending, stage):
    if len(history) != 2:
        raise ValueError("two future windows are required")
    selected = {}
    report = {}
    a = "_"
    for col, part in enumerate(PARTS):
        ref = a+"/_"
        trials = {}
        for key, candidate in pending.items():
            if not candidate[part]:
                continue
            name = key+"/_" if col == 0 else a+"/"+key
            trials[key] = [h["totals"][name][col]-h["totals"][ref][col] for h in history]
        report[part] = trials
        eligible = [k for k, d in trials.items() if min(d) >= 0 and sum(d) > 0]
        if eligible:
            best = max(eligible, key=lambda k: (sum(trials[k]), min(trials[k])))
            selected[part] = best
            if col == 0:
                a = best
    return {"stage": stage, "selected": selected, "rules": {p: pending[k] for p, k in selected.items()},
            "evidence": report}


def feedback(rows, env, output, history, adopted, proposals, hidden):
    fact = {"轮次": len(proposals)+1, "工具单位": UNIT, "可选条件": GATES, "此前自行提出": proposals}
    if hidden:
        return dict(fact, 说明="不给成绩、样例或通过信息。只凭操作定义提出有价值的技能。")
    tags = direct(env)
    current = output["_/_"]
    mapping = {h: j for j, h in enumerate(rows[0].vocabulary)}
    known = [{mapping[h] for h in c.herbs} for c in rows]
    report, examples = {}, {}
    for view in UNIT:
        new = output[view]
        report[view] = {}
        for depth in (5, 20):
            rec = {k: [0, 0, 0] for k in ("all", "direct", "indirect", "rare", "common")}
            for i, (old, changed) in enumerate(zip(current, new, strict=True)):
                if env["invalid"][i]:
                    continue
                result = []
                for direction, diff in enumerate((set(changed[:depth])-set(old[:depth]),
                                                  set(old[:depth])-set(changed[:depth]))):
                    details = []
                    for idx in sorted(diff):
                        j = int(np.flatnonzero(env["id"][i] == idx)[0])
                        roles = ("direct" if tags[i, j] else "indirect",
                                 "rare" if env["prior"][i, j] < .04 else "common")
                        ok = int(idx in known[i])
                        for field in ("all", *roles):
                            rec[field][direction] += ok
                        details.append([rows[i].vocabulary[idx], ok, *roles])
                    result.append(details)
                if depth == 5 and result[0]:
                    delta = sum(v[1] for v in result[0])-sum(v[1] for v in result[1])
                    if delta:
                        key = view+("+" if delta > 0 else "-")
                        examples.setdefault(key, [rows[i].text[:96], *result])
            for counts in rec.values():
                counts[2] = counts[0]-counts[1]
            report[view][str(depth)] = rec
    return dict(fact, 本窗行数=len(rows), 探测所用原版=history[-1]["active"],
                现有决策及后续两窗实测=adopted, 本窗相对原版的各项换位=report, 典型主治换入换出=examples)


def run(rows, bank, out: Path, client, *, hidden=False, stop=None):
    verify_split(rows, [])
    if not rows or not all(len(x) == len(rows) for x in bank.values()):
        raise ValueError("unaligned training rows")
    windows = schedule(rows, 8)
    cfg = {"source": digest(plan(rows)), "vocab": digest(rows[0].vocabulary), "windows": digest(windows),
           "bank": {k: array_hash(v) for k, v in bank.items()}, "hidden": hidden,
           "algorithm": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {
            "config": cfg, "history": [], "decisions": [], "pending": {}, "proposals": []}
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
                if i in ASK and digest(read_json(memo)) != history[i]["feedback"]:
                    raise ValueError("changed feedback")
                continue
            env = partial(bank, ids)
            pending = state["pending"]
            output = trials(env, decisions, pending)
            payload = {"plan": plan(group), "deployed": list(decisions), "pending": pending,
                       "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != payload:
                raise ValueError("cannot replace committed proposals")
            save_json(file, payload)
            targets, hits = reveal(group, output)
            item = {"n": len(group), "active": [d["selected"] for d in decisions], "targets": targets,
                    "submission": digest(payload), "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i in ADOPT:
                decisions.append(choose(history[-2:], pending, i//2))
                state["pending"] = {}
                print(out.name, "accepted", decisions[-1]["selected"], flush=True)
            if i in ASK:
                packet = feedback(group, env, output, history, decisions, proposals, hidden)
                response = request(client, PROMPT, packet, "slot_edits")
                evidence = {"packet": packet, "ok": response.ok, "data": response.data}
                save_json(memo, evidence)
                item["feedback"] = digest(evidence)
                cards = parse(response, len(proposals)+1)
                proposals.append(cards)
                state["pending"] = cards
            checkpoint(path, state)
    return state
