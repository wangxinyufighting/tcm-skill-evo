"""A frozen agent can rewrite how past candidate encounters change a current decision."""
from __future__ import annotations

import numpy as np

from .encounters import reorder
from .recipes import number

MODES = ("shown", "hidden")
READS = ("item", "rival", "duel", "pairs", "joint", "relative", "team")
TOOLS = tuple(name+suffix for name in READS for suffix in ("10", "20"))
GATES = ("all", "head", "mid", "rest", "outside", "inside", "positive", "negative", "close", "wide")
PROMPT = """你是方书标签复现研究智能体。根据先前训练病例的成功和失败，学习在候选竞争时读历史的技能。每轮写4个可执行完整技能。执行器固定20个候选，按已有名次的支持分加上技能修正后重排，目标为后续病例逐行前五命中增长。
工具名为读法加10或20。仅在过去曾排进前10或20时积累经验。每个项记实际命中指示值减去所在名次的平均命中，再减去这张榜的平均误差。后缀10累计误差除以出现次数加10，后缀20分母为出现次数加100。读法item读该项自己的误差。其他工具查曾经同时进入榜单的项对，在当前前10中找见证者，分别查历史后取平均。rival只用另一侧的见证者（前五看6至10，后面看前五），读该项在这些见证者也出现时的误差。joint用前10里所有其他项。duel与pairs分别按rival和joint选见证者，再减去见证者在二者同榜时的误差。relative和team按rival和joint选见证者，累加前先扣除该项自己的item背景。
每条可写0至3步[工具名,倍数,条件]，每步独立算，满足条件即加上读数乘倍数。倍数为-6至6非零数。条件all全部，head训练频次前20，mid第21至100，rest其余，inside当前前五，outside其余，positive或negative该步读数正或负，close或wide当前第五与第六支持差小于0.04或其余。零步表示保持原判。
若有反馈，每行依次为前五换入命中、换出命中、净增、分窗净增。附若干同一次换位的成败，含原文片段和换入换出的标签、频次档与历史响应。工具名斜杠后表示固定倍数。请依据跨窗稳定性和具体成败，修订做法或提出互补假设。若没有反馈则独立思考。只返回JSON {"skills":[{"steps":[["joint20",1.2,"mid"]],"why":"一句话理由"}]}。"""
PILOT = "rival20/3"


def rule(*steps, why="fixed"):
    return {"steps": [list(v) for v in steps], "why": why}


def fixed():
    return {"keep": rule(), **{f"{k}/{amount}": rule([k, amount, "all"])
                              for k in TOOLS for amount in (1, 3)}}


def parse(result, stage):
    proposed, seen = {}, set()
    if not result.ok or not isinstance(result.data.get("skills"), list):
        return proposed
    for item in result.data["skills"][:4]:
        if (not isinstance(item, dict) or set(item) != {"why", "steps"} or not isinstance(item["why"], str)
                or not 0 < len(item["why"].strip()) < 280 or not isinstance(item["steps"], list)
                or len(item["steps"]) > 3):
            continue
        steps = []
        for s in item["steps"]:
            if not isinstance(s, list) or len(s) != 3 or s[0] not in TOOLS or s[2] not in GATES:
                break
            try:
                value = number(s[1], -6., 6.)
            except (TypeError, ValueError, OverflowError):
                break
            if not value:
                break
            steps.append((s[0], value, s[2]))
        key = tuple(sorted(steps))
        if len(steps) == len(item["steps"]) and key not in seen:
            seen.add(key)
            proposed[f"s{stage}_{len(proposed)+1}"] = rule(*steps, why=item["why"])
    return proposed


def evidence(memory, rows, data, frequency):
    ids, score = data["new"], data["confidence"]
    signals = {}
    for depth, shrink in ((10, 10), (20, 100)):
        features = memory.read(rows, ids, depth, shrink)
        signals.update({k+str(depth): features[k] for k in READS})
    close = score[:, 4:5]-score[:, 5:6] < .04
    inside = np.arange(20)[None, :] < 5
    groups = frequency[ids]
    masks = {"all": True, "close": close, "wide": ~close, "head": groups == 0, "mid": groups == 1,
             "rest": groups == 2, "inside": inside, "outside": ~inside}
    return data, signals, masks


def execute(view, program, *, no_pairs=False, plain=False):
    data, signals, masks = view
    score = data["confidence"]
    delta = np.zeros_like(score)
    for name, scale, gate in program["steps"]:
        value = signals["item"+name[-2:] if no_pairs else name]
        if plain:
            mask = True
        elif gate in ("positive", "negative"):
            mask = value > 0 if gate == "positive" else value < 0
        else:
            mask = masks[gate]
        delta += value*scale*mask
    return reorder(data["new"], score, delta, data["repeat"])


def offers(batches):
    return {k: v for group in batches for k, v in group.items()}


def choose(history, candidates):
    trials = {}
    for k in dict.fromkeys(["keep", *candidates]):
        prior = [x["stats"][k] for x in history if k in x["stats"]]
        w = [a[2] for a in prior]
        if len(w) < 2:
            continue
        noise = sum(a[0]+a[1] for a in prior)
        score = (sum(w)-.5*noise**.5)/(2+len(w)) if 2*sum(v >= 0 for v in w) >= len(w) else 0.
        trials[k] = {"windows": w, "moved_hits": noise, "score": score}
    return {"selected": max(trials, key=lambda k: trials[k]["score"], default="keep"), "trials": trials}


def packet(mode, history, proposals, choices):
    payload = {"轮次": len(proposals)+1, "先前提案": proposals}
    if mode == "hidden":
        return payload
    table = {}
    for k in history[-1]["stats"]:
        values = [row["stats"][k] for row in history if k in row["stats"]]
        table[k] = [*map(sum, zip(*values, strict=True)), [row[2] for row in values]]
    payload.update({"旧决定": [a["selected"] for a in choices], "考核": table,
                    "举例": history[-1]["examples"]})
    return payload


def examples(rows, view, rank, y):
    data, signals, masks = view
    found, records = [0, 0], []
    for i, row in enumerate(rows):
        base = data["new"][i]
        added, lost = set(rank[i, :5])-set(base[:5]), set(base[:5])-set(rank[i, :5])
        if len(added) != 1:
            continue
        a, b = int(added.pop()), int(lost.pop())
        if y[i, a] == y[i, b] or found[int(y[i, a])] >= 3:
            continue
        found[int(y[i, a])] += 1

        def read(j, base=base, i=i, row=row):
            at = int(np.flatnonzero(base == j)[0])
            level = next(g for g in ("head", "mid", "rest") if masks[g][i, at])
            return [row.vocabulary[j], level, {k: round(float(signals[k][i, at]), 4)
                                               for k in ("item20", "rival20", "duel10")}]

        records.append({"原文": row.text[:65], "换入": read(a), "换出": read(b), "净增": int(y[i, a])-int(y[i, b])})
        if min(found) == 3:
            break
    return records
