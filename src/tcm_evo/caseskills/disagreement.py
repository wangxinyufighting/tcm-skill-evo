"""Learn when conflicting historical support warrants a swap in the top five."""
from __future__ import annotations

import math

import numpy as np

from . import disputes as d
from .recipes import number

PROMPT = """从训练病例自主学习修订前五的程序。只研究原方标签复原，不给诊疗建议，不记药名。已有排名，第五位可与第六到十三位之一互换。每条技能是1到3条有序指令，执行第一条满足全部条件的指令，否则保留原判。
指令格式[读法,宽差下限,中差下限,窄差下限,频率条件]。先按指定读法选出第六到十三位中历史支持最高的挑战者，三种差均为挑战者减原第五位的支持，必须同时达到下限。宽、中、窄分别按原文片段相似度的2、4、8次方汇总已揭晓训练标签，窄读法更集中于少数近似病例。读法可用broad宽、joint中、strict窄、mix宽和中均值。每个下限用-1到1的数，-1表示忽略，0表示至少不反对。频率条件any不限、up要求挑战者出现次数更多、down要求不更多。
若收到反馈，表格为各窗[修改例数,仅换入正确,仅原判正确,净增]。正负例给出主治、三差、频率方向、读法、净增。探针名带agree表示三差均非负，其余只要求所选读法达标。注意不同窗口可得出相反结论，先比较净增再考虑少数例子，设法防止错误提前。新技能在未来两个窗口分别对保留原判和现行程序验收。未给反馈时按工具含义独立构思。每次提出4份完整而互异的可检验规则，包括你认为最有把握的一份及利用不同分歧或一致特征的探索。只输出JSON对象 {"skills":[{"steps":[["joint",-1,0.2,0,"any"]],"why":"由病例归纳的假设"}]}。"""
MODES = ("shown", "hidden")
SOURCES = ("broad", "joint", "strict", "mix")


def skill(*steps, why="probe"):
    return {"steps": [list(s) for s in steps], "why": why}


def probes():
    result = {"keep": skill()}
    for i, name in enumerate(SOURCES[:3]):
        for cut in ((.05, .1, .2) if not i else (.1, .2, .3, .4)):
            for yes in (False, True):
                limits = [0. if yes else -1.]*3
                limits[i] = cut
                result[f"{name}{cut}"+("_agree" if yes else "")] = skill((name, *limits, "any"))
    return result


def parse(reply, stage):
    result, seen = {}, set()
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return result
    for record in reply.data["skills"][:4]:
        if (not isinstance(record, dict) or set(record) != {"steps", "why"}
                or not isinstance(record["why"], str) or not 1 <= len(record["why"].strip()) <= 320
                or not isinstance(record["steps"], list) or not 1 <= len(record["steps"]) <= 3):
            continue
        steps = []
        for item in record["steps"]:
            if not isinstance(item, list) or len(item) != 5:
                break
            v, a, b, c, check = item
            if v not in SOURCES or check not in ("any", "up", "down"):
                break
            try:
                steps.append((v, *(number(x, -1., 1.) for x in (a, b, c)), check))
            except (TypeError, ValueError, OverflowError):
                break
        if len(steps) == len(record["steps"]) and tuple(steps) not in seen:
            name = f"r{stage}_{len(result)+1}"
            result[name] = skill(*steps, why=record["why"])
            seen.add(tuple(steps))
    return result


def features(rows, bank):
    block = d.prepare(rows, bank)
    base = block.base
    old = base[:, 4]
    ii = np.arange(len(old))
    data = {"base": base, "valid": block.valid}
    for view in SOURCES:
        target = block.options["front"][view][0]
        data[view] = target
        data[view+"_gap"] = np.column_stack([bank[k][ii, target]-bank[k][ii, old] for k in ("p2", "p4", "p8")])
        data[view+"_up"] = block.counts[target] > block.counts[old]
    return data


def apply(env, rule):
    remaining = env["valid"].copy()
    out = env["base"].copy()
    for view, a, b, c, check in rule["steps"]:
        take = remaining & (env[view+"_gap"] >= np.array([a, b, c], np.float32)).all(axis=1)
        if check != "any":
            take &= env[view+"_up"] == (check == "up")
        ids = np.flatnonzero(take)
        target = env[view][ids]
        src = (out[ids, 5:13] == target[:, None]).argmax(1)+5
        out[ids, src], out[ids, 4] = out[ids, 4], target
        remaining[take] = False
    return out


def score(group, ranks):
    idx = {h: i for i, h in enumerate(group[0].vocabulary)}
    targets = [(r.cid, r.herbs) for r in group]
    truth = np.zeros((len(group), len(idx)), bool)
    for j, (_, labels) in enumerate(targets):
        truth[j, [idx[h] for h in labels]] = True
    hits = {k: np.where(v[:, 4] >= 0, truth[np.arange(len(group)), v[:, 4]], False).astype(np.int8)
            for k, v in ranks.items()}
    return targets, hits


def compare(ranks, hits, ref):
    result = {}
    for k, v in hits.items():
        delta = v-hits[ref]
        result[k] = [int((ranks[k][:, 4] != ranks[ref][:, 4]).sum()), int((delta > 0).sum()),
                     int((delta < 0).sum()), int(delta.sum())]
    return result


def credit(records):
    # One standard-error penalty for discordant pairs, used only as an admission heuristic.
    gain = sum(r[3] for r in records)
    return gain - math.sqrt(sum(r[1]+r[2] for r in records))


def choose(pair, offers, current):
    if len(pair) != 2 or any(h["active"] != current for h in pair):
        raise ValueError("incorrect prospective period")
    audits, eligible = {}, {}
    for k in offers:
        proof = {ref: [h[ref][k] for h in pair] for ref in ("baseline", "relative")}
        audits[k] = proof
        bound = min(credit(v) for v in proof.values())
        if bound > 0 and all(r[3] >= 0 for v in proof.values() for r in v):
            eligible[k] = (bound, sum(r[3] for r in proof["baseline"]))
    return {"active": current, "trials": audits, "selected": max(eligible, key=eligible.get, default=current)}
