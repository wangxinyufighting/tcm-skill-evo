"""A small grammar for differential readings. The agent sees matched examples only after disclosure."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .conditional import READS, STRENGTHS, VIEWS
from .recipes import number
from .renewal import rule

MODES = ("shown", "hidden")
PILOT = "within_single_20_-1.0"
GATES = ("all", "small", "large", "close", "far", "agree", "conflict")
TOOLS = tuple(f"{v}_{r}_{s}" for v in VIEWS for r in READS for s in STRENGTHS)
PROMPT = """从已揭晓的方书病例学习可迁移的原文鉴别技能，仅做离线标签排序。原程序给每例20项及支持分。你要从原文区分症状ID完全相同而参考标签不同的病例，改善前五命中。不能直接指定某个标签。
可用工具名为 范围_统计_收缩。只看本例主治中的1至5字连续片段，要求该片段在已揭晓的同症状组中有出现也有缺席。每个片段、候选的关联量为(片段和候选同现次数-片段频次乘候选背景概率)/(片段频次+收缩)。within只在同症状组计数，global在全部历史计数，difference为两者之差。统计peak是正峰值，valley是负谷值，mean是带符号的均值，single只取单字的正峰值。收缩取2或20。每条指令为[工具名,倍数,条件]，把工具值乘倍数加到原分，倍数取-3至3的非零数。已有排序可能已吸收某些线索，反向去重或正向增强都可以。条件all全部，small同症状历史少于50条，large其余，close第五六分差小于0.04，far其余，agree为同统计同收缩的within与global同号，conflict为其余（含至少一侧没有证据）。多条指令相加，重排前二十。
如有反馈，逐项表给出[累计净命中,累计病例区分净增,逐窗净命中]。区分净增是实际净增减去同症状组内随机重配后的预期净增。成对病例列出同症状下同一候选的正反例及证据。验收只看之后两窗，要求两窗实际净增均非负、合计为正，区分净增合计为正。尝试寻找可重复的组内规律，也可以修订原技能。无反馈时独立构思。只返回JSON，提出4种不同的完整方案，每种1至3条指令，why写一句可检验假设。格式 {"skills":[{"steps":[["within_mean_20",1,"close"]],"why":"假设"}]}。"""


def probes():
    return {"keep": rule(), **{f"{k}_{w}": rule((k, w, "all"))
                             for k in TOOLS for w in (-1., -.3, .3, 1., 3.)}}


def parse(answer, i):
    result, seen = {}, set()
    if not answer.ok or not isinstance(answer.data.get("skills"), list):
        return result
    for obj in answer.data["skills"][:4]:
        if (not isinstance(obj, dict) or set(obj) != {"steps", "why"} or not isinstance(obj["why"], str)
                or not 0 < len(obj["why"].strip()) <= 320 or not isinstance(obj["steps"], list)
                or not 1 <= len(obj["steps"]) <= 3):
            continue
        steps = []
        for command in obj["steps"]:
            if not isinstance(command, list) or len(command) != 3:
                break
            tool, weight, gate = command
            if tool not in TOOLS or gate not in GATES:
                break
            try:
                weight = number(weight, -3, 3)
            except (ValueError, TypeError, OverflowError):
                break
            if weight == 0:
                break
            steps.append((tool, weight, gate))
        key = tuple(sorted(steps))
        if len(steps) == len(obj["steps"]) and key not in seen:
            result[f"r{i}_{len(result)+1}"] = rule(*steps, why=obj["why"])
            seen.add(key)
    return result


def execute(bank, card, *, ablate=False):
    ids, scores = bank["new"], bank["confidence"]
    if not card["steps"]:
        return ids
    small = bank["n"] < 50
    close = (scores[:, 4:5]-scores[:, 5:6]) < .04
    total = scores.copy()
    for tool, weight, gate in card["steps"]:
        rest = tool.split("_", 1)[1]
        a, b = bank["within_"+rest], bank["global_"+rest]
        if ablate:
            a = b
        # Aggregate the per-phrase differences. Subtracting two peaks need not use the same phrase.
        values = (np.zeros_like(b) if tool.startswith("difference_") else b) if ablate else bank[tool]
        active = {"all": True, "small": small, "large": ~small, "close": close,
                  "far": ~close, "agree": a*b > 0, "conflict": a*b <= 0}
        total += weight*values*active[gate]
    order = np.argsort(-total, axis=1, kind="stable")
    return np.where(bank["repeat"][:, None], ids, np.take_along_axis(ids, order, 1))


def groups_for(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r.cues].append(i)
    return list(groups.values())


def assignment(rows, y, ranks, stats):
    marginal = np.zeros(y.shape, float)
    for pos in groups_for(rows):
        marginal[pos] = y[pos].mean(axis=0)
    result = {}
    for k, v in ranks.items():
        expected = np.take_along_axis(marginal, v[:, :5], 1)
        result[k] = float(np.where(v[:, :5] < 0, 0., expected).sum())
    return {k: [*stats[k], round(stats[k][2]-(val-result["keep"]), 9)] for k, val in result.items()}


def decide(history, candidates, current, *, paired=True):
    trials = {}
    good = {}
    for k in dict.fromkeys([current, "keep", *candidates]):
        gains = [row["stats"][k][2] for row in history[-2:]]
        specific = round(sum(row["stats"][k][3] for row in history[-2:]), 9)
        trials[k] = [*gains, specific]
        if min(gains) >= 0 and sum(gains) > 0 and (not paired or specific > 0):
            good[k] = (sum(gains), min(gains))
    best = max(good, key=good.get, default="keep")
    return {"prior": current, "trials": trials, "selected": best}
