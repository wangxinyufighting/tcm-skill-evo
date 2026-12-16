"""Safe language for composing case-reading procedures. Does not evaluate model code."""
from __future__ import annotations

import math
from functools import reduce

import numpy as np

from ..io import digest
from .credit import route
from .readings import MODES

PROMPT = """你是用病例积累和修改可执行技能的冻结智能体。仅预测古籍药名的原始标签，任务不涉及医疗建议。每次交卷后才知道真值。你正在学习如何阅读主治和采用过往经验。当前程序已在固定的历史病例上建立统计，你可以修改它的行为。不要背药名或个案。下一窗将用同一份证据、同一份你的无技能草稿、同一批新病例检验所有程序。
每行的前五命中数除以五是主指标R5，R20同理。M5是每个有序症状组内任选一张命中最多的参考方计算的P@5。每例始终只提交一套排名。M5偏好一组能共同出现的药，过分依赖它会损害逐行表现。每次只更新一个技能，结果中所有分差按百分点表示。
从分项实验、成败、前期提案和已通过技能归纳三个不同的可执行程序。第一条修正上一版损害最明显的环节。第二条组合能互相补充的阅读方法。第三条寻找不同的适用场景或推翻前面的解释。允许保留母版的部分设置。每条提出一条关于什么条件下采取什么动作的可迁移经验，并引用给出的事实支持。程序规范如下。
read 是对象，键取自提供的阅读方法名，值为1到20的整数票数，不用的键省略。自定若干阅读方法。每种都先用已揭晓过的主治片段计算某标签相对历史背景的增减量，平滑并核对了同例其他片段已经解释的贡献。span读1至4个连续字，gap读距离在1到3之间的有序字对，half把前半和后半的1至3字片段分别统计。original只用旧症状表内病例，outside只用没有症状词的原文，pooled是两本合并记账。系统把read的票数归一化，对增减量和对应背景率分别加权得到X和P，票数之和不影响结果。
focus 从 all、brief、rich 选一个。all 即照上述读取。另两者表示优先将本技能用于对应的简述或详述，其他情况退回起点程序。cut 为匹配的连续片段数量界限，1到120的整数，all时填0。小于等于界限为简述。
gain 为原文增减量强度0.5到2，power 为低背景补偿指数-0.2到0.6。draft 和 first 在0到0.25。每个候选标签的分数为 P + gain * X * (0.13/(P+0.03))**power + draft * 草稿线性名次分 + first * 草稿倒数名次分。线性名次分由第一名的1降到第二十名的0.05，未上榜两项为0。
group 是额外的同症经验。kind 从 off、average、conditioned 中选一项。average 使用与当前有序症状组完全相同的历史病例的标签出现率，conditioned 还依照那些病例命中了多少个起点程序前五候选来加权。两种都已回缩，均不取回原方。若组出现过N次则加 amount*N/(N+shrink) 乘该出现率。amount 为0到2，shrink 为1到500的整数。当没有症状词时只能选off，off 时填0和1。不能使用其他行的待测输入或答案。
只返回JSON对象 {"skills":[{"lesson":"经验与实测依据","read":{"阅读方法名":票数},"focus":"all","cut":0,"gain":实数,"power":实数,"draft":实数,"first":实数,"group":{"kind":"off","amount":0,"shrink":1}}]}。"""


def methods(domain):
    books = {"original": ("original",), "extended": ("original", "pooled", "outside"),
             "unmapped": ("original", "pooled", "outside")}[domain]
    return [f"{book}_{mode}" for book in books for mode in MODES]


def number(value, lo, hi, *, integer=False):
    if type(value) not in ((int,) if integer else (int, float)) or not lo <= value <= hi:
        raise ValueError("unsafe parameter")
    return int(value) if integer else float(value)


def parse_skill(data, domain):
    if set(data) != {"lesson", "read", "focus", "cut", "gain", "power", "draft", "first", "group"}:
        raise ValueError("unexpected fields")
    lesson, weights, scope, g = data["lesson"], data["read"], data["focus"], data["group"]
    if not isinstance(lesson, str) or not 1 <= len(lesson.strip()) <= 400:
        raise ValueError("expected an empirical lesson")
    if not isinstance(weights, dict) or not weights or not set(weights) <= set(methods(domain)):
        raise ValueError("unknown or empty reading")
    votes = {key: number(weights[key], 1, 20, integer=True) for key in sorted(weights)}
    divisor = reduce(math.gcd, votes.values())
    if scope not in {"all", "brief", "rich"}:
        raise ValueError("unknown focus")
    cut = number(data["cut"], 0 if scope == "all" else 1, 0 if scope == "all" else 120, integer=True)
    if set(g) != {"kind", "amount", "shrink"} or g["kind"] not in {"average", "conditioned", "off"}:
        raise ValueError("unknown group mode")
    amount, shrink = number(g["amount"], 0, 2), number(g["shrink"], 1, 500, integer=True)
    kind = g["kind"]
    if (domain == "unmapped" and kind != "off") or (kind == "off" and amount):
        raise ValueError("inapplicable group action")
    group = {"kind": kind, "amount": amount, "shrink": shrink} if amount else off()
    return {"lesson": lesson.strip(), "read": {k: n//divisor for k, n in votes.items()},
            "focus": scope, "cut": cut, "gain": number(data["gain"], .5, 2),
            "power": number(data["power"], -.2, .6), "draft": number(data["draft"], 0, .25),
            "first": number(data["first"], 0, .25), "group": group}


def off():
    return {"kind": "off", "amount": 0., "shrink": 1}


def identity(skill):
    return digest({k: v for k, v in skill.items() if k != "lesson"})


def parse(reply, domain, known):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    cards = []
    for item in reply.data["skills"][:3]:
        try:
            skill = parse_skill(item, domain)
        except (KeyError, ValueError, TypeError):
            continue
        key = identity(skill)
        if key not in known:
            known.add(key)
            cards.append(skill)
    return cards


def starter(env, rule):
    return route(rule, {"P": env["original_prior"], "Q": env["original_span"],
                        "W": env["original_width"], "D": env["linear"], "R": env["reciprocal"]})


def score(env, skill, *, group=True, draft=True):
    if skill is None:
        return env["start"]
    votes = skill["read"]
    total = sum(votes.values())
    p = sum(env[name.split("_")[0]+"_prior"] * (n/total) for name, n in votes.items())
    x = sum(env[name] * (n/total) for name, n in votes.items())
    result = p + skill["gain"]*x*(.13/(p+.03))**skill["power"]
    if draft:
        result += skill["draft"]*env["linear"] + skill["first"]*env["reciprocal"]
    g = skill["group"]
    if group and g["kind"] != "off":
        support = env["support"]
        result += g["amount"]*support/(support+g["shrink"])*env[g["kind"]]
    if skill["focus"] != "all":
        applicable = (env["original_width"] <= skill["cut"]) == (skill["focus"] == "brief")
        result = np.where(applicable, result, env["start"])
    return result


def forecast(env, skill, **kwargs):
    result = score(env, skill, **kwargs)
    if not np.isfinite(result).all():
        raise ValueError("unstable rank")
    order = np.argsort(-result, kind="stable")[:, :20]
    return [[] if invalid else row.tolist() for row, invalid in zip(order, env["invalid"], strict=True)]


def fixed(votes, *, kind="off", amount=0., shrink=1):
    return {"read": votes, "focus": "all", "cut": 0, "gain": 1.2, "power": .32, "draft": .09,
            "first": .035, "group": {"kind": kind, "amount": amount, "shrink": shrink}}


def controls(domain):
    same = {"original_span": 1}
    combined = {"original_span": 1, "pooled_span": 1}
    primary = same if domain == "original" else combined
    even = {name: 1 for name in methods(domain)}
    chosen = ({"original_span": 1, "original_gap": 1} if domain == "original" else
              {"original_span": 1, "original_gap": 1, "pooled_span": 1, "pooled_gap": 1})
    arms = {"original_static": fixed(same), "uniform": fixed(even),
            "matched_static": fixed(primary), "two_views": fixed(chosen)}
    if domain != "original":
        arms["pool_static"] = fixed({"pooled_span": 1})
    if domain == "unmapped":
        arms["outside_static"] = fixed({"outside_span": 1})
    else:
        arms["joint_static"] = fixed(chosen, kind="conditioned", amount=.8, shrink=40)
    return arms
