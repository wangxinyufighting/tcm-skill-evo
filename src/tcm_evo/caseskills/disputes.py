"""Induce independent case-triggered challenges to a prior agent's ranked label set."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .recipes import number

LANES = ("front", "general", "rare")
VIEWS = ("broad", "joint", "strict", "mix")
GATES = ("any", "both", "unusual")
SLOTS = {"front": 4, "general": 19, "rare": 18}
CUTS = {"front": (.2, .3, .4), "general": (0., .1, .2), "rare": (.05, .1, .2)}
PROMPT = """你是从方书训练病例中自学纠错技能的智能体。只研究数据集标签复原。不能给诊疗建议或记忆药名。已有程序给出了前二十。在新病例上每条技能只处理一个位置。
front在第6至13位中挑一个挑战第5位，成功则互换。general从二十项以外且主训练出现超过10次的标签挑战第20位。rare从二十项以外且主训练出现1至10次的标签挑战第19位。三处不重合，分别验收。
给定某种读法，在允许的候选中选支持得分最高者。差距=挑战者支持减被替换者支持，达到门槛才动。broad、joint、strict分别对文字片段匹配度取二、四、八次方，汇总已揭晓历史的标签。mix为前两者平均。门槛在0到1之间。附加检查any不限制，both要求broad和joint的差距也都非负，unusual要求挑战者的主训练出现次数少于被替换者。
每条技能包含一到三项指令，格式[读法,差距门槛,附加检查,触发词数组]。按顺序采用第一项满足全部条件的指令，无合适指令时不改。触发词为空表示所有主治，否则主治包含任一词才可用。每组至多5词，每词1至5字符，可用标点。可以先写针对特定表述的操作，其后是默认操作。请据输赢对照和漏检情况自主归纳可迁移的辨别条件，尤其考虑不同文字表述下是否应换入、哪些错例应保留原判。不给反馈时依据工具定义独立构思。
若看到反馈，表中每项为[总触发次数,正确换入,正确挤出,净命中,各窗净命中]，样例按主治、换入、换出、各自是否命中。每份新技能在未来两窗分别不亏、合计增加才能替换。每类各写三份完整技能，第一份尽量复现有证据的强选择，另两份针对不同得失。只返回JSON {"skills":[{"lane":"front或general或rare","steps":[["joint",0.25,"any",[]]],"why":"简述一个可检验假设"}]}，共九份，禁止其他字段。"""


def policy(*steps, why="probe"):
    return {"steps": [list(item) for item in steps], "why": why}


def probes(lane):
    return {"keep": policy(), **{f"{v}_{cut}": policy((v, cut, "any", [])) for v in VIEWS for cut in CUTS[lane]}}


# Training-only pilots were originally tested one at a time. These controls coexist at distinct positions.
PILOT = {"front": policy(("joint", .3, "any", [])), "general": policy(("mix", 0., "any", [])),
         "rare": policy(("joint", .1, "any", []))}


def parse(reply, stage, vocab):
    offers = {lane: {} for lane in LANES}
    seen = {lane: set() for lane in LANES}
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return offers
    for item in reply.data["skills"][:9]:
        if (not isinstance(item, dict) or set(item) != {"lane", "steps", "why"} or item["lane"] not in LANES
                or not isinstance(item["why"], str) or not 0 < len(item["why"].strip()) <= 320
                or not isinstance(item["steps"], list) or not 1 <= len(item["steps"]) <= 3):
            continue
        lane = item["lane"]
        if len(offers[lane]) == 3:
            continue
        steps = []
        for step in item["steps"]:
            if not isinstance(step, list) or len(step) != 4:
                break
            view, threshold, gate, cues = step
            if (view not in VIEWS or gate not in GATES or not isinstance(cues, list) or len(cues) > 5
                    or any(not isinstance(t, str) or not 0 < len(t) <= 5 or t != t.strip() or t in vocab
                           for t in cues)):
                break
            try:
                threshold = number(threshold, 0., 1.)
            except (ValueError, TypeError, OverflowError):
                break
            steps.append((view, threshold, gate, tuple(sorted(set(cues)))))
        key = tuple(steps)
        if len(steps) != len(item["steps"]) or key in seen[lane]:
            continue
        seen[lane].add(key)
        name = f"r{stage}_{len(offers[lane])+1}"
        offers[lane][name] = policy(*[(v, t, g, list(c)) for v, t, g, c in steps], why=item["why"])
    return offers


@dataclass
class Actions:
    base: np.ndarray
    options: dict
    texts: list[str]
    counts: np.ndarray
    valid: np.ndarray

    def recipe(self, lane, rule, *, unconditional=False):
        seat = SLOTS[lane]
        chosen = self.base[:, seat].copy()
        remaining = self.valid.copy()
        for view, threshold, gate, cues in rule["steps"]:
            target, gap, both, available = self.options[lane][view]
            active = remaining & available & (gap >= threshold)
            if gate == "both":
                active &= both
            if gate == "unusual":
                active &= self.counts[target] < self.counts[self.base[:, seat]]
            if cues and not unconditional:
                active &= np.fromiter((any(t in text for t in cues) for text in self.texts), dtype=bool)
            chosen[active] = target[active]
            remaining[active] = False
        return chosen

    def combine(self, changes):
        out = self.base.copy()
        for lane, chosen in changes.items():
            seat = SLOTS[lane]
            if lane == "front":
                ii = np.flatnonzero(self.base[:, seat] != chosen)
                source = np.argmax(self.base[ii, 5:13] == chosen[ii, None], 1)+5
                out[ii, source] = self.base[ii, seat]
            out[:, seat] = chosen
        return out

    def positions(self, pos):
        return Actions(self.base[pos], {k: {v: tuple(a[pos] for a in fields) for v, fields in bank.items()}
                                        for k, bank in self.options.items()},
                       [self.texts[j] for j in pos], self.counts, self.valid[pos])


def prepare(rows, bank):
    if not rows:
        raise ValueError("empty queries")
    base = bank["base"]
    m = len(rows[0].vocabulary)
    counts = bank["counts"]
    if (any(c.vocabulary != rows[0].vocabulary for c in rows) or base.shape != (len(rows), 20)
            or base.dtype.kind not in "iu" or counts.shape != (m,) or (counts < 0).any()
            or bank["repeat"].shape != (len(rows),) or bank["repeat"].dtype.kind != "b"):
        raise ValueError("invalid list or split")
    ok = ~np.all(base == -1, axis=1)
    if ((base[ok] < 0).any() or (base >= m).any()
            or (np.diff(np.sort(base[ok], axis=1), axis=1) == 0).any()):
        raise ValueError("invalid parent rankings")
    at = np.arange(len(rows))
    views = {"broad": bank["p2"], "joint": bank["p4"], "strict": bank["p8"], "mix": .5*(bank["p2"]+bank["p4"])}
    if any(v.shape != (len(rows), m) or not np.isfinite(v).all() for v in views.values()):
        raise ValueError("malformed evidence")
    pool = np.ones(views["mix"].shape, bool)
    np.put_along_axis(pool, base, False, axis=1)
    options = {k: {} for k in LANES}
    for lane, seat in SLOTS.items():
        outside = pool & ((counts > 10) if lane == "general" else ((counts >= 1) & (counts <= 10)))
        old = base[:, seat]
        for name, view in views.items():
            if lane == "front":
                idx = np.take_along_axis(view, base[:, 5:13], 1).argmax(1)+5
                target, available = base[at, idx], ok
            else:
                target = np.argmax(np.where(outside, view, -np.inf), 1)
                available = outside.any(axis=1)
            gap = view[at, target]-view[at, old]
            both = (bank["p2"][at, target] >= bank["p2"][at, old]) & (bank["p4"][at, target] >= bank["p4"][at, old])
            options[lane][name] = (target.astype(np.int16), gap, both, available)
    return Actions(base, options, [r.text for r in rows], counts, ok & ~bank["repeat"])
