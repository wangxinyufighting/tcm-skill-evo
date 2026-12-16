"""Let the agent learn how much historical support to retain when indications recur."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from . import compositions, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

ASK = (0, 2)
ADOPT = (2, 4)
MODES = ("shown", "hidden")
BANDS = ("one", "few", "many")
PROMPT = """你是从历史方书练习中持续学习阅读技能的智能体，权重不变。只恢复标签，不提供医疗建议。现在专门学习同一段主治在历史中已经出现过时，如何判断该信多少。多个历史病例可有相同主治，正确项可能复用也可能不同，不要背药名。此前已有一个普通程序。你可以为有一张已知方(one)、二到三种不同方(few)、至少四种不同方(many)的情况写不同技能。其余病例绝不改变。
现有程序分成基础分S(原文及共现)和高阶匹配增量J(多处匹配共同投票)。另有可用增量M，计算方法同J，仅在高阶投票中屏蔽同一主治的历史行，背景与原文基础分保留。U表示同文历史中该候选出现的处方比例，按不同的方等权，P是全历史背景频率。每个分支写四个数[保留,屏蔽,同文,背景]，最终得分=S+保留*J+屏蔽*M+同文*U+背景*P。前两个系数各0到1.4，后两个分别-0.24到0.24和-0.5到0.5。原程序为[1,0,0,0]，仅用基础分为[0,0,0,0]，只屏蔽同文的高阶投票为[0,1,0,0]。同文为负表示少信，正表示多信。
探测都是相对原程序的成绩，按全部、one、few、many给[前五净命中,前二十净命中]。例子为[主治,换入及正误,换出及正误]。以逐行前五为主，兼顾前二十，不为只增少数一例而激进地改动。你有两次反思，每次提出四套完整的替代方案，包括保守方案、按经验修正的分支、不同证据组合及反例驱动的做法。只能在接下来两窗与现任配对比较，两窗前五各不亏，总前五严格提升且16倍前五净增加前二十净增为正，选择综合收益最高者替换现任。只输出JSON对象 {"skills":[{"why":"一句可检验的经验","one":[四个数],"few":[四个数],"many":[四个数]}]}。"""


def uniform(values):
    return {"why": "probe", **{k: list(values) for k in BANDS}}


PROBES = {"base": uniform([1., 0., 0., 0.]), "reset": uniform([0., 0., 0., 0.]),
          "mask": uniform([0., 1., 0., 0.]), "half": uniform([.5, 0., 0., 0.]),
          "blend": uniform([.5, .5, 0., 0.]), "minus": uniform([1., 0., -.12, 0.]),
          "plus": uniform([1., 0., .12, 0.]), "prior": uniform([0., 0., 0., .3]),
          "soft": uniform([0., 1., -.06, 0.]), "repeat": uniform([0., 1., .06, 0.])}


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    result, seen = {}, set()
    for obj in reply.data["skills"][:4]:
        if not isinstance(obj, dict) or set(obj) != {"why", *BANDS}:
            continue
        if not isinstance(obj["why"], str) or not 0 < len(obj["why"].strip()) <= 400:
            continue
        entry = {"why": obj["why"]}
        try:
            for k in BANDS:
                if not isinstance(obj[k], list):
                    raise TypeError("wrong instruction")
                a, b, c, d = obj[k]
                entry[k] = [number(a, 0., 1.4), number(b, 0., 1.4), number(c, -.24, .24), number(d, -.5, .5)]
        except (ValueError, TypeError, OverflowError):
            continue
        key = tuple(tuple(entry[k]) for k in BANDS)
        if key not in seen:
            result[f"r{stage}_{len(result)+1}"] = entry
            seen.add(key)
    return result


def bands(bank):
    n = bank["distinct"].ravel()
    return {"one": n == 1, "few": (n >= 2) & (n < 4), "many": n >= 4}


def rank(bank, skill):
    scores = bank["current"].copy()
    for k, mask in bands(bank).items():
        a, b, u, p = skill[k]
        if not mask.any() or (a, b, u, p) == (1., 0., 0., 0.):
            continue
        initial = bank["start"][mask]
        scores[mask] = (initial+a*(bank["current"][mask]-initial)+b*(bank["masked"][mask]-initial)
                        + u*bank["unique"][mask]+p*bank["prior"][mask])
    ids = slot_edits.sort_ids(bank, scores)
    ids[bank["invalid"]] = -1
    return ids


def effects(env, hits):
    masks = bands(env)
    result = {}
    for k, values in hits.items():
        delta = values-hits["base"]
        result[k] = [delta.sum(0).tolist(), *[delta[mask].sum(0).tolist() for mask in masks.values()]]
    return result


def feedback(mode, rows, output, hits, history, decisions, offers):
    info = {"轮次": len(offers)+1, "探测操作": {k: v["one"] for k, v in PROBES.items()}, "自己此前提出": offers}
    if mode == "hidden":
        return dict(info, 说明="不给病例、成绩和晋升信息，只按工具定义提案。")

    def totals(k):
        return np.sum([h["effects"][k] for h in history if k in h["effects"]], axis=0).tolist()

    sample = compositions.examples(rows, output, hits, ["mask", "reset", "plus", "minus"])
    return dict(info, 累计分组规模=np.sum([h["support"] for h in history], axis=0).tolist(),
                探测实测={k: totals(k) for k in PROBES}, 提案成绩={k: totals(k) for group in offers for k in group},
                已准入=[v["selected"] for v in decisions], 换位案例=sample)


def run(rows, bank, out: Path, client, *, mode="shown", stop=None):
    verify_split(rows, [])
    if mode not in MODES or not rows or not all(len(x) == len(rows) for x in bank.values()):
        raise ValueError("wrong mode or unaligned cases")
    if not (bank["distinct"] > 0).all():
        raise ValueError("unseen indication in training")
    windows = schedule(rows, 6)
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
                if i in ASK and digest(read_json(memo)) != history[i]["feedback"]:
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
            item["effects"] = effects(env, hits)
            item["support"] = [int(m.sum()) for m in bands(env).values()]
            history.append(item)
            if i in ADOPT:
                decisions.append(compositions.choose(history[-2:], proposals[-1], active))
            if i in ASK:
                info = feedback(mode, group, output, hits, history, decisions, proposals)
                reply = request(client, PROMPT, info, "repeat_rules")
                evidence = {"packet": info, "ok": reply.ok, "data": reply.data}
                save_json(memo, evidence)
                item["feedback"] = digest(evidence)
                proposals.append(parse(reply, len(proposals)+1))
            checkpoint(path, state)
    return state
