"""Learn joint cue readings conditioned on the evidence available in each case."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from . import compositions as cp
from . import moments, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

BANDS = ("weak", "mid", "rich")
MODES = ("shown", "hidden")
PROMPT = """你是从历史方书病例的错误和收益中自主学习阅读技能的冻结智能体。任务为原始标签复原，不作医疗建议。先预测排名才揭晓，不能记录药名或特定病例。程序起点已经综合原文片段、标签共现、分句首尾、句式和有序字对。在同样的48个候选里判断何时应根据多处线索的共同匹配改变排名。先争取逐行前五净命中，再兼顾前二十。
每个工具按已揭晓的训练前缀计数。span读连续一至四字，near读距离一至三的有序字对，long读距离四至十三的有序字对。表达用二值TF与IDF并做长度归一化。后缀d表示用匹配度的d次方当计数权重，次数越大越集中在多处同时匹配的病例，但总支持会变少。cross取near和long匹配度乘积再乘二者均值。对每个候选，工具增量=(加权命中数-加权总量乘背景频率P)/(加权总量+平滑)。每种工具均可使用。按long3加权总量，weak小于0.02，mid在0.02至0.2之间，rich至少0.2。
每次自主提出四个完整替代技能。按证据量分别写weak、mid、rich三种情况，允许共用同一读法。每种情况固定六项数组[工具甲,工具乙,甲的占比,平滑,强度,背景补偿]。只用一个工具时甲乙相同占比1。甲的占比0至1，平滑0.01至1，强度0至1.6，背景补偿-0.2至0.6。最终得分=起点分+强度*(甲乙增量加权平均+背景补偿*P)。0强度保留起点。正补偿保护常见项，负补偿鼓励低频项。注意条件之间和工具之间可能反向。
独立探测每种工具在占比1、平滑0.05、强度0.8、背景补偿0和0.25时的效果。每行给出总计、weak、mid、rich各自的[前五净增,前二十净增]，均相对起点。病例示例记录主治、换入和换出及正误。从真实差异发现可迁移的做法。建议包含一个稳健的统一读法、一个分区纠错、一个互补混合、一个针对反例的改写。每条用why简述你的可检验假设。完整技能只在提案后的两个未见窗口与现任竞争，要求两窗前五各不亏、累计严格提升且综合净增为正，选16倍前五净增加前二十净增最高的。整条替换，不累加。只输出JSON对象 {"skills":[{"why":"简短依据","weak":[六项],"mid":[六项],"rich":[六项]}]}。"""


def uniform(rule, why="probe"):
    return {"why": why, **{k: list(rule) for k in BANDS}}


BASE = uniform(["span1", "span1", 1., .05, 0., 0.])
PROBES = {"base": BASE, **{f"{k}_{j}": uniform([k, k, 1., .05, .8, offset])
                            for k in moments.TOOLS for j, offset in enumerate((0., .25))}}
# A strong handcrafted combination chosen on historical practice, ineligible for agent admission.
PILOT = uniform(["long3", "near4", .7, .05, .8, .2])
PROBES["pilot"] = PILOT


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    answers, seen = {}, set()
    for entry in reply.data["skills"][:4]:
        if not isinstance(entry, dict) or set(entry) != {"why", *BANDS}:
            continue
        if not isinstance(entry["why"], str) or not 0 < len(entry["why"].strip()) <= 400:
            continue
        item = {"why": entry["why"]}
        try:
            for k in BANDS:
                if not isinstance(entry[k], list):
                    raise TypeError("wrong instruction")
                a, b, mix, smooth, gain, prior = entry[k]
                if a not in moments.TOOLS or b not in moments.TOOLS:
                    raise ValueError("unknown tool")
                item[k] = [a, b, number(mix, 0, 1), number(smooth, .01, 1),
                           number(gain, 0, 1.6), number(prior, -.2, .6)]
        except (ValueError, TypeError, OverflowError):
            continue
        key = tuple(tuple(item[k]) for k in BANDS)
        if key in seen or not any(item[k][4] for k in BANDS):
            continue
        seen.add(key)
        answers[f"r{stage}_{len(answers)+1}"] = item
    return answers


def bands(bank):
    x = bank["long3_mass"].ravel()
    return {"weak": x < .02, "mid": (x >= .02) & (x < .2), "rich": x >= .2}


def start(bank):
    delta = np.zeros_like(bank["score"])
    for view in ("edge", "shape", "link"):
        delta += bank[view]*slot_edits.UNIT[view]*.5
    return bank["score"]+delta


def rank(bank, card):
    score = start(bank)
    for k, mask in bands(bank).items():
        a, b, mix, smooth, gain, prior = card[k]
        if not gain or not mask.any():
            continue
        left = bank[a][mask]/(bank[a+"_mass"][mask]+smooth)
        right = bank[b][mask]/(bank[b+"_mass"][mask]+smooth)
        score[mask] += gain*(mix*left+(1-mix)*right+prior*bank["prior"][mask])
    ids = slot_edits.sort_ids(bank, score)
    ids[bank["invalid"]] = -1
    return ids


def outcomes(bank, hits):
    masks = bands(bank)
    tables = {}
    for k, v in hits.items():
        diff = v-hits["base"]
        tables[k] = [diff.sum(0).tolist(), *[diff[m].sum(0).tolist() for m in masks.values()]]
    return tables


def feedback(mode, rows, rankings, hits, history, decisions, offers):
    info = {"轮次": len(offers)+1, "可选工具": moments.TOOLS, "此前提案": offers}
    if mode == "hidden":
        return dict(info, 说明="只根据工具定义归纳做法。不给样例、成绩和晋升记录。")

    def totals(k):
        return np.sum([h["effects"][k] for h in history if k in h["effects"]], axis=0).tolist()

    probe = {k: [totals(k+"_0"), totals(k+"_1")] for k in moments.TOOLS}
    programs = {k: totals(k) for batch in offers for k in batch}
    # A deterministic sample contrasting the most and least successful tools; no test rows.
    order = sorted(moments.TOOLS, key=lambda k: probe[k][0][0][0])
    sample = cp.examples(rows, rankings, hits, [v+"_0" for v in [*order[:2], *order[-2:]]])
    return dict(info, 各区间累计病例数=np.sum([h["support"] for h in history], axis=0).tolist(),
                工具实测两种补偿=probe, 提案累计实测=programs, 历次晋升=[v["selected"] for v in decisions],
                本窗病例换位样例=sample)


def run(rows, bank, out: Path, client, *, mode="shown", stop=None):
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
                if i in slot_edits.ASK and digest(read_json(memo)) != history[i]["feedback"]:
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
            item["effects"] = outcomes(env, hits)
            item["support"] = [int(m.sum()) for m in bands(env).values()]
            history.append(item)
            if i in slot_edits.ADOPT:
                decisions.append(cp.choose(history[-2:], proposals[-1], active))
            if i in slot_edits.ASK:
                info = feedback(mode, group, output, hits, history, decisions, proposals)
                reply = request(client, PROMPT, info, "moment_rules")
                evidence = {"packet": info, "ok": reply.ok, "data": reply.data}
                save_json(memo, evidence)
                item["feedback"] = digest(evidence)
                proposals.append(parse(reply, len(proposals)+1))
            checkpoint(path, state)
    return state
