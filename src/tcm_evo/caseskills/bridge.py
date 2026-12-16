"""Counterfactual credit for case-induced transfer of an independent symptom vocabulary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import compositions, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

CHANNELS = ("shown", "hidden")
VIEWS = ("mean", "context", "positive", "span", "gap", "half")
ACTIONS = {"keep": ("none", 0.), **{f"{k}{j}": (k, j*.5) for k in VIEWS for j in range(1, 6)}}
AXES = ("support", "balance", "length")
LEVELS = ("low", "mid", "high")
SCOPES = [f"{axis}_{v}" for axis in AXES for v in LEVELS]
GUIDE = """你是冻结的方书标签复原智能体，仅研究数据，不给医疗建议。你已经会用主任务病例对候选排序。现在你从逐窗揭晓的结果中自主学习，哪些主治需要借助另一批历史，哪些会被误导。辅助历史是没有命中主任务任何症状词的训练主治。你看不到未来的答案。
每个操作给原排序上每个候选增加一项支持分。keep不增加。span读连续字串，gap读近距有序字对，half把正文前后半的字串分开。每项已扣除辅助历史中的背景率和片段重叠影响，可能为负。mean为三者均值，context为均值加0.2倍辅助背景，positive只用均值的正部。后缀数字1至5乘以0.5就是实际强度。每份技能必须有默认操作和0到2条例外。条件和操作都要用给出的名称。按书写顺序，第一个匹配的例外替换默认操作。没有例外就用空数组。每份技能是完整替换，不叠加。不要写特定药名或病例。
实测表中的差值都是相对于keep。整体依次列出前五累计净命中、前二十累计净命中、每窗前五净命中。条件表列每项操作只在该条件下执行时的前五净增，顺序同操作顺序。每个条件内的前五和前二十最佳综合分操作另有逐窗记录。不同维度会重叠，不能把重叠条件的收益相加。历史提案只在提出后的窗口检验。换位样例的末两列分别为换入和被挤出的标签及其是否正确。
每轮提出四份不同的技能。请优先保留实测稳定的一个统一操作，再学习在哪个条件下应该加强、减弱、更换证据或停用。用一份提案挑战已有假设。第二轮起根据成败修订。先争取逐行前五命中，兼顾前二十。将来两窗各自前五对现任不亏，合计提高且16倍前五净增加前二十净增为正才可能晋升。why记录可检验的经验，理由必须能接受后续病例的反驳。仅输出JSON {"skills":[{"default":"操作名","exceptions":[{"when":"条件名","use":"操作名"}],"why":"经验"}]}。"""


def base(action="keep"):
    return {"default": action, "exceptions": [], "why": "reference"}


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    seen, result = set(), {}
    for item in reply.data["skills"][:4]:
        if not isinstance(item, dict) or item.keys() != {"default", "exceptions", "why"}:
            continue
        default, rules, why = item["default"], item["exceptions"], item["why"]
        if (not isinstance(default, str) or default not in ACTIONS or not isinstance(rules, list)
                or len(rules) > 2 or not isinstance(why, str) or not 0 < len(why.strip()) <= 400):
            continue
        if not all(isinstance(r, dict) and r.keys() == {"when", "use"} and r["when"] in SCOPES
                   and isinstance(r["use"], str) and r["use"] in ACTIONS for r in rules):
            continue
        key = (default, tuple((r["when"], r["use"]) for r in rules))
        if len({r["when"] for r in rules}) != len(rules) or key in seen:
            continue
        seen.add(key)
        result[f"r{stage}_{len(result)+1}"] = {
            "default": default, "exceptions": [{"when": r["when"], "use": r["use"]} for r in rules], "why": why}
    return result


def signals(bank):
    mean = (bank["span"]+bank["gap"]+bank["half"])/3
    return {"mean": mean, "positive": mean.clip(min=0), "context": mean+.2*bank["background"],
            **{k: bank[k] for k in ("span", "gap", "half")}}


def conditions(bank, domain):
    mean = signals(bank)["mean"]
    ratio = np.linalg.norm(bank["score"]-bank["prior"], axis=1)/(.05+np.linalg.norm(mean, axis=1))
    cuts = {"support": (bank["support"].ravel(), .02, .2) if domain == "read"
            else (bank["support"].ravel(), 2., 4.), "balance": (ratio, 2.2, 3.4),
            "length": (bank["size"].ravel(), 12, 33)}
    masks = {}
    for axis, (x, lo, hi) in cuts.items():
        if not np.isfinite(x).all():
            raise ValueError("undefined transfer condition")
        masks.update({axis+"_low": x < lo, axis+"_mid": (lo <= x) & (x < hi), axis+"_high": x >= hi})
    return masks


def rank(bank, delta):
    answer = slot_edits.sort_ids(bank, bank["score"]+delta)
    answer[bank["invalid"]] = -1
    return answer


def tools(bank):
    views = signals(bank)
    return {name: rank(bank, coef*views[key] if coef else 0.) for name, (key, coef) in ACTIONS.items()}


def execute(outputs, masks, program):
    result = outputs[program["default"]].copy()
    # Apply in reverse to implement first-match precedence.
    for change in reversed(program["exceptions"]):
        mask = masks[change["when"]]
        result[mask] = outputs[change["use"]][mask]
    return result


def credits(hits, masks):
    result = {}
    for k, counts in hits.items():
        diff = counts-hits["keep"]
        result[k] = [diff.sum(0).tolist(), *[diff[masks[s]].sum(0).tolist() for s in SCOPES]]
    return result


def table(history, names):
    return {k: np.sum([h["effects"][k] for h in history if k in h["effects"]], axis=0).tolist() for k in names}


def best(totals, index=0):
    return max(ACTIONS, key=lambda k: 16*totals[k][index][0]+totals[k][index][1])


def partition(totals):
    """Training-only control. Use all windows to select one independent winner per band."""
    def utility(i):
        v = totals[best(totals, i)][i]
        return 16*v[0]+v[1]

    axis = max(AXES, key=lambda a: sum(utility(1+SCOPES.index(a+"_"+level)) for level in LEVELS))
    names = [axis+"_"+level for level in LEVELS]
    winners = [best(totals, 1+SCOPES.index(s)) for s in names]
    return dict(base(winners[1]), exceptions=[{"when": names[j], "use": winners[j]} for j in (0, 2)])


def packet(domain, channel, rows, output, hits, history, decisions, proposals):
    support = ("主任务原文远距字对三次匹配总量，分点0.02和0.2" if domain == "read"
               else "主任务同文不同历史方的数量，分点2和4")
    info = {"轮次": len(proposals)+1, "操作顺序": list(ACTIONS), "条件": SCOPES,
            "含义": {"support": support, "balance": "主证据相对辅助均值的强度比，分点2.2和3.4",
                   "length": "原文长度，分点12和33", "区间": "low小于第一分点，high不低于第二分点，其余mid"},
            "此前自行提出": proposals}
    if channel == "hidden":
        return dict(info, 说明="无成绩、晋升和病例展示，仅按已有定义提出技能。")
    totals = table(history, output)
    overall = best(totals)

    def stats(k, index):
        return [*totals[k][index], [w["effects"][k][index][0] for w in history if k in w["effects"]]]

    bands = {}
    for i, key in enumerate(SCOPES, 1):
        k = best(totals, i)
        bands[key] = {"例数": sum(h["support"][key] for h in history),
                      "前五": [totals[a][i][0] for a in ACTIONS], "领先": [k, *stats(k, i)]}
    examples = list(dict.fromkeys([overall, *(bands[s]["领先"][0] for s in ("support_low", "support_high",
                                                                          "balance_low", "balance_high"))]))
    sample = compositions.examples(rows, dict(output, base=output["keep"]), dict(hits, base=hits["keep"]), examples)
    return dict(info, 整体={k: stats(k, 0) for k in output}, 条件实测=bands,
                既往入选=[d["selected"] for d in decisions], 换位样例=sample)


def run(rows, bank, out, client, *, domain, channel="shown", stop=None):
    verify_split(rows, [])
    if (domain not in ("read", "repeat") or channel not in CHANNELS or not rows
            or any(len(v) != len(rows) for v in bank.values())):
        raise ValueError("different cases or condition")
    windows = schedule(rows, 8 if domain == "read" else 6)
    cfg = {"domain": domain, "channel": channel, "inputs": digest(plan(rows)), "windows": digest(windows),
           "vocab": digest(rows[0].vocabulary), "features": {k: array_hash(v) for k, v in bank.items()},
           "algorithm": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "proposals": [], "decisions": []}
        history, decisions, offers = state["history"], state["decisions"], state["proposals"]
        if state["config"] != cfg or len(history) > len(windows):
            raise ValueError("changed protocol")
        for i, indexes in enumerate(windows):
            if stop is not None and i >= stop:
                break
            group = [rows[j] for j in indexes]
            file, memo = (out / folder / f"{i:02d}.json" for folder in ("rollouts", "feedback"))
            if i < len(history):
                if digest(read_json(file)) != history[i]["submission"]:
                    raise ValueError("changed rollout")
                if digest([(c.cid, c.herbs) for c in group]) != history[i]["targets"]:
                    raise ValueError("changed reveals")
                if "feedback" in history[i] and digest(read_json(memo)) != history[i]["feedback"]:
                    raise ValueError("changed feedback")
                continue
            active = decisions[-1]["selected"] if decisions else "keep"
            env = partial(bank, indexes)
            masks = conditions(env, domain)
            output = tools(env)
            programs = {k: c for batch in offers for k, c in batch.items()}
            for k, item in programs.items():
                output[k] = execute(output, masks, item)
            trial = {"plan": plan(group), "programs": programs, "active": active, "operations": list(ACTIONS),
                     "masks": {k: v.tolist() for k, v in masks.items()},
                     "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != trial:
                raise ValueError("changed uncommitted trial")
            atomic_text(file, json.dumps(trial, ensure_ascii=False, separators=(",", ":")))
            submission = digest(trial)
            targets, hits = reveal(group, output)
            item = {"targets": targets, "submission": submission, "active": active, "n": len(group),
                    "support": {k: int(v.sum()) for k, v in masks.items()}, "effects": credits(hits, masks),
                    "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i and not i % 2:
                decisions.append(compositions.choose(history[-2:], offers[i//2-1], active))
            if i < len(windows)-2 and not i % 2:
                info = packet(domain, channel, group, output, hits, history, decisions, offers)
                reply = request(client, GUIDE, info, "case_bridge")
                record = {"packet": info, "ok": reply.ok, "data": reply.data}
                checkpoint(memo, record)
                item["feedback"] = digest(record)
                offers.append(parse(reply, len(offers)+1))
            checkpoint(path, state)
    return state
