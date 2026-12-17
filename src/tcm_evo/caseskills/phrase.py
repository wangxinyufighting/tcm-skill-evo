"""Induce small text-evidence programs from gains and losses on future training cases."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import fragments, slot_edits
from .agent import checkpoint, request
from .local_learning import partial
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

MODES = ("shown", "hidden")
CONDITIONS = ("all", "head", "tail", "nested", "distinct", "crowded", "isolated")
SCALES = {"brief": .35, "phrase": .65, "shared": .65, "unique": 1.,
          "weak": 1., "contrary": .4, "repeat_support": .3, "remaining": .8}
PROMPT = """你从已揭晓的方书训练病例自主编写阅读技能，只研究标签复原，不给诊疗建议。先前技能已选好二十个标签，并用相同的均衡读法给出起始分。请从接下来病例的得失中学习哪些文字信号被重复计算、哪些能独立纠错。你可以加或减证据，按条件作用在候选上。不能背药名或病例。
片段读数按含该片段的历史记录中标签的出现次数减去背景期望，除以片段次数加50。brief取一至二字最强正支持，phrase取三至五字最强正支持。每个长片段的支持拆为与其内部最强双字片段较小的部分及剩余部分。对最强长片段分出shared与unique，两者和为phrase。repeat_support和remaining分别将所有长片段的重叠部分及剩余部分求和后取log(1+和)。weak为平滑200的最强长片段正支持。contrary为任意片段的最强反向支持，取绝对值，平滑10。各信号非负，已有读法也使用过原文，正支持不一定适合再加。
每个程序含1至3项。每项为[信号名,候选条件,有符号倍数]，分数加上对应信号乘以单位尺度再乘倍数。倍数在-2到2，不能为0。条件取all，head（频率前二十），tail（其余），nested（shared大于unique），distinct（相反或相等），crowded（重叠量总和大于最强长片段重叠量的1.5倍），isolated（其余）。同一信号和条件最多一次。各项相加，每轮提交完整程序。
若有反馈，试验表为[累计前五净命中,其中长尾净命中,各窗净命中]，相对共同起点。提案从提出的下一窗才实测，不能直接和更早开始的程序比累计值。样例依次为原文、换入和挤出，每项列出名称、是否正确、是否高频、重叠和独有累计支持。观察得失和反例，尝试组合互补工具。没有反馈时按定义独立假设。目标是提高逐例前五，同时不牺牲长尾。新程序必须在随后两窗相对当时生效的程序前五分别不亏、合计提高，长尾合计不亏。按前五、其次长尾选优。给四份不同的假设，每份why限一句。只输出JSON {"skills":[{"steps":[["信号名","条件",倍数]],"why":"可检验的原因"}]}。"""


def skill(*steps, why="probe"):
    return {"steps": [list(v) for v in steps], "why": why}


BASE = skill()
PROBES = {"base": BASE}
for tool in SCALES:
    for sign in (-1, 1):
        PROBES[tool+("+" if sign > 0 else "-")] = skill((tool, "all", sign))
PILOT = skill(("repeat_support", "all", -1.), ("remaining", "all", 1.))


def parse(result, round_id):
    if not result.ok or not isinstance(result.data.get("skills"), list):
        return {}
    seen, offers = set(), {}
    for item in result.data["skills"][:4]:
        if (not isinstance(item, dict) or set(item) != {"steps", "why"}
                or not isinstance(item["steps"], list) or not 1 <= len(item["steps"]) <= 3
                or not isinstance(item["why"], str) or not 1 <= len(item["why"].strip()) <= 400):
            continue
        steps = []
        for step in item["steps"]:
            if (not isinstance(step, list) or len(step) != 3 or not isinstance(step[0], str)
                    or step[0] not in SCALES or step[1] not in CONDITIONS):
                break
            try:
                v = number(step[2], -2., 2.)
            except (ValueError, TypeError, OverflowError):
                break
            if v == 0 or any(t[:2] == step[:2] for t in steps):
                break
            steps.append([step[0], step[1], v])
        if len(steps) != len(item["steps"]):
            continue
        key = tuple(sorted(tuple(t) for t in steps))
        if key not in seen:
            offers[f"r{round_id}_{len(offers)+1}"] = skill(*steps, why=item["why"])
            seen.add(key)
    return offers


def signals(bank):
    terms = {k: bank[k] for k in fragments.VIEWS}
    conditions = {"all": True, "head": bank["head"], "tail": ~bank["head"],
                  "nested": terms["shared"] > terms["unique"],
                  "crowded": terms["repeat_support"] > 1.5*terms["shared"]}
    conditions.update(distinct=~conditions["nested"], isolated=~conditions["crowded"])
    for k in ("repeat_support", "remaining"):
        terms[k] = np.log1p(terms[k])
    return terms, conditions


def rank(bank, rule, prepared=None):
    terms, masks = prepared or signals(bank)
    value = bank["uniform"].copy()
    for key, cond, mult in rule["steps"]:
        value += (SCALES[key]*mult)*terms[key]*masks[cond]
    ids = slot_edits.sort_ids(bank, value)
    ids[bank["invalid"]] = -1
    return ids


def reveal(rows, output, bank):
    observed = [(c.cid, c.herbs) for c in rows]
    vocab = {h: i for i, h in enumerate(rows[0].vocabulary)}
    y = np.zeros((len(rows), len(vocab)), bool)
    head = np.zeros_like(y)
    np.put_along_axis(head, bank["id"], bank["head"], 1)
    for i, (_, names) in enumerate(observed):
        y[i, [vocab[h] for h in names]] = True
    hits = {}
    for key, ids in output.items():
        pick = ids[:, :5]
        ok = np.take_along_axis(y, pick, 1) & (pick >= 0)
        hits[key] = np.stack([ok.sum(1), (ok & ~np.take_along_axis(head, pick, 1)).sum(1)], axis=1)
    return digest(observed), hits


def choose(history, offers, incumbent):
    if len(history) != 2 or any(h["active"] != incumbent for h in history):
        raise ValueError("incorrect trial period")
    trials = {}
    for k in offers:
        trials[k] = [np.subtract(h["totals"][k], h["totals"][incumbent]).tolist() for h in history]
    eligible = {}
    for name, (a, b) in trials.items():
        if min(a[0], b[0]) >= 0 and a[0]+b[0] > 0 and a[1]+b[1] >= 0:
            eligible[name] = (a[0]+b[0], a[1]+b[1], min(a[0], b[0]))
    winner = max(eligible, key=eligible.get, default=incumbent)
    return {"incumbent": incumbent, "trials": trials, "selected": winner}


def packet(mode, group, env, history, offers, decisions, ranks, hits):
    data = {"轮次": len(offers)+1, "单位尺度": SCALES, "历史提案": offers}
    if mode == "hidden":
        return data
    effects = {}
    for key in ranks:
        diff = [np.subtract(h["totals"][key], h["totals"]["base"]) for h in history if key in h["totals"]]
        effects[key] = [*np.sum(diff, 0).tolist(), [int(d[0]) for d in diff]]
    best = max(PROBES, key=lambda name: effects[name][:2])
    terms, _ = signals(env)
    examples = {}
    for key in dict.fromkeys((best, history[-1]["active"])):
        change = hits[key][:, 0]-hits["base"][:, 0]
        for sign, label in ((1, "得"), (-1, "失")):
            i = int(np.argmax(change*sign))
            if change[i]*sign <= 0:
                continue
            row = group[i]
            positions = {j: t for t, j in enumerate(env["id"][i])}
            new, old = [set(ranks[k][i, :5]) for k in (key, "base")]
            detail = []
            for swapped in (new-old, old-new):
                display = []
                for j in sorted(swapped):
                    a, name = positions[j], row.vocabulary[j]
                    display.append([name, int(name in row.herbs), int(env["head"][i, a]),
                                    *[round(float(terms[k][i, a]), 4) for k in ("repeat_support", "remaining")]])
                detail.append(display)
            examples[key+label] = [row.text[:90], *detail]
    return dict(data, 试验表_信号名加减号对应全体正负一倍=effects, 样例=examples,
                历次晋升=[d["selected"] for d in decisions])


def validate(rows, bank):
    verify_split(rows, [])
    if (not rows or bank["id"].shape != (len(rows), 20) or bank["id"].dtype.kind not in "iu"
            or bank["id"].min() < 0 or bank["id"].max() >= len(rows[0].vocabulary) or bank["repeat"].any()
            or np.any(np.diff(np.sort(bank["id"], axis=1), axis=1) == 0)
            or any(c.vocabulary != rows[0].vocabulary for c in rows)):
        raise ValueError("invalid course")
    for k in ("head", "uniform", *SCALES):
        if bank[k].shape != bank["id"].shape or not np.isfinite(bank[k]).all():
            raise ValueError("invalid evidence")


def run(rows, bank, root, client, mode, *, stop=8):
    if mode not in MODES:
        raise ValueError("incorrect feedback condition")
    validate(rows, bank)
    windows = schedule(rows, 8)
    config = {"mode": mode, "plan": digest(plan(rows)), "windows": digest(windows),
              "code": digest(Path(__file__).read_text(encoding="utf8")),
              "evidence": {k: array_hash(v) for k, v in bank.items()}}
    with directory_lock(root):
        path = root / "state.json"
        state = read_json(path) if path.exists() else {"config": config, "history": [], "offers": [], "decisions": []}
        history, offers, decisions = (state[k] for k in ("history", "offers", "decisions"))
        if (config != state["config"] or len(history) > 8 or len(offers) != sum(i < len(history) for i in (0, 2, 4))
                or len(decisions) != sum(i < len(history) for i in (2, 4, 6))):
            raise ValueError("changed course")
        for i, positions in enumerate(windows[:stop]):
            group = [rows[j] for j in positions]
            env = partial(bank, positions)
            current = "base" if i < 3 else decisions[(i-3)//2]["selected"]
            rules = {**PROBES, **{k: v for batch in offers[:min(3, (i+1)//2)] for k, v in batch.items()}}
            obs = signals(env)
            output = {k: rank(env, rule, obs) for k, rule in rules.items()}
            path_out = root / f"rollouts/{i:02d}.json"
            path_in = root / f"feedback/{i:02d}.json"
            submission = {"plan": plan(group), "active": current, "rules": rules,
                          "rankings": {k: v.tolist() for k, v in output.items()}}
            if path_out.exists():
                if submission != read_json(path_out):
                    raise ValueError("modified submission")
            elif i < len(history):
                raise ValueError("missing submission")
            else:
                atomic_text(path_out, json.dumps(submission, ensure_ascii=False, separators=(",", ":")))
            targets, hits = reveal(group, output, env)
            record = {"n": len(group), "targets": targets, "submission": digest(submission), "active": current,
                      "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            if i < len(history):
                if i in (0, 2, 4):
                    record["response"] = digest(read_json(path_in))
                if record != history[i]:
                    raise ValueError("changed history")
                continue
            history.append(record)
            if i in (2, 4, 6):
                decisions.append(choose(history[-2:], offers[i//2-1], current))
            if i in (0, 2, 4):
                prompt = packet(mode, group, env, history, offers, decisions, output, hits)
                reply = request(client, PROMPT, prompt, "phrase")
                response = {"prompt": prompt, "ok": reply.ok, "data": reply.data}
                checkpoint(path_in, response)
                record["response"] = digest(response)
                offers.append(parse(reply, len(offers)+1))
            checkpoint(path, state)
    return state
