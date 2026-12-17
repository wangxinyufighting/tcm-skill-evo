"""Learn ranking edits that cannot change the previous skill's twenty submitted labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ..io import atomic_text, digest, directory_lock, read_json
from . import compositions, reopen, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import encoded, plan, verify_split

SIGNALS = ("cond20", "cond48", "corr20", "corr48")
PROMPT = """你是冻结的智能体，从方书训练病例中学会修订已有技能。只做标签复原研究，不给诊疗建议。当前版本已能选二十个标签。现在找出前五名里哪些受其他预测的连带影响，提出能在后来的病例中复用的排序程序。禁止记忆药名或原文。所有程序只调整原二十项内的次序。任务是逐行前五命中。
写四份独立的完整程序。起点start可取parent（先前已学程序的原分）或even（把此前四种高阶读法各设0.3，三四次方等权，不作背景、扣重或D调整）。加bg倍主任务及补充历史平均标签率，bg在-0.75到1.5。再加gain倍连带影响，gain在-0.25到0.25。gain为负会抑制仅因其他标签也得高分而出现的候选，正值让其更靠前。signal取cond20、cond48、corr20或corr48。cond是联合出现相对随机独立的超额，以来源标签频次加10平滑。corr另按来源与目标的背景率做平方根缩放。20或48是用均衡读法加0.75倍平均背景挑出的投票来源数。各来源的票重为去掉背景的原文支持，排除自身。
如果看到实测，第一份尽量原样复现累计表现稳定的好程序作为可比较的基准，其他三份针对成功和失败的具体差异提出新解。没有反馈就独立拟定。反思自己的上轮修订，注意窗口间波动。每次最多四项。只有下一对新窗各自不亏且合计收益最大的正收益提案方可替换现任。数字是相对parent前五净增，样例中1为正确，仅作分析。返回JSON {"skills":[{"start":"parent","bg":0,"signal":"cond20","gain":0,"why":"一句假设"}]}。"""


def card(start="parent", bg=0., signal="cond20", gain=0., why="probe"):
    return {"start": start, "bg": bg, "signal": signal, "gain": gain, "why": why}


PROBES = {"parent": card(), "background": card(bg=.4), "even": card("even"), "equal_prior": card("even", .75)}
for key in SIGNALS:
    for anchor, start, bg in [("p", "parent", 0.), ("e", "even", .75)]:
        for gain in (-.08, .08):
            PROBES[f"{anchor}_{key}_{gain}"] = card(start, bg, key, gain)
PILOT = card("even", .75, "corr20", -.16)


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    seen, out = set(), {}
    for spec in reply.data["skills"][:4]:
        if (not isinstance(spec, dict) or set(spec) != set(PROBES["parent"])
                or spec["start"] not in ("parent", "even") or spec["signal"] not in SIGNALS
                or not isinstance(spec["why"], str) or not 1 <= len(spec["why"].strip()) <= 400):
            continue
        try:
            bg = number(spec["bg"], -.75, 1.5)
            gain = number(spec["gain"], -.25, .25)
        except (TypeError, ValueError, OverflowError):
            continue
        key = (spec["start"], bg, spec["signal"] if gain else "cond20", gain)
        if key not in seen:
            seen.add(key)
            out[f"r{stage}_{len(out)+1}"] = card(*key, spec["why"])
    return out


def associations(past, rows):
    verify_split(past, rows)
    if not past or not rows or any(c.vocabulary != past[0].vocabulary for c in past+rows):
        raise ValueError("inconsistent vocabulary")
    x = csr_matrix(encoded(past, {h: j for j, h in enumerate(past[0].vocabulary)}))
    n = (x.T @ x).toarray()
    counts = np.diag(n).copy()
    rate = counts / len(past)
    excess = (n-counts[:, None]*rate)/(counts[:, None]+10.)
    np.fill_diagonal(excess, 0.)
    return excess


def build(past, rows, bank, programs):
    """Use the incumbent available before each window. No target from rows enters the evidence."""
    coef = associations(past, rows)
    parent = np.empty_like(bank["score"])
    source = np.empty((len(rows), 20), np.int64)
    used = np.zeros(len(rows), int)
    for pos, rule in programs:
        part = partial(bank, pos)
        score = reopen.scores(part, rule)
        stop = reopen.WIDTH if rule["cost"] is None else score.shape[1]
        if rule["cost"] is not None:
            score[:, reopen.WIDTH:] -= rule["cost"]
        parent[pos] = score
        source[pos] = np.argsort(-score[:, :stop], axis=1, kind="stable")[:, :20]
        np.add.at(used, pos, 1)
    if not np.all(used == 1):
        raise ValueError("incomplete dispatch")

    def restrict(value):
        return np.take_along_axis(value, source, 1)

    idx, p, q = bank["id"], bank["prior"], bank["freq"]
    bg = .5*(p+q)
    even = reopen.scores(bank, reopen.PROBES["both"])
    raw = reopen.scores(bank, reopen.PROBES["prior"])
    delta = raw-(p+.3*q+.75*bg)
    order = np.argsort(-raw, axis=1, kind="stable")[:, :48]
    out = {"id": restrict(idx), "parent": restrict(parent), "even": restrict(even),
           "bg": restrict(bg), "invalid": bank["invalid"], "repeat": bank["repeat"]}
    for k in SIGNALS:
        out[k] = np.empty_like(out["even"])
    target_rate = restrict(p)
    for start in range(0, len(rows), 256):
        sl = slice(start, start+256)
        src = np.take_along_axis(idx[sl], order[sl], 1)
        values = np.take_along_axis(delta[sl], order[sl], 1)
        edges = coef[src[:, :, None], out["id"][sl, None, :]]
        freq = np.take_along_axis(p[sl], order[sl], 1)
        scale = np.sqrt(freq[:, :, None]/(target_rate[sl, None, :]+.01))
        for name, weight in (("cond", edges), ("corr", edges*scale)):
            votes = weight*values[:, :, None]
            for n in (20, 48):
                out[name+str(n)][sl] = votes[:, :n].sum(1)
    return out


def rank(env, rule):
    values = env[rule["start"]]+rule["bg"]*env["bg"]+rule["gain"]*env[rule["signal"]]
    ids = slot_edits.sort_ids(env, values)
    ids[env["invalid"]] = -1
    return ids


def packet(group, history, offers, decisions, ranks, hits, mode):
    data = {"轮次": len(offers)+1, "探针": PROBES, "历史提案": offers}
    if mode == "hidden":
        return data
    results = {}
    for key in ranks:
        gains = [h["totals"][key][0]-h["totals"]["parent"][0] for h in history if key in h["totals"]]
        results[key] = [sum(gains), gains]
    best = max(PROBES, key=lambda k: results[k][0])
    examples = {}
    for key in dict.fromkeys((best, "equal_prior", history[-1]["active"])):
        delta = hits[key][:, 0]-hits["parent"][:, 0]
        for label, sign in (("得", 1), ("失", -1)):
            i = int(np.argmax(sign*delta))
            if sign*delta[i] <= 0:
                continue
            c = group[i]
            left, right = (set(ranks[k][i, :5]) for k in ("parent", key))
            changes = [[[c.vocabulary[j], int(c.vocabulary[j] in c.herbs)] for j in sorted(ids)]
                       for ids in (right-left, left-right)]
            examples[key+label] = [c.text[:80], *changes]
    return dict(data, 实测累计和逐窗=results, 先前晋升=[d["selected"] for d in decisions],
                样例_原文换入换出=examples)


def run(rows, env, root, client, mode, *, stop=8):
    verify_split(rows, [])
    if mode not in reopen.MODES or env["repeat"].any() or env["id"].shape != (len(rows), 20):
        raise ValueError("invalid course")
    windows = schedule(rows, 8)
    cfg = {"mode": mode, "plan": digest(plan(rows)), "windows": digest(windows),
           "evidence": {k: array_hash(v) for k, v in env.items()},
           "code": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(root):
        path = root / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "decisions": [], "offers": []}
        history, offers, decisions = (state[k] for k in ("history", "offers", "decisions"))
        if (state["config"] != cfg or len(history) > 8 or len(offers) != sum(i < len(history) for i in (0, 2, 4))
                or len(decisions) != sum(i < len(history) for i in (2, 4, 6))):
            raise ValueError("different stream")
        for i, pos in enumerate(windows[:stop]):
            group, part = [rows[j] for j in pos], partial(env, pos)
            active = "parent" if i < 3 else decisions[(i-3)//2]["selected"]
            rules = {**PROBES, **{k: v for batch in offers[:min(3, (i+1)//2)] for k, v in batch.items()}}
            ranks = {k: rank(part, rule) for k, rule in rules.items()}
            file = root / f"rollouts/{i:02d}.json"
            memo = root / f"feedback/{i:02d}.json"
            submission = {"plan": plan(group), "rules": rules, "active": active,
                          "rankings": {k: v.tolist() for k, v in ranks.items()}}
            if file.exists():
                if read_json(file) != submission:
                    raise ValueError("changed rollout")
            elif i < len(history):
                raise ValueError("missing commitment")
            else:
                atomic_text(file, json.dumps(submission, ensure_ascii=False, separators=(",", ":")))
            targets, hits = reveal(group, ranks)
            totals = {k: v.sum(0).tolist() for k, v in hits.items()}
            if len({v[1] for v in totals.values()}) != 1:
                raise ValueError("changed twenty")
            h = {"targets": targets, "submission": digest(submission), "active": active, "n": len(group),
                 "totals": totals}
            if i < len(history):
                if i in (0, 2, 4):
                    h["response"] = digest(read_json(memo))
                if history[i] != h:
                    raise ValueError("changed history")
                continue
            history.append(h)
            if i in (2, 4, 6):
                decisions.append(compositions.choose(history[-2:], offers[i//2-1], active))
            if i in (0, 2, 4):
                data = packet(group, history, offers, decisions, ranks, hits, mode)
                reply = request(client, PROMPT, data, "within")
                record = {"prompt": data, "data": reply.data, "ok": reply.ok}
                checkpoint(memo, record)
                h["response"] = digest(record)
                offers.append(parse(reply, len(offers)+1))
            checkpoint(path, state)
    return state
