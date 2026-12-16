"""DeepSeek writes executable conditional edits. Every challenge lasts two fresh windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from . import local_actions as actions
from .agent import checkpoint, request
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

PROMPT = """你是通过练习病例、后续盲测和复盘来改写技能的冻结智能体。你的任务是恢复方书内已有标签，不提供临床建议。只能看训练病例，揭晓后可写能执行的新技能。每次改动会在两个未来窗口同时与现任做对照，两窗都带来加权正收益且累计前五不损失才可能入选，局部修改还要在触发范围内比范围外有更高的每例净收益。
每例只交一份排名。前五按 front 决定，然后按 back 排序从中跳过已入选者补足前二十。修改 front 可能改变前二十。每个动作是四个数字 [a,b,g,p]。分数为 P+g*(X+a*单项支持+b*成对支持)*(0.13/(P+0.03))**p。P 为历史出现率，X 是从主治连续片段、近距有序字对和前后半片段三种阅读平均得到的相对历史增量。以 X 最大的十项为线索。单项支持使用这些线索与其他标签的历史共现相对背景的增量。成对支持要求两个线索一起出现，至少三例才使用，已做平滑。线索不能给自己加分。支持有正负，已缩放到与 X 相同的向量长度。a,b 各取0到1，合计不超过1.25。g 是总增益0.5到2。p 是低频补偿强度-0.2到0.6。默认原始程序为 [0,0,1.2,0.32]。探测程序用同一动作同时做 front 和 back，不能直接入选。允许根据结果分开设计。
第一阶段只写 scope=all 的基础技能，front 和 back 都必须指定。后续阶段只能增加局部规则，scope 只从给出的可选条件中选一个，命中才改写，否则保持当前排名。此时可把 front 或 back 中一个写成 null，表示保留现任的这一部分。条件均在揭晓之前由原始程序计算，含义如下。head 是原前五中历史高频前二十的个数，clues 是连续片段数，mass 是 X 的总和，peak 是 X 最大值，agree 是 X 和成对支持的余弦相似度，moves 是仅补入0.5倍成对支持时前五更换的个数。low 表示不高于给定下限，high 表示不低于上限。
反馈中每项差值都是净命中个数，依次为前五、前二十，比较前五要看第一项。综合排序用16倍前五净增加前二十净增，尽量两者都改善。每个分组里同一探测的收益可能与全体相反。比较成败与实际换位风险，找可迁移的原因。每次写四个不同提案，包括降低风险、恢复漏项、修订先前经验和相反假设，局部提案至少用三种不同条件。lesson 记录依据和预期，禁止写入具体病例、药名列表或编号。仅返回JSON对象 {"skills":[{"lesson":"什么情形为何修改，90字内","scope":"条件名","front":[0,0,1.2,0.32],"back":[0,0,1.2,0.32]}]}。"""

ASK = (0, 2, 4)
DECIDE = (2, 4, 6)
MIN_SUPPORT = 72


def candidate_matrix(env, library, pending, keys):
    probes = {k: actions.order(env, a) for k, a in actions.PROBES.items()}
    current, _ = actions.enact(env, probes["uniform"], library, keys)
    result = {**probes, "current": current}
    masks = {}
    for key, card in pending.items():
        always = actions.replace_ranks(env, current, card)
        active = actions.scope(env, card["scope"])
        result[key] = np.where(active[:, None], always, current)
        result[key+"_all"] = always
        masks[key] = active
    if "invalid" in env:
        for order in result.values():
            order[env["invalid"]] = -1
    return result, masks


def reveal(rows, ranks):
    observed = [(c.cid, c.herbs) for c in rows]
    ids = {h: j for j, h in enumerate(rows[0].vocabulary)}
    y = np.zeros((len(rows), len(ids)), bool)
    for i, (_, herbs) in enumerate(observed):
        y[i, [ids[h] for h in herbs]] = True
    hits = {}
    for key, r in ranks.items():
        positive = np.take_along_axis(y, r, 1) & (r >= 0)
        hits[key] = np.stack([positive[:, :5].sum(1), positive.sum(1)], axis=1)
    return digest(observed), hits


def trial(mask, on, always, ref):
    if not np.array_equal(on[~mask], ref[~mask]) or not np.array_equal(on[mask], always[mask]):
        raise ValueError("nonlocal change")
    return {"inside": int(mask.sum()), "outside": int((~mask).sum()),
            "in_gain": (on-ref).sum(0).tolist(), "out_gain": (always-ref)[~mask].sum(0).tolist()}


def utility(delta):
    return 16*delta[0]+delta[1]


def choose(ledger, pending, stage):
    if len(ledger) != 2 or not all(set(h["candidates"]) == set(pending) for h in ledger):
        raise ValueError("require two matched post-proposal windows")
    best, selected = 0., None
    for k, card in pending.items():
        obs = [h["candidates"][k] for h in ledger]
        a = sum(v["inside"] for v in obs)
        b = sum(v["outside"] for v in obs)
        gains = [utility(v["in_gain"]) for v in obs]
        delta5 = sum(v["in_gain"][0] for v in obs)
        other = sum(utility(v["out_gain"]) for v in obs)
        if min(gains) <= 0 or delta5 < 0 or a < MIN_SUPPORT:
            continue
        if card["scope"] != "all" and (not b or sum(gains)*b <= other*a):
            continue
        value = sum(gains)*a/(a+250)
        if value > best:
            selected = {"key": k, "stage": stage, "card": card, "rate": a/(a+b)}
            best = value
    return selected


def describe(env, batch, ranks, results, current, history, local, masked):
    info = {"阶段": len(history)+1, "探测": actions.PROBES, "阈值": actions.INTERVALS,
            "可选条件": actions.SCOPES if local else ["all"], "之前提案": history}
    if "draft" in env:
        info["固定参考"] = "所有方案最终分数都另加同一份冻结初稿的0.09倍线性名次加0.035倍倒数名次。"
    if masked:
        return dict(info, 说明="不提供结果、病例或晋升信息，请自行根据可用工具提出可迁移技能。")
    hit = results[current]

    def difference(mask):
        return {k: (results[k][mask]-hit[mask]).sum(0).tolist() for k in actions.PROBES}

    whole = difference(np.ones(len(batch), bool))
    regions = {}
    for s in actions.SCOPES:
        m = actions.scope(env, s)
        regions[s] = [int(m.sum()), difference(m)]
    examples = []
    for k in sorted(whole, key=lambda x: -utility(whole[x]))[:3]:
        d = results[k][:, 0]-hit[:, 0]
        for j in (int(d.argmax()), int(d.argmin())):
            if d[j] == 0:
                continue
            c = batch[j]
            def front(name, index=j, vocab=c.vocabulary):
                return [vocab[n] for n in ranks[name][index, :5] if n >= 0]
            examples.append([k, int(d[j]), c.text[:90], [s for s in regions if actions.scope(env, s)[j]],
                             front(current), front(k), list(c.herbs[:20])])
    return dict(info, 比较对象=current, 本窗例数=len(batch), 全窗探测相对现任净增=whole,
                各条件内例数与相对现任净增=regions, 探测净增主治条件现任探测真值=examples)


def partial(env, ids):
    return {k: v if k == "p" else v[ids] for k, v in env.items()}


def config(rows, env, masked, groups):
    return {"version": 1, "masked": masked, "source": digest(plan(rows)), "vocab": digest(rows[0].vocabulary),
            "schedule": digest(groups), "evidence": {k: array_hash(v) for k, v in env.items()},
            "prompt": digest(PROMPT), "probes": actions.PROBES, "thresholds": {k: list(v) for k, v in actions.INTERVALS.items()},
            "support": MIN_SUPPORT, "ask": list(ASK), "select": list(DECIDE)}


def run(rows, env, out: Path, client, *, masked=False, stop=None):
    verify_split([], rows)
    if not rows or any(c.split != "train" for c in rows):
        raise ValueError("training cases only")
    groups = schedule(rows, 8)
    cfg = config(rows, env, masked, groups)
    with directory_lock(out):
        dest = out / "state.json"
        state = read_json(dest) if dest.exists() else {
            "config": cfg, "history": [], "adopted": [], "pending": {}, "proposals": []}
        if state["config"] != cfg or len(state["history"]) > 8:
            raise ValueError("different local study")
        for i, indices in enumerate(groups):
            if stop is not None and i >= stop:
                break
            batch = [rows[j] for j in indices]
            path = out / "rollouts" / f"{i:02d}.json"
            memo = out / "feedback" / f"{i:02d}.json"
            if i < len(state["history"]):
                old, record = read_json(path), state["history"][i]
                if old["plan"] != plan(batch) or digest(old) != record["rollout"]:
                    raise ValueError("corrupt plans")
                if digest([(c.cid, c.herbs) for c in batch]) != record["reveal"]:
                    raise ValueError("corrupt training labels")
                if i in ASK and digest(read_json(memo)) != record["feedback"]:
                    raise ValueError("corrupt feedback")
                continue
            part = partial(env, indices)
            active, pending = state["adopted"], state["pending"]
            ranks, masks = candidate_matrix(part, active, pending, [r.key for r in batch])
            payload = {"plan": plan(batch), "library": list(active), "challengers": pending,
                       "masks": {k: v.tolist() for k, v in masks.items()},
                       "rankings": {k: a.tolist() for k, a in ranks.items()}}
            if path.exists() and read_json(path) != payload:
                raise ValueError("uncommitted forecast changed")
            save_json(path, payload)
            truth, hits = reveal(batch, ranks)
            record = {"n": len(batch), "rollout": digest(payload), "reveal": truth,
                      "active": [c["key"] for c in active], "totals": {k: v.sum(0).tolist() for k, v in hits.items()},
                      "candidates": {k: trial(m, hits[k], hits[k+"_all"], hits["current"]) for k, m in masks.items()}}
            state["history"].append(record)
            compare = "current"
            if i in DECIDE:
                chosen = choose(state["history"][-2:], pending, i//2)
                if chosen:
                    active.append(chosen)
                    compare = record["adopt"] = chosen["key"]
                state["pending"] = {}
            if i in ASK:
                info = describe(part, batch, ranks, hits, compare, state["proposals"], i > 0, masked)
                if not masked:
                    info.update(当前已启用=list(active), 最近候选与现任的配对结果=[
                        r["candidates"] for r in state["history"][-2:]])
                reply = request(client, PROMPT, info, "local_edits")
                evidence = {"packet": info, "response": reply.data, "ok": reply.ok}
                save_json(memo, evidence)
                record["feedback"] = digest(evidence)
                next_cards = {f"s{1+i//2}_{j}": c for j, c in enumerate(actions.proposals(reply, i > 0), 1)}
                state["proposals"].append(next_cards)
                state["pending"] = next_cards
            checkpoint(dest, state)
            print(out.name, i+1, record.get("adopt", "-"), len(state["pending"]), flush=True)
    return state
