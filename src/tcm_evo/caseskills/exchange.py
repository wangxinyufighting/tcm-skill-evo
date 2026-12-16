"""Prospective case-level rank edits. Keep an incumbent unless changes also protect coverage and tail hits."""
from __future__ import annotations

import math

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

COLD = {"任务": "无病例的冷启动。仅给一份跨全体主治的常见标签先验排序。"}
PROMPT = """你是从连续揭晓的训练病例中自己学习排名技能的冻结智能体。任务仅为方书已有标签恢复。每步先提交排名，事后收到反馈。测试时只执行你的技能程序，没有语言模型草稿。根据证据提出三条可检验、互不相同的程序。程序不得记录病例或药名，要能处理未见主治。
阅读程序用历史训练数据统计每个标签的出现率 P 和相对背景的增减量。每种阅读都扣除重叠线索已解释的部分。votes 依次分给连续一到四字片段、相距一到三位有序字对、区分前后半位置的一到三字片段。票为0到20的整数，不全为0，按比例归一。X 为三种增减量的加权均值，D 为三者最大与最小之差。最终分数 P + gain * (X + contrast * D) * (0.13/(P+0.03))**power。gain 控制证据强度，范围0.5到2，power 调整低背景标签的补偿，范围-0.2到0.6，contrast 范围-0.5到0.5，正值奖励见解不一的标签，负值偏爱一致意见。cut 是0到120的整数，有效连续片段数不超过 cut 时使用 brief，否则用 rich，cut 为0一律用 rich。每一支都需完整。
每条教训解释哪些证据支持你的改动，尝试纠正失败、保留长尾和尝试相反假设。每次只按本行真实参考计，反馈三个数依次为 P@5、P@20 和非高频前20的正确标签占前五个位置的比例，均为百分数。起点仅看连续片段。要超过起点与现任，至少两窗前五净改善，累计前五提升，前二十和长尾均不下降。探测程序本身不会入选。
只输出JSON对象 {"skills":[{"lesson":"经验与依据","cut":0,"brief":{"votes":[1,1,1],"gain":1.2,"power":0.32,"contrast":0},"rich":{"votes":[1,1,1],"gain":1.2,"power":0.32,"contrast":0}}]}。"""


def fixed(votes, gain=1.2, power=.32, contrast=0.):
    line = {"votes": votes, "gain": gain, "power": power, "contrast": contrast}
    return {"cut": 0, "brief": line, "rich": line}


PROBES = {"start": fixed([1, 0, 0]), "gap": fixed([0, 1, 0]), "half": fixed([0, 0, 1]),
          "uniform": fixed([1, 1, 1]), "low": fixed([1, 1, 1], power=.48),
          "high": fixed([1, 1, 1], power=.16), "agree": fixed([1, 1, 1], contrast=-.18),
          "disagree": fixed([1, 1, 1], contrast=.18)}


def parse(item):
    if set(item) != {"lesson", "brief", "rich", "cut"} or not isinstance(item["lesson"], str):
        raise ValueError("wrong schema")
    if not 0 < len(item["lesson"].strip()) <= 420:
        raise ValueError("invalid lesson")
    out = {"lesson": item["lesson"], "cut": number(item["cut"], 0, 120, integer=True)}
    for name in ("brief", "rich"):
        b = item[name]
        if set(b) != {"votes", "gain", "power", "contrast"}:
            raise ValueError("invalid fields")
        vs = b["votes"]
        if not isinstance(vs, list) or len(vs) != 3 or not any(vs):
            raise ValueError("invalid votes")
        v = [number(x, 0, 20, integer=True) for x in vs]
        out[name] = {"votes": [i//math.gcd(*v) for i in v], "gain": number(b["gain"], .5, 2),
                     "power": number(b["power"], -.2, .6), "contrast": number(b["contrast"], -.5, .5)}
    if not out["cut"] or out["brief"] == out["rich"]:
        out.update(cut=0, brief=out["rich"])
    return out


def propose(reply, cards):
    seen = {digest([c["cut"], c["brief"], c["rich"]]) for c in cards.values()}
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return
    for raw in reply.data["skills"][:3]:
        try:
            program = parse(raw)
        except (TypeError, KeyError, ValueError):
            continue
        key = digest([program["cut"], program["brief"], program["rich"]])
        if key not in seen:
            cards[f"v{len(cards)+1:02d}"] = program
            seen.add(key)


def predict(env, card):
    p = env["original_prior"]
    s, g, h = (env["original_"+mode] for mode in ("span", "gap", "half"))
    spread = np.maximum(np.maximum(s, g), h) - np.minimum(np.minimum(s, g), h)

    def score(rule):
        a, b, c = rule["votes"]
        x = (a*s+b*g+c*h)/(a+b+c)
        return p + rule["gain"]*(x+rule["contrast"]*spread)*(.13/(p+.03))**rule["power"]

    scores = score(card["rich"])
    if card["cut"]:
        scores = np.where(env["original_width"] <= card["cut"], score(card["brief"]), scores)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite score")
    return np.argsort(-scores, kind="stable")[:, :20].tolist()


def choose(history, active, *, protect=True):
    winner, gain = active, 0
    for name in history[-1]["totals"]:
        if not name.startswith("v") or name == active:
            continue
        common = [h for h in history if {active, name} <= h["totals"].keys()]
        if len(common) < 2:
            continue
        points = []
        for ref in dict.fromkeys(["start", active]):
            d = np.asarray([h["totals"][name] for h in common])-np.asarray([h["totals"][ref] for h in common])
            p5, p20, tail = d.sum(0)
            objective = 16*d[:, 0]+d[:, 1]
            if protect:
                if p5 <= 0 or p20 < 0 or tail < 0 or (d[:, 0] > 0).sum() < 2:
                    break
            elif p5 < 0 or objective.sum() <= 0 or (objective > 0).sum() < 2:
                break
            points.append(float(objective.sum())/(1000+sum(h["n"] for h in common)))
        else:
            if min(points) > gain:
                winner, gain = name, min(points)
    return winner


def reveal(batch, rankings, head):
    labels = [(c.cid, c.herbs) for c in batch]
    ids = {h: j for j, h in enumerate(batch[0].vocabulary)}
    true = [{ids[h] for h in hs} for _, hs in labels]
    totals, details = {}, {}
    for key, rows in rankings.items():
        detail = []
        for r, gold in zip(rows, true, strict=True):
            hits = set(r[:5]) & gold
            detail.append([len(hits), len(set(r) & gold), len(hits - head)])
        totals[key] = np.asarray(detail).sum(0).tolist()
        details[key] = detail
    return digest(labels), totals, details


def feedback(rows, rollout, state, totals, details):
    n = len(rows)
    active = rollout["active"]
    packet = {"轮次": len(state["history"]), "已写程序": state["cards"], "固定探测": PROBES}
    if state["config"]["masked"]:
        return dict(packet, 说明="仅有工具说明和先前提案，本组不提供成绩或案例。")
    vocab = rows[0].vocabulary
    ranks = rollout["rankings"]
    examples = []
    for name in sorted(totals, key=lambda k: -totals[k][0])[:3]:
        diff = [(x[2]-b[2], x[0]-b[0]) for x, b in zip(details[name], details[active], strict=True)]
        for j in [max(range(n), key=diff.__getitem__), min(range(n), key=diff.__getitem__)]:
            if diff[j] == (0, 0):
                continue
            examples.append([name, rows[j].text[:96], [vocab[i] for i in ranks[active][j][:5]],
                             [vocab[i] for i in ranks[name][j][:5]], list(rows[j].herbs)[:20]])
    scores = {name: [round(100*v/(k*n), 4) for v, k in zip(count, (5, 20, 5))]
              for name, count in totals.items()}
    return dict(packet, 本次启用=active, 下次启用=state["active"], 数量=n, 本次成绩=scores,
                对照主治现任前五对照前五真值=examples)


def run(rows, env, out, client, *, masked=False, stop=None):
    verify_split([], rows)
    if not rows or any(r.split != "train" for r in rows):
        raise ValueError("only training rows")
    groups = schedule(rows, 6)
    head = set(np.argsort(-env["original_prior"], kind="stable")[:20].tolist())
    config = {"protocol": 1, "prompt": digest(PROMPT), "masked": masked, "probes": PROBES,
              "inputs": digest(plan(rows)), "vocabulary": digest(rows[0].vocabulary),
              "schedule": digest(groups), "evidence": {k: array_hash(v) for k, v in env.items()}}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": config, "cards": {}, "active": "start",
                                                        "loose": "start", "history": []}
        if state["config"] != config or len(state["history"]) > len(groups):
            raise ValueError("changed experiment")
        for i, indices in enumerate(groups):
            if stop is not None and i >= stop:
                break
            batch = [rows[j] for j in indices]
            dest = out / "rollouts" / f"{i:02d}.json"
            info = out / "feedback" / f"{i:02d}.json"
            if i < len(state["history"]):
                entry = state["history"][i]
                old = read_json(dest)
                if entry["rollout"] != digest(old) or old["plan"] != plan(batch):
                    raise ValueError("changed forecast")
                if entry["reveal"] != digest([(r.cid, r.herbs) for r in batch]):
                    raise ValueError("changed training outcomes")
                if "feedback" in entry and entry["feedback"] != digest(read_json(info)):
                    raise ValueError("changed response")
                continue
            part = {k: v if k.endswith("_prior") else v[indices] for k, v in env.items()}
            arms = {**PROBES, **state["cards"]}
            payload = {"plan": plan(batch), "active": state["active"], "programs": arms,
                       "rankings": {k: predict(part, c) for k, c in arms.items()}}
            if dest.exists() and read_json(dest) != payload:
                raise ValueError("conflicting trial")
            save_json(dest, payload)
            label_hash, totals, details = reveal(batch, payload["rankings"], head)
            entry = {"rollout": digest(payload), "reveal": label_hash, "active": state["active"],
                     "loose": state["loose"], "totals": totals, "n": len(batch)}
            state["history"].append(entry)
            state["active"] = entry["selected"] = choose(state["history"], state["active"])
            state["loose"] = entry["relaxed"] = choose(state["history"], state["loose"], protect=False)
            if i < 4:
                packet = feedback(batch, payload, state, totals, details)
                reply = request(client, PROMPT, packet, "exchange")
                record = {"packet": packet, "response": reply.data, "ok": reply.ok}
                save_json(info, record)
                entry["feedback"] = digest(record)
                propose(reply, state["cards"])
            checkpoint(path, state)
            print(out.name, i+1, len(state["cards"]), state["active"], state["loose"], flush=True)
    return state
