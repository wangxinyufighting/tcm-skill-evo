"""Learn a bounded second decision for multi-reference tasks, on the original prospective rollouts."""
from __future__ import annotations

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .reading_stream import percent, schedule, summarize
from .readings import associations
from .recipes import forecast, number, score
from .transfer import plan, verify_split

PROMPT = """你是古籍方书数据的排序智能体。本轮只学习如何在多参考任务下处理同症异方，不提供诊疗建议。主程序已根据原文提出二十个标签。你只能用历史同症标签分布调整顺序，每行始终交一套排名。真值揭晓后可学习何时调整。R5、R20是每行与自己原方的前5、前20准确率。M5对同一组的参考方取命中最多的一张。目标是增加M5，同时保留每行可区分性。所有差值以百分点表示。累计R5相对不改动损失超过0.6个百分点的程序不会采用。
已揭晓训练中有N例具有完全相同的有序症状词组。没有历史同组时不改动。average是这N例的药名出现率。conditioned按历史标签与主程序前五的重合数加权统计了出现率。两者均有平滑，无法访问任何历史整方。系统为每个药累加额外支持 amount*N/(N+shrink)*((1-mix)*average+mix*conditioned)。
请根据本轮各项实际得失、具体错例、已有程序的后续效果，用以下要素写三个彼此有差异的技能。一个保守控制代价，一个充分改善同组匹配，一个根据成败的具体条件设计。amount为实数0.05至2.5，mix为实数0到1。shrink为1到600的整数。minimum为限制启用的N下限，整数1到600。margin是保护原文个性的容忍度，实数0.01到0.7。每一步只能选择相对未选中的原分最高者落后不超过margin的标签，再从允许的标签中挑加分后最好的，做20步。可以按数据的支持程度与文本确定程度控制风险。不能改变评价方式或预测后挑结果。
只返回JSON对象 {"skills":[{"lesson":"病例与实测成败依据","amount":实数,"mix":实数,"shrink":整数,"minimum":整数,"margin":实数}]}。"""

# These diagnostics can be inspected after the reveal but cannot be promoted.
PROBES = {name: {"amount": a, "mix": mix, "shrink": 40, "minimum": 1, "margin": limit}
          for name, a, mix, limit in (("weak", .3, .5, .1), ("average", .8, 0, .35),
                                     ("conditioned", .8, 1, .35), ("strong", 1.6, 1, .5))}


def proposals(reply, known):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    result = []
    for item in reply.data["skills"][:3]:
        try:
            lesson = item["lesson"]
            if (set(item) != {"lesson", "amount", "mix", "shrink", "minimum", "margin"}
                    or not isinstance(lesson, str) or not 1 <= len(lesson.strip()) <= 400):
                continue
            spec = {"amount": number(item["amount"], .05, 2.5), "mix": number(item["mix"], 0, 1),
                    "shrink": number(item["shrink"], 1, 600, integer=True),
                    "minimum": number(item["minimum"], 1, 600, integer=True),
                    "margin": number(item["margin"], .01, .7)}
            key = digest(spec)
            if key not in known:
                known.add(key)
                result.append(dict(spec, lesson=lesson))
        except (TypeError, KeyError, ValueError):
            continue
    return result


def order(scores, cues, rule, invalid):
    """Greedy constrained order. Exactly one ranked list is used at all cutoffs."""
    if rule is None:
        ranks = np.argsort(-scores, kind="stable")[:, :20]
    else:
        n = cues["support"]
        rate = (1-rule["mix"])*cues["average"] + rule["mix"]*cues["conditioned"]
        boost = np.where(n >= rule["minimum"], n/(n + rule["shrink"]), 0)
        adjusted = scores + rate*boost*rule["amount"]
        remaining = scores.copy()
        ranks = np.empty((len(scores), min(20, scores.shape[1])), np.int64)
        for j in range(ranks.shape[1]):
            accept = remaining >= remaining.max(1, keepdims=True)-rule["margin"]
            chosen = np.where(accept, adjusted, -np.inf).argmax(1)
            ranks[:, j] = chosen
            remaining[np.arange(len(chosen)), chosen] = -np.inf
    return [[] if bad else r.tolist() for bad, r in zip(invalid, ranks, strict=True)]


def choose(history, current):
    """Only use later paired observations. Compare to the unmodified reader and deployed rule."""
    winner, best = current, 0.
    for key in history[-1]["totals"]:
        if key == current or not key.startswith("g"):
            continue
        trials = [x for x in history if {key, current} <= x["totals"].keys()]
        if len(trials) < 2:
            continue
        n = sum(x["n"] for x in trials)
        gains = []
        for ref in dict.fromkeys(["reader", current]):
            diffs = np.array([[a-b for a, b in zip(h["totals"][key], h["totals"][ref], strict=True)]
                              for h in trials])
            p5, _, m5 = diffs.sum(0)
            if (m5 <= 0 or (diffs[:, 2] > 0).sum() < 2 or (ref == "reader" and p5 < -.006*n*5)):
                break
            gains.append((m5+p5*.5)/(n+1000))
        else:
            if min(gains) > best:
                winner, best = key, min(gains)
    return winner


def feedback(rows, state, ranks, totals, hits, gold, support, masked):
    packet = {"诊断动作": PROBES, "先前方案": state["cards"], "轮次": len(state["history"]), "例数": len(rows)}
    if masked:
        return dict(packet, 说明="这个对照组不给实际结果。")
    vocab = rows[0].vocabulary
    packet["已通过"] = state["active"]
    packet["R5_R20_M5"] = {k: percent(v, len(rows)) for k, v in totals.items()}
    packet["先前窗口实测"] = [{k: percent(v, h["n"]) for k, v in h["totals"].items()}
                                for h in state["history"][:-1]]
    trials = {}
    examples = []
    for k in PROBES:
        delta = np.array(hits[k])-np.array(hits["reader"])
        stats = []
        for lo, hi in ((1, 40), (40, 200), (200, 1000000)):
            valid = (support >= lo) & (support < hi)
            if valid.any():
                stats.append([lo, int(valid.sum()), percent(delta[valid].sum(0).tolist(), int(valid.sum()))])
        trials[k] = stats
        for j in (int((delta[:, 2]-delta[:, 0]).argmax()), int(delta[:, 0].argmax())):
            if not delta[j].any():
                continue
            examples.append([k, int(support[j]), rows[j].text[:80], [vocab[v] for v in ranks["reader"][j][:5]],
                             [vocab[v] for v in ranks[k][j][:5]], [vocab[v] for v in sorted(gold[j])[:18]],
                             delta[j].tolist()])
    return dict(packet, 诊断_组大小下限及例数和相对分差=trials, 诊断名及组数及主治及原前五及新前五及原方及命中变化=examples)


def run(past, rows, env, source, out, llm, *, masked=False, stop=None):
    """Use the reader actually deployed at each window, never the final reader retroactively."""
    verify_split(past, rows)
    if any(c.split != "train" or not c.cues for c in rows):
        raise ValueError("requires symptom-bearing training observations")
    prior = read_json(source / "state.json")
    batches = schedule(rows, prior["config"]["n"])
    rotation = prior["config"].get("rotation", 0)
    batches = batches[rotation:] + batches[:rotation]
    if digest(batches) != prior["config"]["schedule"]:
        raise ValueError("different window order")
    if len(batches) != len(prior["history"]):
        raise ValueError("unfinished first decision")
    config = {"source": digest(prior), "policy": digest([PROMPT, PROBES]), "masked": masked, "protocol": 1}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {
            "config": config, "active": "reader", "history": [], "cards": {}}
        if state["config"] != config:
            raise ValueError("changed study")
        for i, (ids, initial) in enumerate(zip(batches, prior["history"], strict=True)):
            if stop is not None and i >= stop:
                break
            batch = [rows[j] for j in ids]
            saved = read_json(source / "rollouts" / f"{i:02d}.json")
            if initial["rollout"] != digest(saved) or saved["plan"] != plan(batch):
                raise ValueError("different prior record")
            dest = out / "rollouts" / f"{i:02d}.json"
            if i < len(state["history"]):
                h = state["history"][i]
                if h["rollout"] != digest(read_json(dest)) or h["reveal"] != digest([(c.cid, c.herbs) for c in batch]):
                    raise ValueError("changed study data")
                if "feedback" in h and h["feedback"] != digest(read_json(out / "feedback" / f"{i:02d}.json")):
                    raise ValueError("changed feedback")
                continue
            view = {k: v if k.endswith("_prior") else v[ids] for k, v in env.items()}
            chosen = saved["programs"][saved["active"]]
            scores = score(view, chosen)
            memory = associations(past, batch, scores)
            arms = {"reader": None, **state["cards"], **PROBES}
            ranks = {k: order(scores, memory, v, view["invalid"]) for k, v in arms.items()}
            if (ranks["reader"] != saved["rankings"][saved["active"]]
                    or ranks["reader"] != forecast(view, chosen)):
                raise ValueError("prequential forecast mismatch")
            payload = {"plan": plan(batch), "base": initial["rollout"], "active": state["active"],
                       "programs": arms, "rankings": ranks}
            if dest.exists() and read_json(dest) != payload:
                raise ValueError("changed uncommitted plan")
            save_json(dest, payload)
            reveal, totals, hits, gold = summarize(batch, ranks, batch[0].vocabulary)
            if reveal != initial["reveal"]:
                raise ValueError("changed labels")
            entry = {"n": len(batch), "rollout": digest(payload), "active": state["active"], "reveal": reveal,
                     "totals": {k: totals[k] for k in ("reader", *state["cards"])}}
            state["history"].append(entry)
            state["active"] = entry["selected"] = choose(state["history"], state["active"])
            if i < len(batches)-2:
                data = feedback(batch, state, ranks, totals, hits, gold, memory["support"].ravel(), masked)
                reply = request(llm, PROMPT, data, "consensus")
                event = {"packet": data, "response": reply.data, "ok": reply.ok}
                entry["feedback"] = digest(event)
                save_json(out / "feedback" / f"{i:02d}.json", event)
                known = {digest({k: v for k, v in card.items() if k != "lesson"}) for card in state["cards"].values()}
                for skill in proposals(reply, known):
                    state["cards"][f"g{len(state['cards'])+1:02d}"] = skill
            checkpoint(path, state)
            print("consensus", i, entry["active"], state["active"], len(state["cards"]), flush=True)
    return state
