"""Let a frozen agent learn when overlapping text fragments deserve independent credit."""
from __future__ import annotations

from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .counterexample import Counterexamples, learn
from .evolve import feedback, judge, stream_order, windows
from .program import expression, triggers
from .repair import displacements, grade, prospective

CREDIT = """你在学习怎样从方书原文预测原始药物标签，仅研究数据。请对照本轮预测与揭晓、换位得失、前期已测试技能的逐行P@5与P@20，提出3条可迁移的排序技能。前5的得分占八成。没有验证和测试答案。特别关注成串的重叠片段同时支持一味药时，哪些信号受到了重复奖励。单纯提拔所有罕见药会伤害正确的常用药。
每条技能用一个表达式rank，为一例主治的每个标签给出最终分数。变量定义和旧技能不同。P是该标签历史出现率。A是主治中各原文片段带来的标签出现率增量之和，已经扣掉背景、平滑、除以匹配数平方根，并对过长病例做了折减。B、X、Q依次是核算1、2、3次重叠后的增量，计量单位相同。每次都从原来的证据里扣掉同一批历史病例中其他片段已经解释的部分，其他片段的贡献用上一遍结果估计。这些是替代关系，不应反复加。W是片段数。J是原智能体上轮不看草稿时的完整分数（含背景）。D是同一DeepSeek的原始草稿信号，第一名1至第二十名0.05，R是草稿名次倒数。某标签未提及或者整份草稿未采样时均为0。前期很少有草稿，最后两轮和部署时每例有草稿。
请用事实解释每个技能。一个方向是以概率为尺度，背景只保留一次，尝试充分使用Q。开发探索给出的量级提示，经过三次核算的原文增量可乘约1到1.6，草稿D和R的总增量约0.1到0.16。第二个方向是让该药背景率影响其强证据的可信度，例如用小于0.5的幂对有支持的低背景候选适当补偿。第三个方向是根据反馈修订成功技能或另想办法，例如处理短句或与原技能J的分歧。你可以质疑上述提示。避免全体加同一常数。
表达式必须实际用到B X Q中至少一项，只支持P A B X Q W J D R、实数、括号、+ - * / **、sqrt、log、log1p、tanh、abs、min、max。防止除零和溢出。只输出JSON对象 {"skills":[{"lesson":"从什么样的正反例总结出怎样的经验，80字以内","rank":"表达式"}]}。"""


SEPARATE = """
改变程序接口。这一轮完全移除J。先前的智能体把包含全部原文的J再次加给同样来自原文的增量，还在多轮写成相同公式。它在草稿稀少的窗口占优，却在有完整草稿的后两窗都输给原技能。你需要从错误中重新发现可迁移的程序。
系统自动加一次P。请你给每个程序各写两个表达式。text只用A B X Q W P，必须用到B或X或Q至少一种，表示原文对当前标签额外的正或负支持。保留负证据，优先探索直接使用Q，不能反复把B X Q取最大，取最大会消灭负证据。尝试将相对背景的特异性与足够的常用药支持兼顾。draft用D R P W Q表示草稿额外支持，系统会自动扣掉D=R=0时的同公式输出。两个表示相互独立。最终rank=P+text+draft，不需要你输出rank。
下一轮只能用已揭晓经历区分程序优劣。一个方案探索Q占主要地位的简单技能。第二个尝试根据P用平滑的幂次调整三次核算证据，如以0.10为中间背景、加0.02到0.05防止极低频噪声，并以0.15至0.45之间的指数适度调整原文证据。第三个从成败例出发自行拟定迥异的迁移方案。草稿的可靠性以最后两窗为准。请依据反馈修订。只回复JSON对象 {"skills":[{"lesson":"经验依据","text":"原文增量","draft":"草稿增量"}]}。
"""


ROUTE = """你是从中药古籍病例中自主学习技能的冻结智能体。只预测原始标签，不提供诊疗建议。系统给了前一窗原主治、预测、答案和每个既有技能在后续病例的实际换位胜负。你的任务是总结新的决策程序。前五逐行命中占八成，前二十占两成。
错误观察是一个主治中相互覆盖的片段可能把同一个事实重复计票。之前的草稿常把高频标签挤到前五，也能保留长尾标签。之前的技能把同一证据反复相加，有时还把草稿分写得比背景大10倍。现在每条技能先按片段丰富度分流，再为简述与详述各选一种采信规则。你决定是否需要分流、采用哪层证据、强度、低频补偿和草稿校准。新规则要在未来病例反复检验。早期训练窗口每两千例仅约32份草稿，最后两窗和部署时每例都有。
每个程序包含：
lesson 简述从本轮正反例得出的依据。cut 以可复用原文片段数W为界，整数0至120。W不超过cut用brief，其余用rich，cut为0则仅用rich。短句一般小于16，长描述一般大于60。brief和rich各为含以下字段的对象。
source 只选一种字符串。A为主治各片段相对背景的额外支持之和，已经做过样本回缩、平方根缩放，并折减超长病例的贡献。B、X、Q分别核算一次、两次和三次共同证据，即对每片段扣除同例其他片段已经解释的贡献。Q保留的信号更有独立性，可能纠偏过头。旧技能可用J，已扣背景。信号有正负。
gain 该证据强度，实数0.5至2。power 低频补偿指数，实数-0.2至0.6，0表示不补偿。smooth 平滑背景率，实数0.01至0.15。P为历史出现率，证据实际乘gain和((0.1+smooth)/(P+smooth))**power。linear 草稿线性名次分的信任强度，实数0至0.2。reciprocal 草稿倒数名次分的强度，实数0至0.15。最终分数为P加一次原文证据加两项草稿增量。
提出三条有实质差别、对长短主治有根据的技能。第一条以Q为主，考察增益量级1到1.6和总草稿量级0.1到0.16。第二条探索对低背景药用0.15到0.45的幂次适度补偿。第三条自由归纳，结合前瞻胜负和错例修订。不要照抄已经失败的规则。输出严格JSON对象 {"skills":[{"lesson":"经验依据","cut":整数,"brief":{"source":"层名","gain":实数,"power":实数,"smooth":实数,"linear":实数,"reciprocal":实数},"rich":同样六个字段的对象}]}。"""


def routed_cards(reply):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    cards = []
    for item in reply.data["skills"][:3]:
        try:
            cut, lesson = item["cut"], item["lesson"]
            if (type(cut) is not int or not 0 <= cut <= 120 or not isinstance(lesson, str)
                    or not lesson.strip() or len(lesson) > 350):
                continue
            parts = {}
            for name in ("brief", "rich"):
                rule = item[name]
                source = rule["source"]
                if source not in {"A", "B", "X", "Q", "J"}:
                    raise ValueError("unknown source")
                fields = {}
                for key, lo, hi in (("gain", .5, 2), ("power", -.2, .6), ("smooth", .01, .15),
                                    ("linear", 0, .2), ("reciprocal", 0, .15)):
                    value = rule[key]
                    if type(value) not in (float, int) or not lo <= value <= hi:
                        raise ValueError("unsafe parameter")
                    fields[key] = value
                parts[name] = {"source": source, **fields}
            if cut == 0:
                parts["brief"] = parts["rich"]
            cards.append({"lesson": lesson, "rank": {"cut": cut, **parts}})
        except (KeyError, ValueError, TypeError):
            continue
    return cards


def route(rule, env):
    def score(branch):
        x = env[branch["source"]]
        if branch["source"] == "J":
            x = x-env["P"]
        smooth = branch["smooth"]
        ratio = (.1+smooth)/(env["P"]+smooth)
        return (env["P"] + x*branch["gain"]*ratio**branch["power"] +
                env["D"]*branch["linear"] + env["R"]*branch["reciprocal"])

    if not rule["cut"]:
        return score(rule["rich"])
    return np.where(env["W"] <= rule["cut"], score(rule["brief"]), score(rule["rich"]))


def separate_cards(reply):
    import ast
    import re

    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    result = []
    for card in reply.data["skills"][:3]:
        try:
            raw, draft = card["text"], card["draft"]
            if not isinstance(raw, str) or not isinstance(draft, str):
                continue
            slots = []
            for expr in (raw, draft):
                expression(expr, False)
                nodes = ast.walk(ast.parse(expr.strip(), mode="eval"))
                slots.append({v.id for v in nodes if isinstance(v, ast.Name) and len(v.id) == 1})
            if (not slots[0] <= set("ABXQWP") or not slots[0] & set("BXQ")
                    or not slots[1] <= set("DRPWQ") or not slots[1] & set("DR")):
                continue
            null = re.sub(r"\b[DR]\b", "0", draft)
            combined = f"P+({raw})+(({draft})-({null}))"
            expression(combined, False)
            if isinstance(card["lesson"], str) and 0 < len(card["lesson"]) <= 350:
                result.append({"lesson": card["lesson"], "rank": combined})
        except (KeyError, ValueError, TypeError, SyntaxError, RecursionError):
            continue
    return result


def parse(reply):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    accepted = []
    for skill in reply.data["skills"][:3]:
        try:
            rule = skill["rank"]
            why = skill["lesson"]
            if (not isinstance(why, str) or not why.strip() or len(why) > 350
                    or not isinstance(rule, str) or not any(x in rule for x in "BXQ") or "Y" in rule):
                continue
            expression(rule, False)
            accepted.append({"lesson": why, "rank": rule})
        except (KeyError, ValueError, TypeError, SyntaxError, RecursionError):
            continue
    return accepted


def incidence(rows, ids):
    from scipy.sparse import csr_matrix

    columns, ends = array("i"), array("i", [0])
    for c in rows:
        columns.extend(ids[t] for t in triggers(c.text, ()) if t in ids)
        ends.append(len(columns))
    return csr_matrix((np.ones(len(columns), np.float32), columns, ends), shape=(len(rows), len(ids)))


def evidence(past, seen, vocab, chunk=32):
    """Compile historical cue tables in blocks of labels. All data are revealed training cases."""
    if (not past or any(c.split != "train" for c in past) or len(past) != len(seen)
            or {c.cid for c in past} != seen or chunk < 1):
        raise ValueError("expected exactly the revealed prefix")
    freq = Counter(t for c in past for t in triggers(c.text, ()) if t.startswith("T"))
    ids = {t: i for i, t in enumerate(sorted(t for t, n in freq.items() if n >= 2))}
    x = incidence(past, ids)
    y = np.zeros((len(past), len(vocab)), np.float32)
    for i, c in enumerate(past):
        y[i, [vocab[h] for h in c.herbs]] = 1.
    scale = 1/np.sqrt(np.asarray(x.sum(1))+2)
    w = 6*scale
    support = x.T @ w
    # Exclude the focal fragment's own contribution to the local AND background averages.
    diagonal = (x.T @ (w*scale))*(1-support/w.sum())
    for j in range(0, len(vocab), chunk):
        sl = slice(j, j+chunk)
        wy = w*y[:, sl]
        raw = x.T @ wy - support*(wy.sum(0)/w.sum())
        credit = raw/(support+6)
        tables = [credit]
        for _ in range(3):
            explained = (x @ credit)*scale
            centered = explained - (w*explained).sum(0)/w.sum()
            shared = x.T @ (w*centered) - diagonal*credit
            credit = (raw - .35*shared)/(support+6)
            tables.append(credit)
        yield sl, ids, tables


def signals(book, past, queries, incumbent, drafts):
    if any(c.cid in book.seen for c in queries):
        raise ValueError("self exposure")
    shape = (len(queries), len(book.idx))
    env = {key: np.zeros(shape, np.float32) for key in "ABXQJDR"}
    env["P"] = (book.total+.1)/(len(past)+1)
    for i, case in enumerate(queries):
        obs = book.evidence(case, drafts.get(case.key, ()))
        raw = book.scores(incumbent, obs, use_draft=False)
        if raw is None:
            raise ValueError("invalid inherited skill")
        env["J"][i], env["D"][i], env["R"][i] = raw, obs[1], obs[2]
    z = None
    for sl, ids, tables in evidence(past, book.seen, book.idx):
        if z is None:
            z = incidence(queries, ids)
            env["W"] = np.asarray(z.sum(1))
        for name, table in zip("ABXQ", tables, strict=True):
            env[name][:, sl] = (z @ table)/np.sqrt(env["W"]+2)
    return env


def rank(book, skill, env, queries, drafts):
    with np.errstate(all="ignore"):
        rule = skill["rank"]
        raw = route(rule, env) if isinstance(rule, dict) else expression(rule, False)(env)
        scores = np.broadcast_to(raw, env["A"].shape)
    return {c.key: book.ranking(s) if np.isfinite(s).all() and (c.key not in drafts or drafts[c.key]) else []
            for c, s in zip(queries, scores, strict=True)}


def plan(book, past, rows, incumbent, drafts, cards):
    queries = list({c.key: c for c in rows}.values())
    baseline = {}
    for c in queries:
        obs = book.evidence(c, drafts.get(c.key, ()))
        baseline[c.key] = book.execute(incumbent, obs) if c.key not in drafts or drafts[c.key] else []
    env = signals(book, past, queries, incumbent, drafts) if cards else {}
    return {"plan": [{"cid": c.cid, "key": c.key} for c in rows], "arms": [baseline], "cards": cards, "drafts": drafts,
            "incumbent": incumbent, "shadows": [rank(book, card, env, queries, drafts) for card in cards]}


def previous(info):
    skill = dict(info["skill"])
    repair = info.get("practised") or info.get("repair")
    if repair:
        skill["repair"] = repair
    return skill


def run(train, source, out: Path, llm, full, *, seed=42, cold=64, size=2048, start=6, stop=None, replay=False,
        separate=False, routed=False):
    if separate and routed:
        raise ValueError("choose one interface")
    prompt = ROUTE if routed else CREDIT + (SEPARATE if separate else "")
    parser = routed_cards if routed else separate_cards if separate else parse
    batches = list(windows(stream_order(train, seed), cold, size))
    if len({c.cid for c in train}) != len(train) or start < 1:
        raise ValueError("only unique training rows after the cold window")
    if set(full) != {c.key for b in batches[-2:] for c in b}:
        raise ValueError("full drafts must cover exactly the last two training windows")
    cfg = {"input": digest([(c.cid, c.key) for c in train]), "seed": seed, "start": start,
           "size": size, "cold": cold, "drafts": digest(full), "prompt": digest(prompt),
           "vocab": digest(train[0].vocabulary), "protocol": 1}
    prior = read_json(source / "state.json")["history"]
    book = Counterexamples(train[0].vocabulary)
    past = []
    with directory_lock(out):
        target = out / "state.json"
        state = read_json(target) if target.exists() else {"config": cfg, "history": []}
        if state["config"] != cfg or (replay and len(state["history"]) != len(batches)):
            raise ValueError("different or incomplete credit study")
        for i, batch in enumerate(batches):
            if stop is not None and i >= stop:
                break
            original = read_json(source / "rollouts" / f"{i:03d}.json")
            if (digest(original) != prior[i]["rollout"]
                    or original["plan"] != [{"cid": c.cid, "key": c.key} for c in batch]):
                raise ValueError("changed prior rollout")
            path = out / "rollouts" / f"{i:03d}.json"
            committed = i < len(state["history"])
            if committed:
                info = state["history"][i]
                payload = read_json(path)
                if info["rollout"] != digest(payload) or info["source"] != digest(original):
                    raise ValueError("changed artifact")
            else:
                if i <= start:
                    payload = {"plan": original["plan"], "arms": original["arms"][:1],
                               "cards": [], "shadows": [], "drafts": original["drafts"]}
                else:
                    drafts = {c.key: full[c.key] for c in batch} if i >= len(batches)-2 else original["drafts"]
                    payload = plan(book, past, batch, previous(prior[i-1]), drafts, prospective(state))
                save_json(path, payload)
            revealed = [(c.cid, c.herbs) for c in batch]
            if digest(revealed) != prior[i]["reveal"]:
                raise ValueError("different source labels")
            for c, (_, herbs) in zip(batch, revealed, strict=True):
                learn(book, c, herbs, original["arms"][0])
            past.extend(batch)
            if committed:
                if digest(revealed) != info["reveal"]:
                    raise ValueError("changed training labels")
                continue
            scores = judge(batch, payload["arms"] + payload["shadows"])[1]
            selected = grade(state, payload["cards"], scores, len(batch))
            if start <= i < len(batches)-1:
                packet = {**feedback(batch, payload["arms"][0], book), "候选": payload["cards"],
                          "换位": displacements(batch, payload), "有草稿": len(payload["drafts"]),
                          "对照及各程序": scores, "已通过": selected}
                reply = request(llm, prompt, packet, "credit")
                save_json(out / "feedback" / f"{i:03d}.json", {"packet": packet, "reply": reply.raw})
                for card in parser(reply):
                    known = state.setdefault("proposed", [])
                    if separate and card["rank"].replace(" ", "") in {r.replace(" ", "") for r in known}:
                        continue
                    if card["rank"] in known:
                        continue
                    known.append(card["rank"])
                    state.setdefault("repairs", []).append({"skill": card, "windows": 0, "n": 0,
                                                             "wins": 0, "losses": 0, "net": 0.})
            state["history"].append({"step": len(past), "rollout": digest(payload), "source": digest(original),
                                     "reveal": digest(revealed), "scores": scores, "selected": selected})
            checkpoint(target, state)
            print(i, len(past), selected, [x["row_p5"] for x in scores], flush=True)
    return state, book, past, previous(prior[len(state["history"])-1]) if len(state["history"]) >= 2 else None
