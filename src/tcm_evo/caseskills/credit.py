"""Let a frozen agent learn when overlapping text fragments deserve independent credit."""
from __future__ import annotations

from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from .agent import request
from .counterexample import Counterexamples, learn
from .evolve import feedback, judge, stream_order, windows
from .program import expression, triggers
from .repair import displacements, grade, prospective

CREDIT = """你在学习怎样从方书原文预测原始药物标签，仅研究数据。请对照本轮预测与揭晓、换位得失、前期已测试技能的逐行P@5与P@20，提出3条可迁移的排序技能。前5的得分占八成。没有验证和测试答案。特别关注成串的重叠片段同时支持一味药时，哪些信号受到了重复奖励。单纯提拔所有罕见药会伤害正确的常用药。
每条技能用一个表达式rank，为一例主治的每个标签给出最终分数。变量定义和旧技能不同。P是该标签历史出现率。A是主治中各原文片段带来的标签出现率增量之和，已经扣掉背景、平滑、除以匹配数平方根，并对过长病例做了折减。B、X、Q依次是核算1、2、3次重叠后的增量，计量单位相同。每次都从原来的证据里扣掉同一批历史病例中其他片段已经解释的部分，其他片段的贡献用上一遍结果估计。这些是替代关系，不应反复加。W是片段数。J是原智能体上轮不看草稿时的完整分数（含背景）。D是同一DeepSeek的原始草稿信号，第一名1至第二十名0.05，R是草稿名次倒数。某标签未提及或者整份草稿未采样时均为0。前期很少有草稿，最后两轮和部署时每例有草稿。
请用事实解释每个技能。一个方向是以概率为尺度，背景只保留一次，尝试充分使用Q。开发探索给出的量级提示，经过三次核算的原文增量可乘约1到1.6，草稿D和R的总增量约0.1到0.16。第二个方向是让该药背景率影响其强证据的可信度，例如用小于0.5的幂对有支持的低背景候选适当补偿。第三个方向是根据反馈修订成功技能或另想办法，例如处理短句或与原技能J的分歧。你可以质疑上述提示。避免全体加同一常数。
表达式必须实际用到B X Q中至少一项，只支持P A B X Q W J D R、实数、括号、+ - * / **、sqrt、log、log1p、tanh、abs、min、max。防止除零和溢出。只输出JSON对象 {"skills":[{"lesson":"从什么样的正反例总结出怎样的经验，80字以内","rank":"表达式"}]}。"""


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
        scores = np.broadcast_to(expression(skill["rank"], False)(env), env["A"].shape)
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


def run(train, source, out: Path, llm, full, *, seed=42, cold=64, size=2048, start=6, stop=None, replay=False):
    batches = list(windows(stream_order(train, seed), cold, size))
    if len({c.cid for c in train}) != len(train) or start < 1:
        raise ValueError("only unique training rows after the cold window")
    if set(full) != {c.key for b in batches[-2:] for c in b}:
        raise ValueError("full drafts must cover exactly the last two training windows")
    cfg = {"input": digest([(c.cid, c.key) for c in train]), "seed": seed, "start": start,
           "size": size, "cold": cold, "drafts": digest(full), "prompt": digest(CREDIT),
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
                reply = request(llm, CREDIT, packet, "credit")
                save_json(out / "feedback" / f"{i:03d}.json", {"packet": packet, "reply": reply.raw})
                for card in parse(reply):
                    known = state.setdefault("proposed", [])
                    if card["rank"] in known:
                        continue
                    known.append(card["rank"])
                    state.setdefault("repairs", []).append({"skill": card, "windows": 0, "n": 0,
                                                             "wins": 0, "losses": 0, "net": 0.})
            state["history"].append({"step": len(past), "rollout": digest(payload), "source": digest(original),
                                     "reveal": digest(revealed), "scores": scores, "selected": selected})
            save_json(target, state)
            print(i, len(past), selected, [x["row_p5"] for x in scores], flush=True)
    return state, book, past, previous(prior[len(state["history"])-1]) if len(state["history"]) >= 2 else None
