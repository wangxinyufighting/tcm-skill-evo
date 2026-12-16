"""Training-only follow-up: learn when repeated cues deserve less credit."""
from __future__ import annotations

from array import array
from itertools import groupby

import numpy as np

from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .counterexample import Counterexamples, breakdown, learn
from .evolve import feedback, judge, windows
from .program import parse_skills, triggers
from .repair import displacements, grade, prospective
from .revision import apply_rules

PROMPT = """你在从古籍标签预测的实际成败中编写纠错技能，目标是逐例P@5和P@20。只能在主程序的原分数上加纠错分。原文多个重叠片段会给同一候选重复加分。历史上某片段的药物命中率高，也许仅是其他共同出现的线索在起作用。结合本轮正反例、主程序、已测修正及其得分，自主设计三种不同的纠错程序。注重在短文本上保留主程序可靠的背景信号。
第一步 evidence 逐片段、逐药计算增量，变量如下。
N 片段在历史病例出现的例数，C 其中包含候选药的例数，M 历史主程序前五漏掉该药的例数，F 误报例数，P U V 为全局真值率、漏报率、误报率。K为症状关键词标记，S为关键词整组标记，均为0时是原文片段。L为这个片段的长度。新变量Z为历史上该片段激活时，其他同时出现的片段对该药提供的平均支持度相对全体均值之差乘N。Z是带正负号的计数量，和C-N*P同量纲，只提供给原文片段。系统自动扣掉同一公式在C=N*P、M=N*U、F=N*V、Z=0的值。
第二步 rank 将上述增量汇总。仅可使用 A 原文增量之和，W 原文片段数，Q 最大原文增量，B 关键词增量之和，Y 关键词数，X 关键词整组增量，J 组合历史数，D 草稿分（第1至20名为1至0.05），R 草稿排名倒数，P 背景率。大多数训练例没有草稿，D和R为0。
一个方向是保留回缩的漏报减误报，并扣除一部分Z。另一个尝试去除其他片段支持后，突出有独立证据的低频药。第三个根据后续测量自主改进。增量除以匹配量的平方根后，取一小部分来修正，过强会振荡。主分约0.1到0.4，修正分应远小于此。evidence中必须使用Z。不要把P本身再加一次。两步只支持各自的变量、数字、括号、+ - * / **、sqrt、log、log1p、tanh、abs、min、max。只回复JSON对象 {"skills":[{"lesson":"根据错例写清依据","evidence":"表达式","rank":"表达式"}]}。"""


STRUCTURE = """
以下约束取代刚才的rank表达式。研究发现智能体会错误地把主程序的背景率又加一次。本轮仅让你写原文的增量证据公式evidence，仍然需要用到Z。程序自动减掉背景，按tanh(gain*A/(1+W)**power)转换成最终增量。你还必须给出两个实数，gain在0.01至0.35之间，power在0.35至0.8之间。rank由系统生成，不用输出。
要让重复漏报的药适当上升，重复误报的药下降。注意 M-F 等于真值出现次数减去历史程序报出次数，C-M+F则恰好是历史程序报出次数，直接累加后者会强化误报。候选之一只用回缩的M-F与Z，第二个试验减弱冗余证据与原始概率差的组合，第三个根据病例成败自定。要实际比较不同强度，决定是否应扣除、保留还是反转其他片段的证据。只输出JSON对象 {"skills":[{"lesson":"根据病例写明改动","evidence":"算术表达式","gain":0.1,"power":0.5}]}。
"""


def proposals(reply, typed):
    if typed and reply.ok and isinstance(reply.data.get("skills"), list):
        from ..llm.client import JSONResult

        candidates = []
        for obj in reply.data["skills"][:3]:
            if not isinstance(obj, dict):
                continue
            gain, power = obj.get("gain"), obj.get("power")
            if (type(gain) not in (int, float) or type(power) not in (int, float)
                    or not .01 <= gain <= .35 or not .35 <= power <= .8):
                continue
            candidates.append({**obj, "rank": f"tanh({gain}*A/(1+W)**{power})"})
        reply = JSONResult({"skills": candidates})
    return parse_skills(reply, errors=True, context=True)[:3]


class ContrastBook(Counterexamples):
    """Retain co-trigger evidence only. No examples or label rows are returned at inference."""
    def prepare(self, past):
        from scipy.sparse import csr_matrix

        if (not past or any(r.split != "train" for r in past) or len(past) != len(self.seen)
                or {c.cid for c in past} != self.seen):
            raise ValueError("context requires precisely the revealed prefix")
        self.context = None
        names = sorted(t for t, n in self.support.items() if n >= 3 and t.startswith("T"))
        self.ids = {t: i for i, t in enumerate(names)}
        # A short-lived, unlabelled incidence matrix. Reduce it to average co-trigger
        # support without materializing a dense term by term matrix.
        ind, ptr = array("i"), array("i", [0])
        for row in past:
            ind.extend(self.ids[t] for t in triggers(row.text, ()) if t in self.ids)
            ptr.append(len(ind))
        x = csr_matrix((np.ones(len(ind), np.float32), ind, ptr), shape=(len(past), len(names)))
        n = np.array([self.support[t] for t in names], np.float32)
        donors = np.flatnonzero(n >= 20)
        self.context = np.zeros((len(names), len(self.idx)), dtype=np.float32)
        if not len(donors):
            return
        active = x[:, donors]
        scale = 1/np.sqrt(active.getnnz(axis=1).astype(np.float32) + 1)
        prior = (self.total + .1)/(len(past)+1)
        self_weight = active.T @ scale
        counts = np.stack([self.counts(names[i]) for i in donors])
        effects = (counts-n[donors, None]*prior)/(n[donors, None]+8)
        # Exclude each cue's own contribution from both conditional and global means.
        for start in range(0, len(self.idx), 64):
            sl = slice(start, start+64)
            strengths = effects[:, sl]
            votes = (active @ strengths)*scale[:, None]
            votes -= votes.mean(axis=0)
            z = x.T @ votes
            z[donors] -= (self_weight*(1-n[donors]/len(past)))[:, None]*strengths
            self.context[:, sl] = z

    def evidence(self, case, draft=(), *, text=True, placebo=None):
        obs = super().evidence(case, draft, text=text, placebo=placebo)
        signals, _, _, cells = obs
        z = np.zeros_like(signals["C"])
        for i, cell in enumerate(cells):
            if cell.startswith("T"):
                z[i] = self.context[self.ids[cell]]
        signals["Z"] = z
        return obs


def predict(batch, source, book, cards):
    base = source["arms"][0]
    candidates = source["candidates"]
    shadows = [{} for _ in cards]
    if cards:
        for key, row in {r.key: r for r in batch}.items():
            draft = source["drafts"].get(key, ())
            obs = apply_rules(book, book.evidence(row, draft), draft, source["terminology"])
            scores = book.scores(candidates[0], obs)
            if book.ranking(scores) != base[key]:
                raise ValueError("original incumbent disagrees")
            for skill, arm in zip(cards, shadows):
                delta = book.scores(skill, obs)
                arm[key] = book.ranking(scores+delta) if delta is not None and scores is not None else []
    return {"plan": source["plan"], "arms": [base], "repairs": cards, "shadows": shadows,
            "base_program": candidates[:1], "drafts": source["drafts"], "rules": source["terminology"]}


def run(prefix, source, out, llm, *, cold=64, size=2048, start=4, stop=None, replay=False, typed=False):
    prompt = PROMPT + (STRUCTURE if typed else "")
    cfg = {"prefix": digest([(r.cid, r.key) for r in prefix]), "prompt": digest(prompt),
           "cold": cold, "size": size, "start": start, "vocabulary": digest(prefix[0].vocabulary)}
    if any(c.split != "train" for c in prefix) or len({c.cid for c in prefix}) != len(prefix):
        raise ValueError("only unique training rows")
    groups = (list(g) for _, g in groupby(prefix, key=lambda c: text_key(c.text) if c.text else c.key))
    batches = list(windows(groups, cold, size))
    book, past = ContrastBook(prefix[0].vocabulary), []
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": []}
        if state["config"] != cfg or (replay and len(state["history"]) != len(batches)):
            raise ValueError("different or incomplete forward study")
        for i in range(len(batches)):
            if stop is not None and i >= stop:
                break
            original = read_json(source / "rollouts" / f"{i:03d}.json")
            batch = batches[i]
            if original["plan"] != [{"cid": c.cid, "key": c.key} for c in batch]:
                raise ValueError("incorrect prefix order")
            path_i = out / "rollouts" / f"{i:03d}.json"
            committed = i < len(state["history"])
            if committed:
                artifact = read_json(path_i)
                info = state["history"][i]
                if info["rollout"] != digest(artifact) or info["source"] != digest(original):
                    raise ValueError("changed artifact")
            else:
                cards = prospective(state)
                if cards:
                    book.prepare(past)
                artifact = predict(batch, original, book, cards)
                save_json(path_i, artifact)
            revealed = [(c.cid, c.herbs) for c in batch]
            for c, (_, gold) in zip(batch, revealed):
                learn(book, c, gold, artifact["arms"][0])
            past.extend(batch)
            if committed:
                if digest(revealed) != info["reveal"]:
                    raise ValueError("changed reveal")
                continue
            scores = judge(batch, artifact["arms"] + artifact["shadows"])[1]
            chosen = grade(state, cards, scores, len(batch))
            if start <= i < len(batches)-1:
                packet = {**feedback(batch, artifact["arms"][0], book), **breakdown(batch, artifact["arms"][0], book),
                          "主程序": artifact["base_program"], "纠错": cards, "得分": scores,
                          "换位": displacements(batch, artifact)}
                reply = request(llm, prompt, packet, "contrast")
                save_json(out / "feedback" / f"{i:03d}.json", {"packet": packet, "response": reply.raw})
                for card in proposals(reply, typed):
                    if any(r["skill"]["evidence"] == card["evidence"] and r["skill"]["rank"] == card["rank"]
                           for r in state.get("repairs", [])):
                        continue
                    card.update(center=True, errors=True, context=True)
                    state.setdefault("repairs", []).append({"skill": card, "windows": 0, "wins": 0, "losses": 0,
                                                             "net": 0., "n": 0})
            state["history"].append({"step": len(past), "rollout": digest(artifact), "source": digest(original),
                                     "reveal": digest(revealed), "selected": chosen, "scores": scores})
            checkpoint(path, state)
            print(i, len(past), chosen, [s["row_p5"] for s in scores], flush=True)
    if stop is None and len(past) != len(prefix):
        raise ValueError("incomplete training prefix")
    return state, book
