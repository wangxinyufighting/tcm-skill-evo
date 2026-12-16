"""Predict, durably commit each window, reveal, then let DeepSeek revise its procedures."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json, save_json
from .agent import MODEL, checkpoint, forecast, request
from .benchmark import average, metric_rows
from .counterexample import CORRECT, Counterexamples, breakdown, learn
from .practice import PRACTISE, refine
from .program import Notebook, parse_skills
from .repair import REPAIR, TRANSFER, grade, prospective, revise
from .revision import (
    COACH,
    CURATE,
    NEUTRAL,
    PRACTICE,
    Review,
    apply_rules,
    assign,
    live_rules,
    trials,
)

TEACH = """你是一个冻结权重的研究智能体。任务是从方书主治预测原始单味药标签的前20名，评价以逐例P@5为主，兼顾P@20和同症状多方中的最佳匹配。只研究数据，不给诊疗建议。你在连续病例流中先预测后看真值，现在根据本轮真实成败、漏药和前一轮技能的前瞻成绩，自主发现可迁移规律，编写3个不同的可执行排序技能来预测未来病例。不要背个案。尝试一个稳健修订、一个不同的归纳思路、一个能识别具体证候而非只靠常用药的思路。警惕仅靠词频、提示词、过度压制高频药、孤例过拟合。注意原始标签可能有嵌套词。
你只有一个按已揭晓训练病例更新的证据簿，不能直接检索原病例。每个技能由一段经验教训和两条纯算术表达式组成，具体处理方式由你决定。
第一步 evidence 对当前主治匹配的每条线索和每个候选药，算一个支持或反对的实数。可用变量：
P=该药在所有已揭晓病例的比例(微量平滑)，N=该线索历史病例数(至少3)，C=其中含该药的病例数(可为0)，L=线索字数。K=是否症状关键词(0/1)，S=是否整个症状关键词组合(0/1)，K=S=0表示主治原文中的1至4字连续片段。长短片段会重叠。罕见短语要考虑样本量，关注相对背景的可靠增益。主治通常有几十个匹配片段。
第二步 rank 对每种药算最终分数，越高越优先。可用变量：
P同上，A=原文片段evidence之和，Q=原文片段evidence最大值(最低0)，W=匹配的原文片段数，B=关键词evidence之和，Y=匹配的关键词数，X=整组evidence，J=整组历史病例数。无匹配均为0。D=冻结模型在无经验时对该药的草稿分(第1名1，第20名0.05，未入榜0)，R=草稿名次倒数。大部分训练例无草稿(D=R=0)，在有和无草稿时都应有效。
表达式只支持数字、上述对应步骤的大写变量、括号、+ - * / ** 以及函数 log(自然对数)、log1p、abs、tanh、sqrt、exp、min(两参数)、max(两参数)，必须防除零、非正对数和溢出。两步各不超过120字符。不能用比较、逻辑、赋值或其他语法，不得只依赖P或D。不输出推理过程。只返回JSON对象 {"skills":[{"lesson":"何时怎样调整及病例依据，限80字","evidence":"数学表达式","rank":"数学表达式"}]}。"""


def draft_question(case):
    return {"主治": case.text, "关键词": case.cues}


def stream_order(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        if row.split != "train":
            raise ValueError("validation and test are frozen")
        groups[text_key(row.text) if row.text else row.key].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    return [groups[k] for k in keys]


def windows(groups, cold, size):
    batch = []
    for group in groups:
        batch.extend(group)
        if len(batch) >= cold:
            yield batch
            batch, cold = [], size
    if batch:
        yield batch


def feedback(batch, rankings, book):
    """Contrast wins and losses, including the same symptom in different contexts."""
    groups, missed, wrong = defaultdict(list), Counter(), Counter()
    for c in batch:
        gold = c.herbs
        rank = rankings[c.key][:5]
        hits = len(set(rank) & set(gold))
        missed.update(h for h in gold if h not in rank)
        wrong.update(h for h in rank if h not in gold)
        groups[c.group].append((hits, c.text[:100], rank, gold[:20]))
    examples = []
    for g in sorted(groups, key=lambda k: -len(groups[k])):
        ordered = sorted(groups[g], key=lambda r: r[0])
        examples.append([g, ordered[0], ordered[-1]])
        if len(examples) == 6:
            break
    top = book.total.argsort()[::-1][:20]
    return {"揭晓总例数": len(book.seen), "背景命中次数": [[book.vocab[i], int(book.total[i])] for i in top],
            "本轮预测前五漏掉": missed.most_common(16), "误报": wrong.most_common(16),
            "同症异方对照_命中数原文预测真值": examples}


def propose(llm, packet, revised=False, gated=False, center=False, errors=False):
    prompt = TEACH + (PRACTICE if gated else COACH if revised else "")
    prompt += (NEUTRAL if center else "") + (CORRECT if errors else "")
    result = request(llm, prompt, packet, "induce")
    skills = parse_skills(result, errors=errors)
    if center:
        for skill in skills:
            skill["center"] = True
            if errors:
                skill["errors"] = True
    return skills, result.raw


def roll(batch, book, candidates, llm, n_drafts, rules=None, repairs=None, practice=None):
    unique = {c.key: c for c in batch}
    items = list(unique.values())[:n_drafts]
    draft = llm.map(lambda c: forecast(llm, draft_question(c)), items)
    drafts = {c.key: pred for c, pred in zip(items, draft)}
    arms = [{} for _ in candidates] or [{}]
    changes = (repairs or []) + (practice or [])
    shadows = [{} for _ in changes]
    boundary = len(repairs or [])
    for key, case in unique.items():
        if not candidates:
            arms[0][key] = drafts[key]
            continue
        obs = book.evidence(case, drafts.get(key, ()))
        if rules:
            obs = apply_rules(book, obs, drafts.get(key, ()), rules)
        for j, (skill, arm) in enumerate(zip(candidates, arms)):
            scores = book.scores(skill, obs)
            arm[key] = book.ranking(scores)
            if j == 0 and changes:
                for card, shadow in zip(changes, shadows):
                    extra = book.scores(card, obs)
                    shadow[key] = book.ranking(scores + extra) if scores is not None and extra is not None else []
    return {"arms": arms, "drafts": drafts, "candidates": candidates,
            **({"repairs": repairs, "shadows": shadows[:boundary]} if repairs is not None else {}),
            **({"practice": practice, "attempts": shadows[boundary:]} if practice is not None else {}),
            **({"terminology": dict(rules)} if rules is not None else {}),
            "plan": [{"cid": c.cid, "key": c.key} for c in batch]}


def judge(batch, arms, drafted=None):
    scores = []
    for rankings in arms:
        metrics = average(metric_rows(batch, rankings, ks=(5, 20)))
        scores.append({k: round(metrics[k], 7) for k in ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20")})
    # Incumbent is arm zero. Require a margin on a fresh window to replace it.
    values = [0.65 * s["row_p5"] + 0.20 * s["row_p20"] + 0.15 * s["sdpr_p5"] for s in scores]
    if drafted:
        # Random text groups receive live drafts. Balance deployment and full-stream evidence.
        sub = [c for c in batch if c.key in drafted]
        if sub:
            for j, s in enumerate(judge(sub, arms)[1]):
                values[j] = 0.75 * values[j] + 0.25 * (0.8*s["row_p5"] + 0.2*s["row_p20"])
    best = max(range(len(values)), key=values.__getitem__)
    return (best if values[best] > values[0] + 0.001 else 0), scores


def settings(rows, seed, cold, size, drafts, revised=False, gated=False, center=False,
             errors=False, repair=False, transfer=False, practice=False):
    flags = (True, revised, gated, center, errors, repair, transfer, practice)
    protocol = max(i for i, enabled in enumerate(flags, 1) if enabled)
    return {"protocol": protocol, "seed": seed, "cold": cold, "size": size, "drafts": drafts,
            **({"practice": digest(PRACTISE)} if practice else {}),
            **({"transfer": digest(TRANSFER)} if transfer else {}),
            **({"repair": digest(REPAIR)} if repair else {}),
            **({"errors": digest(CORRECT)} if errors else {}),
            **({"center": digest(NEUTRAL)} if center else {}),
            **({"coach": digest([PRACTICE if gated else COACH, CURATE])} if revised or gated else {}),
            "model": MODEL, "prompt": digest(TEACH), "vocabulary": digest(rows[0].vocabulary),
            "inputs": digest([(c.cid, c.key) for c in rows])}


def run(rows, out: Path, llm, *, seed=42, cold=64, size=2048, drafts=32, stop=None,
        revised=False, gated=False, center=False, errors=False, repair=False, transfer=False, practice=False):
    groups = stream_order(rows, seed)
    transfer = transfer or practice
    repair = repair or transfer
    center = center or errors or repair
    gated = gated or center
    config = settings(rows, seed, cold, size, drafts, revised, gated, center, errors, repair, transfer, practice)
    review = Review() if revised or gated else None
    book = (Counterexamples if errors or repair else Notebook)(rows[0].vocabulary)
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": config, "history": [], "next": []}
        if state["config"] != config:
            raise ValueError("different data or protocol on resume")
        batches = list(windows(groups, cold, size))
        for i, batch in enumerate(batches):
            if stop is not None and i >= stop:
                break
            committed = i < len(state["history"])
            rollout_path = out / "rollouts" / f"{i:03d}.json"
            if committed:
                info = state["history"][i]
                rollouts = read_json(rollout_path)
                if digest(rollouts) != info["rollout"]:
                    raise ValueError("modified rollout on resume")
            else:
                candidates = state["next"]
                active = live_rules(state) if gated else state.get("rules", {}) if revised else None
                repairs = prospective(state) if repair else None
                edits = prospective(state.get("practice", {})) if practice else None
                rollouts = roll(batch, book, candidates, llm, drafts if candidates else len(batch),
                                active, repairs, edits)
                if gated:
                    rollouts["trials"] = trials(batch, book, rollouts, state.get("rules", {}))
                save_json(rollout_path, rollouts)
                winner, scores = judge(batch, rollouts["arms"], rollouts["drafts"] if gated else None)
                if repair:
                    paired = judge(batch, rollouts["arms"][:1] + rollouts["shadows"])[1]
                    chosen = grade(state, repairs, paired, len(batch))
                if practice:
                    results = judge(batch, rollouts["arms"][:1] + rollouts["attempts"])[1]
                    better = grade(state.setdefault("practice", {}), edits, results, len(batch))
                if gated:
                    assign(state, batch, rollouts["trials"])
            # The complete rollout is durable before scoring or updating evidence.
            revealed = [(c.cid, c.herbs) for c in batch]
            for c, (_, herbs) in zip(batch, revealed):
                learn(book, c, herbs, rollouts["arms"][0])
            if review is not None:
                review.observe(batch, rollouts["drafts"])
            if committed:
                if digest(revealed) != info["reveal"]:
                    raise ValueError("changed training labels on resume")
                continue
            incumbent = candidates[winner] if candidates else None
            packet = feedback(batch, rollouts["arms"][0], book)
            if errors:
                packet.update(breakdown(batch, rollouts["arms"][0], book))
            packet.update({"技能": candidates, "本轮未来检验": scores, "胜出序号从0起": winner})
            new, raw = [], ""
            log = {}
            repair_log = {}
            exercise = {}
            if i + 1 < len(batches):
                if review is not None:
                    rules = state.setdefault("rules", {})
                    changes, log = review.curate(llm, rules)
                    rules.update(changes)
                    packet["草稿校准记录"] = changes
                    subset = [c for c in batch if c.key in rollouts["drafts"]]
                    if subset:
                        packet["有草稿子集成绩"] = judge(subset, rollouts["arms"])[1]
                        if center:
                            packet["草稿命中与落空对照"] = feedback(subset, rollouts["drafts"], book)
                new, raw = propose(llm, packet, revised, gated, center, errors)
                if repair and (new or incumbent):
                    repair_log = revise(state, llm, batch, rollouts, book, packet, paired, transfer)
                if practice:
                    exercise = refine(state, llm, chosen, batch, rollouts, paired, results)
            save_json(out / "reflections" / f"{i:03d}.json",
                      {"observed": packet, "response": raw, "curation": log,
                       **({"practice": exercise} if practice else {}),
                       **({"correction": repair_log} if repair else {})})
            state["next"] = ([incumbent] if incumbent else []) + new
            info = {"step": len(book.seen), "rollout": digest(rollouts), "reveal": digest(revealed),
                    **({"practised": better, "results": results} if practice else {}),
                    **({"repair": chosen, "paired": paired} if repair else {}),
                    "scores": scores, "winner": winner, "skill": incumbent, "proposed": len(new)}
            state["history"].append(info)
            checkpoint(path, state)
            print(i, info["step"], "winner", winner, scores[winner], "proposed", len(new), incumbent, flush=True)
    return state, book
