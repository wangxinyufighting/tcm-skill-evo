"""Ask DeepSeek to propose local cutoff repairs, then audit their future opportunity cost."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import groupby

from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json, save_json
from .agent import checkpoint, request
from .evolve import windows

SELECT = """你是方书数据的标签排序智能体。第六到十名的中频标签可能被高频标签挤出前五。根据过去真实病例上的换位胜负，从给定表中归纳最多八条可迁移的具体换位技能。只研究古籍标注，不给临床建议。每例只允许换出第五名。触发条件为候选原排名范围、候选药名、额外限制类别与限制值。限制包括第五名身份、关键词、前三名中含某个搭配，或无额外限制。多次胜可能来自同一背景词，注意与更广的条件的成功率比较。对每条记录附有一次成功或失败时的主治摘要、调入和调出标签。优先有明确解释和跨病例支持的模式，避免把频次本身当理由。下一批病例会单独检验每条。表格依次为序号、触发条件、胜、负、平、实例。只输出JSON对象 {"skills":[{"id":1,"lesson":"一句可复用的判断原则"}]}。"""


def options(row, rank, head):
    """Offer the highest ordered match per condition. Never inspect the reference."""
    if len(rank) < 6:
        return
    for j in range(5, min(len(rank), 10)):
        h = rank[j]
        if h in head:
            continue
        span = "6-7" if j < 7 else "8-10"
        yield (span, h, "不限", "*"), j
        yield (span, h, "换出", rank[4]), j
        if rank[4] in head:
            yield (span, h, "换出", "高频前20"), j
        for key in row.cues:
            yield (span, h, "关键词", key), j
        for key in rank[:3]:
            yield (span, h, "前三", key), j


def active(rules):
    eligible = {key: r for key, r in rules.items() if r["wins"] >= 3 and r["wins"]-r["losses"] >= 2}
    return sorted(sorted(eligible), key=lambda key: -(eligible[key]["wins"]-eligible[key]["losses"]) /
                  (10+eligible[key]["n"]))


def plan(rows, ranks, head, rules):
    ids = {tuple(r["when"]): key for key, r in rules.items()}
    choices, deployed = {}, {}
    enabled = active(rules)
    for c in rows:
        if c.key in choices:
            continue
        base = ranks[c.key]
        choices[c.key] = {ids[k]: i for k, i in options(c, base, head) if k in ids}
        winner = next((key for key in enabled if key in choices[c.key]), None)
        new = list(base)
        if winner:
            j = choices[c.key][winner]
            new[4], new[j] = new[j], new[4]
        deployed[c.key] = new
    return {"original": ranks, "choices": choices, "deployed": deployed, "active": enabled,
            "plan": [(r.cid, r.key) for r in rows]}


def observe(batch, pred, head, observed, freq, rules):
    for c in batch:
        rank = pred["original"][c.key]
        gold = set(c.herbs)
        freq.update(c.herbs)
        for key, i in pred["choices"][c.key].items():
            delta = int(rank[i] in gold) - int(rank[4] in gold)
            rules[key]["n"] += 1
            rules[key]["wins"] += int(delta > 0)
            rules[key]["losses"] += int(delta < 0)
        for cond, index in options(c, rank, head):
            delta = int(rank[index] in gold) - int(rank[4] in gold)
            entry = observed[cond]
            entry[1-delta] += 1
            if delta and entry[3] is None:
                entry[3] = [c.text[:60], rank[index], rank[4], delta]


def propose(llm, observed, rules):
    used = {tuple(v["when"]) for v in rules.values()}
    evidence = [(k, w, l, t, e) for k, (w, t, l, e) in observed.items()
                if k not in used and w-l >= 4 and w+l+t >= 10]
    evidence.sort(key=lambda row: -(row[1]-row[2])/(row[1]+row[2]+row[3]+12)**0.5)
    data = [[i, *r] for i, r in enumerate(evidence[:32])]
    if not data:
        return {}
    response = request(llm, SELECT, data, "swap")
    proposed = response.data.get("skills")
    if response.ok and isinstance(proposed, list):
        for card in proposed[:8]:
            if not isinstance(card, dict):
                continue
            i, why = card.get("id"), card.get("lesson")
            if type(i) is not int or i not in range(len(data)) or not isinstance(why, str) or not why.strip():
                continue
            cond = data[i][1]
            rules.setdefault(digest(cond), {"when": list(cond), "lesson": why, "n": 0, "wins": 0, "losses": 0})
    return {"data": data, "answer": response.raw}


def run(past, source, out, llm, *, stop=None, cold=64, size=2048, start=3, replay=False):
    if any(c.split != "train" for c in past) or len({c.cid for c in past}) != len(past):
        raise ValueError("only distinct revealed training rows")
    groups = (list(g) for _, g in groupby(past, key=lambda c: text_key(c.text)))
    batches = list(windows(groups, cold, size))
    freq, observed = Counter(), defaultdict(lambda: [0, 0, 0, None])
    cfg = digest([SELECT, [(c.cid, c.key) for c in past], cold, size, start])
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "rules": {}}
        if state["config"] != cfg or (replay and len(state["history"]) != len(batches)):
            raise ValueError("different or incomplete swap training")
        for i, batch in enumerate(batches):
            if stop is not None and i >= stop:
                break
            artifact = read_json(source / "rollouts" / f"{i:03d}.json")
            if artifact["plan"] != [{"cid": c.cid, "key": c.key} for c in batch]:
                raise ValueError("inconsistent source")
            head = {h for h, _ in freq.most_common(20)}
            file = out / "rollouts" / f"{i:03d}.json"
            committed = i < len(state["history"])
            if committed:
                pred = read_json(file)
                info = state["history"][i]
                if digest(pred) != info["rollout"] or digest(artifact) != info["source"]:
                    raise ValueError("modified predictions")
            else:
                pred = plan(batch, artifact["arms"][0], head, state["rules"])
                save_json(file, pred)
            gold = digest([(r.cid, r.herbs) for r in batch])
            if committed and info["gold"] != gold:
                raise ValueError("different training labels")
            # Credit is already in the checkpoint during replay. Rebuild only proposal statistics.
            stats = {k: dict(v) for k, v in state["rules"].items()} if committed else state["rules"]
            observe(batch, pred, head, observed, freq, stats)
            if committed:
                continue
            if start <= i < len(batches)-1:
                save_json(out / "reflections" / f"{i:03d}.json", propose(llm, observed, state["rules"]))
            state["history"].append({"rollout": digest(pred), "source": digest(artifact), "gold": gold,
                                     "proposed": len(state["rules"]), "active": len(active(state["rules"]))})
            checkpoint(path, state)
            print(i, len(state["rules"]), len(active(state["rules"])), flush=True)
    return state, {h for h, _ in freq.most_common(20)}
