"""Give the agent counterexamples to its own drafts and an editable label vocabulary."""
from __future__ import annotations

from collections import Counter, defaultdict

from .agent import request

COACH = """
上一次实验的故障是把只依赖W、Y、J的常数加给所有药，或让少数偶然片段主导，让不同病例的分数尺度飘移。请严格审查自己的表达式。可用下面的研究思路，但你必须依据本轮表现自行设计和改写：
(1) 让第一条技能估计概率差，以P为基准，对C/N相对P的差按N/(N+平滑例数)回缩。让重叠片段的总增益随匹配数增加次线性增长，结合关键词、整组以及草稿分。不要让短句或长句主导。
(2) 独立试一个能利用长的鉴别片段且不会反复累加单字噪音的不同策略。
(3) 修订目前最有效的策略。特别关注草稿的有效增量。不要把草稿全部忽略，也不要照抄。考虑草稿中排名靠前的药更可靠。
若收到草稿校准记录，说明D和R的药名可由历史案例学习的术语技能调整。各药D最大为1，排位增益要和P的尺度可比。"""
CURATE = """你在反思中药古籍数据标签排序错误。原始标签来自字符串匹配，会有古今异名、子串一并标注等现象。请从已揭晓的证据中发现可复用的草稿纠错技能。它只用于恢复这个语料的标注，不给临床建议。
输入每行依次为草稿词、模型提及次数、原样命中数、该词在库内的总次数、备选标签记录。每个备选记录为[标签、草稿出现时同现次数、标签全库次数、与草稿同名字标签在已揭晓真值中的共现次数]。即使草稿中词语书写规范，也可能很少被原文标签采用。
决定哪些应该衰减草稿信号，哪些能将草稿信号转移给特定关联标签。以可迁移的一致性为依据，优先词形包含和古今同义、常遗漏的固定配对。切忌因为高频共现把不相关的标签当作同义词。只在证据明确时改写。输入同名和关联标签属于不同ID，不合并，不改真值。
最多12条。输出JSON对象 {"rules":[{"when":"草稿词","keep":0.5,"also":["已有证据的关联标签"],"why":"简短事实依据"}]}。keep只能取0、0.5、1，控制本词草稿分，also列表最多两项，给它们原词的草稿分。没有把握时不写该条。"""


class Review:
    def __init__(self):
        self.n = 0
        self.freq = Counter()
        self.pair = defaultdict(Counter)
        self.mentions = Counter()
        self.with_draft = defaultdict(Counter)

    def observe(self, batch, drafts):
        for c in batch:
            if c.split != "train":
                raise ValueError("only training feedback")
            gold = c.herbs
            self.n += 1
            self.freq.update(gold)
            for h in gold:
                self.pair[h].update(gold)
            for h in drafts.get(c.key, ()):
                self.mentions[h] += 1
                self.with_draft[h].update(gold)

    def evidence(self, existing):
        rows = []
        for h, seen in self.mentions.most_common():
            if seen < 4 or h in existing:
                continue
            co = self.with_draft[h]
            related = [a for a in self.freq if a != h and (
                (self.pair[h][a] >= 4 and self.pair[h][a] >= 0.65*self.freq[h])
                or (co[a] >= 2 and (a in h or h in a))
                or (co[a] >= 3 and co[a] / seen >= max(0.15, 3*self.freq[a]/self.n)))]
            if not related and co[h] / seen >= 0.08:
                continue
            related.sort(key=lambda a: (a in h or h in a, self.pair[h][a], co[a]), reverse=True)
            rows.append([h, seen, co[h], self.freq[h],
                         [[a, co[a], self.freq[a], self.pair[h][a]] for a in related[:5]]])
        return rows[:40]

    def curate(self, llm, existing):
        records = self.evidence(existing)
        if not records:
            return {}, {}
        packet = {"已揭晓": self.n, "记录": records}
        result = request(llm, CURATE, packet, "terminology")
        rules = result.data.get("rules")
        allowed = {r[0]: {a[0] for a in r[4]} for r in records}
        changes = {}
        if result.ok and isinstance(rules, list):
            for rule in rules[:12]:
                if not isinstance(rule, dict):
                    continue
                h, keep, also, why = (rule.get(k) for k in ("when", "keep", "also", "why"))
                if (not isinstance(h, str) or h not in allowed or type(keep) not in (int, float)
                        or keep not in (0, 0.5, 1) or not isinstance(also, list) or len(also) > 2
                        or not all(isinstance(a, str) and a in allowed[h] for a in also)
                        or not isinstance(why, str) or not why.strip() or (keep == 1 and not also)):
                    continue
                changes[h] = {"keep": keep, "also": also, "why": why}
        return changes, {"inputs": packet, "response": result.raw}


def apply_rules(book, observation, draft, rules):
    """One non-recursive pass. Do not spend a slot or remove evidence from the text."""
    signals, d, r, cells = observation
    if not draft or not rules:
        return observation
    d, r = d.copy(), r.copy()
    for h in draft:
        if h in rules and h in book.idx:
            d[book.idx[h]] *= rules[h]["keep"]
            r[book.idx[h]] *= rules[h]["keep"]
    for rank, h in enumerate(draft[:20], 1):
        for a in rules.get(h, {}).get("also", []):
            j = book.idx[a]
            d[j] = max(d[j], (21 - rank)/20)
            r[j] = max(r[j], 1 / rank)
    return signals, d, r, cells


PRACTICE = """
运行环境将改变：在最终评估时所有病例都有冻结模型草稿。分别测量有草稿子集和全体上的增益，按两者选择技能。下轮先对照胜负例，生成3个真正不同的可执行技能：
一是主治全文优先。思考如何将每个片段的药物率向该药背景率做贝叶斯回缩，比较可靠的概率差，防止重叠片段重复计票。仅除以总片段数会稀释，完全不除会淹没先验，可试平方根缩放或其他次线性处理。试验一个让全文信号接近甚至超过背景强度的方案。
二是草稿和全文互证。注意最有用的区分是草稿前几名与其余名次，D与R可配合，考虑草稿与语料证据是否一致，也需保留在没有草稿时有效的全文推断。
三是修订当前最佳技能，保留有用的结构。注意数量级，不要给所有候选加同一个常数。多数药的P小于0.05，常见药P约0.2，关键片段相对背景的概率差可达0.3，实证判断各证据在结果中的贡献。由你选择表达式、平滑强度、草稿信任度和分歧处理。不要照抄刚在未来病例上失败的程序。"""


NEUTRAL = """
新工具：系统对每条线索的 evidence 自动减去同一公式在 C=N*P 时的结果，消掉与该线索无关的药物偏置。注意这是对每个支持度、每味药分别计算。设计时可直接用 C/(N+平滑量)，有效信号即相对背景的概率差。不同技能应试不同的平滑强度。不要把 P 从 rank 里去掉，A 和 B 为零时应能回到背景或草稿。未来病例反馈中会给出草稿命中与落空的对照。"""


def live_rules(state):
    """Admit only supported interventions with positive forward precision credit."""
    active = {}
    for key, values in state.get("credit", {}).items():
        if values["wins"] >= 2 and values["wins"] > values["losses"]:
            active[key] = state["rules"][key]
    return active


def trials(batch, book, rollouts, rules):
    """Before reveal, isolate one terminology change at a time against the same procedure."""
    if not rollouts["candidates"]:
        return {}
    incumbent = rollouts["candidates"][0]
    records = {}
    for c in batch:
        draft = rollouts["drafts"].get(c.key, [])
        enabled = [h for h in draft if h in rules]
        if not enabled or c.key in records:
            continue
        obs = book.evidence(c, draft)
        without = book.execute(incumbent, obs)
        changed = {}
        for h in enabled:
            pred = book.execute(incumbent, apply_rules(book, obs, draft, {h: rules[h]}))
            if set(pred[:5]) != set(without[:5]):
                changed[h] = pred[:5]
        records[c.key] = {"without": without[:5], "changes": changed}
    return records


def assign(state, batch, records):
    for c in batch:
        if c.key not in records:
            continue
        record, gold = records[c.key], set(c.herbs)
        base = len(gold.intersection(record["without"]))
        for h, pred in record["changes"].items():
            delta = len(gold.intersection(pred)) - base
            tally = state.setdefault("credit", {}).setdefault(h, {"wins": 0, "losses": 0, "ties": 0})
            tally["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
