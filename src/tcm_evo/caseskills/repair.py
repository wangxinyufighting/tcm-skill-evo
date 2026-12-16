"""Learn separate, additive repairs without discarding the procedure that produced the errors."""
from __future__ import annotations

from ..io import digest
from .agent import request
from .counterexample import breakdown
from .program import parse_skills

REPAIR = """你负责古籍标签预测的反例学习。一个冻结智能体从过去病例不断归纳主技能。你拿到主技能实际使用时的成败反馈。请独立归纳两个不同的局部纠错技能。新病例中先执行主技能，再把你的修正分逐药相加，全体重排。目标是提高逐例P@5，兼顾P@20。多窗反复出现的漏报和误报比单个错例更重要。保留已有效的主技能，不要改写它或把其分数重复加一遍。预测的是语料标签，不提供临床建议。
每个技能先用evidence对每个匹配线索、每种药，计算该药额外证据。P是全局真值命中率，N为支持该线索的历史例数(至少3)，C是真值含该药的例数。M是该线索下主技能前五曾漏报该药的例数，F是误报例数。U和V是这味药的全局漏报和误报次数分别除以全部已揭晓例数。L为线索字数，K=是否症状关键词(0/1)，S=是否整个症状关键词组合(0/1)，其余是主治原文1到4字片段。自动减去同公式在C=N*P，M=N*U，F=N*V时的值，消除背景偏差。强度与平滑、是否按长短片段区分、是否对漏报与误报区别处理都由你据反馈选择。
然后用rank把纠错证据合成分数增量。A为原文片段证据之和，Q为原文证据最大值(最低0)，W为匹配的原文片段数，B为关键词证据之和，Y为关键词数，X为整组证据，J为整组历史例数，P为全局真值命中率。D为无经验模型草稿分（第一名1、第二十名0.05），R为草稿名次倒数。无草稿均为零，训练中大部分没有。当前主技能前几名的分数约0.1至0.4，需保持修正足够小。注意片段重叠，别一味累加，避免纠偏过度。
一个简单方向是对M和F之差做回缩，再将原文证据按匹配数的平方根缩放，最后只取一小部分作为修正。另一个探索新的结构，例如关注低频药的特异片段或按症状与全篇佐证修正。按本轮的前瞻成绩和错例决定下一批方案，失败方案不可照抄。反馈病例中的主技能始终是不带修正的对照。修正必须经至少两个新窗口，正增益多于负增益才能部署。
只支持数字、对应步骤的大写变量、括号、+ - * / ** 以及函数 log、log1p、abs、tanh、sqrt、exp、min(两参数)、max(两参数)。防除零溢出。只输出JSON对象 {"skills":[{"lesson":"实例证据与迁移原则，80字内","evidence":"含M或F的表达式","rank":"修正表达式"}]}。"""


TRANSFER = """
额外实验证据：小于0.03的强度往往只改动少量名次。现在要利用换位的正反例自主判断，能否更充分地利用纠错信号。每轮提出一条稳健方案及一条方向或强度明显不同的方案。优先考察相对全局的漏报减误报，分别试验中等（原文总量除以匹配数的平方根后乘0.08到0.18）和更强的修正。注意这些是量级提示，修正分来自小的概率差。也可用已有反馈质疑这些选择，按主治长短、片段可靠性、低背景率或草稿互证来限制或增强调整，不要盲目追随最近得分。为何调整须与给你的前瞻数据一致。不要在rank里重复加入P本身。只要一次判断错误就可能影响后续，重视可迁移性。
严格遵守分段作用域。evidence只能使用 M F N C P U V K S L，不许使用A或W。rank只能使用 A W B Y X J Q D R P，不许使用M F N C U V K S L。自动扣除零关联时，evidence中与C M F都无关的项会消失，不需手动减背景。两步都只输出表达式。
"""


def displacements(batch, payload):
    """Show actual top-five gains and losses from each precommitted intervention."""
    base = payload["arms"][0]
    records = []
    for arm in payload["shadows"]:
        examples = {}
        counts = {"win": 0, "loss": 0, "tie": 0}
        for c in batch:
            old, new = set(base[c.key][:5]), set(arm[c.key][:5])
            if old == new:
                continue
            gold = set(c.herbs)
            gain = len(new & gold) - len(old & gold)
            key = "win" if gain > 0 else "loss" if gain < 0 else "tie"
            counts[key] += 1
            if key != "tie" and key not in examples:
                examples[key] = [c.text[:100], sorted(new-old), sorted(old-new), c.herbs[:20]]
        records.append({"改动例数": counts, "主治调入调出参考": examples})
    return records


def prospective(state):
    """Do not include measured performance in the rollout or expose newer windows."""
    return [entry["skill"] for entry in state.get("repairs", [])]


def grade(state, candidates, scores, n):
    """Accumulate paired gain against a changing, unmodified incumbent on future windows."""
    if not candidates:
        return None
    if candidates != prospective(state) or len(scores) != len(candidates)+1:
        raise ValueError("different repair cohort")
    base = scores[0]
    for record, current in zip(state["repairs"], scores[1:]):
        delta = 0.8*(current["row_p5"]-base["row_p5"]) + 0.2*(current["row_p20"]-base["row_p20"])
        record["net"] += delta*n
        record["n"] += n
        record["wins"] += int(delta > 0)
        record["losses"] += int(delta < 0)
        record["windows"] += 1
    ordered = sorted(state["repairs"], key=lambda r: -r["net"]/(4096 + r["n"]))
    state["repairs"] = ordered[:2]
    for entry in state["repairs"]:
        if entry["net"] > 0 and entry["windows"] >= 2 and entry["wins"] > entry["losses"]:
            return entry["skill"]
    return None


def revise(state, llm, batch, payload, book, packet, scores, transfer=False):
    """Send outcomes and contrastive examples to the agent only after the reveal."""
    data = {**breakdown(batch, payload["arms"][0], book), "主技能": payload["candidates"][:1],
            "错例和成功例": packet["同症异方对照_命中数原文预测真值"], "待检修正": payload["repairs"],
            "对照及修正逐项前瞻结果": scores, "保留修正及累计净收益": list(state.get("repairs", []))}
    if transfer:
        data["各修正正反例"] = displacements(batch, payload)
    result = request(llm, REPAIR + (TRANSFER if transfer else ""), data, "repair")
    known = state.setdefault("proposed_repairs", [])
    for card in parse_skills(result, errors=True, repair=True)[:2]:
        key = digest([card["evidence"], card["rank"]])
        if key in known:
            continue
        known.append(key)
        card.update(errors=True, center=True)
        state.setdefault("repairs", []).append({"skill": card, "windows": 0, "n": 0,
                                                 "net": 0., "wins": 0, "losses": 0})
    return {"inputs": data, "response": result.raw}
