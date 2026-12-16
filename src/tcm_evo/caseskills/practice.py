"""Practice limited edits to a successful repair on further untouched batches."""
from __future__ import annotations

from ..io import digest
from .agent import request
from .program import parse_skills
from .repair import displacements

PRACTISE = """你是冻结参数的方书标签排序智能体。你已经从病例反馈学到纠错技能，并在后续窗口多次取得正收益。尝试把它改进成可复用的更好纠错程序。你只能改变纠错，主技能和历史原始预测始终保留，修正分加在主技能排序分上。根据提供的换位正反例和得分独立修改。接下来每条程序将直接在未揭晓的后续病例上执行，至少两批才能被采用。主要看逐例前五，兼顾前二十。
阶段一 evidence 只能用变量 N=线索出现的历史病例数，C=其中真值含候选药的例数，M=该线索下主技能前五漏报此药的例数，F=该线索下前五误报例数，P U V 分别为全部病例中该药真值率、漏报率、误报率，K=症状关键词标记，S=症状组合标记，其余均为主治原文片段，L=这个片段的字数（原文片段只有1至4字，绝不是整篇长度）。系统自动减掉同一公式在 C=N*P、M=N*U 和 F=N*V 时的结果。与C M F均无关的项会被消掉。
阶段二 rank 只能用 A=原文片段证据和，Q=原文最强证据，W=原文匹配片段总数（可代表整篇长度），B=关键词证据和，Y=关键词数，X=组合证据，J=组合出现次数，P=真值背景率，D=草稿分，R=草稿名次倒数。多数训练例无草稿，D和R为0。使用 + - * / ** 和括号、sqrt、log、log1p、abs、min、max、tanh。只输出JSON对象 {"skills":[{"lesson":"改动与证据，限70字","evidence":"算术表达式","rank":"算术表达式"}]}。
此轮提出最多四项。第一项只改变原技能的强度，若过于保守可尝试原来的两至四倍。第二项压缩为最简的全文纠错，去掉不可靠的片段长度、关键词、整组、草稿和额外非线性，只保留按支持度回缩的漏报减误报与按匹配量平方根折减的全文增量。经验提示全文增量系数在0.10到0.20左右时值得测试。第三项根据反例判断短主治和长主治分别该如何修正。第四项尝试一个自己从已揭晓案例发现的方向。两阶段必须分开，禁止使用对方的变量。已有成功的技能仅作起点，避免无关重写。"""


def refine(state, llm, chosen, batch, payload, paired, results):
    practice = state.setdefault("practice", {})
    if not chosen:
        return {}
    idx = payload["repairs"].index(chosen)
    data = {"通过两窗的纠错": chosen, "本窗主程序": payload["candidates"][0],
            "原分": paired[0], "纠错分": paired[idx+1],
            "换位": displacements(batch, payload)[idx], "练习程序": payload["practice"],
            "对照和练习分数": results, "已检验后保留": list(practice.get("repairs", []))}
    answer = request(llm, PRACTISE, data, "refine")
    known = practice.setdefault("proposed_repairs", [])
    for card in parse_skills(answer, errors=True, repair=True):
        key = digest([card["evidence"], card["rank"]])
        if key in known:
            continue
        known.append(key)
        card.update(errors=True, center=True)
        practice.setdefault("repairs", []).append({"skill": card, "windows": 0, "n": 0,
                                                    "net": 0., "wins": 0, "losses": 0})
    return {"inputs": data, "response": answer.raw}
