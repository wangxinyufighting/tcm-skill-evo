"""The offline agent edits a bounded program on aggregate, future-patient feedback."""
from __future__ import annotations

import numpy as np

from .outpatient_errors import ERRORS
from .outpatient_memory import READERS
from .recipes import number

TOOLS = (*READERS, *ERRORS)
GATES = ("all", "short", "long", "near", "far", "echo", "novel", "dense", "sparse", "many", "few")
PROMPT = """你是离线标签预测研究智能体。只归纳迁移规律，不讨论医疗问题。每次根据已揭晓训练批次的匿名汇总成败，写4个完整、不同的可执行排序技能。目标是未来新患者逐行前五命中增加，尽量不损害前二十。你只能选读法、条件和倍数，不能写具体标签。
技能以一种基础读法base起步，可写0到3条[工具名,倍数,条件]。每条只在条件成立时作用，按顺序相加。普通读法贡献为倍数乘(该读法得分减原base得分)，误差工具贡献为倍数乘历史误差。倍数取-2至2的非零数。例子仅说明JSON结构。
普通读法可作base。frequency读总体频率，diagnosis读输入分类，complaint读主诉，history读现病史。两种描述与分类的相似度加权平均后，broad用一次方，both二次方，focused四次方，sharp八次方，越高越重局部。form只读标点与数字格式，context另加入这些格式线索并取五次方，balanced在focused上按患者出现次数倒数计权，nearest只取最相近50条，agreement强调两段描述都相似，independent对两段各自给强相似的记录加分。
误差工具error_history、error_form、error_context、error_diagnosis分别按现病史、格式、综合、输入分类读先前的实际命中减context预期。仅来自预测完成后才揭晓的过去练习批次，第一次为空。条件all全体，short现病史不足30字，long其余，near最佳相似度不低于0.6，far其余，echo主诉为现病史前缀，novel其余，dense同分类匹配数至少100，sparse其余，many与few分别表示相似历史多来自重复患者、较分散。
若有反馈，表中每行给出相对context的累计前五、前二十净命中和按窗的前五净增，分组内显示相对context的前五净命中。误差探针为context加一倍误差，自己写的规则只在提出后的窗口计分。优先关注后续可重复的正收益，避免叠加冗余。请提出可证伪的互补假设。若没有反馈则独立构思。只返回JSON {"skills":[{"base":"history","steps":[["focused",0.4,"near"]],"why":"一句话解释"}]}。"""


def card(base, *steps, why="fixed"):
    return {"base": base, "steps": [list(s) for s in steps], "why": why}


def probes():
    return {**{k: card(k) for k in READERS}, **{k: card("context", [k, 1., "all"]) for k in ERRORS}}


def parse(result, generation):
    batch, seen = {}, set()
    if not result.ok or not isinstance(result.data.get("skills"), list):
        return batch
    for entry in result.data["skills"][:4]:
        if (not isinstance(entry, dict) or set(entry) != {"base", "steps", "why"} or entry["base"] not in READERS
                or not isinstance(entry["why"], str) or not 0 < len(entry["why"].strip()) <= 280
                or not isinstance(entry["steps"], list) or len(entry["steps"]) > 3):
            continue
        steps = []
        for op in entry["steps"]:
            if not isinstance(op, list) or len(op) != 3:
                break
            name, raw, gate = op
            if name not in TOOLS or gate not in GATES:
                break
            try:
                amount = number(raw, -2., 2.)
            except (TypeError, ValueError, OverflowError):
                break
            if not amount:
                break
            steps.append((name, amount, gate))
        signature = (entry["base"], tuple(sorted(steps)))
        if len(steps) == len(entry["steps"]) and signature not in seen:
            batch[f"g{generation}_{len(batch)+1}"] = card(entry["base"], *steps, why=entry["why"])
            seen.add(signature)
    return batch


def gates(table):
    masks = {"short": table["length"] < 30, "near": table["similarity"] >= .6,
             "echo": table["echo"] > .5, "dense": table["context_size"] >= 100,
             "many": table["concentration"] < .50}
    masks.update({b: ~masks[a] for a, b in zip(list(masks), GATES[2::2], strict=True)})
    masks["all"] = np.ones_like(table["length"], dtype=bool)
    return masks


def execute(table, program, *, no_error=False, no_conditions=False):
    base = table[program["base"]]
    value = base.copy()
    masks = gates(table)
    for reader, w, gate in program["steps"]:
        if reader in ERRORS and no_error:
            continue
        change = table[reader] if reader in ERRORS else table[reader]-base
        value += w*change*masks["all" if no_conditions else gate]
    return value


def evaluate(rows, y, ranks, table):
    # Aggregate by patient before quantifying noise. No patient-level output goes to the model.
    _, inverse = np.unique([row.patient for row in rows], return_inverse=True)
    subset = gates(table)
    valid = {k: m[:, 0] for k, m in subset.items() if k != "all" and m.sum() >= 100}
    result = {}
    ref = np.take_along_axis(y, ranks["context"], axis=1)
    for k, ids in ranks.items():
        hits = np.take_along_axis(y, ids, axis=1)
        delta = hits.astype(int)-ref
        gain = delta[:, :5].sum(1)
        grouped = np.bincount(inverse, weights=gain)
        result[k] = {"net": int(gain.sum()), "wide": int(delta.sum()), "variation": int(grouped @ grouped),
                     "groups": {key: int(gain[pos].sum()) for key, pos in valid.items()}}
    return result


def approve(history, keys):
    """Select only on windows unseen when proposed. Shrink short histories, count patients as clusters."""
    scores = {}
    for name in dict.fromkeys(["context", *keys]):
        trials = [row["results"][name] for row in history if name in row["results"]]
        if len(trials) < 2:
            continue
        count = len(trials)
        wins = [r["net"] for r in trials]
        net, wide = sum(wins), sum(r["wide"] for r in trials)
        variation = sum(r["variation"] for r in trials)
        accepted = net > 0 and wide >= 0 and sum(v >= 0 for v in wins)*2 >= count
        score = (net-.5*variation**.5)/(count+2) if accepted else 0.
        scores[name] = {"net": net, "wide": wide, "variation": variation, "windows": wins, "score": score}
    winner = max(scores, key=lambda k: scores[k]["score"], default="context")
    return {"selected": winner, "trials": scores}


def packet(mode, history, offers, decisions):
    # Allowlist of aggregate fields. This API cannot receive a visit or a prescription.
    data = {"轮次": len(offers)+1, "旧提案": offers}
    if mode == "hidden" or not history:
        return data
    report, details = {}, {}
    for key in history[-1]["results"]:
        entries = [row["results"][key] for row in history if key in row["results"]]
        scores = [v["net"] for v in entries]
        report[key] = [sum(scores), sum(v["wide"] for v in entries), scores]
        if key in ("context", "diagnosis", "frequency", "form", "broad"):
            continue
        groups = set.intersection(*(set(v["groups"]) for v in entries))
        details[key] = {k: sum(v["groups"][k] for v in entries) for k in sorted(groups)}
    data.update({"累计": report, "分组": details, "采用": [v["selected"] for v in decisions]})
    return data
