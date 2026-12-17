"""Induce a differential first. Link it to case-specific formula evidence in a second, separate act."""
from __future__ import annotations

from copy import deepcopy

from .consult import ask, explanation, face, herbs, words
from .notebook import cite

READ = """你是古方医案的学习者。先前已经根据主治辨证立法、组方遣药，现在看到原方后复盘。目标是给将来读到相似主治的自己留下一条有鉴别力的中医札记。原文与方书实际记录是事实，病机、证候、治法均属待验证推断。只讨论文献，不作诊疗。不要透露药名和方名，不能写数字调权、排名或命中策略。
自主选择最值得学习的一个问题。结合自己的具体得失，比较主症相近而关键兼症有别的方书记录。归纳哪些原文线索共同指向哪一病机，如何立法，对照案可能属于什么不同情况。不能补造舌脉，没写不等于不存在。要给后来的自己留下一个能被反例推翻的预期。已有札记若被新案挑战，请明确指出哪条原来过宽或不准，修订时保留仍成立部分。
只返回一个JSON对象。动作只允许填“新增”、一个可修订的既有编号如“K01”、或“暂缓”。选择已有编号表示完整替换该条的解释，新版需要给出证据。若无足够依据，可以只返回{"动作":"暂缓","复盘":"理由"}。引文必须逐字来自该案主治，每条2至24字，不能拼接。3至5条不同支持案，另有一条对照案。至少一条支持或对照必须来自给出的本轮案号。严禁把药味相同当作同一证。每个文字字段用一两句精炼中文。
{"动作":"新增","问题":"遇到何种相似表现要分清什么","复盘":"在哪一案曾作何判断，从什么事实获得教训，若修订明确原规则哪里不够","支持":[["A01","原文片段"],["A02","原文片段"],["A03","原文片段"]],"对照":["A04","原文片段"],"辨证线索":"可观察的症状组合","证候":"暂拟证","病机":"从线索到病机的解释","鉴别边界":"与对照案的关键差异，出现什么线索就不能套用","治法":"根据病机说明治法主次","尚待核实":"下一次见到怎样的反例需要重审"}"""
WRITE = """为已经提出的辨证立法假说增补组方、遣药经验。只做古方文献分析，不给用量、服法或现实治疗建议。对每张支持案核对真实药味。用自己的话解释如何把治法落实为方中分工，哪些药为同一目的用了不同办法，可能怎样配合。区分原方事实与方义推测。方书只有主治和药味，不能冒称医家明说的理由，不能从不同案推断医家确实做过加减。
配伍列3至5条，每条是[支持案号,原方一味的精确名字,在该治法中可能承担的任务及配合理由]，至少涉及两条不同支持案，且至少在同一案中解释两种不同药如何分工。加减取舍只举一种能逐字核对的差异。所选药必须实见于一条支持案，另一个不同案没有该药。另案可为其他支持案或对照。指出症状差异可能怎样影响取舍，并说明其他可能解释。证据不足只返回{"暂缓":"原因"}。只返回JSON。
{"组方思路":"治法如何落实到方的结构、主次和相互制约","配伍":[["A01","药名","作用与配合"],["A01","另一味药","作用与配合"],["A02","药名","作用与配合"]],"加减取舍":{"见于":"A01","未见于":"A02","药名":"药名","引文":"见于该药一案的主治连续片段","解释":"辨证差别和假设性解释","保留意见":"为什么不能断定"}}"""
REQUIRED = ("问题", "复盘", "辨证线索", "证候", "病机", "鉴别边界", "治法", "尚待核实")


def check_reason(d, archive, recent, choices):
    op = d.get("动作")
    if op == "暂缓" and words(d.get("复盘")):
        return
    if not words(op) or op not in choices:
        raise ValueError("动作必须严格选自"+str(choices))
    if not all(words(d.get(k)) for k in REQUIRED):
        raise ValueError("缺少问题、复盘或辨证立法解释")
    if not isinstance(d.get("支持"), list) or not 3 <= len(d["支持"]) <= 5:
        raise ValueError("支持须有三至五案")
    ids = [cite(v, archive) for v in d["支持"]]+[cite(d.get("对照"), archive)]
    if len(set(ids)) != len(ids):
        raise ValueError("支持和对照不可重用同一案")
    if not set(ids).intersection(recent):
        raise ValueError("须有本轮案号作支持或对照，可选"+str(recent))


def check_design(f, subset, positive):
    if words(f.get("暂缓")):
        return
    parts = f.get("配伍")
    if not words(f.get("组方思路")) or not isinstance(parts, list) or len(parts) < 3:
        raise ValueError("缺少组方说明或至少三条配伍解释")
    cited = set()
    for p in parts:
        if not isinstance(p, list) or len(p) != 3 or not all(words(s) for s in p):
            raise ValueError("每条配伍都要含案号、药名、解释")
        case, name, _ = p
        if case not in positive or name not in subset[case]["原方"]:
            raise ValueError(f"{case}不是支持案或其原方没有{name}")
        cited.add((case, name))
    if len(cited) != len(parts) or not 2 <= len({k for k, _ in cited}) < len(cited):
        raise ValueError("用至少两条支持案，并解释其中一案的不同药味")
    mod = f.get("加减取舍")
    if not isinstance(mod, dict) or not all(words(mod.get(k)) for k in
                                            ("见于", "未见于", "药名", "引文", "解释", "保留意见")):
        raise ValueError("加减取舍字段不完整")
    seen = cite([mod["见于"], mod["引文"]], subset)
    other, name = mod["未见于"], mod["药名"]
    if (seen not in positive or other not in subset or name not in subset[seen]["原方"]
            or name in subset[other]["原方"]):
        raise ValueError("药名差异与原方不符，请核对见于和未见于")


def propose(llm, prompt, payload, role, validate):
    log = []
    for _ in range(2):
        response = ask(llm, prompt, payload, role)
        try:
            validate(response)
        except ValueError as exc:
            log.append({"proposal": response, "errors": [str(exc)]})
            payload = {**payload, "上次作答": response, "请改正后完整作答": str(exc)}
            continue
        log.append({"proposal": response, "errors": []})
        return response, log
    return {}, log


def review(llm, memory, library, previous, step):
    archive = {f"A{i+1:02d}": {"主治": p["case"]["text"], "原方": p["herbs"]} for i, p in enumerate(memory)}
    recent = list(archive)[-len(previous):]
    attempts, changes = [], []
    book = deepcopy(library)
    prior = list(library["active"])
    judgments = {}
    for key, r in zip(recent, previous, strict=True):
        d = r["辨证立法"]
        judgments[key] = {k: d.get(k) for k in ("证候", "治法", "采用")}
        judgments[key]["拟用"] = herbs(r)
        judgments[key]["已通过格式检查"] = r["ok"]
    for phase in ("复查已用札记，若有新证据则收窄、修正或补充，没有则暂缓",
                  "寻找与现有札记不同的新鉴别问题，没有则暂缓"):
        revision = phase.startswith("复查")
        if revision and not prior:
            continue
        choices = prior if revision else ["新增"]
        notes = [{**face(v), **explanation(v), "问题": v["问题"], "支持": v["支持"], "对照": v["对照"]}
                 for v in book["active"].values()]
        body = {"本次任务": phase, "可选动作": [*choices, "暂缓"], "在用札记": notes, "本轮案号": recent,
                "本轮自己的判断": judgments, "方书记录": archive}
        d, logs = propose(llm, READ, body, "read_cases",
                          lambda v, choices=choices: check_reason(v, archive, recent, choices))
        attempts.extend(logs)
        if not d or d["动作"] == "暂缓":
            continue
        positive = [v[0] for v in d["支持"]]
        subset = {k: archive[k] for k in [*positive, d["对照"][0]]}
        f, logs = propose(llm, WRITE, {"辨证假说": d, "核对材料": subset}, "read_formulas",
                          lambda v, subset=subset, positive=positive: check_design(v, subset, positive))
        attempts.extend(logs)
        linked = bool(f) and "暂缓" not in f
        if not linked:
            f = {"配伍": [], "组方思路": "未核实，仅供鉴别", "加减取舍": {}}
        if not revision:
            book["counter"] += 1
        sid = d["动作"] if revision else f"K{book['counter']:02d}"
        prev = book["active"].get(sid)
        card = {k: d[k] for k in (*REQUIRED, "支持", "对照")}
        card.update({k: f[k] for k in ("配伍", "组方思路", "加减取舍")})
        card.update({"编号": sid, "版本": prev["版本"]+1 if prev else 1, "轮": step,
                     "操作": "修订" if revision else "新建", "已核对方药": linked})
        # A retrospective self-report can misquote the original diagnosis.
        # Keep it outside both inference stages and retain the actual contemporaneous judgment.
        card["复盘自述未核实"] = card.pop("复盘")
        card["本轮原判"] = {k: {v: judgments[k][v] for v in ("证候", "治法")}
                        for k in subset if k in judgments}
        book["active"][sid] = card
        changes.append(card)
    return book, changes, attempts
