"""Ask the same agent to defend one narrow distinction per note, citing actual source cases."""
from __future__ import annotations

from ..io import digest
from . import cases, consult, inquiry, notebook

DEFEND = """你是方书研习者，完成一轮积累后接受反例答辩。治法和病机是暂拟解释，不能说成医家的原话，不能给剂量、用法或诊疗指示。请审核自己的旧札记，收回当前证据不能承担的分型和推断。保留一个有两条独立主治能举证的具体辨证要点，和一个容易混淆但关键线索不同的对照。不要罗列多个证型。可重新选案，必须核对案号和原文。与已经答辩的上一条重复且没有增量，或找不到两案，就只返回{"暂缓":"为什么收回"}。不用强行保留。
不得补造舌脉或把未写当阴性。用原文中的一个连续短语逐字支持每个判断。每案的关键线索要能让后学看清主证和兼证，分析一个分歧就好。辨证线索、证候、病机、鉴别边界、治法、尚待核实中不得出现任何药名、方名、频次或排名操作。组方思路只说分工关系，不堆药名。配伍从支持案真实药味中每案举两个例子，写明在治法下的假设性角色和配合关系，不得在解释中另举别的药。加减取舍限上述两条支持案之间的一项确实不同的用药，见于一例、未见另一例。以主治的兼症差异解释这种不同，承认方源不同等其他解释。禁止把药物差异说成疗效。尽量简短。
仅返回一个JSON对象，参考下列结构，案号、药名、引文按实际换掉。
{"问题":"精炼的鉴别问题","收回":"删除原来哪些泛化，为什么","支持":[["A01","原文片段"],["A02","原文片段"]],"对照":["A03","原文片段"],"辨证线索":"共同点和关键兼症","证候":"一个暂拟证候","病机":"原文怎样支持此解释","鉴别边界":"对照案为何不宜照搬，另应考虑什么","治法":"由此立一法并说明主次","尚待核实":"什么新证据会使本条失效","组方思路":"方的结构怎样实现治法","配伍":[["A01","药名","分工理由"],["A01","另一药","分工理由"],["A02","药名","分工理由"],["A02","另一药","分工理由"]],"加减取舍":{"见于":"A01","未见于":"A02","药名":"药名","引文":"见于该药一案的原文","解释":"兼症怎样影响理解","保留意见":"另一可能解释"}}"""
FIELDS = ("问题", "收回", "辨证线索", "证候", "病机", "鉴别边界", "治法", "尚待核实")


def check(proposal, archive):
    if consult.words(proposal.get("暂缓")):
        return
    if not all(consult.words(proposal.get(k)) for k in FIELDS):
        raise ValueError("需要写清收回哪些旧说并逐项回答")
    if not isinstance(proposal.get("支持"), list) or len(proposal["支持"]) != 2:
        raise ValueError("须集中论证一个要点，只选两个不同的支持案")
    positive = [notebook.cite(p, archive) for p in proposal["支持"]]
    negative = notebook.cite(proposal.get("对照"), archive)
    if len({*positive, negative}) != 3:
        raise ValueError("两条支持案和对照案不可重复")
    inquiry.check_design(proposal, {k: archive[k] for k in positive}, positive)
    if any(sum(x[0] == key for x in proposal["配伍"]) < 2 for key in positive):
        raise ValueError("每条支持案至少解释两味的配合")
    known = {h for v in archive.values() for h in v["原方"] if len(h) >= 2}
    if any(h in proposal[field] for h in known for field in FIELDS[2:]):
        raise ValueError("辨证部分不要出现药名")


def defend(llm, current, memory):
    cases.isolate([cases.Observation.from_dict(p["case"]) for p in memory], [])
    archive = {f"A{i+1:02d}": {"主治": p["case"]["text"], "原方": p["herbs"]} for i, p in enumerate(memory)}
    defended, logs = {}, {}
    for key, old in sorted(current.items()):
        proposal = {**consult.face(old), **consult.explanation(old),
                    **{k: old[k] for k in ("问题", "支持", "对照")}}
        body = {"待审核": proposal, "其他已保留问题": [v["问题"] for v in defended.values()],
                "已揭晓训练医案": archive}
        response, attempts = inquiry.propose(llm, DEFEND, body, "defend",
                                             lambda value: check(value, archive))
        logs[key] = attempts
        if not response or "暂缓" in response:
            continue
        note = {k: response[k] for k in (*FIELDS, "支持", "对照", "组方思路", "配伍", "加减取舍")}
        note.update({"编号": key, "版本": old["版本"]+1, "来源版本": old["版本"], "已核对方药": True})
        defended[key] = note
    consult.separate({"active": defended}, memory)
    return {"prior": digest(current), "active": defended, "logs": logs}
