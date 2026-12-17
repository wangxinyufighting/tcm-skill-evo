"""Recover new lessons discarded for failed quotation, holding the model's pair choice fixed."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..folio import reading
from ..io import digest, directory_lock
from . import readback, tutorial

INDEXED = """你正在重读自己选定的两份中医训练医案，核对一处初判并写可迁移的心得。两案仅有摘录，完整病机、证型、原方分工来自专家。不要以药倒推症状，不能把后见的判断说成初诊可见。证据有限就说出所缺条件，实在无法辨别可暂缓。只做文献辨析。不要写药名、剂量、服法。
每案从线索表选1至4个关键编号，从原案分工选一个编号。系统会按编号取回原字和药味。区分本案的事实与自己推测的经验。文字栏各一句，最多80字，须能在下案单独看懂。只回JSON。暂缓可只填动作和理由。
{"动作":"写入或暂缓","问题":"下次需要问自己的问题","辨证":"真正可见的分界和不同病机","立法":"两种情况如何取舍","组方":"治法如何落实到主法与兼顾的配伍结构","未明":"有什么反证要改主意或哪些条件不明时须保留","甲":{"据":["S1","S3"],"方":"F1"},"乙":{"据":["S2"],"方":"F2"}}"""


def table(fact):
    return {"线索表": {f"S{i}": s for i, s in enumerate(fact["摘录"].split("、"), 1)},
            "专家原证": fact["证型"], "原解病机": fact["病机"],
            "分工表": {"F"+k: value for k, value in fact["方解分工"].items()}}


def verified(d, problem):
    if d.get("动作") == "暂缓" and consult.words(d.get("理由")):
        return None
    if d.get("动作") != "写入" or not all(consult.words(d.get(k)) and len(d[k]) <= 100 for k in readback.TEXT):
        raise ValueError("写入时各栏精简，暂缓须说明理由")
    note = {k: d[k] for k in readback.TEXT}
    for side in ("甲", "乙"):
        ref = problem[side]
        part = d.get(side)
        if not isinstance(part, dict) or not part:
            raise ValueError("须指定两侧的证据")
        clues, role = part.get("据"), part.get("方")
        if (not isinstance(clues, list) or not 1 <= len(clues) <= 4
                or not all(isinstance(k, str) and k in ref["线索表"] for k in clues)
                or len(set(clues)) != len(clues) or not isinstance(role, str) or role not in ref["分工表"]):
            raise ValueError(f"{side}请选本案1至4个S编号和一个F编号")
        note[side] = {"案": problem["选案"][side], "引文": [ref["线索表"][k] for k in clues],
                      "原证": ref["专家原证"], "原解分工": ref["分工表"][role]}
    return note


def recover(root, train, archive, book, log, llm):
    ordered = tutorial.blinded_order(train)
    if set(archive) != {r.cid for r in ordered}:
        raise ValueError("unmatched teaching sources")
    result, events = deepcopy(book), []
    for event in log:
        n = event["round"]
        choice = event["choice"][-1]
        p = choice["proposal"]
        if (event.get("write") or choice["errors"] or p["动作"] != "另立"
                or not event.get("writing") or not event["writing"][-1]["errors"]):
            continue
        block = ordered[(n-1)*tutorial.WIDTH:n*tutorial.WIDTH]
        if (p["甲"] not in {r.cid for r in block} or p["乙"] not in {r.cid for r in ordered[:n*tutorial.WIDTH]}
                or p["甲"] == p["乙"]):
            raise ValueError("impossible pair")
        problem = {"选案": p, **{s: table(archive[p[s]]) for s in ("甲", "乙")}}
        out = root / "citations" / str(n)
        with directory_lock(out):
            cases.freeze(out / "plan.json", {"previous": digest(event), "input": digest(problem),
                                             "code": reading.bundle([Path(__file__)])})
            d, steps = inquiry.propose(llm, INDEXED, problem, "clinic_index",
                                       lambda a, q=problem: verified(a, q))
            note = verified(d, problem) if d else None
            if note:
                result[f"D{n:02d}"] = note
            record = {"round": n, "steps": steps, "added": bool(note), "book": digest(result)}
            cases.freeze(out / "edit.json", record)
            events.append(record)
    return dict(sorted(result.items())), events
