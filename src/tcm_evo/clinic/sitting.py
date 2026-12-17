"""One subject, one direct composition. Neither the writer nor its memory sees a score."""
from __future__ import annotations

import re
from pathlib import Path

from ..apprentice import cases, consult
from ..folio import reading
from ..io import digest, directory_lock, read_json
from . import corpus

TASK = """这是中医文献复原与辨证练习，不是临床诊疗。仅有线索摘录，可能不完整或来自不同时间。短主治也可能并列多个适应证。不补造病史舌脉。只凭现有信息还原最可能的一条辨证立法思路。说明易混情况及改变主法所需的关键分歧。若有前人案或你自学的心得，先判断条件是否相合，有帮助才采用，注明编号与具体影响，不得照搬不相干的病机、药名。
按治法复原一张原方。先写体现主法的配伍，再写辅法或兼顾；每组说明作用及组内分工。药名用常用中文单味名，略去炮制和产地，至多18味，全方不重复。切勿写剂量、服法或医疗建议。语句务必精炼。仅返回一个JSON对象，格式如下。
{"证据":"摘录中的一段连续文字","辨证":"证型与关键病机","鉴别":"易混情况及分歧","立法":"主次治法","组方":"用什么配伍结构落实主法","遣药":[["同组药的作用与分工","药名","药名"],["分工","药名"]],"借鉴":"无或编号及改变了哪一步"}"""
CHOICE = """
另给证型和治法两组独立选项，用作术语表。仍须完成上述开放题。最后在同一JSON中另加两个字段"证型选答":["A"],"治法选答":["B","D"]，每组按自己的判断选齐全部符合的选项，单选或多选均可，不重复。示例字母与数量没有提示作用。"""
WIDTH = 12


def names(d):
    groups = d.get("遣药")
    if not isinstance(groups, list) or not groups:
        return []
    meds = []
    for group in groups:
        if (not isinstance(group, list) or len(group) < 2 or not consult.words(group[0])
                or not all(isinstance(x, str) and re.fullmatch("[一-鿿]{1,10}", x) for x in group[1:])):
            return []
        meds.extend(group[1:])
    return meds if len(meds) == len(set(meds)) and len(meds) <= 18 else []


def valid(d, text, menu):
    if not all(consult.words(d.get(k)) for k in ("证据", "辨证", "鉴别", "立法", "组方", "借鉴")):
        return False
    for k, choices in menu.items():
        labels = d.get(k+"选答")
        if (not isinstance(labels, list) or not labels or not all(isinstance(s, str) and s in choices for s in labels)
                or len(set(labels)) != len(labels)):
            return False
    return d["证据"] in text and bool(names(d))


def request(row, menu, notes):
    return {"线索摘录": row.text, "选项": menu, "参考": notes}


def answer(llm, task):
    prompt = request(*task)
    d = consult.ask(llm, TASK + (CHOICE if task[1] else ""), prompt, "clinic")
    return {"prompt": digest(prompt), "answer": d, "ok": valid(d, task[0].text, task[1])}


def meds(p):
    return names(p["answer"]) if p["ok"] else []


def sit(folder, rows, menu, materials, llm, condition):
    cases.isolate([], rows)
    if (not rows or (menu and set(menu) != {r.cid for r in rows}) or len(rows) != len(materials)
            or len({r.split for r in rows}) != 1):
        raise ValueError("unmatched cases")
    tasks = [(r, menu.get(r.cid, {}), m) for r, m in zip(rows, materials, strict=True)]
    plan = {"exposure": condition, "model": consult.MODEL, "prompts": digest([request(*x) for x in tasks]),
            "ids": [r.cid for r in rows], "code": reading.bundle([Path(m.__file__) for m in
            (consult, corpus, cases)]+[Path(__file__)])}
    with directory_lock(folder):
        cases.freeze(folder / "plan.json", plan)
        done = []
        for i in range(0, len(rows), WIDTH):
            part = folder / f"part_{i:04d}.json"
            chunk = tasks[i:i+WIDTH]
            if part.exists():
                state = read_json(part)
                batch = state["out"]
                if state["plan"] != digest(plan) or state["receipt"] != digest(batch):
                    raise ValueError("mismatched chunk")
            else:
                if llm is None:
                    raise ValueError("incomplete submission")
                batch = llm.map(lambda args: answer(llm, args), chunk)
                cases.freeze(part, {"plan": digest(plan), "receipt": digest(batch), "out": batch})
            for args, p in zip(chunk, batch, strict=True):
                if p["prompt"] != digest(request(*args)) or p["ok"] != valid(p["answer"], args[0].text, args[1]):
                    raise ValueError("different forecast")
            done.extend(batch)
            print(folder.name, len(done), len(rows), sum(p["ok"] for p in done), flush=True)
        seal = cases.seal(folder, rows, plan, {"answers": done})
        cases.freeze(folder / "receipt.json", {"plan": digest(plan), "seal": seal})
        return seal
