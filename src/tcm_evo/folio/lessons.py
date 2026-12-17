"""A reader corrects its judgments with the historical author's own words, in four windows."""
from __future__ import annotations

from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..io import digest, directory_lock, read_json, save_json
from . import casebook, reading

LESSON = """你是研读医案的中医学生。每批已经独自辨证立法和组方遣药，现在才能看到医家原文与原方。请自主提炼一条遇到新案可复用的鉴别与取舍经验。优先从自己初判与医家原话有实质分歧的地方学，不能凭记忆编造自己曾经如何判断。只研究方书，不给剂量、用法或现实建议。不能把药味的有无当作病机证明。
选两条表面相近但值得分辨的已读案例，至少一条来自本轮。给每案找出在揭晓前就能看见的线索，再引一条原文独有的医家判断或立法。引文必须逐字连续，不得拼接。说清你从差异中学到的具体病机、治法和相应配伍结构，以及什么情形连这两案都不能套用。每案挑原方中的两味，分别解释承担什么任务。药名只写在配伍的药名位置，其余用药物分工和治法表述，解释均为假说。未写不等于没有，缺失的线索不可从原方倒推。不得写排序、频率、分数或操作算法。
动作可为新增或一个已存在的可修订编号。若与旧条目相似，优先用新案缩小或修订旧说，解释放弃哪条推断。若没有增量就只回{"动作":"暂缓","反省":"理由"}。每条只聚焦一个鉴别问题。只输出JSON，解释各一短句。案号用实际值。
{"动作":"新增","问题":"遇到什么相似表现要追问什么","反省":"初判究竟哪里不足或要撤回什么旧说","两案":[{"案号":"Y001","线索":"观察中的短引文","医家原话":"案文中超出观察的判断短句","辨证":"我的病机解释","立法":"主法及所据","组方":"主辅分工及协同","配伍":[["药名","该味的角色"],["药名","该味的角色"]]},{"案号":"Y002","线索":"短引文","医家原话":"判断短句","辨证":"解释","立法":"主次","组方":"结构","配伍":[["药名","作用"],["药名","作用"]]}],"分歧":"哪条兼症如何改变治法和组方","失效条件":"遇何反例或缺何关键证据须停止沿用"}"""
KEYS = ("线索", "医家原话", "辨证", "立法", "组方")


def check(note, archive, recent, editable):
    if not consult.words(note.get("反省")):
        raise ValueError("请说明反省或暂缓的理由")
    if note.get("动作") == "暂缓":
        return
    if note.get("动作") not in ["新增", *editable]:
        raise ValueError("请使用可选动作")
    if not all(consult.words(note.get(k)) for k in ("问题", "分歧", "失效条件")):
        raise ValueError("须写出鉴别问题、分歧及边界")
    pair = note.get("两案")
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("恰好两条案例")
    used = set()
    for p in pair:
        if (not isinstance(p, dict) or not consult.words(p.get("案号")) or p["案号"] not in archive
                or not all(consult.words(p.get(k)) for k in KEYS)):
            raise ValueError("逐案填写全部字段")
        key = p["案号"]
        row = archive[key]
        used.add(key)
        if p["线索"] not in row["观察"]:
            raise ValueError(f"{key}线索只能逐字引自观察，含标点")
        quote = p["医家原话"]
        if len(quote) < 2 or quote not in row["案文"] or quote in row["观察"]:
            raise ValueError(f"{key}请引用案文中超出观察的连续判断原话，逐字逐标点")
        roles = p.get("配伍")
        if (not isinstance(roles, list) or len(roles) != 2 or not all(isinstance(v, list) and len(v) == 2
                and all(consult.words(s) for s in v) and v[0] in row["原方"] for v in roles)
                or roles[0][0] == roles[1][0]):
            raise ValueError(f"{key}须选两味不同的原方原名并各写作用")
    if len(used) != 2 or not used.intersection(recent):
        raise ValueError("必须对读两条不同案例，至少一条本轮新案")


def distilled(key, note):
    items = [{k: r[k] for k in ("案号", *KEYS, "配伍")} for r in note["两案"]]
    return {"编号": key, "问题": note["问题"], "两案": items, "分歧": note["分歧"], "失效条件": note["失效条件"]}


def review(llm, memory, recent, active, answers):
    current, events = dict(active), []
    judgments = {k: {"有效": p["ok"], "原判": p["answer"] if p["ok"] else {}}
                 for k, p in zip(recent, answers, strict=True)}
    editable = list(active)
    for aim in ("检验已有经验或归纳本批最需纠正的一处", "再找一个不同且尚未解决的鉴别问题，没有则暂缓"):
        body = {"任务": aim, "本轮原判": judgments, "本轮新案": list(recent), "已读": memory,
                "现有札记": list(current.values()), "可修订": editable}
        d, attempts = inquiry.propose(llm, LESSON, body, "folio_lesson",
                                        lambda v: check(v, memory, recent, editable))
        if not d or d["动作"] == "暂缓":
            events.append({"decision": "defer" if d else "invalid", "attempts": attempts})
            continue
        sid = d["动作"]
        if sid == "新增":
            sid = f"L{len(current)+1}"
        else:
            editable.remove(sid)
        current[sid] = distilled(sid, d)
        events.append({"decision": sid, "attempts": attempts})
    return current, events


def version():
    return {**reading.version(), **reading.bundle([Path(__file__), Path(casebook.__file__), Path(inquiry.__file__)])}


def study(root, book, llm=None, *, stop=None):
    lines = casebook.chapter(book)
    batches = casebook.curriculum(lines)
    return learn(root / "lessons", lines, batches, llm, stop=stop)


def learn(folder, lines, batches, llm, *, stop=None):
    rows = [r for batch in batches for r in batch]
    cases.isolate(rows, [])
    signature = {"code": version(), "source": casebook.SHA, "model": consult.MODEL,
                 "plan": digest([[r.to_dict() for r in b] for b in batches])}
    with directory_lock(folder):
        status = folder / "state.json"
        state = read_json(status) if status.exists() else {"signature": signature, "steps": []}
        if state["signature"] != signature or len(state["steps"]) > len(batches):
            raise ValueError("different exercise")
        active, memory, sequence = {}, {}, []
        for i, batch in enumerate(batches[:stop], 1):
            part = folder / str(i)
            done = i <= len(state["steps"])
            if done:
                receipt = state["steps"][i-1]["seal"]
            else:
                if llm is None:
                    raise ValueError("finish learning first")
                materials = list(active.values())
                predictions = llm.map(lambda r, m=materials: reading.forecast(llm, r, m), batch)
                receipt = cases.seal(part, batch, active, {"practice": predictions})
            if read_json(part / "sealed.json")["policy"] != digest(active):
                raise ValueError("changed notebook")
            new, answers = casebook.reveal(lines, batch, part, receipt)
            memory.update(new)
            if done:
                result = read_json(part / "review.json")
            else:
                edited, events = review(llm, memory, new, active, answers)
                result = {"book": edited, "events": events}
                cases.freeze(part / "review.json", result)
            commitment = {"seal": receipt, "facts": digest(new), "review": digest(result)}
            if done:
                if state["steps"][i-1] != commitment:
                    raise ValueError("modified lesson")
            else:
                state["steps"].append(commitment)
                save_json(status, state)
                print("lesson", i, len(memory), sum(a["ok"] for a in answers),
                      [(k["decision"], [v["errors"] for v in k["attempts"]]) for k in result["events"]], flush=True)
            active = result["book"]
            sequence.append(active)
        return sequence, memory, state
