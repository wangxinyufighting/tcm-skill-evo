"""Revisit failed reflections. First reconstruct the evidence, then decide if an old belief should change."""
from __future__ import annotations

from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..io import digest, read_json
from . import lessons, reading

CONTRAST = """你在校订自己的方书研习。下面只有此前未能写清的一对医案，原先的问题也可能有错。回到封存的独立初判与医家的案文，只抓一个足以改变判断的分歧。医家怎样解释病机或立法？哪些地方与原判不合？辨证必须使用原先就能看见的线索。若两案根本没有共同困惑，明说暂缓，不要过度类比。未写不等于没有，不能把原方反推成病史。仅文献研究，不给剂量用法或现实建议。
选择案文中的判断或治法原句，填对应的整数句号。医家没有写药义，故方中角色都是你的猜想。不要把医家原话当作预测时就能知道的症状。每案的配伍从各自的原方中选择两种真实的药，药名只出现在配伍的药名格，其余用分工表述。只返回JSON，一项一个短句，按给定次序写两案，不改换案例。也可仅返回{"暂缓":"原因"}。
{"问题":"一个可供下次追问的鉴别点","两案":[{"句号":1,"辨证":"依据可见线索推断","立法":"由何立何法","组方":"主辅结构","配伍":[["原名","为何用"],["另一原名","为何配"]]},{"句号":1,"辨证":"与前案区分","立法":"因何转法","组方":"主次","配伍":[["原名","为何用"],["另一原名","为何配"]]}],"分歧":"哪一步原判应怎样修正，遇什么线索改法","失效条件":"不能类推的情形"}"""
DECIDE = """你正在整理自己从医案学到的经验。已经核对过新对读中的案号、医家原话出处和药名。先判断它是否真的挑战或补充某条旧说。仅在针对同一个鉴别问题、有理由修正旧说时，给出要修订的旧编号，并明确写出哪一点须放弃、哪些仍成立。新旧不能互相替代时，若有独立增量选新增，否则暂缓。不能只因题目都有咳嗽就合并。只许从可选动作数组中抄一个值，不能写“修订”两个字。不要谈排名或疗效，不给诊疗建议。只输出JSON。
{"动作":"可选动作中的一个值","理由":"具体哪些旧判断需改或保留","新边界":"下一案哪种情况不能照搬新说或旧说"}"""


def sentences(record):
    # Preserve the literal clauses, including the author's wording.
    return {str(i): s for i, s in enumerate(record["案文"].split("。"), 1)
            if len(s) >= 2 and s not in record["观察"] and not s.startswith("（")}


def restore(d, pair, history):
    if consult.words(d.get("暂缓")):
        return None
    if not isinstance(d.get("两案"), list) or len(d["两案"]) != 2:
        raise ValueError("请按给定次序对读两案")
    items = []
    for p, k in zip(d["两案"], pair, strict=True):
        row = history[k]
        phrases = sentences(row)
        if not isinstance(p, dict) or str(p.get("句号")) not in phrases:
            raise ValueError(f"{k}请从句号{list(phrases)}中选一句")
        items.append({**p, "案号": k, "线索": row["观察"], "医家原话": phrases[str(p["句号"])]})
    v = {**d, "动作": "新增", "反省": d.get("分歧"), "两案": items}
    lessons.check(v, history, pair, [])
    return lessons.distilled("待议", v)


def action(d, allowed):
    if d.get("动作") not in allowed or not consult.words(d.get("理由")) or not consult.words(d.get("新边界")):
        raise ValueError(f"请选择一个动作 {allowed}，填明理由及新边界")


def drafts(root, count):
    earlier, rejected = {}, []
    for i in range(1, count+1):
        folder = root / "lessons" / str(i)
        sealed = read_json(folder / "sealed.json")
        for obs, forecast in zip(sealed["plan"], sealed["predictions"]["practice"], strict=True):
            earlier[obs["cid"]] = forecast["answer"] if forecast["ok"] else {}
        for e in read_json(folder / "review.json")["events"]:
            if e["decision"] != "invalid":
                continue
            proposal = e["attempts"][-1]["proposal"]
            notes = proposal.get("两案")
            if not isinstance(notes, list) or len(notes) != 2 or not all(isinstance(p, dict) for p in notes):
                continue
            ids = [r.get("案号") for r in notes]
            if not all(consult.words(k) and k in earlier for k in ids) or ids[0] == ids[1]:
                continue
            rejected.append((ids, proposal.get("问题", ""), i))
    return earlier, rejected


def seminar(root, book, llm):
    sequence, memory, state = lessons.study(root, book)
    folder = root / "seminar"
    old, rejected = drafts(root, len(sequence))
    active = dict(sequence[-1])
    plan = {"basis": digest(state), "prior": digest(active), "code": reading.bundle([Path(__file__)]),
            "review": digest(rejected)}
    cases.freeze(folder / "plan.json", plan)
    trail = []
    for pair, issue, i in rejected:
        brief = [{"案号": k, "观察": memory[k]["观察"], "案文摘句": sentences(memory[k]),
                  "原方": memory[k]["原方"], "原判": old[k]} for k in pair]
        body = {"原问题待核": issue, "两案": brief}
        draft, attempts = inquiry.propose(llm, CONTRAST, body, "folio_contrast",
                                          lambda d, ids=pair: restore(d, ids, memory))
        record = {"from": i, "pair": pair, "prior": digest(active), "attempts": attempts}
        lesson = restore(draft, pair, memory) if draft else None
        if lesson:
            allowed = ["新增", "暂缓", *active]
            prompt = {"新对读": lesson, "已有": active, "可选动作": allowed}
            result, routing = inquiry.propose(llm, DECIDE, prompt, "folio_decide",
                                              lambda d, a=allowed: action(d, a))
            record.update({"decisions": routing, "choice": result})
            if result and result["动作"] != "暂缓":
                key = result["动作"] if result["动作"] != "新增" else f"L{len(active)+1}"
                active[key] = {**lesson, "编号": key, "新边界": result["新边界"]}
                record.update({"id": key, "accepted": active[key]})
        trail.append(record)
        cases.freeze(folder / f"{len(trail)}.json", record)
        print(i, pair, record.get("id", "skipped"), [s["errors"] for s in attempts], flush=True)
    result = {"plan": plan, "trail": digest(trail), "active": active}
    cases.freeze(folder / "done.json", result)
    return result


def verified(root, book):
    sequence, memory, state = lessons.study(root, book)
    current = dict(sequence[-1])
    _, rejected = drafts(root, len(sequence))
    folder = root / "seminar"
    trace = []
    for j, (pair, _, i) in enumerate(rejected, 1):
        event = read_json(folder / f"{j}.json")
        if event["pair"] != pair or event["from"] != i or event["prior"] != digest(current):
            raise ValueError("changed draft")
        if event.get("id"):
            choice = event["choice"]
            action(choice, ["新增", *current])
            k = choice["动作"] if choice["动作"] != "新增" else f"L{len(current)+1}"
            note = restore(event["attempts"][-1]["proposal"], pair, memory)
            current[k] = {**note, "编号": k, "新边界": choice["新边界"]}
            if event["id"] != k or event["accepted"] != current[k]:
                raise ValueError("unverified change")
        trace.append(event)
    result = read_json(folder / "done.json")
    plan = {"basis": digest(state), "prior": digest(sequence[-1]), "code": reading.bundle([Path(__file__)]),
            "review": digest(rejected)}
    if result != {"plan": plan, "active": current, "trail": digest(trace)}:
        raise ValueError("changed seminar")
    return result
