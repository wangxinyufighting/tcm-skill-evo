"""Post-reveal contrasts and bounded revision, driven entirely by the case reader."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..folio import reading
from ..io import digest, directory_lock
from . import corpus, sitting

REVIEW = """这是中医文献研习。病例已交卷，现看到专家给出的证型、病机、原方和方解。你是前面作答的学生。挑选最能矫正自己的一对病例，最好有相似临床表现而病机治法不同。结合自己的具体误判或漏判，提炼下一次能用的辨证动作。不要只复述案情，不谈频率、得分或排序。术语是机器摘录，顺序不代表病程，原案尚有未摘出的信息，不能由原方反推缺失线索。不要写剂量、服法。不要杜撰专家治则。标题及文字里不列药名，配伍以引用方解的方式记录。
先对照旧心得。新材料迫使你改变旧说时优先改写某条；确有新的鉴别问题才新增；证据不可靠可暂缓；旧说有害可撤回。改写须重新给出完整心得，替换原条。每侧选一案，线索必须是该案摘录中的连续文字。两案分别引用一至两个本案专家方解分工的数字编号，系统会原样抄录相应分工和药味。在组方栏交代两例如何依治法安排主次，限定何时才能借用。只返回一个JSON对象，每个文字字段只写一句。暂缓或撤回只填动作、旧号、反思。
{"动作":"新增或改写或撤回或暂缓","旧号":"改写或撤回时填已有编号，否则留空","反思":"指出选中哪案的实际初判和专家判断的具体差异，如何纠正","题目":"下次需要主动问自己的辨证问题","甲":{"案":"真实案号","线索":"连续原文","方解":["1"]},"乙":{"案":"另一案号","线索":"连续原文","方解":["2"]},"辨证":"真正有区分力的证据和病机","立法":"两者为何要用不同治法或主次不同","组方":"按治法写配伍主次和取舍","边界":"什么情况下不得沿用或仍需存疑"}"""
FIELDS = ("题目", "辨证", "立法", "组方", "边界")
WIDTH = 10


def inspect(d, evidence, book):
    if d.get("动作") not in ("新增", "改写", "撤回", "暂缓") or not consult.words(d.get("反思")):
        raise ValueError("动作或反思缺失")
    if d["动作"] in ("改写", "撤回") and (not consult.words(d.get("旧号")) or d["旧号"] not in book):
        raise ValueError("请提供真实的旧号")
    if d["动作"] in ("暂缓", "撤回"):
        return
    if not all(consult.words(d.get(k)) and len(d[k]) <= 160 for k in FIELDS):
        raise ValueError("题目和辨证、立法、组方、边界请各写一句")
    chosen = set()
    for side in ("甲", "乙"):
        detail = d.get(side)
        if not isinstance(detail, dict) or not consult.words(detail.get("案")):
            raise ValueError("请标注案号")
        cid = detail["案"]
        if cid not in evidence or cid in chosen:
            raise ValueError("对读须选两个不同的本轮案号")
        chosen.add(cid)
        if not consult.words(detail.get("线索")) or detail["线索"] not in evidence[cid]["摘录"]:
            raise ValueError(f"{cid}线索请逐字引用本案摘录")
        ids = detail.get("方解")
        roles = evidence[cid]["专家"]["方解分工"]
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 2
                or any(not isinstance(i, str) or i not in roles for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError(f"请选一至两个本案{cid}方解编号，使用字符串")


def change(book, d, evidence, accession):
    result = deepcopy(book)
    if not d:
        return result, "invalid"
    inspect(d, evidence, book)
    action = d["动作"]
    if action == "暂缓":
        return result, action
    key = accession if action == "新增" else d["旧号"]
    if action == "撤回":
        del result[key]
        return result, action
    if action == "新增" and key in book:
        raise ValueError("duplicate accession")
    card = {k: d[k] for k in FIELDS}
    for side in ("甲", "乙"):
        x = d[side]
        fact = evidence[x["案"]]["专家"]
        card[side] = {"案": x["案"], "线索": x["线索"], "原证": fact["证型"],
                      "原案分工": [fact["方解分工"][i] for i in x["方解"]]}
    result[key] = card
    return result, action


def blinded_order(train):
    cases.isolate(train, [])
    return sorted(train, key=lambda r: digest(["clinic-20261217", r.cid]))


def learn(root, train, llm, *, stop=None, disclose=corpus.reveal):
    order = blinded_order(train)
    book, archive, track = {}, {}, []
    code = reading.bundle([Path(__file__), Path(inquiry.__file__)])
    for i in range(0, len(order), WIDTH):
        number = i//WIDTH+1
        batch = order[i:i+WIDTH]
        folder = root / "rounds" / f"{number:02d}"
        before = digest(book)
        with directory_lock(folder):
            cases.freeze(folder / "before.json", {"previous": digest(track), "book": before, "code": code})
            seal = sitting.sit(folder / "work", batch, {}, [book]*len(batch), llm, "practice")
            facts, answers = disclose(folder / "work", batch, seal)
            evidence = {r.cid: {"摘录": r.text, "初判": p["answer"] if p["ok"] else {},
                                "专家": facts[r.cid]}
                        for r, p in zip(batch, answers["answers"], strict=True)}
            if set(evidence).intersection(archive) or set(evidence) != set(facts):
                raise ValueError("different revealed cases")
            payload = {"旧心得": book, "新案": evidence}
            proposal, log = inquiry.propose(llm, REVIEW, payload, "clinic_review",
                                            lambda d, e=evidence, b=book: inspect(d, e, b))
            accession = f"C{number:02d}"
            after, status = change(book, proposal, evidence, accession)
            event = {"round": number, "before": before, "seal": seal, "input": digest(payload),
                     "history": log, "action": status, "after": digest(after)}
            cases.freeze(folder / "decision.json", event)
            cases.freeze(folder / "book.json", after)
            track.append(event)
            book = after
            archive.update({cid: {"摘录": x["摘录"], **x["专家"]} for cid, x in evidence.items()})
        print(number, status, len(book), flush=True)
        if stop == number:
            break
    return book, archive, track
