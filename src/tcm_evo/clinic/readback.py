"""A second reading of the same completed trials with access to earlier revealed sources."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..folio import reading
from ..io import digest, directory_lock, read_json
from . import corpus, tutorial

CHOOSE = """你正在重读自己的中医文献错题。新案是你刚才交卷再读专家原解的一组医案。旧案索引中的病例也是你已完成的训练案。你有权自主选择对读对象、质疑自己原来的判断，或决定证据不足暂缓。只做文献辨析，不涉及诊疗。
找出对下一案最有用的一处误判或立法偏差。甲必须为新案且能逐字指出自己原来的一段判断。乙可从本轮或以往任何一案选择。找有相似表象而处理有重要差异的两案，不能凭药味倒推。若是修订，明确要推翻旧心得哪一句，乙须为该旧心得原来引用的一案。全新问题请另立一条，不要把换了主题当作修订。只回JSON。若暂缓只填动作与理由。
{"动作":"另立或修订或暂缓","旧号":"修订时填编号，另立时为空","甲":"本轮案号","乙":"另一已见案号","原判":"逐字引用甲初判中辨证、鉴别、立法或组方中的一段连续文字","旧说":"修订时逐字引旧心得中要纠正的短语，另立时留空","理由":"原判在哪一步可能出错，要比对什么"}"""
WRITE = """你是研习中医医案的学生。你已选出两案和要纠正的原判，现拿到两案各自的原始记录。请写下次遇见类似病例可执行的一条鉴别心得。教自己如何对线索赋予不同意义，怎样由此决定主法、方义和不同药组的任务。只做文献研究，勿写剂量、服法。资料仅有摘词且可能缺失，专家病机和方解来自全文，不能由结果反推未写的线索。分歧如果在现有摘录中不可辨，应写明尚须查什么，不要臆造理由。无从比较可暂缓。
甲乙各取本案一段连续摘录和一条原方解编号。系统会从各自原案另附该分工及药名，文字中不写药名。文字只谈可迁移的判断，一栏不超过80个汉字，不要用甲乙代词代替实际病机。修订要保留仍成立的部分。仅返回JSON。
{"动作":"写入或暂缓","问题":"接诊要追问的一句话","辨证":"分界线索和相反解释","立法":"为何应改主法或不改","组方":"该对比怎样改变方中分工与取舍","未明":"至少指出一个不能沿用的情形或缺失条件","甲":["逐字线索","方解编号"],"乙":["逐字线索","方解编号"]}"""
TEXT = ("问题", "辨证", "立法", "组方", "未明")


def choose(d, book, new, known):
    if d.get("动作") not in ("另立", "修订", "暂缓") or not consult.words(d.get("理由")):
        raise ValueError("缺少动作或理由")
    if d["动作"] == "暂缓":
        return
    if not all(consult.words(d.get(x)) for x in ("甲", "乙", "原判")):
        raise ValueError("须填甲乙案号及甲初判")
    a, b = d["甲"], d["乙"]
    if a not in new or b not in known or a == b:
        raise ValueError("甲须为当轮，乙须为不同的已揭晓案号")
    if not all(known[k]["方解分工"] for k in (a, b)):
        raise ValueError("请选有可核对方解的两案")
    if len(d["原判"]) < 4 or not any(d["原判"] in new[a]["初判"].get(k, "") for k in ("辨证", "鉴别", "立法", "组方")):
        raise ValueError("甲原判须为初判原句中的连续引文，至少四字")
    if d["动作"] == "修订":
        key = d.get("旧号")
        if not consult.words(key) or key not in book or b not in [book[key][s]["案"] for s in ("甲", "乙")]:
            raise ValueError("修订时请标明已有旧号，乙为该条的来源之一；新问题可另立")
        if not consult.words(d.get("旧说")) or len(d["旧说"]) < 4 or not any(
                d["旧说"] in book[key][k] for k in TEXT):
            raise ValueError("旧说须引用原句至少四字")


def parse(d, pair):
    if d.get("动作") == "暂缓":
        return
    if d.get("动作") != "写入" or not all(consult.words(d.get(k)) and len(d[k]) <= 100 for k in TEXT):
        raise ValueError("请精简各文字栏，动作须为写入或暂缓")
    for side, fact in pair.items():
        link = d.get(side)
        if (not isinstance(link, list) or len(link) != 2 or not all(consult.words(v) for v in link)
                or link[0] not in fact["摘录"] or link[1] not in fact["方解分工"]):
            raise ValueError(f"{side}请核对逐字引文和该案方解编号，编号写字符串")


def retry(llm, book, previous, recent, n):
    if set(previous).intersection(recent):
        raise ValueError("case repeated during readback")
    known = {**previous, **{cid: data["原案"] for cid, data in recent.items()}}
    index = {k: [v["摘录"], v["证型"]] for k, v in previous.items() if v["方解分工"]}
    payload = {"新案": recent, "旧案索引": index, "我的心得": book}
    proposal, steps = inquiry.propose(llm, CHOOSE, payload, "clinic_pairs",
                                      lambda d: choose(d, book, recent, known))
    log = {"round": n, "input": digest(payload), "choice": steps}
    if not proposal or proposal["动作"] == "暂缓":
        return book, known, log
    pair = {s: known[proposal[s]] for s in ("甲", "乙")}
    amended = proposal["动作"] == "修订"
    key = proposal["旧号"] if amended else f"D{n:02d}"
    if not amended and key in book:
        raise ValueError("duplicate lesson")
    p = {"对读理由": proposal, "来源": pair, "待改原文": book.get(key, {})}
    d, log["writing"] = inquiry.propose(llm, WRITE, p, "clinic_comparison", lambda x: parse(x, pair))
    if not d or d["动作"] == "暂缓":
        return book, known, log
    note = {k: d[k] for k in TEXT}
    for side, fact in pair.items():
        clue, i = d[side]
        note[side] = {"案": proposal[side], "引文": clue, "原证": fact["证型"], "原解分工": fact["方解分工"][i]}
    after = deepcopy(book)
    after[key] = note
    log["write"] = key
    log["past"] = proposal["乙"] in previous
    return after, known, log


def study(root, train, llm, *, disclose=corpus.reveal):
    records = tutorial.blinded_order(train)
    book, old, log = {}, {}, []
    for i in range(0, len(train), tutorial.WIDTH):
        n = 1+i//tutorial.WIDTH
        batch = records[i:i+tutorial.WIDTH]
        folder = root / "rounds" / f"{n:02d}" / "work"
        seal = read_json(folder / "receipt.json")["seal"]
        answers, pred = disclose(folder, batch, seal)
        recent = {r.cid: {"初判": p["answer"] if p["ok"] else {}, "原案": {"摘录": r.text, **answers[r.cid]}}
                  for r, p in zip(batch, pred["answers"], strict=True)}
        out = root / "readback" / f"{n:02d}"
        with directory_lock(out):
            cases.freeze(out / "plan.json", {"previous": digest(log), "seal": seal,
                                             "code": reading.bundle([Path(__file__)])})
            book, old, event = retry(llm, book, old, recent, n)
            event["after"] = digest(book)
            log.append(event)
            cases.freeze(out / "record.json", event)
            cases.freeze(out / "book.json", book)
        print("readback", n, event.get("write", "-"), len(book), flush=True)
    return book, log
