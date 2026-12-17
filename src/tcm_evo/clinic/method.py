"""Sequential verbal feedback control. Condense previous errors into a portable reading method."""
from __future__ import annotations

from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..folio import reading
from ..io import digest, directory_lock, read_json
from . import corpus, tutorial

PROMPT = """你在把自己的中医辨证论治练习整理成一套供下一位自己使用的读案方法。下面是先前的方法和新交卷的十案，均有你的初判与专家原解。选一处最值得改变的思维习惯，另选一案防止矫枉过正。举证时说明两案何处得失。允许发现旧方法有害并撤销。每轮重新写下仍认可的完整方法。只对有证据的问题动笔。
方法要能跨疾病使用。它应当告诉自己在辨证时怎样核实病机和排除易混证、立法时怎样取舍主次、组方时怎样由治法搭起配伍结构、遣药时怎样核查每组分工是否合拍。具体写怎么查和何种证据应改变判断，不要泛泛鼓励。不要写具体病例、药名、方名、用法、剂量、排序、指标、选项或格式建议，不要以药倒推证候。每栏最多两句话。只返回JSON。
{"依据":["本轮案号","另一案号"],"反思":"结合两案的初判、原解说明哪条经验应变、哪条应留","辨证":"第一步","立法":"第二步","组方":"第三步","遣药":"第四步"}"""
STEPS = ("辨证", "立法", "组方", "遣药")


def check(d, evidence):
    ids = d.get("依据")
    if (not isinstance(ids, list) or len(ids) != 2 or not all(isinstance(k, str) and k in evidence for k in ids)
            or ids[0] == ids[1] or not consult.words(d.get("反思"))):
        raise ValueError("请列出本组两个不同案号并反思")
    if not all(consult.words(d.get(k)) and len(d[k]) <= 180 for k in STEPS):
        raise ValueError("四步均须精炼写出")


def study(root, train, llm):
    rows = tutorial.blinded_order(train)
    guide, history = {}, []
    for i in range(0, len(rows), tutorial.WIDTH):
        n = i//tutorial.WIDTH+1
        batch = rows[i:i+tutorial.WIDTH]
        folder = root / "rounds" / f"{n:02d}" / "work"
        seal = read_json(folder / "receipt.json")["seal"]
        facts, pred = corpus.reveal(folder, batch, seal)
        evidence = {r.cid: {"摘录": r.text, "初判": p["answer"] if p["ok"] else {}, "原解": facts[r.cid]}
                    for r, p in zip(batch, pred["answers"], strict=True)}
        payload = {"原方法": guide, "新案": evidence}
        path = root / "method" / str(n)
        with directory_lock(path):
            cases.freeze(path / "plan.json", {"prior": digest(history), "input": digest(payload),
                                              "code": reading.bundle([Path(__file__)])})
            d, log = inquiry.propose(llm, PROMPT, payload, "clinic_guide",
                                     lambda x, e=evidence: check(x, e))
            if d:
                guide = {k: d[k] for k in STEPS}
            event = {"round": n, "log": log, "after": digest(guide)}
            cases.freeze(path / "event.json", event)
            history.append(event)
            print("method", n, bool(d), flush=True)
    return {"E01": guide} if guide else {}, history
