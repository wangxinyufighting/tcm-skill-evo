"""Ask a clinical question before opening a note. A declined consultation preserves the original answer."""
from __future__ import annotations

from pathlib import Path

from ..apprentice import cases, consult
from ..io import digest, directory_lock, read_json
from . import lessons, reading

INQUIRE = """方书研习。先前已有独立初判。以下只给你自己列出的鉴别问题。逐字核对当前主治与原判。初判遗漏了哪一项重要兼症或过早断定了什么病机？只有存在具体疑点、且某个问题正好能帮助你辨明主法时，才申请读一条札记。不能因同有咳嗽而申请。不能补造舌脉、回推旧案。不要写药名，只回JSON。无须查证则{"申请":"无","理由":"简短说明"}。要查证则{"申请":"问题编号","引文":"主治连续短语","理由":"从何线索怀疑原辨证立法的哪一点，有何不同解释"}。"""
RECONSIDER = """方书文献复原。你有一份独立原判和一个具体疑点，请复核，不对现实诊疗给建议。只判断该疑点是否成立。若提供旧札记，必须核对本案可见的原文线索与反例。若没有提供，用自身知识复核。不要为改而改。不能因方中药名、其他案的结论或未载的症状而改变判断；不可补造舌脉。如果现有文字并不足以更改辨证或主法，只返回{"处理":"保留","理由":"为何证据不足"}。
只有辨证或法度主次确应改变时才重新作答，禁止仅调换药味顺序。引用当前主治连续短语，说明旧案与本案何处相同、何处有别，指出具体更改了哪一步。用通用中文单味名，不给剂量和用法，先写主法所用，再写兼顾，最多18味。只回JSON。
{"处理":"更正","理由":"哪条原文证据使哪一层医理改变","新判":{"引文":"主治连续片段","辨证":"暂拟证候","病机":"根据与存疑","鉴别":"不同解释与边界","立法":"主次","组方":"如何落实治法","遣药":[["药名","职责"]],"经验影响":"改变的具体原因"}}"""


def request(llm, obs, before, topics):
    if not before["ok"]:
        return {"status": "invalid_first"}
    belief = {k: before["answer"][k] for k in ("辨证", "病机", "鉴别", "立法")}
    body = {"主治": obs.text, "原判": belief, "鉴别问题": topics}
    data = consult.ask(llm, INQUIRE, body, "folio_question")
    key = data.get("申请")
    valid = consult.words(key) and consult.words(data.get("理由"))
    if valid and key == "无":
        outcome = "pass"
    elif valid and key in topics and consult.words(data.get("引文")) and data["引文"] in obs.text:
        outcome = "ask"
    else:
        outcome = "invalid_request"
    return {"prompt": digest(body), "status": outcome, "data": data}


def review(llm, obs, before, inquiry, note):
    if inquiry["status"] != "ask":
        if inquiry["status"] == "invalid_request":
            return {"action": "invalid", "out": {"ok": False, "answer": {}}}
        return {"action": inquiry["status"], "out": before}
    body = {"主治": obs.text, "原判": before["answer"], "疑点": inquiry["data"], "查到的旧札记": note}
    data = consult.ask(llm, RECONSIDER, body, "folio_recheck")
    prompt = digest(body)
    new = data.get("新判")
    outcome, record = "invalid", {"ok": False, "answer": {}}
    if consult.words(data.get("理由")):
        if data.get("处理") == "保留":
            outcome, record = "keep", before
        elif (data.get("处理") == "更正" and isinstance(new, dict) and reading.accepted(new, obs.text)
              and any(new[k] != before["answer"][k] for k in ("辨证", "立法"))):
            outcome, record = "replace", {"prompt": prompt, "ok": True, "answer": new}
    return {"action": outcome, "prompt": prompt, "data": data, "out": record}


def base(root, book, rows):
    sequence, _, state = lessons.study(root, book)
    old = read_json(root / "valid/blank/sealed.json")
    anchor = read_json(root / "valid/blank/receipt.json")
    if (digest(old) != anchor["seal"] or [r.to_dict() for r in rows] != old["plan"]
            or not all(r.split == "valid" for r in rows)):
        raise ValueError("changed initial forecasts")
    active = sequence[-1]
    topics = {k: v["问题"] for k, v in active.items()}
    plan = {"source": digest(state), "initial": anchor["seal"], "heads": digest(topics),
            "code": reading.bundle([Path(__file__)])}
    return plan, old["predictions"]["blank"], active, topics


def run(root, book, rows, llm):
    plan, before, active, topics = base(root, book, rows)
    work = root / "review"
    with directory_lock(work):
        cases.freeze(work / "plan.json", plan)
        questions = []
        for i in range(0, len(rows), reading.BATCH):
            ids = list(range(i, min(i+reading.BATCH, len(rows))))
            current = llm.map(lambda j: request(llm, rows[j], before[j], topics), ids)
            cases.freeze(work / f"part_{i}.json", current)
            questions.extend(current)
            print("inquire", len(questions), sum(v["status"] == "ask" for v in questions), flush=True)
        cases.freeze(work / "questions.json", questions)
        receipts = {}
        for arm in ("question", "consult"):
            def judge(j, condition=arm):
                query = questions[j]
                note = active[query["data"]["申请"]] if condition == "consult" and query["status"] == "ask" else {}
                return review(llm, rows[j], before[j], query, note)

            checked = llm.map(judge, list(range(len(rows))))
            cases.freeze(work / f"{arm}.json", checked)
            policy = {"plan": plan, "questions": digest(questions), "review": digest(checked)}
            receipts[arm] = cases.seal(work / arm, rows, policy, {arm: [r["out"] for r in checked]})
            print(arm, sum(r["action"] == "replace" for r in checked), flush=True)
        cases.freeze(work / "submission.json", receipts)
        return receipts
