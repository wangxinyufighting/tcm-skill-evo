"""Ask the reader to seek out new training cases where the limits of its own teaching are unclear."""
from __future__ import annotations

import re
from pathlib import Path

from ..apprentice import cases, consult, inquiry
from ..io import digest, directory_lock, read_json
from . import casebook, lessons, reading

SEARCH = """你要检验自己在读医案时总结的鉴别问题能否迁移到简短的方书主治。只给你的札记和两案在揭晓前能看到的观察。你将能在训练主治中按字面查找短语。请自己指出最需要反驳的旧推断、能改变治法的分歧，拟定三组能见于主治的短线索，每组2至5个，每词1至12个汉字，任中一个即返回原文。第一组找可能适用的案子，第二组找相似而不能沿用的情形，第三组刻意找信息不足或歧义。不要把医家事后判断、药名或疗效当作检索线索。所有主治均含咳或嗽，不要搜咳、嗽、咳嗽三个通用词；找不到原话时允许改为更短的线索。只回JSON。
{"待反驳":"旧说哪里可能过宽","适用":["短语","短语"],"相反":["短语","短语"],"未明":["短语","短语"]}"""
CHOOSE = """你要为一次主治复原练习选3条最能检验旧说的医案。这时没有原方。只据字面自主选择：一条可能支持，一条尽可能接近却动摇旧说，一条主治信息不足。若找不到，仍可选最可能揭示局限的条目，并说明为什么不确定。不能把没写的症状当成没有。每条只选一个不同案号，用原文连续短语逐字证明选择有据，不拼接、不要改字。只回JSON。
{"适用":["案号","引文","理由"],"相反":["案号","引文","理由"],"未明":["案号","引文","理由"]}"""
REVISE = """这是历史方书文献复原，不作诊疗，不要写用法用量。你读过有医家案语的两例，后来自主挑选了三个只有主治和原方药名的新例，已独立交卷，现在核对记录。新例的药名是数据库按字词切出的标签，可能存在嵌套，不能据此确定医家的辨证立法、药味用意或疗效。
回到原来的问题。旧说有没有把初诊时看不到的东西当成依据、把未载当成明示、或把特例普遍化？新材料真的能反驳哪一句？不得把自拟的反例身份当作已证实的结论。可以保留旧说，也可收窄、纠错或撤回。旧句须逐字来自旧札的‘问题’‘分歧’或‘失效条件’之一。只改你自己能举证的一点，避免罗列多套处方。讲清怎样辨证立法、配伍主次，怎样在新案中判断并存疑。各案引文须逐字来自主治。各举一案的配伍角色，仅从所选案真实记录中各举两味。药名只能写在配伍药名格，其他字段不点药名，不计频次，不谈排序。每字段一句话。仅回JSON。保留或撤回可以只给动作、旧句及理由。
{"动作":"收窄或纠错或保留或撤回，四选一","旧句":"一条连续短语","理由":"新旧证据怎样改变或限制原来的推理","主题":"下次要问的关键问题","正例":{"案号":"实际案号","引文":"主治连续片段","辨证":"可支持与不能确定之处","立法":"为何定此主法","组方":"如何体现","配伍":[["原名","角色"],["原名","角色"]]},"对照":{"案号":"另一案号","引文":"主治连续片段","辨证":"关键分歧","立法":"为什么换法或待辨","组方":"分工","配伍":[["原名","角色"],["原名","角色"]]},"未知":{"案号":"剩余案号","引文":"主治连续片段","还缺什么":"不能推理之处及缺失的线索"},"新边界":"何时改法，何时不能借鉴或必须待辨"}"""
KINDS = ("适用", "相反", "未明")


def check_query(d):
    if not consult.words(d.get("待反驳")):
        raise ValueError("需说明要质疑哪一点")
    for k in KINDS:
        terms = d.get(k)
        if (not isinstance(terms, list) or not terms
                or any(not consult.words(t) or not re.fullmatch("[一-鿿]+", t) for t in terms)):
            raise ValueError("请提供三组非空的连续汉字短语")


def test_search(d, pool):
    check_query(d)
    missing = [kind for kind in KINDS if not any(
        t in r.text for r in pool for t in d[kind] if t not in ("咳", "嗽", "咳嗽"))]
    if missing:
        raise ValueError(f"这几组一个特异匹配也没有 {missing}，请把长线索拆短，例如原短语中的一两个字")


def examples(pool, query, key, excluded):
    cases.isolate(pool, [])
    choices = {}
    for kind in KINDS:
        matches = [r for r in pool if r.cid not in excluded and any(t in r.text for t in query[kind])]
        for row in sorted(matches, key=lambda r, k=kind: digest(["folio-train", key, k, r.cid]))[:12]:
            choices[row.cid] = row.text
    return choices


def check_selection(d, choices):
    used = set()
    for tag in KINDS:
        ans = d.get(tag)
        if (not isinstance(ans, list) or len(ans) != 3 or not all(consult.words(v) for v in ans)
                or ans[0] not in choices or ans[1] not in choices[ans[0]] or ans[0] in used):
            raise ValueError(f"{tag}请核对案号、连续引文和理由，不能重复选择")
        used.add(ans[0])


def plan_cases(llm, active, pool):
    chosen = []
    topics = {}
    for k, old in active.items():
        seen = {r.cid for r in chosen}
        topic, qlog = inquiry.propose(llm, SEARCH, {"旧札": old}, "folio_search", lambda d: test_search(d, pool))
        if not topic and qlog[-1]["proposal"]:
            # A missing group is a result in its own right. The reader can use the remaining matches.
            topic = qlog[-1]["proposal"]
            check_query(topic)
        if not topic:
            raise ValueError("could not construct a search")
        options = examples(pool, topic, k, seen)
        if len(options) < 3:
            raise ValueError("not enough distinct matches")
        decision, dlog = inquiry.propose(llm, CHOOSE, {"旧札": old, "质疑": topic, "训练主治": options},
                                        "folio_select", lambda d, opts=options: check_selection(d, opts))
        if not decision:
            raise ValueError("unable to ground chosen records")
        for tag in KINDS:
            cid = decision[tag][0]
            chosen.append(cases.Observation(cid, "train", options[cid]))
        topics[k] = {"search": topic, "selection": decision, "attempts": [qlog, dlog], "pool": digest(options)}
    cases.isolate(chosen, [])
    return chosen, topics


def reveal(source, folder, rows, sealed):
    cases.isolate(rows, [])
    saved = read_json(folder / "sealed.json")
    if digest(saved) != sealed or saved["plan"] != [r.to_dict() for r in rows]:
        raise ValueError("uncommitted forecasts")
    files = source / "upstream/SDPR/data/Herb"
    audit = read_json(source / "exp/inputs/audit.json")
    for f in ("train_id.txt", "herb_mapping.txt", "sym_mapping.txt"):
        if reading.sha(files / f) != audit["sha256"][f]:
            raise ValueError("unmatched training files")

    def labels(key):
        records = (files / (key+"_mapping.txt")).read_text(encoding="utf8").splitlines()
        return {int(i): term for term, i in (s.split() for s in records)}

    names, symptoms = labels("herb"), labels("sym")
    observation = read_json(source / "exp/inputs/train.json")
    selected = {r.cid: r for r in rows}
    result = {}
    with (files / "train_id.txt").open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            cid = "train_"+str(i)
            if cid not in selected:
                continue
            visible, hidden = line.strip().split("\t")
            if observation[cid] != {"text": selected[cid].text,
                                    "cues": [symptoms[int(v)] for v in visible.split()]}:
                raise ValueError("mismatched source")
            result[cid] = {"主治": selected[cid].text, "原方": [names[int(v)] for v in hidden.split()]}
    if set(result) != set(selected):
        raise ValueError("missing training rows")
    return result, saved["predictions"]["practice"]


def validate(update, original, facts):
    if (update.get("动作") not in ("保留", "撤回", "收窄", "纠错") or not consult.words(update.get("理由"))
            or not consult.words(update.get("旧句")) or len(update["旧句"]) < 4
            or not any(update["旧句"] in original[k] for k in ("问题", "分歧", "失效条件"))):
        raise ValueError("核对动作与理由，旧句必须逐字摘自指定的一个字段")
    if update["动作"] in ("保留", "撤回"):
        return
    if not consult.words(update.get("主题")) or not consult.words(update.get("新边界")):
        raise ValueError("补齐主题、新边界")
    used = set()
    for name in ("正例", "对照", "未知"):
        c = update.get(name)
        if (not isinstance(c, dict) or not consult.words(c.get("案号")) or c["案号"] not in facts
                or not consult.words(c.get("引文")) or c["引文"] not in facts[c["案号"]]["主治"]):
            raise ValueError(f"{name}核对主治逐字连续引文与案号")
        used.add(c["案号"])
        if name == "未知":
            if not consult.words(c.get("还缺什么")):
                raise ValueError("需说明证据不足之处")
            continue
        if not all(consult.words(c.get(k)) for k in ("辨证", "立法", "组方")):
            raise ValueError("需要辨证、立法、组方")
        parts = c.get("配伍")
        if (not isinstance(parts, list) or len(parts) != 2 or not all(isinstance(v, list) and len(v) == 2
                and all(consult.words(t) for t in v) and v[0] in facts[c["案号"]]["原方"] for v in parts)
                or parts[0][0] == parts[1][0]):
            raise ValueError(f"{name}配伍必须是此例的两味不同原名并各写理由")
    if len(used) != 3:
        raise ValueError("三案不可重复")


def study(llm, root, book, source):
    seq, history, state = lessons.study(root, book)
    active = seq[-1]
    pool = reading.projection(source, "train")
    cases.isolate([v for batch in casebook.curriculum(casebook.chapter(book)) for v in batch], pool)
    plan = {"basis": digest(state), "prior": digest(active), "history": digest(history),
            "pool": digest([r.to_dict() for r in pool]), "code": reading.bundle([Path(__file__)])}
    folder = root / "field_study"
    with directory_lock(folder):
        cases.freeze(folder / "plan.json", plan)
        rows, topics = plan_cases(llm, active, pool)
        cases.freeze(folder / "inquiries.json", topics)
        predictions = llm.map(lambda row: reading.forecast(llm, row, list(active.values())), rows)
        stamp = cases.seal(folder, rows, {"plan": plan, "topics": topics}, {"practice": predictions})
        facts, answers = reveal(source, folder, rows, stamp)
        forecasts = {r.cid: a["answer"] if a["ok"] else {} for r, a in zip(rows, answers, strict=True)}
        next_book, decisions = {}, {}
        for k, note in active.items():
            selection = topics[k]["selection"]
            ids = [selection[t][0] for t in KINDS]
            references = {j: facts[j] for j in ids}
            data = {"旧札": note, "原来选案理由待验证": selection,
                    "存档初判": {j: forecasts[j] for j in ids}, "所见记录": references}
            updated, attempts = inquiry.propose(llm, REVISE, data, "folio_apply",
                                                 lambda v, n=note, a=references: validate(v, n, a))
            decision = updated["动作"] if updated else "无效"
            decisions[k] = {"action": decision, "attempts": attempts, "update": updated}
            if decision in ("收窄", "纠错"):
                next_book[k] = {"编号": k, **{field: updated[field] for field in ("主题", "正例", "对照", "未知", "新边界")}}
            elif decision != "撤回":
                next_book[k] = note
            print(k, ids, decision, [a["errors"] for a in attempts], flush=True)
        report = {"plan": plan, "inquiries": digest(topics), "sealed": stamp, "references": digest(facts),
                  "decisions": decisions, "book": next_book}
        cases.freeze(folder / "report.json", report)
        return report
