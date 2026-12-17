"""Read a pair of source passages closely, then see whether the distinction survives new cases."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..io import digest, directory_lock, read_json, save_json
from . import cases, consult, inquiry, notebook, stream

STUDY = """你在复原方书记载，不能给现实诊疗建议、用量或用法。请以一个先前提出的鉴别问题为中心，对读两条容易混淆的主治，从证候、病机推到立法，再看方中分工和药味取舍。只根据给出的训练记录自主判断，不以命中、频率、排序为目标。原文及原方是观察，医理是可撤回的解释，不能把不同方的用药差异当作同一医家有意加减。原判以存档为准，不要编造原判。
先纠正旧说。分段提示仅提醒可能存在并列主治、另一种可能或或然症状。不可把不同分段拼成同一个人的症状。没写不等于没有。不能补造舌脉。若要求分读，逐条说明对应案号中哪些线索不能合并。对读的主例和参照都各引一个片段内的连续原文，准确对应你所说的证。主例与参照可从旧支持案或旧对照案自由选择。“对读”不要求两案同证。主例要有至少两味能解释配伍，参照至少一味，均须来自各自原方。加减取舍只举一味确实见于主例、未见于参照的药，真实不同只是提出问题的起点。若不能区分，明说并搁置。
第一次重读可改写或搁置。看到新案后，先判断与旧问题是否有关，若无关就保留。发现反例要说清是哪条主张在什么新证据下站不住，能修正就改写，不能修正则搁置。第一次改写须选两条旧案。有新案时改写必须选一条旧案和一条新案。辨证线索、证候、病机、鉴别边界、治法、尚待核实都不得写药名。尚待核实要指明哪种新证据会动摇本条。
只返回JSON。无须改写时可仅返回{"动作":"保留","缘由":"为什么新案不支持改写"}或{"动作":"搁置","缘由":"不能立论的具体理由"}。改写时各字段短而具体。分读为案号到说明的对象，无须分读则填空对象。
{"动作":"改写","缘由":"撤回旧说的哪一部分，所据何在","问题":"这次要分清什么","分读":{"A01":"哪两处不可作同一表现"},"主例":["A01","连续引文"],"参照":["A02","连续引文"],"辨证线索":"主例哪些信息须同时满足","证候":"一个暂拟证","病机":"根据何在，如何推得","鉴别边界":"参照的另一解释，何时不可沿用","治法":"由病机到治法主次","尚待核实":"出现什么情形应收回","组方思路":"两案各自的配伍关系，区分主次","配伍":[["A01","药名","配伍角色"],["A01","另一味","配伍角色"],["A02","药名","配伍角色"]],"加减取舍":{"见于":"A01","未见于":"A02","药名":"药名","引文":"主例所用同一引文","解释":"处方差异与哪条线索可能有关","保留意见":"至少一种别的解释"}}"""

PARTS = re.compile(r"[；;。]|[，,](?=或(?!时))")
REASON = ("辨证线索", "证候", "病机", "鉴别边界", "治法", "尚待核实")
FIELDS = ("问题", "缘由", "分读", "主例", "参照", *REASON, "组方思路", "配伍", "加减取舍")


def passages(text):
    return [s.strip() for s in PARTS.split(text) if s.strip()]


def check(d, archive, old, recent, ambiguous, *, allow_reflection=False):
    action = d.get("动作")
    if not consult.words(d.get("缘由")):
        raise ValueError("说明缘由")
    if action == "搁置" or (recent and action == "保留"):
        return
    if action != "改写" or not all(consult.words(d.get(k)) for k in ("问题", *REASON)):
        raise ValueError("请按要求填写动作与医理字段")
    if (not isinstance(d.get("分读"), dict) or set(d["分读"]) != set(ambiguous)
            or not all(consult.words(v) for v in d["分读"].values())):
        raise ValueError(f"分读请逐条且仅说明这些案号 {ambiguous}")
    pair = []
    for field in ("主例", "参照"):
        try:
            key = notebook.cite(d.get(field), archive)
        except ValueError as exc:
            raise ValueError(f"{field}需核对案号、空格与逐字原文。主例和参照请各引一个分段提示内的短语，不要跨段。") from exc
        # The verbatim match above also covers any punctuation. A final stop cannot join clauses.
        quote = d[field][1].strip().rstrip("。；;").strip()
        if len(quote) < 2 or not any(quote in segment for segment in passages(archive[key]["主治"])):
            raise ValueError(f"{field}引文太短或跨分段，主例和参照请各引一个分段提示内的连续短语")
        pair.append(key)
    if pair[0] == pair[1] or not set(old).intersection(pair) or (recent and not set(recent).intersection(pair)):
        raise ValueError("选两个不同案号，有新案时对读一旧一新")
    selected = {k: archive[k] for k in pair}
    inquiry.check_design(d, selected, pair)
    diff = d["加减取舍"]
    if ([diff["见于"], diff["未见于"]] != pair or diff["引文"] != d["主例"][1]
            or sum(p[0] == pair[0] for p in d["配伍"]) < 2):
        raise ValueError("请用主例中两味配伍，比较主例有而参照无的一味，引文须同主例")
    known = {h for v in archive.values() for h in v["原方"] if len(h) > 1}
    if any(h in d[k] for k in REASON if not (allow_reflection and k == "尚待核实") for h in known):
        raise ValueError("辨证面不能透露药名")


# A reflection can discuss an observed ingredient. It must not be shown when interpreting symptoms.
RESTATE = """这是方书复盘。请将指定的辨证字段改写成只依主治言之有据的短句，供下一案尚未看到方药时使用。保留存疑和反例，不得提药名、方名、方中有无某物，不补造症状。只在给出的两段引文内推断，不合并并列主治，不能据缺载断言没有。只输出一个JSON对象，键严格为要求改写的字段名，值为一两句简明中文。"""


def restate(llm, proposed, known, validate):
    fields = [k for k in REASON if k != "尚待核实" and any(h in proposed[k] for h in known)]
    if not fields:
        return proposed, []
    body = {"主例": proposed["主例"], "参照": proposed["参照"], "要求改写": fields,
            "原来的推断": {k: proposed[k] for k in fields}}

    def verify(rewritten):
        if set(rewritten) != set(fields) or any(not consult.words(t) for t in rewritten.values()):
            raise ValueError("仅改写指定字段")
        if any(h in t for t in rewritten.values() for h in known):
            raise ValueError("只能依据引文，不得用药味反推")
        validate({**proposed, **rewritten}, allow_reflection=True)

    repaired, attempts = inquiry.propose(llm, RESTATE, body, "reread_diagnosis", verify)
    return ({**proposed, **repaired} if repaired else {}), attempts


def readings(card):
    if "主例" in card:
        return [card["主例"][0], card["参照"][0]]
    return [p[0] for p in card["支持"]]+[card["对照"][0]]


def revise(llm, active, history, predictions):
    archive = {f"A{i:02d}": {"主治": r["case"]["text"], "原方": r["herbs"]}
               for i, r in enumerate(history, 1)}
    recent = list(archive)[len(archive)-len(predictions):]
    judgments = {k: {"辨证立法": p["辨证立法"], "拟用": consult.herbs(p), "有效": p["ok"]}
                 for k, p in zip(recent, predictions, strict=True)}
    updated, events = {}, {}
    for sid, card in active.items():
        old = readings(card)
        sources = {k: {**archive[k], "分段提示": passages(archive[k]["主治"])} for k in [*old, *recent]}
        ambiguous = [k for k in old if len(sources[k]["分段提示"]) > 1]
        prior = {**consult.diagnostic_face(card), **consult.explanation(card), "问题": card["问题"]}
        body = {"前说": prior, "旧案号": old, "要求分读的案号": ambiguous, "旧案和新案": sources,
                "新案号": recent, "本轮存档原判": judgments}
        def validate(v, s=sources, o=old, a=ambiguous, *, allow_reflection=False):
            check(v, s, o, recent, a, allow_reflection=allow_reflection)

        note, log = inquiry.propose(llm, STUDY, body, "close_reading", validate)
        rewrites = []
        if not note and log[-1]["errors"] == ["辨证面不能透露药名"]:
            # Only the last check failed. Keep the evidence, ask the agent to repair just the affected text.
            known = {h for v in archive.values() for h in v["原方"] if len(h) > 1}
            note, rewrites = restate(llm, log[-1]["proposal"], known, validate)
            if note:
                validate(note, allow_reflection=True)
        events[sid] = {"prior": digest(card), "attempts": log, "rewrites": rewrites}
        if not note or note["动作"] == "保留":
            if recent:
                updated[sid] = dict(card)
            continue
        if note["动作"] == "改写":
            updated[sid] = {**{k: note[k] for k in FIELDS}, "编号": sid, "版本": card["版本"]+1}
    consult.separate({"active": updated}, history)
    return updated, events


def continuation(path=cases.FILE):
    batches, dev = cases.cohort(path)
    seen = {r.key for batch in [*batches, dev] for r in batch}
    pool = []
    with path.open(encoding="utf8") as handle:
        for line in handle:
            r = cases.project(json.loads(line))
            if (r.split == "train" and r.key not in seen and 10 <= len(r.text) <= 65
                    and any(c in r.text for c in "咳嗽喘") and any(c in r.text for c in "痰涎")):
                pool.append(r)
    chosen = {}
    for r in sorted(pool, key=lambda v: digest(["case-study-17", v.cid])):
        chosen.setdefault(r.key, r)
    width = cases.WIDTH
    rows = list(chosen.values())[:2*width]
    if len(rows) < 2*width:
        raise ValueError("not enough new training examples")
    return [rows[:width], rows[width:]]


def follow(llm, root, folder, *, path=cases.FILE):
    batches, _ = cases.cohort(path)
    current, past, state = stream.learn(batches, None, root / "lessons", path=path)
    return run(llm, folder, current["active"], past, continuation(path), digest(state), path=path)


def run(llm, folder, active, past, batches, prior, *, path=cases.FILE):
    history = list(past)
    rows_to_learn = [r for batch in batches for r in batch]
    cases.isolate([cases.Observation.from_dict(p["case"]) for p in history]+rows_to_learn, [])
    sig = {"source": digest(Path(__file__).read_text(encoding="utf8")), "base": prior,
           "code": stream.version(), "plan": digest([[r.to_dict() for r in b] for b in batches]),
           "previous": digest([active, past])}
    with directory_lock(folder):
        status = folder / "state.json"
        state = read_json(status) if status.exists() else {"signature": sig, "steps": []}
        if state["signature"] != sig or len(state["steps"]) > len(batches)+1:
            raise ValueError("different reading exercise")
        for i, rows in enumerate([[], *batches]):
            target = folder / str(i)
            committed = i < len(state["steps"])
            predictions = []
            if rows:
                if committed:
                    seal = state["steps"][i]["seal"]
                else:
                    cards = list(active.values())
                    out = llm.map(lambda r, c=cards: consult.consult(llm, r, c), rows)
                    seal = cases.seal(target, rows, active, {"study": out})
                if read_json(target / "sealed.json")["policy"] != digest(active):
                    raise ValueError("unmatched notebook")
                y, outputs = cases.reveal(target, rows, seal, path)
                cases.append_history(history, rows, y)
                predictions = outputs["study"]
            else:
                seal = digest(active)
            if committed:
                review = read_json(target / "review.json")
            else:
                book, events = revise(llm, active, history, predictions)
                review = {"active": book, "events": events}
                cases.freeze(target / "review.json", review)
            step = {"seal": seal, "review": digest(review), "history": digest(history)}
            if committed:
                if step != state["steps"][i]:
                    raise ValueError("changed exercises")
            else:
                state["steps"].append(step)
                save_json(status, state)
            active = review["active"]
            print(i, len(history), {k: c["版本"] for k, c in active.items()},
                  {k: [a["errors"] for a in v["attempts"]] for k, v in review["events"].items()}, flush=True)
    return active, history, state
