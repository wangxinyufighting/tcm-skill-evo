"""Let the agent write, challenge and revise an evidence-indexed note on TCM practice."""
from __future__ import annotations

from copy import deepcopy

from .consult import ask, explanation, face, herbs, words

REFLECT = """你是古方文献研究者，正在从自己的练习中积累可传授的辨证论治经验。你先前已据主治独立辨证立法、组方遣药，现在才看见方书实际记录。主治和药味是观察，证候、病机和配伍用意是你的假说，不能冒称原案已有医家结论。只做文献复原，不给剂量、服法或临床指示。
请找跨病例的辨证共性，尤其关注自己误判、遗漏或把相似证混淆的地方。对照已有札记，先检查新例是否迫使你缩小适用范围、分清兼证、改变治法或撤回旧说，再考虑新建。避免重复。你自主决定学什么以及保留、修订或撤回什么，不必凑数。每次最多两条。不能写数值排序策略，不能把原方抄成答案。
每条札记围绕一个鉴别问题展开。找3到6个不同案号支持同一个推断，至少一条证据或对照来自本轮。逐字引用各自主治中能支持论点的连续短句。另找一个症状相似但有关键区别、不能照搬该配伍的对照案。辨证线索、证候、病机、鉴别边界、治法、尚待核实这六段给后人先辨证使用，严禁出现药名和方名。病机需把症状逐项联系起来，鉴别边界说清对照案的另一种解释和何时不适用。不可补造未载舌脉，也不把没写当阴性。
组方思路要把治法落实为方中分工。配伍仅写你自己发现的两味代表药及各自作用和配合理由，至少两条支持案的原方同时含这两味，对照案不能同时含有两味。用原方规范名。不是所有案都需使用这对药。加减举一例，选至少一条支持案中有别于两味代表药的实际用药，标记为待验证的随证解释。不得把仅仅同见当成必要关系。修改必须列出旧札记编号和新证据，完整重写该条。证据不足可返回空数组。
只输出JSON。案号取自提供的记录，引文为2至24字原文。操作为新建、修订或撤回。新建目标填空串。撤回只填操作、目标、复盘和本轮对照。其余严格使用如下格式，每个文字字段一两句话。
{"变更":[{"操作":"新建","目标":"","复盘":"先前具体判断、哪条证据促使改变","辨证线索":"关键兼症组合","证候":"暂拟证","病机":"由症及机","鉴别边界":"与对照案的分歧及停用条件","治法":"以何为主，兼顾什么","组方思路":"如何落实治法及配合关系","配伍":[["药名","方中任务与理由"],["药名","方中任务与理由"]],"加减取舍":{"案号":"A01","引文":"连续原文","药名":"另一药名","解释":"随何证变化，尚属推断"},"支持":[["A01","原文"],["A02","原文"],["A03","原文"]],"对照":["A04","原文"],"尚待核实":"哪些现象会动摇推断"}]}"""
FIELDS = ("复盘", "辨证线索", "证候", "病机", "鉴别边界", "治法", "组方思路", "尚待核实")


def cite(pair, archive):
    if (not isinstance(pair, list) or len(pair) != 2 or not all(words(x) for x in pair)
            or pair[0] not in archive or len(pair[1].strip()) < 2
            or pair[1] not in archive[pair[0]]["主治"]):
        raise ValueError("请核对案号，引文须为该案主治中连续的至少两字原文")
    return pair[0]


def validate(note, archive, recent, current):
    if not isinstance(note, dict) or note.get("操作") not in ("新建", "修订", "撤回"):
        raise ValueError("无效操作")
    op, sid = note["操作"], note.get("目标")
    if (op == "新建" and sid != "") or (op != "新建" and (not words(sid) or sid not in current)):
        raise ValueError("目标编号不存在或新建未留空")
    contrast = cite(note.get("对照"), archive)
    if op == "撤回":
        if contrast not in recent or not words(note.get("复盘")):
            raise ValueError("撤回需要本轮反例及复盘")
        return
    if not all(words(note.get(k)) for k in FIELDS):
        raise ValueError("缺少文字论证")
    refs = note.get("支持")
    pair = note.get("配伍")
    if not isinstance(refs, list) or not 3 <= len(refs) <= 6:
        raise ValueError("需要3至6条支持")
    names = [cite(v, archive) for v in refs]
    if len(set(names)) != len(names) or contrast in names or not recent.intersection([*names, contrast]):
        raise ValueError("支持与对照需独立且涉及新案")
    if (not isinstance(pair, list) or len(pair) != 2
            or any(not isinstance(p, list) or len(p) != 2 or not all(words(v) for v in p) for p in pair)):
        raise ValueError("需要两味及分工")
    core = {p[0] for p in pair}
    if len(core) != 2 or sum(core.issubset(archive[n]["原方"]) for n in names) < 2:
        raise ValueError("两味需在至少两条支持案中共同出现")
    if core.issubset(archive[contrast]["原方"]):
        raise ValueError("对照同时有两味，另找反例或撤销假设")
    mod = note.get("加减取舍")
    if not isinstance(mod, dict) or not words(mod.get("药名")) or not words(mod.get("解释")):
        raise ValueError("缺少加减案")
    index = cite([mod.get("案号"), mod.get("引文")], archive)
    if index not in names or mod["药名"] in core or mod["药名"] not in archive[index]["原方"]:
        raise ValueError("加减药应在支持案原方中，且有别于配伍")
    if any(h in note[k] for k in FIELDS[1:6]+("尚待核实",) for h in (*core, mod["药名"])):
        raise ValueError("辨证段含配伍或加减药名")
    if op == "修订" and all(note[k] == current[sid][k] for k in FIELDS[1:]):
        raise ValueError("未修订解释")


def apply(notes, library, archive, recent, step):
    book = deepcopy(library)
    changes, errors, changed = [], [], set()
    for i, entry in enumerate(notes):
        try:
            validate(entry, archive, recent, book["active"])
            op = entry["操作"]
            key = entry["目标"] if op != "新建" else f"K{book['counter']+1:02d}"
            if key in changed:
                raise ValueError("同轮重复修改")
            old = book["active"].get(key)
            if op != "撤回" and any({x[0] for x in prev["配伍"]} == {x[0] for x in entry["配伍"]}
                                  and prev["证候"] == entry["证候"] and sid != key
                                  for sid, prev in book["active"].items()):
                raise ValueError("同证同配伍已有札记，请修订")
            version = 1 if not old else old["版本"]+1
            event = {**entry, "编号": key, "版本": version, "轮": step}
            if op == "新建":
                book["counter"] += 1
            if op == "撤回":
                del book["active"][key]
            else:
                book["active"][key] = event
            changes.append(event)
            changed.add(key)
        except ValueError as exc:
            errors.append([i, str(exc)])
    return book, changes, errors


def review(llm, memory, library, previous, step):
    archive = {f"A{i+1:02d}": {"主治": p["case"]["text"], "原方": p["herbs"]} for i, p in enumerate(memory)}
    recent = list(archive)[-len(previous):]
    for key, pred in zip(recent, previous, strict=True):
        d = pred["辨证立法"]
        archive[key]["我的预判"] = {k: d.get(k) for k in ("证候", "治法", "采用")}
        archive[key]["我的预判"]["药味"] = herbs(pred)
    body = {"病例": archive, "本轮": recent,
            "在用札记": [{**face(a), **explanation(a), "支持": a["支持"], "对照": a["对照"]}
                       for a in library["active"].values()]}
    attempts = []
    for i in range(2):
        proposal = ask(llm, REFLECT, body, "reflect")
        entries = proposal.get("变更")
        if not isinstance(entries, list) or len(entries) > 2:
            book, changes, errors = library, [], [[-1, "需要变更数组，至多两条"]]
        else:
            book, changes, errors = apply(entries, library, archive, set(recent), step)
        attempts.append({"proposal": proposal, "errors": errors})
        if not errors or i == 1:
            break
        body["上次变更"] = proposal
        body["待核正"] = errors
        body["提示"] = "按记录核正。保留合格条目并重新提交完整变更。"
    return book, changes, attempts
