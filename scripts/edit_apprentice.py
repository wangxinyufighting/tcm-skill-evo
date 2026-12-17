"""Let the same reader correct unsupported ingredient claims against the revealed training pair."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import cases, consult, inquiry, reread
from tcm_evo.io import digest, read_json

EDIT = """你在校勘自己刚从两段方书主治归纳的中医札记。须独立核对原话，纠正旧说中的事实错误和过度推断。写成能给下次阅读使用的短札记。仅研究文献，不给剂量、治病指令或现实建议。只许讨论所给两条主治。可能并列多种主治，特别注意“或”“以及”等字眼，不能确认为同一人。没写某症不等于没有。不得臆造病史或舌脉。不给疗效或医家用意下结论。
组成事实以给出的逐味出处为准。药名只能在配伍数组的第二格和加减取舍的药名格里出现，其他所有解释一律不写任何药名，不列药单。配伍需为每案各举两种不同的实际药味，说明各味在本案治法下的假设性分工。加减取舍只举一种主例实有、参照实无的差异，若已查出旧说的共同用药与原方冲突，优先用这味举证，纠误中称为“该味”。明确说撤回什么判断，保留什么问题。没有把握时请只返回{"暂缓":"原因"}。
仅返回JSON，每项一句，简短具体。不得改变主例与参照的方向，案号按实际填写。
{"问题":"一个值得辨析的问题","纠误":"以前哪条说法须撤回，为什么","辨证线索":"主例关键兼症","证候":"暂拟证候或未定","病机":"引文如何支持病机","鉴别边界":"哪点易混、何时不能套用","治法":"两案各自立法与主次","尚待核实":"下一案什么证据会使此条失效","组方思路":"各自的方义及如何落实治法","配伍":[["A01","药名","作用与配合"],["A01","另一味","作用与配合"],["A02","药名","作用与配合"],["A02","另一味","作用与配合"]],"加减取舍":{"药名":"药名","解释":"为何有这项差异的猜想","保留意见":"其他解释或不能推断的内容"}}"""
TEXT = ("问题", "纠误", *reread.REASON, "组方思路")


def sources(note, archive):
    a, b = reread.readings(note)
    union = sorted(set(archive[a]["原方"]+archive[b]["原方"]))
    by_name = {h: [key for key in (a, b) if h in archive[key]["原方"]] for h in union}
    # This is deliberately a narrow check for a literal assertion, not a semantic verifier.
    conflicts = {h: keys for h, keys in by_name.items() if len(keys) == 1
                 and any(prefix+h in note["组方思路"] for prefix in ("两案均有", "两方均有", "两案均用"))}
    return by_name, conflicts


def build(d, old, archive, conflicts):
    if consult.words(d.get("暂缓")):
        return None
    if not all(consult.words(d.get(k)) for k in TEXT) or not isinstance(d.get("加减取舍"), dict):
        raise ValueError("请补齐校勘字段")
    a, b = reread.readings(old)
    subset = {k: archive[k] for k in (a, b)}
    result = {k: d[k] for k in TEXT}
    mod = d["加减取舍"]
    result["加减取舍"] = {k: mod.get(k) for k in ("药名", "解释", "保留意见")}
    result["加减取舍"].update({"见于": a, "未见于": b, "引文": old["主例"][1]})
    result["配伍"] = d.get("配伍")
    inquiry.check_design(result, subset, [a, b])
    if any(sum(v[0] == k for v in result["配伍"]) != 2 for k in (a, b)):
        raise ValueError("每案各举两味药")
    # An erratum may quote the false sentence. Never pass it as a prescribing instruction.
    result["出处勘误"] = conflicts
    prose = [d[k] for k in TEXT if k != "纠误"]+[v[2] for v in result["配伍"]]+[mod["解释"], mod["保留意见"]]
    known = {h for v in archive.values() for h in v["原方"] if len(h) > 1}
    offending = [t for t in prose if any(h in t for h in known)]
    if offending:
        raise ValueError(f"以下句子必须去掉全部药名，连配伍解释也不可写与某药同用，只说治法和角色 {offending}")
    result.update({k: old[k] for k in ("编号", "主例", "参照")})
    result["版本"] = old["版本"]+1
    return result


def edit(llm, base, work, reports):
    _, history, state = reread.follow(None, base, work)
    trace = read_json(reports / "study.json")
    if trace["run"] != digest(state) or len(state["steps"]) != 3:
        raise ValueError("unexpected reading exercise")
    archive = {f"A{i:02d}": {"主治": p["case"]["text"], "原方": p["herbs"]}
               for i, p in enumerate(history, 1)}
    old = read_json(work / "2/review.json")["active"]
    active, audit = {}, {}
    for key, card in old.items():
        facts, conflicts = sources(card, archive)
        body = {"原札": card, "逐味出处": facts, "旧说冲突，列实际出处": conflicts,
                "两案主治": {k: archive[k]["主治"] for k in reread.readings(card)}}
        d, logs = inquiry.propose(llm, EDIT, body, "edit_proof",
                                  lambda v, c=card, f=conflicts: build(v, c, archive, f))
        cases.freeze(work / "proof" / (key+".json"), logs)
        audit[key] = {"prior": digest(card), "conflicts": conflicts, "errors": [t["errors"] for t in logs],
                      "answer": digest(logs)}
        if d and (revised := build(d, card, archive, conflicts)):
            active[key] = revised
    consult.separate({"active": active}, history)
    result = {"study": digest(trace), "code": digest(Path(__file__).read_text(encoding="utf8")),
              "audit": audit, "active": active}
    cases.freeze(reports / "edition.json", result)
    print(list(active), {k: v["errors"] for k, v in audit.items()}, digest(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    cache = args.work / "editor.sqlite"
    if args.replay:
        from replay_apprentice import Replay

        client = Replay(cache)
    else:
        client = consult.client(cache)
    with closing(client):
        edit(client, args.out, args.work, args.reports)
