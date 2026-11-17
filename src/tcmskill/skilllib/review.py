"""复盘写卡、程序校验（只有三项）、入库、战绩（指南 3.4、15.3、15.4）。"""
from __future__ import annotations

from . import prompts as PR
from .card import OPS, fields_from_json, quoted_terms
from .kg import render_candidates
from .reader import check_transport
from .scoring import competition_ranks

REVIEW_TASK = "skill_review"


def validate(fields: dict, source_cids, case, res, max_chars: int, new_card: bool) -> list[str]:
    """15.3 三项：引号词出自来源病例原文；组方药出自来源原方、说不清的与组方不相交、新卡覆盖本例原方；正文长度。"""
    errors = []
    texts = [res.text(res.cases[c]) for c in source_cids]
    for q in quoted_terms(fields["when"]):
        if not any(q in t for t in texts):
            errors.append(f"「何时想到它」引用的“{q}”不在来源病例原文中")
    gold = set().union(*[set(res.cases[c].herbs) for c in source_cids]) if source_cids else set()
    bad = [h for h in fields["core_herbs"] if h not in gold]
    if bad:
        errors.append(f"「组方」中的 {'、'.join(bad)} 不在来源病例的原方里")
    both = set(fields["core_herbs"]) & set(fields["unexplained"])
    if both:
        errors.append(f"{'、'.join(sorted(both))} 同时出现在「组方」和「说不清的」里")
    if new_card:
        miss = [h for h in case.herbs if h not in set(fields["core_herbs"]) | set(fields["unexplained"])]
        if miss:
            errors.append(f"新卡的「组方」与「说不清的」没有覆盖本例原方：缺 {'、'.join(miss)}")
    if len(fields["body"]) > max_chars:
        errors.append(f"正文 {len(fields['body'])} 字，超过上限 {max_chars} 字")
    return errors


def normalize_op(data: dict, lib) -> tuple[str, str | None, str]:
    """返回 (实际操作, 目标 id, 说明)。目标 id 不存在时并入 / 修订降级为新增。"""
    ent = data.get("入库") if isinstance(data.get("入库"), dict) else {}
    op = ent.get("操作") if ent.get("操作") in OPS else "新增"
    tgt = ent.get("目标技能")
    tgt = str(tgt).strip() if tgt not in (None, "", "null") else None
    note = ""
    if op in ("并入", "修订") and (tgt is None or tgt not in lib.cards):
        note = f"目标技能 {tgt} 不存在，{op}改按新增处理"
        op, tgt = "新增", None
    if op == "建立鉴别" and tgt is not None and tgt not in lib.cards:
        tgt = None
    return op, tgt, note


class Reviewer:
    def __init__(self, res, kg, o: dict):
        self.res, self.kg, self.o = res, kg, o

    def near_cards(self, lib, case, used_ids) -> list[str]:
        """库中与本例最相近的几张（揭晓之后，不再排除同描述来源），再并上本例各路用到的技能。"""
        n = int(self.o["review"]["near_cards"])
        top = [s for s, _ in lib.retrieve(self.res.text(case), [], n, set(), 0.0, 1.0)]
        return list(dict.fromkeys(top + [u for u in used_ids if u in lib.cards]))

    def messages(self, case, sols, retr, lib, near_ids, errors=None, previous=None):
        ro = self.o["review"]
        sol_text = PR.render_solutions(sols) if ro["see_rollouts"] else None
        kg_text = render_candidates(retr.get("kg")) if retr.get("kg") is not None else "（未使用图谱）"
        golds = PR.gold_rows(case.herbs, self.res, self.kg if self.o["kg"]["enabled"] else None, bool(ro["use_herb_info"]))
        near = "\n\n".join(lib.render(s, record=True) for s in near_ids)
        return PR.review(self.res.text(case), case.cid, golds, sol_text, kg_text, near, errors, previous)

    def run(self, llm, case, sols, retr, lib, used_ids) -> dict:
        """1 次调用（开思考）；校验不通过带着错误重试一次；仍不通过照存并打 needs_fix。"""
        near_ids = self.near_cards(lib, case, used_ids)
        meta = {"cid": case.cid, "text": self.res.text(case), "gold": list(case.herbs), "near": near_ids,
                "near_sources": {s: lib.cards[s].sources for s in near_ids}}
        attempts, errors, data, previous = [], None, None, None
        for attempt in range(2):
            msgs = self.messages(case, sols, retr, lib, near_ids, errors, previous)
            result = llm.chat_json(msgs, task=REVIEW_TASK, meta={**meta, "attempt": attempt})
            check_transport(result, REVIEW_TASK)
            data = result.data if result.ok and isinstance(result.data, dict) else None
            if data is None or not isinstance(data.get("技能卡"), dict):
                errors = ["输出不是含「技能卡」的合法 JSON"]
                attempts.append({"ok": False, "errors": errors})
                previous = result.text[:2000] if result.text else None
                continue
            op, tgt, note = normalize_op(data, lib)
            fields = fields_from_json(data["技能卡"], self.res.lexicon)
            sources = (lib.cards[tgt].sources if op in ("并入", "修订") else []) + [case.cid]
            errors = validate(fields, sources, case, self.res, int(self.o["card"]["max_chars"]), new_card=op in ("新增", "建立鉴别"))
            attempts.append({"ok": not errors, "errors": errors, "op": op, "target": tgt, "note": note})
            if not errors:
                break
            previous = data
        return {"data": data, "attempts": attempts, "near": near_ids}


def apply_review(lib, out: dict, case, step: int, res) -> dict:
    """应用入库操作。每个病例至多新增一张卡。"""
    data = out["data"]
    if data is None:
        return {"op": None, "card": None, "note": "复盘两次都没有给出合法的技能卡，本例不写卡"}
    last = out["attempts"][-1]
    op, tgt, note = normalize_op(data, lib)
    fields = fields_from_json(data["技能卡"], res.lexicon)
    flags = {"needs_fix": bool(last["errors"]), "fix_errors": list(last["errors"])}
    reason = str((data.get("入库") or {}).get("理由") or "")
    if op in ("并入", "修订"):
        lib.rewrite(tgt, {**fields, **flags}, step, add_sources=[case.cid], reason=f"{op}（{case.cid}）：{reason}")
        sid = tgt
    else:
        sid = lib.add(fields, [case.cid], step, **flags)
    linked = []
    for e in data.get("鉴别") or []:
        if not isinstance(e, dict):
            continue
        other = str(e.get("技能") or "").strip()
        if other in lib.cards and other != sid:
            rel = "并列" if e.get("关系") == "并列" else "鉴别"
            lib.link(sid, other, rel, str(e.get("区分办法") or ""))
            linked.append([other, rel])
    if op == "建立鉴别" and tgt and tgt not in [x[0] for x in linked]:
        lib.link(sid, tgt, "并列" if fields["ambiguous"] else "鉴别", reason)
        linked.append([tgt, "鉴别"])
    return {"op": op, "card": sid, "target": tgt, "note": note, "links": linked, "needs_fix": flags["needs_fix"]}


def update_records(lib, case_cid: str, sols: list[dict], scores: list[dict]) -> list:
    """本例各技能路和部署路所用技能各记一条：(病例, 路的类型, f1, category_f1, 名次, 比自主路的差值)。"""
    f1s = [s["f1"] for s in scores]
    ranks = competition_ranks(f1s)
    self_f1 = next((sc["f1"] for so, sc in zip(sols, scores) if so["type"] == "自主"), None)
    entries = []
    for so, sc, rk in zip(sols, scores, ranks):
        delta = None if self_f1 is None else round(sc["f1"] - self_f1, 4)
        row = [case_cid, None, round(sc["f1"], 4), round(sc["category_f1"], 4), rk, delta]
        if so["type"] == "技能" and so.get("skill") in lib.cards:
            lib.add_record(so["skill"], [row[0], "技能路"] + row[2:])
            entries.append([so["skill"], "技能路"])
        elif so["type"] == "部署":
            for sid in dict.fromkeys(so.get("跟随技能") or []):
                if sid in lib.cards:
                    lib.add_record(sid, [row[0], "部署路"] + row[2:])
                    entries.append([sid, "部署路"])
    return entries
