"""复盘写卡、程序校验（只有三项，只针对学到的卡）、入库、战绩（第 3 版 4.4、16.1、16.3、16.4）。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import prompts as PR
from .card import OPS, fields_from_json, quoted_terms
from .kg import render_candidates
from .reader import check_transport
from .scoring import competition_ranks

REVIEW_TASK = "skill_review"


def validate(fields: dict, source_cids, case, res, max_chars: int, new_card: bool) -> list[str]:
    """16.3 三项：引号词出自某个来源病例原文；组方与变化的药出自来源原方、说不清的与组方不相交、新卡覆盖本例原方；正文长度。"""
    errors = []
    texts = [res.text(res.cases[c]) for c in source_cids]
    for q in quoted_terms(fields["when"]):
        if not any(q in t for t in texts):
            errors.append(f"「何时想到它」引用的“{q}”不在来源病例原文中")
    gold = set().union(*[set(res.cases[c].herbs) for c in source_cids]) if source_cids else set()
    variant = fields.get("variant_herbs", [])
    bad = [h for h in fields["core_herbs"] if h not in gold]
    if bad:
        errors.append(f"「组方」中的 {'、'.join(bad)} 不在来源病例的原方里")
    badv = [h for h in variant if h not in gold]
    if badv:
        errors.append(f"「变化」中的 {'、'.join(badv)} 不在来源病例的原方里")
    both = set(fields["core_herbs"]) & set(fields["unexplained"])
    if both:
        errors.append(f"{'、'.join(sorted(both))} 同时出现在「组方」和「说不清的」里")
    if new_card:
        cover = set(fields["core_herbs"]) | set(variant) | set(fields["unexplained"])
        miss = [h for h in case.herbs if h not in cover]
        if miss:
            errors.append(f"新卡的「组方」「变化」与「说不清的」没有覆盖本例原方：缺 {'、'.join(miss)}")
    if len(fields["body"]) > max_chars:
        errors.append(f"正文 {len(fields['body'])} 字，超过上限 {max_chars} 字")
    return errors


def normalize_op(data: dict, lib) -> tuple[str, str | None, str]:
    """返回 (实际操作, 目标 id, 说明)。目标不存在或是种子卡时，并入 / 修订降级为新增。"""
    ent = data.get("入库") if isinstance(data.get("入库"), dict) else {}
    op = ent.get("操作") if ent.get("操作") in OPS else "新增"
    tgt = ent.get("目标技能")
    tgt = str(tgt).strip().upper() if tgt not in (None, "", "null") else None
    bad = tgt is None or tgt not in lib.cards or lib.cards[tgt].is_seed
    note = ""
    if op in ("并入", "修订") and bad:
        why = "是种子卡" if tgt in lib.cards and lib.cards[tgt].is_seed else "不存在"
        note = f"目标技能 {tgt} {why}，{op}改按新增处理"
        op, tgt = "新增", None
    if op == "建立鉴别" and bad:
        tgt = None
    return op, tgt, note


class Reviewer:
    def __init__(self, res, kg, o: dict):
        self.res, self.kg, self.o = res, kg, o

    def near_cards(self, lib, case, used_ids) -> list[str]:
        """与本例最相近的几张学到的卡，再并上本例用到的学到的卡。"""
        n = int(self.o["review"]["near_cards"])
        top = [s for s, _ in lib.retrieve(self.res.text(case), [], n, 0.0, 1.0)]
        return list(dict.fromkeys(top + [u for u in used_ids if u in lib.cards and not lib.cards[u].is_seed]))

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
        meta = {"cid": case.cid, "text": self.res.text(case), "gold": list(case.herbs), "near": near_ids}
        attempts, errors, data, previous = [], None, None, None
        for attempt in range(2):
            msgs = self.messages(case, sols, retr, lib, near_ids, errors, previous)
            result = llm.chat_json(msgs, task=REVIEW_TASK, meta={**meta, "attempt": attempt})
            check_transport(result, REVIEW_TASK)
            data = result.data if result.ok and isinstance(result.data, dict) else None
            if data is None or not isinstance(data.get("技能卡"), dict):
                data = None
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
        sid = lib.add(fields, [case.cid], step, kind="学到", **flags)
    linked = []
    for e in data.get("鉴别") or []:
        if not isinstance(e, dict):
            continue
        other = str(e.get("技能") or "").strip().upper()
        if other in lib.cards and other != sid and not lib.cards[other].is_seed:
            rel = "并列" if e.get("关系") == "并列" else "鉴别"
            lib.link(sid, other, rel, str(e.get("区分办法") or ""))
            linked.append([other, rel])
    if op == "建立鉴别" and tgt and tgt not in [x[0] for x in linked]:
        lib.link(sid, tgt, "并列" if fields["ambiguous"] else "鉴别", reason)
        linked.append([tgt, "鉴别"])
    return {"op": op, "card": sid, "target": tgt, "note": note, "links": linked, "needs_fix": flags["needs_fix"]}


def idea_stats(sols, scores) -> dict:
    """每条思路：各次执行的 f1、category_f1，以及首次执行在全部方案中的名次。"""
    ranks = competition_ranks([s["f1"] for s in scores])
    by = defaultdict(lambda: {"f1": [], "cat": [], "rank": None})
    for so, sc, rk in zip(sols, scores, ranks):
        b = by[so["id"]]
        b["f1"].append(sc["f1"])
        b["cat"].append(sc["category_f1"])
        if so["sample"] == 0:
            b["rank"] = rk
    return dict(by)


def update_records(lib, case_cid: str, sols: list[dict], scores: list[dict], ranking: list[str]) -> list:
    """本例用到的每张卡（种子卡与学到的卡；临时思路不记）记一条：
    cid, f1（各次平均）, category_f1, n_samples, spread, rank（首次执行名次）, plan_rank, diff_s0（f1 − S0 的 f1）。"""
    st = idea_stats(sols, scores)
    s0 = float(np.mean(st["S0"]["f1"])) if "S0" in st else None
    entries = []
    for iid, b in st.items():
        if iid.startswith("D") or iid not in lib.cards:
            continue
        f1 = float(np.mean(b["f1"]))
        row = [case_cid, round(f1, 4), round(float(np.mean(b["cat"])), 4), len(b["f1"]), round(max(b["f1"]) - min(b["f1"]), 4),
               b["rank"], ranking.index(iid) + 1 if iid in ranking else None, None if s0 is None else round(f1 - s0, 4)]
        lib.add_record(iid, row)
        entries.append(row[:1] + [iid])
    return entries
