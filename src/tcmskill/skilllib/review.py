"""复盘写卡、程序校验（只有三项，只针对学到的卡）、入库、战绩（第 3 版 4.4、16.1、16.3、16.4）。"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import prompts as PR
from .card import OPS, fields_from_json, quoted_terms, retrieval_skill_violations
from .kg import render_candidates
from .reader import check_transport
from .scoring import competition_ranks

REVIEW_TASK = "skill_review"


def validate(fields: dict, source_cids, case, res, max_chars: int, new_card: bool,
             extra_quote_cids=()) -> list[str]:
    """16.3 四项程序校验：
    1. 纯粹看病思路校验：不得将「相似医案检索/照抄先例」作为技能；
    2. 引号词出自来源病例（或定期复习时允许引用失败反例）原文；
    3. 组方与变化的药出自正向来源原方、说不清的与组方不相交、新卡覆盖本例原方；
    4. 正文长度。"""
    errors = list(retrieval_skill_violations(fields))
    quote_cids = list(dict.fromkeys(list(source_cids) + list(extra_quote_cids)))
    texts = [res.text(res.cases[c]) for c in quote_cids if c in res.cases]
    quotes = quoted_terms(fields["when"])
    anchored = [q for q in quotes if any(q in t for t in texts)]
    syn_text = f"{fields.get('syndrome') or ''}；{fields.get('principle') or ''}"
    for q in quotes:
        if q not in anchored and not (anchored and q in syn_text):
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
        if len(gold) >= 3 and len(fields["core_herbs"]) < 2 and len(fields["unexplained"]) >= 2:
            errors.append("原方有多味药时，「组方」核心药不得少于 2 味（不能只列 1 味孤药而把其余药推给「说不清的」）")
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

def _protect_revision_from_hijack(op: str, tgt: str | None, fields: dict, lib, buckets: dict | None) -> tuple[str, str | None, str]:
    """防止异证失败反例在「修订」时将旧卡夺舍（把旧卡的核心药组和证型整体替换成失败反例的新证型）：
    若目标卡在本例落入坏方组（failed_skills），且新卡核心药组与旧卡核心药组的重合不足一半（说明新卡实质是针对本例新证型所写），
    自动将「修订」转为「建立鉴别」：完整保留旧卡，把本例另建新卡并与旧卡建立双向鉴别链接。"""
    if op != "修订" or not tgt or tgt not in lib.cards:
        return op, tgt, ""
    failed = set((buckets or {}).get("failed_skills") or [])
    old_core = set(lib.cards[tgt].core_herbs or [])
    new_core = set(fields.get("core_herbs") or [])
    if tgt in failed and old_core and new_core:
        overlap = len(old_core & new_core) / min(len(old_core), len(new_core))
        if overlap < 0.5:
            return "建立鉴别", tgt, f"{tgt} 在本例落入坏方组且新卡核心药组与原卡重合过低（{overlap:.0%}），转按「建立鉴别」保留原卡并建鉴别边"
    return op, tgt, ""


class Reviewer:
    def __init__(self, res, kg, o: dict):
        self.res, self.kg, self.o = res, kg, o

    def near_cards(self, lib, case, used_ids) -> list[str]:
        """与本例最相近的几张学到的卡，再并上本例用到的学到的卡。"""
        n = int(self.o["review"]["near_cards"])
        top = [s for s, _ in lib.retrieve(self.res.text(case), [], n, 0.0, 1.0)]
        return list(dict.fromkeys(top + [u for u in used_ids if u in lib.cards and not lib.cards[u].is_seed]))

    def _render_near_card(self, lib, sid: str) -> str:
        base = lib.render(sid, record=True)
        c = lib.cards[sid]
        if not c.sources:
            return base
        src_herbs = list(dict.fromkeys(h for cid in c.sources if cid in self.res.cases for h in self.res.cases[cid].herbs))
        src_texts = [f"{cid}：“{self.res.text(self.res.cases[cid])[:80]}”" for cid in c.sources[:4] if cid in self.res.cases]
        return (base + f"\n【该卡来源原方药池（并入/修订时可用）】{'、'.join(src_herbs) or '—'}"
                + (f"\n【该卡来源原文（并入/修订时引号可引）】{'；'.join(src_texts)}" if src_texts else ""))

    def messages(self, case, sols, retr, lib, near_ids, errors=None, previous=None,
                 buckets: dict | None = None, diagnosis: dict | None = None):
        ro = self.o["review"]
        sol_text = PR.render_solutions(buckets if buckets is not None else sols) if ro["see_rollouts"] else None
        kg_text = render_candidates(retr.get("kg")) if retr.get("kg") is not None else "（未使用图谱）"
        golds = PR.gold_rows(case.herbs, self.res, self.kg if self.o["kg"]["enabled"] else None, bool(ro["use_herb_info"]))
        near = "\n\n".join(self._render_near_card(lib, s) for s in near_ids)
        diag_text = diagnosis.get("text") if isinstance(diagnosis, dict) and ro["see_rollouts"] else None
        failed_skills = buckets.get("failed_skills") if isinstance(buckets, dict) and ro["see_rollouts"] else None
        good_skills = list(dict.fromkeys(
            r["id"] for r in (buckets.get("good") or []) if r.get("kind") == "技能"
        )) if isinstance(buckets, dict) and ro["see_rollouts"] else None
        return PR.review(self.res.text(case), case.cid, golds, sol_text, kg_text, near, errors, previous,
                         diagnosis_text=diag_text, failed_skills=failed_skills, good_skills=good_skills)
    def run(self, llm, case, sols, retr, lib, used_ids,
            buckets: dict | None = None, diagnosis: dict | None = None) -> dict:
        """1 次调用（开思考）；校验不通过带着错误重试一次；仍不通过照存并打 needs_fix。"""
        near_ids = self.near_cards(lib, case, used_ids)
        meta = {"cid": case.cid, "text": self.res.text(case), "gold": list(case.herbs), "near": near_ids}
        attempts, errors, data, previous = [], None, None, None
        for attempt in range(2):
            msgs = self.messages(case, sols, retr, lib, near_ids, errors, previous,
                                 buckets=buckets, diagnosis=diagnosis)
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
            op, tgt, h_note = _protect_revision_from_hijack(op, tgt, fields, lib, buckets)
            note = "；".join(x for x in (note, h_note) if x)
            sources = (lib.cards[tgt].sources if op in ("并入", "修订") else []) + [case.cid]
            errors = validate(fields, sources, case, self.res, int(self.o["card"]["max_chars"]), new_card=op in ("新增", "建立鉴别"))
            attempts.append({"ok": not errors, "errors": errors, "op": op, "target": tgt, "note": note})
            if not errors:
                break
            previous = data
        return {"data": data, "attempts": attempts, "near": near_ids}


def apply_review(lib, out: dict, case, step: int, res, buckets: dict | None = None) -> dict:
    """应用入库操作。每个病例至多新增一张卡；对落入坏方组的旧卡自动补建鉴别关联。"""
    data = out["data"]
    if data is None:
        return {"op": None, "card": None, "note": "复盘两次都没有给出合法的技能卡，本例不写卡"}
    last = out["attempts"][-1]
    op, tgt, note = normalize_op(data, lib)
    fields = fields_from_json(data["技能卡"], res.lexicon)
    op, tgt, h_note = _protect_revision_from_hijack(op, tgt, fields, lib, buckets)
    note = "；".join(x for x in (note, h_note) if x)
    if op in ("新增", "建立鉴别") and len( getattr(case, "herbs", []) or [] ) <= 1 and len(fields.get("core_herbs") or []) <= 1:
        return {"op": None, "card": None, "target": None, "note": "单味药极简偏方不单独新建技能卡", "links": [], "needs_fix": False}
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
    for f_sid in (buckets.get("failed_skills") or []) if isinstance(buckets, dict) else ():
        if f_sid in lib.cards and f_sid != sid and not lib.cards[f_sid].is_seed and f_sid not in [x[0] for x in linked]:
            lib.link(sid, f_sid, "鉴别", reason or f"在 {case.cid} 上 {f_sid} 落入坏方组，需与 {sid} 鉴别")
            linked.append([f_sid, "鉴别"])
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
