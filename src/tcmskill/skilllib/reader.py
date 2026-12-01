"""读题排序：检索医案、同文先例、候选技能卡、图谱候选（不调 LLM），再做 1 次读题调用并解析排序（第 3 版 4.1、15.2、15.3）。"""
from __future__ import annotations

import re

from ..decision import text_key
from . import prompts as PR
from .card import retrieval_skill_violations
from .kg import render_candidates
PLAN_TASK = "skill_plan"


class LLMTransportError(RuntimeError):
    """传输失败（客户端重试耗尽）：中止当前病例、回滚，下次续跑重做。"""


def check_transport(result, task):
    if result.request_failed:
        raise LLMTransportError(f"{task}: {result.error}")


def _s(x):
    return x.strip() if isinstance(x, str) else ""


class PrecedentMap:
    """病例库里的 text_key → 更早病例（同文先例）。"""

    def __init__(self, res, cids=()):
        self.res, self.by = res, {}
        for c in cids:
            self.add(c)

    def add(self, cid):
        self.by.setdefault(text_key(self.res.text(self.res.cases[cid])), []).append(cid)

    def get(self, case) -> list[str]:
        return [c for c in self.by.get(text_key(self.res.text(case)), []) if c != case.cid]


class Reader:
    def __init__(self, res, kg, o: dict):
        self.res, self.kg, self.o = res, kg, o

    def retrieve(self, case, case_index, lib, precedents: PrecedentMap, use_skills: bool = True) -> dict:
        """医案：前 k_cases 个，只排除当前病例自身；同文先例；候选技能卡（前 k_skill_candidates 张 + 相连的卡）；图谱候选。"""
        text = self.res.text(case)
        nb = case_index.query([text], int(self.o["k_cases"]), exclude=[{case.cid}])[0] if len(case_index) else []
        cases = [{"cid": c, "text": self.res.text(self.res.cases[c]), "herbs": list(self.res.cases[c].herbs), "sim": round(s, 4)}
                 for c, s in nb]
        prec = [{"cid": c, "herbs": list(self.res.cases[c].herbs)} for c in precedents.get(case)]
        cands = []
        if use_skills:
            r, k = self.o["retrieval"], int(self.o["k_skill_candidates"])
            top = lib.retrieve(text, [c["cid"] for c in cases], k, float(r["case_bonus"]), float(r["doubt_factor"]))
            cands = lib.linked([s for s, _ in top], 2 * k)
        seeds = ["S0"]
        kg = None
        if self.kg is not None and self.o["kg"]["enabled"]:
            g = self.o["kg"]
            kg = self.kg.candidates(text, int(g["extra_symptoms"]), int(g["max_syndromes"]), int(g["max_manifest"]))
        return {"cases": cases, "precedents": prec, "candidates": cands, "seeds": seeds,
                "attached": lib.attached([c["cid"] for c in cases]), "kg": kg}

    def plan_messages(self, case, retr, lib):
        return PR.plan(self.res.lexicon.labels, self.res.text(case), retr["cases"], retr["attached"], retr["precedents"],
                       [lib.summary(s) for s in retr["seeds"]], [lib.summary(s) for s in retr["candidates"] if s in lib.cards],
                       render_candidates(retr["kg"]) if retr["kg"] is not None else "（未使用图谱）",
                       int(self.o["k_output"]), bool(self.o["allow_drafts"]),
                       max_drafts=int(self.o.get("max_drafts", 3)))

    def plan(self, llm, case, retr, lib) -> dict:
        msgs = self.plan_messages(case, retr, lib)
        meta = {"cid": case.cid, "text": self.res.text(case), "seeds": retr["seeds"], "candidates": retr["candidates"],
                "allow_drafts": bool(self.o["allow_drafts"])}
        result = llm.chat_json(msgs, task=PLAN_TASK, meta=meta)
        check_transport(result, PLAN_TASK)
        return parse_plan(result, retr, int(self.o["k_output"]), bool(self.o["allow_drafts"]),
                          max_drafts=int(self.o.get("max_drafts", 3)), lib=lib)


def _top1_tier(iid: str, lib) -> int:
    """交卷第 1 位（F1@1）的三级优先级：
    Tier 2（最高）：被判适用且当前版本战绩非负（或尚未掉入负区间 >= -0.02、非存疑）的已学看病思路技能卡；
    Tier 1（次选）：无适用正/平战绩技能卡时，由基准 S0 把关；
    Tier 0（探索）：未经检验的临时思路 D* 或已证负战绩/存疑的旧卡（保留在第 2 位及以后探索）。"""
    if iid.startswith("D"):
        return 0
    if lib is None or iid not in lib.cards:
        return 2
    c = lib.cards[iid]
    if c.is_seed:
        return 1
    if c.status == "存疑":
        return 0
    md = c.mean_delta(current_version_only=True)
    if md is None:
        md = c.mean_delta(current_version_only=False)
    return 2 if (md is None or md >= -0.02) else 0

def parse_plan(result, retr, k_output: int, allow_drafts: bool = True,
               max_drafts: int = 3, lib=None) -> dict:
    """解析并清理排序：只留可用种子卡、被判为适用的候选技能卡和临时思路（最多 max_drafts 条）；
    交卷首位（排序[0]）优先从非负战绩技能卡或 S0 中选，避免未验证的临时草稿喧宾夺主。"""
    out = {"ok": False, "关键表现": [], "图谱症状": [], "技能判断": [], "临时思路": [], "排序": [], "输出张数": 1,
           "剔除": [], "补入种子": [], "理由": "", "error": result.error}
    d = result.data if result.ok and isinstance(result.data, dict) else {}
    if not d:
        out["error"] = out["error"] or "invalid_json"
    out["关键表现"] = [_s(x) for x in d.get("关键表现") or [] if _s(x)]
    out["图谱症状"] = [_s(x) for x in d.get("图谱症状") or [] if _s(x)]
    cands = set(retr["candidates"])
    judged = {}
    for j in d.get("技能判断") or []:
        if isinstance(j, dict) and _s(str(j.get("技能", ""))) in cands:
            sid = _s(str(j["技能"]))
            judged[sid] = j.get("适用") is True or j.get("适用") in ("true", "是", "适用")
            out["技能判断"].append({"技能": sid, "适用": judged[sid], "理由": _s(j.get("理由"))})
    drafts, used = [], set()
    for i, x in enumerate(d.get("临时思路") or [] if allow_drafts else [], 1):
        if not isinstance(x, dict):
            continue
        did = _s(str(x.get("编号", ""))).upper()
        if not re.fullmatch(r"D\d+", did) or did in used:
            did = f"D{i}"
            while did in used:
                did += "x"
        row = {"编号": did, **{k: _s(x.get(k)) for k in ("辨证", "治法", "选方用药", "与已有思路的不同")}}
        if retrieval_skill_violations(row) or len(drafts) >= max(0, int(max_drafts)):
            out["剔除"].append(did)
            continue
        used.add(did)
        drafts.append(row)
    out["临时思路"] = drafts
    valid = set(retr["seeds"]) | {s for s, ok in judged.items() if ok} | {x["编号"] for x in drafts}
    ranking = []
    for item in d.get("排序") or []:
        item = _s(str(item)).upper() if isinstance(item, (str, int)) else ""
        if item in valid and item not in ranking:
            ranking.append(item)
        else:
            out["剔除"].append(item)
    for s in retr["seeds"]:
        if s not in ranking:
            ranking.append(s)
            out["补入种子"].append(s)
    if lib is not None and len(ranking) > 1:
        best_tier = max(_top1_tier(iid, lib) for iid in ranking)
        if _top1_tier(ranking[0], lib) < best_tier:
            for idx, iid in enumerate(ranking[1:], 1):
                if _top1_tier(iid, lib) == best_tier:
                    ranking.insert(0, ranking.pop(idx))
                    break
    out["排序"] = ranking
    try:
        n = int(d.get("输出张数", 1))
    except (TypeError, ValueError):
        n = 1
    out["输出张数"] = max(1, min(k_output, n, len(ranking)))
    out["理由"] = _s(d.get("理由"))
    out["ok"] = bool(d)
    if d:
        out["error"] = None
    return out
