"""读题分路：检索医案与技能、图谱候选（不调 LLM），再做 1 次读题调用（指南 3.1、14.2、14.3）。"""
from __future__ import annotations

from . import prompts as PR
from .kg import render_candidates

PLAN_TASK = "skill_plan"


class LLMTransportError(RuntimeError):
    """传输失败（客户端重试耗尽）：中止当前病例、回滚，下次续跑重做。"""


def check_transport(result, task):
    if result.request_failed:
        raise LLMTransportError(f"{task}: {result.error}")


def _s(x):
    return x.strip() if isinstance(x, str) else ""


class Reader:
    def __init__(self, res, kg, o: dict):
        self.res, self.kg, self.o = res, kg, o

    def retrieve(self, case, case_index, lib, exclude: set, k_skill_pool: int | None = None) -> dict:
        """医案：前 k_cases 个；技能：按 15.2 排序（取足以挑出 3 条互异治法的数量）；图谱候选。"""
        text = self.res.text(case)
        nb = case_index.query([text], int(self.o["k_cases"]), exclude=[set(exclude)])[0] if len(case_index) else []
        cases = [{"cid": c, "text": self.res.text(self.res.cases[c]), "herbs": list(self.res.cases[c].herbs), "sim": round(s, 4)}
                 for c, s in nb]
        r = self.o["retrieval"]
        k_pool = k_skill_pool or max(int(self.o["k_skills_deploy"]), 9)
        skills = lib.retrieve(text, [c["cid"] for c in cases], k_pool, exclude, float(r["case_bonus"]), float(r["doubt_factor"]))
        kg = None
        if self.kg is not None and self.o["kg"]["enabled"]:
            g = self.o["kg"]
            kg = self.kg.candidates(text, int(g["extra_symptoms"]), int(g["max_syndromes"]), int(g["max_manifest"]))
        return {"cases": cases, "skills": [[s, round(sc, 4)] for s, sc in skills],
                "attached": lib.attached([c["cid"] for c in cases]), "kg": kg}

    def plan_messages(self, case, retr, lib, n_hyp, skill_ids=None):
        ids = skill_ids if skill_ids is not None else [s for s, _ in retr["skills"][: int(self.o["k_skills_deploy"])]]
        summaries = [lib.summary(s) for s in ids if s in lib.cards]
        return PR.plan(self.res.lexicon.labels, self.res.text(case), retr["cases"], retr["attached"], summaries,
                       render_candidates(retr["kg"]) if retr["kg"] is not None else "（未使用图谱）", n_hyp)

    def plan(self, llm, case, retr, lib, n_hyp, skill_ids=None) -> dict:
        msgs = self.plan_messages(case, retr, lib, n_hyp, skill_ids)
        meta = {"cid": case.cid, "text": self.res.text(case), "n_hyp": n_hyp}
        result = llm.chat_json(msgs, task=PLAN_TASK, meta=meta)
        check_transport(result, PLAN_TASK)
        return parse_plan(result)


def parse_plan(result) -> dict:
    out = {"ok": False, "关键表现": [], "图谱症状": [], "假设": [], "足以定治法": None, "error": result.error}
    d = result.data if result.ok and isinstance(result.data, dict) else None
    if d is None:
        out["error"] = out["error"] or "invalid_json"
        return out
    out["关键表现"] = [_s(x) for x in d.get("关键表现") or [] if _s(x)]
    out["图谱症状"] = [_s(x) for x in d.get("图谱症状") or [] if _s(x)]
    hyps = []
    for h in d.get("假设") or []:
        if isinstance(h, dict) and (_s(h.get("治法")) or _s(h.get("证"))):
            hyps.append({"证": _s(h.get("证")), "治法": _s(h.get("治法")), "依据": _s(h.get("依据"))})
    out["假设"] = hyps
    ok = d.get("足以定治法")
    out["足以定治法"] = ok if isinstance(ok, bool) else None
    out["ok"], out["error"] = True, None
    return out
