"""8 路的分配与执行（指南 3.2、14.4）。多样性来自思路不同，不靠提高温度。"""
from __future__ import annotations

from . import prompts as PR
from .card import bigram_jaccard
from .reader import check_transport

TASKS = {"自主": "skill_path_self", "医案": "skill_path_case", "技能": "skill_path_skill", "假设": "skill_path_hyp",
         "部署": "skill_deploy"}


def pick_distinct_skills(lib, ranked_ids, n: int, thr: float) -> list[str]:
    """依次取治法互不相同（principle 字符 bigram Jaccard < thr）的至多 n 条。"""
    out = []
    for sid in ranked_ids:
        p = lib.cards[sid].principle
        if all(bigram_jaccard(p, lib.cards[o].principle) < thr for o in out):
            out.append(sid)
        if len(out) == n:
            break
    return out


def layout(n_paths: int, has_cases: bool, skill_ids: list[str]) -> list[dict]:
    """返回各路的位置与类型；假设路的具体内容在读题之后填。"""
    if n_paths == 1:
        return [{"路": 1, "type": "部署"}]
    if n_paths == 4:
        slots = [{"type": "自主"}, {"type": "医案"} if has_cases else {"type": "假设"},
                 {"type": "技能", "skill": skill_ids[0]} if skill_ids else {"type": "假设"}, {"type": "部署"}]
    elif n_paths == 8:
        slots = [{"type": "自主"}, {"type": "医案"} if has_cases else {"type": "假设"}]
        slots += [{"type": "技能", "skill": s} for s in skill_ids[:3]]
        slots += [{"type": "假设"} for _ in range(7 - len(slots))]
        slots.append({"type": "部署"})
    else:
        raise ValueError(f"n_paths 只支持 1、4、8，得到 {n_paths}")
    for i, s in enumerate(slots, 1):
        s["路"] = i
    return slots


def n_hypothesis_slots(slots) -> int:
    return sum(s["type"] == "假设" for s in slots)


def fill_hypotheses(slots, plan_hyps, lib, thr: float) -> list[dict]:
    """假设路依次使用尚未被技能路覆盖的假设；不够时改为「与已有各路治法都不同的另一种思路」。"""
    covered = [lib.cards[s["skill"]].principle for s in slots if s["type"] == "技能"]
    pool = [h for h in plan_hyps if all(bigram_jaccard(h["治法"], p) < thr for p in covered)]
    used = list(covered)
    for s in slots:
        if s["type"] != "假设":
            continue
        if pool:
            s["hyp"] = pool.pop(0)
            used.append(s["hyp"]["治法"])
        else:
            s["hyp"] = {"另一种": True, "已有治法": [u for u in used if u] or ["（暂无）"]}
            used.append(f"另一种思路 {s['路']}")
    return slots


def source_label(slot) -> str:
    t = slot["type"]
    if t == "技能":
        return f"技能路，跟随 {slot['skill']}"
    if t == "假设":
        h = slot.get("hyp", {})
        return "假设路，另一种思路" if h.get("另一种") else f"假设路，{h.get('证', '')}／{h.get('治法', '')}"
    return f"{t}路"


class Rollout:
    def __init__(self, res, o: dict, retry_passes: int = 2, retry_wait: float = 30.0):
        self.res, self.o = res, o
        self.labels = res.lexicon.labels
        self.retry_passes, self.retry_wait = retry_passes, retry_wait

    def deploy_cards(self, lib, retr, exclude: set) -> list[str]:
        k = int(self.o["k_skills_deploy"])
        top = [s for s, _ in retr["skills"][:k]]
        return lib.linked(top, exclude, 2 * k)

    def messages(self, slot, case, retr, lib, deploy_ids):
        text = self.res.text(case)
        cases, t = retr["cases"], slot["type"]
        if t == "自主":
            return PR.self_path(self.labels, text, cases), {"cases": [c["herbs"] for c in cases]}
        if t == "医案":
            return PR.case_path(self.labels, text, cases[0]), {"cases": [cases[0]["herbs"]]}
        if t == "技能":
            card = lib.cards[slot["skill"]]
            return PR.skill_path(self.labels, text, cases, lib.render(card.id)), {"core": card.core_herbs, "cases": [c["herbs"] for c in cases]}
        if t == "假设":
            return PR.hyp_path(self.labels, text, cases, slot["hyp"]), {"hyp_index": slot["路"]}
        if t == "部署":
            cards_text = "\n\n".join(lib.render(s) for s in deploy_ids)
            title = slot.get("cards_title") or "【技能卡】（检索到的前几条及其相近思路）"
            return (PR.deploy(self.labels, text, cases, retr["attached"], cards_text, int(self.o["k_output"]), title),
                    {"cards": [[s, lib.cards[s].core_herbs] for s in deploy_ids], "cases": [c["herbs"] for c in cases],
                     "k_output": int(self.o["k_output"])})
        raise ValueError(t)

    def run(self, llm, case, retr, lib, slots, deploy_ids) -> list[dict]:
        def one(slot):
            msgs, meta = self.messages(slot, case, retr, lib, deploy_ids)
            meta.update(cid=case.cid, fallback=self.labels[:8])
            task = TASKS[slot["type"]]
            result = llm.chat_json(msgs, task=task, meta=meta)
            check_transport(result, task)
            return self.parse(slot, result)

        return llm.map(one, slots, desc="paths", workers=int(self.o.get("workers", 8)))

    # ------------------------------------------------------------------ 解析
    def _rx(self, d: dict) -> dict:
        raw = d.get("药物") if "药物" in d else d.get("herbs")
        names = [h.get("name") if isinstance(h, dict) else h for h in (raw if isinstance(raw, list) else [])]
        herbs, oov = self.res.lexicon.normalize_list([n for n in names if isinstance(n, str) and n.strip()])
        return {"想法": str(d.get("想法") or d.get("analysis") or "")[:400], "证": str(d.get("证") or ""),
                "治法": str(d.get("治法") or ""), "药物": herbs, "oov": oov, "valid": bool(herbs)}

    def parse(self, slot, result) -> dict:
        base = {"路": slot["路"], "type": slot["type"], "来源": source_label(slot), "skill": slot.get("skill"),
                "ok": False, "error": result.error}
        d = result.data if result.ok and isinstance(result.data, dict) else None
        if d is None:
            base.update({"想法": "", "证": "", "治法": "", "药物": [], "oov": [], "valid": False,
                         "error": result.error or "invalid_json"})
            if slot["type"] == "部署":
                base.update({"把握": None, "方案": []})
            return base
        if slot["type"] != "部署":
            base.update(self._rx(d), ok=True, error=None)
            return base
        plans = []
        for p in (d.get("方案") or [])[: int(self.o["k_output"])]:
            if isinstance(p, dict):
                rx = self._rx(p)
                rx["对应情形"] = str(p.get("对应情形") or "")
                rx["跟随技能"] = [str(x) for x in (p.get("跟随技能") or []) if isinstance(x, (str, int))]
                plans.append(rx)
        main = plans[0] if plans else {"想法": "", "证": "", "治法": "", "药物": [], "oov": [], "valid": False}
        base.update({k: main[k] for k in ("想法", "证", "治法", "药物", "oov", "valid")})
        base.update({"把握": d.get("把握"), "方案": plans, "跟随技能": main.get("跟随技能", []), "ok": True, "error": None})
        return base
