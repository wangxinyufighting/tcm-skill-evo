"""8 个位置的分配与按思路开方（第 3 版 4.2、15.4）。程序不比较思路之间的相似度，不因"相似"剔除任何一条。"""
from __future__ import annotations

from . import prompts as PR
from .reader import check_transport

BASE_TASK, PATH_TASK = "skill_path_base", "skill_path"


def idea_kind(iid: str, lib) -> str:
    if iid.startswith("D"):
        return "临时"
    return "种子" if lib.cards[iid].is_seed else "技能"


def allocate(seeds: list[str], ranking: list[str], n_paths: int, lib) -> list[dict]:
    """1. 可用种子卡先占位；2. 按排序依次加入尚未在位的思路；3. 仍有空位则按排序从第一名起轮流重复采样。"""
    if n_paths < 4:
        raise ValueError(f"n_paths 不得小于 4，得到 {n_paths}")
    order: list[str] = []
    for iid in list(seeds) + list(ranking):
        if iid not in order and len(order) < n_paths:
            order.append(iid)
    slots = [{"id": i, "sample": 0} for i in order]
    count = {i: 1 for i in order}
    cycle = [i for i in ranking if i in count] or order
    k = 0
    while len(slots) < n_paths:
        iid = cycle[k % len(cycle)]
        slots.append({"id": iid, "sample": count[iid]})
        count[iid] += 1
        k += 1
    for pos, s in enumerate(slots, 1):
        s["位置"] = pos
        s["kind"] = idea_kind(s["id"], lib)
        s["resample"] = s["sample"] > 0
    return slots


def idea_label(iid: str, lib, drafts: dict) -> str:
    if iid.startswith("D"):
        d = drafts.get(iid, {})
        return f"临时思路 {iid}：{d.get('治法') or d.get('辨证') or '—'}"
    c = lib.cards[iid]
    return f"{'种子卡' if c.is_seed else '技能'} {iid}「{c.title}」"


class Rollout:
    def __init__(self, res, o: dict):
        self.res, self.o = res, o
        self.labels = res.lexicon.labels

    def messages(self, slot, case, retr, lib, drafts: dict):
        text, cases, iid = self.res.text(case), retr["cases"], slot["id"]
        meta = {"idea": iid, "sample": slot["sample"], "cases": [c["herbs"] for c in cases],
                "precedents": [p["herbs"] for p in retr["precedents"]]}
        if iid == "S0":
            return PATH_BASE(self.labels, text, cases), BASE_TASK, meta
        if iid.startswith("D"):
            idea = PR.render_draft(drafts[iid])
            meta["draft_index"] = int("".join(ch for ch in iid if ch.isdigit()) or 0)
        else:
            idea = lib.render(iid)
            meta["core"] = lib.cards[iid].core_herbs
        return PR.path(self.labels, text, cases, retr["precedents"], idea), PATH_TASK, meta

    def run(self, llm, sampler, case, retr, lib, slots, drafts: dict) -> list[dict]:
        """首次执行用 llm（温度 0）；重复采样用 sampler(序号) 给出的、设了 resample_temperature 的实例。"""
        def one(slot):
            msgs, task, meta = self.messages(slot, case, retr, lib, drafts)
            meta.update(cid=case.cid, fallback=self.labels[:8])
            client = llm if slot["sample"] == 0 else sampler(slot["sample"])
            result = client.chat_json(msgs, task=task, meta=meta)
            check_transport(result, task)
            return self.parse(slot, result, lib, drafts)

        return llm.map(one, slots, desc="paths", workers=int(self.o.get("workers", 8)))

    def parse(self, slot, result, lib, drafts) -> dict:
        base = {k: slot[k] for k in ("位置", "id", "kind", "sample", "resample")}
        base["label"] = idea_label(slot["id"], lib, drafts)
        d = result.data if result.ok and isinstance(result.data, dict) else None
        if d is None:
            base.update({"想法": "", "证": "", "治法": "", "药物": [], "oov": [], "valid": False, "ok": False,
                         "error": result.error or "invalid_json"})
            return base
        raw = d.get("药物") if "药物" in d else d.get("herbs")
        names = [h.get("name") if isinstance(h, dict) else h for h in (raw if isinstance(raw, list) else [])]
        herbs, oov = self.res.lexicon.normalize_list([n for n in names if isinstance(n, str) and n.strip()])
        base.update({"想法": str(d.get("想法") or d.get("analysis") or "")[:400], "证": str(d.get("证") or ""),
                     "治法": str(d.get("治法") or ""), "药物": herbs, "oov": oov, "valid": bool(herbs), "ok": True, "error": None})
        return base


PATH_BASE = PR.path_base
