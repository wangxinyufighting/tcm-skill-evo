"""mock 后端的模拟输出（只用于流程测试与费用估算，不代表模型能力）。

在运行时注册到 MockLLM（_h_<task>），不改 mock.py：knowledge-evolution-v7 的协议对 mock.py 取哈希。
"""
from __future__ import annotations

import hashlib
import re

_HYP = [("痰湿阻肺证", "燥湿化痰"), ("肝郁气滞证", "疏肝理气"), ("脾胃气虚证", "健脾益气"), ("瘀血阻络证", "活血化瘀"),
        ("阴虚火旺证", "滋阴降火"), ("外感风寒证", "疏散风寒"), ("湿热下注证", "清热利湿")]


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def _frag(text: str) -> str:
    parts = [p for p in re.split(r"[，,。；;、\s]+", text or "") if p]
    return (parts[0] if parts else (text or "症"))[:6]


def plan(m):
    """候选卡按哈希一半判适用；临时思路 0–2 条；排序：适用技能、S2、S0、临时思路、S1。"""
    cands = m.get("candidates") or []
    judged = [{"技能": c, "适用": _h(m["cid"] + c) % 2 == 0, "理由": "（模拟）"} for c in cands]
    ok = [j["技能"] for j in judged if j["适用"]]
    n_d = _h(m["cid"]) % 3 if m.get("allow_drafts", True) else 0
    start = _h(m["cid"]) % len(_HYP)
    drafts = [{"编号": f"D{i + 1}", "辨证": _HYP[(start + i) % len(_HYP)][0], "治法": _HYP[(start + i) % len(_HYP)][1],
               "选方用药": "（模拟）", "与已有思路的不同": "（模拟）"} for i in range(n_d)]
    seeds = m.get("seeds") or ["S0"]
    ranking = ok + [s for s in ("S2", "S0") if s in seeds] + [d["编号"] for d in drafts] + (["S1"] if "S1" in seeds else [])
    return {"关键表现": [_frag(m.get("text", ""))], "图谱症状": [], "技能判断": judged, "临时思路": drafts,
            "排序": ranking, "输出张数": 1 + _h(m["cid"]) % 3, "理由": "（模拟）"}


def _rx(herbs, note="（模拟）"):
    return {"想法": note, "证": "（模拟）", "治法": "（模拟）", "药物": list(herbs)[:10]}


def _shift(herbs, k):
    herbs = list(herbs)
    return herbs[k % len(herbs):] + herbs[:k % len(herbs)] if herbs and k else herbs


def path_base(m):
    herbs = m["cases"][0] if m.get("cases") else m["fallback"]
    k = int(m.get("sample", 0))
    return {"analysis": "（模拟）", "herbs": _shift(herbs, k)[: 10 - (k % 3)]}


def path(m):
    k, idea = int(m.get("sample", 0)), m.get("idea", "")
    if idea == "S2" and m.get("precedents"):
        herbs = m["precedents"][0]
    elif idea == "S1" and m.get("cases"):
        herbs = m["cases"][0]
    elif m.get("core"):
        herbs = list(m["core"]) + (list(m["cases"][0]) if m.get("cases") else [])
    elif idea.startswith("D"):
        herbs = _shift(m["fallback"], int(m.get("draft_index", 0)))
    else:
        herbs = m["cases"][0] if m.get("cases") else m["fallback"]
    return _rx(list(dict.fromkeys(_shift(herbs, k)))[: 10 - (k % 3)])


def _card(text, gold, title, kind=""):
    frag = _frag(text)
    return {"标题": f"{frag}：{title}", "何时想到它": f"描述中见“{frag}”时{kind}", "我怎么想的": "（模拟）先辨病位，再辨虚实。",
            "立法": "（模拟）", "组方": [{"药": list(gold[:4]), "作用": "（模拟）核心药组"}], "变化": [], "容易错在哪": "（模拟）",
            "说不清的": list(gold[4:]), "关键表现": [frag], "证": "（模拟）证", "治法": f"（模拟）治法{_h(title) % 5}", "模糊": False}


def review(m):
    near, gold, text = m.get("near") or [], m["gold"], m.get("text", "")
    k = _h(m["cid"]) % 3
    if near and k == 0:
        tgt = near[0]
        card = _card(text, gold, "并入", "也可想到")
        card["组方"] = [{"药": [], "作用": "（模拟）"}]
        card["说不清的"] = []
        card["变化"] = [{"情形": "（模拟）", "加减": "（模拟）", "药": list(gold[:2]), "来源": m["cid"]}]
        card["何时想到它"] = "（模拟）同上"
        return {"原方思路": {"证": "（模拟）", "治法": "（模拟）", "描述依据": [], "说明": ""}, "得失": [],
                "入库": {"操作": "并入", "目标技能": tgt, "理由": "（模拟）"}, "技能卡": card, "鉴别": []}
    if near and k == 1:
        return {"原方思路": {}, "得失": [], "入库": {"操作": "建立鉴别", "目标技能": near[0], "理由": "（模拟）"},
                "技能卡": _card(text, gold, "鉴别"), "鉴别": [{"技能": near[0], "关系": "鉴别", "区分办法": "（模拟）"}]}
    return {"原方思路": {}, "得失": [], "入库": {"操作": "新增", "目标技能": None, "理由": "（模拟）"},
            "技能卡": _card(text, gold, "新增"), "鉴别": []}


def organize_fix(m):
    if _h(m["card"]) % 2:
        return {"决定": "存疑", "理由": "（模拟）", "技能卡": None}
    raw = dict(m["raw"])
    raw["标题"] = str(raw.get("标题", "")) + "（改写）"
    return {"决定": "改写", "理由": "（模拟）", "技能卡": raw}


def organize_merge(m):
    common = set(m["cores"][0]) if m["cores"] else set()
    for c in m["cores"][1:]:
        common &= set(c)
    raw = dict(m["raws"][0])
    raw.update({"标题": "（模拟）总纲", "组方": [{"药": sorted(common), "作用": "（模拟）共有核心"}], "说不清的": [], "变化": []})
    if _h("".join(m["members"])) % 3 == 0:
        return {"决定": "不归纳", "理由": "（模拟）", "技能卡": None, "分支": []}
    return {"决定": "归纳", "技能卡": raw, "分支": [{"技能": s, "区分办法": "（模拟）"} for s in m["members"]], "理由": "（模拟）"}


HANDLERS = {"skill_plan": plan, "skill_path_base": path_base, "skill_path": path, "skill_review": review,
            "skill_organize_fix": organize_fix, "skill_organize_merge": organize_merge}


def install() -> None:
    from ..mock import MockLLM

    for task, fn in HANDLERS.items():
        if not hasattr(MockLLM, f"_h_{task}"):
            setattr(MockLLM, f"_h_{task}", staticmethod(fn))
