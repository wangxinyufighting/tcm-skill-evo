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
    n = int(m.get("n_hyp", 2)) or 1
    start = _h(m["cid"]) % len(_HYP)
    hyps = [{"证": _HYP[(start + i) % len(_HYP)][0], "治法": _HYP[(start + i) % len(_HYP)][1], "依据": "（模拟）"} for i in range(n)]
    return {"关键表现": [_frag(m.get("text", ""))], "图谱症状": [], "假设": hyps, "足以定治法": False}


def _rx(herbs, note="（模拟）"):
    return {"想法": note, "证": "（模拟）", "治法": "（模拟）", "药物": list(herbs)[:10]}


def path_self(m):
    herbs = m["cases"][0] if m.get("cases") else m["fallback"]
    return {"analysis": "（模拟）", "herbs": list(herbs)[:10]}


def path_case(m):
    return _rx(m["cases"][0] if m.get("cases") else m["fallback"])


def path_skill(m):
    return _rx(m.get("core") or (m["cases"][0] if m.get("cases") else m["fallback"]))


def path_hyp(m):
    fb = list(m["fallback"])
    i = int(m.get("hyp_index", 0)) % max(len(fb), 1)
    return _rx(fb[i:] + fb[:i])


def deploy(m):
    plans = []
    for sid, core in (m.get("cards") or [])[: max(1, int(m.get("k_output", 3)) - 1)]:
        if core:
            plans.append({"对应情形": "（模拟）", "跟随技能": [sid], **_rx(core)})
    if not plans:
        plans.append({"对应情形": "（模拟）", "跟随技能": [], **_rx(m["cases"][0] if m.get("cases") else m["fallback"])})
    return {"把握": "中", "方案": plans}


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
        card["变化"] = [{"情形": "（模拟）", "加减": "、".join(gold[:2]), "来源": m["cid"]}]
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
    return {"技能卡": raw, "分支": [{"技能": s, "区分办法": "（模拟）"} for s in m["members"]], "理由": "（模拟）"}


HANDLERS = {"skill_plan": plan, "skill_path_self": path_self, "skill_path_case": path_case, "skill_path_skill": path_skill,
            "skill_path_hyp": path_hyp, "skill_deploy": deploy, "skill_review": review,
            "skill_organize_fix": organize_fix, "skill_organize_merge": organize_merge}


def install() -> None:
    from ..mock import MockLLM

    for task, fn in HANDLERS.items():
        if not hasattr(MockLLM, f"_h_{task}"):
            setattr(MockLLM, f"_h_{task}", staticmethod(fn))
