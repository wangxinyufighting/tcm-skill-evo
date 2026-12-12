from __future__ import annotations

import copy
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from .client import JSONResult


class MockLLM:
    """Deterministic plumbing fixture, not a clinical model or a performance baseline."""

    def __init__(self, cfg=None):
        self.cfg = copy.deepcopy(cfg)
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def chat_json(self, messages: list[dict], *, temperature: float = 0,
                  sample_key: str, task: str = "") -> JSONResult:
        payload = json.loads(messages[-1]["content"])
        with self.lock:
            self.calls.append({"task": task, "messages": messages, "sample_key": sample_key,
                               "temperature": temperature})
        handler = getattr(self, f"_h_{task}", None)
        value = handler(payload, sample_key) if handler else {}
        return value if isinstance(value, JSONResult) else JSONResult(value)

    def _h_plan(self, data, key):
        candidates = data.get("knowledge", {}).get("syndromes", [])
        drafts = []
        for i, axis in enumerate(["寒热", "虚实", "脏腑"]):
            item = candidates[i % len(candidates)] if candidates else {}
            drafts.append({"axis": axis, "syndrome": item.get("syndrome", axis + "辨证"),
                           "principle": "辨证施治：" + axis,
                           "reasoning": "结合主症与病机方向辨证，不确定时保留分支。"})
        return {"skill_ids": [c["sid"] for c in data.get("skills", [])], "drafts": drafts}

    def _h_prescribe(self, data, key):
        slot = data["slot"]
        available = data["vocabulary"]
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        if slot.get("skill"):
            herbs = list(slot["skill"]["core_herbs"])
        elif slot.get("kind") == "draft" and data.get("knowledge", {}).get("supported_herbs"):
            herbs = data["knowledge"]["supported_herbs"][:6]
        elif data.get("cases"):
            herbs = data["cases"][0]["herbs"][:10]
        else:
            herbs = [available[(seed + i * 7) % len(available)] for i in range(min(5, len(available)))]
        return {"herbs": list(dict.fromkeys(herbs)), "principle": slot.get("principle", "辨证施治"),
                "reasoning": "离线测试输出。"}

    def _h_select(self, data, key):
        candidates = data["candidates"]
        return {"slot_ids": [c["slot_id"] for c in sorted(candidates,
                            key=lambda c: (not c["ok"], c["slot_id"] == "S0", c["slot_id"]))]}

    def _card(self, text, herbs, cid):
        return {"trigger": [text[:8]], "reasoning": "以主症为据辨别病机，并核对治法方向。",
                "syndrome": "主症相关证候", "principle": "辨证施治", "core_herbs": herbs[:6],
                "core_roles": {h: "核心配伍" for h in herbs[:6]}, "modifications": [],
                "pitfalls": ["勿忽略主症与治法是否一致。"], "evidence": [cid]}

    def _h_evolve(self, data, key):
        good = data["good"]
        if not good or len(good[0]["herbs"]) < 2:
            return {"updates": []}
        return {"updates": [{"action": "create", "source_slots": [good[0]["slot_id"]],
                              "card": self._card(data["case"]["text"], good[0]["herbs"], data["case"]["cid"])}]}

    def _h_consolidate(self, data, key):
        # Empty is a valid abstention when the fixture cannot justify a shared rule.
        return {"updates": []}

    def _h_distill_doctrine(self, data, key):
        summary = data.get("contrast_summary", {})
        core = [x["herb"] for x in summary.get("top_gold_herbs", [])[:6]]
        avoid = [x["herb"] for x in summary.get("top_bad_top5_false_positives", [])[:4]]
        if len(core) < 2:
            return {}
        return {"card": {
            "trigger": ["全局古方总纲"],
            "syndrome": "古方开方总纲",
            "principle": "骨干居前、精炼切机",
            "reasoning": "基于训练对比统计沉淀古方高频骨干与误用药警示。",
            "core_herbs": core,
            "core_roles": {h: "古方高频核心药" for h in core},
            "avoid_herbs": avoid,
            "modifications": [],
            "pitfalls": ["勿堆砌无据杂药。"],
        }}

    def _h_distill_herb_rules(self, data, key):
        rules = []
        for cand in data.get("symptom_candidates", [])[:6]:
            core = [r["herb"] for r in cand.get("recommended", [])[:4]]
            if len(core) >= 2:
                rules.append({
                    "symptom": cand["symptom"],
                    "syndrome": f"{cand['symptom']}常见证候",
                    "principle": "对证施治",
                    "reasoning": f"针对{cand['symptom']}的高命中核心药配伍规律。",
                    "core_herbs": core,
                    "core_roles": {h: "主症核心药" for h in core},
                    "avoid_herbs": cand.get("avoid_herbs", []),
                    "pitfalls": [f"{cand['symptom']}需辨证选药。"],
                })
        return {"rules": rules}

    def _h_reflect(self, data, key):
        return {"rule": "核对主症、治法及核心药组，避免兼症掩盖主证。"}

    def _h_panel(self, data, key):
        experts = data.get("experts", [])
        herbs = []
        for ex in experts:
            for h in ex.get("herbs", []):
                if h not in herbs:
                    herbs.append(h)
                if len(herbs) >= 6:
                    break
            if len(herbs) >= 6:
                break
        if not herbs:
            herbs = data.get("vocabulary", [])[:5]
        return {"syndrome": "会诊综合辨证", "principle": "君臣有序、精炼定方",
                "formula": "会诊合方", "herbs": herbs, "reasoning": "离线会诊定方测试输出。"}

    def map(self, fn, items, *, workers=None, desc=""):
        with ThreadPoolExecutor(max_workers=workers or (self.cfg.workers if self.cfg else 4)) as pool:
            return list(pool.map(fn, items))

    def usage_snapshot(self) -> dict:
        return {"requests": len(self.calls), "cache_hits": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "estimated_cost": 0.0, "mock": True}

    def close(self) -> None:
        pass
