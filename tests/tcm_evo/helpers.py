from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_evo.config import load_config  # noqa: E402
from tcm_evo.data.dataset import text_key  # noqa: E402
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker  # noqa: E402
from tcm_evo.kb.store import TCMKnowledgeBase  # noqa: E402
from tcm_evo.llm.mock import MockLLM  # noqa: E402
from tcm_evo.types import Case, SkillCard  # noqa: E402

VOCAB = ["麻黄", "杏仁", "桂枝", "干姜", "石膏", "知母", "黄芩", "甘草", "甘遂", "人参", "白附子", "附子", "半夏", "茯苓"]
GOOD = ["麻黄", "杏仁", "桂枝"]
BAD = ["石膏", "知母"]


def setup(overrides=()):
    cfg = load_config(overrides=list(overrides))
    lex = HerbLexicon(VOCAB, {"synonyms": {"甘草": ["炙甘草"]}})
    safety = IncompatibilityChecker({"rules": [{"type": "十八反", "a": "甘草", "b": ["甘遂"]}]}, lex)
    kb = TCMKnowledgeBase(lex, safety,
        herb_symptoms={"麻黄": ["咳嗽", "恶寒"], "杏仁": ["咳嗽"], "桂枝": ["恶寒"], "石膏": ["口渴"], "知母": ["口渴"]},
        categories={h: ["温散"] for h in GOOD} | {h: ["清热"] for h in BAD} | {"干姜": ["温散"]},
        symptom_syndromes={"咳嗽": ["风寒束肺"], "恶寒": ["风寒束肺"], "口渴": ["肺热"]},
        syndrome_herbs={"风寒束肺": GOOD, "肺热": BAD})
    llm = MockLLM(cfg.llm)

    def prescribe(data, key):
        slot = data["slot"]
        if slot["kind"] == "draft":
            herbs = GOOD
        elif slot.get("skill"):
            herbs = slot["skill"]["core_herbs"]
        else:
            herbs = BAD
        return {"herbs": herbs, "principle": "温肺散寒" if herbs == GOOD else "清肺热", "reasoning": "测试"}

    llm._h_prescribe = prescribe
    return cfg, kb, llm


def cases(n=8, split="train"):
    result = []
    for i in range(n):
        text = f"咳嗽恶寒，痰清稀，脉浮紧。编号{i}"
        result.append(Case(f"{split}_{i}", text, list(GOOD), split, text_key(text)))
    return result


def card(herbs=None, trigger=None):
    herbs = herbs or GOOD
    return SkillCard("", trigger or ["咳嗽", "恶寒"], "寒邪束肺，肺失宣降。", "风寒束肺", "温肺散寒", list(herbs),
                     core_roles={h: "核心配伍" for h in herbs}, pitfalls=["辨别寒热"], evidence=["prior"])


class GuardCase:
    def __init__(self, case, rollout_dir):
        self.case, self.rollout_dir = case, Path(rollout_dir)
        self.reads = 0

    def __getattr__(self, name):
        if name == "herbs":
            path = self.rollout_dir / f"{self.case.cid}.json"
            assert path.exists(), "gold read before rollout persistence"
            import json
            data = json.loads(path.read_text())
            assert data["candidates"] and data["selected"] and "plan" in data
            self.reads += 1
        return getattr(self.case, name)
