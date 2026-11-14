"""底座（候选药表 / 不强制引用的开方）与信号测量的单元测试，不依赖 PTM 数据。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.foundation.policy import FoundationPolicy, build_user  # noqa: E402
from tcmskill.foundation.retrieval import FoundationRetriever, render_table  # noqa: E402
from tcmskill.foundation.signal import measure_run  # noqa: E402
from tcmskill.knowledge import Evidence, KnowledgeBase  # noqa: E402


class Lexicon:
    labels = ["甘草", "黄芪", "白术", "防风"]
    label_set = set(labels)

    def normalize_list(self, names):
        return list(dict.fromkeys(n for n in names if n in self.label_set)), [n for n in names if n not in self.label_set]


def make_res():
    info = SimpleNamespace(categories=lambda h: {"补虚药"} if h in {"黄芪", "白术", "甘草"} else {"解表药"})
    return SimpleNamespace(lexicon=Lexicon(), herb_freq={"甘草": 100, "黄芪": 50, "白术": 40, "防风": 30},
                           herb_info=info, text=lambda c: c.text)


def relation(herb, symptom):
    return Evidence(f"K{herb}{symptom}", "relation", f"药物：{herb}；相关症状：{symptom}", [herb], [herb], [symptom])


def make_kb():
    ev = [relation("黄芪", "自汗"), relation("黄芪", "气短"), relation("白术", "自汗"),
          relation("防风", "恶风"), relation("甘草", "气短"), relation("外来药", "自汗")]
    return KnowledgeBase(ev, {"schema": "test"})


def test_table_sorted_by_covered_symptoms_and_ignores_negated():
    retriever = FoundationRetriever(make_res(), make_kb(), table_k=10)
    rows = retriever.herb_table("自汗，气短，无恶风。")
    assert [r["herb"] for r in rows] == ["黄芪", "甘草", "白术"]   # 2 个症状优先；同为 1 个按训练频次
    assert rows[0]["n_covered"] == 2 and set(rows[0]["covered"]) == {"自汗", "气短"}
    assert all(r["herb"] != "防风" for r in rows)                  # "无恶风" 被否定
    assert all(r["herb"] != "外来药" for r in rows)                # 词表外不推荐
    assert retriever.herb_table("自汗，气短", k=1)[0]["herb"] == "黄芪"
    assert "1. 黄芪｜覆盖 2" in render_table(rows)


def test_prompt_sections_none_vs_empty():
    assert "候选药表" not in build_user("病例", None, None)
    empty = build_user("病例", [], None)
    assert "候选药表" in empty and "（无）" in empty and "相似医案" not in empty
    with_cases = build_user("病例", None, [{"text": "旧病例", "herbs": ["甘草"], "sim": 0.9}])
    assert "C1（sim 0.90）" in with_cases and "处方：甘草" in with_cases


class FakeLLM:
    def __init__(self, data):
        self.data = data

    def chat_json(self, messages, task, meta=None):
        return SimpleNamespace(ok=True, data=self.data, error=None, request_failed=False,
                               finish_reason="stop", json_status="complete")

    def map(self, fn, items, desc=""):
        return [fn(i) for i in items]


def test_policy_accepts_plain_names_without_citations():
    res = make_res()
    res.text = lambda c: c.text
    policy = FoundationPolicy(res, max_herbs=3, retry_passes=0)
    case = SimpleNamespace(cid="t1", text="自汗")
    out = policy.run(FakeLLM({"analysis": "气虚", "herbs": ["黄芪", {"name": "白术"}, "不存在"]}), [case], [[]], [None])[0]
    assert out["ok"] and out["herbs"] == ["黄芪", "白术"] and out["oov"] == ["不存在"]
    assert out["citation_reference_validity"] is None and out["citation_errors"] == []
    too_many = policy.run(FakeLLM({"herbs": ["黄芪", "白术", "甘草", "防风"]}), [case], [None], [None])[0]
    assert not too_many["ok"] and too_many["error"] == "too_many_herbs"


def cand(view, herbs, f1, skill=None):
    return {"packet": {"view": view}, "output": {"herbs": herbs, "view": view},
            "assessment": {"scores": {"f1": f1}}, **({"working_skill_id": skill} if skill else {})}


def test_measure_signal(tmp_path):
    groups = [
        {"cid": "a", "candidates": [cand("relation", ["x"], 0.0), cand("case", ["y"], 0.0)], "preferences": []},
        {"cid": "b", "candidates": [cand("relation", ["x", "y"], 0.5), cand("case", ["x"], 0.3, "H1")],
         "preferences": [{"better": 0, "worse": 1, "basis": "reference_f1"}]},
    ]
    (tmp_path / "steps").mkdir()
    (tmp_path / "steps" / "step_00001.json").write_text(json.dumps({"step": 1, "groups": groups}), encoding="utf-8")
    r = measure_run(tmp_path, threshold=0.05)
    assert r["n_cases"] == 2 and r["all_zero_rate"] == 0.5
    assert abs(r["mean_f1"] - 0.2) < 1e-9 and abs(r["oracle_f1"] - 0.25) < 1e-9
    assert abs(r["oracle_minus_mean"] - 0.05) < 1e-9 and r["learnable"]
    assert r["pairs_one_herb_diff_rate"] == 1.0
    assert r["per_view_kind_f1"]["case/explore"]["n"] == 1
