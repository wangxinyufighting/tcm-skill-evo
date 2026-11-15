"""set-evolution-v8（第 2 版）：防泄漏（指南 6.3，每条一个测试）、账本 / 整理校验 / 预算，agent 查询路由，mock 端到端与续跑。"""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.sets.baselines_sets import k_uniform  # noqa: E402
from tcmskill.sets.curator import validate  # noqa: E402
from tcmskill.sets.ledger import Ledger  # noqa: E402
from tcmskill.sets.principle import cat_f1, cluster_types  # noqa: E402
from tcmskill.sets.resources import FormulaKG  # noqa: E402

HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="需要 data/processed（scripts/prepare_data.py）")


# ---------------------------------------------------------------------- 纯函数
def test_ledger_stop_loss_for_docs_and_resources():
    led = Ledger()
    for i in range(49):
        led.pair("general", 2, f"c{i}", {"f1": 0.2, "f1_at_k": 0.2, "category_f1": 0.5}, {"f1": 0.3, "f1_at_k": 0.3, "category_f1": 0.5})
    assert not led.should_revert("general", 2, min_pairs=50)
    led.pair("general", 2, "c49", {"f1": 0.25, "f1_at_k": 0.2, "category_f1": 0.5}, {"f1": 0.3, "f1_at_k": 0.3, "category_f1": 0.5})
    assert led.should_revert("general", 2, min_pairs=50)
    led.use("res:lookup", 0, 3)
    assert led.summary("res:lookup", 0)["uses"] == 3 and "v0" in led.lines("res:lookup")[0]


def test_curator_validation_three_checks_and_doc_kinds():
    stats = "已揭晓 40 例。\n- 型1：12 例"
    cat = "## 鉴别要点\n- 型1 共 12 例\n## 分型清单\n- x\n## 常见错误\n- y"
    assert validate("cat_3", cat, stats) == []
    assert validate("cat_3", cat.replace("12 例", "13 例"), stats) == ["counts_not_in_stats:[13]"]
    assert "structure" in validate("cat_3", "## 分型清单\n## 鉴别要点\n## 常见错误", stats)
    assert "too_long" in validate("cat_3", cat + "很" * 2000, stats)
    assert validate("policy", "## 何时给备选\n## 给几个\n## 何时查哪种知识\n共 40 例", stats) == []
    assert "structure" in validate("general", cat, stats)


def test_uniform_allocation_meets_budget():
    for b in (1.5, 2.0, 1.83):
        assert abs(np.mean([k_uniform(f"c{i}", b) for i in range(3000)]) - b) < 0.03


def test_cluster_types_separates_principles():
    a, b = np.array([2.0, 0, 0]), np.array([0, 0, 2.0])
    groups = cluster_types(np.stack([a, a, a, b, b]), np.ones(5), max_k=3)
    assert sorted(map(sorted, groups)) == [[0, 1, 2], [3, 4]]
    assert float(cat_f1(a, b)[0]) == 0.0


def test_leak4_formula_kg_reads_no_prescription_cooccurrence(tmp_path):
    """6.3-4：外部知识不得包含处方统计出的共现表；只读映射与 kg_final_*。"""
    (tmp_path / "entitymapping.txt").write_text("脾胃虚寒证\t0\n腹痛\t1\n温中散寒\t2\n干姜\t3\n人参\t4\n", encoding="utf-8")
    (tmp_path / "relationmapping.txt").write_text("症状\t2\n治法\t3\n中药\t4\n", encoding="utf-8")
    (tmp_path / "kg_final_two_hop.txt").write_text("0 2 1\n0 3 2\n0 4 3\n", encoding="utf-8")
    (tmp_path / "herbPair-40.txt").write_text("3 4\n", encoding="utf-8")   # 共现表：不得被读
    kg = FormulaKG(tmp_path)
    assert "温中散寒" in kg.query("脾胃虚寒证") and "干姜" in kg.query("脾胃虚寒证")
    assert "可见于：脾胃虚寒证" in kg.query("今腹痛三日")
    assert "人参" not in json.dumps({k: {r: sorted(v) for r, v in d.items()} for k, d in kg.out.items()}, ensure_ascii=False)
    (tmp_path / "kg_final_herbPair.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        FormulaKG(tmp_path)


def test_agent_routes_queries_to_enabled_resources_only():
    from tcmskill.sets.resources import Knowledge

    res = SimpleNamespace(lexicon=SimpleNamespace(labels=["甘草"], label_set={"甘草"}, lookup=lambda x: x),
                          herb_info=SimpleNamespace(categories=lambda h: {"补虚药"}), herb_freq={"甘草": 1})
    cats = SimpleNamespace(index={"补虚药": 0}, names=["补虚药"])
    kn = Knowledge(res, cats, kb=None)
    out = kn.run([{"type": "herb", "q": "甘草"}, {"type": "formula", "q": "四君子汤"}, {"type": "x", "q": "?"},
                  {"type": "principle", "q": "补虚药"}],
                 {"herb_knowledge": True, "formula_kg": False, "principle_herbs": True}, neighbors=[])
    assert out[0]["result"].startswith("甘草（补虚药）")
    assert out[1]["result"] == "该资源未开启" and out[2]["result"] == "不支持的查询类型"
    assert out[3]["result"] == "补虚药：甘草"


# ---------------------------------------------------------------------- 需要数据
@pytest.fixture(scope="module")
def env():
    from tcmskill.config import load_config
    from tcmskill.data import Resources

    cfg = load_config(str(ROOT / "configs" / "default.yaml"))
    cfg.data.input_mode = "raw_description"
    cfg.llm.provider = "mock"
    cfg.llm.cache_path = ""
    return cfg, Resources(cfg)


@needs_data
def test_leak1_plan_and_queries_do_not_read_current_gold(env, tmp_path):
    """6.3-1：揭晓前的计划（检索、先例、技能选择、抽样）和查询结果不随当前病例原方变化。"""
    from tcmskill.sets.stream import StreamRunner

    cfg, res = env
    runner = StreamRunner(cfg, res, tmp_path / "r", {"n_stream": 64, "batch": 16})
    runner.memory.add(res.get(runner.ids[16:64]))
    cases = res.get(runner.ids[:16])
    queries = [{"type": "symptom", "q": "腹痛"}, {"type": "principle", "q": "补虚药、理血药"}, {"type": "herb", "q": "甘草"}]

    def snapshot():
        plans = runner.plan(cases)
        return json.dumps([plans, [runner.kn.run(queries, runner.enabled, p["neighbors"]) for p in plans]], ensure_ascii=False, sort_keys=True)

    before = snapshot()
    saved = {c.cid: c.herbs for c in cases}
    try:
        for c in cases:
            c.herbs = ["甘草"] if c.herbs != ["甘草"] else ["人参"]
        after = snapshot()
    finally:
        for c in cases:
            c.herbs = saved[c.cid]
    assert before == after


@needs_data
def test_leak2_practice_retrieval_excludes_self_and_same_text(env):
    from tcmskill.decision import text_key
    from tcmskill.sets.principle import Categories
    from tcmskill.sets.resources import CaseLibrary

    cfg, res = env
    lib = CaseLibrary(res, Categories(res))
    train = res.get(res.splits["train"][:3000])
    lib.add(train)
    groups = {}
    for c in train:
        groups.setdefault(text_key(c.desc), []).append(c)
    probe = [g[0] for g in groups.values() if len(g) > 1][:20]
    assert probe
    for c, nb in zip(probe, lib.neighbors(probe, 10, exclude_same_text=True)):
        assert all(n["cid"] != c.cid and text_key(res.cases[n["cid"]].desc) != text_key(c.desc) for n in nb)
        assert lib.precedent(c, exclude_same_text=True) == "none"


@needs_data
def test_leak3_val_test_never_enter_library(env):
    from tcmskill.sets.principle import Categories
    from tcmskill.sets.resources import CaseLibrary

    cfg, res = env
    lib = CaseLibrary(res, Categories(res))
    for split in ("val", "test"):
        with pytest.raises(ValueError):
            lib.add(res.get(res.select(split, 3)))


@needs_data
def test_leak5_category_does_not_depend_on_herbs(env):
    """6.3-5：cat 来自描述文本的聚类；聚类输入 case_text 不含原方。"""
    from tcmskill.data import case_text

    cfg, res = env
    for c in res.get(res.splits["train"][:50]):
        saved = c.herbs
        a = case_text(c, cfg.data.input_mode)
        c.herbs = ["甘草"]
        assert case_text(c, cfg.data.input_mode) == a
        c.herbs = saved


@needs_data
def test_stream_end_to_end_resume(env, tmp_path):
    """mock 端到端：分两次跑与一次跑完结果相同（6.5）；病例库只有训练病例；设置变了拒绝续跑。"""
    from tcmskill.sets.stream import StreamRunner

    cfg, res = env
    opts = {"n_stream": 64, "batch": 16, "curate_cat_every": 3, "min_curate_cases": 3, "curate_general_every": 16,
            "min_pairs": 3, "curve_p": 0.5}
    a = StreamRunner(cfg, res, tmp_path / "a", opts)
    a.run(max_batches=2)
    StreamRunner(cfg, res, tmp_path / "a", opts).run()
    b = StreamRunner(cfg, res, tmp_path / "b", opts)
    b.run()
    sa, sb = (json.loads((tmp_path / x / "state.json").read_text()) for x in ("a", "b"))
    for st in (sa, sb):
        for c in st["curve"]:
            c.pop("cost_usd")
    assert sa == sb and sa["cursor"] == 4
    assert all(res.cases[r["cid"]].split == "train" for r in b.records)
    assert all(r.get("note") for r in b.records)                  # 单例心得已写
    assert any(k.startswith("res:") for k in sb["ledger"])         # 知识资源进账本
    assert any((tmp_path / "b" / "skills").iterdir())
    with pytest.raises(SystemExit):
        StreamRunner(cfg, res, tmp_path / "b", {**opts, "res_lookup": False})
    shutil.rmtree(tmp_path)
