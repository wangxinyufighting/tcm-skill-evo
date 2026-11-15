"""set-evolution-v8：防泄漏（指南 6.3，每条一个测试）、账本 / 整理校验 / 阈值拟合，以及 mock 端到端与续跑。"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.sets.curator import validate  # noqa: E402
from tcmskill.sets.ledger import Ledger  # noqa: E402
from tcmskill.sets.policy import fit_thresholds, k_uniform  # noqa: E402
from tcmskill.sets.principle import cat_f1, cluster_types  # noqa: E402

HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="需要 data/processed（scripts/prepare_data.py）")


# ---------------------------------------------------------------------- 纯函数
def test_ledger_stop_loss():
    led = Ledger()
    for i in range(49):
        led.pair("general", 2, f"c{i}", {"f1": 0.2, "f1_at_k": 0.2, "category_f1": 0.5}, {"f1": 0.3, "f1_at_k": 0.3, "category_f1": 0.5})
    assert not led.should_revert("general", 2, min_pairs=50)        # 配对不足 50
    led.pair("general", 2, "c49", {"f1": 0.25, "f1_at_k": 0.2, "category_f1": 0.5}, {"f1": 0.3, "f1_at_k": 0.3, "category_f1": 0.5})
    assert led.should_revert("general", 2, min_pairs=50)
    assert "v2" in led.lines("general")[0]


def test_curator_validation_checks_only_structure_length_counts():
    stats = "本类别已揭晓 40 例。\n- 型1：12 例"
    ok = "## 鉴别要点\n- 型1 共 12 例\n## 分型清单\n- x\n## 常见错误\n- y"
    assert validate("cat_3", ok, stats) == []
    assert validate("cat_3", ok.replace("12 例", "13 例"), stats) == ["counts_not_in_stats:[13]"]
    assert "structure" in validate("cat_3", "## 分型清单\n## 鉴别要点\n## 常见错误", stats)
    assert "too_long" in validate("cat_3", ok + "很" * 2000, stats)


def test_fit_thresholds_meets_budget():
    rng = np.random.default_rng(0)
    u = rng.random(400)
    f1 = np.stack([np.full(400, 0.3), 0.3 + 0.2 * u, 0.3 + 0.25 * u], 1)   # 越模糊多给越有用
    t1, t2, mk, _ = fit_thresholds(u, f1, 1.5)
    assert abs(mk - 1.5) <= 0.05 and t1 <= t2
    ks = [k_uniform(f"c{i}", 1.5) for i in range(2000)]
    assert abs(np.mean(ks) - 1.5) < 0.05


def test_cluster_types_separates_principles():
    a, b = np.array([2.0, 0, 0]), np.array([0, 0, 2.0])
    groups = cluster_types(np.stack([a, a, a, b, b]), np.ones(5), max_k=3)
    assert sorted(map(sorted, groups)) == [[0, 1, 2], [3, 4]]
    assert float(cat_f1(a, b)[0]) == 0.0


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
def test_leak1_plan_does_not_read_current_gold(env, tmp_path):
    """6.3-1：揭晓前的计划（检索、先例、模糊度、候选、技能选择）不随当前病例原方变化。"""
    from tcmskill.sets.stream import StreamRunner

    cfg, res = env
    runner = StreamRunner(cfg, res, tmp_path / "r", {"n_stream": 64, "batch": 16})
    runner.memory.add(res.get(runner.ids[16:64]))
    cases = res.get(runner.ids[:16])
    before = json.dumps(runner.plan(cases), ensure_ascii=False, sort_keys=True)
    saved = {c.cid: c.herbs for c in cases}
    try:
        for c in cases:
            c.herbs = ["甘草"] if c.herbs != ["甘草"] else ["人参"]
        after = json.dumps(runner.plan(cases), ensure_ascii=False, sort_keys=True)
    finally:
        for c in cases:
            c.herbs = saved[c.cid]
    assert before == after


@needs_data
def test_leak2_practice_retrieval_excludes_self_and_same_text(env):
    from tcmskill.decision import text_key
    from tcmskill.sets.principle import Categories
    from tcmskill.sets.uncertainty import Memory

    cfg, res = env
    mem = Memory(res, Categories(res))
    train = res.get(res.splits["train"][:3000])
    mem.add(train)
    keys = {}
    for c in train:
        keys.setdefault(text_key(c.desc), []).append(c)
    probe = [g[0] for g in keys.values() if len(g) > 1][:20]
    assert probe, "前 3000 例里应有同描述病例"
    for c, nb in zip(probe, mem.neighbors(probe, 10, exclude_same_text=True)):
        assert all(n["cid"] != c.cid and text_key(res.cases[n["cid"]].desc) != text_key(c.desc) for n in nb)
        assert mem.precedent(c, exclude_same_text=True) == "none"


@needs_data
def test_leak3_val_test_never_enter_memory(env):
    from tcmskill.sets.principle import Categories
    from tcmskill.sets.uncertainty import Memory

    cfg, res = env
    mem = Memory(res, Categories(res))
    with pytest.raises(ValueError):
        mem.add(res.get(res.select("val", 3)))
    with pytest.raises(ValueError):
        mem.add(res.get(res.select("test", 3)))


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
def test_stream_end_to_end_resume_and_threshold_source(env, tmp_path):
    """mock 端到端：分两次跑与一次跑完结果相同（6.5）；阈值只在已揭晓的数据流记录上拟合（6.3-4）；库里只有训练病例。"""
    from tcmskill.sets.stream import StreamRunner

    cfg, res = env
    opts = {"n_stream": 64, "batch": 16, "curate_cat_every": 3, "min_curate_cases": 3, "curate_general_every": 16,
            "fit_after": 16, "min_pairs": 3}
    a = StreamRunner(cfg, res, tmp_path / "a", opts)
    a.run(max_batches=2)
    a = StreamRunner(cfg, res, tmp_path / "a", opts)   # 续跑
    a.run()
    b = StreamRunner(cfg, res, tmp_path / "b", opts)
    b.run()
    sa = json.loads((tmp_path / "a" / "state.json").read_text())
    sb = json.loads((tmp_path / "b" / "state.json").read_text())
    for st in (sa, sb):
        for c in st["curve"]:
            c.pop("cost_usd")
    assert sa == sb and sa["cursor"] == 4
    assert all(res.cases[r["cid"]].split == "train" for r in b.records)
    fit = fit_thresholds([r["u"]["dispersion"] for r in b.records], [r["f1_at"] for r in b.records], 1.5)
    assert sb["thresholds"] == [fit[0], fit[1]]
    assert any((tmp_path / "b" / "skills").iterdir())
    with pytest.raises(SystemExit):
        StreamRunner(cfg, res, tmp_path / "b", {**opts, "budget": 2.0})   # 设置变了拒绝续跑
    shutil.rmtree(tmp_path)
