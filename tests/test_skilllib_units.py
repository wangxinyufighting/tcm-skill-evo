"""skill-library-v9.3 纯函数测试：category F1、交卷指标、8 个位置的分配、读题排序清理、四种入库操作、三项程序校验、战绩、图谱禁用文件。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.skilllib.blocks import split_block  # noqa: E402
from tcmskill.skilllib.card import (  # noqa: E402
    Library,
    fields_from_json,
    quoted_terms,
    retrieval_skill_violations,
)
from tcmskill.skilllib.kb import PTMKnowledge, diagnose_contrast  # noqa: E402
from tcmskill.skilllib.kg import FORBIDDEN, KG, read_kg_file  # noqa: E402
from tcmskill.skilllib.organize import fix_candidates  # noqa: E402
from tcmskill.skilllib.reader import parse_plan  # noqa: E402
from tcmskill.skilllib.review import (  # noqa: E402
    apply_review,
    normalize_op,
    update_records,
    validate,
)
from tcmskill.skilllib.rollout import allocate  # noqa: E402
from tcmskill.skilllib.scoring import (  # noqa: E402
    bucket_solutions,
    category_f1,
    competition_ranks,
    compute_utility,
    merged_ranking,
    multi,
    score,
    submit_metrics,
)

CATS = {"半夏": {"化痰药"}, "陈皮": {"理气药"}, "茯苓": {"利水渗湿药"}, "甘草": {"补虚药"},
        "人参": {"补虚药"}, "黄芪": {"补虚药"}, "麻黄": {"解表药", "平喘药"}}
HI = SimpleNamespace(categories=lambda h: CATS.get(h, set()), same_category=lambda a, b: bool(CATS.get(a, set()) & CATS.get(b, set())))
LEX = SimpleNamespace(normalize_list=lambda names: (list(dict.fromkeys(names)), []), labels=list(CATS))


def fake_res(cases):
    return SimpleNamespace(herb_info=HI, lexicon=LEX, incompat=SimpleNamespace(violations=lambda h: []),
                           cases={c.cid: c for c in cases}, text=lambda c: c.desc)


def case(cid, desc, herbs):
    return SimpleNamespace(cid=cid, desc=desc, herbs=list(herbs), symptoms=[])


def card_json(title, when, groups, unexplained=(), principle="燥湿化痰"):
    return {"标题": title, "何时想到它": when, "我怎么想的": "先辨外感内伤", "立法": principle,
            "组方": [{"药": list(g), "作用": "核心"} for g in groups], "变化": [], "容易错在哪": "—",
            "说不清的": list(unexplained), "关键表现": ["咳嗽"], "证": "痰湿", "治法": principle, "模糊": False}


# ---------------------------------------------------------------------- 评分
def test_category_f1_hand_examples():
    assert category_f1(["半夏", "陈皮"], ["半夏", "陈皮"], HI) == pytest.approx(1.0)
    # 人参与甘草同属补虚药：药物不同、治法层面完全相同
    assert category_f1(["人参"], ["甘草"], HI) == pytest.approx(1.0)
    # 麻黄权重平分给解表、平喘；原方只有平喘 1：2·min 之和 = 2·0.5 / (1 + 1)
    assert category_f1(["麻黄"], ["X"], SimpleNamespace(categories=lambda h: {"平喘药"} if h == "X" else CATS.get(h, set()))) \
        == pytest.approx(0.5)
    # 无类别的药归入「未分类」
    assert category_f1(["未知药"], ["另一个未知药"], HI) == pytest.approx(1.0)
    assert category_f1(["半夏"], ["茯苓"], HI) == pytest.approx(0.0)


def test_merged_ranking_and_multi():
    rxs = [["甘草", "半夏", "陈皮"], ["半夏", "茯苓"], ["人参", "半夏", "甘草"]]
    # 半夏 3 张；甘草 2 张（最靠前位置 0）；陈皮、茯苓、人参各 1 张，按最靠前位置
    assert merged_ranking(rxs) == ["半夏", "甘草", "人参", "茯苓", "陈皮"]
    res = fake_res([])
    m = multi(rxs, ["半夏", "茯苓"], res)
    assert m["f1@k"] == pytest.approx(1.0) and m["n_out"] == 3
    assert competition_ranks([0.5, 0.9, 0.5, 0.1]) == [2, 1, 2, 4]


def test_submit_metrics_use_first_execution_in_ranking_order():
    res = fake_res([])
    gold = ["半夏", "陈皮"]
    first = {"S5": ["人参"], "S0": ["半夏"], "D1": ["半夏", "陈皮"], "D2": ["茯苓"]}
    m = submit_metrics(["S5", "S0", "D1", "D2"], first, 2, gold, res)
    assert m["f1@1"] == 0.0 and m["f1@out"] == pytest.approx(2 / 3) and m["f1@3"] == pytest.approx(1.0)
    assert m["n_out"] == 2


# ---------------------------------------------------------------------- 8 个位置的分配
def lib_with(principles):
    lib = Library()
    for i, p in enumerate(principles):
        lib.add(fields_from_json(card_json(f"卡{i}", "—", [["半夏"]], principle=p), LEX), [f"c{i}"], 0)
    return lib


def ids(slots):
    return [(s["id"], s["sample"]) for s in slots]


def test_allocation_empty_library_only_s0_drafts_and_resamples():
    lib = Library()
    slots = allocate(["S0"], ["S0"], 8, lib)
    assert ids(slots) == [("S0", k) for k in range(8)] and slots[1]["resample"] and not slots[0]["resample"]
    slots = allocate(["S0"], ["D1", "S0"], 8, lib)
    assert ids(slots) == [("S0", 0), ("D1", 0), ("D1", 1), ("S0", 1), ("D1", 2), ("S0", 2), ("D1", 3), ("S0", 3)]
    assert [s["kind"] for s in slots[:2]] == ["种子", "临时"] and [s["位置"] for s in slots] == list(range(1, 9))


def test_allocation_few_and_many_applicable():
    lib = lib_with([f"治法{i}" for i in range(10)])           # S3..S12
    few = allocate(["S0"], ["S5", "D1", "S0"], 8, lib)
    assert ids(few) == [("S0", 0), ("S5", 0), ("D1", 0), ("S5", 1), ("D1", 1), ("S0", 1), ("S5", 2), ("D1", 2)]
    many = allocate(["S0"], [f"S{i}" for i in range(3, 13)] + ["S0"], 8, lib)
    assert ids(many) == [("S0", 0)] + [(f"S{i}", 0) for i in range(3, 10)]
    assert ids(allocate(["S0"], ["S3", "S0"], 4, lib)) == [("S0", 0), ("S3", 0), ("S3", 1), ("S0", 1)]
    with pytest.raises(ValueError):
        allocate(["S0"], ["S0"], 3, lib)

def test_allocation_never_drops_similar_ideas():
    lib = lib_with(["燥湿化痰", "燥湿化痰"])                 # 治法完全相同的两张卡
    slots = allocate(["S0"], ["S3", "S4", "S0"], 8, lib)
    assert ("S3", 0) in ids(slots) and ("S4", 0) in ids(slots)


def plan_result(d):
    return SimpleNamespace(ok=True, data=d, error=None, request_failed=False, text="")


def test_parse_plan_cleans_ranking():
    retr = {"seeds": ["S0"], "candidates": ["S5", "S6", "S7"]}
    d = {"技能判断": [{"技能": "S5", "适用": True}, {"技能": "S6", "适用": False}],
         "临时思路": [{"编号": "D1", "治法": "宣肺"}, {"编号": "D1", "治法": "清热"},
                      {"编号": "D3", "治法": "以最相似医案为底加减", "选方用药": "照抄相似医案"}],
         "排序": ["S5", "S6", "S7", "S9", "D1", "S5", "D3", "D2"], "输出张数": 7}
    p = parse_plan(plan_result(d), retr, 3)
    assert [x["编号"] for x in p["临时思路"]] == ["D1", "D2"]
    assert p["排序"] == ["S5", "D1", "D2", "S0"]                        # 漏掉的基准 S0 补在末尾，检索型思路 D3 被剔除
    assert "D3" in p["剔除"] and p["补入种子"] == ["S0"]
    assert p["输出张数"] == 3
    empty = parse_plan(plan_result({"临时思路": [], "排序": [], "输出张数": "x"}), retr, 3)
    assert empty["排序"] == ["S0"] and empty["临时思路"] == [] and empty["输出张数"] == 1
    no_drafts = parse_plan(plan_result(d), retr, 3, allow_drafts=False)
    assert no_drafts["临时思路"] == [] and "D1" not in no_drafts["排序"]

# ---------------------------------------------------------------------- 程序校验
def test_validation_three_checks_and_variants():
    c = case("c1", "咳嗽痰多色白，胸闷", ["半夏", "陈皮", "茯苓", "甘草"])
    res = fake_res([c])
    ok = fields_from_json(card_json("t", "咳嗽而“痰多”“色白”", [["半夏", "陈皮"], ["茯苓"]], ["甘草"]), LEX)
    assert validate(ok, ["c1"], c, res, 900, new_card=True) == []
    bad_quote = fields_from_json(card_json("t", "见“痰黄”", [["半夏", "陈皮", "茯苓"]], ["甘草"]), LEX)
    assert any("痰黄" in e for e in validate(bad_quote, ["c1"], c, res, 900, True))
    bad_core = fields_from_json(card_json("t", "—", [["半夏", "人参"]], ["陈皮", "茯苓", "甘草"]), LEX)
    assert any("人参" in e for e in validate(bad_core, ["c1"], c, res, 900, True))
    overlap = fields_from_json(card_json("t", "—", [["半夏", "陈皮", "茯苓", "甘草"]], ["甘草"]), LEX)
    assert any("同时出现" in e for e in validate(overlap, ["c1"], c, res, 900, True))
    uncovered = fields_from_json(card_json("t", "—", [["半夏"]]), LEX)
    assert any("没有覆盖" in e for e in validate(uncovered, ["c1"], c, res, 900, True))
    assert validate(uncovered, ["c1"], c, res, 900, new_card=False) == []    # 并入 / 修订不要求覆盖
    with_var = card_json("t", "—", [["半夏", "陈皮"]], ["甘草"])
    with_var["变化"] = [{"情形": "脾虚", "加减": "加茯苓", "药": ["茯苓"], "来源": "c1"}]
    f = fields_from_json(with_var, LEX)
    assert f["variant_herbs"] == ["茯苓"] and validate(f, ["c1"], c, res, 900, True) == []   # 变化里的药计入覆盖
    with_var["变化"][0]["药"] = ["黄芪"]
    assert any("「变化」中的 黄芪" in e for e in validate(fields_from_json(with_var, LEX), ["c1"], c, res, 900, True))
    assert any("超过上限" in e for e in validate(ok, ["c1"], c, res, 20, True))
    retrieval_card = fields_from_json(card_json("以最相似医案为底加减", "病例库里有相似医案时", [["半夏", "陈皮"], ["茯苓"]], ["甘草"]), LEX)
    assert any("纯粹的中医看病思路" in e for e in validate(retrieval_card, ["c1"], c, res, 900, True))
    assert retrieval_skill_violations("照抄最相似医案或沿用先例")
    assert quoted_terms("见「痰多」与\"胸闷\"") == ["痰多", "胸闷"]


def test_seed_cards_are_fixed():
    lib = Library()
    assert [c.id for c in lib.cards.values() if c.is_seed] == ["S0"] and lib.next_id == 3
    with pytest.raises(ValueError):
        lib.rewrite("S0", {"title": "x"}, 1)
    lib.set_status("S0", "存疑", 1)
    assert lib.cards["S0"].status == "正常"
    for _ in range(6):
        lib.add_record("S0", ["c", 0.1, 0.1, 1, 0.0, 8, 3, 0.0])
    assert fix_candidates(lib, 5, 10) == []                                   # 种子卡不参与复习
    assert lib.retrieve("任何", [], 5, 0.2, 0.5) == [] if lib.vec else True     # 不参与检索（无向量器时跳过）

# ---------------------------------------------------------------------- 入库操作
def review_out(op, target, card, links=(), errors=()):
    return {"data": {"入库": {"操作": op, "目标技能": target, "理由": "r"}, "技能卡": card,
                     "鉴别": [{"技能": t, "关系": rel, "区分办法": "看痰色"} for t, rel in links]},
            "attempts": [{"ok": not errors, "errors": list(errors), "op": op, "target": target, "note": ""}]}


def test_four_operations_and_degradation():
    c1, c2 = case("c1", "咳嗽痰多", ["半夏", "陈皮"]), case("c2", "咳嗽痰黄", ["黄芩", "半夏"])
    res = fake_res([c1, c2])
    lib = Library()
    a = apply_review(lib, review_out("新增", None, card_json("湿痰", "—", [["半夏", "陈皮"]])), c1, 1, res)
    assert a["op"] == "新增" and a["card"] == "S3" and lib.cards["S3"].sources == ["c1"] and lib.cards["S3"].kind == "学到"
    a = apply_review(lib, review_out("并入", "S3", card_json("湿痰（并入）", "—", [["半夏"]])), c2, 2, res)
    assert a["card"] == "S3" and lib.cards["S3"].version == 2 and lib.cards["S3"].sources == ["c1", "c2"]
    assert lib.cards["S3"].history[0]["title"] == "湿痰"
    apply_review(lib, review_out("修订", "S3", card_json("湿痰（修订）", "—", [["半夏"]])), c2, 3, res)
    assert lib.cards["S3"].version == 3
    a = apply_review(lib, review_out("建立鉴别", "S3", card_json("痰热", "—", [["黄芩"]], ["半夏"]), links=[("S3", "鉴别")]), c2, 4, res)
    assert a["card"] == "S4" and ["S3", "鉴别", "看痰色"] in lib.cards["S4"].links and lib.cards["S3"].links[0][:2] == ["S4", "鉴别"]
    a = apply_review(lib, review_out("并入", "S99", card_json("新思路", "—", [["黄芩"]], ["半夏"])), c2, 5, res)
    assert a["op"] == "新增" and a["card"] == "S5" and "不存在" in a["note"]
    a = apply_review(lib, review_out("修订", "S0", card_json("改种子", "—", [["黄芩"]], ["半夏"])), c2, 6, res)
    assert a["op"] == "新增" and a["card"] == "S6" and "种子卡" in a["note"] and lib.cards["S0"].version == 1
    assert normalize_op({"入库": {"操作": "并入", "目标技能": "s0"}}, lib)[0] == "新增"
    a = apply_review(lib, review_out("新增", None, card_json("x", "—", [["人参"]]), errors=["e"]), c1, 7, res)
    assert lib.cards[a["card"]].needs_fix and lib.cards[a["card"]].fix_errors == ["e"]


def test_records_average_spread_rank_plan_rank_diff_s0():
    lib = lib_with(["燥湿化痰"])                                 # S3
    sols = [{"id": "S0", "sample": 0}, {"id": "S3", "sample": 0}, {"id": "D1", "sample": 0},
            {"id": "S3", "sample": 1}, {"id": "S0", "sample": 1}]
    scores = [{"f1": 0.4, "category_f1": 0.5}, {"f1": 0.6, "category_f1": 0.7}, {"f1": 0.9, "category_f1": 0.9},
              {"f1": 0.2, "category_f1": 0.3}, {"f1": 0.2, "category_f1": 0.5}]
    update_records(lib, "c9", sols, scores, ["D1", "S3", "S0"])
    s3, s0 = lib.cards["S3"].record[0], lib.cards["S0"].record[0]
    assert s3 == ["c9", pytest.approx(0.4), pytest.approx(0.5), 2, pytest.approx(0.4), 2, 2, pytest.approx(0.1)]
    assert s0 == ["c9", pytest.approx(0.3), pytest.approx(0.5), 2, pytest.approx(0.2), 3, 3, 0.0]
    assert all(not c.record for c in lib.cards.values() if c.id not in ("S0", "S3"))      # 临时思路不记战绩
    assert lib.cards["S3"].mean_delta() == pytest.approx(0.1)


# ---------------------------------------------------------------------- 图谱（指南 19.5）
def write_kg(d):
    (d / "entitymapping.txt").write_text("咳嗽\t1\n痰多\t3\n半夏\t445\n痰湿阻肺证\t1295\n燥湿化痰\t3054\n胸闷\t4\n燥湿化痰理气\t9001\n",
                                         encoding="utf-8")
    (d / "relationmapping.txt").write_text("证候\t1\n症状\t2\n治法\t3\n中药\t4\n功能\t5\n", encoding="utf-8")
    (d / "kg_final_two_hop.txt").write_text("1 1 1295\n3 1 1295\n1295 3 3054\n1295 2 4\n1295 4 445\n445 5 9001\n",
                                            encoding="utf-8")


def test_kg_loader_refuses_forbidden_files(tmp_path, monkeypatch):
    write_kg(tmp_path)
    for name in FORBIDDEN:
        (tmp_path / name).write_text("1 2\n", encoding="utf-8")
        with pytest.raises(ValueError):
            read_kg_file(tmp_path / name)
    with pytest.raises(ValueError):
        read_kg_file(tmp_path / "anything_else.txt")
    read = []
    orig = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (read.append(self.name), orig(self, *a, **k))[1])
    kg = KG(tmp_path)
    assert sorted(read) == ["entitymapping.txt", "kg_final_two_hop.txt", "relationmapping.txt"]
    c = kg.candidates("咳嗽痰多，胸闷", 10, 8, 6)
    assert c["描述中的症状"] == ["咳嗽", "痰多", "胸闷"]
    assert c["候选证"][0]["证"] == "痰湿阻肺证" and c["候选证"][0]["治法"] == ["燥湿化痰"] and c["候选证"][0]["表现"] == ["胸闷"]
    assert kg.herb_desc("半夏") == {"功能": ["燥湿化痰理气"]}


# ---------------------------------------------------------------------- 多维评分、好坏分池与知识归因诊断
def test_good_bad_bucketing_noise_filter_and_kb_diagnosis():
    c = case("c1", "咳嗽痰多，胸闷，无腹痛", ["半夏", "陈皮", "茯苓", "甘草"])
    res = fake_res([c])
    kb = PTMKnowledge({"半夏": {"咳嗽", "痰多"}, "陈皮": {"胸闷", "痰多"}, "茯苓": {"痰多"}, "麻黄": {"咳嗽", "腹痛"}})
    assert kb.case_symptoms(c.desc) == ["咳嗽", "痰多", "胸闷"]                # "无腹痛" 被否定过滤

    gold = c.herbs
    sols = [
        {"位置": 1, "id": "S3", "kind": "技能", "sample": 0, "label": "技能 S3", "药物": ["半夏", "陈皮", "茯苓", "甘草"]},
        {"位置": 2, "id": "S3", "kind": "技能", "sample": 1, "label": "技能 S3", "药物": ["半夏", "陈皮", "茯苓"]},       # 仅差 1 味药 → noise
        {"位置": 3, "id": "D1", "kind": "临时", "sample": 0, "label": "临时 D1", "药物": ["半夏", "人参"]},               # 同有补虚/化痰但缺主药 → Type-B
        {"位置": 4, "id": "S4", "kind": "技能", "sample": 0, "label": "技能 S4", "药物": ["麻黄"]},                       # 治法完全偏离 → Type-A
    ]
    scores = [score(s["药物"], gold, res, kb=kb, case_text=c.desc) for s in sols]
    assert scores[0]["utility"] == pytest.approx(1.0)
    assert scores[0]["symptom_coverage"] == pytest.approx(1.0)

    b = bucket_solutions(sols, scores, gold, res)
    assert [g["位置"] for g in b["good"]] == [1]
    assert [n["位置"] for n in b["noise"]] == [2] and b["noise"][0]["failure_type"] == "单味药随机波动"
    bad_by_pos = {x["位置"]: x for x in b["bad"]}
    assert set(bad_by_pos) == {3, 4}
    assert bad_by_pos[4]["failure_type"] == "辨证/治法方向偏离"
    assert bad_by_pos[3]["failure_type"] == "治法相近但主药/加减失准"
    assert b["failed_skills"] == ["S4"] and b["contrastive"] is True

    # 同分知识 tie-break：两方 F1/Soft-F1/Cat-F1 完全相同，但一方有药症知识支持、一方无
    s_a = {"位置": 1, "id": "D1", "kind": "临时", "sample": 0, "label": "D1", "药物": ["半夏", "人参"]}   # 人参替代甘草(同属补虚)
    s_b = {"位置": 2, "id": "D2", "kind": "临时", "sample": 0, "label": "D2", "药物": ["甘草", "黄芪"]}   # 均无咳嗽/痰多药症支持
    sc_a = score(s_a["药物"], ["半夏", "甘草"], res, kb=kb, case_text=c.desc)
    sc_b = score(s_b["药物"], ["半夏", "甘草"], res, kb=kb, case_text=c.desc)
    # 让二者 f1/soft_f1/cat_f1 相同，仅药症支持度不同
    sc_b.update({"f1": sc_a["f1"], "soft_f1": sc_a["soft_f1"], "category_f1": sc_a["category_f1"],
                 "utility": compute_utility(sc_a["f1"], sc_a["soft_f1"], sc_a["category_f1"])})
    tb = bucket_solutions([s_a, s_b], [sc_a, sc_b], ["半夏", "甘草"], res)
    assert [g["位置"] for g in tb["good"]] == [1]
    assert [x["位置"] for x in tb["bad"]] == [2] and tb["bad"][0]["failure_type"] == "同分但药症知识支持不足"

    diag = diagnose_contrast(c.desc, gold, b["good"], b["bad"], res, kb=kb)
    assert "半夏" in diag["winner_hits"] and "麻黄" in diag["bad_false_positives"]
    assert "原方治法功效构成" in diag["text"] and "坏方误加的偏离药" in diag["text"]


def test_optimizations_draft_cap_top1_guard_version_records_and_fail_quotes():
    # 1. 临时思路数量上限 max_drafts=3，且交卷第 1 位（排序[0]）优先从非负战绩技能卡或 S0 中选
    lib = lib_with(["宣肺化痰", "温肺化饮"])  # S3, S4
    # 给 S3 记负战绩，S4 记正战绩
    lib.add_record("S3", ["c1", 0.1, 0.1, 1, 0.0, 4, 1, -0.25])
    lib.add_record("S4", ["c1", 0.5, 0.5, 1, 0.0, 1, 2, +0.15])
    retr = {"seeds": ["S0"], "candidates": ["S3", "S4"]}
    raw_plan = {
        "技能判断": [{"技能": "S3", "适用": True}, {"技能": "S4", "适用": True}],
        "临时思路": [{"编号": f"D{i}", "治法": f"探索{i}"} for i in range(1, 6)],  # 5 条临时思路
        "排序": ["S0", "D1", "S3", "S4", "D2", "D3", "D4", "D5"],
        "输出张数": 3,
    }
    p = parse_plan(plan_result(raw_plan), retr, 3, max_drafts=3, lib=lib)
    assert [x["编号"] for x in p["临时思路"]] == ["D1", "D2", "D3"]
    assert "D4" in p["剔除"] and "D5" in p["剔除"]
    # 即使原排序把 S0 或 D1 放在前面，只要有适用的非负战绩技能卡 S4（Tier 2），S4 优先提至交卷首位（排序[0]）超越 S0
    assert p["排序"][0] == "S4" and p["排序"][1] == "S0"
    # 若没有任何非负战绩技能卡适用（只有负战绩 S3 和临时思路 D1），则由 S0（Tier 1）排在 D1 前面把守首位
    p_fallback = parse_plan(
        plan_result({"技能判断": [{"技能": "S3", "适用": True}], "临时思路": [{"编号": "D1", "治法": "探索"}], "排序": ["D1", "S3", "S0"]}),
        retr, 3, max_drafts=3, lib=lib,
    )
    assert p_fallback["排序"][0] == "S0" and p_fallback["排序"][1] == "D1"

    # 2. 卡片改写升级版本后，只按当前版本的新战绩判断是否需要再次 fix
    assert fix_candidates(lib, min_uses=1, cap=10) == ["S3"]
    c1 = case("c1", "咳嗽痰多色白", ["半夏", "陈皮"])
    c_fail = case("c2", "上气喘满，停食发烧", ["麻黄", "甘草"])
    res = fake_res([c1, c_fail])
    rewritten = fields_from_json(
        card_json("改写S3", "见“咳嗽痰多色白”，若见“停食发烧”则不用", [["半夏", "陈皮"]]), LEX
    )
    # 3. 定期复习 organize_fix 校验：允许在「何时想到它」引用失败反例 c2 的排除词，但组方药仍须出自正例 c1
    assert validate(rewritten, ["c1"], None, res, 900, new_card=False) != []
    assert validate(rewritten, ["c1"], None, res, 900, new_card=False, extra_quote_cids=["c2"]) == []
    lib.rewrite("S3", rewritten, step=20, reason="复习改写")
    assert lib.cards["S3"].version == 2 and lib.cards["S3"].version_uses() == 0
    # 刚改写完、新版本尚未使用时不再因为旧版本负战绩被重复拉入 fix_candidates
    assert fix_candidates(lib, min_uses=1, cap=10) == []
    # 新版本使用后跑出正战绩，依然不进 fix_candidates
    lib.add_record("S3", ["c3", 0.45, 0.5, 1, 0.0, 1, 1, +0.10])
    assert lib.cards["S3"].version_uses() == 1
    assert lib.cards["S3"].mean_delta(current_version_only=True) == pytest.approx(0.10)
    assert fix_candidates(lib, min_uses=1, cap=10) == []

    # 4. 防止异证失败反例在「修订」时夺舍旧卡核心药组：自动转为「建立鉴别」保留原卡并连鉴别边
    c_ped = case("c_ped", "停食发烧，惊风内热", ["山楂", "神曲", "钩藤"])
    res2 = fake_res([c1, c_ped])
    hijack_card = card_json("食积惊风", "见“停食发烧”", [["山楂", "神曲", "钩藤"]])
    ap = apply_review(
        lib,
        review_out("修订", "S3", hijack_card),
        c_ped,
        step=21,
        res=res2,
        buckets={"failed_skills": ["S3"]},
    )
    assert ap["op"] == "建立鉴别" and ap["card"] != "S3"
    assert lib.cards["S3"].core_herbs == ["半夏", "陈皮"]  # S3 原卡核心药组未被夺舍
    assert any(lk[0] == "S3" for lk in lib.cards[ap["card"]].links)
    # 5. 全科全量块（words=[]）与单病类块切分
    c_a = case("tr1", "咳嗽痰多", ["半夏"])
    c_b = case("tr2", "腹痛泄泻", ["黄连"])
    res_blk = SimpleNamespace(
        cases={"tr1": c_a, "tr2": c_b},
        text=lambda x: x.desc,
        splits={"stream_random": ["tr1", "tr2"], "val": []},
        select=lambda s: [],
    )
    assert split_block(res_blk, [])["stream"] == ["tr1", "tr2"]
    assert split_block(res_blk, ["腹痛"])["stream"] == ["tr2"]
    # 6. 手术 3 校验：多味药原方禁止只写 1 味孤药把其余药全塞进「说不清的」；单味药偏方不单独新建碎片卡
    c_multi = case("cm", "咳嗽痰多色白", ["半夏", "陈皮", "茯苓", "甘草"])
    res_m = fake_res([c_multi])
    lazy_single = fields_from_json(card_json("懒卡", "见“咳嗽”", [["半夏"]], ["陈皮", "茯苓", "甘草"]), LEX)
    assert any("不得少于 2 味" in e for e in validate(lazy_single, ["cm"], c_multi, res_m, 900, new_card=True))
    # 已锚定原文主症词时，允许在「何时想到它」中引用该卡自身的证候/治法术语
    syn_quote = fields_from_json(card_json("痰湿卡", "见“咳嗽”属“痰湿”时", [["半夏", "陈皮"]], ["茯苓", "甘草"]), LEX)
    assert validate(syn_quote, ["cm"], c_multi, res_m, 900, new_card=True) == []
    # 单味药极简方不单独新建技能卡
    c_one = case("c_one", "久咳咯血", ["白及"])
    res_one = fake_res([c_one])
    ap_one = apply_review(lib, review_out("新增", None, card_json("单方", "见“久咳”", [["白及"]])), c_one, step=30, res=res_one)
    assert ap_one["op"] is None and ap_one["card"] is None and "单味药" in ap_one["note"]
