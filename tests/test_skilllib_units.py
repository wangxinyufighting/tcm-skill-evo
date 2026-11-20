"""skill-library-v9.3 纯函数测试：category F1、交卷指标、8 个位置的分配、读题排序清理、四种入库操作、三项程序校验、战绩、图谱禁用文件。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.skilllib.card import Library, fields_from_json, quoted_terms
from tcmskill.skilllib.kg import FORBIDDEN, KG, read_kg_file
from tcmskill.skilllib.organize import fix_candidates
from tcmskill.skilllib.reader import parse_plan
from tcmskill.skilllib.review import (
    apply_review,
    normalize_op,
    update_records,
    validate,
)
from tcmskill.skilllib.rollout import allocate
from tcmskill.skilllib.scoring import (
    category_f1,
    competition_ranks,
    merged_ranking,
    multi,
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
    first = {"S5": ["人参"], "S0": ["半夏"], "D1": ["半夏", "陈皮"], "S1": ["茯苓"]}
    m = submit_metrics(["S5", "S0", "D1", "S1"], first, 2, gold, res)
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
    few = allocate(["S0", "S1"], ["S5", "S0", "S1"], 8, lib)
    assert ids(few) == [("S0", 0), ("S1", 0), ("S5", 0), ("S5", 1), ("S0", 1), ("S1", 1), ("S5", 2), ("S0", 2)]
    many = allocate(["S0", "S1", "S2"], [f"S{i}" for i in range(3, 13)] + ["S0", "S1", "S2"], 8, lib)
    assert ids(many) == [("S0", 0), ("S1", 0), ("S2", 0)] + [(f"S{i}", 0) for i in range(3, 8)]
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
    retr = {"seeds": ["S0", "S1"], "candidates": ["S5", "S6", "S7"]}
    d = {"技能判断": [{"技能": "S5", "适用": True}, {"技能": "S6", "适用": False}],
         "临时思路": [{"编号": "D1", "治法": "宣肺"}, {"编号": "D1", "治法": "清热"}],
         "排序": ["S5", "S6", "S7", "S9", "D1", "S5", "S2", "D2"], "输出张数": 7}
    p = parse_plan(plan_result(d), retr, 3)
    assert [x["编号"] for x in p["临时思路"]] == ["D1", "D2"]
    assert p["排序"] == ["S5", "D1", "D2", "S0", "S1"]                  # 漏掉的种子卡补在末尾
    assert p["剔除"] == ["S6", "S7", "S9", "S5", "S2"] and p["补入种子"] == ["S0", "S1"]
    assert p["输出张数"] == 3
    empty = parse_plan(plan_result({"临时思路": [], "排序": [], "输出张数": "x"}), retr, 3)
    assert empty["排序"] == ["S0", "S1"] and empty["临时思路"] == [] and empty["输出张数"] == 1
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
    assert quoted_terms("见「痰多」与\"胸闷\"") == ["痰多", "胸闷"]


def test_seed_cards_are_fixed():
    lib = Library()
    assert [c.id for c in lib.cards.values() if c.is_seed] == ["S0", "S1", "S2"] and lib.next_id == 3
    with pytest.raises(ValueError):
        lib.rewrite("S0", {"title": "x"}, 1)
    lib.set_status("S1", "存疑", 1)
    assert lib.cards["S1"].status == "正常"
    for _ in range(6):
        lib.add_record("S1", ["c", 0.1, 0.1, 1, 0.0, 8, 3, -0.5])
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
    assert normalize_op({"入库": {"操作": "并入", "目标技能": "s1"}}, lib)[0] == "新增"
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
