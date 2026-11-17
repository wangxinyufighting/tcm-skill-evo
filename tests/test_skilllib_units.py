"""skill-library-v9 纯函数测试：category F1、多方合并排序、8 路分配、四种入库操作、三项程序校验、图谱禁用文件。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcmskill.skilllib.card import Library, fields_from_json, quoted_terms  # noqa: E402
from tcmskill.skilllib.kg import FORBIDDEN, KG, read_kg_file  # noqa: E402
from tcmskill.skilllib.review import (  # noqa: E402
    apply_review,
    normalize_op,
    update_records,
    validate,
)
from tcmskill.skilllib.rollout import (  # noqa: E402
    fill_hypotheses,
    layout,
    n_hypothesis_slots,
    pick_distinct_skills,
)
from tcmskill.skilllib.scoring import (  # noqa: E402
    category_f1,
    competition_ranks,
    merged_ranking,
    multi,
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


# ---------------------------------------------------------------------- 8 路分配
def lib_with(principles):
    lib = Library()
    for i, p in enumerate(principles):
        lib.add(fields_from_json(card_json(f"卡{i}", "—", [["半夏"]], principle=p), LEX), [f"c{i}"], 0)
    return lib


def test_allocation_empty_library():
    slots = layout(8, has_cases=False, skill_ids=[])
    assert [s["type"] for s in slots] == ["自主"] + ["假设"] * 6 + ["部署"]
    assert [s["路"] for s in slots] == list(range(1, 9))
    fill_hypotheses(slots, [{"证": "a", "治法": "宣肺散寒", "依据": ""}], Library(), 0.5)
    hyps = [s["hyp"] for s in slots if s["type"] == "假设"]
    assert hyps[0]["治法"] == "宣肺散寒" and all(h.get("另一种") for h in hyps[1:])


def test_allocation_fewer_than_three_skills():
    lib = lib_with(["燥湿化痰", "燥湿化痰理气", "清肺化痰"])   # 前两条治法相近
    ids = pick_distinct_skills(lib, ["S1", "S2", "S3"], 3, 0.5)
    assert ids == ["S1", "S3"]
    slots = layout(8, has_cases=True, skill_ids=ids)
    assert [s["type"] for s in slots] == ["自主", "医案", "技能", "技能", "假设", "假设", "假设", "部署"]
    assert n_hypothesis_slots(slots) == 3
    # 与技能路治法相近的假设被跳过
    fill_hypotheses(slots, [{"证": "", "治法": "燥湿化痰", "依据": ""}, {"证": "", "治法": "疏肝理气", "依据": ""}], lib, 0.5)
    assert [s["hyp"].get("治法") for s in slots if s["type"] == "假设"][:1] == ["疏肝理气"]


def test_allocation_enough_skills_and_ablations():
    lib = lib_with(["燥湿化痰", "疏肝理气", "健脾益气", "活血化瘀"])
    ids = pick_distinct_skills(lib, ["S1", "S2", "S3", "S4"], 3, 0.5)
    slots = layout(8, has_cases=True, skill_ids=ids)
    assert [s["type"] for s in slots] == ["自主", "医案", "技能", "技能", "技能", "假设", "假设", "部署"]
    assert [s["type"] for s in layout(4, True, ids[:1])] == ["自主", "医案", "技能", "部署"]
    assert [s["type"] for s in layout(1, True, ids)] == ["部署"]


# ---------------------------------------------------------------------- 程序校验
def test_validation_three_checks():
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
    assert any("超过上限" in e for e in validate(ok, ["c1"], c, res, 20, True))
    assert quoted_terms("见「痰多」与\"胸闷\"") == ["痰多", "胸闷"]


# ---------------------------------------------------------------------- 入库操作
def review_out(op, target, card, links=(), errors=()):
    return {"data": {"入库": {"操作": op, "目标技能": target, "理由": "r"}, "技能卡": card,
                     "鉴别": [{"技能": t, "关系": rel, "区分办法": "看痰色"} for t, rel in links]},
            "attempts": [{"ok": not errors, "errors": list(errors), "op": op, "target": target, "note": ""}]}


def test_four_operations_and_missing_target():
    c1, c2 = case("c1", "咳嗽痰多", ["半夏", "陈皮"]), case("c2", "咳嗽痰黄", ["黄芩", "半夏"])
    res = fake_res([c1, c2])
    lib = Library()
    a = apply_review(lib, review_out("新增", None, card_json("湿痰", "—", [["半夏", "陈皮"]])), c1, 1, res)
    assert a["op"] == "新增" and lib.cards["S1"].sources == ["c1"]
    a = apply_review(lib, review_out("并入", "S1", card_json("湿痰（并入）", "—", [["半夏"]])), c2, 2, res)
    assert a["card"] == "S1" and lib.cards["S1"].version == 2 and lib.cards["S1"].sources == ["c1", "c2"]
    assert lib.cards["S1"].history[0]["title"] == "湿痰" and len(lib.cards) == 1
    a = apply_review(lib, review_out("修订", "S1", card_json("湿痰（修订）", "—", [["半夏"]])), c2, 3, res)
    assert lib.cards["S1"].version == 3 and lib.cards["S1"].sources == ["c1", "c2"]
    a = apply_review(lib, review_out("建立鉴别", "S1", card_json("痰热", "—", [["黄芩"]], ["半夏"]),
                                     links=[("S1", "鉴别")]), c2, 4, res)
    assert a["card"] == "S2" and ["S1", "鉴别", "看痰色"] in lib.cards["S2"].links
    assert lib.cards["S1"].links[0][:2] == ["S2", "鉴别"]
    a = apply_review(lib, review_out("并入", "S99", card_json("新思路", "—", [["黄芩"]], ["半夏"])), c2, 5, res)
    assert a["op"] == "新增" and a["card"] == "S3" and "不存在" in a["note"]
    assert normalize_op({"入库": {"操作": "修订", "目标技能": "S99"}}, lib)[0] == "新增"
    a = apply_review(lib, review_out("新增", None, card_json("x", "—", [["人参"]]), errors=["e"]), c1, 6, res)
    assert lib.cards[a["card"]].needs_fix and lib.cards[a["card"]].fix_errors == ["e"]


def test_records_rank_and_delta():
    lib = Library()
    lib.add(fields_from_json(card_json("t", "—", [["半夏"]]), LEX), ["c0"], 0)
    sols = [{"type": "自主"}, {"type": "技能", "skill": "S1"}, {"type": "部署", "跟随技能": ["S1", "S404"]}]
    scores = [{"f1": 0.4, "category_f1": 0.5}, {"f1": 0.6, "category_f1": 0.7}, {"f1": 0.4, "category_f1": 0.5}]
    update_records(lib, "c9", sols, scores)
    rec = lib.cards["S1"].record
    assert rec[0] == ["c9", "技能路", 0.6, 0.7, 1, pytest.approx(0.2)]
    assert rec[1] == ["c9", "部署路", 0.4, 0.5, 2, 0.0]
    assert lib.cards["S1"].mean_delta() == pytest.approx(0.1)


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
