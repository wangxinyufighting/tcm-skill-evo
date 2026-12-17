"""No network, clinical data, source edition or trained model required."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from audit_folio import contained, corrected
from report_folio import row_metrics

from tcm_evo.apprentice import cases
from tcm_evo.folio import (
    casebook,
    discussion,
    evaluation,
    fieldwork,
    lessons,
    reading,
    seminar,
)
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


class Reader:
    def __init__(self, fail=None):
        self.fail = fail
        self.trace = []

    def map(self, fn, items):
        return list(map(fn, items))

    def chat_json(self, messages, *, task, **kwargs):
        self.trace.append(json.dumps(messages, ensure_ascii=False).encode("utf8"))
        if len(self.trace) == self.fail:
            raise LLMTransportError("interrupted")
        data = json.loads(messages[-1]["content"])
        if task == "folio_read":
            d = {"引文": data["主治"], "辨证": "待辨", "病机": "甲", "鉴别": "乙", "立法": "丙",
                 "组方": "丁", "遣药": [["初猜", "主"]], "经验影响": "无"}
        elif task == "folio_lesson":
            d = {"动作": "暂缓", "反省": "暂无新证据"}
        else:
            raise AssertionError(task)
        return JSONResult(d)


def fixtures(monkeypatch):
    monkeypatch.setattr(casebook, "OBSERVATIONS", {i: [0] for i in (0, 2, 4, 6)})
    lines = []
    for i in range(4):
        lines.extend([f"某 线索{i}。判词{i}。", "甲药 乙药"])
    records = [casebook.project(lines, i) for i in (0, 2, 4, 6)]
    return lines, [records[:2], records[2:]]


def test_blind_and_reveal_only_after_seal(tmp_path, monkeypatch):
    lines, rows = fixtures(monkeypatch)
    actual = casebook.fact
    flag = []

    def guarded(text, obs):
        assert (flag[0] / ("1" if obs in rows[0] else "2") / "sealed.json").exists()
        return actual(text, obs)

    monkeypatch.setattr(casebook, "fact", guarded)
    a, b = Reader(), Reader()
    flag[:] = [tmp_path / "first"]
    lessons.learn(flag[0], lines, rows, a)
    lines[4] = "某 线索2。另一判断。"
    lines[5] = "丙药 丁药"
    assert rows[1][0] == casebook.project(lines, 4)
    flag[0] = tmp_path / "second"
    lessons.learn(flag[0], lines, rows, b)
    assert a.trace[:6] == b.trace[:6] and a.trace[6] != b.trace[6]
    assert "判词" not in a.trace[0].decode() and "甲药" not in a.trace[1].decode()
    for step in ("1", "2"):
        assert (tmp_path / "first" / step / "sealed.json").read_bytes() == (
            flag[0] / step / "sealed.json").read_bytes()


def test_resume_and_isolation(tmp_path, monkeypatch):
    lines, rows = fixtures(monkeypatch)
    full, short = tmp_path / "full", tmp_path / "part"
    ref = lessons.learn(full, lines, rows, Reader())
    with pytest.raises(LLMTransportError):
        lessons.learn(short, lines, rows, Reader(7))
    assert len(read_json(short / "state.json")["steps"]) == 1
    assert lessons.learn(short, lines, rows, Reader()) == ref
    for path in ("state.json", "2/review.json", "2/sealed.json"):
        assert (full / path).read_bytes() == (short / path).read_bytes()
    for test in (rows[0], [replace(rows[0][0], cid="other")],
                 [replace(rows[1][0], split="valid")], [replace(rows[1][0], split="test")]):
        with pytest.raises(ValueError):
            lessons.learn(short, lines, [rows[0], test], Reader())
    (short / "1/sealed.json").write_text('{"policy":"wrong"}', encoding="utf8")
    with pytest.raises(ValueError):
        lessons.learn(short, lines, rows, Reader())


def test_citations_roles_and_revision(monkeypatch):
    lines, rows = fixtures(monkeypatch)
    memory = {r.cid: casebook.fact(lines, r) for r in rows[0]}
    keys = list(memory)
    part = {"句号": 2, "辨证": "候", "立法": "法", "组方": "方", "配伍": [["甲药", "主"], ["乙药", "佐"]]}
    draft = {"问题": "鉴别", "分歧": "不同", "失效条件": "边界", "两案": [part, dict(part)]}
    note = seminar.restore(draft, keys, memory)
    assert note["两案"][1]["医家原话"] == "判词1"
    assert "甲药" not in str(evaluation.strip_prescriptions([note]))
    with pytest.raises(ValueError):
        seminar.action({"动作": "修订", "理由": "需要", "新边界": "不适用"}, ["L1"])
    with pytest.raises(ValueError):
        seminar.restore(draft, keys[:1]*2, memory)
    part["句号"] = 1
    with pytest.raises(ValueError):
        seminar.restore(draft, keys, memory)
    part.update({"句号": 2, "配伍": [["甲药", "主"], ["外药", "佐"]]})
    with pytest.raises(ValueError):
        seminar.restore(draft, keys, memory)


def test_fixed_denominator_and_distinct_reference():
    r = row_metrics(["乙"], ["甲", "丙"], [["甲", "丙"], ["乙"]])
    assert r["p5"] == r["f10"] == 0 and r["multi_p5"] == 1/5 and r["multi_f5"] == 2/6
    assert row_metrics([], ["甲"], [["甲"]])["f5"] == 0
    with pytest.raises(ValueError):
        row_metrics(["甲", "甲"], ["甲"], [["甲"]])


def test_validation_prompt_and_transport(tmp_path):
    rows = [cases.Observation("v", "valid", "线索")]
    with pytest.raises(LLMTransportError):
        reading.submit(tmp_path, rows, Reader(1), "blank", [[]], {})
    assert not (tmp_path / "valid/blank/sealed.json").exists()
    seal = reading.submit(tmp_path, rows, Reader(), "blank", [[]], {})
    assert seal == reading.submit(tmp_path, rows, None, "blank", [[]], {})
    with pytest.raises(ValueError):
        reading.submit(tmp_path, rows, Reader(), "blank", [["unexpected"]], {})
    assert not reading.accepted({"引文": "别案"}, "线索")
    assert reading.herbs({"ok": False}) == []


def test_consultation_declined_is_identical():
    obs = cases.Observation("valid_0", "valid", "案文线索")
    original = reading.forecast(Reader(), obs, [])
    for status in ("pass", "invalid_first"):
        assert discussion.review(None, obs, original, {"status": status}, {})["out"] == original
    assert not discussion.review(None, obs, original, {"status": "invalid_request"}, {})["out"]["ok"]

    class Keep:
        def chat_json(self, messages, **kwargs):
            self.body = json.loads(messages[-1]["content"])
            return JSONResult({"处理": "保留", "理由": "无此线索"})

    agent = Keep()
    q = {"status": "ask", "data": {"申请": "L1", "引文": "案文"}}
    assert discussion.review(agent, obs, original, q, {})["out"] == original
    control = agent.body
    assert discussion.review(agent, obs, original, q, {"编号": "L1"})["out"] == original
    assert {**control, "查到的旧札记": {"编号": "L1"}} == agent.body


def test_field_selection_and_unavailable_evidence():
    rows = [cases.Observation(f"train_{i}", "train", s) for i, s in enumerate(
        ("厌恶食物气味", "仅载咳嗽", "咽干", "另一条咽干"))]
    terms = {"待反驳": "过宽", "适用": ["厌恶食物气味"], "相反": ["咽干"], "未明": ["仅载"]}
    fieldwork.test_search(terms, rows)
    with pytest.raises(ValueError):
        fieldwork.test_search({**terms, "未明": ["未提及"]}, rows)
    options = fieldwork.examples(rows, terms, "L1", {"train_3"})
    assert sorted(options) == ["train_0", "train_1", "train_2"]
    choice = {k: [r.cid, r.text, "理由"] for k, r in zip(fieldwork.KINDS, rows[:3], strict=True)}
    fieldwork.check_selection(choice, options)
    with pytest.raises(ValueError):
        fieldwork.check_selection({**choice, "相反": choice["适用"]}, options)
    with pytest.raises(ValueError):
        fieldwork.examples([replace(rows[0], split="valid")], terms, "L1", set())


def test_field_reveal_guard_and_label_mutation(tmp_path):
    from tcm_evo.io import save_json

    source = tmp_path / "upstream/SDPR/data/Herb"
    source.mkdir(parents=True)
    inputs = tmp_path / "exp/inputs"
    obs = cases.Observation("train_0", "train", "原文线索")
    save_json(inputs / "train.json", {obs.cid: {"text": obs.text, "cues": ["线索"]}})
    (source / "sym_mapping.txt").write_text("线索 0\n", encoding="utf8")
    (source / "herb_mapping.txt").write_text("甲 0\n乙 1\n", encoding="utf8")
    runs = []
    for j in range(2):
        (source / "train_id.txt").write_text(f"0\t{j}\n", encoding="utf8")
        save_json(inputs / "audit.json", {"sha256": {p.name: reading.sha(p) for p in source.iterdir()}})
        out = tmp_path / str(j)
        actor = Reader()
        forecast = reading.forecast(actor, obs, [])
        with pytest.raises(FileNotFoundError):
            fieldwork.reveal(tmp_path, out, [obs], "missing")
        receipt = cases.seal(out, [obs], {}, {"practice": [forecast]})
        with pytest.raises(ValueError):
            fieldwork.reveal(tmp_path, out, [obs], "invalid")
        data, _ = fieldwork.reveal(tmp_path, out, [obs], receipt)
        runs.append((actor.trace, receipt, data))
    assert runs[0][:2] == runs[1][:2] and runs[0][2] != runs[1][2]


def test_field_correction_must_be_traceable():
    old = {"问题": "如何处理同症异治", "分歧": "案例差异", "失效条件": "没有对应主证"}
    facts = {k: {"主治": f"提到{k}", "原方": ["甲药", "乙药"]} for k in "abc"}
    evidence = {"辨证": "证", "立法": "法", "组方": "方", "配伍": [["甲药", "主"], ["乙药", "佐"]]}
    update = {"动作": "收窄", "理由": "有例外", "主题": "窄", "新边界": "新",
              "旧句": "同症异治", "正例": {**evidence, "案号": "a", "引文": "提到a"},
              "对照": {**evidence, "案号": "b", "引文": "提到b"},
              "未知": {"案号": "c", "引文": "提到c", "还缺什么": "资料"}}
    fieldwork.validate(update, old, facts)
    with pytest.raises(ValueError):
        fieldwork.validate({**update, "旧句": "从未说过"}, old, facts)
    update["正例"]["配伍"][0][0] = "臆造"
    with pytest.raises(ValueError):
        fieldwork.validate(update, old, facts)


def test_new_case_practice_interrupt_after_reveal(tmp_path, monkeypatch):
    old = {"问题": "旧问题如何", "分歧": "旧分歧如何", "失效条件": "原有边界"}
    exercise = [cases.Observation(f"train_{i}", "train", f"症状{i}") for i in range(3)]
    options = {label: [r.cid, r.text, "理由"] for label, r in zip(fieldwork.KINDS, exercise, strict=True)}
    monkeypatch.setattr(lessons, "study", lambda *a: ([{"L1": old}], {}, {}))
    monkeypatch.setattr(casebook, "chapter", lambda *a: [])
    monkeypatch.setattr(casebook, "curriculum", lambda *a: [])
    monkeypatch.setattr(reading, "projection", lambda *a: exercise)

    def reveal(source, folder, rows, receipt):
        rec = read_json(folder / "sealed.json")
        assert len(rec["predictions"]["practice"]) == 3
        return {r.cid: {"主治": r.text, "原方": ["甲药", "乙药"]} for r in rows}, rec["predictions"]["practice"]

    monkeypatch.setattr(fieldwork, "reveal", reveal)

    class FieldReader(Reader):
        def chat_json(self, messages, *, task, **kwargs):
            if task == "folio_search":
                return JSONResult({"待反驳": "过泛", **{k: ["症状"] for k in options}})
            if task == "folio_select":
                return JSONResult(options)
            if task == "folio_apply":
                if self.fail:
                    raise LLMTransportError("interrupted reflection")
                return JSONResult({"动作": "保留", "理由": "证据不足", "旧句": "原有边界"})
            return super().chat_json(messages, task=task, **kwargs)

    a, b = tmp_path / "straight", tmp_path / "retry"
    expected = fieldwork.study(FieldReader(), a, None, None)
    with pytest.raises(LLMTransportError):
        fieldwork.study(FieldReader(1), b, None, None)
    assert not (b / "field_study/report.json").exists()
    assert fieldwork.study(FieldReader(), b, None, None) == expected
    for file in ("report.json", "sealed.json", "inquiries.json"):
        assert (a / "field_study" / file).read_bytes() == (b / "field_study" / file).read_bytes()


def test_nested_alias_versus_standalone_and_immutable_repair():
    assert contained("甲乙丙 丁", ["甲乙", "乙", "甲乙丙"]) == {"甲乙": ["甲乙丙"], "乙": ["甲乙", "甲乙丙"]}
    assert contained("甲乙丙 乙", ["乙", "甲乙丙"]) == {}
    with pytest.raises(ValueError):
        contained("甲乙", ["丙"])
    old = {"X": {"正例": {"案号": "train_0", "组方": "错误", "配伍": [["甲", "主"]]}}}
    patch = [{"case": "train_0", "note": "X", "side": "正例", "correction": {"配伍": [["甲乙", "待辨"]]}}]
    new = corrected(old, patch)
    assert old["X"]["正例"]["配伍"][0][0] == "甲"
    assert new["X"]["正例"]["配伍"][0][0] == "甲乙"
    assert "撤回" in new["X"]["正例"]["组方"]
