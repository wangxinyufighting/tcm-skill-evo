"""No network, clinical data, source edition or trained model required."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from report_folio import row_metrics

from tcm_evo.apprentice import cases
from tcm_evo.folio import casebook, evaluation, lessons, reading, seminar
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
