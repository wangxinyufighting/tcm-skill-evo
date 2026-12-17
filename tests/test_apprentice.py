"""Only synthetic observations and in-process clients. No proxy or PTM data required."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from score_apprentice import compare

from tcm_evo.apprentice import cases, concepts, consult, exam, inquiry, stream
from tcm_evo.io import read_json
from tcm_evo.llm.client import JSONResult, LLMTransportError


def create(tmp_path):
    rows = [cases.Observation(str(i), "train", f"线索{i}另证") for i in range(8)]
    records = [{"cid": r.cid, "desc": r.text, "herbs": ["甲药", "乙药"] if i % 4 != 3 else ["丙药"],
                    "split": r.split} for i, r in enumerate(rows)]
    path = tmp_path / "synthetic.jsonl"
    path.write_text("\n".join(json.dumps(d) for d in records), encoding="utf8")
    return [rows[:4], rows[4:]], path, records


def reading(op="新增"):
    return {"动作": op, "问题": "辨别依据", "复盘": "初判待核",
            "支持": [["A01", "线索0"], ["A02", "线索1"], ["A03", "线索2"]],
            "对照": ["A04", "线索3"], "辨证线索": "线索", "病机": "假说甲", "治法": "假说乙",
            "鉴别边界": "遇另证应重审", "证候": "暂拟", "尚待核实": "甲药何时不见"}


def design():
    return {"组方思路": "主次互补", "配伍": [["A01", "甲药", "主"], ["A01", "乙药", "次"], ["A02", "甲药", "主"]],
            "加减取舍": {"见于": "A01", "未见于": "A04", "引文": "线索0", "药名": "甲药",
                     "解释": "差异有待核实", "保留意见": "仅为猜想"}}


class Offline:
    def __init__(self, fail=0):
        self.fail = fail
        self.trace = []

    def map(self, fn, items):
        return list(map(fn, items))

    def chat_json(self, messages, *, task, **kwargs):
        body = json.loads(messages[-1]["content"])
        self.trace.append((task, messages[-1]["content"].encode()))
        if self.fail and len(self.trace) == self.fail:
            raise LLMTransportError("fixture")
        if task == "pattern":
            take = []
            if body["辨证札记"]:
                assert "药" not in str(body["辨证札记"])
                take = [{"编号": "K01", "原文依据": "线索", "影响": "鉴别"}]
            ans = {"原文证据": ["线索"], "证候": "待辨", "病机": "待考", "治法": "假说", "存疑": "待考",
                   "鉴别": "不排除", "采用": take}
        elif task == "formulate":
            ans = {"组方思路": "分工", "方系类比": "不定", "遣药": [["甲药", "主"]], "加减取舍": "无", "经验影响": "无"}
        elif task == "read_cases":
            if "K01" in body["可选动作"]:
                ans = reading("K01")
                ans["对照"] = ["A08", "线索7"]
                ans["病机"] = "修订后"
            elif body["在用札记"]:
                ans = {"动作": "暂缓", "复盘": "证据不足"}
            else:
                ans = reading()
        elif task == "read_formulas":
            ans = design()
            ans["加减取舍"]["未见于"] = body["辨证假说"]["对照"][0]
        else:
            raise AssertionError(task)
        return JSONResult(ans)


def test_precommit_blindness_and_counterfactual(tmp_path, monkeypatch):
    windows, path, data = create(tmp_path)
    actual = cases.reveal
    checks = []

    def guarded(directory, rows, stamp, source):
        assert (directory / "sealed.json").exists()
        saved = read_json(directory / "sealed.json")
        assert len(saved["predictions"]["practice"]) == len(saved["plan"]) == 4
        checks.append(stamp)
        return actual(directory, rows, stamp, source)

    monkeypatch.setattr(cases, "reveal", guarded)
    a, b = Offline(), Offline()
    book, _, _ = stream.learn(windows, a, tmp_path / "a", path=path)
    data[5].update(herbs=["替换药"])
    path.write_text("\n".join(json.dumps(row) for row in data), encoding="utf8")
    stream.learn(windows, b, tmp_path / "b", path=path)
    assert checks[:2] == checks[2:]
    assert not hasattr(windows[0][0], "herbs")
    assert a.trace[:18] == b.trace[:18] and a.trace[18] != b.trace[18]
    for i in ("1", "2"):
        assert (tmp_path / "a" / i / "sealed.json").read_bytes() == (tmp_path / "b" / i / "sealed.json").read_bytes()
    assert book["active"]["K01"]["版本"] == 2
    assert book["active"]["K01"]["隔离字段"] == ["尚待核实"]
    assert "复盘" not in consult.diagnostic_face(book["active"]["K01"])


def test_transport_retry_and_reveal_tamper(tmp_path):
    batches, path, _ = create(tmp_path)
    expected = stream.learn(batches, Offline(), tmp_path / "full", path=path)
    part = tmp_path / "partial"
    with pytest.raises(LLMTransportError):
        stream.learn(batches, Offline(19), part, path=path)
    assert len(read_json(part / "state.json")["steps"]) == 1
    assert not (part / "2/after.json").exists()
    assert stream.learn(batches, Offline(), part, path=path) == expected
    for name in ("state.json", "2/sealed.json", "2/after.json"):
        assert (part / name).read_bytes() == (tmp_path / "full" / name).read_bytes()
    (part / "1/sealed.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        stream.learn(batches, Offline(), part, path=path)


def test_split_quote_and_drug_controls(tmp_path):
    batches, _, rows = create(tmp_path)
    current = batches[0][0]
    history = []
    cases.append_history(history, [current], [["甲药"]])
    for split in ("test", "val"):
        with pytest.raises(ValueError):
            cases.append_history([], [replace(current, split=split)], [["甲药"]])
    for other in (current, replace(current, cid="other"), replace(current, text="不同")):
        with pytest.raises(ValueError):
            exam.retrieve(other, history)
    archive = {f"A{i+1:02d}": {"主治": d["desc"], "原方": d["herbs"]} for i, d in enumerate(rows)}
    bad = reading()
    bad["支持"][0][1] = "未曾载明"
    with pytest.raises(ValueError):
        inquiry.check_reason(bad, archive, list(archive), ["新增"])
    with pytest.raises(ValueError):
        inquiry.check_reason(reading(), archive, ["A05"], ["新增"])
    f = design()
    f["配伍"][0][1] = "从未出现"
    with pytest.raises(ValueError):
        inquiry.check_design(f, archive, ["A01", "A02", "A03"])
    f = design()
    f["加减取舍"]["未见于"] = "A02"
    with pytest.raises(ValueError):
        inquiry.check_design(f, archive, ["A01", "A02", "A03"])


def test_validity_and_isolated_quiz(tmp_path):
    batches, _, _ = create(tmp_path)
    obs = batches[0][0]
    pred = consult.consult(Offline(), obs, [])
    invalid = dict(pred, ok=False)
    result = compare({"notebook": [pred], "principle": [pred], "blank": [invalid]}, [["甲药"]])
    assert result["measures"]["blank"]["f1"] == 0
    assert result["comparisons"]["blank"]["valid_only"] is None
    raw = {"Clinical Information": "咳嗽;某某;男;三十岁;症状", "Clinical Data": "secret"}
    for task in concepts.TASKS.values():
        raw["Options of TCM "+task] = ";".join(x+":备选" for x in "ABCDEFGHIJ")
    shown = concepts.project(raw)
    raw["Answers of TCM Syndrome"] = "A"
    assert shown == concepts.project(raw)
    assert shown["症状术语"] == ["咳嗽", "症状"] and "secret" not in str(shown)
