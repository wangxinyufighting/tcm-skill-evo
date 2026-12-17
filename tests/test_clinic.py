"""Offline, adversarial checks for the cross-source case reader."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from audit_clinic import citations, coverage
from check_clinic import aggregate, metrics, verify
from clinic_errors import change as concept_change
from report_clinic import save_table

from tcm_evo.apprentice import cases
from tcm_evo.clinic import (
    corpus,
    course,
    indexed,
    method,
    readback,
    scoring,
    sitting,
    tutorial,
)
from tcm_evo.io import digest, read_json, save_json
from tcm_evo.llm.client import LLMTransportError

HAS_DATA = ((corpus.ROOT/"TCM-BEST4SDT/TCM_SDT.json").exists()
            and (corpus.ROOT/"TCM-RobustSDT/data/longitudinal/longitudinal.json").exists()
            and (corpus.PTM/"symptoms.csv").exists())


def row(i, split="train"):
    return cases.Observation(f"R{i:03d}", split, f"脉细、证据{i}")


def answer():
    return {"证据": "脉细", "辨证": "气虚与阴虚应辨", "鉴别": "不同", "立法": "比较", "组方": "分工",
            "遣药": [["解释", "甲药", "乙药"]], "借鉴": "无"}


class Student:
    def __init__(self):
        self.inputs = []

    def chat_json(self, messages, *, task, **kw):
        self.inputs.append(messages)
        payload = json.loads(messages[-1]["content"])
        d = answer()
        if task == "clinic_review":
            a, b = list(payload["新案"])[:2]
            d = dict.fromkeys(tutorial.FIELDS, "两例尚难分清，需要核对不同的证据。")
            d.update({"动作": "新增", "反思": "初判遗漏", "甲": {"案": a, "线索": "脉细", "方解": ["1"]},
                      "乙": {"案": b, "线索": "脉细", "方解": ["1"]}})
        return SimpleNamespace(ok=True, data=d)

    def map(self, fn, batch):
        return list(map(fn, batch))


def fact(drug="甲药"):
    return {"证型": "未明", "方解分工": {"1": ["观察", drug]}, "病机": "疑", "药味": [drug]}


class Guard:
    def __init__(self, folder, data, gold):
        self.folder, self.data, self.gold = folder, data, gold

    @property
    def herbs(self):
        assert (self.folder/"plan.json").exists()
        assert read_json(self.folder/"sealed.json")["predictions"]["answers"][0]["answer"] == answer()
        return self.gold

    def __getattr__(self, key):
        return getattr(self.data, key)


def guarded(folder, rows, seal):
    forecasts = corpus.verify(folder, rows, seal)
    return {r.cid: fact(r.herbs[0]) for r in rows}, forecasts


def test_counterfactual_and_disk_order(tmp_path):
    sources = []
    for drug in ("甲药", "未见金标"):
        base = tmp_path/drug
        work = base/"rounds/01/work"
        rows = [Guard(work, row(i), [drug]) for i in range(2)]
        model = Student()
        book, archive, _ = tutorial.learn(base, rows, model, disclose=guarded)
        assert archive["R000"]["药味"] == [drug] and book["C01"]["甲"]["原案分工"] == [["观察", drug]]
        sources.append(([p.read_bytes() for p in sorted(work.glob("*.json"))], model.inputs[:2]))
    assert sources[0] == sources[1]


def test_rejects_changed_or_missing_rollout(tmp_path):
    rows = [row(7)]
    with pytest.raises(FileNotFoundError):
        corpus.reveal(tmp_path, rows, "stale")
    seal = sitting.sit(tmp_path, rows, {}, [[]], Student(), "study")
    state = read_json(tmp_path/"sealed.json")
    state["predictions"]["answers"][0]["answer"]["辨证"] = "changed"
    save_json(tmp_path/"sealed.json", state)
    with pytest.raises(ValueError, match="missing or different"):
        corpus.reveal(tmp_path, rows, seal)


def test_split_and_current_case(tmp_path):
    with pytest.raises(ValueError, match="only revealed"):
        tutorial.learn(tmp_path, [row(1, "test")], Student())
    with pytest.raises(ValueError, match="overlap"):
        course.materials(tmp_path, "blank", [row(2)], [row(2, "test")], None)
    pool = {row(1).cid: {"摘录": row(1).text}}
    with pytest.raises(ValueError, match="self retrieval"):
        course.examples(pool, [row(1)])
    examples = course.examples(pool, [row(2, "test")])
    assert list(examples[0]) == [row(1).cid]
    with pytest.raises(ValueError):
        readback.retry(Student(), {}, pool, pool, 2)


def test_exact_restart_after_seal(tmp_path):
    model = Student()
    records = [row(i) for i in range(20)]

    def fail(folder, rows, before):
        if folder.parent.name == "02":
            raise LLMTransportError("offline")
        return reveal(folder, rows, before)

    def reveal(folder, rows, before):
        return {r.cid: fact() for r in rows}, corpus.verify(folder, rows, before)

    out = tmp_path/"broken"
    with pytest.raises(LLMTransportError):
        tutorial.learn(out, records, model, disclose=fail)
    assert (out/"rounds/02/work/sealed.json").is_file()
    assert not (out/"rounds/02/decision.json").exists()
    left = tutorial.learn(out, records, model, disclose=reveal)
    right = tutorial.learn(tmp_path/"clean", records, Student(), disclose=reveal)
    assert left == right and len(left[0]) == 2
    for f in out.rglob("*.json"):
        assert f.read_bytes() == (tmp_path/"clean"/f.relative_to(out)).read_bytes()


def test_partial_exam_retry_and_material_seal(tmp_path):
    model = Student()
    real = model.chat_json

    def timeout(*args, **kwargs):
        if len(model.inputs) == 14:
            raise LLMTransportError("offline")
        return real(*args, **kwargs)

    model.chat_json = timeout
    rows = [row(i, "test") for i in range(17)]
    materials = [[]]*len(rows)
    with pytest.raises(LLMTransportError):
        sitting.sit(tmp_path, rows, {}, materials, model, "blank")
    assert not (tmp_path/"sealed.json").exists()
    next_model = Student()
    resumed = sitting.sit(tmp_path, rows, {}, materials, next_model, "blank")
    assert len(next_model.inputs) == 5
    assert resumed == sitting.sit(tmp_path/"new", rows, {}, materials, Student(), "blank")
    with pytest.raises(ValueError):
        sitting.sit(tmp_path, rows, {}, [["extra"]]*len(rows), None, "blank")


def test_projector_discards_distractors_and_keeps_negations():
    text = "患者某某，张三，123456，否认咳嗽，未见乏力，脉细，苔白腻"
    assert corpus.clues(text, {"咳": ["咳嗽"], "乏": ["乏力"]}) == "未见乏力、脉细、苔白腻"
    assert [corpus.held_out(i) for i in (1, 2, 30, 127, 151, 200, 201)] == [False, True, False, False, False,
                                                                         False, True]


def test_answer_not_accessed_by_option_shuffler():
    class Menu:
        def __getitem__(self, k):
            assert k in {2, 13}
            return "选项：A:甲;B:乙;C:丙"

    item = {"output": Menu(), "id": 78, "instruction": "乏力"}
    choices = corpus.options(item)
    assert corpus.project(item, "exam", 78, {"乏": ["乏力"]}).text == "乏力"
    for k, i in corpus.QUESTIONS:
        item["output"] = {i: Menu()[i], i-1: "答案：A;C"}
        assert {choices[k][c] for c in scoring.correct(item, choices, k, i)} == {"甲", "丙"}


def test_rewriting_requires_prior_evidence_and_own_words():
    fact_a = {"初判": answer()}
    a, b, c = "R020", "R009", "R008"
    prev = {"D01": {**dict.fromkeys(readback.TEXT, "是否证据充足"), "甲": {"案": b}, "乙": {"案": "R001"}}}
    d = {"动作": "修订", "理由": "错", "甲": a, "乙": b, "原判": answer()["辨证"], "旧号": "D01",
         "旧说": "证据充足"}
    known = {k: fact() for k in [a, b, c]}
    readback.choose(d, prev, {a: fact_a}, known)
    for change in ({"乙": c}, {"乙": a}, {"甲": b}, {"旧说": "误引了旧说"}, {"原判": "没有这样判断过"}):
        with pytest.raises(ValueError):
            readback.choose({**d, **change}, prev, {a: fact_a}, known)


def test_indexed_citation_from_own_case_only():
    problem = {"甲": indexed.table({**fact(), "摘录": "脉细、恶寒"}),
               "乙": indexed.table({**fact("乙药"), "摘录": "热、多汗"}), "选案": {"甲": "R7", "乙": "R9"}}
    d = {**dict.fromkeys(readback.TEXT, "未定"), "动作": "写入", "甲": {"据": ["S2"], "方": "F1"},
         "乙": {"据": ["S1"], "方": "F1"}}
    result = indexed.verified(d, problem)
    assert result["甲"]["引文"] == ["恶寒"] and result["乙"]["原解分工"] == ["观察", "乙药"]
    for part in ({"据": ["S3"], "方": "F1"}, {"据": ["S1"], "方": "F2"}, {"据": ["S1", "S1"], "方": "F1"}):
        with pytest.raises(ValueError):
            indexed.verified({**d, "甲": part}, problem)


def test_extra_concept_alone_can_break_a_correct_joint_answer():
    right = {"sy_n": 1, "sy_ref": 1, "sy_hit": 1, "law_n": 2, "law_ref": 2, "law_hit": 2}
    extra = {**right, "law_n": 3}
    missed = {**right, "sy_hit": 0}
    assert concept_change([(right, extra), (right, missed), (extra, right)], ("sy", "law")) == {
        "loss": 2, "only_added": 1, "gain": 1}


def test_screen_for_impossible_attributions_and_distinct_cues():
    samples = [{"ok": True, "answer": {"借鉴": s}} for s in ["D01，D01", "D08", "无，D01不符"]]
    counts = citations(samples, {"D01": {}})
    assert counts["claims"]["unavailable"] == 1
    assert counts["claims"]["known_only_not_none"] == 1
    assert counts["mentions"] == {"D01": 2, "D08": 1}
    stats, _ = coverage([row(1)], [["脉细", "脉细"], ["证据1", "未见"]])
    assert stats == {"1": 1, "2": 0, "3": 0}


def test_generic_method_control_requires_two_training_cases():
    d = {**dict.fromkeys(method.STEPS, "核对依据"), "依据": ["R001", "R002"], "反思": "核查"}
    source = {"R001": {}, "R002": {}}
    method.check(d, source)
    for change in ({"依据": ["R001", "B003"]}, {"组方": ""}, {"依据": ["R001", "R001"]}):
        with pytest.raises(ValueError):
            method.check({**d, **change}, source)


def test_metrics_distinguish_exact_hit_group_and_invalid(tmp_path):
    p = {"ok": True, "answer": {**answer(), "证型选答": ["A"], "治法选答": ["A"]}}
    reference = ({"A"}, {"A", "B"}, ["甲药", "乙药"], {("乙药", "甲药")})
    counts = scoring.exam_counts(p, reference)
    values = metrics(counts)
    assert values["sy_f1"] == 1 and values["law_f1"] == 2/3 and values["joint"] == 0
    assert values["p5"] == 2/5 and values["group_f1"] == 1
    zero = scoring.exam_counts({"ok": False, "answer": {}}, reference)
    assert aggregate([zero, counts])["rx_f1"]["mean"] == 0.5
    assert "group_f1" not in metrics({**zero, "group_ref": 0})
    path = tmp_path/"csv"
    assert save_table(path, {"blank": [counts, zero]}) == digest(path.read_text(encoding="utf8"))
    with pytest.raises(ValueError):
        metrics({**counts, "q5": 5})


def test_ptm_repeated_text_and_multi_reference(tmp_path):
    save_json(tmp_path/"exp/inputs/valid.json", {f"valid_{i}": {"cues": ["词"], "text": s}
                                               for i, s in enumerate(["口干", "头痛", "口干"])})
    rows, unique, ix = course.projection(tmp_path)
    assert len(rows) == 3 and len(unique) == 2 and ix == [0, 1, 0]
    item = scoring.ptm_counts(["甲药", "乙药"], ["甲药"], [["甲药"], ["甲药", "乙药"]])
    values = metrics(item)
    assert values["p5"] == 1/5 and values["multi_p5"] == 2/5
    assert "rx_f1" not in values


def test_a_references_size_is_method_specific_only_for_best_of_multiple(tmp_path):
    sources = [["甲"], ["乙", "丙"]]
    trial = {"conditions": ["a", "b"], "subject": "ptm", "n": 1}
    save_json(tmp_path/"submission.json", trial)
    values = {k: [{**scoring.ptm_counts(rx, sources[0], sources), "cluster": 7}]
              for k, rx in zip(trial["conditions"], sources, strict=True)}
    assert values["a"][0]["n5"] != values["b"][0]["n5"]
    counts = save_table(tmp_path/"counts.csv", values)
    summary = {"input": digest(trial), "counts": counts, "paired": {},
               "measures": {k: aggregate(v) for k, v in values.items()}}
    save_json(tmp_path/"results.json", summary)
    verify(tmp_path)
    for field in ("cluster", "rx_ref"):
        changed = tmp_path/field
        changed.mkdir()
        data = {**values, "b": [{**values["b"][0], field: 8}]}
        save_json(changed/"submission.json", trial)
        save_json(changed/"results.json", {**summary, "counts": save_table(changed/"counts.csv", data)})
        with pytest.raises(ValueError, match="denominator"):
            verify(changed)


@pytest.mark.skipif(not HAS_DATA, reason="requires the two pinned public releases and PTM")
def test_disjoint_public_panels():
    train, _ = corpus.panel("train")
    future, menu = corpus.panel("exam")
    cases.isolate(train, future)
    assert len(train) == 150 and len(future) == len(menu) == 247
    assert corpus.components("桑白皮、桑白皮") == ["桑白皮"]
