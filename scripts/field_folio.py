"""Test training-only, agent-initiated case searches and revisions on the fixed development panel."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401
from replay_apprentice import Replay
from report_folio import concept_score, paired, reveal, submissions
from review_folio import count, effects

from tcm_evo.apprentice import cases, concepts, consult
from tcm_evo.folio import casebook, evaluation, fieldwork, lessons, reading
from tcm_evo.io import digest, read_json


def face(notes):
    out = {}
    for k, item in notes.items():
        if "两案" in item:
            out.update(evaluation.concept_face([item]))
            continue
        pair = [item["正例"], item["对照"]]
        out[k] = {"编号": k, "版本": 2, "辨证线索": item["主题"], "证候": [v["引文"] for v in pair],
                  "病机": [p["辨证"] for p in pair], "鉴别边界": item["新边界"],
                  "治法": [p["立法"] for p in pair], "尚待核实": item["未知"]["还缺什么"]}
    return out


def quiz(root, llm):
    report = read_json(root / "field_study/report.json")
    cards = face(report["book"])
    questions = concepts.questions(root)
    out = llm.map(lambda item: concepts.answer(llm, item, cards), questions)
    cases.freeze(root / "field_study/quiz.json", {"questions": digest(questions),
                                                 "notes": digest(cards), "answers": out})
    print("quiz", sum(v["ok"] for v in out), len(out))


def practice(root, book, source, llm):
    report = fieldwork.study(llm, root, book, source)
    rows = reading.projection(source)
    cases.isolate([cases.Observation.from_dict(r) for r in
                   read_json(root / "field_study/sealed.json")["plan"]], rows)
    notes = list(report["book"].values())
    return reading.submit(root, rows, llm, "field", [notes for _ in rows], {"field": digest(report)})


def evidence(root, book, source):
    prior = lessons.study(root, book)[0][-1]
    folder = root / "field_study"
    report = read_json(folder / "report.json")
    chosen = read_json(folder / "inquiries.json")
    obs = [cases.Observation.from_dict(r) for r in read_json(folder / "sealed.json")["plan"]]
    truth, guesses = fieldwork.reveal(source, folder, obs, report["sealed"])
    if digest(truth) != report["references"] or digest(chosen) != report["inquiries"]:
        raise ValueError("wrong selected case histories")
    entries = {}
    for k, event in report["decisions"].items():
        plan = chosen[k]
        case_ids = [plan["selection"][t][0] for t in fieldwork.KINDS]
        facts = {cid: truth[cid] for cid in case_ids}
        if event["update"]:
            fieldwork.validate(event["update"], prior[k], facts)
        issues = []
        for attempt in event["attempts"]:
            if not attempt["errors"]:
                continue
            for name in ("正例", "对照"):
                d = attempt["proposal"].get(name)
                if isinstance(d, dict) and isinstance(d.get("案号"), str) and d["案号"] in facts:
                    for v in d.get("配伍") or []:
                        if isinstance(v, list) and v and v[0] not in facts[d["案号"]]["原方"]:
                            issues.append([d["案号"], v[0]])
        entries[k] = {"question": plan["search"], "selected": plan["selection"], "action": event["action"],
                      "revision": event["update"], "unsupported": issues,
                      "errors": [step["errors"] for step in event["attempts"]]}
    return {"basis": report["plan"], "forecast": report["sealed"], "valid": sum(p["ok"] for p in guesses),
            "records": entries, "applied": digest(report["book"])}


def assess(source, book, root, reports):
    _, signed, rows, forecasts, _ = submissions(source, book, root)
    if signed != read_json(reports / "submission.json"):
        raise ValueError("changed panel")
    if not (root / "valid/field/receipt.json").is_file():
        raise ValueError("finish evaluation first")
    with closing(Replay(root / "field.sqlite")) as model:
        seal = practice(root, book, source, model)
    with closing(Replay(root / "field_quiz.sqlite")) as model:
        quiz(root, model)
    ledger = evidence(root, book, source)
    exam = read_json(root / "field_study/quiz.json")
    new = read_json(root / "valid/field/sealed.json")["predictions"]["field"]
    receipt = {"original": digest(signed), "study": digest(ledger), "quiz": digest(exam),
               "clinical": seal, "code": reading.bundle([Path(__file__), Path(fieldwork.__file__)])}
    cases.freeze(reports / "field_study.json", ledger)
    cases.freeze(reports / "field_submission.json", receipt)
    actual, groups, multiple, vocabulary = reveal(source, rows, signed)
    raw, scores = count(new, actual, groups, multiple, vocabulary)
    comparisons = {}
    for arm in ("blank", "learned", "rag", "revised"):
        old = forecasts[arm]
        arrays, _ = count(old, actual, groups, multiple, vocabulary)
        stats = {k: paired(raw[k]-arrays[k], groups) for k in raw}
        stats["paired_valid"] = effects(new, old, range(len(actual)), actual)
        comparisons[arm] = stats
    stats = {"submission": digest(receipt), "measures": scores,
             "non_none": sum(p["ok"] and not p["answer"]["经验影响"].strip().startswith("无") for p in new),
             "comparisons": comparisons, "quiz": concept_score(root, {"field": exam["answers"]})["field"]}
    cases.freeze(reports / "field_result.json", stats)
    print("field results", digest(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["practice", "quiz", "score"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--book", type=Path, default=Path("runs/folio/sources") / casebook.NAME)
    p.add_argument("--reports", type=Path, default=Path("docs/folio"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "score":
        assess(args.source, args.book, args.out, args.reports)
    else:
        cache = "field_quiz.sqlite" if args.stage == "quiz" else "field.sqlite"
        with closing(consult.client(args.out / cache, args.workers)) as client:
            if args.stage == "practice":
                practice(args.out, args.book, args.source, client)
            else:
                quiz(args.out, client)
