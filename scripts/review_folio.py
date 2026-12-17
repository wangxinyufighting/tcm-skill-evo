"""Post hoc review on the same development set. Never feed its outcomes to the learner."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import _bootstrap  # noqa: F401
import numpy as np
from replay_apprentice import Replay
from report_folio import overlaps, paired, reveal, row_metrics, submissions

from tcm_evo.apprentice import cases, consult
from tcm_evo.folio import casebook, discussion, reading
from tcm_evo.io import digest, read_json


def run(task, root, book, rows, llm):
    if task == "replicate":
        return reading.submit(root, rows, llm, "replicate", [[] for _ in rows], {})
    return discussion.run(root, book, rows, llm)


def verify_review(root, book, rows, before):
    plan, initial, active, _ = discussion.base(root, book, rows)
    work = root / "review"
    if plan != read_json(work / "plan.json") or initial != before:
        raise ValueError("different first answer")
    queries = read_json(work / "questions.json")
    receipts = read_json(work / "submission.json")
    outputs, actions = {}, {}
    for arm in ("question", "consult"):
        decisions = read_json(work / f"{arm}.json")
        saved = read_json(work / arm / "sealed.json")
        policy = {"plan": plan, "questions": digest(queries), "review": digest(decisions)}
        if (receipts[arm] != digest(saved) or saved["policy"] != digest(policy)
                or saved["plan"] != [r.to_dict() for r in rows]
                or saved["predictions"][arm] != [d["out"] for d in decisions]):
            raise ValueError("changed decisions")
        for r, q, d, original in zip(rows, queries, decisions, before, strict=True):
            if q["status"] == "ask":
                note = active[q["data"]["申请"]] if arm == "consult" else {}
                expected = {"主治": r.text, "原判": original["answer"], "疑点": q["data"], "查到的旧札记": note}
                if d["prompt"] != digest(expected) or q["data"]["引文"] not in r.text:
                    raise ValueError("different review")
            elif q["status"] == "invalid_request":
                if d["out"]["ok"]:
                    raise ValueError("invalid question scored")
            elif original != d["out"]:
                raise ValueError("unrequested revision")
            if d["action"] == "keep" and d["out"] != original:
                raise ValueError("unrequested change")
        outputs[arm] = saved["predictions"][arm]
        actions[arm] = [d["action"] for d in decisions]
    return outputs, queries, actions, receipts


def effects(a, b, mask, actual):
    eligible = [j for j in mask if a[j]["ok"] and b[j]["ok"]]
    p, f, changed = [], [], 0
    for j in eligible:
        x, y = reading.herbs(a[j]), reading.herbs(b[j])
        changed += set(x) != set(y)
        p.append((len(set(x[:5]).intersection(actual[j]))-len(set(y[:5]).intersection(actual[j])))/5)
        f.append(overlaps(x, actual[j])-overlaps(y, actual[j]))
    return {"rows": len(mask), "valid": len(p), "different": changed,
            "p5": sum(p)/len(p) if p else None, "set_f1": sum(f)/len(f) if f else None}


def count(records, actual, groups, multiple, vocabulary):
    p5, f5, f10, f1, unknown = [], [], [], [], 0
    for item, target, group in zip(records, actual, groups, strict=True):
        herbs = reading.herbs(item)
        m = row_metrics(herbs, target, multiple[group])
        p5.append(m["p5"])
        f5.append(m["f5"])
        f10.append(m["f10"])
        f1.append(overlaps(herbs, target))
        unknown += sum(s not in vocabulary for s in herbs[:5])
    arrays = {"p5": np.array(p5), "f5": np.array(f5), "f10": np.array(f10), "set_f1": np.array(f1)}
    return arrays, {"valid": sum(r["ok"] for r in records), "oov_first_five": unknown,
                    **{k: float(v.mean()) for k, v in arrays.items()}}


def diagnostics(source, root, book, reports, *, replay=False):
    _, signed, rows, forecasts, _ = submissions(source, book, root)
    if signed != read_json(reports / "submission.json"):
        raise ValueError("changed source trial")
    receipts = read_json(root / "valid/replicate/receipt.json")
    if receipts["seal"] != reading.submit(root, rows, None, "replicate", [[] for _ in rows], {}):
        raise ValueError("different replicate")
    forecasts["replicate"] = read_json(root / "valid/replicate/sealed.json")["predictions"]["replicate"]
    extra, queries, actions, proof = verify_review(root, book, rows, forecasts["blank"])
    forecasts.update(extra)
    if replay:
        with TemporaryDirectory() as d:
            with closing(Replay(root / "replicate.sqlite")) as llm:
                if run("replicate", Path(d), book, rows, llm) != receipts["seal"]:
                    raise ValueError("replicate replay failed")
            with closing(Replay(root / "discussion.sqlite")) as llm:
                if run("discussion", root, book, rows, llm) != proof:
                    raise ValueError("review replay failed")
    seal = {"previous": digest(signed), "replicate": receipts, "review": proof,
            "code": reading.bundle([Path(__file__), Path(discussion.__file__)])}
    cases.freeze(reports / "review_submission.json", seal)
    actual, groups, multiple, vocabulary = reveal(source, rows, signed)
    scores, raw, usage, tests = {}, {}, {}, {}
    for arm in ("blank", "replicate", "first", "learned", "revised", "reason", "rag", "question", "consult"):
        records = forecasts[arm]
        raw[arm], scores[arm] = count(records, actual, groups, multiple, vocabulary)
        if arm in ("first", "learned", "revised", "rag", "reason"):
            usage[arm] = {}
            for name in ("none", "other"):
                ids = [i for i, v in enumerate(records)
                       if v["ok"] and v["answer"]["经验影响"].strip().startswith("无") == (name == "none")]
                usage[arm][name] = effects(records, forecasts["blank"], ids, actual)
        if arm in ("question", "consult", "replicate"):
            scores[arm]["vs_initial"] = effects(records, forecasts["blank"], range(len(rows)), actual)
    for ctrl in ("blank", "replicate", "question", "learned", "revised"):
        tests[ctrl] = {k: paired(raw["consult"][k]-raw[ctrl][k], groups) for k in raw["consult"]}
    followup = []
    for j, q in enumerate(queries):
        if q["status"] != "ask":
            continue
        followup.append({"index": j+1, "note": q["data"]["申请"],
                         "review": {key: actions[key][j] for key in actions},
                         "p5": {key: float(raw[key]["p5"][j]) for key in ("blank", "question", "consult")},
                         "set": {key: float(raw[key]["set_f1"][j]) for key in ("blank", "question", "consult")}})
    detail = {"submission": digest(seal), "measures": scores, "study_usage": usage,
              "queries": dict(Counter(q["status"] for q in queries)), "actions": {k: dict(Counter(v))
              for k, v in actions.items()}, "changes": followup, "paired": tests}
    cases.freeze(reports / "diagnostics.json", detail)
    print("diagnostics", digest(detail))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["replicate", "discussion", "score", "replay"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--book", type=Path, default=Path("runs/folio/sources") / casebook.NAME)
    p.add_argument("--reports", type=Path, default=Path("docs/folio"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage in ("replicate", "discussion"):
        with closing(consult.client(args.out / (args.stage+".sqlite"), args.workers)) as client:
            run(args.stage, args.out, args.book, reading.projection(args.source), client)
    else:
        diagnostics(args.source, args.out, args.book, args.reports, replay=args.stage == "replay")
