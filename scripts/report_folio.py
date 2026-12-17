"""Bind predictions before scoring, and compare fixed baselines on exactly the same validation records."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from study_folio import materials

from tcm_evo.apprentice import cases, concepts, consult
from tcm_evo.folio import casebook, evaluation, lessons, reading, seminar
from tcm_evo.io import digest, read_json

BASELINES = {
    "SDPR": "sdpr/valid/s2_90", "SMGCN": "smgcn/valid/smgcn_200",
    "SMGCN-BCE": "smgcn_bce/valid/smgcn_bce_120",
    "LR": "controls/valid/text_lr", "kNN": "controls/valid/text_knn10",
    "legacy-agent": "text_llm/valid/bare", "legacy-RAG": "text_llm/valid/rag",
}
ARMS = (*evaluation.ARMS, "revised")
ID_ONLY = {"SDPR", "SMGCN", "SMGCN-BCE"}


def reference_forecasts(source, rows):
    directory = source / "exp"
    raw = read_json(directory / "inputs/valid.json")
    keys = {}
    for j in range(len(raw)):
        cid = f"valid_{j}"
        group = " ".join(raw[cid]["cues"])
        keys[cid] = group, digest((group, raw[cid]["text"]))
    receipt, selected = {}, {}
    for name, entry in BASELINES.items():
        payload = read_json(directory / entry / "predictions.json")
        col = 0 if name in ID_ONLY else 1
        key = {k: v[col] for k, v in keys.items()}
        preds = payload["rankings"]
        if (payload["cases"] != digest(list(key.items())) or payload["split"] != "valid"
                or set(preds) != set(key.values())):
            raise ValueError(f"unmatched reference {name}")
        if name in ID_ONLY:
            selection = read_json(directory / entry.split("/")[0] / "selection.json")
            if payload["metadata"]["epoch"] != selection["epoch"]:
                raise ValueError("different published checkpoint")
        if name.startswith("legacy") and payload["metadata"]["model"] != consult.MODEL:
            raise ValueError("different earlier model")
        projected = [preds[key[r.cid]] for r in rows]
        if any(len(v) < 10 or len(set(v)) != len(v) for v in projected):
            raise ValueError("incomplete baseline")
        selected[name] = projected
        receipt[name] = {"source": digest(payload), "subset": digest(projected)}
    return selected, receipt


def submissions(source, book, root):
    rows = reading.projection(source)
    forecasts, refs = reference_forecasts(source, rows)
    plans = {}
    for name in ARMS:
        context, prior = materials(name, root, book, rows)
        folder = root / "valid" / name
        if not (folder / "receipt.json").is_file():
            raise ValueError("finish arm "+name)
        # This verifies every chunk, prompt and seal without a model or any label read.
        plans[name] = reading.submit(root, rows, None, name, context, prior)
        forecasts[name] = read_json(folder / "sealed.json")["predictions"][name]
    lesson_books, memory, state = lessons.study(root, book)
    challenge = seminar.verified(root, book)
    records = []
    archive = {}
    for i, batch in enumerate(casebook.curriculum(casebook.chapter(book)), 1):
        folder = root / "lessons" / str(i)
        ids = [r.cid for r in batch]
        archive.update({k: memory[k] for k in ids})
        active = dict(lesson_books[i-2]) if i > 1 else {}
        review = read_json(folder / "review.json")
        changes = []
        available = list(active)
        for event in review["events"]:
            key = event["decision"]
            if key in ("defer", "invalid"):
                changes.append({"status": key, "errors": [v["errors"] for v in event["attempts"]]})
                continue
            d = event["attempts"][-1]["proposal"]
            lessons.check(d, archive, ids, available)
            if d["动作"] == "新增":
                if key != f"L{len(active)+1}":
                    raise ValueError("wrong accession")
            else:
                available.remove(key)
            active[key] = lessons.distilled(key, d)
            changes.append({"status": key, "entry": active[key]})
        if active != lesson_books[i-1]:
            raise ValueError("unreproducible notebook")
        records.append({"round": i, "source_ids": ids, "changes": changes})
    questions = concepts.questions(root)
    quiz = read_json(root / "quiz/sealed.json")
    extra = read_json(root / "quiz/revised.json")
    if (quiz["plan"]["questions"] != digest(questions) or quiz["plan"]["source"] != concepts.SHA
            or quiz["plan"]["state"] != digest(state) or extra["seminar"] != digest(challenge)
            or extra["questions"] != digest(questions)):
        raise ValueError("wrong concept quiz")
    answers = {**quiz["predictions"], "revised": extra["answers"]}
    for name, book_version in (("blank", {}), ("first", lesson_books[0]), ("learned", lesson_books[-1]),
                               ("revised", challenge["active"])):
        face = evaluation.concept_face(list(book_version.values()))
        for q, ans in zip(questions, answers[name], strict=True):
            body = {**q, "辨证札记": [consult.diagnostic_face(v) for v in face.values()]}
            if ans["prompt"] != digest(body):
                raise ValueError("mismatched concept prompt")
    decisions = []
    for i in range(1, len(seminar.drafts(root, len(records))[1])+1):
        e = read_json(root / "seminar" / f"{i}.json")
        decisions.append({"pair": e["pair"], "target": e.get("id"), "decision": e.get("choice", {})})
    history = {"source": casebook.SHA, "rounds": records, "decisions": decisions, "final": challenge["active"]}
    audit = read_json(source / "exp/inputs/audit.json")
    signed = {"model": consult.MODEL, "training": digest(state), "seminar": digest(challenge),
              "book": digest(history), "quiz": digest([quiz, extra]), "quiz_n": len(questions),
              "rows": [r.cid for r in rows], "baseline": refs, "forecast": plans, "input": digest(audit),
              "code": {**lessons.version(), **reading.bundle([
                  Path(__file__), Path(__file__).with_name("study_folio.py"), Path(evaluation.__file__),
                  Path(concepts.__file__), Path(seminar.__file__)])}}
    return history, signed, rows, forecasts, answers


def freeze(source, book, root, reports):
    history, signed, *_ = submissions(source, book, root)
    cases.freeze(reports / "notebook.json", history)
    cases.freeze(reports / "submission.json", signed)
    print("sealed", len(signed["rows"]), signed["quiz_n"], digest(signed))


def reveal(source, rows, manifest):
    directory = source / "upstream/SDPR/data/Herb"
    meta = read_json(source / "exp/inputs/audit.json")
    if manifest["input"] != digest(meta) or manifest["rows"] != [r.cid for r in rows]:
        raise ValueError("changed cohort")
    for name in ("sym_mapping.txt", "herb_mapping.txt", "valid_id.txt"):
        if reading.sha(directory / name) != meta["sha256"][name]:
            raise ValueError("reference data changed: "+name)

    def vocab(name):
        lines = (directory / (name+"_mapping.txt")).read_text(encoding="utf8").splitlines()
        return {int(i): term for term, i in (s.split() for s in lines)}

    symptoms, herbs = vocab("sym"), vocab("herb")
    desc = read_json(source / "exp/inputs/valid.json")
    answers, groups, multiple = {}, {}, {}
    lines = (directory / "valid_id.txt").read_text(encoding="utf8").splitlines()
    if len(lines) != len(desc):
        raise ValueError("number of rows")
    for i, line in enumerate(lines):
        cid = f"valid_{i}"
        first, second = line.strip().split("\t")
        cues = [symptoms[int(s)] for s in first.split()]
        if cues != desc[cid]["cues"]:
            raise ValueError("mismatched reference row")
        group = tuple(cues)
        ref = [herbs[int(s)] for s in second.split()]
        if not ref or len(ref) != len(set(ref)):
            raise ValueError("empty or duplicate label")
        answers[cid], groups[cid] = ref, group
        multiple.setdefault(group, []).append(ref)
    ids = [r.cid for r in rows]
    return [answers[c] for c in ids], [groups[c] for c in ids], multiple, set(herbs.values())


def row_metrics(pred, y, refs):
    if len(set(pred)) != len(pred):
        raise ValueError("duplicate predictions")
    result = {}
    for k in (5, 10):
        guess = set(pred[:k])
        best = max(refs, key=lambda ref: len(guess.intersection(ref)))
        for prefix, ref in (("", y), ("multi_", best)):
            count = len(guess.intersection(ref))
            result.update({prefix+f"p{k}": count/k, prefix+f"r{k}": count/len(ref),
                           prefix+f"f{k}": 2*count/(len(ref)+k)})
    return result


def overlaps(pred, y):
    return 2*len(set(pred).intersection(y))/(len(pred)+len(y))


def paired(d, groups):
    names = list(dict.fromkeys(groups))
    ix = {key: i for i, key in enumerate(names)}
    idx = np.asarray([ix[key] for key in groups])
    sums = np.bincount(idx, weights=d)
    nums = np.bincount(idx)
    ids = np.random.default_rng(42).integers(len(names), size=(10000, len(names)))
    deltas = sums[ids].sum(axis=1)/nums[ids].sum(axis=1)
    return {"difference": float(np.mean(d)), "wins": int(np.sum(d > 0)), "losses": int(np.sum(d < 0)),
            "ci95": np.percentile(deltas, [2.5, 97.5]).tolist()}


def results(forecasts, actual, groups, multiple, vocabulary):
    scores, observations, valid, effects = {}, {}, {}, {}
    for name, records in forecasts.items():
        agent = name in ARMS
        outputs = [reading.herbs(v) for v in records] if agent else records
        metrics = [row_metrics(p, y, multiple[g]) for p, y, g in zip(outputs, actual, groups, strict=True)]
        if agent:
            valid[name] = np.asarray([p["ok"] for p in records])
            for m, p, y in zip(metrics, outputs, actual, strict=True):
                m["set_f1"] = overlaps(p, y)
        cols = {k: np.asarray([m[k] for m in metrics]) for k in metrics[0]}
        scores[name] = {k: float(a.mean()) for k, a in cols.items()}
        observations[name] = cols
        if agent:
            words = [s for p in outputs for s in p]
            flags = [{"index": i, "statement": v["answer"]["经验影响"]}
                     for i, v in enumerate(records, 1)
                     if v["ok"] and not v["answer"]["经验影响"].strip().startswith("无")]
            effects[name] = flags
            scores[name].update({"valid": int(valid[name].sum()), "mean_size": len(words)/len(outputs),
                                 "out_of_vocabulary": sum(s not in vocabulary for s in words)/max(1, len(words)),
                                 "not_starting_with_none": len(flags)})
    tests = {}
    for start in ("learned", "revised"):
        tests[start] = {}
        for ctrl, other in observations.items():
            if start == ctrl:
                continue
            metrics = {}
            for key in ("p5", "f5", "f10", "set_f1"):
                if key not in other:
                    continue
                delta = observations[start][key]-other[key]
                comparison = paired(delta, groups)
                if ctrl in valid:
                    mask = valid[start] & valid[ctrl]
                    comparison["both"] = int(mask.sum())
                    comparison["on_valid"] = float(delta[mask].mean()) if mask.any() else None
                metrics[key] = comparison
            tests[start][ctrl] = metrics
    return {"n": len(actual), "symptom_groups": len(set(groups)), "measures": scores, "paired": tests}, effects


def concept_score(root, answers):
    rows = [r for r in concepts.data(root) if concepts.project(r) is not None]
    report = {}
    for arm, forecasts in answers.items():
        record = {"valid": sum(v["ok"] for v in forecasts),
                  "used": sum(bool(v["data"]["采用"]) for v in forecasts if v["ok"])}
        for key, name in concepts.TASKS.items():
            scores = []
            for r, pred in zip(rows, forecasts, strict=True):
                actual = set(re.findall("[A-J]", r["Answers of TCM "+name]))
                if not actual:
                    raise ValueError("empty clinical reference")
                guess = pred["data"][key] if pred["ok"] else []
                scores.append(overlaps(guess, actual))
            record[key] = {"macro_f1": sum(scores)/len(scores), "exact": scores.count(1.)}
        report[arm] = record
    return report


def score(source, book, root, reports):
    history, signed, rows, forecasts, quiz = submissions(source, book, root)
    if signed != read_json(reports / "submission.json") or history != read_json(reports / "notebook.json"):
        raise ValueError("different pre-score manifest")
    actual, groups, multiple, vocabulary = reveal(source, rows, signed)
    ptm, usage = results(forecasts, actual, groups, multiple, vocabulary)
    report = {"submission": digest(signed), "ptm": ptm, "quiz": concept_score(root, quiz),
              "self_reports": digest(usage)}
    cases.freeze(root / "usage.json", usage)
    cases.freeze(reports / "results.json", report)
    print("results", digest(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--book", type=Path, default=Path("runs/folio/sources") / casebook.NAME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reports", type=Path, default=Path("docs/folio"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else score)(args.source, args.book, args.out, args.reports)
