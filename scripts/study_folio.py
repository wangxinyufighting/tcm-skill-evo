"""Study, evaluate and exactly replay the historical case learning experiment."""
from __future__ import annotations

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import _bootstrap  # noqa: F401
from replay_apprentice import Replay

from tcm_evo.apprentice import cases, concepts, consult
from tcm_evo.folio import casebook, evaluation, lessons, reading, seminar
from tcm_evo.io import digest

# Same model and task for all arms. Preserve the original per-stage cache boundaries.
STAGES = {"blank": "responses", "learn": "responses", "learned": "responses",
          "first": "controls", "quiz": "controls", "rag": "controls",
          "seminar": "revision", "revised": "revision", "quiz_revised": "ablation",
          "reason": "ablation"}


def materials(arm, root, book, rows):
    if arm == "revised":
        result = seminar.verified(root, book)
        contents = list(result["active"].values())
        return [contents for _ in rows], {"seminar": digest(result)}
    return evaluation.prepare(arm, root, book, rows)


def stage(task, root, book, rows, llm):
    if task == "learn":
        lessons.study(root, book, llm)
    elif task == "seminar":
        if seminar.seminar(root, book, llm) != seminar.verified(root, book):
            raise ValueError("failed reconstruction")
    elif task == "quiz":
        evaluation.quiz(root, book, llm)
    elif task == "quiz_revised":
        notes = seminar.verified(root, book)
        face = evaluation.concept_face(list(notes["active"].values()))
        quiz = concepts.questions(root)
        answers = llm.map(lambda q: concepts.answer(llm, q, face), quiz)
        cases.freeze(root / "quiz/revised.json", {"seminar": digest(notes), "questions": digest(quiz),
                                                    "answers": answers})
    else:
        material, source = materials(task, root, book, rows)
        print(reading.submit(root, rows, llm, task, material, source))


def replay(source, book, root, reports):
    from report_folio import freeze, score

    rows = reading.projection(source)
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "public").mkdir()
        shutil.copyfile(root / "public" / concepts.NAME, tmp / "public" / concepts.NAME)
        calls = 0
        for task, name in STAGES.items():
            with closing(Replay(root / (name+".sqlite"))) as llm:
                stage(task, tmp, book, rows, llm)
                calls += llm.calls
        freeze(source, book, tmp, reports)
        score(source, book, tmp, reports)
        print("Matched published study, forecasts and scores using", calls, "cached responses.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["all", "replay", *STAGES])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="Runs directory of archived SDPR reproduction")
    p.add_argument("--book", type=Path, default=Path("runs/folio/sources") / casebook.NAME)
    p.add_argument("--reports", type=Path, default=Path("docs/folio"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.stage == "replay":
        replay(args.source, args.book, args.out, args.reports)
        return
    casebook.fetch(args.book)
    rows = reading.projection(args.source)
    for key in (STAGES if args.stage == "all" else [args.stage]):
        if key.startswith("quiz"):
            concepts.data(args.out, download=True)
        with closing(consult.client(args.out / (STAGES[key]+".sqlite"), args.workers)) as agent:
            stage(key, args.out, args.book, rows, agent)


if __name__ == "__main__":
    main()
