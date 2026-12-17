"""A shared open-ended task and a separate test of syndrome and pathogenesis recognition."""
from __future__ import annotations

from pathlib import Path

from ..apprentice import cases, concepts
from ..io import digest, read_json
from . import casebook, lessons, reading

ARMS = ("blank", "first", "learned", "rag", "reason")


def strip_prescriptions(notes):
    cleaned = []
    for note in notes:
        cases_used = [{k: v for k, v in p.items() if k not in ("组方", "配伍")} for p in note["两案"]]
        cleaned.append({**note, "两案": cases_used})
    return cleaned


def neighbors(text, memory, k=4):
    def features(desc):
        seq = "".join(c for c in desc if c.isalnum())
        return {seq[i:i+n] for n in (1, 2) for i in range(len(seq)-n+1)}

    needle = features(text)

    def distance(cid):
        v = features(memory[cid]["观察"])
        return -len(needle & v)/max(1, len(needle | v)), cid

    return sorted(memory, key=distance)[:k]


def first_lesson(root):
    status = read_json(root / "lessons/state.json")
    step = status["steps"][0]
    result = read_json(root / "lessons/1/review.json")
    if (status["signature"]["code"] != lessons.version() or step["review"] != digest(result)
            or status["signature"]["source"] != casebook.SHA):
        raise ValueError("wrong first lesson")
    return list(result["book"].values()), step


def prepare(arm, root, book, rows):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "blank":
        return [[] for _ in rows], {}
    lines = casebook.chapter(book)
    batches = casebook.curriculum(lines)
    cases.isolate([r for batch in batches for r in batch], rows)
    if arm == "first":
        cards, first = first_lesson(root)
        return [cards for _ in rows], {"first": digest(first)}
    sequence, memory, state = lessons.study(root, book)
    provenance = {"state": digest(state)}
    if arm == "rag":
        materials = [[{"编号": k, **memory[k]} for k in neighbors(r.text, memory)] for r in rows]
    else:
        cards = list(sequence[-1].values())
        if not cards:
            raise ValueError("no lessons to assess")
        cards = strip_prescriptions(cards) if arm == "reason" else cards
        materials = [cards for _ in rows]
    return materials, provenance


def run(arm, root, book, rows, llm):
    materials, provenance = prepare(arm, root, book, rows)
    return reading.submit(root, rows, llm, arm, materials, provenance)


def concept_face(active):
    # Use the same question and answer checker as the previous external exercise.
    return {n["编号"]: {"编号": n["编号"], "版本": 1, "辨证线索": n["问题"],
                        "证候": [p["线索"] for p in n["两案"]],
                        "病机": [p["辨证"] for p in n["两案"]],
                        "鉴别边界": n["分歧"], "治法": [p["立法"] for p in n["两案"]],
                        "尚待核实": n["失效条件"]} for n in active}


def quiz(root, book, llm):
    sequence, _, state = lessons.study(root, book)
    questions = concepts.questions(root)
    plan = {"questions": digest(questions), "state": digest(state), "source": concepts.SHA,
            "code": reading.bundle([Path(__file__), Path(concepts.__file__)]), "n": len(questions)}
    directory = root / "quiz"
    cases.freeze(directory / "plan.json", plan)
    results = {}
    for arm, history in (("blank", {}), ("first", sequence[0]), ("learned", sequence[-1])):
        cards = concept_face(list(history.values()))
        answers = llm.map(lambda q, c=cards: concepts.answer(llm, q, c), questions)
        cases.freeze(directory / (arm+".json"), {"plan": digest(plan), "answers": answers})
        results[arm] = answers
        print("quiz", arm, len(answers), sum(a["ok"] for a in answers), flush=True)
    sealed = {"plan": plan, "predictions": results}
    cases.freeze(directory / "sealed.json", sealed)
    return digest(sealed)
