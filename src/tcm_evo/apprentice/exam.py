"""Compare the frozen agent, its notebook and case retrieval on unseen descriptions."""
from __future__ import annotations

from pathlib import Path

from ..io import digest, directory_lock, read_json
from . import cases, consult, stream


def retrieve(obs, history, k=3):
    """Raw case retrieval control, never called when learning or consulting the notebook."""
    prior = [cases.Observation.from_dict(item["case"]) for item in history]
    cases.isolate(prior, [obs])

    def tokens(text):
        return {text[i:i+2] for i in range(len(text)-1)}

    needle = tokens(obs.text)

    def distance(item):
        terms = tokens(item["case"]["text"])
        return -len(terms & needle)/max(1, len(terms | needle)), item["case"]["cid"]

    return [{"主治": item["case"]["text"], "原方": item["herbs"]} for item in sorted(history, key=distance)[:k]]


def rerun(llm, obs, original):
    """Hold actual diagnosis and principle fixed. Withhold all second-stage card fields."""
    if original.get("error") == "invalid_diagnosis" or not original["辨证立法"]["采用"]:
        return original
    d = original["辨证立法"]
    body = {"主治": obs.text, "辨证立法": d, "已选札记": []}
    f = consult.ask(llm, consult.FORMULATE, body, "formulate")
    result = {"初读": original["初读"], "辨证立法": d, "复读": digest(body), "组方遣药": f, "ok": consult.valid_formula(f)}
    if not result["ok"]:
        result["error"] = "invalid_formula"
    return result


def names(cards, forecast):
    """Names from exactly the cards the full agent selected. No roles, indications or order."""
    result = set()
    if forecast.get("error") != "invalid_diagnosis":
        for choice in forecast["辨证立法"]["采用"]:
            note = cards[choice["编号"]]
            result.update(p[1] for p in note["配伍"])
            if note["加减取舍"]:
                result.add(note["加减取舍"]["药名"])
    return sorted(result)


def examine(llm, first_client, base, *, path=cases.FILE):
    batches, dev = cases.cohort(path)
    folder = base / "lessons"
    state = read_json(folder / "state.json")
    if len(state["steps"]) != len(batches):
        raise ValueError("finish training before freezing any comparisons")
    library, history, _ = stream.learn(batches, None, folder, path=path)
    first = read_json(folder / "1/after.json")["library"]["active"]
    current = library["active"]
    commitment = {"state": digest(state), "first": digest(first), "final": digest(current),
                  "code": digest(Path(__file__).read_text(encoding="utf8"))}
    directory = base / "assessment"
    cases.isolate([cases.Observation.from_dict(h["case"]) for h in history], dev)
    predictions = {}
    with directory_lock(directory):
        for name, api, cards in (("blank", llm, []), ("first", first_client, list(first.values())),
                                 ("notebook", llm, list(current.values()))):
            values = api.map(lambda row, api=api, cards=cards: consult.consult(api, row, cards), dev)
            predictions[name] = values
            cases.seal(directory / name, dev, commitment, {name: values})
            print(name, len(values), sum(v["ok"] for v in values), flush=True)

        def control(i, name):
            obs = dev[i]
            result = predictions["notebook"][i]
            if name == "principle":
                return rerun(llm, obs, result)
            if name == "names":
                words = names(current, result)
                if not words:
                    return predictions["blank"][i]
                return consult.consult(llm, obs, [], reference={"可参考药名": words})
            if name != "rag":
                raise ValueError("unknown control")
            return consult.consult(llm, obs, [], reference={"相近方书记录": retrieve(obs, history)})

        for name in ("rag", "principle", "names"):
            values = llm.map(lambda i, name=name: control(i, name), list(range(len(dev))))
            predictions[name] = values
            cases.seal(directory / name, dev, commitment, {name: values})
            print(name, len(values), sum(v["ok"] for v in values), flush=True)
        stamp = cases.seal(directory, dev, commitment, predictions)
        receipt = {"receipt": stamp, "plan": digest([r.to_dict() for r in dev]), "n": len(dev),
                   "methods": {k: digest(v) for k, v in predictions.items()}, **commitment}
        cases.freeze(directory / "submission.json", receipt)
        return receipt
