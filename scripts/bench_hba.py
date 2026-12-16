"""Lock five independent training runs, commit all PTM rankings, then score the published HBA-Net protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match
from hba_cases import BASE, SEEDS, cases, freeze, seed_cases

from tcm_evo.caseskills import credit, exchange, readings
from tcm_evo.caseskills.agent import MODEL, forecast
from tcm_evo.caseskills.benchmark import publish
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.transfer import plan
from tcm_evo.io import digest, read_json, save_json

EXTERNAL = ("LR", "text_knn10", "text_knn50")
MEASURES = tuple(f"{key}{k}" for k in (5, 10, 20) for key in ("p", "r", "f")) + ("tail5",)
DOCS = Path("docs/case_skills/hba")


def export(base, dest):
    db = sqlite3.connect((base / "training.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    replies = {}
    try:
        for key, value in db.execute("SELECT key, value FROM responses"):
            raw = json.loads(value)
            data = raw["data"]
            if not raw["ok"]:
                replies[key] = None
                continue
            if set(data) == {"rank"}:
                if not all(isinstance(s, str) and len(s) < 20 for s in data["rank"]):
                    raise ValueError("bad prior")
            elif set(data) == {"skills"}:
                for item in data["skills"]:
                    if set(item) != {"lesson", "cut", "brief", "rich"} or len(json.dumps(item)) > 4200:
                        raise ValueError("unexpected output")
                    if any(set(item[k]) != {"votes", "gain", "power", "contrast"} for k in ("brief", "rich")):
                        raise ValueError("unexpected action")
            else:
                raise ValueError("unexpected training message")
            replies[key] = data
    finally:
        db.close()
    freeze(dest, replies)


def read_trajectory(folder, practice, masked):
    state = read_json(folder / "state.json")
    if (len(state["history"]) != 6 or state["config"]["inputs"] != digest(plan(practice))
            or state["config"]["masked"] != masked or state["config"]["prompt"] != digest(exchange.PROMPT)):
        raise ValueError("wrong learner history")
    groups = exchange.schedule(practice, 6)
    if state["config"]["schedule"] != digest(groups):
        raise ValueError("wrong practice order")
    for i, h in enumerate(state["history"]):
        payload = read_json(folder / "rollouts" / f"{i:02d}.json")
        rows = [practice[j] for j in groups[i]]
        if (digest(payload) != h["rollout"] or payload["plan"] != plan(rows)
                or digest([(c.cid, c.herbs) for c in rows]) != h["reveal"]):
            raise ValueError("inconsistent trial")
    return state


def decisions(shown, hidden):
    def program(state, key):
        return exchange.PROBES["start"] if key == "start" else state["cards"][key]
    first = next((h["selected"] for h in shown["history"] if h["selected"] != "start"), "start")
    return {"agent": program(shown, shown["active"]), "masked": program(hidden, hidden["active"]),
            "relaxed": program(shown, shown["loose"]), "first": program(shown, first),
            "span": exchange.PROBES["start"], "uniform": exchange.PROBES["uniform"]}


def policies(base, out, source):
    prior = forecast(Replay(out / "training.json"), exchange.COLD)
    code = [Path(mod.__file__) for mod in (credit, exchange, readings)]
    code += [Path(__file__).with_name(name) for name in ("learn_hba.py", "hba_cases.py", "bench_hba.py")]
    result = {"model": MODEL, "code": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                       for p in code}, "primary": "agent mean row P@5",
              "controls": list(EXTERNAL), "dataset": read_json(base / "dataset.json"), "runs": {}}
    for seed in SEEDS:
        prefix, practice = seed_cases(base, seed, prior)
        states = {name: read_trajectory(source / str(seed) / name, practice, name == "hidden")
                  for name in ("shown", "hidden")}
        study = {"prefix": len(prefix), "practice": len(practice),
                 "queries": digest(plan(cases(base, seed, "test"))), "programs": decisions(**states),
                 "traces": {}}
        for name, state in states.items():
            history = []
            for row in state["history"]:
                history.append({k: row[k] for k in ("active", "selected", "loose", "relaxed", "n")})
                history[-1]["hits"] = {key: row["totals"][key]
                                       for key in (row["active"], row["loose"], "uniform", "start")}
            study["traces"][name] = {"state": digest(state), "history": history,
                                     "valid": len(state["cards"]), "active": state["active"]}
        result["runs"][str(seed)] = study
    return result


def predict(base, lock, seed):
    entry = lock["runs"][str(seed)]
    train, rows = cases(base, seed, "train", blind=False), cases(base, seed, "test")
    if digest(plan(rows)) != entry["queries"]:
        raise ValueError("changed test inputs")
    folder = base / str(seed)
    env = readings.hydrate(readings.compile_books(folder / "evaluation", train, [], rows), slice(None))
    dest = folder / "evaluation"
    hashes = {}
    for name, rule in entry["programs"].items():
        rank = {}
        for c, values in zip(rows, exchange.predict(env, rule), strict=True):
            herb_names = [c.vocabulary[i] for i in values]
            if rank.setdefault(c.key, herb_names) != herb_names:
                raise ValueError("conflicting ranks for identical inputs")
        hashes[name] = digest(rank)
        publish(dest / name, rows, rank, score=False, arm=name, lock=digest(lock))
    freeze(dest / "submitted.json", hashes)
    print(seed, "committed", flush=True)


def submissions(base, lock):
    all_hashes = {}
    for seed in SEEDS:
        path = base / str(seed)
        frozen = read_json(path / "evaluation/submitted.json")
        if set(frozen) != set(lock["runs"][str(seed)]["programs"]):
            raise ValueError("missing arms")
        rows = cases(base, seed, "test")
        hashes = {}
        for name in [*frozen, *EXTERNAL]:
            root = "controls" if name in EXTERNAL else "evaluation"
            file = path / root / name / "predictions.json"
            hashes[name] = digest(match(file, rows))
            if name in frozen and (hashes[name] != frozen[name] or read_json(file)["metadata"] != {
                    "arm": name, "lock": digest(lock)}):
                raise ValueError("ranking drift")
        all_hashes[str(seed)] = hashes
    return {"lock": digest(lock), "rankings": all_hashes}


def metric(rows, ranks, head):
    """Per-row P, R and F1 as in HBA-Net evaluate.py, not F1 of the aggregate P and R."""
    scores = []
    for c in rows:
        y, predicted = set(c.herbs), ranks[c.key]
        if len(predicted) != len(set(predicted)) or len(predicted) > 20:
            raise ValueError("invalid list")
        item = []
        for k in (5, 10, 20):
            hits = len(y & set(predicted[:k]))
            item.extend([hits/k, hits/len(y), 2*hits/(k+len(y))])
        item.append(len((y & set(predicted[:5])) - head)/5)
        scores.append(item)
    return dict(zip(MEASURES, np.mean(scores, axis=0).tolist(), strict=True))


def evaluate(base, locked):
    results = {}
    for seed in SEEDS:
        train = cases(base, seed, "train", blind=False)
        head = {h for h, _ in Counter(h for r in train for h in r.herbs).most_common(20)}
        rows = cases(base, seed, "test", blind=False)
        trial = {}
        for name, checksum in locked["rankings"][str(seed)].items():
            root = "controls" if name in EXTERNAL else "evaluation"
            ranks = match(base / str(seed) / root / name / "predictions.json", rows)
            if digest(ranks) != checksum:
                raise ValueError("changed after commitment")
            trial[name] = metric(rows, ranks, head)
        results[str(seed)] = trial
    combined = {}
    for name in results[str(SEEDS[0])]:
        measures = {}
        for key in MEASURES:
            x = np.array([r[name][key] for r in results.values()])
            d = np.array([r["agent"][key] for r in results.values()])-x
            measures[key] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                             "agent_delta": float(d.mean()), "agent_wins": int((d > 0).sum())}
        combined[name] = measures
        print(name, [round(measures[k]["mean"]*100, 3) for k in MEASURES], flush=True)
    return {"submissions": digest(locked), "seeds": results, "aggregate": combined}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["lock", "predict", "audit", "commit", "score"])
    parser.add_argument("--exp", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=DOCS)
    parser.add_argument("--source", type=Path, help="alternative offline training trajectories for audit")
    a = parser.parse_args()
    if a.source and a.job != "audit":
        parser.error("--source is only for auditing")
    if a.job == "lock":
        export(a.exp, a.out / "training.json")
    lock = policies(a.exp, a.out, a.source or a.exp)
    path = a.out / "lock.json"
    if a.job == "lock":
        freeze(path, lock)
    if read_json(path) != lock:
        raise ValueError("dataset, seed, code or trajectory drift")
    print("verified", digest(lock), flush=True)
    if a.job == "predict":
        for seed in SEEDS:
            predict(a.exp, lock, seed)
    if a.job in ("commit", "score"):
        manifest = submissions(a.exp, lock)
        dest = a.out / "submitted.json"
        if a.job == "commit":
            freeze(dest, manifest)
        elif manifest != read_json(dest):
            raise ValueError("predictions no longer match")
        else:
            save_json(a.out / "scores.json", evaluate(a.exp, manifest))


if __name__ == "__main__":
    main()
