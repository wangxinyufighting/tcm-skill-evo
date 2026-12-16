"""Independently audit the published metrics and local edits. Never propose or select a policy."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from check_sdpr_metrics import SOURCE, TEST, Frozen, original_metrics, references
from compare_case_skills import match
from hba_cases import cases
from learn_scoped import DOCS, EXP, prepare
from scoped_policy import files

from tcm_evo.caseskills import local_actions as ops
from tcm_evo.caseskills import local_learning as learner
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.io import digest, read_json, save_json


def practice(exp, policy):
    """Read the actual, already committed practice forecasts, including all failed probes."""
    rows, env = prepare(exp, "42", "practice")
    history = policy["studies"]["42"]["practice"]["shown"]
    totals = {}
    for i, (ids, past) in enumerate(zip(schedule(rows, 8), history, strict=True)):
        raw = read_json(exp / "scoped/42/shown/rollouts" / f"{i:02d}.json")
        if digest(raw) != past["rollout"]:
            raise ValueError("practice rankings changed")
        sub = [rows[j] for j in ids]
        key, hits = learner.reveal(sub, {k: np.asarray(raw["rankings"][k]) for k in ops.PROBES})
        if key != past["reveal"]:
            raise ValueError("practice labels changed")
        for name in ("head_low", "head_high"):
            active = ops.scope(env, name)[ids]
            part = totals.setdefault(name, {"n": 0, "gain": {}})
            part["n"] += int(active.sum())
            for arm, measure in hits.items():
                counts = part["gain"].get(arm, [0, 0])
                part["gain"][arm] = ((measure-hits["uniform"])[active].sum(0)+counts).tolist()
    return totals


def count(hits, missed_head, size):
    """Cumulative per-position hits, independent of the set-overlap scorer."""
    cumulative = hits.cumsum(axis=1)
    result = {"tail5": float(missed_head[:, :5].sum()/(5*len(hits)))}
    for k in (5, 10, 20):
        h = cumulative[:, k-1]
        result[f"p{k}"] = float(h.sum()/(k*len(h)))
        result[f"r{k}"] = float((h/size).mean())
        result[f"f{k}"] = float((2*h/(size+k)).mean())
    return result, cumulative[:, [4, 19]]


def recount(predictions, cases, head):
    n = len(cases)
    found = np.zeros((n, 20), dtype=bool)
    tail = np.zeros_like(found)
    sizes = np.zeros(n)
    for i, (key, labels) in enumerate(cases):
        names = predictions[key]
        if len(set(names)) != len(names) or len(names) > 20:
            raise ValueError("invalid ranking")
        sizes[i] = len(labels)
        for j, name in enumerate(names):
            if name in labels:
                found[i, j] = True
                tail[i, j] = name not in head
    return count(found, tail, sizes)


def switching(counts, active):
    """Positive and negative changes if forced on every row, and how many the trigger takes."""
    d = counts["always"]-counts["first"]
    taken = counts["agent"]-counts["first"]
    if not np.array_equal(taken, np.where(active[:, None], d, 0)):
        raise ValueError("expected at most one local edit per learned policy")
    out = {}
    for col, k in enumerate((5, 20)):
        out[str(k)] = {}
        for key, mask in [("inside", active), ("outside", ~active)]:
            delta = d[mask, col]
            out[str(k)][key] = {
                "n": int(mask.sum()), "more_rows": int((delta > 0).sum()), "fewer_rows": int((delta < 0).sum()),
                "added_hits": int(delta.clip(min=0).sum()), "lost_hits": int(-delta.clip(max=0).sum()),
                "net_hits": int(delta.sum())}
    return out


def author(rows, pred, reference, evaluation, test):
    model = Frozen(rows, pred)
    actual = evaluation(model, np.zeros((len(rows), 1)), test, repeat=1)
    metrics = {f"sdpr_{k}{cut}": float(actual[src][j])
               for src, k in [("precision", "p"), ("recall", "r")] for j, cut in enumerate((5, 20))}
    err = max(abs(reference[k]-v) for k, v in metrics.items())
    if not err < 1e-10:
        raise ValueError("different author scores")
    return {"checked": metrics, "max_error": err, "unfilled": model.dummies}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=EXP)
    p.add_argument("--docs", type=Path, default=DOCS)
    a = p.parse_args()
    scored = read_json(a.docs / "scores.json")
    policy = read_json(a.docs / "lock.json")
    submitted = read_json(a.docs / "submitted.json")
    if scored["submitted"] != digest(submitted) or submitted["policy"] != digest(policy):
        raise ValueError("wrong report")
    result = {"scores": digest(scored), "probe_42": practice(a.exp, policy), "splits": {},
              "sdpr_source_sha256": SOURCE, "test_id_sha256": TEST, "upstream": {}}
    old = read_json(DOCS.parent / "hba/scores.json")["seeds"]
    official = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
    groups = references(DEFAULT_DATA / "test_id.txt")
    for name, signed in submitted["studies"].items():
        study, split = name.split("_")
        sdpr = study == "sdpr"
        if sdpr:
            past, rows = [load(DEFAULT_DATA, part, a.exp / "inputs") for part in ("train", split)]
            report = scored["sdpr"][split]
        else:
            past, rows = [cases(a.exp / "hba", int(study), part, blind=False) for part in ("train", split)]
            report = scored["hba"][split]["runs"][study]
        if digest([(r.cid, r.herbs) for r in rows]) != report["labels"]:
            raise ValueError("label mismatch")
        inputs = [(r.key, set(r.herbs)) for r in rows]
        head = {h for h, _ in Counter(h for r in past for h in r.herbs).most_common(20)}
        main_arms, external = files(a.exp, study, split)
        paths = {**main_arms, **external}
        if set(paths) != set(signed["rankings"]) or set(paths) != set(report["scores"]):
            raise ValueError("missing methods")
        differences, counts = [], {}
        for method, path in paths.items():
            prediction = match(path, rows)
            if digest(prediction) != signed["rankings"][method]:
                raise ValueError("different submission")
            values, count_by_row = recount(prediction, inputs, head)
            expected = report["scores"][method]
            if not sdpr and split == "test" and method in ("previous", "uniform", *external):
                before = old[study]["agent" if method == "previous" else method]
                differences_old = [abs(before[k]-expected[k]) for k in values]
                if not max(differences_old) < 1e-10:
                    raise ValueError("different scores for historical controls")
            differences.extend(abs(v-expected[k]) for k, v in values.items())
            if method in ("always", "agent", "first"):
                counts[method] = count_by_row
            if sdpr and split == "test" and method in ("agent", "agent_joint", "uniform_joint"):
                result["upstream"][method] = author(rows, prediction, expected, official, groups)
        if not max(differences) < 1e-10:
            raise ValueError("row metric disagreement")
        masks = read_json(a.exp / "scoped" / study / split / "frozen.json")["masks"]
        if digest(masks) != signed["activations"] or len(masks) > 1:
            raise ValueError("study requires zero or one local rule")
        active = np.asarray(masks[0], bool) if masks else np.zeros(len(rows), bool)
        impact = switching(counts, active)
        result["splits"][name] = {"rankings": len(paths), "row_metrics": len(differences),
                                  "max_error": max(differences), "forced_edits": impact}
        print(name, len(differences), max(differences), flush=True)
    save_json(a.docs / "audit.json", result)


if __name__ == "__main__":
    main()
