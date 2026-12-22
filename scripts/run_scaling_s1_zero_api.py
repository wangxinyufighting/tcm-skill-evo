"""S1, offline only. Prepare and deduplicate with prepare_scaling_s1_zero_api.py first."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

from scaling_s1_guard import (
    AUDIT, DOCS, GOLD, ORDER, OUT, PTM, UNIQUE, WORK, atomic, digest, offline,
    read, require, rows, save, sha,
)

L1 = [100, 250, 500, 1000, 1800]
MIX = [500, 2000, 6000, 18000]
CLASSIC = [500, 2000, 5000, 15000]
STRESS = [500, 1000, 1800]
GRIDS = {"batch_A": [30, 80, 200, 400], "batch_B": [30, 100, 250, 500]}
SEALS = OUT / "sealed"
MAIN = OUT / "predictions.json"
NOVEL = OUT / "arrival.json"
MODEL = Path(__file__).resolve().parents[1] / "src/rskill/methods/archskill_scaling.py"
BASELINES = ("Casebook-25", "Casebook-5%", "Case-RAG-5", "kNN-10")


def source():
    a = read(OUT / "whitelist.json")
    b = read(OUT / "unique.json")
    for path in (WORK, ORDER):
        require(digest(path) == a["sha256"][path.name], "working input digest mismatch")
    require(digest(UNIQUE) == b["sha256"] and b["source_sha256"] == a["sha256"][PTM.name])
    require(not b["after"]["text_key_overlap"])
    for item in ("work_frozen", "train_val"):
        require(set(a["gancao"]["isolation"][item].values()) == {0})
    return dict(materialization=a, dedup=b)


def dataset(ptm, reveal=False):
    tr, va = [], []
    for r in rows(UNIQUE if ptm else WORK):
        require(r["split"] in ("train", "val"))
        if ptm:
            r = dict(case_id=r["cid"], doctor_id="", text=r["desc"].strip(),
                     split=r["split"], herbs=r["herbs"])
        if r["split"] == "train":
            tr.append(r)
        elif reveal:
            va.append(r)
        else:
            va.append({k: r[k] for k in ("case_id", "doctor_id", "text")})
    return tr, va


def shuffled(seq):
    result = list(seq)
    random.Random(42).shuffle(result)
    return result


def fingerprint(seq):
    return sha("\n".join(r["case_id"] for r in seq))


def flows(tr, va, ptm=False, targets=None):
    if ptm:
        yield "PTM", shuffled(tr), va, CLASSIC, None
        return
    p1 = read(ORDER)
    for d in DOCS:
        cases = sorted((r for r in tr if r["doctor_id"] == d), key=lambda r: r["case_id"])
        require([r["case_id"] for r in cases[:500]] == p1[d]["train"])
        val = [r for r in va if r["doctor_id"] == d]
        require(len(val) == 200 and len({r["case_id"] for r in val} & set(p1[d]["val"])) == 100)
        if targets is None:
            yield d, cases, val, L1, None
        else:
            for ix, disease in enumerate(targets[d]):
                regular = shuffled([r for r in cases if disease not in r["disease"]])
                novel = [r for r in cases if disease in r["disease"]]
                require(len(regular) >= 500 and len(novel) >= 20)
                order = regular[:500] + shuffled(regular[500:] + novel)
                require(not any(disease in r["disease"] for r in order[:500]))
                yield f"{d}_arrival{ix+1}", order, val, STRESS, disease
    if targets is None:
        yield "Gancao", shuffled(tr), va, MIX, None


def select_arrivals(tr, va, rationale):
    target = {}
    for doc in DOCS:
        support = Counter(h for r in tr if r["doctor_id"] == doc for h in set(r["disease"]))
        freq = Counter(h for r in va if r["doctor_id"] == doc for h in set(rationale[r["case_id"]]["disease"]))
        n = sum(r["doctor_id"] == doc for r in tr)
        # Protocol set before accessing support: prefer >=10 val; fall back to >=5.
        candidates = [h for h in freq if 20 <= support[h] <= n-500 and freq[h] >= 5]
        top = sorted(candidates, key=lambda h: (-freq[h], -support[h], h))
        require(top, "no disease with adequate support")
        target[doc] = [h for h in top if freq[h] >= 10][:2] or top[:1]
    return target


def laws(name, i, n):
    if name in DOCS:
        return {"batch_fixed": 30, "batch_sqrt": math.ceil(3*math.sqrt(n)),
                "batch_20": math.ceil(n/20)}
    return {g: sizes[i] for g, sizes in GRIDS.items()}


def seal(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0, compresslevel=2) as out:
            out.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return digest(path)


def predict_flow(name, train, val, sizes, target):
    from archskill_scaling import Node, Online
    state = Online(100 if name in DOCS or target else 500)
    batch_cost = Counter()
    nodes = []
    seen = set()
    for i, nominal in enumerate(sizes):
        n = min(nominal, len(train))
        if n in seen:
            continue
        seen.add(n)
        start = perf_counter()
        for r in train[len(state.herbs):n]:
            state.observe(r["text"], r["herbs"], r["split"])
        audit = state.audit()
        node = Node(state, [r["text"] for r in val])
        base = node.baselines(train[:n], stress=target is not None)
        libs = {"incremental": node.arch()}
        if not target:
            for method, k in laws(name, i, n).items():
                batch_cost[method] += k
                libs[method] = node.arch(k)
        path = SEALS / f"{name}_{nominal}.json.gz"
        h = seal(path, dict(vocab=node.vocab, baselines=base, arch=libs))
        nodes.append(dict(n=n, nominal=nominal, train_order=fingerprint(train[:n]), audit=audit,
                          batch_stage={m: lib["c"] for m, lib in libs.items() if m != "incremental"},
                          batch_total=dict(batch_cost), file=path.name, sha256=h,
                          seconds=round(perf_counter()-start, 4)))
        del node, base, libs
        gc.collect()
        print(name, n, "cards", audit["n_cards"], "seconds", nodes[-1]["seconds"], flush=True)
    events = SEALS / f"{name}_events.json"
    save(events, state.events)
    return dict(nodes=nodes, events_sha256=digest(events), val_order=fingerprint(val),
                val_n=len(val), disease=target)


def verify(index):
    require(index["model"] == digest(MODEL))
    for name, flow in index["flows"].items():
        require(digest(SEALS / f"{name}_events.json") == flow["events_sha256"])
        for node in flow["nodes"]:
            require(digest(SEALS / node["file"]) == node["sha256"], "seal changed")


def reveal(index):
    verify(index)
    require(digest(GOLD) == index["input"]["materialization"]["sha256"][GOLD.name])
    rationale = {r["case_id"]: r for r in rows(GOLD)}
    require(len(rationale) == 2000)
    return rationale


def predict(stress):
    from archskill_scaling import Policy
    inputs = source()
    SEALS.mkdir(exist_ok=True)
    result = dict(input=inputs, model=digest(MODEL), policy=asdict(Policy()), seed=42,
                  script=digest(Path(__file__)), offline=AUDIT, flows={})
    targets = None
    if stress:
        main = read(MAIN)
        require(inputs == main["input"] and set(main["flows"]) == set(DOCS) | {"Gancao", "PTM"})
        rationale = reveal(main)
        targets = select_arrivals(*dataset(False), rationale)
        del rationale
        result.update(targets=targets, predictions_sha256=digest(MAIN))
        save(OUT / "arrival_selection.json", dict(targets=targets, predictions_sha256=digest(MAIN)))
    for is_ptm in ([False] if stress else [False, True]):
        tr, va = dataset(is_ptm)
        for flow in flows(tr, va, is_ptm, targets):
            result["flows"][flow[0]] = predict_flow(*flow)
        del tr, va
    verify(result)
    save(NOVEL if stress else MAIN, result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("predict", "arrival", "report", "verify"))
    args = ap.parse_args()
    offline("experiment")
    if args.stage in ("predict", "arrival"):
        predict(args.stage == "arrival")
    else:
        from scaling_s1_report import report
        report(args.stage == "verify")


if __name__ == "__main__":
    main()
