"""Report both splits for the locked experiment. Only reads already-generated predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from compare_case_skills import compare_files
from lock_case_skills import selection

from tcm_evo.caseskills.benchmark import DEFAULT_DATA
from tcm_evo.io import digest, read_json, save_json

GRAPHS = {
    "SDPR-S2": ("sdpr", "s2"), "SMGCN": ("smgcn", "smgcn"),
    "SMGCN-BCE": ("smgcn_bce", "smgcn_bce"), "SMGCN-42": ("smgcn42", "smgcn")}


def graph_check(folder, stopping, maximum):
    obj = read_json(folder / "selection.json")
    best = max(obj["history"], key=lambda x: x["sdpr_p5"])
    last = obj["history"][-1]["epoch"]
    if (best["epoch"] != obj["epoch"] or
            (last < maximum and last - obj["epoch"] < 10*stopping)):
        raise ValueError(f"unfinished training or different selection rule in {folder}")
    return {"selected": best["epoch"], "stopped": last, "valid": best}


def files(exp, split, lock, graphs):
    method = lock["method"]
    raw, ids = ("text_holdout", "id_holdout") if split == "test" else ("text_llm", "llm")
    arms = {
        method.upper(): (method, "agent"), "DeepSeek": (raw, "bare"), "RAG": (raw, "rag"),
        "LR": ("controls", "text_lr"), "kNN50": ("controls", "text_knn50"),
        "kNN10": ("controls", "text_knn10"), "ID-bare": (ids, "bare"), "ID-RAG": (ids, "rag"),
        "sym_lift": ("controls", "sym_lift"), "sym_shrink": ("controls", "sym_shrink"),
        "popular": ("controls", "popular"), "SDPR-S1": ("sdpr", "s1")}
    for name, (folder, arm) in GRAPHS.items():
        epoch = graphs[name]["selected"]
        arms[name] = (folder, arm if split == "test" else f"{arm}_{epoch}")
    if set(lock["compare"]) != set(arms) - {method.upper()}:
        raise ValueError("unmatched controls")
    for name in ("count", "smoothed", "first", "memory", "no_repair", "no_errors", "no_edits",
                 "keywords", "placebo", "same_pool"):
        arms[name] = (method, name)
    if split == "valid":
        arms.update({k.upper(): (k, "agent") for k in lock["development"] if k != method})
    paths = {key: exp / directory / split / arm / "predictions.json" for key, (directory, arm) in arms.items()}
    for name in GRAPHS:
        if read_json(paths[name])["metadata"]["epoch"] != graphs[name]["selected"]:
            raise ValueError(f"different graph checkpoint for {name}")
    if read_json(paths[method.upper()])["metadata"]["procedure"] != lock["library"]["program"]:
        raise ValueError("different frozen procedure")
    return paths


def verify_agent(exp, split, lock, summary):
    saved = read_json(exp / lock["method"] / split / "agent/scores.json")
    metrics = summary["metrics"][lock["method"].upper()]
    if any(val != metrics["all"][k] for k, val in saved.items()):
        raise ValueError("score replay differs")
    if metrics["one_ref"]["row_p5"] != metrics["one_ref"]["sdpr_p5"]:
        raise ValueError("single-reference equivalence failed")
    primary = read_json(exp / lock["method"] / split / "agent/predictions.json")["rankings"]
    control = read_json(exp / lock["method"] / split / "same_pool/predictions.json")["rankings"]
    if any(set(pred) != set(control[k]) for k, pred in primary.items()):
        raise ValueError("matched pool control has changed candidates")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--exp", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    locked = read_json(args.lock)
    if selection(args.exp) != locked:
        raise ValueError("data, development runs or selection changed")
    graphs = {name: graph_check(args.exp / folder, 30 if name == "SMGCN-42" else 5,
                                locked["graph_max_epochs"]) for name, (folder, _) in GRAPHS.items()}
    for split in ("valid", "test"):
        paths = files(args.exp, split, locked, graphs)
        summary = compare_files(args.data, args.exp / "inputs", split, paths, locked["method"].upper(),
                                locked["bootstrap"]["repeats"], args.out / split)
        verify_agent(args.exp, split, locked, summary)
        print(split, len(paths), "arms checked", "selection digest", digest(locked), flush=True)
    save_json(args.out / "graphs.json", graphs)


if __name__ == "__main__":
    main()
