"""Select among complete agent procedures using validation only. Record hashes before test scoring."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.agent import MODEL
from tcm_evo.io import digest, read_json, save_json

RUNS = ["agent", "revised_replay", "gated", "center", "errors", "repair", "transfer", "practice"]


def selection(root):
    development = {}
    for i, name in enumerate(RUNS, 1):
        path = root / f"v{i}" / "valid"
        scores = read_json(path / "agent/scores.json")
        state = read_json(root / name / "state.json")
        summary = read_json(path / "summary.json")
        if (state["config"]["protocol"] != i or summary["step"] != 21755
                or state["history"][-1]["step"] != summary["step"]):
            raise ValueError(f"incomplete training for {name}")
        development[f"v{i}"] = {
            "run": name, "state_sha256": digest(state),
            "scores": {key: scores[key] for key in ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20")}}
    best = max(development, key=lambda name: development[name]["scores"]["row_p5"])
    audit = read_json(root / "inputs/audit.json")
    return {
        "method": best, "run": development[best]["run"], "model": MODEL, "primary": "row_p5",
        "selection": "Highest validation row P@5 among full agents. Earlier version breaks a tie.",
        "secondary": ["sdpr_p5", "row_p20", "sdpr_p20", "row_tail5"],
        "compare": ["DeepSeek", "RAG", "LR", "kNN10", "kNN50", "sym_lift", "sym_shrink",
                    "popular", "ID-bare", "ID-RAG", "SDPR-S1", "SDPR-S2", "SMGCN", "SMGCN-42", "SMGCN-BCE"],
        "graph_selection": "Highest validation SDPR P@5 each 10 epochs. Patience 5 checks, 30 for SMGCN-42.",
        "graph_max_epochs": 2000, "bootstrap": {"unit": "ordered symptom group", "repeats": 10000, "seed": 42},
        "development": development, "library": read_json(root / best / "valid/summary.json"),
        "signal_sha256": {s: digest(read_json(root / "inputs" / f"{s}.json")) for s in ("train", "valid", "test")},
        "sources": audit["sha256"],
        "test_bare_sha256": digest(read_json(root / "text_holdout/test/bare/predictions.json"))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    chosen = selection(args.exp)
    if args.out.exists() and read_json(args.out) != chosen:
        raise ValueError("existing selection differs")
    save_json(args.out, chosen)
    print(chosen["method"], chosen["run"], chosen["development"][chosen["method"]])


if __name__ == "__main__":
    main()
