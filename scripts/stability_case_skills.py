"""Separate best-of-development selection from sensitivity to the order of observed cases."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import _bootstrap  # noqa: F401
from compare_case_skills import match
from eval_case_skills import draft_input

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, average, load, metric_rows
from tcm_evo.caseskills.credit import previous
from tcm_evo.io import digest, read_json, save_json


def summarize(exp, data=DEFAULT_DATA):
    rows = load(data, "valid", exp / "inputs")
    drafts = draft_input(exp / "text_llm/valid/bare/predictions.json", rows)
    runs, shared, reference = {}, None, None
    for seed in (42, 7, 2026):
        src, folder = ("practice", "v8") if seed == 42 else (f"practice{seed}", f"seed{seed}")
        root = exp / folder / "valid"
        state, summary = read_json(exp / src / "state.json"), read_json(root / "summary.json")
        cfg = {k: v for k, v in state["config"].items() if k != "seed"}
        if shared is None:
            shared = cfg
        if (state["config"]["seed"] != seed or cfg != shared or cfg["protocol"] != 8
                or summary["step"] != 21755 or previous(state["history"][-1]) != summary["program"]):
            raise ValueError("different protocol, incomplete study or unexpected skill")
        r = match(root / "agent/predictions.json", rows)
        if reference is None:
            reference = r
        scores = average(metric_rows(rows, r))
        if any(value != scores[k] for k, value in read_json(root / "agent/scores.json").items()):
            raise ValueError("score replay failed")
        keys = ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20")
        runs[str(seed)] = {"state": digest(state), "program": summary["program"], "edits": len(summary["rules"]),
                           "scores": {k: scores[k] for k in keys},
                           "different_top5_vs_42": sum(set(reference[c.key][:5]) != set(r[c.key][:5]) for c in rows)}
    results = {}
    for k in keys:
        series = [r["scores"][k] for r in runs.values()]
        results[k] = {"mean": mean(series), "sample_sd": stdev(series), "min": min(series), "max": max(series)}
    return {"split": "valid", "n": len(rows), "drafts": digest(drafts), "protocol": digest(shared),
            "runs": runs, "aggregate": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.exp)
    print(result["aggregate"])
    save_json(args.out, result)
