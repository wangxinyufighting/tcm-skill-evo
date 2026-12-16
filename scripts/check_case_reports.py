"""Check the published summaries using only the checkout and Python's standard library.

This checks hashes, common targets, paired arithmetic and inherited controls.
Recomputing rankings or confidence intervals still requires the run artifacts.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean

import _bootstrap  # noqa: F401

from tcm_evo.io import digest, read_json

DOCS = Path("docs/case_skills")
PHASES = ("compositions", "moments", "repeat", "procedure", "feedback", "portability")
PAIRS = {"with_examples": ("agent", "table"), "with_table": ("agent", "examples"),
         "table_alone": ("table", "hidden"), "examples_alone": ("examples", "hidden"),
         "both": ("agent", "hidden"), "table_vs_grid": ("table", "grid"), "examples_vs_grid": ("examples", "grid"),
         "full_vs_grid": ("agent", "grid")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(a, b, message):
    require(math.isclose(a, b, abs_tol=1.e-10, rel_tol=0.), message)


def check_sources(lock):
    for name, expected in (lock.get("code") or lock["source"]).items():
        candidates = [Path("scripts") / name, Path("src/tcm_evo/caseskills") / name]
        files = [p for p in candidates if p.is_file()]
        require(len(files) == 1 and digest(files[0].read_text(encoding="utf8")) == expected, f"source: {name}")


def check_scores(entry, signatures):
    require(entry["scores"].keys() == signatures.keys(), "different arms")
    require(entry["audit"]["max_error"] < 1.e-10, "failed historical recount")
    for name, values in entry["scores"].items():
        for k in (5, 10, 20):
            p = values[f"p{k}"]
            require(0 <= p <= 1, f"precision out of range: {name}")
            count = p*k*entry["n"]
            require(abs(count-round(count)) < 1.e-6, f"nonintegral hits: {name} at {k}")


def verify():
    prior = digest(read_json(DOCS / "interventions/submitted.json"))
    ids, sources, targets, reports = {}, {}, {}, {}
    for phase in PHASES:
        folder = DOCS / phase
        lock, signed, data = [read_json(folder / f"{key}.json") for key in ("lock", "submitted", "scores")]
        require(digest(lock) == signed.get("lock", signed.get("policy")), f"policy: {phase}")
        require(digest(signed) == data["submitted"], f"submission: {phase}")
        check_sources(lock)
        if phase in ("compositions", "moments", "repeat"):
            require(lock["previous"] == prior, f"previous rankings: {phase}")
        elif phase == "procedure":
            require(lock["parents"] == {"read": ids["moments"], "repeat": ids["repeat"]}, "parent policies")
        elif phase == "feedback":
            require(lock["parent"] == ids["procedure"], "source of ablations")
        else:
            old = read_json(DOCS / "readings/unmapped_unmapped/comparison.json")
            require(lock["reference"] == digest(old), "changed transfer controls")
            require(lock["cohort"] == digest(read_json(DOCS / "readings/lock_unmapped.json")), "transfer cohort")
            check_scores(data, signed["rankings"])
            for arm, key in signed["rankings"].items():
                if arm in old["rankings"]:
                    require(key == old["rankings"][arm], f"transfer control: {arm}")
            for arm, effects in data["effects"].items():
                for metric, item in effects.items():
                    equal(item["delta"], data["scores"]["pooled_agent"][metric]-data["scores"][arm][metric],
                          f"transfer difference: {arm} {metric}")
            reports[phase] = data
            print(f"{phase}: {len(signed['rankings'])} rankings, n={data['n']}")
            continue

        prior, ids[phase] = digest(signed), digest(lock)
        studies = signed["studies"]
        require(set(studies) == set(lock["studies"]), "missing study")
        runs = data["hba"]["runs"]
        require(set(runs) == {"42", "3407", "1234", "2024", "777"}, "missing HBA-Net partition")
        for name, record in studies.items():
            result = runs[name] if name.isdigit() else data[name]
            check_scores(result, record["rankings"])
            require(targets.setdefault(name, result["targets"]) == result["targets"], f"changed targets: {name}")
            if phase == "procedure":
                sources[name] = record["rankings"]
            if phase == "feedback":
                for arm in ("agent", "hidden", "grid"):
                    require(record["rankings"][arm] == sources[name][arm], f"changed control: {name} {arm}")
        for arm, metrics in data["hba"]["scores"].items():
            for key, stat in metrics.items():
                reported = stat["mean"] if isinstance(stat, dict) else stat
                equal(reported, fmean(v["scores"][arm][key] for v in runs.values()), f"HBA mean: {arm} {key}")
        reports[phase] = data
        print(f"{phase}: {sum(len(s['rankings']) for s in studies.values())} rankings, {len(studies)} partitions")

    pooled = reports["feedback"]["hba"]
    for pair, (a, b) in PAIRS.items():
        for key, metric in pooled["effects"][pair].items():
            delta = pooled["scores"][a][key]-pooled["scores"][b][key]
            equal(delta, metric["delta"], f"feedback difference: {pair} {key}")
            slots = pooled["n"]*(20 if key == "p20" else 5)
            require(round(delta*slots) == metric["hits"], f"feedback net: {pair} {key}")
    sdpr = reports["procedure"]["sdpr"]
    for arm, check in sdpr["author"].items():
        for key, value in check["checked"].items():
            equal(value, sdpr["scores"][arm][key], f"author function: {arm} {key}")
    return reports


if __name__ == "__main__":
    result = verify()
    print("SDPR                           row P@5    row P@20    multi P@5   multi P@20")
    for arm in ("SDPR", "SMGCN42", "MLkNN", "DeepSeek", "RAG", "LR", "agent", "agent_joint"):
        metrics = result["procedure"]["sdpr"]["scores"][arm]
        print(f"{arm:26}", *(f"{100*metrics[k]:10.3f}%" for k in ("p5", "p20", "sdpr_p5", "sdpr_p20")))
    print("HBA-Net splits / mean row P@5")
    for arm, metrics in result["feedback"]["hba"]["scores"].items():
        print(f"{arm:26} {100*metrics['p5']:10.3f}%")
    print("No-keyword transfer / row P@5")
    for arm in ("original_agent", "pooled_agent", "pooled_grid", "reader"):
        print(f"{arm:26} {100*result['portability']['scores'][arm]['p5']:10.3f}%")
    print("Summary checks passed. This does not rescore raw cases.")
