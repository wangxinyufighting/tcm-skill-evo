"""Commit both external cohorts and all policies before opening any held-out reference."""
from __future__ import annotations

from pathlib import Path

import _bootstrap  # noqa: F401
import outpatient_baselines as fit
import outpatient_transfer as transfer
from lock_outpatient import lock
from outpatient_history import DOCS, ROOT, hashes, history, m, o, views

from tcm_evo.caseskills import outpatient_rules as rules
from tcm_evo.io import digest, directory_lock, read_json


def sources():
    scripts = ("outpatient_cases", "outpatient_history", "learn_outpatient", "lock_outpatient",
               "outpatient_baselines", "outpatient_transfer", "bench_outpatient", "eval_outpatient",
               "compare_case_skills")
    code = [Path(__file__).with_name(k+".py") for k in scripts]
    code += sorted(Path(o.__file__).parent.glob("outpatient*.py"))
    return {p.name: digest(p.read_text(encoding="utf8")) for p in code}


def export():
    book = read_json(DOCS / "lock.json")
    if book != lock(ROOT / "trials"):
        raise ValueError("changed policy")
    estimators, fitted = fit.saved()
    reference, transferred = transfer.saved()
    prefix, y, late, errors = history()
    record = {"lock": digest(book), "supervised": estimators, "transfer": reference, "code": sources(),
              "audit": o.audit(), "splits": {}}
    programs = rules.probes() | book["policy"]["programs"]
    for split in ("val", "test"):
        rows = o.load(split)
        table, stamp = views(prefix, y, late, errors, rows, split)
        ranked = {k: m.top(rules.execute(table, rule)) for k, rule in programs.items()}
        ranked.update(fitted[split])
        ranked.update(transferred[split])
        public = hashes(fit.released(rows)) if split == "test" else {}
        policy = {"evidence": stamp, "lock": record["lock"], "public": public, "code": record["code"]}
        folder = ROOT / "held" / split
        receipt = o.submit(folder, rows, ranked, policy)
        record["splits"][split] = {"n": len(rows), "receipt": receipt, "rankings": hashes(ranked),
                                   "evidence": stamp, "public": public}
    o.freeze(DOCS / "submitted.json", record)
    print(digest(record))


def checked():
    book = read_json(DOCS / "lock.json")
    record = read_json(DOCS / "submitted.json")
    if digest(book) != record["lock"] or record["audit"] != o.audit() or record["code"] != sources():
        raise ValueError("different policy or data")
    if set(record["splits"]) != {"val", "test"}:
        raise ValueError("both splits must be sealed")
    partitions = {}
    for split, arm in record["splits"].items():
        folder, rows = ROOT / "held" / split, o.load(split)
        ranks = o.opened(folder, rows, arm["receipt"])
        public = fit.released(rows) if split == "test" else {}
        policy = {"evidence": arm["evidence"], "lock": record["lock"], "public": hashes(public), "code": sources()}
        if (hashes(ranks) != arm["rankings"] or hashes(public) != arm["public"] or len(rows) != arm["n"]
                or read_json(folder / "receipt.json")["policy"] != digest(policy)):
            raise ValueError("different submission")
        partitions[split] = (folder, rows, arm["receipt"], public)
    return digest(record), partitions


if __name__ == "__main__":
    with directory_lock(ROOT / "held"):
        export()
        checked()
