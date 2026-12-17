"""Check substring labels against the raw source after all forecasts; never use validation labels for correction."""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import _bootstrap  # noqa: F401
from replay_apprentice import Replay
from report_folio import reveal as references

from tcm_evo.apprentice import cases, consult, inquiry
from tcm_evo.data.dataset import text_key
from tcm_evo.folio import fieldwork, reading
from tcm_evo.io import digest, read_json

ERRATUM = """你在给自己的方书札记写勘误。资料核对发现，旧配伍中有名称只出现在另一较长药名内部，不能证明单列。请收回所有依赖这些单独用药的判断。只在所给的未嵌套原方标签里另择两味原名，分别说明在本案例中可能承担的角色，并写清仅有主治和药味不能推出的内容。不能把误切的药名字样留在配伍格，不能从方反推症状，不给用法、剂量或诊疗建议。仅回JSON。
{"撤回":"原来的什么解释证据不足","配伍":[["原名","推测的分工"],["另一原名","推测的分工"]],"存疑":"还不能确认什么"}"""


def contained(text, labels):
    spans = {h: [(m.start(), m.start()+len(h)) for m in re.finditer("(?="+re.escape(h)+")", text)]
             for h in labels}
    if not all(spans.values()):
        raise ValueError("label absent from source")
    result = {}
    for herb, locs in spans.items():
        containers = [{h for h, outer in spans.items() if len(h) > len(herb)
                       and any(left <= i and j <= right for left, right in outer)} for i, j in locs]
        if all(containers):
            result[herb] = sorted(set.union(*containers))
    return result


def inspect(ptm, source, records):
    meta = read_json(source / "exp/inputs/audit.json")
    for name in ("prescriptions.txt", "herbs_contains.txt"):
        if reading.sha(ptm / name) != meta["sha256"][name]:
            raise ValueError("different PTM version")
    names = (ptm / "herbs_contains.txt").read_text(encoding="utf8").splitlines()
    ix = {(text_key(row["主治"]), frozenset(row["原方"])): k for k, row in records.items()}
    if len(ix) != len(records):
        raise ValueError("duplicate case in audit")
    keys = {k[0] for k in ix}
    matches = defaultdict(list)
    with (ptm / "prescriptions.txt").open(encoding="utf8") as handle:
        for line in handle:
            fields = line.split("\t")
            if len(fields) != 2:
                continue
            desc, raw = fields
            key = text_key(desc)
            if key in keys:
                labels = frozenset(h for h in names if h and h in raw)
                if (key, labels) in ix:
                    matches[ix[key, labels]].append(contained(raw, labels))
    if set(matches) != set(records):
        raise ValueError("unlinked original case")
    output = {}
    for k, alternatives in matches.items():
        # Count only names nested in every matching prescription.
        common = set.intersection(*(set(x) for x in alternatives))
        output[k] = {h: sorted({v for a in alternatives for v in a[h]}) for h in common}
    return output


def summary(records, flagged):
    names = Counter(h for d in flagged.values() for h in d)
    return {"n": len(records), "affected": sum(bool(v) for v in flagged.values()),
            "labels": sum(len(v["原方"]) for v in records.values()), "nested": sum(names.values()),
            "names": dict(names)}


def verify(data, available):
    parts = data.get("配伍")
    if (not consult.words(data.get("撤回")) or not consult.words(data.get("存疑"))
            or not isinstance(parts, list) or len(parts) != 2 or not all(
                isinstance(p, list) and len(p) == 2 and all(consult.words(s) for s in p)
                and p[0] in available for p in parts) or parts[0][0] == parts[1][0]):
        raise ValueError("仅用所给未嵌套标签中两味原名，注明撤回与存疑")


def correct(llm, report, facts, flagged):
    changes = []
    for key, response in report["decisions"].items():
        if response["action"] not in ("收窄", "纠错"):
            continue
        for side in ("正例", "对照"):
            note = response["update"][side]
            cid = note["案号"]
            if not cid.startswith("train_"):
                raise ValueError("training examples only")
            withdrawn = [v[0] for v in note["配伍"] if v[0] in flagged[cid]]
            if not withdrawn:
                continue
            available = [x for x in facts[cid]["原方"] if x not in flagged[cid]]
            request = {"旧说": note, "被包含的标签及出处": flagged[cid],
                       "主治": facts[cid]["主治"], "未嵌套标签": available}
            patch, attempts = inquiry.propose(llm, ERRATUM, request, "folio_errata",
                                              lambda d, a=available: verify(d, a))
            changes.append({"note": key, "side": side, "case": cid, "withdrawn": withdrawn,
                            "evidence": flagged[cid], "correction": patch, "trace": digest(attempts)})
    return changes


def corrected(book, changes):
    """Fork the notebook. Never revise the version from which forecasts were made."""
    updated = deepcopy(book)
    for change in changes:
        entry = updated[change["note"]][change["side"]]
        if entry["案号"] != change["case"]:
            raise ValueError("wrong correction target")
        entry["组方"] = "原分工证据不足，撤回，主次待辨。"
        patch = change["correction"]
        entry["配伍"] = patch.get("配伍", [])
        entry["校勘后存疑"] = patch.get("存疑", "未能核对原名，暂不采用。")
    return updated


def audit(root, ptm, source, reports, llm):
    folder = root / "field_study"
    report = read_json(folder / "report.json")
    manifest = read_json(reports / "field_submission.json")
    if (digest(read_json(root / "valid/field/sealed.json")) != manifest["clinical"]
            or read_json(reports / "field_study.json")["forecast"] != report["sealed"]
            or read_json(reports / "field_study.json")["applied"] != digest(report["book"])):
        raise ValueError("unsealed forecasts")
    training = [cases.Observation.from_dict(d) for d in read_json(folder / "sealed.json")["plan"]]
    facts, _ = fieldwork.reveal(source, folder, training, report["sealed"])
    if digest(facts) != report["references"]:
        raise ValueError("changed training references")
    flagged = inspect(ptm, source, facts)
    changes = correct(llm, report, facts, flagged)
    updated = corrected(report["book"], changes)
    cases.freeze(reports / "after_correction.json", updated)
    # Only now retrieve evaluation labels. No model calls after this point.
    dev = reading.projection(source)
    cases.isolate(training, dev)
    y, _, _, _ = references(source, dev, read_json(reports / "submission.json"))
    records = {r.cid: {"主治": r.text, "原方": a} for r, a in zip(dev, y, strict=True)}
    result = {"pre_correction": digest(manifest), "training": summary(facts, flagged),
              "validation": summary(records, inspect(ptm, source, records)), "changes": changes}
    cases.freeze(reports / "errata.json", result)
    print(len(changes), result["validation"]["affected"], digest(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, default=Path("docs/folio"))
    p.add_argument("--ptm", type=Path, default=Path("data/raw/PTM/data"))
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    cache = args.out / "errata.sqlite"
    with closing(Replay(cache) if args.replay else consult.client(cache)) as agent:
        audit(args.out, args.ptm, args.source, args.reports, agent)
