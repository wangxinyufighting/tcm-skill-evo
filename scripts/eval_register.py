"""Count rescued and displaced hits only after checking all locked rankings."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import bench_register
import numpy as np
from audit_scoped import author, recount
from bench_register import DOCS, ROOT, STUDIES, cases, collect, freeze, sources
from check_sdpr_metrics import original_metrics, references
from composition_cases import PRIMARY as FRESH
from composition_cases import fresh
from eval_bridge import KEYS, affected
from eval_motifs import labels
from eval_scoped import MULTI, ROW, combined, paired, row_scores
from subset_bridge import subsets

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, metric_rows
from tcm_evo.caseskills.disputes import SLOTS
from tcm_evo.caseskills.transfer import plan
from tcm_evo.data.dataset import text_key
from tcm_evo.io import digest, read_json

EXTRA = ("hits20", "proposed20", "hits5", "unnested5", "unnested20")
CONTROLS = ("base", "grid", "hidden", "online", "pilot")


def extra(pred, truth, rare):
    result = []
    for key, y, full in truth:
        short, long = set(pred[key][:5]), set(pred[key][:20])
        result.append([len(long & rare & y), len(long & rare), len(short & rare & y),
                       len(short & full)/5, len(long & full)/20])
    return np.array(result)


def edits(rows, ranks, rare):
    """Recompute hits and displacements independently of the skill executor."""
    total = {}
    for r in rows:
        y = set(r.herbs)
        old, new = (ranks[k][r.key] for k in ("base", "agent"))
        for group in ("all", "use" if "用于" in r.text else "other"):
            counts = total.setdefault(group, Counter())
            counts.update(n=1, targets=len(y & rare), with_rare=int(bool(y & rare)),
                          before=len(y & rare & set(old)), after=len(y & rare & set(new)))
            for k, idx in SLOTS.items():
                only = ranks["only_"+k][r.key]
                if not old or new[idx] == old[idx]:
                    if only != old:
                        raise ValueError("unexpected inactive edit")
                    continue
                winner, loser = new[idx], old[idx]
                check = old.copy()
                if k == "front":
                    j = old.index(winner, 5, 13)
                    check[j] = loser
                elif winner in old or (winner in rare) != (k == "rare"):
                    raise ValueError("invalid pool")
                check[idx] = winner
                if only != check:
                    raise ValueError("mismatched isolated edit")
                counts.update({k: 1, k+"_in": int(winner in y), k+"_out": int(loser in y),
                               k+"_lost_rare": int(loser in y & rare)})
    return {k: dict(v) for k, v in total.items()}


def contrasts(groups, brief, rare, repeats):
    main = ("agent", "base", "grid", "online", "hidden", "pilot", "only_rare", "remove_cued", "remove_conditions")
    matched = {k: brief[k] for k in ("matched", "hidden_matched")}
    return {"extra_deltas": paired(groups, {k: rare[k] for k in main}, "agent", EXTRA, repeats),
            "matched_deltas": paired(groups, matched, "matched", KEYS, repeats)["hidden_matched"]}


def evaluate(study, signed, lock):
    past, blind, _, _ = cases(study, "test")
    ranks, actual = collect(study, blind, lock)
    if (actual != signed or any(c.target for c in blind) or read_json(ROOT / study / "test/submission.json")
            != {"lock": digest(lock), "plan": plan(blind), "proof": actual}):
        raise ValueError("unsubmitted forecasts")
    rows = fresh("test", blind=False) if study == FRESH else labels(study)
    _, docs = sources(study)
    prior = read_json(docs / "scores.json")
    previous = prior["hba"]["runs"][study] if study.isdigit() else prior[study]
    targets = digest([(c.cid, c.herbs) for c in rows])
    if plan(rows) != plan(blind) or targets != previous["targets"]:
        raise ValueError("changed references")
    groups = [r.group if study == "sdpr" else text_key(r.text) for r in rows]
    counts = Counter(h for r in past for h in r.herbs)
    head = {h for h, _ in counts.most_common(20)}
    rare = {h for h, n in counts.items() if 1 <= n <= 10}
    scores, brief, multi, details, errors = {}, {}, {}, {}, []
    keys = [(r.key, set(r.herbs)) for r in rows]
    truth = [(k, y, {h for h in y if not any(h != v and h in v for v in y)}) for k, y in keys]
    for name, pred in ranks.items():
        values = row_scores(rows, pred, head)
        brief[name] = values[:, [0, 2, -1]]
        means = dict(zip(ROW, values.mean(0).tolist(), strict=True))
        check, _ = recount(pred, keys, head)
        errors.extend(abs(means[k]-check[k]) for k in check)
        details[name] = extra(pred, truth, rare)
        if study == "sdpr":
            rec = metric_rows(rows, pred, ks=(5, 20))
            multi[name] = np.asarray([[r[k] for k in MULTI] for r in rec])
            means.update(dict(zip(MULTI, multi[name].mean(0).tolist(), strict=True)))
        scores[name] = means
    if not max(errors) < 1e-10 or scores["base"] != previous["scores"]["agent"]:
        raise ValueError("different scores")
    effect = edits(rows, ranks, rare)
    for i, (k, lanes) in enumerate(((5, ("front",)), (20, ("general", "rare")))):
        net = np.rint(k*(brief["agent"][:, i]-brief["base"][:, i]))
        isolated = sum(np.rint(k*(brief["only_"+v][:, i]-brief["base"][:, i])) for v in lanes)
        totals = effect["all"]
        if (not np.array_equal(net, isolated)
                or int(net.sum()) != sum(totals.get(v+"_in", 0)-totals.get(v+"_out", 0) for v in lanes)):
            raise ValueError("unexplained effect")
    report = {"n": len(rows), "targets": targets, "scores": scores, "n_groups": len(set(groups)),
              "audit": {"checked": len(errors), "max_error": max(errors)}, "edits": effect, "n_rare": len(rare),
              "extra": {k: dict(zip(EXTRA, v.mean(0).tolist(), strict=True)) for k, v in details.items()}}
    repeats = lock["bootstrap"]
    if not study.isdigit():
        report["deltas"] = paired(groups, brief, "agent", KEYS, repeats)
        report.update(contrasts(groups, brief, details, repeats))
    if study == "sdpr":
        report["multi"] = paired(groups, multi, "agent_joint", MULTI, repeats)
        report["joint_deltas"] = paired(groups, brief, "agent_joint", KEYS, repeats)
        fn = original_metrics(DEFAULT_DATA.parents[1] / "utils/batch_test.py")
        refs = references(DEFAULT_DATA / "test_id.txt")
        report["author"] = {k: author(rows, ranks[k], scores[k], fn, refs)
                            for k in ("agent", "agent_joint", "SDPR", "grid_joint", "RAG_plus")}
        valid = subsets(past, blind)["clean_novel"]
        report["clean"] = affected(groups, brief, valid, repeats)
    print(study, {k: round(scores[k]["p5"]*100, 3) for k in ("agent", *CONTROLS)}, flush=True)
    return report, groups, brief, details


def main():
    lock, signed = (read_json(DOCS / f"{k}.json") for k in ("lock", "submitted"))
    if (signed["lock"] != digest(lock) or set(signed["studies"]) != set(STUDIES)
            or signed["code"] != digest(Path(bench_register.__file__).read_text(encoding="utf8"))):
        raise ValueError("incomplete or changed submission")
    result = {"submitted": digest(signed)}
    runs, keys, values, details = {}, [], [], []
    for study in STUDIES:
        outcome, groups, matrix, detail = evaluate(study, signed["studies"][study], lock)
        if not study.isdigit():
            result[study] = outcome
        else:
            runs[study] = outcome
            keys.extend(groups)
            values.append(matrix)
            details.append(detail)
    def pool(parts):
        return {k: np.vstack([v[k] for v in parts]) for k in parts[0]}

    rare = pool(details)
    hba = combined(runs, keys, values, lock["bootstrap"])
    hba.update(contrasts(keys, pool(values), rare, lock["bootstrap"]))
    hba["extra"] = {k: dict(zip(EXTRA, v.mean(0).tolist(), strict=True)) for k, v in rare.items()}
    hba["edits"] = {g: dict(sum((Counter(r["edits"][g]) for r in runs.values()), Counter()))
                    for g in ("all", "use", "other")}
    passed = {m: {k: hba["deltas"][k][m]["ci95"][0] > 0 for k in CONTROLS} for m in ("p5", "p20")}
    result["hba"] = {**hba, "runs": runs, "passed": passed,
                     "rare_passed": passed["p20"]["base"] and hba["extra_deltas"]["base"]["hits20"]["ci95"][0] > 0}
    freeze(DOCS / "scores.json", result)


if __name__ == "__main__":
    main()
