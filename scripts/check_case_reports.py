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


def differences(scores, effects, reference):
    for control, metrics in effects.items():
        for key, item in metrics.items():
            a, b = scores[reference][key], scores[control][key]
            if isinstance(a, dict):
                a, b = a["mean"], b["mean"]
            equal(item["delta"], a-b, f"effect: {reference} vs {control} {key}")


def verify_bridge(previous):
    folder = DOCS / "bridge"
    lock, first, signed, audit, report = [read_json(folder / f"{k}.json")
                                          for k in ("lock", "forecasts", "submitted", "audit", "scores")]
    check_sources(lock)
    parent = read_json(DOCS / "procedure/submitted.json")
    extra = read_json(DOCS / "readings/extended_test/comparison.json")
    require(parent["lock"] == lock["parent"], "parent procedure")
    require(digest(lock) == first["lock"] == signed["lock"] == audit["lock"], "bridge policy")
    require(digest(signed) == report["submitted"], "bridge submission")
    require(audit["prompts"] == 72 and audit["windows"] == 200
            and audit["rows"] == audit["same_incumbent"] == 83654, "practice replay")
    require(len(read_json(folder / "answers.json")) == 41 and lock["auxiliary"]["n"] == 48266, "bridge data")
    require(first["rankings"].keys() == signed["studies"].keys() == parent["studies"].keys(), "bridge studies")
    hba = report["hba"]
    for study, entry in signed["studies"].items():
        names = entry["rankings"]
        old = parent["studies"][study]["rankings"]
        current = hba["runs"][study] if study.isdigit() else report[study]
        prior = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
        require(current["targets"] == prior["targets"], f"bridge targets: {study}")
        check_scores(current, names)
        require(len(names) == (32 if study == "sdpr" else 18), "missing bridge ranking")
        before = first["rankings"][study]
        require(len(before) == (19 if study == "sdpr" else 14)
                and all(names[k] == v for k, v in before.items()), "changed early submission")
        controls = {"keep": "agent", "previous_grid": "grid", "previous_hidden": "hidden"}
        if study == "sdpr":
            controls.update(previous_joint="agent_joint")
            for k in ("SDPR", "SMGCN42", "MLkNN", "DeepSeek", "RAG", "LR"):
                controls[k] = k
            for k in ("RAG_plus", "LR_plus", "kNN50_plus", "MLkNN_plus"):
                require(names[k] == extra["rankings"][k], f"extended {k}")
        for k, ref in controls.items():
            require(names[k] == old[ref] and current["scores"][k] == prior["scores"][ref],
                    f"changed bridge control {study} {k}")
        if not study.isdigit():
            differences(current["scores"], current["deltas"], "agent")
    for arm, metrics in hba["scores"].items():
        for k, stats in metrics.items():
            equal(stats["mean"], fmean(t["scores"][arm][k] for t in hba["runs"].values()), f"bridge mean {arm} {k}")
        for k in ("p5", "p20", "tail5"):
            net = sum(hba[s]["n"]*hba[s]["means"][arm][k] for s in ("affected", "novel"))
            equal(net / hba["n_exposures"], metrics[k]["mean"], f"bridge subsets {arm} {k}")
    differences(hba["scores"], hba["deltas"], "agent")
    for name in ("novel", "affected"):
        differences(hba[name]["means"], hba[name]["deltas"], "agent")
    sdpr = report["sdpr"]
    for key in ("multi", "joint_deltas"):
        differences(sdpr["scores"], sdpr[key], "agent_joint")
    for arm, rec in sdpr["author"].items():
        for k, value in rec["checked"].items():
            equal(value, sdpr["scores"][arm][k], f"author metric {arm} {k}")
    filters = read_json(folder / "subsets.json")
    filtered = read_json(folder / "subset_scores.json")
    require(filters["script"] == digest(Path("scripts/subset_bridge.py").read_text(encoding="utf8")), "subset code")
    require(filters["submission"] == digest(signed["studies"]["sdpr"])
            and filtered["submitted"] == digest(signed) and filtered["spec"] == digest(filters), "subset identity")
    for name, count in (("clean_novel", 2945), ("one_ref", 776), ("many_refs", 1959)):
        part = filtered["sets"][name]
        require(filters["sets"][name]["n"] == part["n"] == count
                and part["means"].keys() == sdpr["scores"].keys(), f"subset: {name}")
        differences(part["means"], part["deltas"], "agent")
    print("bridge: 117 early rankings, 158 including reference methods, 8 partitions")
    return report


def verify_order(bridge):
    folder = DOCS / "bridge/order"
    lock, audit, signed, data = [read_json(folder / f"{k}.json") for k in ("lock", "audit", "submitted", "scores")]
    first = read_json(folder.parent / "forecasts.json")
    spec = signed["spec"]
    require(digest(lock) == audit["lock"] == spec["lock"] and audit["cache_hits"] == 100 and audit["requests"] == 0,
            "presentation replay")
    require(lock["source"] == first["lock"] and digest(first) == spec["primary"], "presentation sources")
    for name, expected in (("order_bridge.py", lock["script"]), ("bench_order_bridge.py", spec["code"])):
        require(digest((Path("scripts") / name).read_text(encoding="utf8")) == expected, name)
    progress = read_json(folder / "growth.json")
    require(progress["lock"] == digest(lock) and len(progress["records"]) == 60, "growth records")
    primary = read_json(folder.parent / "lock.json")
    for r in progress["records"]:
        s, d, order = r["study"], r["domain"], r["order"]
        entry = primary["studies"][s][d] if order == "initial" else lock["studies"][s][d][order]
        require(r["state"] == entry[r["channel"]]["state"], "growth state")
    for key, summary in progress["summary"].items():
        section = [r for r in progress["records"] if r["channel"]+"_"+r["domain"] == key]
        changed = [x for r in section for x in r["changes"]]
        require(len(section) == 15 and len(changed) == summary["n_changes"]
                and sum(x["next"][0] > 0 for x in changed) == summary["n_wins"]
                and sum(x["next"][0] == 0 for x in changed) == summary["n_ties"], "growth totals")
        for field in ("versus_first", "versus_keep", "versus_past_grid", "decision", "next"):
            rows = section if field.startswith("versus") else changed
            require([sum(r[field][j] for r in rows) for j in range(2)] == summary[field], "growth arithmetic")
    require(digest(spec) == signed["policy"] and digest(signed) == data["submitted"], "presentation submission")
    folds = bridge["hba"]["runs"]
    require(folds.keys() == data["studies"].keys() == signed["rankings"].keys(), "presentation folds")
    for s, record in data["studies"].items():
        names = signed["rankings"][s]
        check_scores(record, names)
        require(record["targets"] == folds[s]["targets"], "presentation targets")
        for arm in ("initial_agent", "initial_hidden", "keep", "grid", "pilot", "partition"):
            old = arm.removeprefix("initial_")
            require(names[arm] == first["rankings"][s][old] and record["scores"][arm] == folds[s]["scores"][old],
                    f"presentation control {arm}")
    for arm, metrics in data["scores"].items():
        for k, value in metrics.items():
            equal(value, fmean(t["scores"][arm][k] for t in data["studies"].values()), f"presentation mean {arm}")
    for key in ("p5", "p20", "tail5"):
        def value(arm, k=key):
            return data["scores"][arm][k]
        for cond in ("initial", "reverse", "shuffle", "average"):
            equal(data["effects"][cond][key]["delta"], value(cond+"_agent")-value(cond+"_hidden"), cond)
        for arm in ("initial_agent", "keep", "grid", "pilot", "partition"):
            equal(data["effects"]["average_vs_"+arm][key]["delta"], value("average_agent")-value(arm), arm)
        equal(data["effects"]["display_mean"][key]["delta"],
              fmean(data["effects"][k][key]["delta"] for k in ("initial", "reverse", "shuffle")), "display mean")
    print("order: 60 rankings including shared controls, 5 partitions")
    return data


def verify_guard(bridge):
    source = DOCS / "bridge"
    folder = source / "guard"
    policy, signed, data = [read_json(folder / f"{k}.json") for k in ("policy", "submitted", "scores")]
    require(digest(Path("scripts/guard_bridge.py").read_text(encoding="utf8")) == policy["code"], "guard script")
    require(signed["policy"] == digest(policy) and data["submitted"] == digest(signed), "guard study")
    original = read_json(source / "submitted.json")
    order = read_json(source / "order/submitted.json")
    require(digest(original) == policy["original"] and digest(order) == policy["display"], "guard source")
    require(original["studies"].keys() == signed["rankings"].keys() == data["studies"].keys(), "guard scope")
    for s, record in data["studies"].items():
        signatures = signed["rankings"][s]
        check_scores(record, signatures)
        expected = bridge["hba"]["runs"][s] if s.isdigit() else bridge[s]
        require(expected["targets"] == record["targets"], "different guard targets")
        require(len(signatures) == (21 if s.isdigit() else 9), "missing guard comparison")
        for key in ("keep", "grid", "all_context", "uniform"):
            arm = "initial_shown_default" if key == "uniform" else key
            require(signatures[arm] == original["studies"][s]["rankings"][key], "guard baseline")
        displays = ("initial", "reverse", "shuffle") if s.isdigit() else ("initial",)
        for display in displays:
            for mode, key in (("shown", "agent"), ("hidden", "hidden")):
                rank = (original["studies"][s]["rankings"][key] if display == "initial"
                        else order["rankings"][s][display+"_"+key])
                require(signatures[display+"_"+mode+"_source"] == rank, "guard intervention source")
                for course in policy["plans"][s].values():
                    item = course[display][mode]
                    a, b = item["source"], item["guarded"]
                    require(a["default"] == b["default"], "guard changed a default")
                    for rule, change, (front, total) in zip(a["exceptions"], b["exceptions"], item["last"], strict=True):
                        action = rule["use"] if front > 0 and 16*front+total > 0 else a["default"]
                        require(change == dict(rule, use=action), "wrong guard decision")
        if not s.isdigit():
            effects = record["effects"]
            differences(effects["means"], effects["deltas"], "shown_guarded")
    for report in ("hba", "initial"):
        section = data[report]
        differences(section["means"], section["deltas"], "shown_guarded")
        for key, measures in section["means"].items():
            arms = ([key] if key in ("keep", "grid", "all_context")
                    else [order+"_"+key for order in section["displays"]])
            for m, value in measures.items():
                equal(value, fmean(data["studies"][s]["scores"][arm][m]
                                   for s in bridge["hba"]["runs"] for arm in arms), "guard average")
    print("guard: 132 rankings, 8 partitions")
    return data


def verify_reopen(previous):
    folder = DOCS / "reopen"
    lock, signed, audit, report, post, practice = [read_json(folder / f"{k}.json")
                                                   for k in ("lock", "submitted", "audit", "scores", "followup",
                                                             "practice")]
    check_sources(lock)
    require(signed["code"] == digest(Path("scripts/bench_reopen.py").read_text(encoding="utf8")), "forecast code")
    parent = read_json(DOCS / "bridge/submitted.json")
    require(lock["parent"] == digest(parent), "parent rankings")
    require(signed["lock"] == audit["lock"] == digest(lock) and digest(signed) == report["submitted"]
            and post["report"] == digest(report), "candidate study")
    require(len(read_json(folder / "answers.json")) == 27 and audit["prompts"] == 48 and audit["windows"] == 128
            and audit["same_base"] == audit["rows"] == 2*sum(v["n"] for v in practice.values()) == 72120,
            "candidate replay")
    studies = signed["studies"]
    require(studies.keys() == parent["studies"].keys() == lock["studies"].keys() == practice.keys(), "studies")
    offers = read_json(folder / "offers.json")
    require(offers["lock"] == digest(lock) and offers["trace"].keys() == studies.keys(), "offer trace")
    hba = report["hba"]
    for study, signature in studies.items():
        entry = hba["runs"][study] if study.isdigit() else report[study]
        prior = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
        arms = signature["rankings"]
        check_scores(entry, arms)
        require(len(arms) == (33 if study == "sdpr" else 19) and entry["targets"] == prior["targets"], "arms")
        require(len(set(signature["repeat"])) == entry["n_repeated"] == prior["n_repeated"], "dispatch")
        old = parent["studies"][study]["rankings"]
        for k, name in {"base": "all_context", "bridge_agent": "agent", "bridge_grid": "grid",
                        **{v: v for v in ("LR_plus", "kNN50_plus", "LR", "MLkNN", "MLkNN_plus", "SMGCN42",
                                          "SDPR", "DeepSeek", "RAG", "RAG_plus") if v in arms}}.items():
            require(arms[k] == old[name] and entry["scores"][k] == prior["scores"][name], "reference mismatch")
        pool = entry["pool"]
        require(pool["n"] == entry["n"]-entry["n_repeated"] and 0 <= pool["old"]+pool["extra"] <= pool["targets"],
                "shortlist coverage")
        for k, edits in entry["edits"].items():
            for size, val in edits.items():
                diff = entry["scores"]["agent"]["p"+size]-entry["scores"][k]["p"+size]
                require(val["added"]-val["removed"] == val["net"] == round(entry["n"]*int(size)*diff), "hit changes")
                if k == "closed":
                    require(pool["correct"+size] == val["added"] and pool["removed"+size] == val["removed"]
                            and pool["swaps"+size] >= max(val["added"], val["removed"]), "displacements")
        if not study.isdigit():
            differences(entry["scores"], entry["deltas"], "agent")
        for mode, trajectory in post["history"][study].items():
            learner = lock["studies"][study][mode]
            for i, item in enumerate(offers["trace"][study][mode], 1):
                clones = [k for k, v in learner["rules"].items() if k.startswith(f"r{i}_")
                          and v["w"] == [.3, .3, .3, .3, .5, .75, 0., 0.] and v["cost"] == 0]
                require(lock["studies"][study]["grid"] == "prior" and clones == item["offered_grid"],
                        "inconsistent grid attribution")
            active = ["base"]*3
            for i, decision in enumerate(learner["decisions"]):
                require(decision["incumbent"] == active[-1], "wrong incumbent")
                active.extend([decision["selected"]]*(2 if i < 2 else 1))
            require([v["active"] for v in trajectory] == active, "premature promotion")
            require(sum(v["n"] for v in trajectory) == practice[study]["n"], "practice length")
    for k, stats in hba["scores"].items():
        for metric, values in stats.items():
            equal(values["mean"], fmean(v["scores"][k][metric] for v in hba["runs"].values()), "mean")
    differences(hba["scores"], hba["deltas"], "agent")
    differences(hba["novel"]["means"], hba["novel"]["deltas"], "agent")
    require(hba["passed"] == {k: hba["deltas"][k]["p5"]["ci95"][0] > 0 for k in
                              ("base", "grid", "hidden", "pilot")}, "primary contrast")
    for key in ("multi", "joint_deltas"):
        differences(report["sdpr"]["scores"], report["sdpr"][key], "agent_joint")
    for arm, record in report["sdpr"]["author"].items():
        for key, value in record["checked"].items():
            equal(value, report["sdpr"]["scores"][arm][key], "author check")
    subsets = read_json(DOCS / "bridge/subsets.json")["sets"]
    for name, subset in subsets.items():
        info = post["subsets"][name]
        require(all(info[k] == v for k, v in subset.items()), "robustness subset")
        differences(info["means"], info["deltas"], "agent")
    print(f"reopen: {sum(len(v['rankings']) for v in studies.values())} rankings, {audit['windows']} windows")
    return report


def verify_within(previous):
    folder = DOCS / "within"
    lock, signed, audit, report, practice = [read_json(folder / f"{k}.json")
                                             for k in ("lock", "submitted", "audit", "scores", "practice")]
    check_sources(lock)
    require(signed["code"] == digest(Path("scripts/bench_within.py").read_text(encoding="utf8")), "within code")
    parent = read_json(DOCS / "reopen/submitted.json")
    require(lock["parent"] == digest(parent) and report["submitted"] == digest(signed), "within sources")
    require(digest(lock) == signed["lock"] == audit["lock"], "within lock")
    require(audit["rows"] == 72120 and audit["matched"] == 1983256 and audit["windows"] == 128
            and len(read_json(folder / "answers.json")) == 27 and audit["prompts"] == 48, "within replay")
    for k, expected in (("limited", [148, 0]), ("free", [148, -624])):
        require([sum(v[k][i]-v["base"][i] for v in practice.values()) for i in (0, 1)] == expected,
                "diagnostic mismatch")
    studies, hba = signed["studies"], report["hba"]
    require(studies.keys() == parent["studies"].keys() == lock["studies"].keys() == practice.keys(), "coverage")
    for study, signature in studies.items():
        entry = hba["runs"][study] if study.isdigit() else report[study]
        prior = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
        names = signature["rankings"]
        old = parent["studies"][study]["rankings"]
        check_scores(entry, names)
        require(entry["targets"] == prior["targets"] and len(names) == (31 if study == "sdpr" else 15),
                "different evaluation")
        require(10*entry["n"] == signature["same_twenty"] and entry["n_repeated"] == signature["repeated"]
                == prior["n_repeated"], "dispatch")
        for k in ("parent", "old_grid", "prior_pilot", "LR_plus", "kNN50_plus", "SDPR", "RAG", "RAG_plus",
                  "MLkNN", "MLkNN_plus", "SMGCN42", "DeepSeek", "LR", "parent_joint", "old_grid_joint"):
            if k not in names:
                continue
            source = k.replace("parent", "agent").replace("old_grid", "grid").replace("prior_pilot", "pilot")
            require(names[k] == old[source] and entry["scores"][k] == prior["scores"][source],
                    "changed earlier control")
        for k in ("parent", "old_grid", "hidden", "grid", "first", "offer", "zero", "reverse", "no_bg",
                  "equal_prior", "pilot"):
            edits = entry["edits"][k]
            if k != "old_grid":
                require(edits["20"]["changed"] == 0, "different twenty")
            diff = entry["scores"]["agent"]["p5"]-entry["scores"][k]["p5"]
            five = edits["5"]
            require(five["added"]-five["removed"] == five["net"] == round(5*entry["n"]*diff), "different edit count")
        spec = lock["studies"][study]
        require(spec["probes"][spec["grid"]] == max(spec["probes"].values()), "training comparator")
        for mode in ("shown", "hidden"):
            state = spec[mode]
            active = "parent"
            for choice in state["decisions"]:
                require(active == choice["incumbent"], "promotion")
                active = choice["selected"]
                if active != choice["incumbent"]:
                    effects = choice["trials"][active]
                    require(min(effects["front"]) >= 0 and sum(effects["front"]) > 0 and effects["tail"] == [0, 0],
                            "promotion evidence")
            require(len(state["windows"]) == 8 and sum(v[0] for v in state["windows"]) == practice[study]["n"],
                    "stream length")
        if not study.isdigit():
            differences(entry["scores"], entry["deltas"], "agent")
    for k, metrics in hba["scores"].items():
        for metric, values in metrics.items():
            equal(values["mean"], fmean(v["scores"][k][metric] for v in hba["runs"].values()), "within mean")
    differences(hba["scores"], hba["deltas"], "agent")
    differences(hba["novel"]["means"], hba["novel"]["deltas"], "agent")
    require(hba["passed"] == {k: hba["deltas"][k]["p5"]["ci95"][0] > 0
                              for k in ("parent", "old_grid", "grid", "hidden", "pilot")}, "primary endpoint")
    for key in ("multi", "joint_deltas"):
        differences(report["sdpr"]["scores"], report["sdpr"][key], "agent_joint")
    clean = report["sdpr"]["clean"]
    require(clean["n"] == 2945, "changed clean cohort")
    differences(clean["means"], clean["deltas"], "agent")
    for arm, record in report["sdpr"]["author"].items():
        for key, value in record["checked"].items():
            equal(value, report["sdpr"]["scores"][arm][key], "author function")
    print(f"within: {sum(len(v['rankings']) for v in studies.values())} rankings, {audit['matched']} lists")
    return report


def verify_retention(reopen, within):
    data = read_json(DOCS / "within/retention.json")
    for label, scores in (("reopen", reopen), ("within", within)):
        study = data[label]
        lock = read_json(DOCS / label / "lock.json")
        require(digest(scores) == study["scores"] and study["runs"].keys() == lock["studies"].keys(), "audit")
        for s, log in study["runs"].items():
            entry = scores["hba"]["runs"][s] if s.isdigit() else scores[s]
            for k, counts in log["hits"].items():
                diff = entry["scores"]["agent"]["tail5"]-entry["scores"][k]["tail5"]
                require(counts["head"]+counts["tail"] == entry["edits"][k]["5"]["net"]
                        and counts["tail"] == round(diff*entry["n"]*5), "head and tail arithmetic")
            for m in ("shown", "hidden"):
                decisions = lock["studies"][s][m]["decisions"]
                expected = [(i, d) for i, d in enumerate(decisions, 1) if d["incumbent"] != d["selected"]]
                for (i, d), item in zip(expected, log[m], strict=True):
                    require(item["stage"] == i and item["new"] == d["selected"] and item["old"] == d["incumbent"],
                            "different intervention")
                    trial = d["trials"][item["new"]]
                    require(item["gate"] == [list(v) for v in zip(trial["front"], trial["tail"], strict=True)],
                            "different evidence")


def verify_confirmation(prior):
    folder = DOCS / "within/confirmation"
    selected, signed, data = [read_json(folder / f"{k}.json") for k in ("decisions", "submitted", "scores")]
    require(selected["code"] == digest(Path("scripts/confirm_within.py").read_text(encoding="utf8")),
            "confirmation source")
    require(selected["scores"] == digest(prior) and signed["selection"] == digest(selected)
            and data["submission"] == digest(signed), "confirmation chain")
    lock = read_json(DOCS / "within/lock.json")
    parent = read_json(DOCS / "within/submitted.json")
    require(selected["lock"] == digest(lock) and selected["studies"].keys() == signed["studies"].keys()
            == lock["studies"].keys(), "confirmation inputs")
    for study, modes in selected["studies"].items():
        record = signed["studies"][study]
        current = data["hba"]["runs"][study] if study.isdigit() else data[study]
        before = prior["hba"]["runs"][study] if study.isdigit() else prior[study]
        require(current["means"].keys() == record.keys() and current["n"] == before["n"], "confirmation cohort")
        for k in ("parent", "agent", "hidden", "first", "grid", "old_grid", "zero"):
            require(record[k] == parent["studies"][study]["rankings"][k], "changed original")
            for metric, value in current["means"][k].items():
                equal(value, before["scores"][k][metric], "changed baseline")
        for mode, scenarios in modes.items():
            decisions = lock["studies"][study][mode]["decisions"]
            changes = [(i, d["selected"]) for i, d in enumerate(decisions, 1) if d["incumbent"] != d["selected"]]
            for name, entry in scenarios.items():
                active = "parent"
                for trial, (stage, new) in zip(entry["trials"], changes, strict=True):
                    require(trial["old"] == active and trial["new"] == new and trial["stage"] == stage, "lineage")
                    first, second = trial["gate"]
                    passed = min(first[0], second[0]) >= 0 and first[0]+second[0] > 0
                    if name in ("confirm", "both"):
                        passed &= trial["next"][0] >= 0
                    if name in ("tail", "both"):
                        passed &= first[1]+second[1] >= 0
                    require(trial["pass"] == passed, "screen decision")
                    if passed:
                        active = new
                require(entry["selected"] == active, "incorrect terminal")
                if name == "original":
                    require(active == decisions[-1]["selected"], "different original")
                else:
                    equal(current["means"][mode+"_"+name]["p20"], current["means"]["agent"]["p20"],
                          "changed twenty")
        if not study.isdigit():
            differences(current["means"], current["deltas"], "agent")
    hba = data["hba"]
    for arm, metrics in hba["means"].items():
        for k, mean in metrics.items():
            equal(mean, fmean(x["means"][arm][k] for x in hba["runs"].values()), "pooled mean")
    differences(hba["means"], hba["deltas"], "agent")
    print("Admission replay: eight courses with and without proposal feedback")
    return data


def verify_changes(folder, scores, previous):
    changes, nested, stress = [read_json(folder / f"{k}.json") for k in ("changes", "nested", "sensitivity")]
    require(changes["scores"] == nested["scores"] == stress["coverage"] == digest(scores)
            and stress["original"] == digest(previous), "sensitivity audit")
    totals = {"agent": {5: 0, 20: 0}, "full": {5: 0, 20: 0}, "grid": {5: 0, 20: 0}}
    for s, records in changes["studies"].items():
        report = scores["hba"]["runs"][s] if s.isdigit() else scores[s]
        for name, arms in records.items():
            for d, obs in arms.items():
                short = nested["studies"][s][name][d]
                values = report["scores"]
                diff = (values[name]["p"+d]-values["base"]["p"+d])*report["n"]*int(d)
                require(round(diff) == obs["net"] == obs["added"]-obs["removed"] ==
                        short["short_added"]-short["short_removed"]+short["other_net"], "nested accounting")
                if s.isdigit() and name in totals:
                    totals[name][int(d)] += short["other_net"]
    for cohort, ref in (("sdpr", "agent"), ("hba", "coverage_agent")):
        results = stress[cohort]
        differences(results["means"], results["deltas"], ref)
        for k, data in results["means"].items():
            newer = k.startswith("coverage_")
            registry = (scores if newer else previous)[cohort]["scores"][k.removeprefix("coverage_")]
            for metric in ("p5", "p20"):
                raw = registry[metric]["mean"] if cohort == "hba" else registry[metric]
                require(raw+1e-10 >= data[metric], "increased after deleting short-name credit")
    hba = stress["hba"]
    for name, entry in totals.items():
        for d, v in entry.items():
            metric = "p"+str(d)
            delta = hba["means"]["coverage_"+name][metric]-hba["means"]["agent"][metric]
            require(round(delta*d*hba["n"]) == v, "sensitivity recalc")


def verify_coverage(previous):
    docs = DOCS / "fragments"
    frequency = read_json(docs / "frequency.json")
    recovery = read_json(docs / "vocabulary.json")
    require(frequency["scores"] == digest(previous) and recovery["n"] == 48266
            and recovery["old"] == 753 and recovery["full"] == 811 and recovery["old_count"] == 301933
            and recovery["new_count"] == sum(recovery["counts"].values()) == 6472
            and recovery["affected"] == 3701 and recovery["ambiguous"] == 12, "wrong vocabulary recovery")
    for band, record in frequency["total"].items():
        for measure, value in record.items():
            require(value == sum(r["bands"][band][measure] for r in frequency["runs"].values()), "band count")
    for k, item in frequency["runs"].items():
        ref = previous["hba"]["runs"][k]
        stats = item["bands"]
        bins = ("head", "other_over_1000", "101_1000", "11_100", "1_10", "zero")
        require(sum(item["sizes"][b] for b in bins) == 811 and ref["n"] == item["n"], "label distribution")
        for arm in ("agent", "parent", "grid", "base", "hidden", "pilot"):
            for depth in (5, 20):
                key = arm+"_h"+str(depth)
                total = sum(stats[b][key] for b in bins)
                require(total == stats["shared"][key]+stats["absent"][key] and
                        total == round(ref["scores"][arm]["p"+str(depth)]*depth*item["n"]), "bin accuracy")
                if depth == 5:
                    require(total-stats["head"][key] == round(ref["scores"][arm]["tail5"]*5*item["n"]),
                            "non-head definition")
    folder = docs / "coverage"
    matrix, locked, signed, replay, scores = [read_json(folder / f"{k}.json")
                                              for k in ("matrix", "lock", "submitted", "audit", "scores")]
    check_sources(locked)
    check_sources({"code": {"bench_coverage.py": signed["code"]}})
    require(digest(matrix) == locked["matrix"] and matrix["config"]["recovery"] == digest(recovery)
            and set(matrix["config"]["columns"][1:]) == recovery["counts"].keys(), "matrix provenance")
    require(not any(e for mode in matrix["views"].values() for e in mode["errors"].values()), "shared column")
    require(locked["parent"] == previous["submitted"] and locked["answers"] == digest(read_json(folder / "answers.json"))
            and signed["lock"] == digest(locked) == replay["lock"] and scores["submitted"] == digest(signed),
            "incomplete coverage records")
    require(replay["windows"] == 112 and replay["cases"] == 65602 and replay["replies"] == 42,
            "coverage replay")
    parents = read_json(docs / "submitted.json")["studies"]
    require(signed["studies"].keys() == locked["studies"].keys() == set(parents)-{"sdpr"}, "wrong cohorts")
    for k, sig in signed["studies"].items():
        model = locked["studies"][k]
        require(model["probes"][model["grid"]] == max(model["probes"].values()), "wrong training winner")
        for channel in ("shown", "hidden"):
            state, current = model[channel], "base"
            for decision in state["decisions"]:
                require(decision["incumbent"] == current, "wrong incumbent")
                eligible = {}
                for name, ((p, x), (q, y)) in decision["trials"].items():
                    if min(p, q) >= 0 and p+q > 0 and x+y >= 0:
                        eligible[name] = (p+q, x+y, min(p, q))
                current = max(eligible, key=eligible.get, default=current)
                require(decision["selected"] == current, "wrong admission")
        ref = previous["hba"]["runs"][k] if k.isdigit() else previous[k]
        entry = scores["hba"]["runs"][k] if k.isdigit() else scores[k]
        arms = sig["rankings"]
        check_scores(entry, arms)
        require(len(arms) == 17 and arms["base"] == parents[k]["rankings"]["agent"]
                and entry["scores"]["base"] == ref["scores"]["agent"] and entry["targets"] == ref["targets"],
                "changed baseline")
        final = model["shown"]["decisions"][-1]["selected"]
        if model["shown"]["rules"][final]["cost"] is None:
            require(arms["agent"] == arms["closed"], "closed intervention")
        if k.isdigit():
            for b, data in entry["frequency"].items():
                old = frequency["runs"][k]["bands"][b]
                require(old["gold"] == data["gold"] and old["in_rows"] == data["in_rows"]
                        and all(old["agent_"+m] == data["base_"+m] for m in ("n5", "h5", "n20", "h20")),
                        "changed strata")
        else:
            differences(entry["scores"], entry["deltas"], "agent")
    pooled = scores["hba"]
    for arm, metrics in pooled["scores"].items():
        for k, v in metrics.items():
            equal(v["mean"], fmean(row["scores"][arm][k] for row in pooled["runs"].values()), "coverage mean")
    differences(pooled["scores"], pooled["deltas"], "agent")
    differences(pooled["scores"], {"base": pooled["full_vs_base"]}, "full")
    require(pooled["passed"] == {k: pooled["deltas"][k]["p5"]["ci95"][0] > 0
                                 for k in ("base", "full", "hidden", "grid")}, "coverage claim")
    verify_changes(folder, scores, previous)
    print("Coverage verified on seven native PTM splits, 119 rankings.")
    return scores


def verify_capacity(primary):
    folder = DOCS / "fragments"
    lock, first, checked, test = [read_json(folder / f"capacity{k}.json")
                                  for k in ("_lock", "_submitted", "_checked", "")]
    require(lock["lock"] == digest(read_json(folder / "lock.json")) and lock["seeds"] == 64
            and lock["n"] == 577+64*12, "changed combination menu")
    policy = checked["policy"]
    check_sources(policy)
    require(first["records"] == checked["records"] and first["policy"]["source"] == policy["source"]
            == primary["submitted"] and first["policy"]["lock"] == policy["lock"] == digest(lock),
            "combination recheck")
    require(test["signed"] == digest(checked) and test["primary"] == digest(primary), "changed evaluation")
    require(checked["records"].keys() == lock["studies"].keys() == set(test)-{"signed", "primary", "hba"},
            "missing combination study")
    for s, spec in lock["studies"].items():
        record = checked["records"][s]
        ids = {0, spec["grid"]}
        require(0 <= spec["grid"] < 577, "choice outside grid")
        for family in ("uniform", "gated"):
            require(len(spec[family]) == 64, "missing seed")
            for seed, seq in enumerate(spec[family]):
                allowed = set(range(577)) if family == "uniform" else {0, *range(577+12*seed, 589+12*seed)}
                require(len(seq) == 3 and set(seq) <= allowed, "invalid path")
                ids.add(seq[-1])
        require(record["ids"] == sorted(ids) and record["n"] == test[s]["n"], "unsubmitted combination")
    for s in (*lock["studies"], "hba"):
        data = test[s]
        prev = primary["hba"]["runs"][s] if s.isdigit() else primary[s]
        n = data["n"]
        require(n == (prev["n_exposures"] if s == "hba" else prev["n"]) and data["groups"] == prev["n_groups"],
                "combination cohort")
        for key, arm in enumerate(("p5", "tail5")):
            for ref in ("agent", "base"):
                before = prev["scores"][ref][arm]
                equal(data["means"][ref][arm], before["mean"] if s == "hba" else before, "combination anchor")
            ref = round(data["means"]["agent"][arm]*5*n)
            for k in ("uniform", "gated"):
                t = data["trials"][k]
                values = [x[key] for x in t["hits"]]
                require(len(values) == 64 and t["better"][key] == sum(v > ref for v in values)
                        and t["equal"][key] == values.count(ref), "seed counts")
                equal(data["means"][k][arm], fmean(values)/n/5, "seed mean")
                if s == "hba":
                    require(values == [sum(test[a]["trials"][k]["hits"][j][key] for a in primary["hba"]["runs"])
                                       for j in range(64)], "fold pairing")
            if s == "hba":
                equal(data["means"]["grid"][arm], fmean(test[a]["means"]["grid"][arm]
                                                        for a in primary["hba"]["runs"]), "combined choice")
        if not s.isdigit():
            differences(data["means"], data["deltas"], "agent")
    print("Combination controls verified for 577 grid choices and two groups of 64 seeds.")
    return test


def verify_fragments(previous):
    folder = DOCS / "fragments"
    lock, signed, audit, scores, practice = [read_json(folder / f"{k}.json")
                                             for k in ("lock", "submitted", "audit", "scores", "practice")]
    check_sources(lock)
    require(signed["code"] == digest(Path("scripts/bench_fragments.py").read_text(encoding="utf8")), "forecast code")
    parent = read_json(DOCS / "within/submitted.json")
    require(lock["parent"] == digest(parent) and scores["submitted"] == digest(signed), "fragment sources")
    require(digest(lock) == signed["lock"] == audit["lock"], "fragment lock")
    require(audit["rows"] == 72120 and audit["matched"] == 1759728 and audit["windows"] == 128
            and len(read_json(folder / "answers.json")) == 27 and audit["prompts"] == 48, "fragment replay")
    studies, hba = signed["studies"], scores["hba"]
    require(studies.keys() == parent["studies"].keys() == lock["studies"].keys() == practice["studies"].keys(),
            "incomplete phrase study")
    for study, sig in studies.items():
        current = hba["runs"][study] if study.isdigit() else scores[study]
        old = previous["hba"]["runs"][study] if study.isdigit() else previous[study]
        names = sig["rankings"]
        check_scores(current, names)
        require(current["targets"] == old["targets"] and len(names) == (38 if study == "sdpr" else 22),
                "changed targets or controls")
        require(sig["n"] == old["n"] and sig["same_twenty"] == sig["n"]*17
                and current["n_repeated"] == sig["repeated"] == old["n_repeated"], "test dispatch")
        refs = {"base": "equal_prior", "parent": "agent", "old_grid": "grid", "previous_hidden": "hidden",
                "parent_joint": "agent_joint", "old_grid_joint": "grid_joint"}
        for k in (*refs, "LR_plus", "kNN50_plus", "SDPR", "RAG", "RAG_plus", "MLkNN", "MLkNN_plus", "SMGCN42",
                  "DeepSeek", "LR"):
            if k not in names:
                continue
            ref = refs.get(k, k)
            require(names[k] == parent["studies"][study]["rankings"][ref]
                    and current["scores"][k] == old["scores"][ref], "changed inherited ranking")
        for arm, edits in current["edits"].items():
            if arm in ("parent", "old_grid", "previous_hidden", "base", "grid", "hidden", "pilot", "first", "offer",
                       "no_brief", "no_contrary", "no_shared", "no_unique", "shared", "all_phrases", "unique",
                       "unconditional", "repeat", "reverse"):
                require(edits["20"]["changed"] == 0, "different twenty")
            for k in ("5", "20"):
                diff = current["scores"]["agent"]["p"+k]-current["scores"][arm]["p"+k]
                delta = edits[k]
                require(delta["added"]-delta["removed"] == delta["net"] == round(int(k)*current["n"]*diff),
                        "changed displacement")
        spec = lock["studies"][study]
        require(spec["probes"][spec["grid"]] == max(spec["probes"].values())
                and len(spec["probes"]) == 17, "probe selection")
        for mode in ("shown", "hidden"):
            state = spec[mode]
            active, changed = "base", []
            for i, decision in enumerate(state["decisions"], 1):
                require(active == decision["incumbent"], "unexpected starting program")
                eligible = {}
                for k, (a, b) in decision["trials"].items():
                    if min(a[0], b[0]) >= 0 and a[0]+b[0] > 0 and a[1]+b[1] >= 0:
                        eligible[k] = (a[0]+b[0], a[1]+b[1], min(a[0], b[0]))
                chosen = max(eligible, key=eligible.get, default=active)
                require(chosen == decision["selected"], "different selection")
                if chosen != active:
                    changed.append((i, active, chosen))
                active = chosen
            require(changed == [(p["stage"], p["old"], p["new"]) for p in state["changes"]], "incorrect trace")
            require(len(state["windows"]) == 8 and sum(v[0] for v in state["windows"]) ==
                    practice["studies"][study]["n"], "practice coverage")
        if not study.isdigit():
            differences(current["scores"], current["deltas"], "agent")
    for arm, metrics in hba["scores"].items():
        for k, v in metrics.items():
            equal(v["mean"], fmean(row["scores"][arm][k] for row in hba["runs"].values()), "phrase mean")
    differences(hba["scores"], hba["deltas"], "agent")
    differences(hba["novel"]["means"], hba["novel"]["deltas"], "agent")
    require(hba["passed"] == {k: hba["deltas"][k]["p5"]["ci95"][0] > 0 for k in
                              ("parent", "old_grid", "base", "grid", "hidden", "pilot")}, "primary controls")
    require(hba["tail_passed"] == {k: hba["deltas"][k]["tail5"]["ci95"][0] > 0 for k in ("base", "parent")},
            "tail controls")
    for key in ("multi", "joint_deltas"):
        differences(scores["sdpr"]["scores"], scores["sdpr"][key], "agent_joint")
    clean = scores["sdpr"]["clean"]
    require(clean["n"] == 2945, "clean cohort")
    differences(clean["means"], clean["deltas"], "agent")
    for arm, record in scores["sdpr"]["author"].items():
        for key, value in record["checked"].items():
            equal(value, scores["sdpr"]["scores"][arm][key], "author check")
    print(f"fragments: {sum(len(v['rankings']) for v in studies.values())} rankings, {audit['matched']} lists")
    return scores


def verify_register(fragments, coverage):
    folder = DOCS / "register"
    lock, signed, audit, training, data = [read_json(folder / f"{key}.json")
                                          for key in ("lock", "submitted", "audit", "practice", "scores")]
    check_sources(lock)
    check_sources({"code": {"bench_register.py": signed["code"], "diagnose_register.py": training["code"]}})
    require(lock["answers"] == digest(read_json(folder / "answers.json"))
            and digest(lock) == signed["lock"] == audit["lock"] and data["submitted"] == digest(signed),
            "unmatched selective edit records")
    require((audit["windows"], audit["prompts"], audit["rows"], audit["lists"]) == (128, 48, 72120, 3798101),
            "incomplete selective edit replay")
    parents = read_json(DOCS / "fragments/coverage/submitted.json")["studies"]
    prior = read_json(DOCS / "fragments/submitted.json")["studies"]
    require(lock["studies"].keys() == signed["studies"].keys() == prior.keys(), "changed edit cohorts")
    pooled = data["hba"]
    runs = pooled["runs"]
    diagnosis = read_json(folder / "diagnosis.json")
    check_sources({"code": {"credit_register.py": diagnosis["code"]}})
    require(diagnosis["scores"] == digest(data) and diagnosis["studies"].keys() == runs.keys(),
            "different post-hoc data")
    for name, item in diagnosis["studies"].items():
        for mode, changes in item["history"].items():
            trace = lock["studies"][name][mode]["changes"]
            for c, expected in zip(changes, trace, strict=True):
                require(all(c[k] == v for k, v in expected.items()) and c["paired"][2] == c["next"]
                        and c["paired"] == [a[3]-b[3] for a, b in zip(c["admitted"], c["previous"], strict=True)],
                        "incorrect credit")
        edits = item["front"]
        effect = runs[name]["edits"]["all"]
        for key in ("in", "out", "n", "net", "only_in", "only_out"):
            require(all(edits[k][key]+edits["not_"+k][key] == edits["all"][key]
                        for k in ("both", "near", "short", "higher_frequency", "light")), "front subgroups")
        require(edits["all"]["net"] == effect.get("front_in", 0)-effect.get("front_out", 0), "different credit")
    for name, model in lock["studies"].items():
        for lane, selected in model["grid"].items():
            trials = model["probes"][lane]
            require(sum(trials[selected]) == max(map(sum, trials.values())), "wrong full grid control")
        traces = [model[m][trace] for m in ("shown", "hidden") for trace in ("decisions", "matched")]
        for trace in [*traces, model["online"]]:
            active = dict.fromkeys(model["grid"], "keep")
            require(len(trace) == 3, "missing edit checks")
            for i, decision in enumerate(trace):
                require(decision["incumbent"] == active, "incumbent drift")
                for lane, choices in decision["trials"].items():
                    eligible = {k: (sum(v), min(v)) for k, v in choices.items() if min(v) >= 0 and sum(v) > 0}
                    selected = decision["selected"][lane]
                    require(eligible.get(selected) == max(eligible.values()) if eligible else selected == active[lane],
                            "unverified edit")
                active = decision["selected"]
        for i, limit in enumerate(model["limits"]):
            for lane, size in limit.items():
                require(size == min(len(model[c]["offers"][i][lane]) for c in ("shown", "hidden"))
                        and all(len(model[c]["matched"][i]["trials"][lane]) == size for c in ("shown", "hidden")),
                        "unequal matched offer counts")
        proof = signed["studies"][name]
        arms = proof["rankings"]
        report = runs[name] if name.isdigit() else data[name]
        check_scores(report, arms)
        origin = fragments if name == "sdpr" else coverage
        ref = origin["hba"]["runs"][name] if name.isdigit() else origin[name]
        sig = (prior if name == "sdpr" else parents)[name]["rankings"]
        require(len(arms) == (32 if name == "sdpr" else 20) and arms["base"] == sig["agent"]
                and arms["phrase"] == prior[name]["rankings"]["agent"] and report["targets"] == ref["targets"]
                and report["scores"]["base"] == ref["scores"]["agent"] and report["n"] == proof["n"],
                "changed edit comparator")
        scores, stats = report["scores"], report["edits"]["all"]
        for key, value in stats.items():
            require(value == sum(report["edits"][k].get(key, 0) for k in ("use", "other")), "partition error")
        for depth, lanes in ((5, ["front"]), (20, ["rare", "general"])):
            key = "p"+str(depth)
            hits = round((scores["agent"][key]-scores["base"][key])*report["n"]*depth)
            net = sum(stats.get(k+"_in", 0)-stats.get(k+"_out", 0) for k in lanes)
            require(hits == net, "unexplained net hits")
        for arm, prop in (("base", "before"), ("agent", "after")):
            require(stats[prop] == round(report["extra"][arm]["hits20"]*report["n"]), "rare hit count")
    for arm, metrics in pooled["scores"].items():
        for key, stat in metrics.items():
            equal(stat["mean"], fmean(v["scores"][arm][key] for v in runs.values()), "edit mean")
        for key, value in pooled["extra"][arm].items():
            equal(value, fmean(v["extra"][arm][key] for v in runs.values()), "edit sensitivity mean")
    for group, stats in pooled["edits"].items():
        for key, value in stats.items():
            require(value == sum(r["edits"][group].get(key, 0) for r in runs.values()), "edit totals")
    for entry in (pooled, data["sdpr"], data["fresh"], data["grouped"]):
        differences(entry["scores"], entry["deltas"], "agent")
        differences(entry["scores"], {"hidden_matched": entry["matched_deltas"]}, "matched")
        differences(entry["extra"], entry["extra_deltas"], "agent")
    sd = data["sdpr"]
    differences(sd["scores"], sd["multi"], "agent_joint")
    differences(sd["scores"], sd["joint_deltas"], "agent_joint")
    for k, v in sd["author"].items():
        for m, x in v["checked"].items():
            equal(x, sd["scores"][k][m], "edit author metrics")
    passed = {m: {k: pooled["deltas"][k][m]["ci95"][0] > 0 for k in ("base", "grid", "online", "pilot", "hidden")}
              for m in ("p5", "p20")}
    require(passed == pooled["passed"] and pooled["rare_passed"] ==
            (passed["p20"]["base"] and pooled["extra_deltas"]["base"]["hits20"]["ci95"][0] > 0), "edit claim")
    print("register: 172 rankings, 48 prompts, 128 windows")
    return data


def verify_disagreement(parent):
    folder = DOCS / "disagreement"
    lock, signed, audit, report = [read_json(folder / (name+".json")) for name in ("lock", "submitted", "audit", "scores")]
    check_sources(lock)
    check_sources({"code": {"bench_disagreement.py": signed["code"]}})
    require(lock["parent"] == parent["submitted"] and signed["lock"] == digest(lock) == audit["lock"]
            and digest(signed) == report["submitted"] and digest(read_json(folder / "answers.json")) == lock["answers"],
            "conflict provenance")
    require((audit["prompts"], audit["windows"], audit["rows"], audit["lists"]) == (48, 128, 72120, 2473027),
            "incomplete disagreement replay")
    anchors = read_json(DOCS / "register/submitted.json")["studies"]
    previous = read_json(DOCS / "scoped/submitted.json")["studies"]
    validated = read_json(DOCS / "scoped/scores.json")["hba"]["valid"]["runs"]
    require(set(anchors) == lock["studies"].keys() and signed["studies"].keys() ==
            set(anchors) | {k+"_valid" for k in validated}, "missing disagreement cohort")
    for model in lock["studies"].values():
        scores = {k: sum(r[3] for r in v) for k, v in model["probes"].items()}
        require(len(scores) == 23 and scores[model["grid"]] == max(scores.values()), "wrong disagreement grid")
        traces = [model[c][t] for c in ("shown", "hidden") for t in ("choices", "matched")]
        for i, n in enumerate(model["limits"]):
            require(n == min(len(model[c]["offers"][i]) for c in ("shown", "hidden"))
                    and all(len(model[c]["matched"][i]["trials"]) == n for c in ("shown", "hidden")), "offer pairing")
        for trace in [*traces, model["online"]]:
            active = "keep"
            for change in trace:
                require(change["active"] == active, "unmatched choice")
                admitted = {}
                for key, pair in change["trials"].items():
                    values = [x for group in pair.values() for x in group]
                    require(len(values) == 4 and all(a+b <= n and a-b == v for n, a, b, v in values), "pair counts")
                    strength = min(sum(x[3] for x in seq)-math.sqrt(sum(x[1]+x[2] for x in seq))
                                   for seq in pair.values())
                    if strength > 0 and all(x[3] >= 0 for x in values):
                        admitted[key] = (strength, sum(x[3] for x in pair["baseline"]))
                active = change["selected"]
                require(admitted.get(active) == max(admitted.values()) if admitted else active == change["active"],
                        "disagreement admission")
    for key, spec in signed["studies"].items():
        seed = key.split("_")[0]
        transfer = key.endswith("_valid")
        table = "transfer" if transfer else "hba"
        entry = report[table]["runs"][seed] if seed.isdigit() else report[seed]
        old = validated[seed] if transfer else parent["hba"]["runs"][seed] if seed.isdigit() else parent[seed]
        counter = "hold" if transfer else "prior"
        source = previous if transfer else anchors
        ranks = spec["rankings"]
        check_scores(entry, ranks)
        require(len(ranks) == (17 if key == "sdpr" else 14) and ranks[counter] == source[key]["rankings"]["agent"]
                and entry["targets"] == old["labels" if transfer else "targets"]
                and entry["scores"][counter] == old["scores"]["agent"], "changed disagreement reference")
        for arm, values in entry["edits"].items():
            raw = entry["scores"][arm]
            gain = (raw["p5"]-entry["scores"]["hold"]["p5"])*entry["n"]*5
            require(raw["p20"] == entry["scores"]["hold"]["p20"]
                    and round(gain) == values["net"] == values["wins"]-values["losses"]
                    and values["n"] >= values["wins"]+values["losses"], "changed set or wrong effect")
        if lock["studies"][seed]["shown"]["choices"][-1]["selected"] == "keep":
            require(ranks["agent"] == ranks["hold"], "inactive rule")
    for key in ("hba", "transfer", "sdpr", "fresh", "grouped"):
        entry = report[key]
        differences(entry["scores"], entry["deltas"], "agent")
        for arm, effects in entry["contrasts"].items():
            differences(entry["scores"], effects, arm)
        if "runs" in entry:
            for arm, metrics in entry["scores"].items():
                for m, stat in metrics.items():
                    equal(stat["mean"], fmean(x["scores"][arm][m] for x in entry["runs"].values()), "conflict mean")
                for m, n in entry["edits"][arm].items():
                    require(n == sum(x["edits"][arm][m] for x in entry["runs"].values()), "conflict count")
            require(entry["passed"] == {k: entry["deltas"][k]["p5"]["ci95"][0] > 0 for k in
                                        ("hold", "prior", "prior_agree", "grid", "grid_agree", "online", "hidden")},
                    "incorrect disagreement claim")
    sdpr = report["sdpr"]
    differences(sdpr["scores"], sdpr["multi"], "agent_joint")
    for k, v in sdpr["author"].items():
        for m, x in v["checked"].items():
            equal(x, sdpr["scores"][k][m], "conflict author metrics")
    extra = read_json(folder / "paired_submission.json")
    paired = read_json(folder / "paired.json")
    check_sources({"code": {"paired_disagreement.py": extra["code"]}})
    early = read_json(DOCS / "scoped/scores.json")["hba"]["test"]["runs"]
    require(paired["submitted"] == digest(extra) and extra["submitted"] == digest(signed)
            and extra["lock"] == digest(lock) and paired["counts"].keys() == extra["plans"].keys() == early.keys()
            and paired["n"] == report["hba"]["n_exposures"] and paired["n_groups"] == report["hba"]["n_groups"],
            "wrong same-case population")
    for seed, counts in paired["counts"].items():
        entry = report["hba"]["runs"][seed]
        require(counts["hold"][0] == round(early[seed]["scores"]["agent"]["p5"]*5*entry["n"])
                and all(v[1] == round(entry["scores"][k]["p5"]*5*entry["n"]) for k, v in counts.items()),
                "changed same-case scores")
    for k, effect in paired["deltas"].items():
        x, y = (sum(row[k][j]-row["hold"][j] for row in paired["counts"].values())/(5*paired["n"]) for j in (0, 1))
        for name, delta in (("early", x), ("current", y), ("interaction", x-y)):
            equal(effect[name]["delta"], delta, "reader interaction")
    transitions = read_json(folder / "transitions.json")
    check_sources({"code": {"trace_disagreement.py": transitions["code"]}})
    require(transitions["submitted"] == digest(extra) and transitions["counts"].keys() == early.keys(),
            "changed transition studies")
    for arm, metrics in transitions["total"].items():
        for k, value in metrics.items():
            require(value == sum(row[arm][k] for row in transitions["counts"].values()), "incorrect transitions")
        for seed, trial in transitions["counts"].items():
            values = trial[arm]
            for idx, name in enumerate(("early", "current")):
                counts = paired["counts"][seed]
                require(values[name+"_win"]-values[name+"_loss"] == counts[arm][idx]-counts["hold"][idx],
                        "net wins from different trials")
                for outcome in ("win", "loss"):
                    key = name+"_"+outcome
                    seq = [values[key+"_in_other_"+str(i)] for i in (5, 13, 20)]+[values[key]]
                    require(seq == sorted(seq), "label rank mismatch")
    print("disagreement: 185 rankings, 48 prompts, 128 windows, paired reader check")
    return report


def verify_differential_choice(track, paired=True):
    current = "keep"
    require(len(track) == 3, "missing decisions")
    for step in track:
        trials = step["trials"]
        require(step["prior"] == current and current in trials and trials["keep"] == [0, 0, 0.], "wrong incumbent")
        scores = {k: (a+b, min(a, b)) for k, (a, b, gain) in trials.items()
                  if min(a, b) >= 0 and a+b > 0 and (not paired or gain > 0)}
        current = step["selected"]
        require((scores.get(current) == max(scores.values()) if scores else current == "keep"), "incorrect admission")


def verify_exchanges(folder, data):
    audit = read_json(folder / "exchanges.json")
    check_sources({"code": {"exchange_conditional.py": audit["code"]}})
    pooled = data["hba"]
    require(audit["scored"] == digest(data) and audit["n"] == pooled["n_exposures"]
            and audit["clusters"] == pooled["assignment"]["clusters"]
            and audit["studies"].keys() == pooled["runs"].keys() and len(audit["summary"]) == 10,
            "different exchange study")
    for arm, result in audit["summary"].items():
        for k, v in result.items():
            if k != "ci95":
                equal(sum(part[arm][k] for part in audit["studies"].values()), v, "exchanges by study")
        for name, block in audit["studies"].items():
            r, ref = block[arm], pooled["runs"][name]["changes"][arm]
            require(r["added"] == r["removed"] == ref["swaps"] and r["positive_in"] == ref["added"]
                    and r["positive_out"] == ref["removed"] and r["net"] == ref["net"]
                    and 0 <= r["mixed"] <= r["pairs"] <= r["added"] and r["mixed"] <= r["eligible"]
                    and -r["pairs"] <= r["low"] <= r["balanced"]+1.e-9
                    and r["balanced"]-1.e-9 <= r["high"] <= r["pairs"], "invalid exchange bounds")
            equal(r["balanced"]+r["residual"], r["net"], "exchange decomposition")


def verify_conditional(parent):
    folder = DOCS / "conditional"
    lock, audit, signed, data, pilot = [read_json(folder / f"{k}.json") for k in
                                        ("lock", "audit", "submitted", "scores", "pilot")]
    check_sources(lock)
    check_sources(pilot)
    check_sources({"code": {"bench_conditional.py": signed["code"], "audit_conditional.py": audit["code"]}})
    require(digest(lock) == audit["lock"] == signed["lock"] and data["submitted"] == digest(signed)
            and lock["parent"] == parent["submitted"] and lock["pilot"] == digest(pilot)
            and lock["answers"] == digest(read_json(folder / "answers.json")), "changed paired experiment")
    for k, (net, _) in lock["studies"]["42"]["probes"].items():
        require(net == sum(x["hits"][k]-x["hits"]["keep"] for x in pilot["history"]), "different fixed pilot")
    require(audit["verified"] == {k: [[516, 121]]*8 for k in ("shown", "hidden")}, "probe matrices")
    before = read_json(DOCS / "renewal/submitted.json")
    require(lock["studies"].keys() == before["studies"].keys() == signed["studies"].keys()
            == audit["studies"].keys(), "changed cases")
    for s, entry in lock["studies"].items():
        probes = entry["probes"]
        require(len(probes) == 121 and probes[entry["grid"]][0] == max(x[0] for x in probes.values())
                and probes[entry["paired_grid"]][0] == max(x[0] for k, x in probes.items()
                                                         if k == "keep" or x[1] > 0), "unverified grid")
        verify_differential_choice(entry["online"])
        for mode in ("shown", "hidden"):
            study = entry[mode]
            pairs = audit["studies"][s][mode]["pairs"]
            require(len(study["deployed"]) == 8 and len(study["offers"]) == len(pairs) == 3
                    and all(0 <= v <= (0 if mode == "hidden" else 5) for v in pairs), "unexpected feedback")
            for name in ("choices", "total_only", "matched"):
                verify_differential_choice(study[name], name != "total_only")
        receipt = signed["studies"][s]
        reference = parent["hba"]["runs"][s] if s.isdigit() else parent[s]
        row = data["hba"]["runs"][s] if s.isdigit() else data[s]
        require(receipt["plan"] == before["studies"][s]["plan"] and receipt["n"] == row["n"] == reference["n"]
                and row["targets"] == reference["targets"] and len(receipt["rankings"]) == (19 if s == "sdpr" else 16),
                "different differential observations")
        check_scores(row, receipt["rankings"])
        for k, source in (("prior", "prior"), ("renewal", "agent"), ("old_online", "online")):
            require(receipt["rankings"][k] == before["studies"][s]["rankings"][source]
                    and row["scores"][k] == reference["scores"][source], "changed inherited comparator")
        for k, v in row["changes"].items():
            require(v["added"]-v["removed"] == v["net"]
                    == round(5*row["n"]*(row["scores"][k]["p5"]-row["scores"]["prior"]["p5"]))
                    and row["scores"][k]["p20"] == row["scores"]["prior"]["p20"], "incorrect edit gains")
    pooled = data["hba"]
    differences(pooled["scores"], pooled["deltas"], "agent")
    for arm in pooled["scores"]:
        for name, metric in pooled["scores"][arm].items():
            equal(metric["mean"], fmean(v["scores"][arm][name] for v in pooled["runs"].values()), "mean score")
        for key, value in pooled["changes"][arm].items():
            equal(value, sum(v["changes"][arm][key] for v in pooled["runs"].values()), "edit count")
    for s in ("sdpr", "hba"):
        arms = data[s]["assignment"]["arms"]
        for k, v in arms.items():
            value = data[s]["scores"][k]["p5"]
            equal(v["matched"], value["mean"] if s == "hba" else value, "different symptom assignment")
            equal(v["matched"]-v["shuffle"], v["specific"], "different paired gain")
            for metric, effect in v.get("advantage", {}).items():
                equal(arms["agent"][metric]-v[metric], effect["delta"], "different paired contrast")
    controls = ("prior", "hidden", "total_only", "grid", "online", "no_local", "pilot", "renewal", "old_online")
    require(pooled["passed"] == {k: pooled["deltas"][k]["p5"]["ci95"][0] > 0 for k in controls}
            and pooled["discriminates"] == {k: pooled["assignment"]["arms"][k]["advantage"]["specific"]["ci95"][0] > 0
                                            for k in controls}, "incorrect success claim")
    differences(data["sdpr"]["scores"], data["sdpr"]["multi"], "agent_joint")
    for arm, record in data["sdpr"]["author"].items():
        for k, x in record["checked"].items():
            equal(x, data["sdpr"]["scores"][arm][k], "different author metric")
    verify_exchanges(folder, data)
    print("differential reading: 131 submissions, 121 matched probes, 48 prompts, 10 exchange audits")
    return data


def verify_specificity(folder, signed, data):
    match, limits, control, release = [read_json(folder / f"{k}.json") for k in
                                       ("matched", "specificity", "controls", "hba_release")]
    check_sources({"code": {"case_specificity.py": match["code"], "check_hba_release.py": release["code"],
                            "specificity_controls.py": control["code"]}})
    native = read_json(DOCS / "hba/lock.json")["dataset"]
    baseline = read_json(DOCS / "register/scores.json")
    require(release["dataset"] == digest(native) and release["runs"].keys() == native["seeds"].keys()
            and release["release"]["tensors"]["ht_layer.Z"] == [1989, 128], "HBA-Net release")
    for key, stats in release["runs"].items():
        require(stats["train"] == digest(native["seeds"][key]["train"])
                and stats["test_plan"] == signed["studies"][key]["plan"], "different HBA-Net split")
        for numerator, metric in (("occurrences", "mean"), ("below", "definition1"), ("singletons", "drop_one")):
            equal(stats[numerator]/stats["pair_types"], stats[metric], "support threshold")
    for metric, (avg, sd) in release["summary"].items():
        vals = [record[metric] for record in release["runs"].values()]
        equal(avg, fmean(vals), "average")
        equal(sd**2, sum((v-avg)**2 for v in vals)/(len(vals)-1), "variance")
    require(match["source"] == digest(signed) and control["source"] == limits["submitted"] == digest(match)
            and control["baselines"] == baseline["submitted"] and match["studies"].keys() == limits["studies"].keys()
            == control["inputs"].keys() == set(native["seeds"]) | {"sdpr"}, "changed within-group audit")
    for name, block in {**limits["studies"], "hba": limits["hba"]}.items():
        source = data["hba"]["runs"][name] if name.isdigit() else data[name]
        overall = block["all"]
        bins = [block[key] for key in ("1", "2-9", "10-99", "100+")]
        require(overall["n"] == sum(v["n"] for v in bins) == source.get("n", source.get("n_exposures")),
                "wrong symptom partitions")
        for key in ("p5", "p20"):
            equal(overall[key]["matched"], source["scores"]["agent"][key]["mean"] if name == "hba"
                  else source["scores"]["agent"][key], "wrong matched ranking")
            equal(block["1"][key]["matched"], block["1"][key]["shuffle"], "changed singleton")
            for k in ("matched", "shuffle", "id_bound", "text_bound"):
                equal(sum(v[key][k]*v["n"] for v in bins)/overall["n"], overall[key][k], "incorrect weighted mean")
            for group in block.values():
                metrics = group[key]
                equal(metrics["matched"]-metrics["shuffle"], metrics["over_shuffle"]["delta"], "assignment")
                equal(metrics["matched"]-metrics["id_bound"], metrics["over_id_bound"]["delta"], "upper bound")
                require(metrics["text_bound"]+1.e-10 >= max(metrics["matched"], metrics["id_bound"])
                        and metrics["id_bound"]+1.e-10 >= metrics["shuffle"], "impossible oracle")
    for study in ("hba", "sdpr"):
        scores = control[study]["arms"]
        for k, v in scores.items():
            ref = data if k in data[study]["scores"] else baseline
            value = ref[study]["scores"][k]["p5"]
            equal(v["matched"], value["mean"] if study == "hba" else value, "mismatched control")
            equal(v["matched"]-v["shuffle"], v["specific"], "assignment difference")
            if k != "agent":
                for label in ("matched", "shuffle", "specific"):
                    equal(scores["agent"][label]-v[label], v["advantage"][label]["delta"], "relative specificity")
        original = limits["hba"] if study == "hba" else limits["studies"]["sdpr"]
        equal(scores["agent"]["shuffle"], original["all"]["p5"]["shuffle"], "different shuffle control")
    for key in ("SDPR", "SMGCN42"):
        equal(control["sdpr"]["arms"][key]["specific"], 0., "ID-only predictions depend on raw text")


def verify_allocation(folder, signed, pooled):
    swaps, audit = [read_json(folder / f"{name}.json") for name in ("swaps", "allocation")]
    check_sources({"code": {"allocation_renewal.py": swaps["code"]}})
    require(swaps["source"] == digest(signed) and audit["submitted"] == digest(swaps)
            and swaps["studies"].keys() == audit["runs"].keys() == pooled["runs"].keys()
            and audit["n"] == pooled["n_exposures"] and audit["groups"] == pooled["n_groups"],
            "different crossover data")
    require(set(audit["results"]) == {"agent", "hidden", "restart", "grid", "online", "pilot", "ordinal",
                                      "permuted", "stale", "refresh"}, "missing crossover")
    for arm, summary in audit["results"].items():
        for name, run in audit["runs"].items():
            orig = pooled["runs"][name]
            v = run["effects"][arm]
            moves = run["moves"][arm]
            require(set(moves) == {"same", "more", "less"} and moves["same"][1] == 0
                    and moves["more"][1] >= moves["more"][0] >= 0 and -moves["less"][1] >= moves["less"][0] >= 0
                    and [sum(col) for col in zip(*moves.values(), strict=True)]
                    == [orig["n"], v["slots"], v["head5"], v["other5"]], "frequency counts")
            require(v["total"] == orig["changes"][arm]["net"] == v["head5"]+v["other5"]
                    == v["allocation"]+v["ordering"] and v["allocation"] == v["count_only"]+v["interaction"]/2
                    and v["ordering"] == v["order_only"]+v["interaction"]/2, "crossover arithmetic")
        for key, value in summary.items():
            n = sum(run["effects"][arm][key] for run in audit["runs"].values())
            require(n == value["net"], "incorrect total")
            equal(value["delta"], n/(5*audit["n"]), "crossover denominator")
        equal(summary["head5"]["delta"], pooled["sensitivity"][arm]["head"]-pooled["sensitivity"]["prior"]["head"],
              "wrong frequent-label gain")


def verify_renewal(parent):
    folder = DOCS / "renewal"
    lock, signed, audit, data = [read_json(folder / (k+".json")) for k in ("lock", "submitted", "audit", "scores")]
    check_sources(lock)
    check_sources({"code": {"bench_renewal.py": signed["code"]}})
    for i, (k, source) in enumerate((("pilot", "pilot_renewal.py"), ("margin", "margin_renewal.py"))):
        detail = read_json(folder / (k+".json"))
        require(digest(detail) == lock["pilot"][i] and detail["n"] == 4128 and len(detail["history"]) == 8,
                "changed training pilot")
        check_sources({"code": {source: detail["code"]}})
    require(digest(lock) == signed["lock"] == audit["lock"] and digest(signed) == data["submitted"]
            and lock["answers"] == digest(read_json(folder / "answers.json")) and lock["parent"] == parent["submitted"],
            "unverified renewal lock")
    require((audit["prompts"], audit["windows"], audit["n"], audit["trials"], audit["saved"])
            == (72, 192, 108180, 11899680, 9714732), "renewal audit")
    previous = read_json(DOCS / "disagreement/submitted.json")["studies"]
    require(set(signed["studies"]) == lock["studies"].keys() == {k for k in previous if not k.endswith("_valid")},
            "different renewal cases")
    for name, model in lock["studies"].items():
        grid = {k: sum(v) for k, v in model["probes"]["new"].items()}
        require(len(grid) == 49 and grid[model["grid"]] == max(grid.values()), "calibration control")
        for mode in ("shown", "hidden", "restart"):
            state = model[mode]
            require(len(state["deployed"]) == 8 and len(state["choices"]) == 3
                    and len(state["offers"]) == 3 and model["limits"] == list(map(len, state["offers"]))
                    and state["choices"] == state["matched"], "unmatched number of programs")
            require(state["offers"][0] == model["shown"]["offers"][0] or mode == "hidden", "different warm start")
        for label, trace in [("online", model["online"]), ("retain", model["shown"]["retain"])] + [
                (k, model[k]["choices"]) for k in ("shown", "restart", "hidden")]:
            active = "keep"
            for i, decision in enumerate(trace):
                if label == "restart" and i == 1:
                    active = "keep"
                trials = decision["trials"]
                require(decision["prior"] == active and trials["keep"] == [0, 0] and active in trials,
                        "wrong update comparator")
                good = {k: (sum(v), min(v)) for k, v in trials.items() if sum(v) > 0 and min(v) >= 0}
                selected = decision["selected"]
                if good:
                    require(good.get(selected) == max(good.values()), "wrong program promotion")
                else:
                    require(selected == (active if label == "retain" else "keep"), "failed retirement")
                active = selected
        info = signed["studies"][name]
        record = data["hba"]["runs"][name] if name.isdigit() else data[name]
        old = parent["hba"]["runs"][name] if name.isdigit() else parent[name]
        check_scores(record, info["rankings"])
        require(record["targets"] == old["targets"] and info["n"] == record["n"]
                and info["rankings"]["prior"] == previous[name]["rankings"]["agent"]
                and record["scores"]["prior"] == old["scores"]["agent"]
                and len(info["rankings"]) == (22 if name == "sdpr" else 19), "changed renewal inputs")
        for k, counts in record["changes"].items():
            delta = record["scores"][k]["p5"]-record["scores"]["prior"]["p5"]
            require(counts["net"] == counts["added"]-counts["removed"] == round(delta*record["n"]*5)
                    and record["scores"][k]["p20"] == record["scores"]["prior"]["p20"]
                    and 0 <= counts["changed5"] <= counts["changed"] <= record["n"]-record["repeat"],
                    "wrong renewal edits")
        if model["shown"]["choices"][-1]["selected"] == "keep":
            require(info["rankings"]["agent"] == info["rankings"]["prior"], "wrong retirement")
    for k in ("sdpr", "fresh", "grouped", "hba"):
        result = data[k]
        differences(result["scores"], result["deltas"], "agent")
        differences(result["sensitivity"], result["extra"], "agent")
        for arm, diff in result["contrasts"].items():
            differences(result["scores"], diff, arm)
        for arm, v in result["sensitivity"].items():
            score = result["scores"][arm]
            a, b = score["p5"], score["tail5"]
            if k == "hba":
                a, b = a["mean"], b["mean"]
            equal(a-b, v["head"], "wrong head statistic")
    pooled = data["hba"]
    for arm, metrics in pooled["scores"].items():
        for k, value in metrics.items():
            equal(value["mean"], fmean(q["scores"][arm][k] for q in pooled["runs"].values()), "wrong mean")
        for k, value in pooled["changes"][arm].items():
            require(sum(q["changes"][arm][k] for q in pooled["runs"].values()) == value, "wrong renewal counts")
    require(pooled["passed"] == {k: pooled["deltas"][k]["p5"]["ci95"][0] > 0
                                 for k in ("prior", "stale", "refresh", "hidden", "restart", "online", "grid", "pilot")},
            "incorrect renewal claim")
    sdpr = data["sdpr"]
    differences(sdpr["scores"], sdpr["multi"], "agent_joint")
    for arm, record in sdpr["author"].items():
        for k, x in record["checked"].items():
            equal(x, sdpr["scores"][arm][k], "inconsistent SDPR metrics")
    verify_allocation(folder, signed, pooled)
    verify_specificity(folder, signed, data)
    print("renewal: 155 rankings, 72 prompts, 192 windows, 2 generations, 100 crossover rankings")
    return data


def verify_outpatient():
    folder = DOCS / "outpatient"
    pilot, evidence, messages, book, signed, result, audit = [
        read_json(folder / (name+".json"))
        for name in ("pilot", "evidence", "answers", "lock", "submitted", "scores", "diagnosis")]
    check_sources(signed)
    require(signed["audit"] == pilot["audit"] and signed["lock"] == digest(book)
            and book["messages"] == digest(messages) and book["evidence"] == digest(evidence)
            and evidence["pilot"] == digest(pilot) and result["submitted"] == digest(signed)
            and digest(result) == audit["scores"], "independent cohort chain")
    require(book["bootstrap"] == {"cluster": "patient", "seed": 42, "samples": 10000}
            and book["shown"]["proposals"][0] == book["hidden"]["proposals"][0], "paired proposal")
    windows = evidence["windows"]
    require(len(windows) == 8 and sum(w["n"] for w in windows)+pilot["history"]["n"] == 21484,
            "partition size")
    for name, trial in book["policy"]["probes"].items():
        for cut, stat in ((0, "net"), (2, "wide")):
            hits = [w["hits"][name][cut]-w["hits"]["context"][cut] for w in windows]
            require(sum(hits) == trial[stat] and (cut or hits == trial["windows"]), "reader totals")
    for mode in ("shown", "hidden"):
        history = book[mode]
        require(len(history["trail"]) == len(history["proposals"]) == 4, "wrong round count")
        active = "context"
        for i, decision in enumerate(history["trail"], 1):
            trials = decision["trials"]
            keys = ["context", *(key for batch in history["proposals"][:i] for key in batch)]
            require(set(keys) == set(trials), "candidate eligibility")
            for key, trial in trials.items():
                counts = trial["windows"]
                expected = 2*i if key == "context" else 2*(i-int(key[1]))
                require(len(counts) == expected and sum(counts) == trial["net"], "prospective window count")
                ok = sum(counts) > 0 and trial["wide"] >= 0 and 2*sum(v >= 0 for v in counts) >= len(counts)
                estimate = (sum(counts)-.5*math.sqrt(trial["variation"]))/(len(counts)+2) if ok else 0.
                equal(estimate, trial["score"], "training criterion")
            require(decision["selected"] == max(keys, key=lambda name: trials[name]["score"]),
                    "proposal selection")
            require(history["deployed"][2*i-2:2*i] == trials[active]["windows"][-2:], "delayed use")
            active = decision["selected"]
    require(set(result["splits"]) == set(signed["splits"]) == {"test", "val"}, "paired splits")
    for name, part in result["splits"].items():
        arm = signed["splits"][name]
        n = part["n"]
        values = part["scores"]
        require([n, part["patients"]] == signed["audit"]["n"][name] and n == arm["n"]
                and set(values) == set(arm["rankings"]) | set(arm["public"]), "cohort mismatch")
        require(set(arm["public"]) == ({"B1", "B2", "B3", "B4", "R0"} if name == "test" else set()),
                "publisher sets")
        for key, scores in values.items():
            published = key in arm["public"]
            require(set(scores) == ({"15"} if published else {"5", "10", "15", "20"}), "invalid cutoffs")
            for cut, cell in scores.items():
                equal(cell["p"], cell["hits"]/(int(cut)*n), "precision")
                equal(cell["micro_f"], 2*cell["hits"]/(int(cut)*n+part["positives"]), "micro F1")
                require(all(0 <= cell[k] <= 1 for k in ("r", "p", "f", "micro_f")), "invalid metric")
            for k, metric, stat in (("5", "p", "paired_P5"), ("15", "f", "paired_F15")):
                if key == "agent" or k not in scores:
                    continue
                row = part[stat][key]
                equal(values["agent"][k][metric]-scores[k][metric], row["delta"], "paired effect")
                require(-1 <= row["ci"][0] <= row["ci"][1] <= 1 and row["wins"]+row["losses"] <= n,
                        "invalid interval or counts")
        diag = audit["splits"][name]
        require(sum(diag["targets"].values()) == part["positives"], "training-frequency totals")
        for key, row in diag["arms"].items():
            total = row["hits"]
            require(total == values[key]["5"]["hits"] == sum(v["hits"] for v in row["bands"].values())
                    and sum(v["slots"] for v in row["bands"].values()) == 5*n, "exposure")
            for names in (("overlap", "novel"), ("once", "two_three", "four_plus"), ("short", "long")):
                require(sum(row["groups"][k] for k in names) == total
                        and sum(diag["groups"][k] for k in names) == n, "partition totals")
            if key != "agent":
                require(row["added"]-row["lost"] == values["agent"]["5"]["hits"]-total,
                        "counting substitutions")
                equal(row["equal_patient_delta"], part["patient_P5"]["agent"]-part["patient_P5"][key],
                      "patient macro delta")
    return result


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
    reports["bridge"] = verify_bridge(reports["procedure"])
    reports["order"] = verify_order(reports["bridge"])
    reports["guard"] = verify_guard(reports["bridge"])
    reports["reopen"] = verify_reopen(reports["bridge"])
    reports["within"] = verify_within(reports["reopen"])
    verify_retention(reports["reopen"], reports["within"])
    reports["confirmation"] = verify_confirmation(reports["within"])
    reports["fragments"] = verify_fragments(reports["within"])
    reports["capacity"] = verify_capacity(reports["fragments"])
    reports["coverage"] = verify_coverage(reports["fragments"])
    reports["register"] = verify_register(reports["fragments"], reports["coverage"])
    reports["disagreement"] = verify_disagreement(reports["register"])
    reports["renewal"] = verify_renewal(reports["disagreement"])
    reports["conditional"] = verify_conditional(reports["renewal"])
    reports["outpatient"] = verify_outpatient()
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
    print("Extended histories / SDPR          P@5        P@20      multi P@5   multi P@20")
    for arm in ("SDPR", "DeepSeek", "RAG_plus", "LR_plus", "keep", "agent", "agent_joint", "grid_joint"):
        metrics = result["bridge"]["sdpr"]["scores"][arm]
        print(f"{arm:26}", *(f"{100*metrics[k]:10.3f}%" for k in ("p5", "p20", "sdpr_p5", "sdpr_p20")))
    print("Conditional transfer / mean row P@5")
    for arm in ("keep", "LR_plus", "agent", "grid", "partition", "hidden", "pilot"):
        print(f"{arm:26} {100*result['bridge']['hba']['scores'][arm]['p5']['mean']:10.3f}%")
    for cond in ("initial", "reverse", "shuffle", "average"):
        print(f"{cond:26}", *(f"{100*result['order']['scores'][cond+'_'+arm]['p5']:10.3f}%"
                              for arm in ("agent", "hidden")))
    print("Exceptions / three display orders / mean row P@5")
    for arm, row in result["guard"]["hba"]["means"].items():
        print(f"{arm:26} {100*row['p5']:10.3f}%")
    print("Candidate expansion / mean row P@5 and P@20")
    for arm in ("base", "agent", "closed", "pilot", "hidden", "grid"):
        data = result["reopen"]["hba"]["scores"][arm]
        print(f"{arm:26}", *(f"{100*data[k]['mean']:10.3f}%" for k in ("p5", "p20")))
    print("Within twenty / HBA mean, SDPR row and SDPR multi P@5")
    for arm in ("parent", "old_grid", "agent", "hidden", "grid", "pilot", "zero", "first"):
        v = result["within"]["hba"]["scores"][arm]["p5"]["mean"]
        sd = result["within"]["sdpr"]["scores"][arm]
        print(f"{arm:26}", *(f"{100*x:10.3f}%" for x in (v, sd["p5"], sd["sdpr_p5"])))
    print("Phrase evidence / HBA P@5, tail P@5 and SDPR row P@5")
    for arm in ("base", "parent", "old_grid", "hidden", "grid", "pilot", "first", "agent"):
        v = result["fragments"]["hba"]["scores"][arm]
        p = result["fragments"]["sdpr"]["scores"][arm]["p5"]
        print(f"{arm:26}", *(f"{100*x:10.3f}%" for x in (v["p5"]["mean"], v["tail5"]["mean"], p)))
    print("Selective edits / HBA mean P@5, P@20 and rare hits in twenty")
    for arm in ("base", "pilot", "online", "grid", "hidden", "agent"):
        summary = result["register"]["hba"]
        stats = summary["scores"][arm]
        hits = round(summary["extra"][arm]["hits20"] * summary["n_exposures"])
        print(f"{arm:26}", *(f"{100*stats[k]['mean']:10.4f}%" for k in ("p5", "p20")), f"{hits:6d}")
    print("Disagreement / current and earlier reader P@5")
    for arm in ("hold", "prior", "prior_agree", "grid", "online", "hidden", "agent"):
        print(f"{arm:26}", *(f"{100*result['disagreement'][k]['scores'][arm]['p5']['mean']:10.4f}%"
                              for k in ("hba", "transfer")))
    print("Versioned feedback / P@5 and net hits")
    for arm in ("prior", "stale", "refresh", "restart", "hidden", "grid", "online", "agent"):
        stats = result["renewal"]["hba"]
        print(f"{arm:26} {100*stats['scores'][arm]['p5']['mean']:10.4f}% {stats['changes'][arm]['net']:+6d}")
    print("Differential reading / P@5, net hits and within-ID assignment gain")
    for arm in ("prior", "hidden", "total_only", "grid", "online", "agent"):
        stats = result["conditional"]["hba"]
        hit = stats["changes"][arm]["net"]
        metrics = stats["assignment"]["arms"][arm]
        print(f"{arm:26} {100*metrics['matched']:10.4f}% {hit:+6d} {100*metrics['specific']:10.4f}")
    print("Independent outpatient cohorts / visit P@5 and paired effect vs feedback withheld")
    for split, cohort in result["outpatient"]["splits"].items():
        item = cohort["paired_P5"]["hidden"]
        print(split, *(f"{100*v:.4f}%" for v in (cohort["scores"]["agent"]["5"]["p"], item["delta"], *item["ci"])))
    print("Summary checks passed. This does not rescore raw cases.")
