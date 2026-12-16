"""Lock the case-trained policies and forecast before unsealing either evaluation target."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import ENDPOINTS, compare, match, paired_ci
from eval_case_skills import draft_input
from learn_readings import training

from tcm_evo.caseskills import consensus, reading_stream, readings, recipes
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, metric_rows, publish
from tcm_evo.caseskills.transfer import PREFIX, plan
from tcm_evo.caseskills.unmapped import unmapped
from tcm_evo.io import atomic_text, digest, read_json, save_json

DOMAINS = ("original", "extended", "unmapped")


def data(exp, *, blind=True):
    past, future, outside, new, rule = training(exp)
    # The final books use all committed training labels. No label from the frozen queries is accessed.
    prior = read_json(exp / "routed/state.json")["history"]
    start = len(past)
    for i in range(PREFIX, len(prior)):
        part = future[start-len(past):prior[i]["step"]-len(past)]
        saved = read_json(exp / "routed/rollouts" / f"{i:03d}.json")
        if (saved["plan"] != plan(part) or prior[i]["rollout"] != digest(saved)
                or prior[i]["reveal"] != digest([(c.cid, c.herbs) for c in part])):
            raise ValueError("incomplete inherited training record")
        start = prior[i]["step"]
    if start != len(past)+len(future):
        raise ValueError("missing frozen rows")
    raw = unmapped(exp / "unmapped", past[0].vocabulary, "train")
    if digest([(c.cid, c.herbs) for c in raw]) != read_json(exp / "unmapped/raw_state.json")["reveal"]:
        raise ValueError("different raw stream")
    sets = {s: load(DEFAULT_DATA, s, exp / "inputs") for s in ("valid", "test")}
    sets["unmapped"] = unmapped(exp / "unmapped", past[0].vocabulary, "test", blind=blind)
    return past+future, outside+new, rule, sets


def paths(exp, which):
    if which == "unmapped":
        return exp / "unmapped/unmapped"
    return exp / ("text_llm" if which == "valid" else "text_holdout") / which


def fixed_plan(exp, original, outside, rule, sets, *, domains=DOMAINS):
    root = exp / "readings"
    signature = {"model": "workbuddy-ai/deepseek-v4.1-flash", "primary": "reader, row P@5",
                 "secondary": "joint for multiple references, one list for every K",
                 "test_status": "SDPR previously inspected, unmapped untouched after partition",
                 "unmapped": read_json(exp / "unmapped/audit.json"),
                 "original": digest([(c.cid, c.key, c.herbs) for c in original]),
                 "outside": digest([(c.cid, c.key, c.herbs) for c in outside]),
                 "queries": {s: digest(plan(rows)) for s, rows in sets.items()},
                 "bare": {s: digest(draft_input(paths(exp, s) / "bare/predictions.json", rows))
                          for s, rows in sets.items()},
                 "vocab": digest(original[0].vocabulary), "rule": rule, "bootstrap": 10000,
                 "programs": {}, "states": {}, "code": {}}
    for module in (recipes, readings, reading_stream, consensus):
        signature["code"][module.__name__] = hashlib.sha256(
            Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for domain in domains:
        trained = {}
        for key in ("shown", "hidden", "joint", "joint_hidden"):
            if domain == "unmapped" and key.startswith("joint"):
                continue
            source = root / (domain + ("_masked" if key.endswith("hidden") else ""))
            if key.startswith("joint"):
                source = source / "joint"
            state = read_json(source / "state.json")
            if len(state["history"]) != 6 or state["config"]["masked"] != key.endswith("hidden"):
                raise ValueError("unfinished or wrong study")
            if key.startswith("joint"):
                if state["config"]["source"] != digest(trained["shown"]):
                    raise ValueError("different parent reader")
            elif state["config"]["domain"] != domain or state["rule"] != rule:
                raise ValueError("different cohort")
            trained[key] = state
        policy = deployment(trained, domain)
        for rotation in (2, 4):
            for suffix in ("", "_masked"):
                path = root / f"rotation{rotation}" / (domain + suffix) / "state.json"
                item = read_json(path)
                cfg = item["config"]
                if (len(item["history"]) != 6 or cfg["rotation"] != rotation or cfg["masked"] != bool(suffix)
                        or item["rule"] != rule or cfg["evidence"] != trained["shown"]["config"]["evidence"]
                        or cfg["inputs"] != trained["shown"]["config"]["inputs"]):
                    raise ValueError("curriculum sensitivity check must keep evidence and cases fixed")
                key = f"rotation{rotation}{suffix}"
                trained[key] = item
                policy[key] = item["cards"].get(item["active"])
        signature["states"][domain] = {k: digest(x) for k, x in trained.items()}
        signature["programs"][domain] = policy
    return signature


def deployment(trained, domain):
    active = {k: v["cards"].get(v["active"]) for k, v in trained.items()}
    real = trained["shown"]
    cards = real["cards"]
    first = next((item["selected"] for item in real["history"] if item["selected"] != "start"), "start")
    # All displayed controls are defined before inspection of validation or evaluation scores.
    policy = {"reader": active["shown"], "masked": active["hidden"], "start": None,
              "first_proposal": cards.get("v01"), "first_adopted": cards.get(first),
              **recipes.controls(domain)}
    if "joint" in trained:
        changes = trained["joint"]
        first_change = next((h["selected"] for h in changes["history"] if h["selected"] != "reader"), "reader")
        policy.update(joint=active["joint"], joint_hidden=active["joint_hidden"],
                      joint_first=changes["cards"].get(first_change))
    return policy


def fold_names(sets, which):
    start = 0
    for name, rows in sets.items():
        if name == which:
            return slice(start, start+len(rows))
        start += len(rows)
    raise ValueError("unknown evaluation split")


def ranks(env, past, rows, rule, programs):
    raw = {k: recipes.forecast(env, s) for k, s in programs.items() if not k.startswith("joint")
           or k == "joint_static"}
    skill = programs["reader"]
    nodraft = dict(env, linear=np.zeros_like(env["linear"]), reciprocal=np.zeros_like(env["reciprocal"]),
                   invalid=np.zeros(len(rows), bool))
    nodraft["start"] = recipes.starter(nodraft, rule)
    if "joint" in programs:
        nodraft.update(readings.associations(past, rows, nodraft["start"]))
        scores = recipes.score(env, skill)
        memory = readings.associations(past, rows, scores)
        for key in ("joint", "joint_hidden", "joint_first"):
            raw[key] = consensus.order(scores, memory, programs[key], env["invalid"])
        raw["fixed_joint_on_reader"] = consensus.order(scores, memory, consensus.PROBES["conditioned"], env["invalid"])
    raw["no_draft"] = recipes.forecast(nodraft, skill)
    raw["no_group"] = recipes.forecast(env, skill, group=False)
    if skill:
        votes = {}
        for name, n in skill["read"].items():
            key = name.split("_")[0]+"_span"
            votes[key] = votes.get(key, 0)+n
        raw["span_only"] = recipes.forecast(env, dict(skill, read=votes))
    else:
        raw["span_only"] = raw["reader"]
    vocab = past[0].vocabulary
    for name, values in raw.items():
        output = {}
        for c, ids in zip(rows, values, strict=True):
            names = [vocab[i] for i in ids]
            if output.setdefault(c.key, names) != names:
                raise ValueError("same input received conflicting predictions")
        yield name, output


def save_predictions(exp, lock, files, domain, which, data_tuple):
    past, _, rule, sets = data_tuple
    rows = sets[which]
    drafts = draft_input(paths(exp, which) / "bare/predictions.json", rows)
    env = reading_stream.environment(files, past, rows, drafts, rule, domain, fold_names(sets, which))
    dest = exp / "readings" / domain / which
    manifest = {}
    for name, predicted in ranks(env, past, rows, rule, lock["programs"][domain]):
        publish(dest / name, rows, predicted, score=False, policy=digest(lock), domain=domain, arm=name)
        manifest[name] = digest(predicted)
    save_json(dest / "committed.json", manifest)
    print("frozen", domain, which, len(rows), len(manifest), flush=True)


def comparison_files(exp, domain, which):
    """Models with additional text are separate controls. No ID-only score is imputed on unmapped data."""
    prefix = paths(exp, which)
    files = {"DeepSeek": prefix / "bare", "RAG": prefix / "rag"}
    if domain != "unmapped":
        base = exp / "controls" / which
        files.update(LR=base / "text_lr", MLkNN=exp / "readings/MLkNN" / which,
                     kNN50=base / "text_knn50", sym_lift=base / "sym_lift",
                     V8=exp / "v8" / which / "agent")
        for name, folder, item in (("SDPR", "sdpr", "s2"), ("SMGCN42", "smgcn42", "smgcn"),
                                   ("SMGCN_BCE", "smgcn_bce", "smgcn_bce")):
            epoch = read_json(exp / folder / "selection.json")["epoch"]
            files[name] = exp / folder / which / (item if which == "test" else f"{item}_{epoch}")
            if read_json(files[name] / "predictions.json")["metadata"]["epoch"] != epoch:
                raise ValueError("wrong selected graph checkpoint")
    if domain != "original":
        base = exp / "unmapped" / which
        files.update(LR_plus=base / "LR", MLkNN_plus=exp / "readings/MLkNN_plus" / which,
                     kNN50_plus=base / "text_knn50")
        if domain == "extended" and which == "test":
            files["RAG_plus"] = base / "rag"
    return {k: v / "predictions.json" for k, v in files.items()}


def checked(exp, lock, domain, which, rows):
    source = exp / "readings" / domain / which
    chosen = read_json(source / "committed.json")
    arms = set(lock["programs"][domain]) | {"no_draft", "no_group", "span_only"}
    if domain != "unmapped":
        arms.add("fixed_joint_on_reader")
    if arms != set(chosen):
        raise ValueError("incomplete set of interventions")
    external = comparison_files(exp, domain, which)
    paths_by_method = {name: source / name / "predictions.json" for name in chosen}
    paths_by_method.update(external)
    forecasts = {}
    for name, path in paths_by_method.items():
        rank = match(path, rows)
        if name in chosen:
            meta = read_json(path)["metadata"]
            if (meta != {"arm": name, "policy": digest(lock), "domain": domain}
                    or digest(rank) != chosen[name]):
                raise ValueError("changed frozen predictions")
        if (name in ("RAG_plus", "RAG") and (domain == "unmapped" or name == "RAG_plus")
                and read_json(path)["metadata"]["n_train"] != lock["unmapped"]["train"]["n"] + 21755):
            raise ValueError("mismatched retrieval corpus")
        forecasts[name] = rank
    return forecasts


def differences(rows, rankings, primary, head, repeats):
    names = [k for k in rankings if k != primary]
    def values(name):
        return np.array([[r[k] for k in ENDPOINTS] for r in metric_rows(rows, rankings[name], head=head)])
    ref = values(primary)
    delta = np.hstack([ref-values(name) for name in names])
    ci = paired_ci([r.group for r in rows], delta, repeats=repeats)
    means = delta.mean(axis=0)
    return {name: {key: {"delta": float(means[i*len(ENDPOINTS)+j]),
                          "ci95": ci[i*len(ENDPOINTS)+j].tolist()} for j, key in enumerate(ENDPOINTS)}
            for i, name in enumerate(names)}


def render(obj):
    has_id = obj["domain"] != "unmapped"
    heading = "既有 SDPR 划分上的事后分析" if has_id else "未命中 PTM 症状词的留出集"
    group = "有序症状" if has_id else "规范化主治"
    lines = [f"# {heading} · {obj['domain']} · {obj['split']}", "",
             (f"{obj['n']['all']} 行，{obj['n_groups']} 个{group}组。P 为百分数，差值为百分点。"
              f"按{group}组配对重采样 {obj['bootstrap']} 次，区间为双侧 95%，未经多重比较校正。"), "",
             "ΔR5 用 reader 减去各方法的逐行 P@5。" +
             ("ΔM5 用 joint 减去各方法按 SDPR 代码计算的多参考 P@5。两种策略分别只输出一套排名。"
              if has_id else "此处没有症状 ID，只报告逐行结果。"), ""]
    columns = ["方法", "逐行 P@5", "逐行 P@20", "ΔR5 与区间"]
    if has_id:
        columns.extend(["多参考 P@5", "多参考 P@20", "ΔM5 与区间"])
    lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)])
    def diff(field, name, k):
        r = obj[field].get(name, {}).get(k)
        if r is None:
            return "—"
        lo, hi = r["ci95"]
        return f"{r['delta']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"
    for name, scores in sorted(obj["metrics"].items(), key=lambda x: (x[0] not in ("reader", "joint"), x[0])):
        vals = scores["all"]
        cells = [name, f"{vals['row_p5']*100:.2f}", f"{vals['row_p20']*100:.2f}",
                 diff("differences", name, "row_p5")]
        if has_id:
            cells.extend([f"{vals['sdpr_p5']*100:.2f}", f"{vals['sdpr_p20']*100:.2f}",
                          diff("joint_differences", name, "sdpr_p5")])
        lines.append("| "+" | ".join(cells)+" |")
    return "\n".join(lines)+"\n"


def evaluate(exp, out, lock, raw, domain, which):
    from collections import Counter

    original, outside, _, sets = raw
    blind = sets[which]
    rankings = checked(exp, lock, domain, which, blind)
    train = original if domain == "original" else outside+original
    if domain == "unmapped":
        rows = unmapped(exp / "unmapped", original[0].vocabulary, "test")
        if plan(rows) != plan(blind):
            raise ValueError("the held-out inputs changed at reveal")
        audit = {"ambiguous": [], "seen_text": []}
    else:
        rows = blind
        audit = read_json(exp / "inputs/audit.json")[which]
    obj = compare(rows, rankings, audit, train, "reader", lock["bootstrap"])
    obj.update(domain=domain, policy=digest(lock), rankings={k: digest(v) for k, v in rankings.items()},
               n_train=len(train), labels=digest([(c.cid, c.herbs) for c in rows]))
    if domain != "unmapped":
        head = [h for h, _ in Counter(h for r in train for h in r.herbs).most_common(20)]
        obj["joint_differences"] = differences(rows, rankings, "joint", head, lock["bootstrap"])
    else:
        # A shared-text cluster is not a symptom group. There is no multi-reference benchmark here.
        for subsets in obj["metrics"].values():
            for m in subsets.values():
                for key in list(m):
                    if key.startswith("sdpr_"):
                        del m[key]
        for deltas in obj["differences"].values():
            for key in ("sdpr_p5", "sdpr_p20"):
                del deltas[key]
    target = out / f"{domain}_{which}"
    save_json(target / "comparison.json", obj)
    atomic_text(target / "comparison.md", render(obj))
    print(render(obj))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["prepare", "lock", "predict", "score"])
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, default=Path("runs/exp/readings/report"))
    p.add_argument("--domain", choices=DOMAINS)
    p.add_argument("--scope", choices=["sdpr", "unmapped"], default="sdpr")
    p.add_argument("--split", choices=["valid", "test", "unmapped"])
    args = p.parse_args()
    raw = data(args.exp)
    original, outside, _, sets = raw
    if args.job in ("prepare", "predict"):
        files = readings.compile_books(args.exp / "readings/evaluation", original, outside,
                                       [c for rows in sets.values() for c in rows])
        if args.job == "prepare":
            return
    domains = DOMAINS[:2] if args.scope == "sdpr" else DOMAINS[2:]
    path = args.out / f"lock_{args.scope}.json"
    lock = fixed_plan(args.exp, *raw, domains=domains)
    if args.job == "lock" and not path.exists():
        save_json(path, lock)
    if read_json(path) != lock:
        raise ValueError("pre-registered policy no longer matches")
    if args.job == "lock":
        print("locked", digest(lock))
    if args.job == "predict":
        for domain in domains:
            for which in (["unmapped"] if domain == "unmapped" else ["valid", "test"]):
                save_predictions(args.exp, lock, files, domain, which, raw)
    if args.job == "score":
        if args.domain not in domains or not args.split or (args.domain == "unmapped") != (args.split == "unmapped"):
            p.error("specify a matching domain and split")
        evaluate(args.exp, args.out, lock, raw, args.domain, args.split)


if __name__ == "__main__":
    main()
