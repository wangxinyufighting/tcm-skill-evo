"""Prospective overlap-credit programs. The only new holdout is outside all SDPR splits."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import _bootstrap  # noqa: F401
from compare_case_skills import compare_files
from eval_case_skills import draft_input, freeze
from forward_case_skills import partition

from tcm_evo.caseskills import credit
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, directory_lock, read_json, save_json

# Fixed development probe with the same evidence operator. Never offered to the agent.
STATIC = {"rank": "P+1.2*Q*(0.13/(P+0.03))**0.32+0.09*D+0.035*R"}
INTERFACES = ("credit", "separate", "routed")


def select(exp, report):
    candidates = {}
    for key in INTERFACES:
        history = read_json(exp / key / "state.json")
        obj = read_json(report / f"{key}_valid/comparison.json")
        prediction = exp / key / "valid/credit/predictions.json"
        fingerprint = digest(history)
        if (obj["split"] != "valid" or obj["n"]["all"] != 1162
                or obj["sha256"]["credit"] != hashlib.sha256(prediction.read_bytes()).hexdigest()
                or read_json(prediction)["metadata"]["credit"] != fingerprint):
            raise ValueError("validation mismatch")
        candidates[key] = {"state": fingerprint, "row_p5": obj["metrics"]["credit"]["all"]["row_p5"],
                           "summary": digest(obj)}
    return max(candidates, key=lambda k: candidates[k]["row_p5"]), candidates


def controls(train, rows, root):
    from sdpr_controls import knn, regression

    from tcm_evo.caseskills.neighbors import TextIndex

    q = {r.key: r for r in rows}
    index = TextIndex(train)
    for name, ranks in knn(train, q, index):
        publish(root / name, rows, ranks, score=False)
    publish(root / "LR", rows, regression(train, q, index), score=False)


def sdpr(exp, root):
    import torch
    from sdpr_reference import embeddings, encode, mapping, optimize_graph, upstream

    torch.set_num_threads(2)
    model, attention, _ = upstream(DEFAULT_DATA.parents[1])
    optimize_graph(model)
    model.add_module("attention_layer", attention(model.mlp_predict_weight_size_list[0]))
    epoch = read_json(exp / "sdpr/selection.json")["epoch"]
    model.load_state_dict(torch.load(exp / "sdpr" / f"best_{epoch}.pt", weights_only=True))
    rows = load(root / "data", "test")
    keys = {r.key: r.cues for r in rows}
    users, items = embeddings(model, encode(keys.values(), mapping(root / "data/sym_mapping.txt")))
    idx = model.create_batch_rating(items, users).argsort(descending=True, stable=True)[:, :20].tolist()
    predictions = {k: [rows[0].vocabulary[i] for i in ids] for k, ids in zip(keys, idx, strict=True)}
    publish(root / "SDPR-S2", rows, predictions, score=False, epoch=epoch)


def locked(exp, state, report):
    v8 = read_json(report / "selection.json")
    source = read_json(exp / "practice/state.json")
    if digest(source) != v8["development"]["v8"]["state_sha256"]:
        raise ValueError("different reference agent")
    root = exp / "extra"
    audit = read_json(root / "inputs/audit.json")
    if (audit["signal"] != digest(read_json(root / "inputs/test.json"))
            or audit["sha256"]["test_id.txt"] == v8["sources"]["test_id.txt"]
            or digest(read_json(root / "inputs/train.json")) != v8["signal_sha256"]["train"]):
        raise ValueError("must use the separate, aligned PTM subset")
    for name, expected in audit["sha256"].items():
        if name in ("test_id.txt", "train_id.txt", "sym_mapping.txt", "herb_mapping.txt"):
            if hashlib.sha256((root / "data" / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
                raise ValueError("changed subset")
            if name != "test_id.txt" and expected != v8["sources"][name]:
                raise ValueError("mismatched reference or training vocabulary")
    return {"trial": "PTM unused signatures, known vocabulary only", "primary": "row_p5", "bootstrap": 10000,
            "agent": "credit", "fallback": "V8-no-edits if no skill passed the two-window gate",
            "selected": state["history"][-1]["selected"], "state": digest(state),
            "first": state["proposed"][0], "base": digest(source), "data": audit,
            "arms": ["credit", "V8", "V8-no-edits", "DeepSeek", "RAG", "LR", "text_knn10", "text_knn50",
                     "SDPR-S2", "raw_only", "no_draft", "first", "fixed"], "static": STATIC,
            "sdpr_epoch": read_json(exp / "sdpr/selection.json")["epoch"]}


def forecast(state, book, past, inherited, rows, drafts, rules):
    queries = list({r.key: r for r in rows}.values())
    reference = freeze(book, inherited, rows, drafts, ["agent", "no_edits"], rules=rules)
    ranks = {"V8": reference["agent"], "V8-no-edits": reference["no_edits"]}
    terms = credit.signals(book, past, queries, inherited, drafts)
    ranks["fixed"] = credit.rank(book, STATIC, terms, queries, drafts)
    selected = state["history"][-1]["selected"]
    first = {"rank": state["proposed"][0]}
    ranks["first"] = credit.rank(book, first, terms, queries, drafts)
    if selected:
        raw = dict(terms, B=terms["A"], X=terms["A"], Q=terms["A"])
        off = dict(terms, D=terms["D"]*0, R=terms["R"]*0)
        ranks["credit"] = credit.rank(book, selected, terms, queries, drafts)
        ranks["raw_only"] = credit.rank(book, selected, raw, queries, drafts)
        ranks["no_draft"] = credit.rank(book, selected, off, queries, {})
    else:
        ranks["credit"] = ranks["raw_only"] = ranks["V8-no-edits"]
        ranks["no_draft"] = freeze(book, inherited, rows, {}, ["memory"])["memory"]
    return ranks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["learn", "valid", "lock", "controls", "sdpr", "extra", "exploratory"])
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--report", type=Path, default=Path("docs/case_skills"))
    p.add_argument("--replay", type=Path)
    p.add_argument("--out", type=Path)
    interface = p.add_mutually_exclusive_group()
    interface.add_argument("--separate", action="store_true")
    interface.add_argument("--routed", action="store_true")
    args = p.parse_args()
    exp, report = args.exp, args.report
    variant = "routed" if args.routed else "separate" if args.separate else "credit"
    final = args.job in {"lock", "extra", "exploratory"}
    if final:
        if args.out or args.routed or args.separate:
            p.error("the final follow-up uses the validation selection")
        variant, candidates = select(exp, report)
    separate, routed = variant == "separate", variant == "routed"
    extra, source, out = exp / "extra", exp / "practice", args.out or exp / variant
    if args.job == "sdpr":
        return sdpr(exp, extra)
    train = load(DEFAULT_DATA, "train", exp / "inputs")
    if args.job == "controls":
        return controls(train, load(extra / "data", "test", extra / "inputs"), extra)
    study = draft_input(exp / "forward/bare/predictions.json", partition(train)[1])
    if args.job == "learn":
        client = Replay(args.replay) if args.replay else magpie(out / "cache.sqlite", 1)
        try:
            credit.run(train, source, out, client, study, separate=separate, routed=routed)
        finally:
            client.close()
        return
    state, book, past, inherited = credit.run(train, source, out, None, study, replay=True, separate=separate, routed=routed)
    settings = locked(exp, state, report)
    if final:
        settings.update(interface=variant, development=candidates,
                        selection="Highest validation row P@5 of the three follow-ups in order of introduction",
                        reuse="One exploratory application to the already inspected SDPR split, never for selection",
                        official=digest(read_json(report / "selection.json")))
        if settings["state"] != candidates[variant]["state"]:
            raise ValueError("selected state mismatch")
        lock = report / "extra_lock.json"
        if args.job == "lock" and not lock.exists():
            save_json(lock, settings)
        if read_json(lock) != settings:
            raise ValueError("changed frozen protocol")
        if args.job == "lock":
            for key in INTERFACES:
                save_json(report / f"{key}_growth.json", read_json(exp / key / "state.json"))
            return
    dev = args.job == "valid"
    original = args.job == "exploratory"
    split = "valid" if dev else "test"
    texts, data = (exp / "inputs", DEFAULT_DATA) if dev or original else (extra / "inputs", extra / "data")
    raw = (exp / "text_llm" if dev else exp / "text_holdout" if original else extra / "drafts") / split
    if original:
        lock = read_json(report / "selection.json")
        if (digest(read_json(raw / "bare/predictions.json")) != lock["test_bare_sha256"]
                or digest(read_json(texts / "test.json")) != lock["signal_sha256"]["test"]):
            raise ValueError("changed original inputs or drafts")
    rows = load(data, split, texts)
    drafts = draft_input(raw / "bare/predictions.json", rows)
    rules = read_json(exp / "v8/valid/summary.json")["rules"]
    if rules != read_json(report / "selection.json")["library"]["rules"]:
        raise ValueError("changed baseline edits")
    with directory_lock(out / args.job):
        rankings = forecast(state, book, past, inherited, rows, drafts, rules)
        arms = {}
        for name, rank in rankings.items():
            path = out / args.job / name
            publish(path, rows, rank, score=False, credit=digest(state), arm=name)
            arms[name] = path / "predictions.json"
        controls_root = exp / "controls" / split if dev or original else extra
        arms["DeepSeek"] = raw / "bare/predictions.json"
        arms["RAG"] = raw / "rag/predictions.json"
        arms["LR"] = controls_root / ("text_lr" if dev or original else "LR") / "predictions.json"
        for name in ("text_knn10", "text_knn50"):
            arms[name] = controls_root / name / "predictions.json"
        epoch = settings["sdpr_epoch"]
        sdpr_path = exp / "sdpr/valid" / f"s2_{epoch}" if dev else exp / "sdpr/test/s2" if original else extra / "SDPR-S2"
        arms["SDPR-S2"] = sdpr_path / "predictions.json"
        if read_json(arms["SDPR-S2"])["metadata"]["epoch"] != epoch or set(arms) != set(settings["arms"]):
            raise ValueError("missing or different controls")
        if (dev or original) and rankings["V8"] != read_json(exp / "v8" / split / "agent/predictions.json")["rankings"]:
            raise ValueError("validation reference differs")
        dest = report / (f"{variant}_valid" if dev else "exploratory" if original else "extra_ptm")
        compare_files(data, texts, split, arms, "credit", settings["bootstrap"], dest)
        print((dest / "comparison.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
