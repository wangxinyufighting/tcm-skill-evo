"""Internal forward check on the last two groups of training windows. Never loads the official test split."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import _bootstrap  # noqa: F401
from compare_case_skills import compare, match, report
from eval_case_skills import draft_input

from tcm_evo.caseskills import swaps
from tcm_evo.caseskills.agent import MODEL, forecast, magpie
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.contrast import run
from tcm_evo.caseskills.evolve import draft_question, stream_order, windows
from tcm_evo.caseskills.replay import Replay
from tcm_evo.caseskills.revision import apply_rules
from tcm_evo.io import atomic_text, digest, directory_lock, read_json, save_json


def partition(rows, *, cut=10, size=2048, cold=64):
    chunks = list(windows(stream_order(rows, 42), cold, size))
    if cut < 2 or cut >= len(chunks):
        raise ValueError("empty learning or evaluation block")
    past = [c for part in chunks[:cut] for c in part]
    future = [replace(c, split="forward") for part in chunks[cut:] for c in part]
    if {c.cid for c in past} & {c.cid for c in future} or {c.key for c in past} & {c.key for c in future}:
        raise ValueError("repeated input in the two periods")
    return past, future


def drafts(rows, root, workers, replay=None):
    queries = {c.key: c for c in rows}
    client = Replay(replay) if replay else magpie(root / "cache.sqlite", workers)
    answers = {}
    try:
        keys = list(queries)
        for i in range(0, len(keys), 40):
            chunk = keys[i:i+40]
            ranked = client.map(lambda k: forecast(client, draft_question(queries[k])), chunk)
            answers.update(zip(chunk, ranked))
            print(len(answers), len(keys), flush=True)
        publish(root / "bare", rows, answers, model=MODEL, k=0, score=False, input_mode="text",
                invalid=sum(not r for r in answers.values()))
        save_json(root / "usage.json", client.usage_snapshot())
    finally:
        client.close()


def control(past, future, root):
    from sdpr_controls import regression

    from tcm_evo.caseskills.neighbors import TextIndex

    queries = {c.key: c for c in future}
    scores = regression(past, queries, TextIndex(past))
    publish(root / "lr", future, scores, score=False, prefix=len(past))


def forecast_arms(book, future, bare, base, repair, alternative, rules):
    arms = {"base": {}, "V8": {}, "contrast": {}, "without_Z": {}}
    for key, row in {c.key: c for c in future}.items():
        draft = bare[key]
        if not draft:
            for arm in arms.values():
                arm[key] = []
            continue
        obs = apply_rules(book, book.evidence(row, draft), draft, rules)
        signals, d, r, cells = obs
        placebo = (dict(signals, Z=signals["Z"]*0), d, r, cells)
        candidate = {**base, "repair": alternative or repair}
        arms["base"][key] = book.execute(base, obs)
        arms["V8"][key] = book.execute({**base, "repair": repair}, obs)
        arms["contrast"][key] = book.execute(candidate, obs)
        arms["without_Z"][key] = book.execute(candidate, placebo)
    return arms


def commitment(past, future, root):
    result = {"prefix": len(past), "later": len(future),
              "cases": digest([(r.cid, r.key) for r in past+future]),
              "policy": "Use typed program if admitted, otherwise keep V8. Compare swaps separately."}
    for name in ("learn", "typed", "swaps"):
        state = read_json(root / name / "state.json")
        if len(state["history"]) != 10:
            raise ValueError(f"incomplete {name} study")
        item = {"state": digest(state)}
        if name == "swaps":
            item["active"] = [state["rules"][key] for key in swaps.active(state["rules"])]
            item["proposed"] = len(state["rules"])
        else:
            item["selected"] = state["history"][-1]["selected"]
            item["trials"] = [[s["row_p5"] for s in h["scores"]] for h in state["history"]]
        result[name] = item
    return result


def evaluate(past, future, root, source, out, typed, swap):
    name = "typed" if typed else "learn"
    state, book = run(past, source, root / name, None, replay=True, typed=typed)
    # Take only the source checkpoint at the prefix boundary. Never use the terminal library.
    i = len(state["history"])-1
    checkpoint = read_json(source / "state.json")["history"][i]
    artifact = read_json(source / "rollouts" / f"{i:03d}.json")
    if (checkpoint["step"] != len(past) or checkpoint["rollout"] != digest(artifact)
            or checkpoint["skill"] != artifact["candidates"][checkpoint["winner"]]):
        raise ValueError("incorrect reference checkpoint")
    original = checkpoint.get("practised") or checkpoint.get("repair")
    selected = state["history"][-1]["selected"]
    book.prepare(past)
    bare = draft_input(root / "bare/predictions.json", future)
    lr = match(root / "lr/predictions.json", future)
    forecasts = forecast_arms(book, future, bare, checkpoint["skill"], original, selected, artifact["terminology"])
    if swap:
        swap_state, head = swaps.run(past, source, root / "swaps", None, replay=True)
        opportunities = swaps.plan(future, forecasts["V8"], head, swap_state["rules"])
        save_json(root / "swaps/forward.json", opportunities)
        forecasts["swap"] = opportunities["deployed"]
    for name, predictions in forecasts.items():
        publish(root / ("bounded" if typed else "plain") / name, future, predictions, score=False,
                prefix=len(past), study=digest(state))
    rankings = {**forecasts, "DeepSeek": bare, "LR": lr}
    # All inputs are novel by construction. There is no PTM ambiguity filter in this internal comparison.
    summary = compare(future, rankings, {"seen_text": [], "ambiguous": []}, past, "contrast", 10000)
    for key in ("unambiguous", "clean_novel"):
        summary["n"].pop(key)
        for metrics in summary["metrics"].values():
            metrics.pop(key, None)
    summary.update(prefix=len(past), checkpoint=i, selected=selected, reference=original, state=digest(state))
    if swap:
        secondary = compare(future, {"swap": forecasts["swap"], "V8": forecasts["V8"]},
                            {"seen_text": [], "ambiguous": []}, past, "swap", 10000)
        summary["swap_vs_v8"] = secondary["differences"]["V8"]
        summary["swap"] = {"proposed": len(swap_state["rules"]), "active": len(opportunities["active"]),
                           "changed": sum(forecasts["swap"][c.key] != forecasts["V8"][c.key] for c in future),
                           "state": digest(swap_state)}
    stem = "bounded" if typed else "forward"
    save_json(out / f"{stem}.json", summary)
    atomic_text(out / f"{stem}.md", report(summary))
    print(report(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["drafts", "lr", "learn", "swaps", "freeze", "evaluate"])
    p.add_argument("--source", type=Path, default=Path("runs/exp/practice"))
    p.add_argument("--report", type=Path)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--typed", action="store_true")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay", type=Path, help="only for the complete, frozen training drafts")
    args = p.parse_args()
    if args.replay and args.job != "drafts":
        p.error("--replay is for drafts only")
    past, future = partition(load(args.data, "train", args.texts))
    print("past", len(past), "future", len(future), "unique", len({c.key for c in future}), flush=True)
    if args.job in {"freeze", "evaluate"}:
        path = (args.report or args.out) / "forward_lock.json"
        frozen = commitment(past, future, args.out)
        if args.job == "freeze" and not path.exists():
            save_json(path, frozen)
        if read_json(path) != frozen:
            raise ValueError("changed forward study")
        if args.job == "freeze":
            return
    if args.job == "swaps":
        client = magpie(args.out / "swaps/cache.sqlite", 1)
        try:
            swaps.run(past, args.source, args.out / "swaps", client)
        finally:
            client.close()
        return
    if args.job == "learn":
        name = "typed" if args.typed else "learn"
        client = magpie(args.out / name / "cache.sqlite", 1)
        try:
            run(past, args.source, args.out / name, client, typed=args.typed)
        finally:
            client.close()
        return
    with directory_lock(args.out / args.job):
        if args.job == "drafts":
            drafts(future, args.out, args.workers, args.replay)
        elif args.job == "lr":
            control(past, future, args.out)
        else:
            evaluate(past, future, args.out, args.source, args.report or args.out, args.typed, args.swap)


if __name__ == "__main__":
    main()
