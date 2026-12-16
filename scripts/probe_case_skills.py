"""Development only. Cross the training feedback packet and the operator-selection hints."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from compare_case_skills import compare, match
from eval_case_skills import draft_input, replay

from tcm_evo.caseskills.agent import magpie, request
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.credit import ROUTE, rank, routed_cards, signals
from tcm_evo.caseskills.evolve import stream_order
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, directory_lock, read_json, save_json


def restore(packet):
    # Feedback files were saved sorted. Verify the original wire order using an exact cache hit.
    keys = ("揭晓总例数", "背景命中次数", "本轮预测前五漏掉", "误报", "同症异方对照_命中数原文预测真值",
            "候选", "换位", "有草稿", "对照及各程序", "已通过")
    formats = ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20")
    if (set(packet) != set(keys) or packet["候选"] or packet["换位"] or packet["已通过"] is not None
            or packet["揭晓总例数"] != 12352 or len(packet["对照及各程序"]) != 1):
        raise ValueError("expected the initial proposal packet")
    obj = {key: packet[key] for key in keys}
    obj["对照及各程序"] = [{k: packet["对照及各程序"][0][k] for k in formats}]
    return obj


def instructions():
    start = ROUTE.index("错误观察")
    end = ROUTE.index("每个程序包含")
    last = ROUTE.index("提出三条")
    schema = ROUTE.index("输出严格JSON对象")
    return (ROUTE[:start] + "请从下面的操作中自主选择合适的证据、分流和参数。\n"
            + ROUTE[end:last] + "提出三条不同且可迁移的程序。" + ROUTE[schema:])


def propose(exp, client, history):
    original = Replay(history)
    packet = restore(read_json(exp / "routed/feedback/006.json")["packet"])
    cases = {}
    for hints in (True, False):
        for data in (True, False):
            label = ("guided" if hints else "schema") + ("_feedback" if data else "_empty")
            role = ROUTE if hints else instructions()
            record = packet if data else {}
            response = request(original if hints and data else client, role, record, "credit")
            cards = routed_cards(response)
            cases[label] = {"prompt": digest([role, record]), "accepted": len(cards), "cards": cards}
    first = cases["guided_feedback"]["cards"][0]["rank"]
    if first != read_json(exp / "routed/state.json")["proposed"][0]:
        raise ValueError("different historical response")
    return cases


def evaluate(exp, root, cases):
    train, valid = [load(DEFAULT_DATA, s, exp / "inputs") for s in ("train", "valid")]
    drafts = draft_input(exp / "text_llm/valid/bare/predictions.json", valid)
    for _, book, inherited, _ in replay(train, exp / "practice"):
        pass
    past = [c for g in stream_order(train, 42) for c in g]
    queries = list({c.key: c for c in valid}.values())
    env = signals(book, past, queries, inherited, drafts)
    arms, paths = {}, {}
    for label, item in cases.items():
        for i, card in enumerate(item["cards"] or [None]):
            name = label if i == 0 else f"{label}_{i+1}"
            pred = rank(book, card, env, queries, drafts) if card else {c.key: [] for c in queries}
            path = root / name
            publish(path, valid, pred, score=False, skill=card, prompt=item["prompt"])
            arms[name], paths[name] = pred, digest(pred)
    if arms["guided_feedback"] != match(exp / "routed/valid/credit/predictions.json", valid):
        raise ValueError("different historical rankings")
    audit = read_json(exp / "inputs/audit.json")["valid"]
    metrics = compare(valid, arms, audit, train, "guided_feedback", 10000)
    results = {"split": "valid", "checkpoint": 12352, "evidence": 21755, "conditions": cases,
               "policy": "First syntactically valid suggestion per prompt, zero when none. Other suggestions diagnostic.",
               "bootstrap": 10000, "rows": len(valid), "groups": metrics["n_groups"], "sha256": paths,
               "difference": {k: v["row_p5"] for k, v in metrics["differences"].items()},
               "p5": {name: v["all"]["row_p5"] for name, v in metrics["metrics"].items()}}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    p.add_argument("--history", type=Path, default=Path("docs/case_skills/credit_responses.json"))
    args = p.parse_args()
    root = args.exp / "probe"
    with directory_lock(root):
        client = Replay(args.replay) if args.replay else magpie(root / "cache.sqlite", 1)
        try:
            cases = propose(args.exp, client, args.history)
        finally:
            client.close()
        save_json(root / "rules.json", cases)
        print({k: v["accepted"] for k, v in cases.items()}, flush=True)
        output = evaluate(args.exp, root, cases)
        save_json(args.out, output)
        print(output["p5"])
