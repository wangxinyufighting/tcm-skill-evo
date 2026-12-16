"""Training and development only. Pair the same starting programs with and without execution feedback."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from attribute_case_skills import precision
from eval_case_skills import draft_input, replay
from forward_case_skills import partition
from probe_case_skills import instructions, restore
from repeat_case_skills import intervals

from tcm_evo.caseskills import credit
from tcm_evo.caseskills.agent import checkpoint, magpie, request
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load
from tcm_evo.caseskills.evolve import stream_order, windows
from tcm_evo.caseskills.repair import displacements
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, directory_lock, read_json, save_json

MEASURES = "各序号命中_全体及片段数至多16及17至60及其余_行数前五命中数前二十命中数"
MODES = ("feedback", "masked")
COMMON = """你负责从古籍主治预测方书标签，不给诊疗建议。你自己已提出以下程序。需要选定下一批最可信的一个。只选输入中实际给出的序号，从0开始，已有首选并不一定最好。目标是逐行前五命中为主，前二十为辅。所有程序在同一批病例、同一份草稿上同时执行。系统可能向你提供也可能保留执行反馈。如果收到反馈，优先依据实际换位和独立病例数判断，结合长短主治收益，避免仅凭单例、自然语言自述或程序顺序判断。只看到了程序时按你认为能迁移的原则选择，不能编造观测数字。
""" + credit.ROUTE[credit.ROUTE.index("每个程序包含"):credit.ROUTE.index("提出三条有实质")]
EDIT = """同时请从中归纳一个不同的新技能，重点针对你认为最需要处理的失误或分歧。新技能要在下一批实测后才有机会当选，当前choice只能选现有程序。新程序沿用上述范围。仅输出一个JSON对象 {"skills":[{"choice":已选整数,"lesson":"改动依据","cut":整数,"brief":{"source":"层名","gain":实数,"power":实数,"smooth":实数,"linear":实数,"reciprocal":实数},"rich":同结构}]}。"""
CHOOSE = """最后一次选择。每个候选至少同时执行过一轮。请在全部可选程序中选出下一批的首选。仅输出JSON对象 {"skills":[{"choice":已选整数,"lesson":"选择的理由"}]}。"""


AMEND = """你已经选好当前程序。现在只提出两项不同的局部修改，各自独立应用于刚刚选择的同一个程序。错误是反复原样复制当前规则，或者把多个改动混在一起无法判断作用。请根据可用反馈找出最有希望改好的两点，没有反馈则依据结构判断。每项只改一个分支的一个参数，并在下一批病例与原程序同时比较。不可输出原值，不可提出完全相同的两项。新值必须在上述合法范围内。不能把两项连用，也不要重复输出原程序。side 只能是 brief 或 rich，field 只能是 source 或 gain 或 smooth 或 power 或 linear 或 reciprocal，value 是该参数的新值。只回复JSON对象 {"skills":[{"lesson":"简述触发情境及依据","side":"分支名","field":"字段名","value":新值}]}。"""


def changes(parent, reply):
    from tcm_evo.llm.client import JSONResult

    edits = []
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return edits
    for item in reply.data["skills"][:2]:
        if not isinstance(item, dict) or item.get("side") not in ("brief", "rich"):
            continue
        side, key = item["side"], item.get("field")
        if (not isinstance(key, str) or key not in parent[side] or (parent["cut"] == 0 and side == "brief")
                or parent[side][key] == item.get("value")):
            continue
        branch = {**parent[side], key: item.get("value")}
        card = {**parent, side: branch, "lesson": item.get("lesson")}
        checked = credit.routed_cards(JSONResult({"skills": [card]}))
        if checked and checked[0]["rank"] not in edits:
            edits.append(checked[0]["rank"])
    return edits


def starting(exp, path):
    packet = restore(read_json(exp / "routed/feedback/006.json")["packet"])
    client = Replay(path)
    source = read_json(exp / "repeat/slots.json")
    bank = []
    for i, block in enumerate(source):
        messages = [{"role": "system", "content": instructions()},
                    {"role": "user", "content": json.dumps(packet, ensure_ascii=False, separators=(",", ":"))}]
        proposal = client.chat_json(messages, task="credit", sample_key=f"repeat-{i}", temperature=0)
        rules = [x["rank"] for x in credit.routed_cards(proposal)]
        if len(rules) != 3 or rules[0] != block["schema_feedback"]["rank"]:
            raise ValueError("different initial proposals")
        bank.append(rules)
    return bank


def initialize(bank):
    return [{k: {"rules": list(cards), "choice": 0, "history": []} for k in MODES} for cards in bank]


def plan(book, past, incumbent, batch, drafts, slots):
    queries = list({c.key: c for c in batch}.values())
    if set(drafts) != {c.key for c in queries}:
        raise ValueError("different draft keys")
    env = credit.signals(book, past, queries, incumbent, drafts)
    sizes = dict(zip((c.key for c in queries), env["W"].ravel().astype(int).tolist(), strict=True))
    programs = {digest(rule): rule for slot in slots for arm in slot.values() for rule in arm["rules"]}
    ranks = {key: credit.rank(book, {"rank": rule}, env, queries, drafts) for key, rule in programs.items()}
    return {"cases": [(c.cid, c.key) for c in batch], "drafts": drafts, "sizes": sizes, "programs": programs,
            "ranks": ranks, "deployed": [{k: digest(v["rules"][v["choice"]]) for k, v in s.items()} for s in slots]}


def report_cases(rows, packet, rules):
    if any(c.split != "train" for c in rows):
        raise ValueError("only training feedback")
    arms = [packet["ranks"][digest(r)] for r in rules]
    credits = displacements(rows, {"arms": arms[:1], "shadows": arms[1:]})
    perf = []
    sizes = [packet["sizes"][r.key] for r in rows]
    for rank in arms:
        stats = []
        for lo, hi in ((0, np.inf), (0, 17), (17, 61), (61, np.inf)):
            subset = [c for c, count in zip(rows, sizes) if lo <= count < hi]
            if subset:
                hits = [sum(len(set(rank[c.key][:k]) & set(c.herbs)) for c in subset) for k in (5, 20)]
                stats.append([len(subset), *hits])
            else:
                stats.append([0, 0, 0])
        perf.append(stats)
    return {MEASURES: perf,
            "序号从1起相对0号的换位": credits}


def update(rows, payload, slots, client, edit, initial=None):
    result = copy.deepcopy(slots)
    for i, slot in enumerate(result):
        order = MODES if i % 2 == 0 else MODES[::-1]
        for mode in order:
            arm = slot[mode]
            rules = arm["rules"]
            packet = {"候选": list(enumerate(rules)), "原首选": arm["choice"]}
            if mode == "feedback":
                packet["本轮反馈"] = report_cases(rows, payload, rules)
                packet["过去反馈"] = arm["history"]
            first = initial if initial is not None and edit else client
            response = request(first, COMMON+(EDIT if edit else CHOOSE), packet, "choose")
            data = response.data.get("skills") if response.ok else None
            choice = data[0].get("choice") if isinstance(data, list) and data and isinstance(data[0], dict) else None
            valid = type(choice) is int and 0 <= choice < len(rules)
            if valid:
                arm["choice"] = choice
            revision = credit.routed_cards(response) if edit else []
            if initial is not None and edit:
                improve = {**packet, "已选程序序号": arm["choice"]}
                reply = request(client, COMMON+AMEND, improve, "amend")
                for alternative in changes(rules[arm["choice"]], reply):
                    if alternative not in rules:
                        rules.append(alternative)
            elif revision and revision[0]["rank"] not in rules:
                rules.append(revision[0]["rank"])
            arm["history"].append({"choice": arm["choice"], "valid": valid,
                                   "results": packet.get("本轮反馈"), "input": digest(packet)})
    return result


def run(batches, checkpoints, full, root, bank, client, *, stop=None, frozen=False, initial=None):
    if (not bank or len(batches) < 3 or any(c.split != "train" for b in batches for c in b)
            or len({r.cid for b in batches for r in b}) != sum(map(len, batches))
            or set(full) != {r.key for b in batches[-2:] for r in b}):
        raise ValueError("unique training rows and two drafted windows required")
    config = digest([COMMON, EDIT, CHOOSE, bank, full, [[(c.cid, c.key) for c in b] for b in batches]])
    if initial is not None:
        config = digest([config, AMEND])
    path = root / "state.json"
    state = read_json(path) if path.exists() else {"config": config, "slots": initialize(bank), "history": []}
    if state["config"] != config or (frozen and len(state["history"]) != 2):
        raise ValueError("changed or incomplete study")
    past = [c for b in batches[:-2] for c in b]
    iterator = iter(checkpoints)
    for n, book, skill, _ in iterator:
        if n >= len(past):
            break
    for i, batch in enumerate(batches[-2:]):
        if stop is not None and i >= stop:
            break
        if n != len(past) or book.seen != {c.cid for c in past}:
            raise ValueError("unexpected inherited checkpoint")
        file = root / "rollouts" / f"{i}.json"
        committed = i < len(state["history"])
        if committed:
            payload = read_json(file)
            if state["history"][i]["rollout"] != digest(payload):
                raise ValueError("changed rollout")
        else:
            payload = plan(book, past, skill, batch, {c.key: full[c.key] for c in batch}, state["slots"])
            save_json(file, payload)
        # The inherited replay also reads gold. Only advance its iterator after our own durable forecasts.
        gold = digest([(c.cid, c.herbs) for c in batch])
        if not committed:
            state["slots"] = update(batch, payload, state["slots"], client, i == 0, initial)
            state["history"].append({"rollout": digest(payload), "gold": gold, "n": len(batch)})
            checkpoint(path, state)
            print(i, [s["feedback"]["choice"] for s in state["slots"]], flush=True)
        elif state["history"][i]["gold"] != gold:
            raise ValueError("changed revealed labels")
        past.extend(batch)
        n, book, skill, _ = next(iterator)
        del payload
    return state, book, past, skill


def assess(valid, state, forecast):
    if any(c.split != "valid" for c in valid) or len(state["history"]) != 2:
        raise ValueError("validation only after both rounds")
    labels = ("first", "guided_by_outcomes", "masked", "after_one", "best_measured_of_three")
    values = {k: [] for k in labels}
    by_block = []
    for slot in state["slots"]:
        arm, other = slot["feedback"], slot["masked"]
        counts = [sum(h["results"][MEASURES][j][0][1] for h in arm["history"]) for j in range(3)]
        chosen = max(range(3), key=counts.__getitem__)
        choices = [(arm, 0), (arm, arm["choice"]), (other, other["choice"]),
                   (arm, arm["history"][0]["choice"]), (arm, chosen)]
        by_block.append({"selected": [i for _, i in choices], "training_hits": counts,
                         "invalid": sum(not h["valid"] for a in slot.values() for h in a["history"])})
        for name, (entry, i) in zip(labels, choices, strict=True):
            scores = precision(valid, forecast["ranks"][digest(entry["rules"][i])])
            values[name].append(scores)
    results = {k: np.stack(v) for k, v in values.items()}
    target = results["guided_by_outcomes"]
    deltas = {k: target-v for k, v in results.items() if k != "guided_by_outcomes"}
    bounds = intervals([c.group for c in valid], np.stack(list(deltas.values()), axis=-1))
    return {"split": "valid", "state": digest(state), "prediction": digest(forecast), "blocks": by_block,
            "order": list(labels), "bootstrap": 10000, "primary": "guided_by_outcomes",
            "p5": {k: float(v.mean()) for k, v in results.items()},
            "by_block": {k: v.mean(1).tolist() for k, v in results.items()},
            "differences": {k: {"delta": float(v.mean()), "ci95": limits.tolist()}
                            for (k, v), limits in zip(deltas.items(), bounds, strict=True)}}


def revisions(valid, state, forecast):
    summary = {}
    for mode in MODES:
        blocks = []
        for slot in state["slots"]:
            arm = slot[mode]
            parent = arm["history"][0]["choice"]
            scores = [precision(valid, forecast["ranks"][digest(r)]).mean() for r in arm["rules"]]
            candidates = [{"index": j, "valid_p5_change": float(scores[j]-scores[parent])}
                          for j in range(3, len(scores))]
            results = arm["history"][-1]["results"]
            if results:
                observed = results[MEASURES]
                for row in candidates:
                    n, hits, _ = observed[row["index"]][0]
                    row["next_window_p5_change"] = (hits - observed[parent][0][1])/(5*n)
            blocks.append({"parent": parent, "adopted": arm["choice"], "edits": candidates})
        summary[mode] = blocks
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=("learn", "valid"))
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--initial", type=Path, default=Path("docs/case_skills/probe_responses.json"))
    p.add_argument("--replay", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--edit-from", type=Path, help="hold first decision fixed, ask for local edits separately")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    exp = args.exp
    name = "feedback_edits" if args.edit_from else "feedback"
    out = args.out or exp / name
    initial = Replay(args.edit_from) if args.edit_from else None
    learn = args.job == "learn"
    train = load(DEFAULT_DATA, "train", exp / "inputs")
    stream = list(windows(stream_order(train, 42), 64, 2048))
    full = draft_input(exp / "forward/bare/predictions.json", partition(train)[1])
    bank = starting(exp, args.initial)
    with directory_lock(out):
        client = None
        if learn:
            client = Replay(args.replay) if args.replay else magpie(out / "cache.sqlite", 1)
        try:
            state, book, past, skill = run(stream, replay(train, exp / "practice"), full, out, bank, client,
                                           frozen=not learn, initial=initial)
        finally:
            if client:
                client.close()
        if learn:
            return
        valid = load(DEFAULT_DATA, "valid", exp / "inputs")
        drafts = draft_input(exp / "text_llm/valid/bare/predictions.json", valid)
        payload = plan(book, past, skill, valid, drafts, state["slots"])
        save_json(out / "valid.json", payload)
        result = assess(valid, state, payload)
        if initial:
            result["edits"] = revisions(valid, state, payload)
        save_json(args.report or Path("docs/case_skills") / f"{name}.json", result)
        print(result["p5"], result["differences"])


if __name__ == "__main__":
    main()
