"""Offline Gancao check. Cross card-building policy with numeric router on the S3.1 slice."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import _bootstrap  # noqa: F401
import replay_s3_1_routes as replay
import run_scaling_s3_1_llm as base

# isort: split
import numpy as np

from rskill.methods.archskill_v3 import (
    ArchSkillV3Stream,
    IncrementalPrefixNodeCache,
    PolicyV2,
    V3Config,
    list15,
    route_and_predict_v3,
)
from rskill.s2 import engine
from rskill.s2.archskill_v2 import TIER2_PARETO_POLICY
from rskill.s3.archskill_v3_llm import STEPS, PrefixRunner, digest, read, seal

OUT = replay.OUT / "policy_check"
FLOW = "Gancao"
TIER = "tier2"
ARMS = ("compact_base", "compact_adapted", "default_base", "default_adapted")


def register(cfg):
    spec = {
        "analysis": "Post-hoc S3.1 numeric routing control, validation only",
        "parent": replay.SOURCE,
        "flow": FLOW,
        "steps": list(STEPS[TIER]),
        "compact": asdict(TIER2_PARETO_POLICY),
        "default": asdict(PolicyV2()),
        "base": asdict(V3Config()),
        "adapted": asdict(cfg),
        "arms": list(ARMS),
        "endpoint": "Two-card top-30 frequency vote, top 15, no LLM",
        "contrasts": [
            ["compact_adapted", "compact_base"],
            ["default_adapted", "default_base"],
            ["default_base", "compact_base"],
            ["default_adapted", "compact_adapted"],
        ],
        "stats": "paired 5000 bootstrap resamples, seed 42, Holm over 4 x 3 endpoints",
        "frozen_test": False,
    }
    path = OUT / "protocol.json"
    if not path.exists():
        engine.atomic_write_json(path, spec)
    if read(path) != spec:
        raise ValueError("Mismatched analysis plan")
    return spec


def new_runner(cfg, policy):
    runner = PrefixRunner(TIER, FLOW, cfg, None, OUT)
    runner.stream = ArchSkillV3Stream(n0=STEPS[TIER][0], policy=policy, v3_cfg=cfg)
    runner.state = runner.stream.state
    runner.nodes = IncrementalPrefixNodeCache(runner.state)
    return runner


def train_compact(runner, tr, decode, targets, out: Path):
    """Replay fresh from the prefix. Resumes require identical saved plans."""
    if any(r["split"] != "train" or "herbs" in r for r in tr):
        raise ValueError("Train-only blinded rows required")
    if len({r["case_id"] for r in tr}) != len(tr) or len(tr) != targets[-1]:
        raise ValueError("Duplicate training identity or incomplete prefix")
    start = time.monotonic()
    cur = targets[0]
    runner.observe(decode(tr[:cur]))
    receipts = []
    for target in targets:
        while cur < target:
            end = min(target, cur + runner.cfg.replay_block)
            batch = tr[cur:end]
            node, bundle = runner.context([r["text"] for r in batch])
            prepared = runner.stream.prepare_unseen_block(batch, node=node, bundle=bundle)
            plans = runner.plan_block(batch, cur, prepared)
            ids = [r["case_id"] for r in batch]
            receipt = seal(out / "pre_reveal" / f"{cur}_{end}.jsonl", plans, ids)
            receipt.update(t0=cur, t1=end, core=digest(sorted(prepared["core_node_codes"])))
            receipts.append(receipt)
            labeled = decode(batch)
            if [r["case_id"] for r in labeled] != ids or any(r["split"] != "train" for r in labeled):
                raise ValueError("Misaligned training labels")
            runner.stream._replay_unseen_block(labeled, prepared=prepared)
            runner.observe(labeled)
            cur = end
            del prepared, node, bundle
            if len(receipts) % 10 == 0 or cur == target:
                progress = {
                    "train_n": cur,
                    "blocks": len(receipts),
                    "seconds": round(time.monotonic() - start, 2),
                }
                engine.atomic_write_json(out / "progress.json", progress)
                print(progress, flush=True)
        runner.state.flush_pool()
        runner.sync()
    engine.atomic_write_json(out / "barriers.json", receipts)


def check_validation(tr, va):
    if any(r["split"] != "val" or {"herbs", "syndrome", "treatment"} & r.keys() for r in va):
        raise ValueError("Blinded validation inputs only")
    if len({r["case_id"] for r in va}) != len(va) or {r["case_id"] for r in va} & {r["case_id"] for r in tr}:
        raise ValueError("Duplicate or training case in validation")


def materialize(va, node, bundle, routes, key):
    """Recreate the exact float32 top-30 weighted votes used in S3.0b."""
    votes = np.zeros((len(va), bundle["top30"].shape[1]), dtype=np.float32)
    for i, row in enumerate(routes):
        a, b = row[key + "indices"]
        x, y = row[key + "weights"]
        votes[i] = x * bundle["top30"][a]
        votes[i] += y * bundle["top30"][b]
    return [
        {
            "case_id": r["case_id"],
            "ok": True,
            "uids": route[key + "uids"],
            "weights": route[key + "weights"],
            "herbs": [node.vocab[j] for j in codes],
        }
        for r, route, codes in zip(va, routes, list15(votes), strict=True)
    ]


def predict(profile, data, cfg):
    tr, va = data.splits[FLOW]
    check_validation(tr, va)
    targets = STEPS[TIER]
    runner = new_runner(cfg, TIER2_PARETO_POLICY if profile == "compact" else PolicyV2())
    if profile == "compact":
        train_compact(runner, tr, data.train_labels, targets, OUT)
    else:
        # Numerical G1 routes come from the full offline replay, which validates
        # every historical barrier. Only rebuild the training counts for voting.
        manifest = read(replay.OUT / "routes" / f"{FLOW}.json")
        if (
            manifest["inputs"]["protocol"] != replay.SOURCE
            or manifest["route_digest"] != digest(manifest["routes"])
            or manifest["n"] != len(tr)
            or manifest["verified_readers"] != len(va)
        ):
            raise ValueError("Unverified default replay")
        cur = 0
        for target in targets:
            runner.observe(data.train_labels(tr[cur:target]))
            runner.state.flush_pool()
            runner.sync()
            cur = target
    cards = runner.state.cards
    if len(cards) != {"compact": 173, "default": 451}[profile]:
        raise ValueError(f"Unexpected {profile} card count: {len(cards)}")
    node, bundle = runner.context([r["text"] for r in va])
    raw = route_and_predict_v3(node, cards, runner.stream.ledger, V3Config(), bundle=bundle)
    if profile == "compact":
        adapted = route_and_predict_v3(
            node,
            cards,
            runner.stream.ledger,
            cfg,
            bundle=bundle,
            residual_adapter=runner.stream.residual_adapter,
        )
        routes = [
            {
                "cid_hash": digest(r["case_id"]),
                "uids": [cards[j].uid for j in adapted["indices"][i]],
                "weights": adapted["weights"][i],
                "unadapted_uids": [cards[j].uid for j in raw["indices"][i]],
                "unadapted_weights": raw["weights"][i],
            }
            for i, r in enumerate(va)
        ]
    else:
        routes = manifest["routes"]
    by_uid = {card.uid: i for i, card in enumerate(cards)}
    for i, (row, route) in enumerate(zip(va, routes, strict=True)):
        if route["cid_hash"] != digest(row["case_id"]):
            raise ValueError("Route order changed")
        for k in ("", "unadapted_"):
            route[k + "indices"] = [by_uid[x] for x in route[k + "uids"]]
        if route["unadapted_indices"] != raw["indices"][i] or route["unadapted_weights"] != raw["weights"][i]:
            raise ValueError("Baseline numeric replay mismatch")
    receipts = {}
    for suffix, key in (("base", "unadapted_"), ("adapted", "")):
        name = f"{profile}_{suffix}"
        rows = materialize(va, node, bundle, routes, key)
        if profile == "compact" or suffix == "base":
            direct = raw if suffix == "base" else adapted
            if [r["herbs"] for r in rows] != [[node.vocab[j] for j in codes] for codes in direct["pred"]]:
                raise ValueError("Numeric vote mismatch")
        receipts[name] = seal(OUT / f"{name}.jsonl", rows, [r["case_id"] for r in va])
    audit = {
        "cards": len(cards),
        "n_train": len(tr),
        "receipts": receipts,
        "policy": asdict(runner.state.p),
        "subprototypes": len(bundle["owner"]),
    }
    if profile == "compact":
        ref = base.basefile(TIER, FLOW)
        if engine.sha256_file(ref) != read(base.OUT / "protocol.json")["baseline"][FLOW]:
            raise ValueError("Changed S2 source")
        saved = {r["case_id"]: r for r in engine.read_jsonl(ref)}
        if set(saved) != {r["case_id"] for r in va}:
            raise ValueError("Incomplete S2 reference")
        matched = 0
        for v, route in zip(va, routes, strict=True):
            prev = saved[v["case_id"]]
            uids = [int(card_id.removeprefix("U")) for card_id in prev["route_card_ids"]]
            matched += int(route["unadapted_uids"] == uids)
        audit.update(s2_top2_matches=matched, s2_total=len(va), oos_sums=runner.stream.prequential_sums)
    engine.atomic_write_json(OUT / f"{profile}_audit.json", audit)
    print(profile, audit, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("compact", "default"))
    args = parser.parse_args()
    data, cfg, _ = replay.verified_inputs()
    register(cfg)
    predict(args.profile, data, cfg)


if __name__ == "__main__":
    main()
