"""Recover exact S3.1 reader inputs offline, checking every prefix before label reveal."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import run_scaling_s3_1_llm as base

from rskill.llm import ENDPOINT_MAGPIE_WORKBUDDY
from rskill.methods.archskill_v3 import V3Config, route_and_predict_v3
from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import (
    STEPS,
    WORK_MODEL,
    PrefixRunner,
    digest,
    load_lock,
    read,
)

ORIGINAL = base.OUT
OUT = ORIGINAL.parent / "s3_1_revision_ablation"
FLOWS = {f: tier for tier, flows in base.TIERS.items() for f in flows}
SOURCE = "3ebc45e2b7f5d92ed7ded1fd752d52783be412957cf08e6fe7cc20cabf899681"


class Capture:
    """Return the same arguments PrefixRunner.reader would submit, without a client."""

    @staticmethod
    def submit(stage, identity, messages, check, tokens):
        return stage, identity, messages, check, tokens


def reader_args(flow, n, row, selected, weights):
    if row.get("split") != "val" or {"herbs", "syndrome", "treatment"} & row.keys():
        raise ValueError("Expected blinded validation inputs")
    reader = PrefixRunner(FLOWS[flow], flow, V3Config(), Capture(), OUT)
    return reader.reader(row, selected, weights, f"{FLOWS[flow]}_reader", n)


def original_request(args):
    stage, identity, messages, _, tokens = args
    return digest(
        [SOURCE, stage, identity, ENDPOINT_MAGPIE_WORKBUDDY, WORK_MODEL, "none", 0, tokens, messages, ""]
    )


def verified_inputs():
    protocol = read(ORIGINAL / "protocol.json")
    cfg, expected, locked = load_lock(base.LOCK)
    data = base.IsolatedInputs()
    if (
        digest(protocol) != SOURCE
        or digest(protocol["lock"]) != digest(locked)
        or protocol["sources"] != data.sources
        or protocol["work"] != WORK_MODEL
    ):
        raise ValueError("S3.1 source, model or training lock changed")
    for flow, split in data.splits.items():
        ids = [[x["case_id"] for x in rows] for rows in split]
        if (
            [digest(items) for items in ids] != protocol["slice"][flow]
            or set(ids[0]) & set(ids[1])
            or any(len(set(v)) != len(v) for v in ids)
        ):
            raise ValueError("Invalid train/validation identities")
    for tier, flows in base.TIERS.items():
        ids = [x["case_id"] for f in flows for x in data.splits[f][1]]
        sealed = base.verify_seal(tier, ids)
        if sealed != [p for f in flows for p in engine.read_jsonl(ORIGINAL / tier / f / "predictions.jsonl")]:
            raise ValueError("Per-flow rows disagree with the original tier seal")
    return data, cfg, expected


def verify_block(folder: Path, rec, plans, t0, end, core):
    """Never read this batch's training labels until predictions match the saved ones."""
    if (rec["t0"], rec["t1"], rec["count"], rec["core"]) != (t0, end, end - t0, digest(sorted(core))):
        raise ValueError(f"Bad prefix at {t0}")
    path = folder / "pre_reveal" / f"{t0}_{end}.jsonl"
    old = engine.read_jsonl(path)
    if (
        engine.sha256_file(path) != rec["sha256"]
        or len(old) != end - t0
        or digest([r["case_id"] for r in plans]) != rec["ids_sha256"]
    ):
        raise ValueError(f"Bad training seal at {t0}")
    # Only LLM assessment metadata is absent in this offline replay.
    for original, now in zip(old, plans, strict=True):
        if now != {**original, "pairs": []}:
            raise ValueError(f"Route, weights or a four-state prediction changed at {t0}")


def replay(data, cfg, expected, flow):
    tier = FLOWS[flow]
    start = time.monotonic()
    folder = ORIGINAL / tier / flow
    train, val = data.splits[flow]
    path = OUT / "routes" / f"{flow}.json"
    old = read(folder / "summary.json")
    audit = base.audit_flow(tier, flow, old, cfg)
    barriers = read(folder / "barriers.json")
    inputs = {
        name: engine.sha256_file(folder / name)
        for name in ("barriers.json", "summary.json", "deployed.json", "revisions.json", "predictions.jsonl")
    }
    inputs["protocol"] = SOURCE
    if path.exists():
        saved = read(path)
        if inputs != saved["inputs"] or digest(saved["routes"]) != saved["route_digest"]:
            raise ValueError(f"{flow} replay belongs to another source")
        print(flow, "using verified route manifest", flush=True)
        return

    # LLM gates only edit Markdown. The locked router learns from the same numeric
    # four-state forecasts. Verify that premise at every block and on all readers.
    runner = PrefixRunner(tier, flow, cfg, None, OUT)
    cur = STEPS[tier][0]
    runner.observe(data.train_labels(train[:cur]))
    block = 0
    for nominal in STEPS[tier]:
        target = min(nominal, len(train))
        while cur < target:
            end = min(target, cur + cfg.replay_block)
            batch = train[cur:end]
            node, bundle = runner.context([x["text"] for x in batch])
            prepared = runner.stream.prepare_unseen_block(batch, node=node, bundle=bundle)
            plans = runner.plan_block(batch, cur, prepared)
            verify_block(folder, barriers[block], plans, cur, end, prepared["core_node_codes"])
            revealed = data.train_labels(batch)
            runner.stream._replay_unseen_block(revealed, prepared=prepared)
            runner.observe(revealed)
            block += 1
            cur = end
            del prepared, bundle, node
            if block % 10 == 0 or cur == target:
                progress = {
                    "flow": flow,
                    "blocks": block,
                    "train_n": cur,
                    "final_n": len(train),
                    "seconds": round(time.monotonic() - start, 2),
                }
                engine.atomic_write_json(path.with_suffix(".progress.json"), progress)
                print(progress, flush=True)
        runner.state.flush_pool()
        runner.sync()
    sums = runner.stream.prequential_sums
    metrics = {
        "n_oos": int(sums["n"]),
        **{k: sums[j] / sums["n"] * 100 for k, j in (("nc_f1@15", "nc_f1"), ("f1@15", "f1"), ("p@5", "p5"))},
    }
    if metrics != expected[flow] or metrics != old["oos"] or block != len(barriers):
        raise ValueError(f"{flow} differs from locked training replay")
    deployed = read(folder / "deployed.json")
    if [c["uid"] for c in deployed] != [c.uid for c in runner.state.cards]:
        raise ValueError("Active card order changed")
    node, bundle = runner.context([x["text"] for x in val])
    route = route_and_predict_v3(
        node,
        runner.state.cards,
        runner.stream.ledger,
        cfg,
        bundle=bundle,
        residual_adapter=runner.stream.residual_adapter,
    )
    # Record the no-adaptation router on the same numeric card state for offline diagnostics.
    raw = route_and_predict_v3(node, runner.state.cards, runner.stream.ledger, V3Config(), bundle=bundle)
    logged = {
        r["request"]
        for r in engine.read_jsonl(ORIGINAL / "requests.jsonl")
        if r["stage"] == f"{tier}_reader" and r["ok"] and r["model"] == WORK_MODEL
    }
    predictions = engine.read_jsonl(folder / "predictions.jsonl")
    routes = []
    for j, (row, pred) in enumerate(zip(val, predictions, strict=True)):
        cards = [deployed[i] for i in route["indices"][j]]
        weights = route["weights"][j]
        args = reader_args(flow, len(train), row, cards, weights)
        request = original_request(args)
        if (
            row["case_id"] != pred["case_id"]
            or request not in logged
            or [digest(c) for c in cards] != pred["card_hashes"]
            or [c["uid"] for c in cards] != pred["card_uids"]
        ):
            raise ValueError(f"{flow}: original reader input mismatch at {j}")
        routes.append(
            {
                "cid_hash": digest(row["case_id"]),
                "uids": pred["card_uids"],
                "weights": weights,
                "original_request": request,
                "unadapted_uids": [deployed[i]["uid"] for i in raw["indices"][j]],
                "unadapted_weights": raw["weights"][j],
            }
        )
    result = {
        "flow": flow,
        "inputs": inputs,
        "n": len(train),
        "blocks": block,
        "locked_oos": metrics,
        "verified_readers": len(routes),
        "edited": audit["edited_validation_cases"],
        "routes": routes,
        "route_digest": digest(routes),
        "seconds": round(time.monotonic() - start, 2),
    }
    engine.atomic_write_json(path, result)
    print(flow, "verified", block, "blocks and", len(routes), "readers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flows", nargs="+", choices=list(FLOWS), default=list(FLOWS))
    args = parser.parse_args()
    data, cfg, expected = verified_inputs()
    for flow in args.flows:
        replay(data, cfg, expected, flow)


if __name__ == "__main__":
    main()
