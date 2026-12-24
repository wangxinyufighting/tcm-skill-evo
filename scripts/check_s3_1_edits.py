"""Blinded S3.1 revision check. Default operation only verifies and seals the plan."""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from contextlib import contextmanager

import _bootstrap  # noqa: F401
import analyze_s3_1_controls as controls
import replay_s3_1_routes as replay
import run_scaling_s3_1_llm as base

# isort: split
import numpy as np

from rskill.llm import BudgetExceededError
from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import (
    WORK_MODEL,
    RequestPool,
    digest,
    read,
    score,
    seal,
)

OUT = replay.OUT / "edit_check"
EXPECTED = {"tier1": 13, "tier2": 11}


def rollback(selected, revisions):
    """Revert only the deployed version of an accepted, still active card."""
    if len(selected) != 2 or selected[0]["uid"] == selected[1]["uid"]:
        raise ValueError("Expected two ordered and distinct cards")
    restored = []
    for card in selected:
        rev = revisions.get(card["uid"])
        if not card["edit"]:
            if rev and rev["status"] == "accepted":
                raise ValueError("Accepted card missing from deployment")
            restored.append(card)
            continue
        if (
            not rev
            or not rev["active"]
            or rev["status"] != "accepted"
            or digest(card) != rev["deployed_sha256"]
            or card != rev["challenger"]
        ):
            raise ValueError("Unverified revision")
        old = rev["champion"]
        if old["uid"] != card["uid"] or old["version"] != card["version"] or old["edit"] != 0:
            raise ValueError("Base card identity changed")
        restored.append(old)
    return restored


def check_material(before, after):
    if before[0] != after[0] or before[1][:3] != after[1][:3] or before[4] != after[4]:
        raise ValueError("Reader identity changed")
    left, right = before[2], after[2]
    if left[0] != right[0]:
        raise ValueError("System prompt changed")
    p, q = [messages[1]["content"].split("\n材料：", 1) for messages in (left, right)]
    a, b = json.loads(p[1]), json.loads(q[1])
    if (
        p[0] != q[0]
        or a.pop("selected_cards_markdown") == b.pop("selected_cards_markdown")
        or a != b
        or set(a) != {"patient_text", "weights"}
    ):
        raise ValueError("Only the card text may change")


def prepare(data, cfg):
    jobs, receipt = {}, {}
    journal = {
        x["request"]: x
        for x in engine.read_jsonl(base.OUT / "requests.jsonl")
        if x["stage"] in {"tier1_reader", "tier2_reader"} and x["ok"]
    }
    for flow, tier in replay.FLOWS.items():
        folder = base.OUT / tier / flow
        routes = read(replay.OUT / "routes" / f"{flow}.json")
        if (
            routes["inputs"]["protocol"] != replay.SOURCE
            or digest(routes["routes"]) != routes["route_digest"]
        ):
            raise ValueError("Unverified route manifest")
        records = engine.read_jsonl(folder / "predictions.jsonl")
        deployed = {c["uid"]: c for c in read(folder / "deployed.json")}
        revisions = {r["uid"]: r for r in read(folder / "revisions.json")}
        stats = read(folder / "summary.json")
        audit = base.audit_flow(tier, flow, stats, cfg)
        tr, va = data.splits[flow]
        affected = []
        for row, route, pred in zip(va, routes["routes"], records, strict=True):
            key = (tier, digest(row["case_id"]))
            selected = [deployed[uid] for uid in route["uids"]]
            if (
                key[1] != route["cid_hash"]
                or row["case_id"] != pred["case_id"]
                or [digest(c) for c in selected] != pred["card_hashes"]
            ):
                raise ValueError("Invalid route or selection")
            original = replay.reader_args(flow, len(tr), row, selected, route["weights"])
            req = replay.original_request(original)
            if req != route["original_request"] or req not in journal:
                raise ValueError("Original request could not be reproduced")
            control = rollback(selected, revisions)
            if selected == control:
                continue
            replacement = replay.reader_args(flow, len(tr), row, control, route["weights"])
            check_material(original, replacement)
            affected.append(
                {
                    "cid_hash": key[1],
                    "original": req,
                    "original_attempt": journal[req]["attempt"],
                    "rollback": replay.original_request(replacement),
                    "positions": [i for i, card in enumerate(selected) if card["edit"]],
                }
            )
            jobs[key] = {"rollback": replacement, "repeat": original}
        if {r["cid_hash"] for r in affected} != set(audit["case_hashes"]):
            raise ValueError("Incomplete exposure coverage")
        receipt[flow] = {
            "route_digest": routes["route_digest"],
            "verified": len(records),
            "changes": affected,
        }
    if any(sum(t == tier for t, _ in jobs) != n for tier, n in EXPECTED.items()):
        raise ValueError("Unexpected replay volume")
    plan = {
        "source": replay.SOURCE,
        "model": WORK_MODEL,
        "temperature": 0,
        "limit": 48,
        "paired": "Same WorkBuddy endpoint, no retries. Compare each repeat with its sealed response.",
        "analysis": "Validation only. Paired edit minus original card. No reselection or new induction.",
        "unchanged": 776,
        "affected": EXPECTED,
        "flows": receipt,
        "order": "shuffle matched pairs with seed 42, alternate which variant is submitted first",
        "statistics": "5000 paired resamples, seed 42, Holm by tier for three outcomes",
    }
    path = OUT / "plan.json"
    if not path.exists():
        engine.atomic_write_json(path, plan)
    if read(path) != plan:
        raise ValueError("Cannot reuse a different control plan")
    return jobs, digest(plan)


@contextmanager
def exclusive(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def budgeted(transport, path, cap, permitted=None):
    """Reserve each HTTP attempt before dispatch, including across crash/restart."""
    lock = threading.Lock()

    def send(payload, api_key):
        with lock:
            snapshot = read(path) if path.is_file() else {"attempts": 0, "cap": cap}
            count = snapshot["attempts"]
            if permitted is not None:
                key = digest(payload["messages"])
                starts = snapshot.setdefault("starts", {})
                if (
                    key not in permitted
                    or key in starts
                    or snapshot["cap"] != cap
                    or payload["model"] != WORK_MODEL
                    or payload["temperature"] != 0
                    or payload["max_tokens"] != 1024
                    or payload["reasoning_effort"] != "none"
                ):
                    raise BudgetExceededError("Unplanned or previously attempted request")
                starts[key] = time.time()
            if count >= cap:
                raise BudgetExceededError("Edit-check HTTP limit reached. No partial scoring.")
            snapshot["attempts"] += 1
            engine.atomic_write_json(path, snapshot)
        return transport(payload, api_key)

    return send


class PairedPool(RequestPool):
    """One initial reader call per version, with no replacement or repair requests."""

    def _run(self, stage, request, messages, check, tokens, retry_prompt):
        key = digest(messages)
        response = self.client.chat_json(
            messages,
            task=stage,
            sample_id=digest([request, messages, tokens[0], 0]),
            temperature=0,
            max_tokens=tokens[0],
            extra_body={"reasoning_effort": "none"},
        )
        valid = (
            response.ok
            and isinstance(response.data, dict)
            and response.finish_reason not in ("content_filter", "length")
        )
        output = check(response.data) if valid else None
        with self.guard:
            event = {
                "stage": stage,
                "key": key,
                "finished": time.time(),
                "cached": response.cached,
                "valid": bool(output),
                "model": response.model,
                "retries": response.retries,
                "tokens": int(response.usage.get("total_tokens", 0) or 0),
            }
            with self.journal.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            self.stats[stage]["cached" if response.cached else "live"] += 1
            self.stats[stage]["ok" if output else "invalid"] += 1
        if not output:
            raise ValueError("Invalid response. No partial scores or extra calls.")
        return output


def submit(jobs, fingerprint, variants, out):
    cap = sum(EXPECTED.values()) * len(variants)
    permitted = {digest(job[v][2]) for job in jobs.values() for v in variants}
    if len(permitted) != cap or cap > 48:
        raise ValueError("Unmatched or duplicate reader variants")
    workers = min(cap, 32)
    client, traffic = engine.make_workbuddy_client(out / "reader.sqlite", workers=workers, max_live_calls=cap)
    if (
        client.model != WORK_MODEL
        or client.base_url != engine.MAGPIE_DEFAULT_BASE_URL
        or client.extra_body != {"reasoning_effort": "none"}
    ):
        client.close()
        raise ValueError("Endpoint configuration differs from original")
    client.max_retries = 0
    client._transport = budgeted(client._transport, out / "attempts.json", cap, permitted)
    pool = PairedPool(client, traffic, workers, fingerprint, out / "requests.jsonl")
    pending = {}
    try:
        order = sorted(jobs)
        random.Random(42).shuffle(order)
        for index, key in enumerate(order):
            for arm in variants if index % 2 else variants[::-1]:
                stage, identity, messages, check, tokens = jobs[key][arm]
                pending[key, arm] = pool.submit(f"{stage}_{arm}", identity, messages, check, tokens)
        return {k: future.result() for k, future in pending.items()}
    finally:
        pool.close()
        engine.atomic_write_json(out / "usage.json", pool.snapshot())


def seal_variants(data, jobs, answers, variants, out):
    sealed = {}
    for tier, flows in base.TIERS.items():
        ids = [r["case_id"] for f in flows for r in data.splits[f][1]]
        old = base.verify_seal(tier, ids)
        for arm in variants:
            rows = []
            for row in old:
                key = (tier, digest(row["case_id"]))
                hit = key in jobs
                result = answers[key, arm] if hit else row
                if result["ok"] is not True or not result["herbs"]:
                    raise ValueError("Invalid control response")
                fields = {k: result[k] for k in ("herbs", "formula", "syndrome", "treatment") if k in result}
                rows.append({"case_id": row["case_id"], **fields, "ok": True, "affected": hit})
            fname = f"{tier}_{arm}.jsonl"
            sealed[fname] = seal(out / fname, rows, ids)
    engine.atomic_write_json(out / "sealed.json", sealed)
    return sealed


def timing(jobs, out):
    attempts = read(out / "attempts.json")
    starts = attempts["starts"]
    executed = [r for r in engine.read_jsonl(out / "requests.jsonl") if not r["cached"]]
    permitted = {digest(args[2]) for job in jobs.values() for args in job.values()}
    if (
        attempts["attempts"] != 2 * len(jobs)
        or len(executed) != len(starts)
        or {r["key"] for r in executed} != permitted
        or set(starts) != permitted
        or any(not r["valid"] or r["retries"] for r in executed)
    ):
        raise ValueError("Matched pairs are incomplete")
    gaps = [
        abs(starts[digest(job["rollback"][2])] - starts[digest(job["repeat"][2])]) for job in jobs.values()
    ]
    return {
        "attempts": len(executed),
        "tokens": sum(x["tokens"] for x in executed),
        "returned_models": sorted({r["model"] for r in executed}),
        "elapsed": max(x["finished"] for x in executed) - min(starts.values()),
        "start_gap_median": float(np.median(gaps)),
        "start_gap_max": max(gaps),
        "all_valid_no_retry": True,
    }


def outcome_summary(a, b, x, y):
    """Ordered-list and set stability, independent of the sign of each score change."""
    first = [tuple(dict.fromkeys(row["herbs"]))[:15] for row in a]
    second = [tuple(dict.fromkeys(row["herbs"]))[:15] for row in b]
    deltas = x - y
    combos = [(set(r), set(s)) for r, s in zip(first, second, strict=True)]
    return {
        "same_order": sum(r == s for r, s in zip(first, second, strict=True)),
        "same_set": sum(r == s for r, s in combos),
        "jaccard": float(np.mean([len(r & s) / len(r | s) for r, s in combos])),
        "mean_abs_pp": np.abs(deltas).mean(axis=0).tolist(),
        "nc_win_tie_loss": [
            int((deltas[:, 0] > 0).sum()),
            int((deltas[:, 0] == 0).sum()),
            int((deltas[:, 0] < 0).sum()),
        ],
    }


def evaluate(data, variants, out):
    receipts = read(out / "sealed.json")
    predictions = {}
    for tier, flows in base.TIERS.items():
        ids = [r["case_id"] for f in flows for r in data.splits[f][1]]
        for arm in variants:
            name = f"{tier}_{arm}.jsonl"
            predictions[tier, arm] = controls.seal_check(out / name, receipts[name], ids)
    report = {}
    for tier, flows in base.TIERS.items():
        val = data.val_labels(tier)
        cores = {}
        for flow in flows:
            tr, va = data.splits[flow]
            core = base.s2.core_herbs(data.train_labels(tr))
            cores.update({r["case_id"]: core for r in va})
        old, hit, _, _ = controls.load_original(tier)
        ids = [r["case_id"] for f in flows for r in data.splits[f][1]]
        if [r["case_id"] for r in val] != ids:
            raise ValueError("Validation order changed")
        originals = base.verify_seal(tier, ids)
        scores = {k: np.array([r[k] for r in old]) * 100 for k in ("v2", "v3")}
        for arm in variants:
            pred = predictions[tier, arm]
            if [r["affected"] for r in pred] != hit.tolist():
                raise ValueError("Mismatched changed rows")
            if any(
                p.get(field) != src.get(field)
                for p, src in zip(pred, originals, strict=True)
                if not p["affected"]
                for field in ("herbs", "formula", "syndrome", "treatment")
            ):
                raise ValueError("Untouched forecasts differ from sealed source")
            scores[arm] = (
                np.array(
                    [
                        score(p["herbs"], r["herbs"], cores[r["case_id"]])
                        for p, r in zip(pred, val, strict=True)
                    ]
                )
                * 100
            )
            if not np.array_equal(scores[arm][~hit], scores["v3"][~hit]):
                raise ValueError("Untouched forecasts changed during scoring")
        edited = scores.get("repeat", scores["v3"])
        report[tier] = {
            "n": len(old),
            "changed": int(hit.sum()),
            "all": controls.paired(edited, scores["rollback"]),
            "exposed": controls.paired(edited[hit], scores["rollback"][hit]),
            "original_minus_rollback": controls.paired(scores["v3"], scores["rollback"]),
            "rollback_minus_v2": controls.paired(scores["rollback"], scores["v2"]),
        }
        if "repeat" in variants:
            comparison = report[tier]
            comparison["repeat_minus_sealed"] = controls.paired(edited[hit], scores["v3"][hit])
            comparison["repeat_minus_v2"] = controls.paired(edited, scores["v2"])
            renewed = predictions[tier, "repeat"]
            for ref, target, label in (
                (originals, "v3", "stability"),
                (predictions[tier, "rollback"], "rollback", "card_change"),
            ):
                comparison[label] = outcome_summary(
                    [renewed[i] for i in np.flatnonzero(hit)],
                    [ref[i] for i in np.flatnonzero(hit)],
                    edited[hit],
                    scores[target][hit],
                )
            comparison["by_doctor"] = {}
            doctors = np.array([r["doc"] for r in old])
            for doc in sorted(set(doctors[hit])):
                mask = (doctors == doc) & hit
                comparison["by_doctor"][str(doc)] = {
                    "n": int(mask.sum()),
                    "delta": (edited[mask] - scores["rollback"][mask]).mean(axis=0).tolist(),
                }
            comparison["means_on_changed"] = {k: v[hit].mean(axis=0).tolist() for k, v in scores.items()}
            comparison["means_overall"] = {k: v.mean(axis=0).tolist() for k, v in scores.items()}
    return report


def verify_paired(data, jobs, out):
    """Audit a completed run locally, without entering the client or submit paths."""
    clock = timing(jobs, out)
    usage = read(out / "usage.json")
    totals = usage["ledger"]["totals"]
    count = 2 * sum(EXPECTED.values())
    if (
        clock != read(out / "timing.json")
        or clock["attempts"] != count
        or clock["returned_models"] != [WORK_MODEL]
        or clock["tokens"] != totals["total_tokens"]
        or usage["traffic"]["status_counts"] != {"200": count}
        or totals["http_attempts"] != count
        or totals["live_calls"] != count
        or any(totals[k] for k in ("cache_hits", "errors", "truncated_calls", "retries"))
    ):
        raise ValueError("Paired traffic or usage mismatch")
    report = evaluate(data, ("rollback", "repeat"), out)
    if report != read(out / "edit_results.json"):
        raise ValueError("Archived scores differ from the sealed predictions")
    return clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["plan", "verify", "paired"],
        default="plan",
        help="Only paired can send requests. Verify requires the saved run.",
    )
    args = parser.parse_args()
    data, cfg, _ = replay.verified_inputs()
    out = OUT / "paired"
    if args.mode == "verify":
        if not (OUT / "plan.json").is_file() or not (out / "sealed.json").is_file():
            raise ValueError("Verification requires a saved plan and sealed predictions")
        jobs, _ = prepare(data, cfg)
        print("Offline verification passed", verify_paired(data, jobs, out))
        return
    with exclusive(OUT):
        jobs, fingerprint = prepare(data, cfg)
        print("Verified 800 reader inputs,", len(jobs), "changed prompts", flush=True)
        if args.mode == "plan":
            return
        variants = ["rollback", "repeat"]
        if not (out / "sealed.json").exists():
            out.mkdir(exist_ok=True, parents=True)
            answers = submit(jobs, fingerprint, variants, out)
            seal_variants(data, jobs, answers, variants, out)
        clock = timing(jobs, out)
        engine.atomic_write_json(out / "timing.json", clock)
        result = evaluate(data, variants, out)
        engine.atomic_write_json(out / "edit_results.json", result)
        print(json.dumps({"clock": clock, "tiers": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
