"""Run one locked S3.1 experiment. Retry this same command to resume from immutable outputs."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import _bootstrap  # noqa: F401
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np

import analyze_s2_final as s2
from rskill.data import HerbNormalizer
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import (
    ARM, JUDGE_MODEL, WORK_MODEL, REVISION_PROTOCOL, PrefixRunner, RequestPool,
    clean, digest, load_lock, read, score, seal, check_rows,
)

OUT = engine.ROOT / "runs/scaling_s3/s3_1_llm"
LOCK = OUT.parent / "s3_0b_zero_api"
BASE = "archskill_v2_eb_damr_4"
KEYS = ("nc_f1@15", "f1@15", "p@5")
REFERENCE = {"tier1": (43.06, 55.26, 71.80), "tier2": (40.71, 43.92, 57.60)}
TIERS = {"tier1": engine.DOCS, "tier2": ("Gancao",)}
# Whitelisted cache stores a flat array of quoted herb strings. Do not decode
# the payload into labels until the corresponding pre-reveal receipt exists.
HERBS = re.compile(rb'(?<!\\)"herbs"\s*:\s*(\[\s*(?:"(?:[^"\\]|\\.)*"\s*,?\s*)*\])')
write = engine.atomic_write_json
read_rows = engine.read_jsonl


class IsolatedInputs:
    def __init__(self):
        self.norm = HerbNormalizer()
        self.payloads = {}
        wl = read(engine.S1_OUT / "whitelist.json")
        if any(set(wl["gancao"]["isolation"][k].values()) != {0} for k in ("work_frozen", "train_val")):
            raise ValueError("Isolation manifest failed")
        self.sources = {}
        for path in (engine.GC_WORK, engine.P1_ORDER):
            sha = engine.sha256_file(path)
            if sha != wl["sha256"][path.name]:
                raise ValueError("Isolated source changed")
            self.sources[path.name] = sha

        def masked(path):
            if path == engine.GC_GOLD:
                return [{"case_id": str(i)} for i in range(2000)]
            if path != engine.GC_WORK:
                raise ValueError("Unapproved source")
            return self.masked_rows(path)

        # Bound to the single input-loading call, before starting any threads.
        with patch.object(engine, "read_jsonl", masked), patch.object(
                engine, "verify_isolated_sources", lambda: self.sources):
            tr, va, _ = engine.load_isolated_gancao(self.norm)
        if len(self.payloads) != len(tr) + len(va):
            raise ValueError("Duplicate case identities")
        self.splits = {}
        for flow in (*engine.DOCS, "Gancao"):
            if flow == "Gancao":
                a, b = engine.get_tier2_gancao_split(tr, va, val_per_doc=50, seed=42)
            else:
                a, b = engine.get_tier1_doctor_split(tr, va, flow)
                a = a[:1800]
            expected = {"108635": 1798, "124126": 1798, "182": 1800, "Gancao": 18000}
            if len(a) != expected[flow] or len(b) != (500 if flow == "Gancao" else 100):
                raise ValueError("Stream length mismatch")
            self.splits[flow] = tuple([{key: row[key] for key in ("case_id", "text_key", "text", "doctor_id", "split")}
                                      for row in rows] for rows in (a, b))

    def masked_rows(self, path):
        with path.open("rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                m = HERBS.search(line)
                if not m or HERBS.search(line, m.end()):
                    raise ValueError("Unexpected isolated row layout")
                row = json.loads(line[:m.start(1)] + b"[]" + line[m.end(1):])
                self.payloads[str(row["case_id"])] = row["split"], m.group(1)
                yield row

    def train_labels(self, rows, split="train"):
        if split != "train" or any(r["split"] != "train" for r in rows):
            raise ValueError("Refusing non-train learning")
        return self._decode(rows, split)

    def _decode(self, rows, split):
        result = []
        for row in rows:
            source, payload = self.payloads[row["case_id"]]
            if source != split or row["split"] != split:
                raise ValueError("Wrong label partition")
            result.append({**row, "herbs": tuple(self.norm.normalize_list(json.loads(payload)))})
        return result

    def val_labels(self, tier):
        rows = [r for flow in TIERS[tier] for r in self.splits[flow][1]]
        verify_seal(tier, [r["case_id"] for r in rows])
        return self._decode(rows, "val")


@contextmanager
def exclusive():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "instance.lock").open("a+b") as f:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def basefile(tier, flow, judge=False):
    step = 1800 if tier == "tier1" else 18000
    folder = "judge" if judge else "preds"
    stream = flow.lower()
    return engine.S2_OUT / folder / tier / stream / f"{BASE}_step{step}.{'json' if judge else 'jsonl'}"


def verify_seal(tier, ids):
    folder = OUT / tier
    receipt = read(folder / "sealed.json")
    path = folder / "predictions.jsonl"
    if (receipt["count"] != (300 if tier == "tier1" else 500) or receipt["count"] != len(ids)
            or receipt["ids_sha256"] != digest(ids) or receipt["sha256"] != engine.sha256_file(path)):
        raise ValueError("Incomplete or altered tier seal")
    disk = read_rows(path)
    check_rows(disk, ids)
    return disk


def paired(values, columns):
    result = {}
    for i, key in enumerate(columns):
        a, b = [np.array([r[side][i] for r in values], dtype=float)*100 for side in ("v3", "v2")]
        result[key] = {"v3": float(a.mean()), "v2": float(b.mean()), "delta": float((a-b).mean()),
                       "bootstrap": s2.paired_bootstrap(a, b, n_boot=5000, seed=42)}
    for x, p in zip(result.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in result.values()])):
        x["bootstrap"]["p_holm"] = p
    return result


def score_tier(tier, data, flows):
    folder = OUT / tier
    rows, ids = [], []
    for flow in TIERS[tier]:
        rows.extend(read_rows(folder / flow / "predictions.jsonl"))
        ids.extend(r["case_id"] for r in data.splits[flow][1])
    receipt = seal(folder / "predictions.jsonl", rows, ids)
    receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
    write(folder / "sealed.json", receipt)
    current = {p["case_id"]: p for p in verify_seal(tier, ids)}
    gold = {r["case_id"]: r["herbs"] for r in data.val_labels(tier)}
    values, sources = [], {}
    for flow in TIERS[tier]:
        path = basefile(tier, flow)
        sources[flow] = engine.sha256_file(path)
        original = read_rows(path)
        ref = {r["case_id"]: r for r in original}
        tr, va = data.splits[flow]
        if len(ref) != len(original) or set(ref) != {r["case_id"] for r in va}:
            raise ValueError("Sealed S2 ID mismatch")
        cores = s2.core_herbs(data.train_labels(tr), threshold=0.4)
        for row in va:
            cid = row["case_id"]
            if ref[cid]["text_key"] != row["text_key"] or not ref[cid]["ok"]:
                raise ValueError("Sealed S2 pairing failed")
            values.append({"cid_hash": digest(cid), "doc": row["doctor_id"],
                           "v2": score(ref[cid]["herbs"], gold[cid], cores),
                           "v3": score(current[cid]["herbs"], gold[cid], cores)})
    engine.atomic_write_jsonl(folder / "paired_scores.jsonl", values)
    summary = paired(values, KEYS)
    if tuple(round(summary[k]["v2"], 2) for k in KEYS) != REFERENCE[tier]:
        raise ValueError(f"Sealed S2 score mismatch: {summary}")
    doctors = sorted({r["doc"] for r in values})
    result = {"flows": flows, "n": len(values), "paired": summary, "v2_sha256": sources,
              "by_doctor": {doc: paired([r for r in values if r["doc"] == doc], KEYS) for doc in doctors},
              "sealed": receipt, "strict_nc_win": summary[KEYS[0]]["delta"] > 0}
    write(folder / "gate.json", result)
    print(tier, "GATE", result["strict_nc_win"], summary, flush=True)
    return result


def run_tier(tier, data, cfg, expected, pool):
    def one(flow):
        directory = OUT / tier / flow
        tr, va = data.splits[flow]
        path = directory / "summary.json"
        if path.exists():
            previous = read(path)
            if (not previous["oos_identical_to_lock"] or previous["oos"] != expected[flow]
                    or previous["predictions"]["sha256"] != engine.sha256_file(directory / "predictions.jsonl")):
                raise ValueError("Incompatible completed flow")
            return previous
        runner = PrefixRunner(tier, flow, cfg, pool, OUT)
        summary = runner.train(tr, data.train_labels, expected[flow])
        return runner.predict(va, summary)

    flows = TIERS[tier]
    with ThreadPoolExecutor(max_workers=len(flows)) as ex:
        summaries = dict(zip(flows, ex.map(one, flows)))
    return score_tier(tier, data, summaries)


class JudgeAdapter:
    def __init__(self, pool):
        self.pool = pool

    def chat_json(self, messages, *, task, sample_id, **kwargs):
        from types import SimpleNamespace

        def validate(obj):
            if (type(obj.get("equivalent")) is bool and type(obj.get("score")) in (int, float)
                    and 0 <= obj["score"] <= 1 and type(obj.get("matched_gold_count")) is int):
                return obj
            return None

        result = self.pool.submit(task, digest(sample_id), messages, validate, (256, 384)).result()
        return SimpleNamespace(ok=True, data=result, raw="", endpoint_id=engine.ENDPOINT_OPENCODE_GO)


def judge_tier(tier, data, pool, rationales):
    # Same S2 per-field template, normalized exact shortcuts, paired IDs and length controls.
    folder = OUT / tier
    items = [row for flow in TIERS[tier] for row in data.splits[flow][1]]
    ids = [row["case_id"] for row in items]
    doctors = {r["case_id"]: r["doctor_id"] for r in items}
    preds = {r["case_id"]: r for r in verify_seal(tier, ids)}
    judge = LLMRationaleJudge(JudgeAdapter(pool), task_prefix=f"s31_{tier}")
    raw_ref, ref = {}, {}
    fields = ("syndrome", "treatment")
    for stream in TIERS[tier]:
        raw_ref.update({r["case_id"]: r for r in read_rows(basefile(tier, stream))})
        ref.update(read(basefile(tier, stream, True))["per_case"])
    if set(ref) != set(ids) or not set(ids).issubset(rationales):
        raise ValueError("Incomplete judge pairing")

    def one(job):
        cid, field = job
        p = [clean(t) for t in preds[cid][field]]
        g = [clean(t) for t in rationales[cid].get(field, [])]
        result = judge.judge(cid, field, p, g)
        if not result["ok"]:
            raise ValueError("Unscorable judge result")
        return cid, field, result

    scored = {cid: {} for cid in ids}
    with ThreadPoolExecutor(max_workers=pool.workers) as ex:
        for cid, field, result in ex.map(one, [(cid, f) for cid in ids for f in fields]):
            scored[cid][field] = result
    write(folder / "judge.json", scored)
    output = {}
    for field in fields:
        def records(ratings, predictions):
            out = []
            for cid in ids:
                rating = ratings[cid][field]
                if not rating.get("ok", True):
                    raise ValueError("Invalid sealed judge reference")
                terms = predictions[cid][field]
                out.append({"cid": cid, "doc": doctors[cid], "chars": sum(len(str(x)) for x in terms),
                            "items": len(terms), "score": float(rating["score"])*100,
                            "equiv": float(rating["equivalent"])*100})
            return out

        a, b = records(scored, preds), records(ref, raw_ref)
        output[field] = {"n": len(ids), "shortcuts": sum(bool(v[field].get("shortcut")) for v in scored.values())}
        for key in ("score", "equiv"):
            x, y = [np.array([r[key] for r in values]) for values in (a, b)]
            output[field][key] = {"v3": float(x.mean()), "v2": float(y.mean()),
                                  "raw": s2.paired_bootstrap(x, y, 5000, 42),
                                  "ols": s2.ols_length_controlled(a, b, key, 3000, 42)}
    for kind in ("raw", "ols"):
        rows = [output[f][k][kind] for f in fields for k in ("score", "equiv")]
        for row, p in zip(rows, s2.holm_adjust([v["p"] for v in rows])):
            row["p_holm"] = p
    write(folder / "judge_summary.json", output)
    return output


def judge_both(data, protocol):
    # The isolated rationale file is opened only once BOTH entire tiers have been sealed.
    for tier, flows in TIERS.items():
        verify_seal(tier, [r["case_id"] for f in flows for r in data.splits[f][1]])
    wl = read(engine.S1_OUT / "whitelist.json")
    if engine.sha256_file(engine.GC_GOLD) != wl["sha256"][engine.GC_GOLD.name]:
        raise ValueError("Rationale source changed")
    gold = {r["case_id"]: r for r in read_rows(engine.GC_GOLD)}
    db = OUT / "judge.sqlite"
    client, traffic = engine.make_opencode_judge_client(db, workers=36, max_tokens=256)
    slots = len(client.key_pool)
    cap = min(36, 12 * slots)
    if cap != traffic.max_limit:
        client.close()
        client, traffic = engine.make_opencode_judge_client(db, workers=cap, max_tokens=256)
    if (client.model != JUDGE_MODEL or client.base_url.rstrip("/") != "https://opencode.ai/zen/go/v1"
            or client.extra_body.get("reasoning_effort") != "none" or not cap):
        raise ValueError("Unapproved judge")
    pool = RequestPool(client, traffic, cap, protocol, OUT / "judge_requests.jsonl")
    try:
        return {tier: judge_tier(tier, data, pool, gold) for tier in TIERS}
    finally:
        write(OUT / "judge_usage.json", {**pool.snapshot(), "slots": slots})
        pool.close()


def run():
    start = time.monotonic()
    cfg, expected, locked = load_lock(LOCK)
    data = IsolatedInputs()
    protocol = {"lock": locked, "revision": REVISION_PROTOCOL, "sources": data.sources,
                "work": WORK_MODEL, "judge": JUDGE_MODEL, "policy_seed": 42, "limit": 32,
                "protocol": "S3.1 / 1", "steps": {"tier1": [100, 250, 500, 1000, 1800],
                                                  "tier2": [500, 2000, 6000, 18000]},
                "tier1_gate": "Exactly 300 P1 IDs, unrounded paired mean NC-F1@15 delta > 0 pp vs sealed S2",
                "statistics": "paired bootstrap 5000, pair OLS 3000, seed 42, Holm per tier: 3 Rx or 4 judge contrasts",
                "slice": {f: [digest([r["case_id"] for r in rs]) for rs in split] for f, split in data.splits.items()},
                "baseline": {f: engine.sha256_file(basefile(t, f)) for t, fs in TIERS.items() for f in fs}}
    fingerprint = digest(protocol)
    if (OUT / "protocol.json").exists() and digest(read(OUT / "protocol.json")) != fingerprint:
        raise ValueError("Experiment fingerprint mismatch")
    write(OUT / "protocol.json", protocol)
    if (OUT / "summary_s3_1.json").exists():
        return read(OUT / "summary_s3_1.json")
    print("S3.1 pid", os.getpid(), "protocol", fingerprint, "start", datetime.now(timezone.utc).isoformat(), flush=True)
    client, traffic = engine.make_workbuddy_client(OUT / "workbuddy.sqlite", workers=32, max_tokens=3072)
    if (client.model != WORK_MODEL or client.base_url != engine.MAGPIE_DEFAULT_BASE_URL
            or client.extra_body.get("reasoning_effort") != "none" or traffic.max_limit != 32):
        raise ValueError("Unapproved WorkBuddy configuration")
    pool = RequestPool(client, traffic, 32, fingerprint, OUT / "requests.jsonl")
    summary = {"protocol_sha256": fingerprint, "arm": ARM, "tiers": {}, "judge": {}}
    try:
        for tier in TIERS:
            path = OUT / tier / "gate.json"
            result = read(path) if path.exists() else run_tier(tier, data, cfg, expected, pool)
            verify_seal(tier, [r["case_id"] for f in TIERS[tier] for r in data.splits[f][1]])
            summary["tiers"][tier] = result
            write(OUT / f"{tier}_usage.json", pool.snapshot())
            if tier == "tier1" and not result["strict_nc_win"]:
                break
    finally:
        summary["workbuddy"] = pool.snapshot()
        write(OUT / f"workbuddy_usage_{os.getpid()}.json", summary["workbuddy"])
        pool.close()
    if "tier2" in summary["tiers"]:
        summary["judge"] = judge_both(data, fingerprint)
        summary["judge_usage"] = read(OUT / "judge_usage.json")
    summary["elapsed_seconds"] = round(time.monotonic() - start, 2)
    write(OUT / "summary_s3_1.json", summary)
    return summary


def audit_flow(tier, flow, stats, cfg):
    """Verify every saved prefix and deployed edit using only experiment outputs."""
    folder = OUT / tier / flow
    revisions = {x["uid"]: x for x in read(folder / "revisions.json")}
    cards = {x["uid"]: x for x in read(folder / "deployed.json")}
    records = read(folder / "barriers.json")
    t0, seen, pairs = stats["n0"], set(), {}
    first_hits = {uid: [] for uid in revisions}
    for rec in records:
        if rec["t0"] != t0 or not t0 < rec["t1"] <= t0 + cfg.replay_block:
            raise ValueError("Non-contiguous block")
        path = folder / "pre_reveal" / f"{t0}_{rec['t1']}.jsonl"
        batch = read_rows(path)
        if (engine.sha256_file(path) != rec["sha256"] or len(batch) != rec["t1"]-t0
                or digest([p["case_id"] for p in batch]) != rec["ids_sha256"]):
            raise ValueError("Invalid block receipt")
        for j, plan in enumerate(batch):
            if (plan["prefix"] != t0 or plan["case_id"] in seen or not plan["ok"]
                    or len(plan["states"]) != 4):
                raise ValueError("Invalid prefix plan")
            seen.add(plan["case_id"])
            for uid in plan["uids"]:
                if (uid in revisions and t0 >= revisions[uid]["trigger_n"]
                        and len(first_hits[uid]) < cfg.gate_window):
                    first_hits[uid].append(t0+j)
            for item in plan["pairs"]:
                uid = item["uid"]
                pair = item["cards"]
                pos = plan["uids"].index(uid)
                rev = revisions[uid]
                if (t0 < rev["trigger_n"] or pair[0][1-pos] != pair[1][1-pos]
                        or pair[0][pos] != digest(rev["champion"]) or pair[1][pos] != digest(rev["challenger"])
                        or pair[0][pos] == pair[1][pos] or len(item["predictions"]) != 2
                        or not all(p["ok"] for p in item["predictions"]) or (uid, t0+j) in pairs):
                    raise ValueError("Invalid paired forecast")
                pairs[uid, t0+j] = t0
        t0 = rec["t1"]
    details = []
    pair_cases = len({i for _, i in pairs})
    if t0 != stats["n"] or len(pairs) != stats["pairs"] or len(revisions) != stats["alert_count"]:
        raise ValueError("Training coverage discrepancy")
    for uid, rev in revisions.items():
        hist = rev["gate_history"]
        gain = sum(x["delta_nc"] for x in hist)/max(1, len(hist))
        decision = ("pending" if len(hist) < cfg.gate_window
                    else "accepted" if gain >= cfg.gate_min_gain and gain > 0 else "rejected")
        decision_n = hist[-1]["index"] + 1 if decision != "pending" else None
        if (decision != rev["status"] or len(hist) > cfg.gate_window or rev["decision_n"] != decision_n
                or first_hits[uid] != [x["index"] for x in hist]
                or any(i >= rev["trigger_n"] for i in rev["alarm"]["failure_indices"])
                or not rev["reflection"] or not rev["proposed_revision"]):
            raise ValueError("Invalid gate decision")
        for x in hist:
            if (pairs.pop((uid, x["index"])) != x["prefix"]
                    or x["delta_nc"] != x["challenger"][0] - x["champion"][0]):
                raise ValueError("Unverified gate event")
        deploy = rev["challenger"] if decision == "accepted" else rev["champion"]
        if uid in cards and deploy != cards[uid]:
            raise ValueError("Incorrect deployment")
        details.append({"uid": uid, "trigger_n": rev["trigger_n"], "decision_n": rev["decision_n"],
                        "status": decision, "active": uid in cards, "n": len(hist),
                        "gain_pp": 100*gain if hist else None})
    if pairs:
        raise ValueError("Unmatched forecast")
    path = folder / "predictions.jsonl"
    predictions = read_rows(path)
    if (engine.sha256_file(path) != stats["predictions"]["sha256"]
            or len(predictions) != stats["predictions"]["count"]
            or digest([r["case_id"] for r in predictions]) != stats["predictions"]["ids_sha256"]):
        raise ValueError("Flow predictions changed after sealing")
    hits, roles = promoted_exposure(predictions, cards, revisions, seen)
    return {"blocks": len(records), "sealed_train": len(seen), "sealed_validation": len(predictions),
            "distinct_gate_cases": pair_cases,
            "real_pairs": stats["pairs"], "gate_decisions": details, "edited_validation_cases": len(hits),
            "role_hits": roles, "case_hashes": hits, "first_post_trigger_hits_verified": True,
            "all_receipts_valid": True, "only_accepted_revisions_deployed": True}


def promoted_exposure(predictions, cards, revisions, seen):
    """Require evidence that the accepted version, not merely its UID, was read."""
    hits = set()
    roles = [0, 0]
    for row in predictions:
        if (row["case_id"] in seen or not row["ok"]
                or len(row["card_uids"]) != 2 or len(set(row["card_uids"])) != 2
                or len(row["versions"]) != 2
                or [digest(cards[uid]) for uid in row["card_uids"]] != row["card_hashes"]):
            raise ValueError("Validation exposure or deployment mismatch")
        for i, uid in enumerate(row["card_uids"]):
            card = cards[uid]
            if row["versions"][i] != [card["version"], card["edit"]]:
                raise ValueError("Incorrect version on validation route")
            if card["edit"]:
                rev = revisions[uid]
                if (not rev["active"] or rev["status"] != "accepted"
                        or rev["deployed_version"] != row["versions"][i]
                        or digest(rev["challenger"]) != row["card_hashes"][i]
                        or rev["deployed_sha256"] != row["card_hashes"][i]):
                    raise ValueError("Unverified edited card")
                hits.add(digest(row["case_id"]))
                roles[i] += 1
    return hits, roles


def audit_judge(tier, ids, results):
    """Confirm coverage and recompute the new arm's means from saved judgments only."""
    folder = OUT / tier
    rows = read(folder / "judge.json")
    if set(rows) != set(ids) or read(folder / "judge_summary.json") != results:
        raise ValueError("Judge population or summary changed")
    audit = {}
    for field in ("syndrome", "treatment"):
        ratings = [rows[cid][field] for cid in ids]
        if results[field]["n"] != len(ids) or not all(r["ok"] for r in ratings):
            raise ValueError("Incomplete judge coverage")
        for src, dst in (("equivalent", "equiv"), ("score", "score")):
            values = np.array([float(row[src]) * 100 for row in ratings])
            if not np.isfinite(values).all() or float(values.mean()) != results[field][dst]["v3"]:
                raise ValueError("Judge mean mismatch")
        audit[field] = len(ratings)
    return audit


def rationale_length_summary(tier, result, rows):
    """Summarize only predictions for the same IDs used as OLS controls."""
    reference = {}
    for flow in TIERS[tier]:
        path = basefile(tier, flow)
        if engine.sha256_file(path) != result["v2_sha256"][flow]:
            raise ValueError("Sealed comparison changed")
        for row in read_rows(path):
            if row["case_id"] in reference:
                raise ValueError("Duplicated reference ID")
            reference[row["case_id"]] = row
    ids = [r["case_id"] for r in rows]
    if set(ids) != set(reference):
        raise ValueError("Unpaired length controls")
    stats = {}
    for model, preds in (("v2", [reference[i] for i in ids]), ("v3", rows)):
        stats[model] = {}
        for field in ("syndrome", "treatment"):
            terms = [p[field] for p in preds]
            stats[model][field] = {
                "chars": sum(len(str(x)) for q in terms for x in q) / len(ids),
                "items": sum(len(q) for q in terms) / len(ids),
            }
    return stats


def audit_results(summary):
    protocol = read(OUT / "protocol.json")
    if digest(protocol) != summary["protocol_sha256"]:
        raise ValueError("Protocol changed")
    cfg, expected, locked = load_lock(LOCK)
    if digest(locked) != digest(protocol["lock"]):
        raise ValueError("Training lock changed")
    audited, samples, gate_effects = {}, {}, {}
    coverage, exposed, judges, lengths = {}, {}, {}, {}
    for tier, result in summary["tiers"].items():
        ids = []
        flow_rows = []
        trials = []
        for flow in TIERS[tier]:
            stats = result["flows"][flow]
            if stats["oos"] != expected[flow]:
                raise ValueError("Training replay changed")
            if protocol["baseline"][flow] != result["v2_sha256"][flow]:
                raise ValueError("Sealed v2 source changed")
            audited[flow] = audit_flow(tier, flow, stats, cfg)
            trials.extend(h for r in read(OUT / tier / flow / "revisions.json") for h in r["gate_history"])
            rows = read_rows(OUT / tier / flow / "predictions.jsonl")
            flow_rows.extend(rows)
            flow_ids = [r["case_id"] for r in rows]
            if digest(flow_ids) != protocol["slice"][flow][1]:
                raise ValueError("Validation order changed")
            ids.extend(flow_ids)
        if trials:
            a = np.asarray([r["champion"] for r in trials]) * 100.
            b = np.asarray([r["challenger"] for r in trials]) * 100.
            d = b - a
            gate_effects[tier] = {
                "distinct": sum(audited[f]["distinct_gate_cases"] for f in TIERS[tier]),
                "pairs": len(trials), "champion": a.mean(axis=0).tolist(),
                "challenger": b.mean(axis=0).tolist(), "delta_pp": d.mean(axis=0).tolist(),
                "nc_wtl": [int((d[:, 0] > 0).sum()), int((d[:, 0] == 0).sum()), int((d[:, 0] < 0).sum())],
            }
        if flow_rows != verify_seal(tier, ids):
            raise ValueError("Flow routes differ from the scored tier")
        if summary["judge"]:
            judges[tier] = audit_judge(tier, ids, summary["judge"][tier])
            lengths[tier] = rationale_length_summary(tier, result, flow_rows)
        samples[tier] = set(ids)
        if result["sealed"]["sha256"] != engine.sha256_file(OUT / tier / "predictions.jsonl"):
            raise ValueError("Tier predictions changed after scoring")
        # Independently reproduce all paired mean differences and intervals from saved scores.
        per_case = read_rows(OUT / tier / "paired_scores.jsonl")
        if ([r["cid_hash"] for r in per_case] != [digest(i) for i in ids]
                or paired(per_case, KEYS) != result["paired"]):
            raise ValueError("Paired summary not reproducible")
        touched = set().union(*(audited[f].pop("case_hashes") for f in TIERS[tier]))
        exposed[tier] = touched
        group = {"n": len(ids), "cases": len(touched), "percent": 100 * len(touched)/len(ids),
                 "role_hits": [sum(audited[f]["role_hits"][i] for f in TIERS[tier]) for i in range(2)]}
        for included, label in ((True, "hit"), (False, "miss")):
            subset = [r for r in per_case if (r["cid_hash"] in touched) == included]
            group[label] = {"n": len(subset), "delta_pp": [
                100 * sum(r["v3"][i]-r["v2"][i] for r in subset)/len(subset)
                for i in range(3)] if subset else []}
        coverage[tier] = group
        if result["strict_nc_win"] != (result["paired"][KEYS[0]]["delta"] > 0):
            raise ValueError("Tier gate mismatch")
    if ("tier2" in summary["tiers"]) != summary["tiers"]["tier1"]["strict_nc_win"]:
        raise ValueError("Stage barrier violated")
    for filename in ("requests.jsonl", "judge_requests.jsonl"):
        if not (OUT / filename).exists():
            continue
        log = read_rows(OUT / filename)
        pending = {v["request"] for v in log} - {v["request"] for v in log if v["ok"]}
        if pending:
            raise ValueError("Unresolved model response")
    audit = {"flow_audit": audited, "training_lock_sha256": locked["file_sha256"],
             "all_training_gate_pairs": gate_effects,
             "coverage": coverage, "promoted_overlap": len(exposed["tier1"] & exposed.get("tier2", set())),
             "overlap_between_tiers": len(samples["tier1"] & samples.get("tier2", set())),
             "scope": "isolated train/val inputs and sealed S2 predictions, rationale scoring only after both tiers",
             "rationale_judge_run": bool(summary["judge"]), "verified_judge_rows": judges,
             "rationale_ols_controls": lengths,
             "flow_predictions_identical_to_tier": True, "all_logical_requests_resolved": True,
             "protocol_sha256": digest(protocol)}
    write(OUT / "audit_s3_1.json", audit)
    return audit



def timings_and_usage(summary):
    """Wall clock by phase, including any gap between the original process and a resume."""
    from collections import defaultdict

    def timestamp(path):
        return (OUT / path).stat().st_mtime

    clock = read(OUT / "run_clock.json") if (OUT / "run_clock.json").exists() else None
    t0 = datetime.fromisoformat(clock["process_start_utc"].replace("Z", "+00:00")).timestamp() if clock else (
        timestamp("instance.lock"))
    times = {}
    begin = t0
    for tier in summary["tiers"]:
        seal_at = timestamp(f"{tier}/sealed.json")
        gate_at = timestamp(f"{tier}/gate.json")
        times[tier] = {"through_seal": round(seal_at-begin, 2), "score": round(gate_at-seal_at, 2),
                       "stage": round(gate_at-begin, 2), "cumulative": round(gate_at-t0, 2)}
        begin = gate_at
    if summary["judge"]:
        for tier in summary["tiers"]:
            result_at = timestamp(f"{tier}/judge_summary.json")
            times[tier+"_judge"] = {"stage": round(result_at-begin, 2), "cumulative": round(result_at-t0, 2)}
            begin = result_at
    times["total"] = round(timestamp("summary_s3_1.json")-t0, 2)
    times["origin"] = clock or "first instance.lock timestamp"
    by_stage = defaultdict(Counter)
    for file in ("requests.jsonl", "judge_requests.jsonl"):
        if not (OUT / file).exists():
            continue
        for entry in read_rows(OUT / file):
            stage = entry["stage"]
            if file == "requests.jsonl":
                stage = ("tier1" if entry["time"] <= timestamp("tier1/gate.json") else "tier2") + "/" + stage
            item = by_stage[stage]
            item["successful_results"] += int(entry["ok"])
            item["invalid_results"] += int(not entry["ok"])
            item["cache_hits"] += int(entry["cached"])
            if not entry["cached"]:
                item["responses"] += 1
                item["schema_or_outer_retries"] += int(entry["attempt"] > 0)
                item["transport_retries"] += entry["retries"]
                item.update(entry["usage"])
    usage = {"stages": dict(by_stage), "seconds": times}
    write(OUT / "usage_s3_1.json", usage)
    return usage


def render_report(summary, audit, usage):
    def values(group, field):
        fmt = "+.4f" if field == "delta" else ".4f"
        return " / ".join(format(group[k][field], fmt) for k in KEYS)

    def band(b):
        return f"[{b['lo']:+.3f}, {b['hi']:+.3f}]"

    t = summary["tiers"]["tier1"]
    nc = t["paired"][KEYS[0]]
    f1, p5 = (t["paired"][k]["delta"] for k in KEYS[1:])
    overview = []
    if "tier2" in summary["tiers"]:
        overall = summary["tiers"]["tier2"]["paired"]
        significant = [k for k in KEYS if overall[k]["bootstrap"]["p_holm"] < .05]
        overall_text = ("、".join(significant) + " 的配对差异达到 Holm 校正后 0.05 显著性水平。"
                        if significant else "三项均未达到 Holm 校正后 0.05 显著性水平。")
        overview = [
            f"甘草 500 例的 ΔNC、ΔF1、ΔP@5 依次为 **{values(overall,'delta')} pp**。"
            f"{overall_text}两层使用同一训练锁，分层检验。", "",
            f"末点读到已晋升修订的病例占三医 {audit['coverage']['tier1']['percent']:.2f}%、"
            f"甘草 {audit['coverage']['tier2']['percent']:.2f}%。"
            "甘草末点仅保留一张已晋升的活跃卡，整套方法的改善不能单独归因于反思。", "",
        ]
    lines = [
        "# ArchSkill v3 S3.1 实测门控报告", "",
        f"训练锁选定 **{ARM}**。Tier 1 同批 300 例的 NC-F1@15 比封存 v2 "
        f"{'提高' if t['strict_nc_win'] else '未提高'} {abs(nc['delta']):.4f} pp，"
        f"配对 95% CI 为 {band(nc['bootstrap'])}，Holm p={nc['bootstrap']['p_holm']:.6f}。"
        f"按预注册的未舍入 ΔNC 严格大于 0 规则，门控{'通过' if t['strict_nc_win'] else '未通过'}。"
        f"同批 ΔF1 为 {f1:+.4f} pp，ΔP@5 为 {p5:+.4f} pp。"
        "这一门槛不要求统计显著。", "", *overview,
        "## 同例配对结果", "",
        "绝对值为百分数，差值为 v3 减 v2 的百分点。每组顺序是 NC-F1@15、F1@15、P@5。"
        "所有层级均以完整样本为分母，按 ID 和输入文本指纹核对。", "",
        "|层级与分医|例数|封存 v2|实测 v3|差值 pp|", "|---|---:|---:|---:|---:|",
    ]
    for tier, result in summary["tiers"].items():
        for label, group in [("整体", result["paired"]), *result["by_doctor"].items()]:
            n = result["n"] if label == "整体" else result["n"] // len(result["by_doctor"])
            lines.append(f"|{tier} {label}|{n}|{values(group,'v2')}|{values(group,'v3')}|{values(group,'delta')}|")
    lines += ["", "## 处方指标的配对不确定性", "",
              "|层级|指标|差值 pp|95% CI|双侧 p|Holm p|", "|---|---|---:|---:|---:|---:|"]
    for tier, result in summary["tiers"].items():
        for k in KEYS:
            x = result["paired"][k]
            b = x["bootstrap"]
            lines.append(f"|{tier}|{k}|{x['delta']:+.4f}|{band(b)}|{b['p']:.6f}|{b['p_holm']:.6f}|")
    if "tier2" in summary["tiers"]:
        large = summary["tiers"]["tier2"]
        npos = [sum(doc[k]["delta"] > 0 for doc in large["by_doctor"].values()) for k in KEYS]
        lines += ["", f"甘草 500 例相对 v2 的变化为 {values(large['paired'],'delta')} pp。"
                  f"十医中三个指标各自改善的医生数为 {npos[0]}、{npos[1]}、{npos[2]}。"
                  f"与 Tier 1 重叠 {audit['overlap_between_tiers']} 例，两层分别报告。"]
    lines += [
        "", "训练集按 S3.0b 训练锁固定 v2A、PolicyV2、4 子原型、G1、B_norm 和 D。"
        "Tier 1 与 Tier 2 的训练群体不同，分医和总体变化应分别解释。",
        "", "药物只取前 15 味去重结果。F1 分母为 15 加真值药数，P@5 分母为 5。"
        "NC 排除本流已见训练频率至少 40% 的药物后计算集合 F1。"
        "甘草大流以全流共同掩码评分，分医表沿用该掩码。所有检验使用 S2 分析函数和种子 42。"
        "以病例为单位配对 Bootstrap 5000 次，按层对 3 项处方指标做 Holm 校正。"
        "本轮只有 v2 一个对照，事先确定按层内结局校正。S2 多基线表按同一指标下不同对照校正。"
        "原始配对按封存样本顺序重采样，S2 汇总脚本按 ID 排序，两者的有限次重采样区间可能略有不同。"
        "分医配对区间保存在结构化汇总。", "", "## 修订和部署", "",
        "|流|训练 n / OOS n|活跃卡 / 归纳版本|符合条件 / 告警 / 提案|实测对|晋升 / 回滚 / 待定|末点晋升活跃|验证命中例|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier, result in summary["tiers"].items():
        for f, x in result["flows"].items():
            a = audit["flow_audit"][f]
            g = x["gates"]
            lines.append(f"|{f}|{x['n']} / {a['sealed_train']}|{x['cards']} / {x['induced']}|"
                         f"{x['total_eligible_events']} / {x['alert_count']} / {x['proposals']}|"
                         f"{x['pairs']}|{g['accepted']} / {g['rejected']} / "
                         f"{g['pending']}|{x['accepted_active']}|{a['edited_validation_cases']}|")
    lines += ["", "符合条件数按各检查点累计，可能包含此前未被选中的同一张卡。告警数按预算内实际选中的 UID 计。"
              "退役和分裂会减少末点活跃的晋升卡数量。", "", "### 验证时实际读到晋升版本的病例", "",
              "按每层病例 ID 去重。逐个确认读卡顺序、活跃 UID、验收状态、版本号、部署与挑战卡的 SHA256 一致。"
              "命中表示该版本进入了读卡提示，无法从路由记录判定模型是否采纳其中某条规则。", "",
              "|层级|去重命中 / 全部|占比|主 / 副卡命中|命中组 ΔNC / ΔF1 / ΔP@5|未命中 n|未命中组 ΔNC / ΔF1 / ΔP@5|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for tier, c in audit["coverage"].items():
        hit, miss = [" / ".join(f"{x:+.4f}" for x in c[g]["delta_pp"]) for g in ("hit", "miss")]
        lines.append(f"|{tier}|{c['cases']} / {c['n']}|{c['percent']:.2f}%|"
                     f"{c['role_hits'][0]} / {c['role_hits'][1]}|{hit}|{c['miss']['n']}|{miss}|")
    lines += ["", f"跨层命中有 {audit['promoted_overlap']} 个病例 ID 重叠。这是既有预测的事后描述。"
              "命中由路由决定，样本少且病例构成不同。缺少在相同 v3 路由、相同归纳卡下只撤销修订的验证对照，"
              "**整体 v3 对 v2 的差值不能解释成反思修订的独立收益。**",
              "", "### 全部挑战卡在后续训练病例上的表现", "",
              "包括最终被拒绝和未满样本的提案。下表以卡与病例构成的配对为单位。"
              "同一病例可同时检验两张卡，按实际配对数计算均值。",
              "", "|层级|不同病例 / 配对|冠军 NC|挑战 NC|挑战减冠军 ΔNC / ΔF1 / ΔP@5 pp|NC 胜 / 平 / 负|",
              "|---|---:|---:|---:|---:|---:|"]
    for tier, r in audit["all_training_gate_pairs"].items():
        delta = " / ".join(f"{v:+.4f}" for v in r["delta_pp"])
        wtl = " / ".join(str(v) for v in r["nc_wtl"])
        lines.append(f"|{tier}|{r['distinct']} / {r['pairs']}|{r['champion'][0]:.4f}|"
                     f"{r['challenger'][0]:.4f}|{delta}|{wtl}|")
    if all(v["delta_pp"][0] < 0 for v in audit["all_training_gate_pairs"].values()):
        lines += ["", "**所有提案的平均 NC 低于原卡。** 只看晋升子集会高估修订效果。"
                  "验证阶段仅部署通过前序门控且未退役的修订。"]
    lines += [
        "", "三医在 N=500、1000 和甘草在 N=2000、6000 检查告警。每次上限为活跃卡数的十分之一向上取整，"
        "并分别封顶 4、10 张，每个 UID 最多一次。使用至少 8 次且有至少 3 次负贡献或负副卡边际事件，"
        "满足 EB Shapley ≤ −0.02、EB 副卡边际 ≤ −0.015 或有向冲突 EB ≤ −0.015 之一。"
        "有向冲突还要求至少 3 次同向搭配和至少 2 次负边际。根据三项最小值优先处理。"
        "这些值采用训练锁内的阈值，检查时点、次数上限和冲突证据数是本轮运行前固定的设计选择。",
        "", "以历史前缀统计及脱敏的训练簇代表例归纳卡片。告警时提交原卡、至多 3 例既往失配摘要、"
        "负贡献症状、冲突和误漏药，让 WorkBuddy 生成反思、修订提议和可部署挑战卡。"
        "对触发后首次路由到卡片的 8 例训练输入，保持病例、两张卡的顺序、权重和搭配卡一致，"
        "只替换被挑战卡，真实读卡预测同批封存后再评分。按各块冻结的常用药掩码算同案差。"
        "平均增益至少 0.2 pp 且严格为正才晋升，未满 8 例为待定，其余回滚。决定从下一块生效。"
        "带修订的 UID 固定冠军版本，分裂后子卡重新归纳，不继承父卡修订。",
        "", "归纳只针对新增和刷新版本。反思次数受卡数及检查点预算约束，"
        "对每张提案卡至多 16 次真实读卡，同一输入与版本一致的冠军请求可以合并。"
        "验证读卡仅接收症状和两张归纳卡，训练原例不进读卡提示。"
        "受选择和小窗口影响，训练门控差不能当作独立验证收益。"
        "本次比较同时改变路由、归纳和修订。", "",
    ]

    if summary["judge"]:
        lines += [
            "## 独立理法裁判", "",
            "S2 使用分字段评审。本轮仅把去标识的证候或治法条目交给 OpenCode Go 的 gpt-5.6-luna，"
            "使用相同的字段提示和规范化完全相等捷径。对照使用封存的 v2 逐例裁判结果。"
            "语义评分按 0 至 100 计，等价率为 equivalent 的百分比，均按同一批 ID 配对。"
            "原始检验每项重采样 5000 次。OLS 控制字符数、条目数和医生固定效应，"
            "按病例成对聚类重采样 3000 次。每层的原始与 OLS 检验分别对 4 项做 Holm 校正。",
            "", "|层级|维度|指标|n|v2|v3|配对差 [95% CI]|Holm p|OLS 差 [95% CI]|OLS Holm p|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tier, block in summary["judge"].items():
            for k, cn in (("syndrome", "证候"), ("treatment", "治法")):
                for name, label in (("score", "语义分"), ("equiv", "等价率")):
                    x = block[k][name]
                    raw, ols = x["raw"], x["ols"]
                    lines.append(f"|{tier}|{cn}|{label}|{block[k]['n']}|{x['v2']:.3f}|{x['v3']:.3f}|"
                                 f"{raw['mean']:+.3f} {band(raw)}|{raw['p_holm']:.6f}|"
                                 f"{ols['mean']:+.3f} {band(ols)}|{ols['p_holm']:.6f}|")
        signs = []
        for tier, block in summary["judge"].items():
            for field, cn in (("syndrome", "证候"), ("treatment", "治法")):
                for key, label in (("score", "语义分"), ("equiv", "等价率")):
                    for model, name in (("raw", "配对"), ("ols", "OLS")):
                        x = block[field][key][model]
                        if x["p_holm"] < .05:
                            signs.append(f"{tier} {cn}{label}（{name} {x['mean']:+.3f}）")
        finding = ("经 Holm 校正仍显著的理法差异为" + "、".join(signs) + "。"
                   if signs else "两层证候、治法的语义分与等价率，经 Holm 校正后均无显著差异，OLS 结论相同。")
        lines += ["", finding, "", "各模型预测的平均字符数与条目数如下。", "",
                  "|层级|字段|v2 字数 / 条目|v3 字数 / 条目|规范化完全匹配捷径次数（v3）|",
                  "|---|---|---:|---:|---:|"]
        for tier, controls in audit["rationale_ols_controls"].items():
            for field, cn in (("syndrome", "证候"), ("treatment", "治法")):
                x, y = [controls[k][field] for k in ("v2", "v3")]
                lines.append(f"|{tier}|{cn}|{x['chars']:.2f} / {x['items']:.2f}|"
                             f"{y['chars']:.2f} / {y['items']:.2f}|{summary['judge'][tier][field]['shortcuts']}|")
        lines += ["", "两层的理法金标在同一个隔离文件内。为避免甘草验证封存前暴露对应条目，"
                  "单实例程序先逐层完成预测、ID 顺序、数量和 SHA256 校验，再统一打开理法金标。"
                  "本次未重叠运行裁判和甘草生成。", ""]
    lines += ["## 请求和耗时", "",
              "|池|并发峰值 / 上限|HTTP 尝试|HTTP 状态|降档|输入 / 输出 tokens|",
              "|---|---:|---:|---|---:|---:|"]
    for key in ("workbuddy", "judge_usage"):
        if key not in summary:
            continue
        item = summary[key]
        traffic = item["traffic"]
        total = item["ledger"]["totals"]
        lines.append(f"|{item['model']}|{traffic['peak']} / {item['workers']}|{total['http_attempts']}|"
                     f"{traffic['status_counts']}|{traffic['step_downs']}|"
                     f"{total['prompt_tokens']} / {total['completion_tokens']}|")
    lines += ["", "WorkBuddy 为三医共享池，归纳和反思的首次与修复上限为 3072 和 4096 tokens，"
              "读卡为 1024 和 2048 tokens，reasoning_effort 固定为 none。"
              "下表按实际返回计数。结构校验失败需要重试，保留失败数，不以空预测计分。"
              "HTTP 运输层重试和外层重试分别统计。缓存命中和进行中的相同请求合并不计为新增真实调用。",
              "", "|阶段|有效返回|结构无效|真实响应|外层重试|运输重试|缓存|输入 tokens|输出 tokens|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, c in sorted(usage["stages"].items()):
        vals = [c.get(name, 0) for name in ("successful_results", "invalid_results", "responses",
                                            "schema_or_outer_retries", "transport_retries", "cache_hits",
                                            "prompt_tokens", "completion_tokens")]
        lines.append(f"|{k}|" + "|".join(str(x) for x in vals) + "|")
    for key in ("workbuddy", "judge_usage"):
        if key in summary:
            item = summary[key]
            total = item["ledger"]["totals"]
            lines.extend(["", f"{item['model']} 计量共 {total['total_tokens']:,} tokens，"
                              f"其中推理 tokens 为 {total['reasoning_tokens']:,}，"
                              f"运输层重试 {total['retries']} 次，客户端记入错误的响应或调用 {total['errors']} 次。"])
    merged = sum(x.get("deduplicated", 0) for x in summary["workbuddy"]["by_stage"].values())
    invalid = sum(x.get("invalid_results", 0) for x in usage["stages"].values())
    lines += ["", f"进行中请求合并 {merged} 次。结构校验未通过共 {invalid} 次，"
              "客户端记入的错误与这些响应可能重叠，不能相加。所有计划内请求均有有效输出，最终完成率 100%。"
              "HTTP 状态中的 0 表示没有收到 HTTP 状态码的运输异常。", ""]
    if "judge_usage" in summary:
        item = summary["judge_usage"]
        lines.append(f"裁判有 {item['slots']} 个配置槽，整池上限 {item['workers']}，"
                     "按 min(36,12 × 槽数) 设置，沿用 S2 全局和分槽并发控制。")
    times = usage["seconds"]
    lines += ["", f"从首次正式执行到生成汇总共 **{times['total']:.2f} 秒**。"
              "阶段按封存和评分文件写入时间统计，包含等待及重试。并行医生的耗时不能相加。", "",
              "|阶段|阶段墙钟秒|自首次执行累计秒|", "|---|---:|---:|"]
    for phase, row in times.items():
        if isinstance(row, dict) and "stage" in row:
            lines.append(f"|{phase}|{row['stage']:.2f}|{row['cumulative']:.2f}|")
    lines += ["", "|流|前序训练含门控秒|末点归纳与验证秒|单流墙钟秒|", "|---|---:|---:|---:|"]
    for result in summary["tiers"].values():
        for f, x in result["flows"].items():
            lines.append(f"|{f}|{x['train_seconds']:.2f}|{x['seconds']-x['train_seconds']:.2f}|{x['seconds']:.2f}|")
    if (OUT / "offline_tests.json").exists():
        tests = read(OUT / "offline_tests.json")
        latest = tests.get("after_audit", tests["after_extension"])
        lines += ["", f"定向合成测试在首次请求前通过 {tests['before_launch']['passed']} 项，"
                  f"扩展后通过 {latest['passed']} 项。"
                  "覆盖八臂缓存一致性、跨触发时序、晋升回滚、完整验证层封存、请求去重与缓存失效。"
                  "运行中对后续重放增加只切分本卡和对照卡成员的证据构造优化。"
                  "本轮正式进程使用启动时的原 S2 证据路径。两种路径仅在合成前缀上核对过完整和精简提示逐字节一致。"]
    lines += ["", "## 隔离、复核和复现", "",
              f"训练锁 SHA256 为 `{audit['training_lock_sha256']}`。预注册指纹为 `{audit['protocol_sha256']}`。",
              "只使用 S2 隔离加载器及白名单验证过的甘草 train/val 文件，前缀处方数组先遮蔽，"
              "原始混合集和冻结集不参与。训练块上限 64 例，按原检查点截断，三医冷启动 100，甘草 500。"
              "各流训练 OOS 三指标与样本数均逐字段匹配锁前快照。",
              "", "每块保存四态和同案对，原子写入、fsync、重读和校验后方解码本块标签。"
              "验证层级内所有预测一起封存，校验后方评分。"
              f"事后复核覆盖 {sum(x['blocks'] for x in audit['flow_audit'].values())} 个训练块及 "
              f"{sum(x['real_pairs'] for x in audit['flow_audit'].values())} 对同案预测。"
              "逐卡从路由还原触发后前八次命中（不足则全部），比对历史、指纹、决策时点和部署。"
              "逐流预测与用于评分的整层封存文件逐条一致。"
              "验证集重复用于早期探索与本轮配对，结论限于这些验证切片，两层不合并检验。",
              "", "运行命令为 `python -B -X utf8 -u scripts/run_scaling_s3_1_llm.py`。"
              "离线单测使用 `python -B -m pytest -q -p no:cacheprovider tests/test_archskill_v3.py`。"
              "仅从封存记录生成报告可在运行命令后加 `--report-only`。"
              "本轮 S3.1 没有改动 S2、配置或历史运行目录，也未推送。",
              "", "同目录的 summary_s3_1.json 保存各层和分医原值、区间及统计量。audit_s3_1.json 保存门控与封存核验，"
              "usage_s3_1.json 保存阶段计量，gate_review_zh.md 说明 S3.0 和 S3.0b 的证据差别。", ""]
    return "\n".join(lines)


def write_markdown(path, text):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def finalize(summary):
    audit = audit_results(summary)
    usage = timings_and_usage(summary)
    report = render_report(summary, audit, usage)
    write_markdown(OUT / "report_s3_1_zh.md", report)
    lines = ["# S3.1 门控交接", "",
             "训练锁 G1_B_norm_D，三医及甘草均使用实际 S2 逐例配对。"
             "按 NC-F1@15、F1@15、P@5 顺序，差值单位为百分点。", "",
             "|层级|n|v2|v3|差值|NC 95% CI|NC Holm p|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for tier, r in summary["tiers"].items():
        nc = r["paired"][KEYS[0]]["bootstrap"]
        cells = [" / ".join(format(r["paired"][k][name], fmt) for k in KEYS)
                 for name, fmt in (("v2", ".3f"), ("v3", ".3f"), ("delta", "+.3f"))]
        lines.append(f"|{tier}|{r['n']}|" + "|".join(cells)
                     + f"|[{nc['lo']:+.3f},{nc['hi']:+.3f}]|{nc['p_holm']:.6f}|")
    lines += ["", "Tier 1 按未舍入的 NC 严格提升判定。门控通过不等于统计显著。"
              "同案反思门控仅使用后续未见训练病例。", ""]
    for tier, r in summary["tiers"].items():
        gates = Counter()
        for x in r["flows"].values():
            gates.update(x["gates"])
        hits = audit["coverage"][tier]["cases"]
        active = sum(x["accepted_active"] for x in r["flows"].values())
        lines.append(f"- {tier} 有 {sum(gates.values())} 张修订提案，晋升 {gates['accepted']}、回滚 "
                     f"{gates['rejected']}、待定 {gates['pending']}。末点仍活跃 {active} 张晋升卡，按病例去重，"
                     f"{hits}/{r['n']} 例（{100*hits/r['n']:.2f}%）读到晋升版本。")
    lines += ["", "以上为完整 v3 与 v2 的配对变化，无法将其归为修订的独立效果。"]
    if summary["judge"]:
        lines += ["", "独立裁判的配对原始差和控制长度、条目数、医生后的差如下。", "",
                  "|层级|指标|原始差 / Holm p|OLS 差 / Holm p|", "|---|---|---:|---:|"]
        for tier, fields in summary["judge"].items():
            for field, title in (("syndrome", "证候"), ("treatment", "治法")):
                for key, item in (("score", "分"), ("equiv", "等价率")):
                    x = fields[field][key]
                    a, b = x["raw"], x["ols"]
                    lines.append(f"|{tier}|{title}{item}|{a['mean']:+.3f} / {a['p_holm']:.6f}|"
                                 f"{b['mean']:+.3f} / {b['p_holm']:.6f}|")
    lines += ["", f"首次正式执行至汇总共 {usage['seconds']['total']:.2f} 秒，两层共有 "
              f"{audit['overlap_between_tiers']} 例重叠。复核详见 report_s3_1_zh.md、summary_s3_1.json、"
              "usage_s3_1.json 和 audit_s3_1.json。", ""]
    write_markdown(OUT / "gate_handoff_zh.md", "\n".join(lines))



if __name__ == "__main__":
    with exclusive():
        if sys.argv[1:] == ["--report-only"]:
            finalize(read(OUT / "summary_s3_1.json"))
        elif not sys.argv[1:]:
            finalize(run())
        else:
            raise ValueError("Expected no arguments or --report-only")


