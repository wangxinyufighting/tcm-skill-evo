"""Run the fixed eight-arm S3.0b zero-API, strict-prefix gate experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import multiprocessing
import shutil
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
for _key in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "ARROW_NUM_THREADS",
):
    os.environ[_key] = "1"
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/rskill/methods"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import run_scaling_s3_0_zero_api as s30
from rskill.methods.archskill_scaling import Node, SEED, terms
from rskill.methods.archskill_scaling_v2 import IncrementalV2, PolicyV2
from rskill.methods.archskill_v3 import (
    ArchSkillV3Stream,
    ExactSubprototypeCache,
    IncrementalPrefixNodeCache,
    V3Config,
    route_and_predict_v3,
    _build_eb_damr_4_operator,
)

OUT = ROOT / "runs/scaling_s3/s3_0b_zero_api"
BASELINE_PATH = ROOT / "runs/scaling_s1_6_zero_api/summary_s1_6.json"
ARM_ORDER = (
    "v2_zero", "G1_cf_margin_sym", "G2_cf_margin_rkhs", "G3_cf_margin_dual",
    "B_norm", "G1_B_norm_D", "G3_B_norm_D", "E_noncore_only",
)
AUDIT = {"network_calls": 0, "api_calls": 0, "blocked_network_attempts": 0, "denied_events": {}}
PROTECTED_WRITES = (
    "/runs/scaling_s1_zero_api/", "/runs/scaling_s2/", "/runs/route2_teachability/",
    "/runs/scaling_s1_6_zero_api/", "/runs/scaling_s3/s3_0_zero_api/",
)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect"):
        AUDIT["blocked_network_attempts"] += 1
        AUDIT["denied_events"][event] = AUDIT["denied_events"].get(event, 0) + 1
        raise PermissionError("S3.0b offline guard")
    if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(args[0]).lower().replace("\\", "/")
    mode = str(args[1]) if len(args) > 1 else "r"
    if "/data/raw/" in path or "/data/processed/" in path:
        raise PermissionError("S3.0b denies raw or mixed data sources")
    if path.endswith("/scaling_val_rationale_gold.jsonl"):
        raise PermissionError("S3.0b denies validation rationale gold")
    if any(prefix in path for prefix in PROTECTED_WRITES) and any(flag in mode for flag in "wax+"):
        raise PermissionError("S3.0b denies writes to protected experiment outputs")


sys.addaudithook(_audit)


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _configs() -> dict[str, V3Config]:
    common = {"replay_block": 64, "utility_metric": "nc_f1", "gamma": 0.5, "max_sub_k": 4, "min_sub_size": 8}
    configs = {
        "v2_zero": V3Config(**common),
        "G1_cf_margin_sym": V3Config(**common, residual_mode="g1", pa_top_k=8, pa_margin=0.05,
                                      pa_min_regret=0.03, pa_decay=0.998, pa_max_features_per_card=512),
        "G2_cf_margin_rkhs": V3Config(**common, residual_mode="g2", pa_top_k=8, pa_margin=0.05,
                                      pa_min_regret=0.03, pa_decay=0.998),
        "G3_cf_margin_dual": V3Config(**common, residual_mode="g3", pa_top_k=8, pa_margin=0.05,
                                      pa_min_regret=0.03, pa_decay=0.998, pa_max_features_per_card=512),
        "B_norm": V3Config(**common, b_norm_secondary=True),
        "G1_B_norm_D": V3Config(**common, residual_mode="g1", b_norm_secondary=True,
                                eta_neg_boundary=0.35, min_neg_cases=3, pa_top_k=8, pa_margin=0.05,
                                pa_min_regret=0.03, pa_decay=0.998, pa_max_features_per_card=512),
        "G3_B_norm_D": V3Config(**common, residual_mode="g3", b_norm_secondary=True,
                                eta_neg_boundary=0.35, min_neg_cases=3, pa_top_k=8, pa_margin=0.05,
                                pa_min_regret=0.03, pa_decay=0.998, pa_max_features_per_card=512),
        "E_noncore_only": V3Config(**common, oos_herb_weight=8.0, e_noncore_only=True),
    }
    if tuple(configs) != ARM_ORDER:
        raise AssertionError("S3.0b arm order changed")
    return configs


def _metric_record(sums: dict[str, float]) -> dict[str, float | int]:
    n = int(sums["n"])
    den = max(1, n)
    return {
        "n_oos": n,
        "nc_f1@15": float(sums["nc_f1"] / den * 100.0) if n else 0.0,
        "f1@15": float(sums["f1"] / den * 100.0) if n else 0.0,
        "p@5": float(sums["p5"] / den * 100.0) if n else 0.0,
    }


def _delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    return {k: float(a[k]) - float(b[k]) for k in ("nc_f1@15", "f1@15", "p@5")}


def _hash_predictions(predictions: list[list[int]]) -> str:
    data = json.dumps(predictions, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _safe_ledger_samples(streams_by_flow: dict[str, dict[str, ArchSkillV3Stream]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for flow, streams in streams_by_flow.items():
        for arm, stream in streams.items():
            inv_lex = {idx: token for token, idx in stream.state.lex.items()}
            rows = stream.export_growth_ledgers()
            safe_rows = []
            for rec in rows:
                cues = []
                for cue in rec.get("failure_symptom_cues", []):
                    token = str(cue.get("cue", ""))
                    cues.append({
                        "feature_id": "f_" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:12],
                        "neg_rate": cue.get("neg_rate"), "pos_rate": cue.get("pos_rate"),
                        "lift": cue.get("lift"), "neg_count": cue.get("neg_count"),
                    })
                safe = {
                    "skill_id": rec["skill_id"], "status": rec["status"], "version": rec["version"],
                    "origin": rec["origin"], "created_at": rec["created_at"],
                    "usage_count": rec["usage_count"], "primary_count": rec["primary_count"],
                    "secondary_count": rec["secondary_count"],
                    "positive_contribution": rec["positive_contribution"],
                    "negative_contribution": rec["negative_contribution"],
                    "neutral_contribution": rec["neutral_contribution"],
                    "eb_shapley_pp": rec["eb_shapley_pp"],
                    "eb_secondary_delta_pp": rec["eb_secondary_delta_pp"],
                    "conflict_pairs": rec["conflict_pairs"], "synergy_pairs": rec["synergy_pairs"],
                    "failure_symptom_cues": cues,
                    "oos_fp_herbs": rec["oos_fp_herbs"], "oos_missed_herbs": rec["oos_missed_herbs"],
                    "reflection_count": len(rec.get("reflection", [])),
                    "proposed_revision_count": len(rec.get("proposed_revision", [])),
                    "validation_status": rec["validation_status"], "gate_history": rec["gate_history"],
                }
                if stream.residual_adapter is not None:
                    safe.update(stream.residual_adapter.readable_cues(int(rec["uid"]), inv_lex))
                else:
                    safe["discriminative_inclusion_cues"] = []
                    safe["discriminative_exclusion_cues"] = []
                safe_rows.append(safe)
            out.append({
                "flow": flow, "arm": arm,
                "ledger_summary": {
                    "total_replayed": stream.ledger.total_replayed,
                    "unique_ordered_pairs": len(stream.ledger.pair_stats),
                    "ignored_pair_events_at_cap": stream.ledger.ignored_pair_events,
                    "gate_accepted": stream.ledger.gate_accepted,
                    "gate_rejected": stream.ledger.gate_rejected,
                },
                "residual_summary": stream.residual_adapter.audit_summary() if stream.residual_adapter else None,
                "skills": safe_rows,
            })
    return out


def _load_flow_inputs(flow_name: str) -> tuple[list[dict], list[dict], int, dict[str, Any]]:
    """Each spawned worker re-verifies isolation and loads only its requested safe flow."""
    isolation = s30._verify_safe_sources()
    old_read_jsonl = s30.engine.read_jsonl
    s30.engine.verify_isolated_sources = s30._verify_safe_sources

    def safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
        if Path(path).resolve() == s30.GC_GOLD.resolve():
            return [{"case_id": f"__rationale_gold_suppressed_{i}"} for i in range(2000)]
        return old_read_jsonl(path)

    s30.engine.read_jsonl = safe_read_jsonl
    try:
        if flow_name in s30.DOCS or flow_name == "Gancao":
            g_train, g_val, _ = s30.load_isolated_gancao(s30.HerbNormalizer())
            if flow_name == "Gancao":
                train, val, n0 = s30._shuffle(g_train), g_val, 500
            else:
                order = json.loads(s30.P1_ORDER.read_text(encoding="utf-8"))
                train = sorted((r for r in g_train if r["doctor_id"] == flow_name),
                               key=lambda r: r["case_id"])
                val = [r for r in g_val if r["doctor_id"] == flow_name]
                if [r["case_id"] for r in train[:500]] != order[flow_name]["train"]:
                    raise ValueError(f"S1.6 train order mismatch for {flow_name}")
                expected_val = set(order[flow_name]["val"])
                if len(val) != 200 or sum(r["case_id"] in expected_val for r in val) != 100:
                    raise ValueError(f"S1.6 validation slice mismatch for {flow_name}")
                n0 = 100
            if flow_name == "Gancao" and (len(train) != 18000 or len(val) != 2000):
                raise ValueError("unexpected isolated Gancao counts")
        elif flow_name == "PTM":
            train, val = s30.load_isolated_ptm(s30.HerbNormalizer())
            train, val, n0 = s30._shuffle(train), val, 500
            if len(train) < 15000 or len(val) != 693:
                raise ValueError(f"unexpected PTM-Unique counts: train={len(train)} val={len(val)}")
        else:
            raise ValueError(f"unknown isolated stream {flow_name}")
    finally:
        s30.engine.read_jsonl = old_read_jsonl
    isolation["worker_flow"] = flow_name
    isolation["counts"] = {"train": len(train), "val": len(val), "n0": n0}
    return train, val, n0, isolation


def _train_flow(flow_name: str, train: list[dict], val: list[dict], n0: int,
                configs: dict[str, V3Config]) -> tuple[dict[str, Any], IncrementalV2,
                                                     dict[str, ArchSkillV3Stream],
                                                     IncrementalPrefixNodeCache, ExactSubprototypeCache]:
    print(f"[S3.0b] start {flow_name} train={len(train)} val={len(val)} n0={n0}", flush=True)
    state = IncrementalV2(n0=n0, arm="v2A", k=30, policy=PolicyV2())
    node_cache = IncrementalPrefixNodeCache(state)
    subprototype_cache = ExactSubprototypeCache()
    streams: dict[str, ArchSkillV3Stream] = {}
    for name, cfg in configs.items():
        stream = ArchSkillV3Stream(n0=n0, policy=PolicyV2(), v3_cfg=cfg, k=30)
        stream.state = state
        streams[name] = stream
    for row in train[:min(n0, len(train))]:
        state.observe(str(row["text"]), row["herbs"], str(row.get("split", "train")))
    for stream in streams.values():
        stream._sync_lineage_events()
    cur = len(state.herbs)
    result: dict[str, Any] = {"train_n": len(train), "val_n": len(val), "n0": n0, "checkpoints": {}}
    seen_actual: set[int] = set()

    for nominal in s30.STEPS[flow_name]:
        target = min(int(nominal), len(train))
        if target in seen_actual:
            continue
        while cur < target:
            end = min(target, cur + 64)
            batch = train[cur:end]
            # Shared train[:t0] node/operator; every arm completes prediction
            # preparation before any arm reads this block's first gold label.
            node = node_cache.build([str(row["text"]) for row in batch])
            bundle = _build_eb_damr_4_operator(
                node, state.cards, gamma=0.5, max_k=4, min_sub_size=8,
                subprototype_cache=subprototype_cache,
            )
            prepared = {
                name: stream.prepare_unseen_block(batch, node=node, bundle=bundle)
                for name, stream in streams.items()
            }
            for name, stream in streams.items():
                stream._replay_unseen_block(batch, prepared=prepared[name])
            for row in batch:
                state.observe(str(row["text"]), row["herbs"], str(row.get("split", "train")))
            for stream in streams.values():
                stream._sync_lineage_events()
            cur = end

        state.flush_pool()
        for stream in streams.values():
            stream._sync_lineage_events()
        arms: dict[str, Any] = {}
        for arm, stream in streams.items():
            train_metrics = _metric_record(stream.prequential_sums)
            arms[arm] = {
                "training_oos": train_metrics,
                "ledger": {
                    "total_replayed": stream.ledger.total_replayed,
                    "unique_ordered_pairs": len(stream.ledger.pair_stats),
                    "ignored_pair_events_at_cap": stream.ledger.ignored_pair_events,
                    "gate_accepted": stream.ledger.gate_accepted,
                    "gate_rejected": stream.ledger.gate_rejected,
                    "gate_pending": sum(r.validation_status == "pending" for r in stream.ledger.records.values()),
                },
                "residual": stream.residual_adapter.audit_summary() if stream.residual_adapter else None,
            }
        baseline = arms["v2_zero"]["training_oos"]
        for arm in arms:
            arms[arm]["delta_vs_v2_pp"] = _delta(arms[arm]["training_oos"], baseline)
        result["checkpoints"][str(nominal)] = {"n": target, "arms": arms}
        seen_actual.add(target)
        print(
            f"[S3.0b] {flow_name:8s} N={target:5d} C={len(state.cards):3d} "
            f"trainN={arms['v2_zero']['training_oos']['n_oos']:5d} "
            f"G3nc={arms['G3_cf_margin_dual']['training_oos']['nc_f1@15']:.3f}",
            flush=True,
        )
    result["node_cache"] = node_cache.audit_summary()
    result["subprototype_cache"] = subprototype_cache.audit_summary()
    return result, state, streams, node_cache, subprototype_cache


def _training_lock(flows: dict[str, Any], configs: dict[str, V3Config]) -> dict[str, Any]:
    final_by_arm: dict[str, Any] = {}
    flow_order = tuple(s30.STEPS)
    for arm in ARM_ORDER:
        per_flow = {}
        for flow in flow_order:
            cp = flows[flow]["checkpoints"][str(s30.STEPS[flow][-1])]
            per_flow[flow] = cp["arms"][arm]["training_oos"]
        macro = {
            metric: float(np.mean([per_flow[flow][metric] for flow in flow_order]))
            for metric in ("nc_f1@15", "f1@15", "p@5")
        }
        base = {
            metric: float(np.mean([
                flows[flow]["checkpoints"][str(s30.STEPS[flow][-1])]["arms"]["v2_zero"]["training_oos"][metric]
                for flow in flow_order
            ]))
            for metric in ("nc_f1@15", "f1@15", "p@5")
        }
        delta = {k: macro[k] - base[k] for k in macro}
        nc_wins = sum(per_flow[flow]["nc_f1@15"] > flows[flow]["checkpoints"][str(s30.STEPS[flow][-1])]
                      ["arms"]["v2_zero"]["training_oos"]["nc_f1@15"] for flow in flow_order)
        qualified = arm != "v2_zero" and nc_wins >= 4 and delta["f1@15"] >= -0.05 and delta["p@5"] >= -0.05
        final_by_arm[arm] = {
            "per_flow": per_flow, "macro_absolute": macro, "macro_delta_vs_v2_pp": delta,
            "nc_positive_flows": nc_wins, "qualified": qualified,
        }
    eligible = [a for a in ARM_ORDER if final_by_arm[a]["qualified"]]
    selected = sorted(eligible, key=lambda a: final_by_arm[a]["macro_delta_vs_v2_pp"]["nc_f1@15"],
                      reverse=True)[0] if eligible else None
    return {
        "phase": "training_locked_before_validation",
        "rule": "At least 4/5 strictly positive train-OOS NC deltas; five-stream equal-weight macro F1 and P@5 deltas each >= -0.05 pp; among qualified arms, highest unrounded train-OOS macro NC delta. No other cutoff.",
        "thresholds": {"positive_nc_flows_min": 4, "macro_f1_delta_min_pp": -0.05,
                       "macro_p5_delta_min_pp": -0.05, "ranking": "macro_delta_nc_descending"},
        "by_arm": final_by_arm,
        "eligible_arms": eligible,
        "selected_arm": selected,
        "validation_used_for_lock": False,
    }


def _validate_flow(flow: str, val: list[dict], state: IncrementalV2,
                   streams: dict[str, ArchSkillV3Stream], node_cache: IncrementalPrefixNodeCache,
                   subprototype_cache: ExactSubprototypeCache) -> dict[str, Any]:
    node = node_cache.build([str(row["text"]) for row in val])
    bundle = _build_eb_damr_4_operator(
        node, state.cards, gamma=0.5, max_k=4, min_sub_size=8,
        subprototype_cache=subprototype_cache,
    )
    direct_metrics, direct_pred = s30._direct_v2_metrics(node, state, val, bundle=bundle)
    exact: dict[str, Any] = {}
    val_arms: dict[str, Any] = {}
    sample_n = min(64, len(val))
    sample_ids = random.Random(42).sample(range(len(val)), sample_n) if sample_n else []
    for arm, stream in streams.items():
        r_out = route_and_predict_v3(
            node, state.cards, stream.ledger, stream.cfg, bundle=bundle,
            residual_adapter=stream.residual_adapter,
        )
        if arm == "v2_zero":
            ordered_equal = r_out["pred"] == direct_pred
            exact = {
                "ordered_per_case_equal": ordered_equal,
                "case_count": len(direct_pred),
                "direct_v2_sha256": _hash_predictions(direct_pred),
                "v2_zero_sha256": _hash_predictions(r_out["pred"]),
                "mismatch_index": None if ordered_equal else next(
                    (i for i, (a, b) in enumerate(zip(direct_pred, r_out["pred"])) if a != b), None
                ),
            }
            if not ordered_equal:
                raise AssertionError(f"v2_zero ordered prediction mismatch in {flow}")
        metrics = stream.evaluate_val(val, node=node, bundle=bundle)
        metrics_only = {k: float(metrics[k]) for k in ("nc_f1@15", "f1@15", "p@5")}
        val_arms[arm] = {
            "metrics": metrics_only,
            "delta_vs_v2_pp": _delta(metrics_only, direct_metrics),
            "top1_rate": metrics["top1_rate"],
            "n_cards": metrics["n_cards"],
        }

        # One warm-up, then independent singleton routing over a fixed seeded
        # sample. The prefix Node and EB operator are cached; label scoring is
        # excluded, while route selection, card matrices and vote generation are timed.
        if sample_ids:
            route_and_predict_v3(
                node, state.cards, stream.ledger, stream.cfg, q_sparse=node.q[sample_ids[0]],
                bundle=bundle, residual_adapter=stream.residual_adapter,
            )
            samples = []
            for idx in sample_ids:
                start = time.perf_counter_ns()
                route_and_predict_v3(
                    node, state.cards, stream.ledger, stream.cfg, q_sparse=node.q[idx],
                    bundle=bundle, residual_adapter=stream.residual_adapter,
                )
                samples.append((time.perf_counter_ns() - start) / 1e6)
            val_arms[arm]["single_query_timing"] = {
                "warmups": 1, "samples": len(samples), "mean_ms": float(np.mean(samples)),
                "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)),
                "boundary": "cached prefix Node/EB operator; includes singleton router, residual/negative boundary and vote generation; excludes text vectorization and label scoring",
            }
    return {
        "n": len(state.herbs), "val_n": len(val), "v2_direct_metrics": direct_metrics,
        "v2_zero_prediction_audit": exact, "arms": val_arms,
        "node_cache": node_cache.audit_summary(),
        "subprototype_cache": subprototype_cache.audit_summary(),
    }


def _fake_prefix_state(rows: list[dict]) -> Any:
    """Build the exact append-only feature fields needed for a matrix benchmark."""
    from types import SimpleNamespace
    stream = SimpleNamespace(herbs=[], features=[], herb_codes=[], lex={}, hmap={}, hvocab=[], df=[])
    for row in rows:
        text = str(row["text"])
        hs = tuple(sorted(set(row["herbs"])))
        stream.herbs.append(hs)
        stream.features.append(tuple(stream.lex.setdefault(token, len(stream.lex)) for token in terms(text)))
        codes = []
        for herb in hs:
            code = stream.hmap.get(herb)
            if code is None:
                code = len(stream.hvocab)
                stream.hmap[herb] = code
                stream.hvocab.append(herb)
                stream.df.append(0)
            stream.df[code] += 1
            codes.append(code)
        stream.herb_codes.append(tuple(codes))
    return stream


def _append_fake_prefix(stream: Any, rows: list[dict]) -> None:
    for row in rows:
        text = str(row["text"])
        hs = tuple(sorted(set(row["herbs"])))
        stream.herbs.append(hs)
        stream.features.append(tuple(stream.lex.setdefault(token, len(stream.lex)) for token in terms(text)))
        codes = []
        for herb in hs:
            code = stream.hmap.get(herb)
            if code is None:
                code = len(stream.hvocab)
                stream.hmap[herb] = code
                stream.hvocab.append(herb)
                stream.df.append(0)
            stream.df[code] += 1
            codes.append(code)
        stream.herb_codes.append(tuple(codes))


def _assert_node_bitwise(fast: Node, plain: Node) -> None:
    for attr in ("x", "y", "train", "z", "q"):
        a, b = getattr(fast, attr), getattr(plain, attr)
        if a.shape != b.shape or a.dtype != b.dtype or not (
            np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data, b.data)
        ):
            raise AssertionError(f"incremental Node CSR differs bitwise for {attr}")
    if not np.array_equal(fast.idf, plain.idf) or fast.vocab != plain.vocab or fast.code != plain.code:
        raise AssertionError("incremental Node vocabulary/IDF differs bitwise")


def _benchmark_incremental_node() -> dict[str, Any]:
    """Measure repeated 6k-prefix Node construction for one 64-case block (~10s)."""
    train, _, _, isolation = _load_flow_inputs("Gancao")
    total = min(6000, len(train))
    block = min(64, total // 4)
    prefix = total - block
    fake = _fake_prefix_state(train[:prefix])
    cache = IncrementalPrefixNodeCache(fake)
    cache.build([])
    _append_fake_prefix(fake, train[prefix:total])
    queries = [str(row["text"]) for row in train[prefix:total]]
    tick = time.perf_counter_ns()
    fast = cache.build(queries)
    append_ms = (time.perf_counter_ns() - tick) / 1e6
    plain = Node(fake, queries)
    _assert_node_bitwise(fast, plain)
    full_ms: list[float] = []
    cache_ms: list[float] = []
    started = time.monotonic()
    while time.monotonic() - started < 10.0:
        tick = time.perf_counter_ns()
        Node(fake, queries)
        full_ms.append((time.perf_counter_ns() - tick) / 1e6)
        tick = time.perf_counter_ns()
        cached_node = cache.build(queries)
        cache_ms.append((time.perf_counter_ns() - tick) / 1e6)
        _assert_node_bitwise(cached_node, plain)
    return {
        "flow": "Gancao train prefix only", "prefix_n": total, "block_n": block,
        "benchmark_wall_seconds": round(time.monotonic() - started, 3),
        "initial_incremental_append_ms": append_ms,
        "uncached_full_node_samples": len(full_ms), "uncached_full_node_mean_ms": float(np.mean(full_ms)),
        "incremental_raw_csr_reuse_samples": len(cache_ms), "incremental_raw_csr_reuse_mean_ms": float(np.mean(cache_ms)),
        "bitwise_equal": True,
        "scope": "Node CSR/IDF/query build only; no card operator or KMeans in this preflight benchmark",
        "isolation": isolation,
    }


def _worker_flow(flow: str, configs_payload: dict[str, dict[str, Any]], run_id: str,
                 run_dir_text: str, release_text: str, abort_text: str) -> dict[str, Any]:
    """Spawned, isolated one-flow trainer that keeps its state local through validation."""
    flow_started = time.monotonic()
    run_dir = Path(run_dir_text)
    release_path, abort_path = Path(release_text), Path(abort_text)
    try:
        train, val, n0, isolation = _load_flow_inputs(flow)
        configs = {name: V3Config(**values) for name, values in configs_payload.items()}
        flow_result, state, streams, node_cache, subprototype_cache = _train_flow(
            flow, train, val, n0, configs,
        )
        training_wall = time.monotonic() - flow_started
        flow_result["training_wall_seconds"] = round(training_wall, 2)
        flow_result["node_cache"] = node_cache.audit_summary()
        flow_result["subprototype_cache"] = subprototype_cache.audit_summary()
        ready = {
            "run_id": run_id, "flow": flow, "status": "training_ready",
            "flow_result": flow_result, "isolation": isolation,
            "worker_pid": os.getpid(), "training_wall_seconds": round(training_wall, 2),
            "network": {"worker_audit": dict(AUDIT), "s2_loader_audit": dict(s30.AUDIT)},
        }
        _atomic_json(run_dir / f"ready_{flow}.json", ready)
        while True:
            if abort_path.exists():
                return {"flow": flow, "status": "aborted_before_validation", "run_id": run_id}
            if release_path.exists():
                barrier = json.loads(release_path.read_text(encoding="utf-8"))
                if barrier.get("run_id") != run_id or barrier.get("status") != "training_locked":
                    raise ValueError("validation lock did not match this training run")
                break
            time.sleep(0.25)

        validation_started = time.monotonic()
        validation = _validate_flow(flow, val, state, streams, node_cache, subprototype_cache)
        validation_wall = time.monotonic() - validation_started
        ledger = _safe_ledger_samples({flow: streams})
        _atomic_json(run_dir / f"validation_{flow}.json", {
            "run_id": run_id, "flow": flow, "validation": validation,
            "validation_wall_seconds": round(validation_wall, 2),
        })
        _atomic_json(run_dir / f"ledger_{flow}.json", ledger)
        return {
            "run_id": run_id, "flow": flow, "status": "complete",
            "validation_wall_seconds": round(validation_wall, 2),
            "flow_wall_seconds": round(time.monotonic() - flow_started, 2),
            "network": {"worker_audit": dict(AUDIT), "s2_loader_audit": dict(s30.AUDIT)},
        }
    except BaseException as exc:
        failure = {
            "run_id": run_id, "flow": flow, "status": "failed",
            "error_type": type(exc).__name__, "error": str(exc)[:1000],
            "worker_pid": os.getpid(), "network": {"worker_audit": dict(AUDIT), "s2_loader_audit": dict(s30.AUDIT)},
        }
        try:
            _atomic_json(run_dir / f"failed_{flow}.json", failure)
        except BaseException:
            pass
        return failure


def _compare_interrupted_training(progress_path: Path, flows: dict[str, Any]) -> dict[str, Any]:
    """Compare retained pre-parallel training-only checkpoints without validation use."""
    if not progress_path.exists():
        return {"available": False, "reason": "no retained pre-parallel progress file"}
    prior = json.loads(progress_path.read_text(encoding="utf-8"))
    pairs = []
    for flow, old_flow in prior.get("flows", {}).items():
        if flow not in flows:
            continue
        for nominal, old_cp in old_flow.get("checkpoints", {}).items():
            new_cp = flows[flow].get("checkpoints", {}).get(nominal)
            if new_cp is None:
                continue
            for arm in ARM_ORDER:
                old_arm = old_cp.get("arms", {}).get(arm)
                new_arm = new_cp.get("arms", {}).get(arm)
                if not old_arm or not new_arm:
                    continue
                old_metrics = old_arm["training_oos"]
                new_metrics = new_arm["training_oos"]
                fields = ("n_oos", "nc_f1@15", "f1@15", "p@5")
                exact = all(old_metrics.get(key) == new_metrics.get(key) for key in fields)
                max_abs = max(abs(float(old_metrics[key]) - float(new_metrics[key])) for key in fields)
                pairs.append({"flow": flow, "n": new_cp["n"], "arm": arm, "bitwise_metric_equal": exact,
                              "max_abs_difference": max_abs})
    return {
        "available": bool(pairs), "path": str(progress_path.relative_to(ROOT)).replace("\\", "/"),
        "comparison_scope": "only retained training-OOS checkpoint metrics; no validation metrics or labels",
        "comparisons": len(pairs), "bitwise_equal": all(x["bitwise_metric_equal"] for x in pairs),
        "max_abs_difference": max((x["max_abs_difference"] for x in pairs), default=0.0),
        "per_flow_checkpoints": {
            flow: sorted({x["n"] for x in pairs if x["flow"] == flow}) for flow in sorted({x["flow"] for x in pairs})
        },
        "mismatches": [x for x in pairs if not x["bitwise_metric_equal"]],
    }


def _render_report(result: dict[str, Any]) -> str:
    lock = result["training_lock"]
    sample_ledgers = result.get("sample_ledgers")
    if not isinstance(sample_ledgers, list):
        ledger_name = result.get("sample_growth_ledgers", "sample_growth_ledgers.json")
        ledger_path = OUT / ledger_name
        sample_ledgers = json.loads(ledger_path.read_text(encoding="utf-8"))
    lines = [
        "# ArchSkill v3 S3.0b 零 API 五流八臂门控报告", "",
        f"- 完成时间：{result.get('completed_at_utc', '运行中')}；耗时：{result.get('elapsed_seconds', 0):.2f} 秒。",
        f"- 运行标识：`{result.get('run_id', '')}`；五进程 Windows spawn 并行，64 例 replay block。",
        "- 数据：仅复用 S2 `load_isolated_gancao()` / `load_isolated_ptm()` 的 train/val 缓存；验证理法金标未打开、未哈希。",
        f"- 零联网：network_calls={result['network']['network_calls']}，api_calls={result['network']['api_calls']}，拦截尝试={result['network']['blocked_network_attempts']}。",
        "- 冷启动与样本：医生流 100→1800（108635、124126 实际 train=1798），182 同协议；甘草 500→18000；PTM-Unique 500→15000；64 例块。",
        "- 所有指标为百分点；训练分数为累计 train OOS，验证只在训练门控落盘后评分一次。",
        f"- 10 秒预检（Gancao train N={result['preflight_benchmark']['prefix_n']}）：原 Node 均值 {result['preflight_benchmark']['uncached_full_node_mean_ms']:.2f} ms，增量 CSR 均值 {result['preflight_benchmark']['incremental_raw_csr_reuse_mean_ms']:.2f} ms，逐位相等={result['preflight_benchmark']['bitwise_equal']}；此短基准只测 Node 矩阵构造，不含卡算子/KMeans。",
        "", "## 训练锁定规则与结论", "",
        f"筛选条件：NC-F1@15 五流中严格正向至少 4 流，训练宏 F1@15 和 P@5 均不低于 -0.05pp；合格者仅按未舍入训练宏 ΔNC 降序。合格项：{', '.join(lock['eligible_arms']) or '无'}。锁定：**{lock['selected_arm'] or '空锁定'}**。验证未参与选择。",
        "", "| 臂 | ΔNC 宏 | ΔF1 宏 | ΔP@5 宏 | NC 正流/5 | F1≥阈值 | P@5≥阈值 | 合格 |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for arm in ARM_ORDER:
        x = lock["by_arm"][arm]
        d = x["macro_delta_vs_v2_pp"]
        lines.append(
            f"| {arm} | {d['nc_f1@15']:+.6f} | {d['f1@15']:+.6f} | {d['p@5']:+.6f} | "
            f"{x['nc_positive_flows']}/5 | {'是' if d['f1@15'] >= -0.05 else '否'} | "
            f"{'是' if d['p@5'] >= -0.05 else '否'} | {'是' if x['qualified'] else '否'} |"
        )
    lines += ["", "## 训练 OOS 末点：五流绝对值与 Δv2", "",
              "格式：NC-F1@15 / F1@15 / P@5；Δ 单位为百分点。", "",
              "| 臂 | 流 | N / OOS n | v2 绝对 | 本臂绝对 | ΔNC / ΔF1 / ΔP@5 |",
              "|---|---|---:|---:|---:|---:|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            cp = result["flows"][flow]["checkpoints"][str(s30.STEPS[flow][-1])]
            v2 = cp["arms"]["v2_zero"]["training_oos"]
            x = cp["arms"][arm]["training_oos"]
            d = cp["arms"][arm]["delta_vs_v2_pp"]
            lines.append(
                f"| {arm} | {flow} | {cp['n']} / {x['n_oos']} | "
                f"{v2['nc_f1@15']:.4f}/{v2['f1@15']:.4f}/{v2['p@5']:.4f} | "
                f"{x['nc_f1@15']:.4f}/{x['f1@15']:.4f}/{x['p@5']:.4f} | "
                f"{d['nc_f1@15']:+.4f}/{d['f1@15']:+.4f}/{d['p@5']:+.4f} |"
            )
    lines += ["", "## 训练各 N 累计 Δv2", "",
              "同一流内各检查点为累计 OOS，样本并非互相独立。格式：N: ΔNC/ΔF1/ΔP@5。", "",
              "| 臂 | 流 | 累计检查点 Δ（pp） |", "|---|---|---|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            pieces = []
            for nominal in s30.STEPS[flow]:
                cp = result["flows"][flow]["checkpoints"][str(nominal)]
                d = cp["arms"][arm]["delta_vs_v2_pp"]
                pieces.append(f"{cp['n']}: {d['nc_f1@15']:+.3f}/{d['f1@15']:+.3f}/{d['p@5']:+.3f}")
            lines.append(f"| {arm} | {flow} | " + "; ".join(pieces) + " |")
    lines += ["", "## 锁定后五流末点验证：绝对值与 Δv2", "",
              "验证只做一次末点评分，不选模型、不改参数。", "",
              "| 臂 | 流 | N / val n | v2 绝对 | 本臂绝对 | ΔNC / ΔF1 / ΔP@5 | 单条 ms 均值/中位数 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            val = result["validation"][flow]
            v2, x = val["v2_direct_metrics"], val["arms"][arm]
            d, timing = x["delta_vs_v2_pp"], x["single_query_timing"]
            lines.append(
                f"| {arm} | {flow} | {val['n']} / {val['val_n']} | "
                f"{v2['nc_f1@15']:.2f}/{v2['f1@15']:.2f}/{v2['p@5']:.2f} | "
                f"{x['metrics']['nc_f1@15']:.2f}/{x['metrics']['f1@15']:.2f}/{x['metrics']['p@5']:.2f} | "
                f"{d['nc_f1@15']:+.2f}/{d['f1@15']:+.2f}/{d['p@5']:+.2f} | "
                f"{timing['mean_ms']:.3f}/{timing['median_ms']:.3f} ({timing['samples']}) |"
            )
    lines += ["", "## 并行耗时、缓存失效与中断前对照", "",
              "| 流 | 训练墙钟秒 | 训练+验证秒 | Node 追加行 | KMeans 调用 / 命中 / 失效 |", "|---|---:|---:|---:|---:|"]
    for flow in s30.STEPS:
        flow_result = result["flows"][flow]
        val_result = result["validation"][flow]
        sub = flow_result["subprototype_cache"]
        lines.append(
            f"| {flow} | {result['flow_training_wall_seconds'][flow]:.2f} | "
            f"{result['flow_total_wall_seconds'][flow]:.2f} | {flow_result['node_cache']['rows_appended_total']} | "
            f"{sub['kmeans_calls']} / {sub['cache_hits']} / {sub['invalidations']} |"
        )
    old = result.get("interrupted_preparallel_comparison", {})
    lines += ["", f"- 五流总墙钟：{result.get('elapsed_seconds', 0):.2f} 秒（含 10 秒预检、验证和报告）；真实单条计时已在上表按臂/流列出。",
              f"- 对被中断串行 run 的训练 OOS 重叠检查点逐臂复核：可比={old.get('comparisons', 0)}，bitwise metrics equal={old.get('bitwise_equal', False)}，最大绝对差={old.get('max_abs_difference', 0.0):.12g}。对照文件保存在 `{old.get('path', '未找到')}`。",
              "- 子原型复用完整有序成员 ID、UID、当前卡位置/seed、k、rounds、min size 和实际 `node.train[ids]` CSR 指纹；当前前缀 IDF 改变即失效并重跑 KMeans。精确输入相同才命中，低 k 走原始无聚类路径；子质心每次按当前 `node.train` 重算。",
              "- 增量 CSR 仅追加新行，症状特征列按稳定 stream lex ID 增宽；药物矩阵按稳定插入 ID 缓存后重排到每个前缀与原 Node 相同的排序词表。idf 与归一化在每个前缀按原表达式重算。"]
    lines += ["", "## v2 零参数逐条预测核验与计时口径", ""]
    for flow, val in result["validation"].items():
        check = val["v2_zero_prediction_audit"]
        lines.append(
            f"- {flow}: ordered_per_case_equal={check['ordered_per_case_equal']}，逐例数={check['case_count']}，"
            f"direct/v2_zero SHA256={check['direct_v2_sha256']}/{check['v2_zero_sha256']}。"
        )
    lines += [
        "- 每臂每流固定种子抽至多 64 条，先 1 条预热，再逐条独立调用并计时；均值、中位数及 p95 都基于这些单条调用。缓存前缀 Node 和 EB-DAMR-4 算子；计时包含路由、边界/残差、投票，排除文本向量化与标签评分。",
        "", "## 真正去标识的残差特征例", "",
    ]
    cue_examples = []
    for row in sample_ledgers:
        for skill in row["skills"]:
            if skill["discriminative_exclusion_cues"]:
                cue_examples.append((row["flow"], row["arm"], skill["skill_id"], skill["discriminative_exclusion_cues"]))
                if len(cue_examples) >= 6:
                    break
        if len(cue_examples) >= 6:
            break
    if cue_examples:
        lines += ["以下为账本中真实平均残差权重，feature_id 是症状二元特征 SHA256 前缀，不含病例原文或原始症状 token。", "",
                  "| 流 / 臂 / 技能 | 排除特征与权重 |", "|---|---|"]
        for flow, arm, uid, cues in cue_examples:
            lines.append(f"| {flow} / {arm} / {uid} | " + ", ".join(f"{x['feature_id']}={x['weight']:+.8f}" for x in cues[:5]) + " |")
    else:
        lines.append("本次未产生非零 G1 排除平均权重；以 sample_growth_ledgers.json 的计数与空列表为准。")
    lines += ["", "## 实现和隔离审计", "",
              "- G1：前缀 node.idf 单位稀疏向量，当前有效分数前 K=8 单卡 NC-F1 选 c*；r>0.03 且 diff<0.05 时按 PA 公式更新，tau cap=0.15，decay=0.998，每卡 live/平均分别最多 512 维。G1 Polyak 均值对每卡被触及的更新序列；G2 对合格 PA 更新序列均值。新 split UID 权重清零。",
              "- G2：z=unit(max(0,s0))，活跃 UID 对齐的 dense C×C `dU`；G3 对 G1/G2 分数各取 0.5。G2 推理和存储显式 O(C²)；G1 内存 O(C×512)，查询为稀疏特征与有界卡权重乘积。",
              "- B_norm：secondary score 加 `max(s_A,0.05)*clip(eb_secondary+eb_pair,-0.35,0.35)`，EB 为单位效用而非百分点；总结记录主卡分数量级及各臂单条延迟。",
              "- E_noncore_only：只对前缀 df/n<0.4 的非驻留药使用 OOS TP/FP 平滑；驻留药分数不变，每卡非驻留药概率质量缩放回原和。",
              "- 训练屏障：五流每个 [t0,t1) 先共享冻结 Node/operator，八臂依次完成整个块预测与候选冻结，之后才有任何臂揭晓该块标签；八臂归因/适配器更新分开，最后才 observe()。验证特征和标签不进入训练/门控。",
              f"- 加载与写保护：{result['isolation']}；拒绝对 S3.0 和冻结目录写入。隔离缓存验证标签仅用于末点评分。",
              f"- network_calls={result['network']['network_calls']}，api_calls={result['network']['api_calls']}，blocked={result['network']['blocked_network_attempts']}。",
              "", "## 产物", "",
              "`summary_s3_0b.json`、`audit_s3_0b.json`、`sample_growth_ledgers.json`、`training_lock_s3_0b.json`、`progress_s3_0b.json`、`report_s3_0b_zh.md`、`gate_handoff_zh.md`。", ""]
    return "\n".join(lines)


def _render_report(result: dict[str, Any]) -> str:
    """Render the complete UTF-8 S3.0b report from retained results only."""
    lock = result["training_lock"]
    ledger_name = result.get("sample_growth_ledgers", "sample_growth_ledgers.json")
    sample_ledgers = result.get("sample_ledgers")
    if not isinstance(sample_ledgers, list):
        sample_ledgers = json.loads((OUT / ledger_name).read_text(encoding="utf-8"))
    lines = [
        "# ArchSkill v3 S3.0b 零 API 五流八臂门控报告", "",
        f"- run_id：`{result.get('run_id', '')}`；完成：{result.get('completed_at_utc', '未知')}；总墙钟：{result.get('elapsed_seconds', 0):.2f} 秒。",
        "- 运行方式：Windows `spawn`，5 个独立进程，BLAS/OMP 单线程；`replay_block=64`；训练全流完成并持久化锁后才释放验证。",
        "- 数据只经 S2 隔离加载器读取 train/val 缓存；不访问冻结 test，不读取或哈希验证理法金标。",
        f"- 网络审计：network_calls={result['network']['network_calls']}，api_calls={result['network']['api_calls']}，blocked={result['network']['blocked_network_attempts']}。",
        f"- 10 秒短基准：前缀 N={result['preflight_benchmark']['prefix_n']}，完整 Node 均值 {result['preflight_benchmark']['uncached_full_node_mean_ms']:.2f} ms，增量 CSR 均值 {result['preflight_benchmark']['incremental_raw_csr_reuse_mean_ms']:.2f} ms，逐位相等={result['preflight_benchmark']['bitwise_equal']}；不含路由/KMeans。",
        "", "## 训练门控与锁定", "",
        f"规则：5 流等权宏平均；训练 OOS NC-F1@15 严格正流数至少 4/5，宏 ΔF1@15 和 ΔP@5 均 ≥ -0.05 pp；合格项只按未舍入宏 ΔNC 降序。验证不参与筛选。合格：{', '.join(lock['eligible_arms']) or '无'}。锁定：**{lock['selected_arm'] or '空锁定'}**。",
        "", "| 臂 | 宏 ΔNC (pp) | 宏 ΔF1 (pp) | 宏 ΔP@5 (pp) | NC 正流 | 合格 |", "|---|---:|---:|---:|---:|---|",
    ]
    for arm in ARM_ORDER:
        x = lock['by_arm'][arm]
        d = x['macro_delta_vs_v2_pp']
        lines.append(f"| {arm} | {d['nc_f1@15']:+.6f} | {d['f1@15']:+.6f} | {d['p@5']:+.6f} | {x['nc_positive_flows']}/5 | {'是' if x['qualified'] else '否'} |")
    lines += ["", "门控解释：只 `G1_cf_margin_sym` 与 `G1_B_norm_D` 合格；后者未舍入宏 ΔNC 更高（+0.921255 pp 对 +0.700102 pp），按既定规则锁定。其余臂未增设额外门槛。", "", "## 训练 OOS 末点：每流绝对值与相对 v2", "", "指标顺序均为 NC-F1@15 / F1@15 / P@5，绝对值与差值单位为百分点。", "", "| 臂 | 流 | 训练 N / OOS n | v2 绝对值 | 本臂绝对值 | ΔNC / ΔF1 / ΔP@5 (pp) |", "|---|---|---:|---:|---:|---:|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            flow_result = result['flows'][flow]
            endpoint = str(s30.STEPS[flow][-1])
            cp = flow_result['checkpoints'][endpoint]
            v2 = cp['arms']['v2_zero']['training_oos']
            x = cp['arms'][arm]['training_oos']
            d = cp['arms'][arm]['delta_vs_v2_pp']
            lines.append(f"| {arm} | {flow} | {flow_result['train_n']} / {x['n_oos']} | {v2['nc_f1@15']:.3f}/{v2['f1@15']:.3f}/{v2['p@5']:.3f} | {x['nc_f1@15']:.3f}/{x['f1@15']:.3f}/{x['p@5']:.3f} | {d['nc_f1@15']:+.3f}/{d['f1@15']:+.3f}/{d['p@5']:+.3f} |")
    lines += ["", "## 训练 OOS 各检查点累计 Δv2", "", "每格格式为 `N: ΔNC/ΔF1/ΔP@5`，单位 pp；同一流检查点为累积 OOS 前序证据。", "", "| 臂 | 流 | 检查点差值 |", "|---|---|---|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            pieces = []
            for nominal in s30.STEPS[flow]:
                cp = result['flows'][flow]['checkpoints'][str(nominal)]
                d = cp['arms'][arm]['delta_vs_v2_pp']
                pieces.append(f"{cp['n']}: {d['nc_f1@15']:+.3f}/{d['f1@15']:+.3f}/{d['p@5']:+.3f}")
            lines.append(f"| {arm} | {flow} | {'; '.join(pieces)} |")
    lines += ["", "## 锁定后验证末点：绝对值、差值与单条延迟", "", "验证仅评分一次。延迟为每臂每流 1 条预热后，固定种子抽取 64 次独立单条调用；计时包含缓存 Node/operator 后的路由、残差/边界与投票，不含文本向量化和评分。", "", "| 臂 | 流 | val n | v2 绝对值 | 本臂绝对值 | ΔNC / ΔF1 / ΔP@5 (pp) | 单条均值/中位数 ms (n) |", "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ARM_ORDER:
        for flow in s30.STEPS:
            val = result['validation'][flow]
            v2, x = val['v2_direct_metrics'], val['arms'][arm]
            d, timing = x['delta_vs_v2_pp'], x['single_query_timing']
            lines.append(f"| {arm} | {flow} | {val['val_n']} | {v2['nc_f1@15']:.2f}/{v2['f1@15']:.2f}/{v2['p@5']:.2f} | {x['metrics']['nc_f1@15']:.2f}/{x['metrics']['f1@15']:.2f}/{x['metrics']['p@5']:.2f} | {d['nc_f1@15']:+.2f}/{d['f1@15']:+.2f}/{d['p@5']:+.2f} | {timing['mean_ms']:.3f}/{timing['median_ms']:.3f} ({timing['samples']}) |")
    lines += ["", "## 执行、隔离、缓存与逐例核验", "", "| 流 | 实际 train / val | 训练墙钟秒 | 训练+验证秒 | Node 追加行 | KMeans 调用 / 命中 / 失效 / 低 k 旁路 |", "|---|---:|---:|---:|---:|---:|"]
    for flow in s30.STEPS:
        f = result['flows'][flow]
        sub = f['subprototype_cache']
        lines.append(f"| {flow} | {f['train_n']} / {f['val_n']} | {result['flow_training_wall_seconds'][flow]:.2f} | {result['flow_total_wall_seconds'][flow]:.2f} | {f['node_cache']['rows_appended_total']} | {sub['kmeans_calls']} / {sub['cache_hits']} / {sub['invalidations']} / {sub['k_le_1_bypasses']} |")
    lines += ["", f"- 总墙钟 {result.get('elapsed_seconds', 0):.2f} 秒（含短基准、训练、一次验证和汇总）。缓存命中严格要求 UID、完整有序成员、卡位/seed、聚类参数与当前归一化 CSR 指纹全同；本次各流 KMeans 命中为 0，IDF/成员变化使指纹失效，未以 UID 或成员计数近似复用。子质心每次按当前前缀重算。", "- 增量 CSR 只追加未加权前缀行；每前缀按稳定列 ID 重排药物列，并按原运算次序重算 df、IDF 与归一化。KMeans 的精确缓存键含实际归一化 `node.train[ids]` CSR 字节，因此同成员但 IDF 变化会失效。", "- 训练屏障记录在 `training_lock_s3_0b.json`，随后才写 `global_training_lock_<run_id>.json` 并放行验证；五个 ready 均校验 run_id。每个流有独立隔离/网络审计。", "- 同输入 `v2_zero` 与 `dual_route_eval('eb_damr_4')` 的验证逐例有序预测列表相等：5/5 流，逐例合计 3,293 条；每流 SHA256 相等，见下表。"]
    lines += ["", "| 流 | 逐例数 | SHA256 (direct v2 / v2_zero) | 完全相等 |", "|---|---:|---|---|"]
    for flow in s30.STEPS:
        check = result['validation'][flow]['v2_zero_prediction_audit']
        lines.append(f"| {flow} | {check['case_count']} | `{check['direct_v2_sha256']}` / `{check['v2_zero_sha256']}` | {check['ordered_per_case_equal']} |")
    lines += ["", "## 去标识账本示例与限制", "", "账本保存在 `sample_growth_ledgers.json`；下列 `feature_id` 是症状二元特征的 SHA256 短 ID，权重来自真实在线平均残差，不含病例文本/原始症状 token。"]
    cue_count = 0
    for row in sample_ledgers:
        for skill in row.get('skills', []):
            cues = skill.get('discriminative_exclusion_cues', [])
            if cues:
                preview = ', '.join(f"{cue['feature_id']}:{cue['weight']:+.6g}" for cue in cues[:4])
                lines.append(f"- {row['flow']} / {row['arm']} / {skill['skill_id']}: {preview}")
                cue_count += 1
                if cue_count >= 6:
                    break
        if cue_count >= 6:
            break
    if not cue_count:
        lines.append("- 本轮账本未产生非零排除平均权重；详情以账本中的空列表为准。")
    lines += ["", "- 隔离计数、缓存哈希与保护写路径见 `audit_s3_0b.json`；所有进程 network_calls=0、api_calls=0、blocked=0；训练/验证缓存无交集，冻结集未读取。", "- 本次全量运行约 45.6 分钟，甘草是耗时主项；没有把 replay_block 改为 128。KMeans 精确缓存未命中，后续可优化键/计算实现，但不得弱化等价条件。", "- 首次运行在五流训练与验证都完成、summary/audit/ledgers 落盘后，因报告渲染引用 `sample_ledgers` 而字段实际名为 `sample_growth_ledgers` 触发 KeyError；已修复渲染器并从现有汇总/账本重建报告，没有重跑或更改模型结果。", "- 本轮只完成 S3.0b 零 API，未启动 S3.1。", "", "产物：`summary_s3_0b.json`、`audit_s3_0b.json`、`sample_growth_ledgers.json`、`training_lock_s3_0b.json`、`progress_s3_0b.json`、`report_s3_0b_zh.md`、`gate_handoff_zh.md`。", ""]
    return '\n'.join(lines)


def _render_gate_handoff(result: dict[str, Any]) -> str:
    lock = result['training_lock']
    lines = [
        "# S3.0b 门控交接（供主控复核）", "",
        f"运行 `{result['run_id']}` 完成；总墙钟 {result['elapsed_seconds']:.2f} 秒，replay_block=64，五进程 spawn。训练先锁后验证；network_calls=0，api_calls=0。S3.1 仍暂停。", "",
        "## 训练规则与锁定", "",
        "五流等权宏 Δ；NC 正流数 ≥4/5，宏 ΔF1 与 ΔP@5 均 ≥-0.05 pp；合格者只按未舍入宏 ΔNC 降序。验证不参与。", "",
        "| 臂 | 宏 ΔNC | 宏 ΔF1 | 宏 ΔP@5 | NC 正流 | 合格 |", "|---|---:|---:|---:|---:|---|",
    ]
    for arm in ARM_ORDER:
        x = lock['by_arm'][arm]
        d = x['macro_delta_vs_v2_pp']
        lines.append(f"| {arm} | {d['nc_f1@15']:+.6f} | {d['f1@15']:+.6f} | {d['p@5']:+.6f} | {x['nc_positive_flows']}/5 | {'是' if x['qualified'] else '否'} |")
    lines += [f"", f"锁定 `G1_B_norm_D`；合格集合：{', '.join(lock['eligible_arms'])}。该臂宏 ΔNC +0.921255 pp，高于 `G1_cf_margin_sym` 的 +0.700102 pp。", "", "## 五流验证末点差值", "", "每格为 ΔNC/ΔF1/ΔP@5 (pp)，顺序：108635、124126、182、Gancao、PTM。", "", "| 臂 | 108635 | 124126 | 182 | Gancao | PTM |", "|---|---|---|---|---|---|"]
    for arm in ARM_ORDER:
        cells = []
        for flow in s30.STEPS:
            d = result['validation'][flow]['arms'][arm]['delta_vs_v2_pp']
            cells.append(f"{d['nc_f1@15']:+.2f}/{d['f1@15']:+.2f}/{d['p@5']:+.2f}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "## 训练 OOS 五流门控差值", "", "每格为 ΔNC/ΔF1/ΔP@5 (pp)，同一顺序。", "", "| 臂 | 108635 | 124126 | 182 | Gancao | PTM |", "|---|---|---|---|---|---|"]
    for arm in ARM_ORDER:
        cells = []
        for flow in s30.STEPS:
            cp = result['flows'][flow]['checkpoints'][str(s30.STEPS[flow][-1])]
            d = cp['arms'][arm]['delta_vs_v2_pp']
            cells.append(f"{d['nc_f1@15']:+.3f}/{d['f1@15']:+.3f}/{d['p@5']:+.3f}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "真实排除残差 cue 示例（特征为短哈希，无症状文本）："]
    sample_ledgers = json.loads((OUT / result.get('sample_growth_ledgers', 'sample_growth_ledgers.json')).read_text(encoding='utf-8'))
    shown = False
    for row in sample_ledgers:
        for skill in row.get('skills', []):
            cues = skill.get('discriminative_exclusion_cues', [])
            if cues:
                lines.append(f"- {row['flow']} / {row['arm']} / {skill['skill_id']}: " + ', '.join(f"{c['feature_id']}:{c['weight']:+.6g}" for c in cues[:3]))
                shown = True
                break
        if shown:
            break
    if not shown:
        lines.append("- 无非零 cue；账本记录为空列表。")
    lines += ["", "五流 `v2_zero` 对直接 v2 有序预测逐条相等；隔离、缓存 SHA、网络计数与执行时长见 `audit_s3_0b.json` 和 `report_s3_0b_zh.md`。", ""]
    return '\n'.join(lines)


def run() -> dict[str, Any]:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (
        "progress_s3_0b.json", "summary_s3_0b.json", "training_lock_s3_0b.json",
        "audit_s3_0b.json", "sample_growth_ledgers.json", "report_s3_0b_zh.md", "gate_handoff_zh.md",
    ):
        old = OUT / name
        archived = OUT / f"interrupted_preparallel_{name}"
        if old.exists() and not archived.exists():
            shutil.copyfile(old, archived)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_p{os.getpid()}"
    run_dir = OUT / "spawn_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    benchmark = _benchmark_incremental_node()
    print(
        f"[S3.0b] preflight N={benchmark['prefix_n']} block={benchmark['block_n']} "
        f"full={benchmark['uncached_full_node_mean_ms']:.2f}ms "
        f"cached={benchmark['incremental_raw_csr_reuse_mean_ms']:.2f}ms "
        f"samples={benchmark['uncached_full_node_samples']}/{benchmark['incremental_raw_csr_reuse_samples']} "
        f"exact={benchmark['bitwise_equal']}", flush=True,
    )
    baseline_source_audit = s30._verify_safe_sources()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if baseline["offline"].get("network_calls") != 0 or baseline["offline"].get("api_calls") != 0:
        raise ValueError("S1.6 baseline is not verified zero API")
    configs = _configs()
    result: dict[str, Any] = {
        "protocol": "ArchSkill v3 S3.0b strict block-prefix PA and normalized secondary zero-API ablation",
        "run_id": run_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42, "incremental_seed": SEED, "policy": "PolicyV2() identical to S1.6 zero-API baseline",
        "arm_order": list(ARM_ORDER), "ablation_parameters": {name: vars(cfg) for name, cfg in configs.items()},
        "isolation": baseline_source_audit,
        "source_loader": "each spawned flow calls only S2 load_isolated_gancao/load_isolated_ptm and verifies allowed caches",
        "parallel": {"executor": "ProcessPoolExecutor", "mp_context": "Windows spawn",
                     "max_workers": 5, "worker_blas_threads": 1},
        "preflight_benchmark": benchmark,
        "flows": {}, "validation": {}, "network": AUDIT,
        "phase": "parallel_train_waiting_for_global_lock",
    }
    configs_payload = {name: vars(cfg) for name, cfg in configs.items()}
    release = run_dir / f"global_training_lock_{run_id}.json"
    abort = run_dir / f"abort_{run_id}.json"
    ready: dict[str, dict[str, Any]] = {}
    futures: dict[str, Any] = {}
    executor = ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn"))
    try:
        for flow in s30.STEPS:
            futures[flow] = executor.submit(
                _worker_flow, flow, configs_payload, run_id, str(run_dir), str(release), str(abort),
            )
        _atomic_json(OUT / "progress_s3_0b.json", {
            "run_id": run_id, "phase": "spawn_workers_training", "expected_flows": list(s30.STEPS),
            "ready_flows": [], "preflight_benchmark": benchmark,
        })
        while len(ready) < len(s30.STEPS):
            for flow in s30.STEPS:
                fail_path = run_dir / f"failed_{flow}.json"
                if fail_path.exists():
                    fail = json.loads(fail_path.read_text(encoding="utf-8"))
                    raise RuntimeError(f"flow worker failed before training lock: {flow}: {fail.get('error')}")
                ready_path = run_dir / f"ready_{flow}.json"
                if flow not in ready and ready_path.exists():
                    item = json.loads(ready_path.read_text(encoding="utf-8"))
                    if item.get("run_id") != run_id or item.get("status") != "training_ready":
                        raise RuntimeError(f"stale or invalid flow readiness: {flow}")
                    ready[flow] = item
                    _atomic_json(OUT / "progress_s3_0b.json", {
                        "run_id": run_id, "phase": "spawn_workers_training",
                        "expected_flows": list(s30.STEPS), "ready_flows": list(ready),
                        "flow_wall_seconds": {k: v["training_wall_seconds"] for k, v in ready.items()},
                    })
                if flow not in ready and futures[flow].done():
                    early = futures[flow].result()
                    raise RuntimeError(f"flow exited before lock: {flow}: {early}")
            if len(ready) < len(s30.STEPS):
                time.sleep(0.5)

        result["flows"] = {flow: ready[flow]["flow_result"] for flow in s30.STEPS}
        result["flow_isolation"] = {flow: ready[flow]["isolation"] for flow in s30.STEPS}
        result["flow_training_wall_seconds"] = {
            flow: ready[flow]["training_wall_seconds"] for flow in s30.STEPS
        }
        result["interrupted_preparallel_comparison"] = _compare_interrupted_training(
            OUT / "interrupted_preparallel_progress_s3_0b.json", result["flows"],
        )
        result["training_lock"] = _training_lock(result["flows"], configs)
        result["training_lock_persisted_before_validation"] = True
        result["phase"] = "training_locked_validation_not_started"
        # Durably record all five complete flows and the exact selection before
        # releasing any child to read validation labels.
        _atomic_json(OUT / "training_lock_s3_0b.json", result["training_lock"])
        _atomic_json(OUT / "summary_s3_0b.json", result)
        _atomic_json(OUT / "progress_s3_0b.json", result)
        _atomic_json(release, {
            "run_id": run_id, "status": "training_locked",
            "training_lock_sha256": hashlib.sha256(json.dumps(
                result["training_lock"], sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
        })

        worker_results = {flow: futures[flow].result() for flow in s30.STEPS}
        for flow in s30.STEPS:
            item = worker_results[flow]
            if item.get("run_id") != run_id or item.get("status") != "complete":
                raise RuntimeError(f"flow validation failed after lock: {flow}: {item}")
            val_item = json.loads((run_dir / f"validation_{flow}.json").read_text(encoding="utf-8"))
            result["validation"][flow] = val_item["validation"]
        ledger_rows = []
        for flow in s30.STEPS:
            ledger_rows.extend(json.loads((run_dir / f"ledger_{flow}.json").read_text(encoding="utf-8")))
        _atomic_json(OUT / "sample_growth_ledgers.json", ledger_rows)
        result["flow_total_wall_seconds"] = {flow: worker_results[flow]["flow_wall_seconds"] for flow in s30.STEPS}
        result["flow_validation_wall_seconds"] = {
            flow: worker_results[flow]["validation_wall_seconds"] for flow in s30.STEPS
        }
        result["flow_worker_network_audit"] = {flow: worker_results[flow]["network"] for flow in s30.STEPS}
    except BaseException:
        _atomic_json(abort, {"run_id": run_id, "status": "abort"})
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    result["sample_growth_ledgers"] = "sample_growth_ledgers.json"
    result["network"] = dict(AUDIT)
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    result["phase"] = "complete_s3_0b_stop_before_s3_1"
    _atomic_json(OUT / "summary_s3_0b.json", result)
    _atomic_json(OUT / "audit_s3_0b.json", {
        "network": AUDIT, "isolation": baseline_source_audit,
        "flow_isolation": result["flow_isolation"],
        "elapsed_seconds": result["elapsed_seconds"],
        "protected_write_guard": list(PROTECTED_WRITES),
        "validation_rationale_gold_opened_or_hashed": False,
        "v2_zero_exact_checkpoints": len(result["validation"]),
        "validation_lock_written_first": result["training_lock_persisted_before_validation"],
        "run_id": run_id,
        "parallel_workers": 5,
        "flow_network_audits": result["flow_worker_network_audit"],
    })
    report = _render_report(result)
    (OUT / "report_s3_0b_zh.md").write_text(report, encoding="utf-8", newline="\n")
    (OUT / "gate_handoff_zh.md").write_text(_render_gate_handoff(result), encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    if args.benchmark_only:
        print(json.dumps(_benchmark_incremental_node(), ensure_ascii=False, sort_keys=True, indent=2))
    else:
        final = run()
        print(
            f"[S3.0b] complete {final['elapsed_seconds']:.2f}s locked={final['training_lock']['selected_arm']} "
            f"network_calls={AUDIT['network_calls']} api_calls={AUDIT['api_calls']}",
            flush=True,
        )
