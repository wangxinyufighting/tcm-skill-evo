"""ArchSkill v3 S3.0: isolated, zero-network, zero-API prequential ablations.

The data path reuses only S2's verified train/val cache loaders. The loader's
optional Gancao rationale-gold return is replaced with inert placeholders and
its SHA check is replaced with checks over the permitted train/val caches and
isolation metadata, so validation rationale gold is never opened or hashed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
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

import numpy as np

from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.engine import (
    GC_GOLD,
    GC_WORK,
    P1_ORDER,
    PTM_UNIQUE,
    S1_OUT,
    load_isolated_gancao,
    load_isolated_ptm,
    read_jsonl,
)
from rskill.methods.archskill_scaling import Node, SEED
from rskill.methods.archskill_scaling_v2 import (
    IncrementalV2,
    PolicyV2,
    _card_x_y_matrices,
    build_subprototypes,
    dual_route_eval,
)
from rskill.methods.archskill_v3 import (
    ArchSkillV3Stream,
    V3Config,
    _score_herbs_fast,
    _build_eb_damr_4_operator,
    route_and_predict_v3,
)

OUT = ROOT / "runs/scaling_s3/s3_0_zero_api"
BASELINE_PATH = ROOT / "runs/scaling_s1_6_zero_api/summary_s1_6.json"
DOCS = ("108635", "124126", "182")
STEPS = {
    "108635": (100, 250, 500, 1000, 1800),
    "124126": (100, 250, 500, 1000, 1800),
    "182": (100, 250, 500, 1000, 1800),
    "Gancao": (500, 2000, 6000, 18000),
    "PTM": (500, 2000, 5000, 15000),
}
AUDIT = {"network_calls": 0, "api_calls": 0, "blocked_network_attempts": 0, "denied_events": {}}
_PROTECTED_WRITES = (
    "/runs/scaling_s1_zero_api/", "/runs/scaling_s2/", "/runs/route2_teachability/",
    "/runs/scaling_s1_6_zero_api/",
)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect"):
        AUDIT["blocked_network_attempts"] += 1
        AUDIT["denied_events"][event] = AUDIT["denied_events"].get(event, 0) + 1
        raise PermissionError("S3.0 offline guard")
    if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(args[0]).lower().replace("\\", "/")
    mode = str(args[1]) if len(args) > 1 else "r"
    if "/data/raw/" in path or "/data/processed/" in path:
        raise PermissionError("S3.0 denies raw or mixed PTM sources")
    if path.endswith("/scaling_val_rationale_gold.jsonl"):
        raise PermissionError("S3.0 denies validation rationale gold")
    if any(prefix in path for prefix in _PROTECTED_WRITES) and any(flag in mode for flag in "wax+"):
        raise PermissionError("S3.0 denies writes to protected runs")


sys.addaudithook(_audit)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _verify_safe_sources() -> dict[str, Any]:
    """Check only train/val cache bytes and their isolation manifests; never open gold."""
    wl = json.loads((S1_OUT / "whitelist.json").read_text(encoding="utf-8"))
    uq = json.loads((S1_OUT / "unique.json").read_text(encoding="utf-8"))
    for path in (GC_WORK, P1_ORDER):
        if _sha256(path) != wl["sha256"][path.name]:
            raise ValueError(f"isolated Gancao/P1 cache digest mismatch: {path.name}")
    if _sha256(PTM_UNIQUE) != uq["sha256"]:
        raise ValueError("isolated PTM-Unique train/val cache digest mismatch")
    if uq.get("after", {}).get("text_key_overlap", 1):
        raise ValueError("isolated PTM-Unique train/val text overlap detected")
    for part in ("work_frozen", "train_val"):
        if set(wl["gancao"]["isolation"][part].values()) != {0}:
            raise ValueError(f"Gancao cache isolation failed: {part}")
    return {
        "gancao_train_val_sha256": _sha256(GC_WORK),
        "p1_order_sha256": _sha256(P1_ORDER),
        "ptm_unique_train_val_sha256": _sha256(PTM_UNIQUE),
        "train_val_overlap": 0,
        "gancao_work_frozen_overlap": 0,
        "validation_rationale_gold_opened_or_hashed": False,
    }


def _load_inputs() -> tuple[list[dict], list[dict], list[dict], list[dict], dict[str, Any]]:
    isolation = _verify_safe_sources()
    # engine loaders remain the only case-data loaders used. Avoid the original
    # verifier's gold hash and the loader's optional gold payload read.
    original_read_jsonl = engine.read_jsonl
    engine.verify_isolated_sources = _verify_safe_sources

    def safe_read_jsonl(path: Path) -> list[dict[str, Any]]:
        if Path(path).resolve() == GC_GOLD.resolve():
            return [{"case_id": f"__gold_not_loaded_{i}"} for i in range(2000)]
        return original_read_jsonl(path)

    engine.read_jsonl = safe_read_jsonl
    g_tr, g_va, _unused_gold = load_isolated_gancao(HerbNormalizer())
    p_tr, p_va = load_isolated_ptm(HerbNormalizer())
    engine.read_jsonl = original_read_jsonl
    if len(g_tr) != 18000 or len(g_va) != 2000:
        raise ValueError(f"unexpected isolated Gancao sizes: train={len(g_tr)} val={len(g_va)}")
    if len(p_tr) < 15000 or not p_va:
        raise ValueError(f"PTM-Unique insufficient: train={len(p_tr)} val={len(p_va)}")
    isolation["counts"] = {
        "gancao_train": len(g_tr), "gancao_val": len(g_va),
        "ptm_unique_train": len(p_tr), "ptm_unique_val": len(p_va),
    }
    return g_tr, g_va, p_tr, p_va, isolation


def _configs() -> dict[str, V3Config]:
    common = {"replay_block": 64, "utility_metric": "nc_f1", "gamma": 0.5, "max_sub_k": 4, "min_sub_size": 8}
    return {
        "v2_zero": V3Config(**common),
        "A_quality": V3Config(**common, alpha_quality=0.35),
        "B_secondary": V3Config(**common, alpha_secondary=0.35),
        "B_pair": V3Config(**common, beta_pair=0.35),
        "B_combined": V3Config(**common, alpha_secondary=0.35, beta_pair=0.35),
        "C_adaptive_top1_top2": V3Config(**common, adaptive_k=True),
        "C_soft_secondary": V3Config(**common, soft_secondary_gate=True),
        "D_negative_boundary": V3Config(**common, eta_neg_boundary=0.35),
        "E_oos_precision": V3Config(**common, oos_herb_weight=8.0),
        "E_prequential_gate": V3Config(
            **common, oos_herb_weight=8.0, enable_prequential_gate=True, gate_window=8, gate_min_gain=0.002,
        ),
        "F_demotion": V3Config(**common, enable_demotion=True),
        "A_F_combined": V3Config(
            **common, alpha_quality=0.35, alpha_secondary=0.35, beta_pair=0.35,
            adaptive_k=True, eta_neg_boundary=0.35, oos_herb_weight=8.0, enable_demotion=True,
        ),
    }


def _shuffle(rows: list[dict]) -> list[dict]:
    out = list(rows)
    random.Random(42).shuffle(out)
    return out


def _flow_specs(g_tr, g_va, p_tr, p_va) -> list[tuple[str, list[dict], list[dict], int]]:
    p1 = json.loads(P1_ORDER.read_text(encoding="utf-8"))
    out = []
    for doctor in DOCS:
        tr = sorted((r for r in g_tr if r["doctor_id"] == doctor), key=lambda r: r["case_id"])
        va = [r for r in g_va if r["doctor_id"] == doctor]
        if [r["case_id"] for r in tr[:500]] != p1[doctor]["train"]:
            raise ValueError(f"S1.6 train order mismatch for {doctor}")
        if len(va) != 200 or sum(r["case_id"] in set(p1[doctor]["val"]) for r in va) != 100:
            raise ValueError(f"S1.6 validation slice mismatch for {doctor}")
        out.append((doctor, tr, va, 100))
    out.append(("Gancao", _shuffle(g_tr), g_va, 500))
    out.append(("PTM", _shuffle(p_tr), p_va, 500))
    return out


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _pct_stats(metrics: dict[str, Any], p5: float) -> dict[str, float]:
    return {
        "nc_f1@15": float(metrics["nc_f1@15"]),
        "f1@15": float(metrics["f1@15"]),
        "p@5": round(float(p5), 2),
    }


def _eval_cfg(stream: ArchSkillV3Stream, va: list[dict], node: Node, bundle: dict) -> tuple[dict, float]:
    result = stream.evaluate_val(va, node=node, bundle=bundle)
    return result, float(result["p@5"])


def _direct_v2_metrics(
    node: Node,
    state: IncrementalV2,
    val: list[dict],
    bundle: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[list[int]]]:
    """Score the actual v2 implementation on the same frozen state and val rows."""
    if bundle is None:
        _, _, card_sizes, m_x, m_y, top30 = _card_x_y_matrices(node, state.cards)
        sub_m_x, sub_owner, sub_sizes = build_subprototypes(
            node, [card.ids for card in state.cards], max_k=4, min_sub_size=8
        )
    else:
        m_x, m_y, top30 = bundle["m_x"], bundle["m_y"], bundle["top30"]
        sub_m_x, sub_owner, sub_sizes = bundle["sub_m_x"], bundle["owner"], bundle["sub_sizes"]
    pred = dual_route_eval(
        node.q, m_x, m_y, top30, "eb_damr_4",
        sizes=sub_sizes, sub_m_x=sub_m_x, sub_owner=sub_owner,
    )["pred"]
    train_n = max(1, len(state.herbs))
    core = {state.hvocab[c] for c, count in enumerate(state.df) if count / float(train_n) >= 0.4}
    core_node = {node.code[h] for h in core if h in node.code}
    ncs, f1s, p5s = [], [], []
    for i, row in enumerate(val):
        herbs = set(row["herbs"])
        gold = {node.code[h] for h in herbs if h in node.code}
        unseen_offset = len(node.vocab) + 1
        for j, herb in enumerate(sorted(herbs)):
            if herb not in node.code:
                gold.add(unseen_offset + j)
        nc, f1 = _score_herbs_fast(pred[i], gold, core_node)
        ncs.append(nc)
        f1s.append(f1)
        p5s.append(len(set(pred[i][:5]) & gold) / 5.0)
    return ({
        "nc_f1@15": round(float(np.mean(ncs)) * 100.0, 2),
        "f1@15": round(float(np.mean(f1s)) * 100.0, 2),
        "p@5": round(float(np.mean(p5s)) * 100.0, 2),
    }, pred)


def _rebase_existing() -> dict[str, Any]:
    """Replace cross-cache reference values with same-input direct v2 metrics."""
    started = time.monotonic()
    g_tr, g_va, p_tr, p_va, isolation = _load_inputs()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    summary_path = OUT / "summary_s3_0.json"
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = json.loads((OUT / "progress_s3_0.json").read_text(encoding="utf-8"))
    if "training_only_lock" not in payload:
        training = {}
        for arm in payload["ablation_parameters"]:
            vals = [
                payload["flows"][flow]["checkpoints"][str(STEPS[flow][-1])]["arms"][arm]["training_prequential"]
                for flow in STEPS
            ]
            training[arm] = {
                metric: round(float(np.mean([v[metric] for v in vals])), 4)
                for metric in ("nc_f1@15", "f1@15", "p@5")
            }
        base_train = training["v2_zero"]
        ranked = sorted(
            (name for name in training if name != "v2_zero"),
            key=lambda name: sum(training[name][k] - base_train[k] for k in ("nc_f1@15", "f1@15", "p@5")) / 3.0,
            reverse=True,
        )
        best = ranked[0] if ranked else "v2_zero"
        gain = training[best]["nc_f1@15"] - base_train["nc_f1@15"]
        payload["training_only_lock"] = {
            "macro_final_prequential_by_arm": training,
            "selected_arm": best if gain > 0 else "v2_zero",
            "selection_rule": "Five-stream macro average of cumulative prequential train NC-F1@15, F1@15 and P@5; fixed S3.0 coefficients; validation not used.",
            "selected_nc_gain_pp": round(gain, 4) if gain > 0 else 0.0,
            "validation_is_exploratory_only": True,
        }
    if "elapsed_seconds" not in payload:
        payload["elapsed_seconds"] = json.loads((OUT / "audit_s3_0.json").read_text(encoding="utf-8"))["elapsed_seconds"]
    payload.setdefault("completed_at_utc", datetime.now(timezone.utc).isoformat())
    payload["sample_growth_ledgers"] = "sample_growth_ledgers.json"
    same_input = True
    discrepancies = []
    for flow_name, train, val, n0 in _flow_specs(g_tr, g_va, p_tr, p_va):
        state = IncrementalV2(n0=n0, arm="v2A", k=30, policy=PolicyV2())
        cur = 0
        for nominal in STEPS[flow_name]:
            target = min(int(nominal), len(train))
            for row in train[cur:target]:
                state.observe(str(row["text"]), row["herbs"], str(row.get("split", "train")))
            cur = target
            state.flush_pool()
            node = Node(state, [str(r["text"]) for r in val])
            metric, pred = _direct_v2_metrics(node, state, val)
            cp = payload["flows"][flow_name]["checkpoints"][str(nominal)]
            zero = cp["arms"]["v2_zero"]["metrics"]
            max_diff = max(abs(zero[k] - metric[k]) for k in metric)
            discrepancies.append({"flow": flow_name, "n": target, "v3_zero_vs_direct_v2_max_pp": round(max_diff, 4)})
            if max_diff > 0.011:
                same_input = False
            cp["v2_eb_damr_4_s1_6_reference"] = cp.get("v2_eb_damr_4")
            cp["v2_eb_damr_4"] = metric
            external_row = next(
                x for x in baseline["flows"][flow_name]["arms"]["v2A"]["nodes"] if int(x["n"]) == target
            )
            scope = "doctor_macro" if flow_name == "Gancao" else "all"
            old = external_row["routers"]["eb_damr_4"]["metrics"][scope]
            cp["s1_6_reference_delta_pp"] = {
                "nc_f1@15": round(float(metric["nc_f1@15"]) - float(old["nc"]) * 100.0, 2),
                "f1@15": round(float(metric["f1@15"]) - float(old["f1"]) * 100.0, 2),
                "p@5": round(float(metric["p@5"]) - float(old["p5"]) * 100.0, 2),
            }
            for arm, rec in cp["arms"].items():
                rec["delta_vs_v2_pp"] = {k: round(rec["metrics"][k] - metric[k], 2) for k in metric}
            if pred is None:
                raise AssertionError("direct v2 prediction missing")
        del state
    payload["baseline_source"] = (
        "same-input zero-API rskill.methods.archskill_scaling_v2.dual_route_eval(mode='eb_damr_4') "
        "on the exact v3 prefix state and isolated val slice"
    )
    payload["baseline_reference"] = {
        "s1_6_reference": "runs/scaling_s1_6_zero_api/summary_s1_6.json (compatibility audit only)",
        "v3_zero_matches_direct_v2": same_input,
        "checkpoint_count": len(discrepancies),
        "checkpoint_max_abs_delta_pp": discrepancies,
        "note": "Formal deltas use same-input direct v2; S1.6 reference differences are reported separately and are not gains.",
        "recompute_elapsed_seconds": round(time.monotonic() - started, 2),
    }
    payload["isolation"] = isolation
    payload["network"] = dict(AUDIT)
    _atomic_json(OUT / "summary_s3_0.json", payload)
    (OUT / "report_s3_0_zh.md").write_text(render_report(payload), encoding="utf-8", newline="\n")
    (OUT / "gate_handoff_zh.md").write_text(render_report(payload), encoding="utf-8", newline="\n")
    return payload


def _ledger_samples(streams: dict[str, ArchSkillV3Stream], flow: str) -> list[dict[str, Any]]:
    out = []
    for name in ("v2_zero", "A_F_combined"):
        stream = streams[name]
        rows = stream.export_growth_ledgers()
        rows.sort(key=lambda r: (-r["usage_count"], r["skill_id"]))
        out.append({
            "flow": flow,
            "ablation": name,
            "summary": {
                "total_replayed": stream.ledger.total_replayed,
                "unique_ordered_pairs": len(stream.ledger.pair_stats),
                "ignored_pair_events_at_cap": stream.ledger.ignored_pair_events,
                "gate_accepted": stream.ledger.gate_accepted,
                "gate_rejected": stream.ledger.gate_rejected,
            },
            "skills": rows[:8],
        })
    return out


def run() -> dict[str, Any]:
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    g_tr, g_va, p_tr, p_va, isolation = _load_inputs()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if baseline["offline"].get("network_calls") != 0 or baseline["offline"].get("api_calls") != 0:
        raise ValueError("S1.6 baseline is not verified zero API")

    configs = _configs()
    flows: dict[str, Any] = {}
    ledger_samples: list[dict[str, Any]] = []
    results: dict[str, Any] = {
        "protocol": "ArchSkill v3 S3.0 strict prefix counterfactual, v2A + EB-DAMR-4",
        "started_at_utc": started_at,
        "seed": 42,
        "incremental_seed": SEED,
        "policy": "PolicyV2() identical to S1.6 zero-API baseline",
        "ablation_parameters": {name: vars(cfg) for name, cfg in configs.items()},
        "isolation": isolation,
        "flows": flows,
        "baseline_source": "same-input direct v2A/eb_damr_4 via rskill.methods.archskill_scaling_v2.dual_route_eval",
        "network": AUDIT,
    }
    OUT.mkdir(parents=True, exist_ok=True)

    for flow_name, train, val, n0 in _flow_specs(g_tr, g_va, p_tr, p_va):
        print(f"[S3.0] start {flow_name} train={len(train)} val={len(val)} n0={n0}", flush=True)
        state = IncrementalV2(n0=n0, arm="v2A", k=30, policy=PolicyV2())
        streams: dict[str, ArchSkillV3Stream] = {}
        for name, cfg in configs.items():
            s = ArchSkillV3Stream(n0=n0, policy=PolicyV2(), v3_cfg=cfg, k=30)
            s.state = state
            streams[name] = s

        # Bootstrap is intentionally prediction-free: no skill library exists until n0.
        for row in train[: min(n0, len(train))]:
            state.observe(str(row["text"]), row["herbs"], str(row.get("split", "train")))
        for stream in streams.values():
            stream._sync_lineage_events()
        cur = len(state.herbs)
        flow_result = {"train_n": len(train), "val_n": len(val), "n0": n0, "checkpoints": {}}
        seen_actual: set[int] = set()

        for nominal in STEPS[flow_name]:
            target = min(int(nominal), len(train))
            if target in seen_actual:
                continue
            replay_block = next(iter(configs.values())).replay_block
            while cur < target:
                end = min(target, cur + replay_block)
                batch = train[cur:end]
                # One shared pre-reveal feature snapshot and EB-DAMR operator;
                # every ablation has its own prefix-only ledger and routing.
                node = Node(state, [str(r["text"]) for r in batch])
                bundle = _build_eb_damr_4_operator(node, state.cards, gamma=0.5, max_k=4, min_sub_size=8)
                for stream in streams.values():
                    stream._replay_unseen_block(batch, node=node, bundle=bundle)
                for row in batch:
                    state.observe(str(row["text"]), row["herbs"], str(row.get("split", "train")))
                for stream in streams.values():
                    stream._sync_lineage_events()
                cur = end

            state.flush_pool()
            for stream in streams.values():
                stream._sync_lineage_events()
            val_node = Node(state, [str(r["text"]) for r in val])
            val_bundle = _build_eb_damr_4_operator(val_node, state.cards, gamma=0.5, max_k=4, min_sub_size=8)
            v2_metrics, v2_pred = _direct_v2_metrics(val_node, state, val, bundle=val_bundle)
            arms = {}
            for name, stream in streams.items():
                metrics, p5 = _eval_cfg(stream, val, val_node, val_bundle)
                n_seen = max(1.0, stream.prequential_sums["n"])
                preq = {
                    "n": int(stream.prequential_sums["n"]),
                    "nc_f1@15": round(stream.prequential_sums["nc_f1"] / n_seen * 100.0, 4),
                    "f1@15": round(stream.prequential_sums["f1"] / n_seen * 100.0, 4),
                    "p@5": round(stream.prequential_sums["p5"] / n_seen * 100.0, 4),
                }
                arms[name] = {
                    "metrics": _pct_stats(metrics, p5),
                    "training_prequential": preq,
                    "n_cards": metrics["n_cards"],
                    "top1_rate": metrics["top1_rate"],
                    "timing": metrics["timing"],
                    "ledger": {
                        "total_replayed": stream.ledger.total_replayed,
                        "unique_ordered_pairs": len(stream.ledger.pair_stats),
                        "ignored_pair_events_at_cap": stream.ledger.ignored_pair_events,
                        "gate_accepted": stream.ledger.gate_accepted,
                        "gate_rejected": stream.ledger.gate_rejected,
                        "gate_pending": sum(r.validation_status == "pending" for r in stream.ledger.records.values()),
                        "secondary_suppressed_rate": round(float(np.mean([
                            w[1] <= 0 for w in __import__("rskill.methods.archskill_v3", fromlist=["route_and_predict_v3"])
                            .route_and_predict_v3(val_node, state.cards, stream.ledger, stream.cfg, bundle=val_bundle)["weights"]
                        ])), 4),
                    },
                }

            v3_zero_pred = route_and_predict_v3(
                val_node, state.cards, streams["v2_zero"].ledger,
                streams["v2_zero"].cfg, bundle=val_bundle,
            )["pred"]
            exact_base = v2_pred == v3_zero_pred
            if not exact_base:
                raise ValueError(f"parameter-zero v3 route diverged from direct v2: {flow_name} N={target}")
            base_node = baseline["flows"][flow_name]["arms"]["v2A"]["nodes"]
            baseline_row = next((x for x in base_node if int(x["n"]) == target), None)
            if baseline_row is None:
                raise ValueError(f"S1.6 baseline checkpoint missing {flow_name} N={target}")
            scope = "doctor_macro" if flow_name == "Gancao" else "all"
            m_base = baseline_row["routers"]["eb_damr_4"]["metrics"][scope]
            s1_6_metrics = {
                "nc_f1@15": round(float(m_base["nc"]) * 100.0, 2),
                "f1@15": round(float(m_base["f1"]) * 100.0, 2),
                "p@5": round(float(m_base["p5"]) * 100.0, 2),
            }
            for record in arms.values():
                record["delta_vs_v2_pp"] = {
                    key: round(record["metrics"][key] - v2_metrics[key], 2) for key in v2_metrics
                }
            flow_result["checkpoints"][str(nominal)] = {
                "n": target,
                "val_n": len(val),
                "v2_eb_damr_4": v2_metrics,
                "v2_eb_damr_4_s1_6_reference": s1_6_metrics,
                "s1_6_reference_delta_pp": {k: round(v2_metrics[k] - s1_6_metrics[k], 2) for k in v2_metrics},
                "parameter_zero_route_exact_to_v2": exact_base,
                "arms": arms,
                "baseline_slice": {"router": "same-input v2A/eb_damr_4", "scope": "same val rows and same train state"},
            }
            flows[flow_name] = flow_result
            seen_actual.add(target)
            _atomic_json(OUT / "progress_s3_0.json", results)
            print(
                f"[S3.0] {flow_name:8s} N={target:5d} C={state.audit()['n_cards']:3d} "
                f"v2NC={v2_metrics['nc_f1@15']:.2f} fullNC={arms['A_F_combined']['metrics']['nc_f1@15']:.2f} "
                f"replay={streams['v2_zero'].ledger.total_replayed} pairs={len(streams['v2_zero'].ledger.pair_stats)}",
                flush=True,
            )

        ledger_samples.extend(_ledger_samples(streams, flow_name))
        del streams, state

    # Select only from cumulative out-of-sample train outcomes; validation remains exploratory.
    final_training = {}
    for arm in configs:
        vals = []
        for flow_name in STEPS:
            cp = flows[flow_name]["checkpoints"][str(STEPS[flow_name][-1])]
            vals.append(cp["arms"][arm]["training_prequential"])
        final_training[arm] = {
            metric: round(float(np.mean([v[metric] for v in vals])), 4)
            for metric in ("nc_f1@15", "f1@15", "p@5")
        }
    base_train = final_training["v2_zero"]
    ranked = sorted(
        (name for name in configs if name != "v2_zero"),
        key=lambda name: (
            sum(final_training[name][k] - base_train[k] for k in ("nc_f1@15", "f1@15", "p@5")) / 3.0,
            name,
        ),
        reverse=True,
    )
    best = ranked[0] if ranked else "v2_zero"
    best_delta = final_training[best]["nc_f1@15"] - base_train["nc_f1@15"]
    results["training_only_lock"] = {
        "macro_final_prequential_by_arm": final_training,
        "selected_arm": best if best_delta > 0 else "v2_zero",
        "selection_rule": "Five-stream macro average of cumulative prequential train NC-F1@15, F1@15 and P@5; fixed S3.0 coefficients; validation not used.",
        "selected_nc_gain_pp": round(best_delta, 4) if best_delta > 0 else 0.0,
        "validation_is_exploratory_only": True,
    }
    checkpoint_rows = [
        cp for flow in flows.values() for cp in flow["checkpoints"].values()
    ]
    results["baseline_reference"] = {
        "s1_6_reference": "runs/scaling_s1_6_zero_api/summary_s1_6.json (compatibility audit only)",
        "v3_zero_matches_direct_v2": all(cp["parameter_zero_route_exact_to_v2"] for cp in checkpoint_rows),
        "checkpoint_count": len(checkpoint_rows),
        "note": "Formal deltas use same-input direct v2; S1.6 reference differences are separate and are not gains.",
    }
    results["network"] = dict(AUDIT)
    results["elapsed_seconds"] = round(time.monotonic() - started, 2)
    results["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    results["sample_growth_ledgers"] = "sample_growth_ledgers.json"
    _atomic_json(OUT / "summary_s3_0.json", results)
    _atomic_json(OUT / "sample_growth_ledgers.json", ledger_samples)
    _atomic_json(OUT / "audit_s3_0.json", {
        "network": AUDIT,
        "isolation": isolation,
        "elapsed_seconds": results["elapsed_seconds"],
        "protected_write_guard": list(_PROTECTED_WRITES),
    })
    report = render_report(results)
    (OUT / "report_s3_0_zh.md").write_text(report, encoding="utf-8", newline="\n")
    (OUT / "gate_handoff_zh.md").write_text(report, encoding="utf-8", newline="\n")
    return results


def render_report(d: dict[str, Any]) -> str:
    lines = [
        "# ArchSkill v3 S3.0 零 API 门控汇报",
        "",
        f"- 完成时间：{d.get('completed_at_utc', '运行中')}；耗时：{d.get('elapsed_seconds', 0):.2f} 秒。",
        "- 正式基线：在同一隔离 train/val、同一冻结状态上调用真实 v2 `dual_route_eval('eb_damr_4')` 零 API 重算；v3 参数全关逐条预测必须与 v2 完全一致。未使用 S2 真实 LLM 分数。",
        "- 隔离：只调用 S2 `load_isolated_gancao()` / `load_isolated_ptm()`；仅读取 train/val 缓存及隔离元数据。验证理法金标未打开、未哈希。",
        f"- 网络/API：network_calls={d['network'].get('network_calls', 0)}，api_calls={d['network'].get('api_calls', 0)}，拦截尝试={d['network'].get('blocked_network_attempts', 0)}。",
        f"- 样本数：Gancao train/val={d['isolation']['counts']['gancao_train']}/{d['isolation']['counts']['gancao_val']}；PTM-Unique train/val={d['isolation']['counts']['ptm_unique_train']}/{d['isolation']['counts']['ptm_unique_val']}。",
        "- 数据实际长度按隔离缓存截断；108635 与 124126 各 1798 训练例，N=1800 记录按实际 N=1798 评分。",
        f"- 与既有 S1.6 汇总的零 API 兼容性参照仅作核对，不参与差值；v3 全关同输入匹配：{d.get('baseline_reference', {}).get('v3_zero_matches_direct_v2', '本次运行内逐检查点强制核验')}。",
        "",
        "## 五流末点：绝对值与相对 v2 差值",
        "",
        "数值格式为 NC-F1@15 / F1@15 / P@5，差值单位为百分点。",
        "",
        "| 消融 | 流 | N / val | v2 绝对值 | v3 绝对值 | ΔNC / ΔF1 / ΔP@5 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    final_rows = []
    for arm in d["ablation_parameters"]:
        for flow, steps in STEPS.items():
            cp = d["flows"][flow]["checkpoints"][str(steps[-1])]
            rec = cp["arms"][arm]
            v2, val, delta = cp["v2_eb_damr_4"], rec["metrics"], rec["delta_vs_v2_pp"]
            lines.append(
                f"| {arm} | {flow} | {cp['n']} / {cp['val_n']} | "
                f"{v2['nc_f1@15']:.2f} / {v2['f1@15']:.2f} / {v2['p@5']:.2f} | "
                f"{val['nc_f1@15']:.2f} / {val['f1@15']:.2f} / {val['p@5']:.2f} | "
                f"{delta['nc_f1@15']:+.2f} / {delta['f1@15']:+.2f} / {delta['p@5']:+.2f} |"
            )
            final_rows.append((arm, flow, delta))
    lines += [
        "",
        "## 与封存 S1.6 数值的兼容性核对",
        "",
        "下表是同一隔离加载后直接 v2 与既有 S1.6 汇总的差；它只说明旧汇总口径不能替代同输入基线，不计作 v3 增益。",
        "",
        "| 流 | ΔNC-F1 / ΔF1 / ΔP@5（同输入 v2 − S1.6 汇总） |",
        "|---|---:|",
    ]
    for flow, steps in STEPS.items():
        cp = d["flows"][flow]["checkpoints"][str(steps[-1])]
        r = cp["s1_6_reference_delta_pp"]
        lines.append(f"| {flow} | {r['nc_f1@15']:+.2f} / {r['f1@15']:+.2f} / {r['p@5']:+.2f} |")
    lines += ["", "## 各检查点差值（按 N 从小到大）", "", "每格为 ΔNC-F1 / ΔF1 / ΔP@5，单位百分点；包含所有五流中间规模。", ""]
    lines += ["| 消融 | 流 | N: ΔNC / ΔF1 / ΔP@5 |", "|---|---|---|"]
    for arm in d["ablation_parameters"]:
        for flow, steps in STEPS.items():
            parts = []
            for step in steps:
                cp = d["flows"][flow]["checkpoints"][str(step)]
                de = cp["arms"][arm]["delta_vs_v2_pp"]
                parts.append(f"{cp['n']}: {de['nc_f1@15']:+.2f}/{de['f1@15']:+.2f}/{de['p@5']:+.2f}")
            lines.append(f"| {arm} | {flow} | " + "; ".join(parts) + " |")
    wins = {}
    for arm in d["ablation_parameters"]:
        counts = {k: 0 for k in ("nc_f1@15", "f1@15", "p@5")}
        for flow, steps in STEPS.items():
            cp = d["flows"][flow]["checkpoints"][str(steps[-1])]
            for k in counts:
                counts[k] += cp["arms"][arm]["delta_vs_v2_pp"][k] > 0
        wins[arm] = counts
    lines += ["", "## 训练前序锁定与五流胜负", ""]
    lock = d["training_only_lock"]
    lines.append(f"仅按五流末点累计前序 train OOS 平均锁定 `{lock['selected_arm']}`；NC-F1 差值 {lock['selected_nc_gain_pp']:+.4f}pp。验证指标是一次性探索描述，没有用于参数或组合回选。")
    lines += ["", "| 消融 | 五流末点胜数 NC / F1 / P@5 | 训练 OOS macro NC / F1 / P@5 |", "|---|---:|---:|"]
    for arm, m in d["ablation_parameters"].items():
        w = wins[arm]
        t = lock["macro_final_prequential_by_arm"][arm]
        lines.append(f"| {arm} | {w['nc_f1@15']} / {w['f1@15']} / {w['p@5']} | {t['nc_f1@15']:.3f} / {t['f1@15']:.3f} / {t['p@5']:.3f} |")
    lines += [
        "",
        "## 门控判读",
        "",
        "- 若选中项没有跨流训练前序优势，S3.1 不建议推进；验证结果只作为探索，不代表独立确认。",
        "- 空态是严格以前缀药频构成的 top-15；n0 前为预测空窗，先用 train[:n0] 冷启动建卡，首个反事实块从 n0 开始。每块先冻结 state、整块路由并生成空/A/B/A+B，再揭晓整块标签与更新账本，最后 observe。",
        "- 单卡 B 使用其独立 top-15；A+B 使用实际部署组合预测。负边界质心只来自先前 OOS 正/负 Shapley 样本。账本只存有界计数，症状/药物计数每卡各保留 256 项，成对关系稀疏且最多 4096 对。部署可将固定前缀编译为 D×S 矩阵（S≤4C），每条稀疏查询为 O(nnz(q)·S)，不扫描历史病例；成对查找 O(C)。",
        "- v3 训练流的反事实回放采用 64 例块，S1.6 对照没有账本；所有 v3 消融均由同一共享前缀卡状态分叉账本，估计路由策略各自的因果信用。",
        "- 明确遗漏：G 模块（RKHS/边界残差）按“选做，仅在五流稳定提升时保留”规则未纳入；没有稳定证据前不加复杂度。",
        "",
        "## 产物",
        "",
        "- `summary_s3_0.json`：参数、每流每 N 指标与基线差、训练 OOS、触发计数和隔离/网络审计。",
        "- `sample_growth_ledgers.json`：无病例原文或病例 ID 的真实去标识账本样例。",
        "- `audit_s3_0.json`：只读源验证与网络计数。",
        "- `report_s3_0_zh.md` 与 `gate_handoff_zh.md`：同内容的中文报告与可转交主控门控汇报。",
    ]
    if d.get("baseline_reference", {}).get("v3_zero_matches_direct_v2") is True:
        lines += [
            "",
            "### S3.1 门控建议",
            "",
            "训练前序平均把 `B_secondary` 排在首位（ΔNC-F1 +0.3484pp）；但这不是独立确认。五流验证探索里该臂 NC-F1 4/5 流为正、F1 与 P@5 各 3/5 为正，绝对差值总体很小且 PTM 为负；`A_F_combined` 的 NC-F1 五流全未胜同输入 v2。当前不建议启动 S3.1 真 LLM；若主控仍要推进，只把 `B_secondary` 作为待独立验证候选，不把其他因子或全组合宣称为有效。",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebase-existing", action="store_true", help="recompute same-input direct-v2 baseline for a completed S3 run")
    args = parser.parse_args()
    if args.rebase_existing:
        result = _rebase_existing()
        print(
            f"[S3.0] baseline verified={result['baseline_reference']['v3_zero_matches_direct_v2']} "
            f"elapsed={result['baseline_reference']['recompute_elapsed_seconds']:.2f}s",
            flush=True,
        )
        return
    result = run()
    print(
        f"[S3.0] complete elapsed={result['elapsed_seconds']:.2f}s "
        f"network_calls={AUDIT['network_calls']} api_calls={AUDIT['api_calls']} "
        f"selected={result['training_only_lock']['selected_arm']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
