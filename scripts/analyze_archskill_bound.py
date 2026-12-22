#!/usr/bin/env python3
"""Run the zero-API ArchSkill v5 prototype-card decision experiment.

Only the approved 1,800-case cache, the three named train500 d0 files, and the
six explicitly named P1 validation baselines are read. All derived files stay
under runs/archskill_v5_bound/; no raw data fallback exists.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from rskill.data import HerbNormalizer
from rskill.methods.archskill import (
    BUDGETS,
    C_GRID,
    DOCTORS,
    FUSIONS,
    N_GRID,
    ROUTES,
    SEED,
    TOP_K,
    FoldSpace,
    fit_text_space,
    PrototypeModel,
    apply_rule_scores,
    build_rule_candidates,
    card_score_map,
    card_suppress_union,
    clip_context,
    cue_reference,
    render_context,
    rule_key,
    strict_clauses,
    d0_score_map,
    estimate_tokens,
    file_digest,
    fit_prototype_model,
    json_text,
    metrics,
    objective_value,
    ranked_prediction,
    select_rules,
    serialize_card,
    serialize_rule,
    text_folds,
)

RUN = ROOT / "runs/archskill_v5_bound"
CACHE = ROOT / "data/gancao_emr_rskill/p1_3doc_train_val.jsonl"
EXPECTED_CACHE_SHA256 = "3b8260bf24891b2fac38dede7867f4d6b6ac183dfe73d40ca1170440cca57129"
BASELINES = {
    "zero_shot_llm": "zero_shot_llm_val.jsonl",
    "casebook_10": "casebook_10_step500_val.jsonl",
    "casebook_25": "casebook_25_step500_val.jsonl",
    "case_rag_k5": "case_rag_k5_step500_val.jsonl",
    "expel": "expel_step500_val.jsonl",
    "knn_k10": "knn_k10_step500_val.jsonl",
}
HISTORICAL_NC40 = {"zero_shot_llm": .235, "casebook_10": .316, "casebook_25": .347,
                   "case_rag_k5": .366, "expel": .378, "knn_k10": .409}
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
REV = RUN / "strict_clause"
VERSION = "archskill-v5.2"
FIELDS = ("nc_f1@15_40", "f1@15")
GUIDED = ("arch_guided_knn5", "arch_unfiltered_knn5")
MAIN = "global_card_plus_d0"
PURE = "router_centroid|card_only"
KS = (10, 20, 40)
CAPS = (None, *BUDGETS)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing explicitly authorized input: {path.relative_to(ROOT)}")
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Non-object JSONL row in {path.name}")
                out.append(row)
    return out


def parse_herbs(value: Any) -> tuple[list[str], int]:
    if isinstance(value, Mapping):
        for key in ("name", "herb"):
            v = value.get(key)
            if isinstance(v, str) and v.strip():
                return [v.strip()], 0
        for key in ("herbs", "items", "prescription"):
            if key in value:
                return parse_herbs(value[key])
        return [], 1
    if isinstance(value, (list, tuple)):
        got: list[str] = []
        bad = 0
        for item in value:
            part, rejected = parse_herbs(item)
            got.extend(part)
            bad += rejected
        return list(dict.fromkeys(got)), bad
    if isinstance(value, str):
        import re
        return list(dict.fromkeys(x.strip() for x in re.split(r"[,，、;；\n]+", value) if x.strip())), 0
    return [], int(value is not None)


def _baseline_cost(name, meta, train):
    if name in ("zero_shot_llm", "knn_k10"):
        return _cost("")
    if name == "expel":
        return {}  # Learned insights unavailable in the approved prediction files.
    book = name.startswith("casebook_")
    ids = meta["pool_case_ids" if book else "neighbor_ids"]
    blocks, clipped_sum = [], 0
    for i, ix in enumerate(ids, 1):
        r = train[ix]
        s = r["text"].strip() if book else r["text"]
        clipped = s[:320] + ("..." if len(s) > 320 else "")
        herbs = "、".join(r["gold"])
        clipped_sum += estimate_tokens(clipped + "\n" + herbs)
        label = f"[原型病例{i}]" if book else f"[参考病例{i} 相似度=0.00]"
        blocks.append(f"{label}\n病历：{clipped}\n专家处方：{herbs}")
    if book:
        assert clipped_sum == meta["memory_tokens_clipped"]
    return {**_cost("\n\n".join(blocks)), "records_clipped_tokens": clipped_sum}


def load_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    cache_sha = file_digest(str(CACHE))
    if cache_sha != EXPECTED_CACHE_SHA256:
        raise ValueError("Approved case cache SHA-256 does not match the frozen task value")
    cache_rows = read_jsonl(CACHE)
    if len(cache_rows) != 1800 or len({str(x.get("case_id")) for x in cache_rows}) != 1800:
        raise ValueError("Approved cache must have 1,800 unique case IDs")
    cases = [{key: row[key] for key in ("case_id", "doctor_id", "split", "order", "text_key", "text", "gold_herbs")}
             for row in cache_rows]
    by_doctor: dict[str, Any] = {}
    audit: dict[str, Any] = {
        "cache": {"path": str(CACHE.relative_to(ROOT)), "rows": len(cases), "sha256": cache_sha},
        "doctors": {}, "only_approved_sources_read": True,
        "raw_parquet_or_other_case_sources_opened": False,
    }
    normalizer = HerbNormalizer()
    for doctor in DOCTORS:
        train = sorted((r for r in cases if r.get("doctor_id") == doctor and r.get("split") == "train"),
                       key=lambda r: int(r.get("order", -1)))
        val = sorted((r for r in cases if r.get("doctor_id") == doctor and r.get("split") == "val"),
                     key=lambda r: int(r.get("order", -1)))
        if len(train) != 500 or len(val) != 100:
            raise ValueError(f"Expected train500/val100 for doctor {doctor}")
        if [int(r.get("order", -1)) for r in train] != list(range(500)) or [int(r.get("order", -1)) for r in val] != list(range(100)):
            raise ValueError(f"Noncanonical cache order for doctor {doctor}")
        train_ids = [str(r["case_id"]) for r in train]
        val_ids = [str(r["case_id"]) for r in val]
        if len(set(train_ids + val_ids)) != 600:
            raise ValueError(f"Duplicate train/val case pairing for doctor {doctor}")
        train_keys = {str(r["text_key"]) for r in train}
        val_keys = {str(r["text_key"]) for r in val}
        if train_keys & val_keys:
            raise ValueError(f"Train/val text_key overlap for doctor {doctor}")
        for row in train + val:
            if not isinstance(row.get("text"), str) or not isinstance(row.get("gold_herbs"), list):
                raise ValueError("Approved cache is missing text or normalized gold herbs")
            row["gold"] = list(dict.fromkeys(normalizer.normalize(str(h)) for h in row["gold_herbs"] if normalizer.normalize(str(h))))

        allowed: dict[str, dict[str, Any]] = {}
        baseline_costs = {}
        train_lookup = {r["case_id"]: r for r in train}
        file_audit: dict[str, Any] = {}
        paths = {"d0_train": ROOT / f"runs/p1_full/d0_drafts/{doctor}_train500_d0.jsonl"}
        paths.update({name: ROOT / f"runs/p1_full/preds/{doctor}/{filename}" for name, filename in BASELINES.items()})
        for name, path in paths.items():
            source_rows = read_jsonl(path)
            expected_ids = train_ids if name == "d0_train" else val_ids
            ids = [str(r.get("case_id", "")) for r in source_rows]
            if len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
                raise ValueError(f"Approved d0/baseline IDs do not pair exactly: {doctor}/{name}")
            source_by_id = {str(r["case_id"]): r for r in source_rows}
            ordered = [source_by_id[cid] for cid in expected_ids]
            if name != "d0_train":
                baseline_costs[name] = [_baseline_cost(name, row.get("meta", {}), train_lookup) for row in ordered]
            parsed: dict[str, list[str]] = {}
            failures = rejected = dict_rows = 0
            for row in ordered:
                cid = str(row["case_id"])
                bad_status = row.get("ok") is False or row.get("success") is False
                failures += int(bad_status)
                raw = [] if bad_status else row.get("herbs")
                herbs, bad = parse_herbs(raw)
                rejected += bad
                dict_rows += int(isinstance(raw, Mapping) or
                                 isinstance(raw, list) and any(isinstance(v, Mapping) for v in raw))
                normalized = [normalizer.normalize(h) for h in herbs]
                parsed[cid] = list(dict.fromkeys(h for h in normalized if h))
            allowed[name] = parsed
            file_audit[name] = {
                "rows": len(ordered), "case_id_unique": True, "case_id_set_matches_cache": True,
                "input_order_matches_cache": ids == expected_ids, "position_mismatches_reordered_by_id": sum(a != b for a, b in zip(ids, expected_ids)),
                "sha256": file_digest(str(path)), "failed_rows": failures,
                "dict_herb_rows": dict_rows, "rejected_herb_items": rejected,
                "empty_rows": sum(not p for p in parsed.values()),
            }
        by_doctor[doctor] = {"train": train, "val": val, "train_d0": allowed["d0_train"],
                            "baseline_costs": baseline_costs, "val_baselines": {name: allowed[name] for name in BASELINES}}
        audit["doctors"][doctor] = {
            "train_count": len(train), "val_count": len(val), "train_order_0_499": True,
            "val_order_0_99": True, "train_val_text_key_intersection": 0,
            "train_text_key_clusters": len(train_keys), "val_text_key_clusters": len(val_keys),
            "files": file_audit,
        }
    val_keys_all = [str(r["text_key"]) for d in DOCTORS for r in by_doctor[d]["val"]]
    if len(val_keys_all) != 300 or len(set(val_keys_all)) != 300:
        raise ValueError("Expected 300 independent validation text_key clusters")
    audit["val300_text_key_clusters"] = 300
    assert set(val_keys_all).isdisjoint(r["text_key"] for d in DOCTORS for r in by_doctor[d]["train"])
    audit["all_train_val_text_key_intersection"] = 0
    RUN.mkdir(parents=True, exist_ok=True)
    atomic_json(RUN / "input_audit.json", audit)
    return by_doctor, audit


def core_sets(rows: Sequence[Mapping[str, Any]]) -> dict[int, set[str]]:
    counts = Counter(h for r in rows for h in set(r["gold"]))
    return {pct: {h for h, count in counts.items() if count / max(1, len(rows)) >= pct / 100.0 - 1e-12}
            for pct in (30, 40, 50)}


def score_predictions(rows: Sequence[Mapping[str, Any]], preds: Sequence[Sequence[str]], cores: Mapping[int, set[str]],
                      active_vocab: set[str]) -> dict[str, Any]:
    if len(rows) != len(preds):
        raise ValueError("prediction count does not match evaluation rows")
    cases: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds):
        v40 = metrics(pred, row["gold"], cores[40])
        case = {"p@5": v40["p@5"], "f1@15": v40["f1@15"]}
        for pct in (30, 40, 50):
            value = metrics(pred, row["gold"], cores[pct])
            case[f"nc_p@15_{pct}"] = value["nc_p@15"]
            case[f"nc_r@15_{pct}"] = value["nc_r@15"]
            case[f"nc_f1@15_{pct}"] = value["nc_f1@15"]
        cases.append(case)
    keys = ["p@5", "f1@15"] + [f"nc_{m}@15_{p}" for p in (30, 40, 50) for m in ("p", "r", "f1")]
    summary = {k: float(np.mean([x[k] for x in cases])) if cases else 0.0 for k in keys}
    summary["cov@5"] = len({h for pred in preds for h in list(dict.fromkeys(pred))[:5]}) / max(1, len(active_vocab))
    summary["n"] = len(rows)
    summary["text_key_clusters"] = len({str(r["text_key"]) for r in rows})
    return {"summary": summary, "per_case_metrics": cases}


def blend(card: Mapping[str, float], d0: Sequence[str], weight: float) -> dict[str, float]:
    out = {h: (1.0 - weight) * float(score) for h, score in card.items()}
    if weight == 0:
        return out
    for h, value in d0_score_map(d0).items():
        out[h] = out.get(h, 0.0) + weight * value
    return out



def cluster_diag_y(model: PrototypeModel, herbs: Sequence[str]) -> np.ndarray:
    index = {h: i for i, h in enumerate(model.vocab)}
    row = np.zeros(len(model.vocab), dtype=np.float64)
    for h in set(herbs):
        if h in index:
            row[index[h]] = model.y_idf[index[h]]
    norm = np.linalg.norm(row)
    if norm:
        row /= norm
    return row @ model.y_centers.T


def fold_grid(train: Sequence[Mapping[str, Any]], train_d0: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    texts = [str(x["text"]) for x in train]
    keys = [str(x["text_key"]) for x in train]
    gold = [tuple(x["gold"]) for x in train]
    d0 = [tuple(train_d0[str(x["case_id"])]) for x in train]
    folds = text_folds(keys, 5, SEED)
    batch = [0] * len(train)
    for fold_id, ids in enumerate(folds):
        for i in ids:
            batch[i] = fold_id
    result: dict[str, Any] = {"folds": [{"fold": i, "row_indexes": ix,
        "text_key_hashes": sorted(hashlib.sha256(keys[j].encode()).hexdigest()[:16] for j in ix)} for i, ix in enumerate(folds)],
        "batch_ids": batch, "oos_by_C": {}, "grid": [], "selected": {}, "diagnostic": {}}
    for requested_c in C_GRID:
        records: list[dict[str, Any] | None] = [None] * len(train)
        audits = []
        for fold_id, held in enumerate(folds):
            fit_ix = [i for i in range(len(train)) if batch[i] != fold_id]
            model = fit_prototype_model([texts[i] for i in fit_ix], [gold[i] for i in fit_ix], [d0[i] for i in fit_ix], requested_c)
            audits.append(model.cluster_audit)
            x_held = model.transform([texts[i] for i in held])
            fold_cores = core_sets([train[i] for i in fit_ix])
            for local, global_ix in enumerate(held):
                card_scores: dict[str, dict[str, float]] = {}
                d0_filtered: dict[str, list[str]] = {}
                route_top: dict[str, list[int]] = {}
                route_probs: dict[str, list[float]] = {}
                y_reference = cluster_diag_y(model, gold[global_ix])
                y_ref_order = np.argsort(-y_reference, kind="stable")
                for route in ROUTES:
                    probs = model.route_probabilities(x_held[local], route)[0]
                    order = np.argsort(-probs, kind="stable")
                    route_top[route] = [int(x) for x in order[:3]]
                    route_probs[route] = [float(x) for x in probs]
                    for k in TOP_K:
                        selected = order[:min(k, len(order))]
                        weights = probs[selected]
                        if float(weights.sum()) <= 0:
                            weights = np.ones(len(selected), dtype=np.float64)
                        weights = weights / weights.sum()
                        key = f"{route}|top{k}"
                        card = card_score_map(model, selected, weights)
                        suppressed = card_suppress_union(model, selected, weights)
                        card_scores[key] = card
                        d0_filtered[key] = [h for h in d0[global_ix] if h not in suppressed]
                records[global_ix] = {
                    "fold": fold_id, "core": fold_cores[40], "cores": fold_cores,
                    "card_scores": card_scores, "d0_filtered": d0_filtered,
                    "route_top": route_top, "route_probs": route_probs,
                    "y_reference_top3": [int(x) for x in y_ref_order[:3]],
                    "oracle_y_top1": int(y_ref_order[0]) if len(y_ref_order) else -1,
                }
        if any(x is None for x in records):
            raise AssertionError("CV failed to predict every training row exactly once")
        recs = [x for x in records if x is not None]
        result["oos_by_C"][str(requested_c)] = {"records": recs, "cluster_audits": audits}
        diagnostic = {}
        for route in ROUTES:
            for k in TOP_K:
                hits = [int(r["oracle_y_top1"] in r["route_top"][route][:k]) for r in recs]
                diag_hits = [int(r["oracle_y_top1"] in r["y_reference_top3"][:k]) for r in recs]
                diagnostic[f"{requested_c}|{route}|top{k}"] = {
                    "router_topk_hit_against_y_nearest_reference": float(np.mean(hits)),
                    "y_label_diagnostic_reference_topk": float(np.mean(diag_hits)),
                    "n": len(hits), "label_assisted_diagnostic_used_for_prediction_or_selection": False,
                }
        result["diagnostic"].update(diagnostic)
        for route in ROUTES:
            for k in TOP_K:
                key = f"{route}|top{k}"
                card_maps = [r["card_scores"][key] for r in recs]
                d0_maps = [r["d0_filtered"][key] for r in recs]
                fold_cores = [r["cores"][40] for r in recs]
                for fusion in FUSIONS:
                    ws = (0.0,) if fusion == "card_only" else WEIGHTS
                    for weight in ws:
                        preds = [ranked_prediction(m if fusion == "card_only" else blend(m, d0_maps[i], weight), 30)
                                 for i, m in enumerate(card_maps)]
                        vals = [metrics(preds[i], gold[i], fold_cores[i]) for i in range(len(train))]
                        joint = float(np.mean([0.5 * vals[i]["f1@15"] + 0.5 * vals[i]["nc_f1@15"] for i in range(len(vals))]))
                        result["grid"].append({
                            "requested_C": requested_c, "route": route, "top_k": k, "fusion": fusion,
                            "w_d0": weight, "joint_f1_nc": joint,
                            "p@5": float(np.mean([x["p@5"] for x in vals])),
                            "f1@15": float(np.mean([x["f1@15"] for x in vals])),
                            "nc_p@15": float(np.mean([x["nc_p@15"] for x in vals])),
                            "nc_r@15": float(np.mean([x["nc_r@15"] for x in vals])),
                            "nc_f1@15": float(np.mean([x["nc_f1@15"] for x in vals])),
                            "selection_scope": "training-only grouped five-fold OOS",
                        })
    for route in ROUTES:
        for fusion in FUSIONS:
            candidates = [x for x in result["grid"] if x["route"] == route and x["fusion"] == fusion]
            candidates.sort(key=lambda x: (-x["joint_f1_nc"], x["requested_C"], x["top_k"], x["w_d0"]))
            result["selected"][f"{route}|{fusion}"] = candidates[0]
    plus = [x for x in result["grid"] if x["fusion"] == "card_plus_d0"]
    plus.sort(key=lambda x: (-x["joint_f1_nc"], x["requested_C"], x["top_k"], x["route"], x["w_d0"]))
    result["selected"]["global_card_plus_d0"] = plus[0]
    result["candidate_grid_rows"] = len(result["grid"])
    return result


def _fold_matrix(rows, fit, held, drafts):
    """Yield fitted card models and query features. No held-out labels are accessed."""
    x = [rows[i]["text"] for i in fit]
    y = [rows[i]["gold"] for i in fit]
    space = FoldSpace.fit(x)
    q = space.vectorizer.transform([rows[i]["text"] for i in held])
    for c in C_GRID:
        yield c, fit_prototype_model(x, y, [drafts[i] for i in fit], c, fold_space=space), q


def _calibration_scores(model, xq, drafts, gold, core):
    # Temporary output columns include unseen query drafts for tie-breaking only.
    # Neither the fitted vocabulary nor the router is extended by those herbs.
    names = sorted(set(model.vocab).union(*drafts))
    hidx = {h: i for i, h in enumerate(names)}
    n = len(drafts)
    shape = (n, len(names))
    target = np.zeros(shape, dtype=bool)
    for i, herbs in enumerate(gold):
        target[i, [hidx[h] for h in herbs if h in hidx]] = True
    target_size = np.array([len(set(g)) for g in gold])
    nc_size = np.array([len(set(g) - core) for g in gold])
    nc = np.array([h not in core for h in names])
    row = np.arange(n)[:, None]
    formulas = np.zeros((model.cluster_count, len(names)))
    suppressed = np.zeros_like(formulas, dtype=bool)
    for ci, card in enumerate(model.cards):
        for h, p in card["full_formula_scores"].items():
            formulas[ci, hidx[h]] = p
        for item in card["suppress_herbs"]:
            if item["herb"] in hidx:
                suppressed[ci, hidx[item["herb"]]] = True
    formulas[suppressed] = 0
    for route in ROUTES:
        order, probs = model.route_rank(xq, route)
        for k in TOP_K:
            top = order[:, :k]
            mass = probs[row, top]
            mass /= mass.sum(axis=1, keepdims=True)
            cards = (mass[:, :, None] * formulas[top]).sum(axis=1)
            veto = (suppressed[top] & (mass[:, :, None] > 0)).any(axis=1)
            d0 = np.zeros_like(cards)
            for i, draft in enumerate(drafts):
                kept = [hidx[h] for h in draft if not veto[i, hidx[h]]]
                d0[i, kept] = [1.0 / math.log2(j + 2) for j in range(len(kept))]
            for weight in WEIGHTS:
                scores = (1 - weight) * cards + weight * d0
                ranked = np.argsort(-scores, axis=1, kind="stable")[:, :15]
                valid = scores[row, ranked] > 0
                tp = target[row, ranked] & valid
                pred_nc = nc[ranked] & valid
                den = nc_size + pred_nc.sum(axis=1)
                f = 2 * tp.sum(axis=1) / (15 + target_size)
                f_nc = np.divide(2 * (tp & pred_nc).sum(axis=1), den, out=np.ones(n), where=den > 0)
                yield (route, k, weight), float((0.5 * (f + f_nc)).sum())


def _nested_config(rows, fit, drafts):
    """Select the upstream configuration strictly within one outer training part."""
    inner = text_folds([rows[i]["text_key"] for i in fit], 5, SEED)
    gains = Counter()
    groups = [[fit[j] for j in group] for group in inner]
    for hold in groups:
        mask = set(hold)
        tr = [i for i in fit if i not in mask]
        assert not {rows[i]["text_key"] for i in tr} & {rows[i]["text_key"] for i in hold}
        core = core_sets([rows[i] for i in tr])[40]
        for c, model, q in _fold_matrix(rows, tr, hold, drafts):
            for (route, k, w), value in _calibration_scores(
                    model, q, [drafts[i] for i in hold], [rows[i]["gold"] for i in hold], core):
                gains[c, k, route, w] += value
    grid = [{"requested_C": c, "top_k": k, "route": r, "w_d0": w, "fusion": "card_plus_d0",
             "joint_f1_nc": v / len(fit)} for (c, k, r, w), v in sorted(gains.items())]
    assert len(grid) == len(C_GRID) * len(TOP_K) * len(ROUTES) * len(WEIGHTS)
    return {"inner_holdout_indexes": groups, "config": max(grid, key=lambda a: a["joint_f1_nc"]), "grid": grid}


def nested_residuals(train, train_d0, batches):
    """Cross-fit complete upstream selection and all card statistics for L2."""
    assert all(r["split"] == "train" for r in train)
    expected = text_folds([r["text_key"] for r in train], 5, SEED)
    assert expected == [[i for i, b in enumerate(batches) if b == j] for j in range(5)]
    drafts = [train_d0[r["case_id"]] for r in train]
    oos = [None] * len(train)
    audit = []
    for fold, held in enumerate(expected):
        fit = [i for i, b in enumerate(batches) if b != fold]
        assert not {train[i]["text_key"] for i in fit} & {train[i]["text_key"] for i in held}
        tuning = _nested_config(train, fit, drafts)
        config = tuning["config"]
        texts = [train[i]["text"] for i in fit]
        model = fit_prototype_model(texts, [train[i]["gold"] for i in fit], [drafts[i] for i in fit],
                                    config["requested_C"], fold_space=FoldSpace.fit(texts))
        core = core_sets([train[i] for i in fit])[40]
        q = model.transform([train[i]["text"] for i in held])
        orders, probs = model.route_rank(q, config["route"])
        oracle = []
        for j, i in enumerate(held):
            order = orders[j, :config["top_k"]]
            weights = probs[j, order]
            weights /= weights.sum()
            base = card_score_map(model, order, weights)
            veto = card_suppress_union(model, order, weights)
            scores = blend(base, [h for h in drafts[i] if h not in veto], config["w_d0"])
            assert oos[i] is None
            oos[i] = {"fold": fold, "score_map": scores, "core40": sorted(core),
                      "case_ref": _case_ref(train[i]["case_id"]), "text_key_hash": _case_ref(train[i]["text_key"])}
            # Isolated, train-only label-assisted reference AFTER the prediction.
            y = train[i]["gold"]
            nearest = int(np.argmax(cluster_diag_y(model, y)))
            gold_route = card_score_map(model, [nearest], [1.0])
            m = metrics(ranked_prediction(gold_route), y, core)
            m_x = metrics(ranked_prediction(base), y, core)
            oracle.append({"oracle_nc": m["nc_f1@15"], "oracle_f1": m["f1@15"],
                           "x_nc": m_x["nc_f1@15"], "x_f1": m_x["f1@15"],
                           "top1_hit": int(orders[j, 0] == nearest),
                           "topk_hit": int(nearest in order)})
        audit.append({"outer_fold": fold, "fit": fit, "held": held, **tuning, "diagnosis_only": oracle})
    assert all(oos)
    return {"rows": oos, "audit": audit}


NESTED_VERSION = "archskill-nested-5x5-v1"


def obtain_residuals(doctor, n, data, result, bundle):
    path = RUN / f"nested_{doctor}_n{n}.json"
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("version") == NESTED_VERSION and cached.get("bundle") == bundle:
            return cached["result"]
    fitted = nested_residuals(data["train"][:n], data["train_d0"], result["batch_ids"])
    atomic_json(path, {"version": NESTED_VERSION, "bundle": bundle, "result": fitted})
    return fitted


def choose_route(model: PrototypeModel, text: str, route: str, top_k: int) -> tuple[list[int], list[float], np.ndarray]:
    probs = model.route_probabilities(model.transform([text]), route)[0]
    order = np.argsort(-probs, kind="stable")[:min(top_k, len(probs))]
    weights = probs[order]
    if float(weights.sum()) <= 0:
        weights = np.ones(len(order), dtype=np.float64)
    weights = weights / weights.sum()
    return [int(x) for x in order], [float(x) for x in weights], probs


def eval_arch_arm(model: PrototypeModel, val: Sequence[Mapping[str, Any]], val_d0: Mapping[str, Sequence[str]],
                  config: Mapping[str, Any], cores: Mapping[int, set[str]], active_vocab: set[str]) -> dict[str, Any]:
    route, k, fusion, weight = str(config["route"]), int(config["top_k"]), str(config["fusion"]), float(config["w_d0"])
    preds, score_maps, meta, used_cards = [], [], [], []
    for row in val:
        cid = str(row["case_id"])
        order, weights, probs = choose_route(model, str(row["text"]), route, k)
        card = card_score_map(model, order, weights)
        suppressed = card_suppress_union(model, order, weights)
        d0 = [h for h in val_d0[cid] if h not in suppressed] if fusion == "card_plus_d0" else []
        scores = card if fusion == "card_only" else blend(card, d0, weight)
        preds.append(ranked_prediction(scores, 30))
        score_maps.append(scores)
        meta.append({"route_order": order, "route_weights": weights,
                     "route_top3": [int(x) for x in np.argsort(-probs, kind="stable")[:3]],
                     "d0_after_card_suppression_count": len(d0) if fusion == "card_plus_d0" else 0})
        used_cards.append([model.cards[x] for x in order])
    score = score_predictions(val, preds, cores, active_vocab)
    return {"config": dict(config), "summary": score["summary"], "per_case_metrics": score["per_case_metrics"],
            "predictions": preds, "score_maps": score_maps, "case_meta": meta, "used_cards": used_cards}


def frozen_base(doctor, n, data, bundle):
    """Read the original primary endpoints. Never update immutable v5.1 slices."""
    checkpoint = RUN / f"slice_{doctor}_n{n}.json"
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["protocol"] != "archskill-v5.1" or saved["input_sha256"] != bundle:
            raise ValueError("frozen prediction cache does not match inputs")
        original = saved["result"]
        return {k: original[k] for k in ("doctor", "N", "train_rows", "val_rows", "folds", "batch_ids",
                "grid", "selected", "oos_diagnostic", "cluster_audits", "arms", "cards_by_C",
                "val_case_refs", "val_text_key_hashes", "active_vocab_size")}
    # From-scratch reproduction when only the whitelisted inputs are available.
    train, val = data["train"][:n], data["val"]
    grid = fold_grid(train, data["train_d0"])
    models, arms = {}, {}
    cores = core_sets(train)
    active = {h for row in train for h in row["gold"]}
    for key, choice in grid["selected"].items():
        c = choice["requested_C"]
        if c not in models:
            models[c] = fit_prototype_model([r["text"] for r in train], [r["gold"] for r in train],
                                           [data["train_d0"][r["case_id"]] for r in train], c)
        arms[key] = eval_arch_arm(models[c], val, data["val_baselines"]["zero_shot_llm"], choice, cores, active)
    return {"doctor": doctor, "N": n, "train_rows": n, "val_rows": len(val), "folds": grid["folds"],
            "batch_ids": grid["batch_ids"], "grid": grid["grid"], "selected": grid["selected"],
            "oos_diagnostic": grid["diagnostic"], "cluster_audits": {c: group["cluster_audits"]
            for c, group in grid["oos_by_C"].items()}, "arms": arms, "cards_by_C": {str(c): m.cards for c, m in models.items()},
            "val_case_refs": [_case_ref(r["case_id"]) for r in val], "val_text_key_hashes": [_case_ref(r["text_key"]) for r in val],
            "active_vocab_size": len(active)}


def _case_ref(cid: str) -> str:
    return hashlib.sha256(cid.encode("utf-8")).hexdigest()[:16]


def _cost(text):
    return {"tokens": estimate_tokens(text), "utf8_bytes": len(text.encode("utf-8"))}


def _library(cards, rules):
    return {"pure_skill_library_" + ("estimate_tokens" if k == "tokens" else k): v
            for k, v in _cost(render_context(cards, rules)).items()}


def _summarize_costs(details):
    return {f"context_{key}_{label}": fn([x[key] for x in details]) for key in ("tokens", "utf8_bytes")
            for label, fn in (("mean", lambda a: float(np.mean(a))), ("max", max))}


def _paired_details(rows, preds, scored):
    return [{"case_ref": _case_ref(r["case_id"]), "text_key_hash": _case_ref(r["text_key"]),
             "predicted": list(p), **m} for r, p, m in zip(rows, preds, scored["per_case_metrics"], strict=True)]


def _verify_arms(res, val, cores, vocab):
    assert res["val_case_refs"] == [_case_ref(row["case_id"]) for row in val]
    assert res["val_text_key_hashes"] == [_case_ref(row["text_key"]) for row in val]
    for name, a in res["arms"].items():
        cards = res["cards_by_C"][str(a["config"]["requested_C"])]
        assert sorted(i for card in cards for i in card["members"]) == list(range(res["N"]))
        scored = score_predictions(val, a["predictions"], cores, vocab)
        assert scored["summary"] == a["summary"]
        details = _paired_details(val, a["predictions"], scored)
        for i, detail in enumerate(details):
            assert ranked_prediction(a["score_maps"][i]) == a["predictions"][i]
            read = [cards[c] for c in a["case_meta"][i]["route_order"]]
            full = render_context(read, [])
            no_anchors = "ArchSkill 原型库\n---\n" + "".join(serialize_card(c, anchors=False) + "\n---\n" for c in read)
            detail.update(**_cost(full), cards_read=len(read), without_anchors=_cost(no_anchors))
        a.update(details=details, **_summarize_costs(details), **_library(cards, []))
        a.pop("used_cards", None)
        a.pop("context_read_costs", None)
        if name != MAIN:
            a.pop("score_maps")


def _induce(train, batches, nested):
    oos = nested["rows"]
    assert [x["fold"] for x in oos] == batches
    assert [x["case_ref"] for x in oos] == [_case_ref(r["case_id"]) for r in train]
    for fold in range(5):
        fit = [r for r, b in zip(train, batches) if b != fold]
        core = sorted(core_sets(fit)[40])
        assert all(x["core40"] == core for x in oos if x["fold"] == fold)
    texts = [r["text"] for r in train]
    targets = [r["gold"] for r in train]
    scores = [r["score_map"] for r in oos]
    cores = [set(r["core40"]) for r in oos]
    candidates = build_rule_candidates(texts, targets, scores, batches)
    rules, audit = select_rules(candidates, texts, targets, scores, batches, cores, max(KS))
    assert len(set(map(rule_key, rules))) == len(rules)
    assert any(c["trigger_type"] == "clause" for c in candidates)
    for op in audit:
        sources = set(op["source_batches"])
        ev = op["evidence"]
        assert not sources & set(ev["validation_by_batch"])
        assert sum(ev["validation_by_batch"].values()) == ev["validation_support"]
        assert len(set(op["source_indexes"])) == ev["source_support"]
        if op["selected"]:
            assert ev["eb_delta"] > 0 and op["marginal_joint_gain"] > 0
    # Training criterion, not a separate test estimate. Never inspect val to pick a prefix.
    base = objective_value([ranked_prediction(s) for s in scores], targets, cores)
    objective = {str(k): base + sum(r["marginal_joint_gain"] for r in rules[:k]) for k in KS}
    selected_k = max(KS, key=lambda k: objective[str(k)])
    info = {"raw_proposals": sum(len(c["source_batches"]) for c in candidates),
            "unique_candidates": len(candidates), "unique_clauses": sum(c["trigger_type"] == "clause" for c in candidates),
            "unique_static": sum(c["trigger_type"] == "static" for c in candidates),
            "selected_by_type": dict(Counter(c["trigger_type"] for c in rules)),
            "selected_by_op": dict(Counter(c["op"]["kind"] for c in rules)),
            "proposed_by_op": dict(Counter(c["op"]["kind"] for c in candidates)),
            "outcomes": dict(Counter(r["reason"] for r in audit)),
            "selected_K": selected_k, "base_joint": base, "train_complement_joint": objective}
    return rules, audit, info


def _l2_grid(res, val, rules, cores, vocab):
    base = res["arms"][MAIN]
    cards = res["cards_by_C"][str(base["config"]["requested_C"])]
    seen = [set(strict_clauses(r["text"])) for r in val]
    outputs = {}
    for k in KS:
        prefix = rules[:k]
        library = _library(cards, prefix)
        for cap in CAPS:
            predictions, details = [], []
            for i, row in enumerate(val):
                routed = [cards[c] for c in base["case_meta"][i]["route_order"]]
                full = render_context(routed, prefix)
                text, included, used = clip_context(routed, prefix, cap)
                assert included == routed and len(used) == len(set(map(rule_key, used)))
                cost = _cost(text)
                assert cap is None or cost["tokens"] <= cap
                triggered = [r["rank"] for r in used if r["cue"] in seen[i]]
                score = apply_rule_scores(base["score_maps"][i], used, row["text"])
                pred = ranked_prediction(score)
                if not triggered:
                    assert pred == base["predictions"][i]
                predictions.append(pred)
                details.append({"case_ref": _case_ref(row["case_id"]), "text_key_hash": _case_ref(row["text_key"]),
                                "predicted": pred, **cost, "before_clip": _cost(full),
                                "cards_read": len(included), "rules_read": len(used), "rules_triggered": len(triggered),
                                "triggered_ranks": triggered, "changed_top15": set(pred[:15]) != set(base["predictions"][i][:15])})
            scored = score_predictions(val, predictions, cores, vocab)
            for detail, values in zip(details, scored["per_case_metrics"], strict=True):
                detail.update(values)
            clipped = sum(x["rules_read"] < len(prefix) for x in details)
            if not clipped and cap:
                assert predictions == outputs[f"L2_K{k}_all"]["predictions"]
            tag = str(cap or "all")
            outputs[f"L2_K{k}_{tag}"] = {
                "K": k, "actual_K": len(prefix), "budget": tag, **library, **_summarize_costs(details),
                "details": details, "summary": scored["summary"], "predictions": predictions,
                "mean_cards_read": float(np.mean([x["cards_read"] for x in details])),
                "mean_rules_read": float(np.mean([x["rules_read"] for x in details])),
                "mean_rules_triggered": float(np.mean([x["rules_triggered"] for x in details])),
                "triggered_cases": sum(x["rules_triggered"] > 0 for x in details),
                "changed_cases": sum(x["changed_top15"] for x in details),
                "delta_vs_base": {f: scored["summary"][f] - base["summary"][f] for f in FIELDS},
                "clipped_cases": clipped, "budget_assertions_passed": True}
    return outputs


def revision_slice(d, n, data, bundle):
    path = REV / f"slice_{d}_n{n}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["protocol"] == VERSION and cached["input_sha256"] == bundle:
            return cached["result"]
    res = frozen_base(d, n, data, bundle)
    train = data["train"][:n]
    nested = obtain_residuals(d, n, data, res, bundle)
    rules, audit, info = _induce(train, res["batch_ids"], nested)
    atomic_json(REV / f"rules_{d}_n{n}.json", {"summary": info, "operations": audit})
    res.update(rule_candidates_count=len(audit), rule_summary=info,
               selected_rules=[{**r, "cue": cue_reference(r["cue"])} for r in rules],
               rule_selection_audit=f"rules_{d}_n{n}.json", train_oos_for_rules=f"../nested_{d}_n{n}.json")
    val = data["val"]
    cores = core_sets(train)
    vocab = {h for r in train for h in r["gold"]}
    _verify_arms(res, val, cores, vocab)
    res["rule_budget_arms"] = _l2_grid(res, val, rules, cores, vocab)
    d0 = [data["val_baselines"]["zero_shot_llm"][r["case_id"]] for r in val]
    res["d0"] = score_predictions(val, d0, cores, vocab)
    res["d0"].update(context_tokens_mean=0, context_tokens_max=0, context_utf8_bytes_mean=0, context_utf8_bytes_max=0)
    res["diagnosis_only"] = {key: float(np.mean([v[key] for f in nested["audit"] for v in f["diagnosis_only"]]))
                             for key in nested["audit"][0]["diagnosis_only"][0]}
    atomic_json(path, {"protocol": VERSION, "input_sha256": bundle, "result": res})
    return res


def baseline_results(data: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for doctor in DOCTORS:
        train, val = data[doctor]["train"], data[doctor]["val"]
        cores = core_sets(train)
        vocab = {h for row in train for h in row["gold"]}
        out[doctor] = {}
        for name in BASELINES:
            pred = [data[doctor]["val_baselines"][name][str(row["case_id"])] for row in val]
            result = score_predictions(val, pred, cores, vocab)
            result["predictions"] = pred
            result["details"] = _paired_details(val, pred, result)
            for detail, cost in zip(result["details"], data[doctor]["baseline_costs"][name], strict=True):
                detail.update(cost)
            if "tokens" in result["details"][0]:
                result.update(_summarize_costs(result["details"]))
            if name.startswith("casebook_"):
                result["p1_clipped"] = float(np.mean([r["records_clipped_tokens"] for r in result["details"]]))
            out[doctor][name] = result
    return out


@lru_cache(maxsize=12)
def _draws(n_boot, size, seed, stratum):
    rng = np.random.default_rng(seed)
    for _ in range(stratum + 1):
        sampled = rng.integers(0, size, size=(n_boot, size))
    return sampled



def paired_bootstrap(arm: Mapping[str, Sequence[Mapping[str, Any]]], baseline: Mapping[str, Sequence[Mapping[str, Any]]],
                     fields: Sequence[str], n_boot: int = 5000, seed: int = SEED) -> dict[str, Any]:
    """Doctor-stratified paired text_key-cluster bootstrap with equal doctor weights."""
    out = {}
    for field in fields:
        vals_by_doc: dict[str, dict[str, float]] = {}
        for doctor in DOCTORS:
            a = arm[doctor]
            b = baseline[doctor]
            if len(a) != len(b):
                raise ValueError("paired val rows are misaligned")
            group_values: dict[str, list[float]] = defaultdict(list)
            for left, right in zip(a, b):
                if left["text_key_hash"] != right["text_key_hash"] or left.get("case_ref") != right.get("case_ref"):
                    raise ValueError("paired text_key hash mismatch")
                group_values[str(left["text_key_hash"])].append(float(left[field]) - float(right[field]))
            vals_by_doc[doctor] = {k: float(np.mean(v)) for k, v in group_values.items()}
        per_doc = {d: float(np.mean(list(vals_by_doc[d].values()))) for d in DOCTORS}
        observed = float(np.mean(list(per_doc.values())))
        rng = np.random.default_rng(seed)
        boot = np.zeros(n_boot, dtype=np.float64)
        for doctor in DOCTORS:
            vals = np.asarray(list(vals_by_doc[doctor].values()), dtype=np.float64)
            if len(vals) == 0:
                raise ValueError("empty text_key bootstrap stratum")
            idx = _draws(n_boot, len(vals), seed, DOCTORS.index(doctor))
            boot += vals[idx].mean(axis=1) / len(DOCTORS)
        ordered = np.sort(boot)
        p = (1 + int(np.count_nonzero(np.abs(boot - observed) >= abs(observed)))) / (n_boot + 1)
        out[field] = {"diff_macro_equal_doctor": observed, "per_doctor_diff": per_doc,
                      "ci95": [float(ordered[int(.025 * n_boot)]), float(ordered[min(n_boot - 1, int(.975 * n_boot))])],
                      "p_value": p, "bootstrap_replicates": n_boot, "seed": seed,
                      "unit": "paired text_key cluster, resampled within doctor; doctors equally weighted",
                      "paired_case_count": sum(len(x) for x in vals_by_doc.values())}
    return out


def holm(rows: Sequence[dict[str, Any]]) -> None:
    order = sorted(range(len(rows)), key=lambda i: float(rows[i]["p_value"]))
    running = 0.0
    for rank, ix in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * float(rows[ix]["p_value"])))
        rows[ix]["p_holm"] = running


def make_statistical_tests(all_results: Mapping[str, Any]) -> dict[str, Any]:
    arm_keys = list(all_results["arm_details_by_name"])
    baselines = all_results["baseline_details"]
    out: dict[str, Any] = {"protocol": "paired text_key cluster bootstrap, 5000 repetitions, seed 42",
                          "fields": ["nc_f1@15_40", "f1@15"], "tests": {}, "holm_families": {}}
    for field in ("nc_f1@15_40", "f1@15"):
        comparisons = []
        for arm_name in arm_keys:
            arm = all_results["arm_details_by_name"][arm_name]
            for baseline_name in BASELINES:
                baseline = {d: baselines[d][baseline_name]["details"] for d in DOCTORS}
                contrast = paired_bootstrap(arm, baseline, [field])[field]
                comparisons.append({"arm": arm_name, "baseline": baseline_name, "metric": field, **contrast})
        holm(comparisons)
        out["tests"][field] = comparisons
        out["holm_families"][field] = {"comparison_count": len(comparisons), "scope": "all N500 arms against all six baselines"}
    # Extra 124126 paired contrasts for the selected main card, guided and unfiltered retrieval.
    important = [x for x in arm_keys if x in {"global_card_plus_d0", "router_centroid|card_plus_d0",
                                             "arch_guided_knn5", "arch_unfiltered_knn5"}]
    doc_extra = []
    for arm_name in important:
        for baseline_name in ("case_rag_k5", "expel", "knn_k10"):
            left = all_results["arm_details_by_name"][arm_name]["124126"]
            right = baselines["124126"][baseline_name]["details"]
            local = _single_doctor_boot(left, right, ("nc_f1@15_40", "f1@15"))
            doc_extra.append({"doctor": "124126", "arm": arm_name, "baseline": baseline_name, **local})
    out["doctor_124126_key_contrasts"] = doc_extra
    out["guided_vs_unfiltered"] = paired_bootstrap(
        all_results["arm_details_by_name"]["arch_guided_knn5"],
        all_results["arm_details_by_name"]["arch_unfiltered_knn5"],
        ("nc_f1@15_40", "f1@15"),
    )
    return out


def _single_doctor_boot(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]],
                        fields: Sequence[str], n_boot: int = 5000) -> dict[str, Any]:
    out = {}
    for field in fields:
        groups: dict[str, list[float]] = defaultdict(list)
        for a, b in zip(left, right, strict=True):
            if a["text_key_hash"] != b["text_key_hash"] or a.get("case_ref") != b.get("case_ref"):
                raise ValueError("124126 paired text_key mismatch")
            groups[a["text_key_hash"]].append(float(a[field]) - float(b[field]))
        vals = np.asarray([np.mean(x) for x in groups.values()], dtype=np.float64)
        observed = float(vals.mean())
        rng = np.random.default_rng(SEED)
        boot = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
        p = (1 + int(np.count_nonzero(np.abs(boot - observed) >= abs(observed)))) / (n_boot + 1)
        sorted_boot = np.sort(boot)
        out[field] = {"diff": observed, "ci95": [float(sorted_boot[int(.025 * n_boot)]), float(sorted_boot[min(n_boot - 1, int(.975 * n_boot))])], "p_value": p}
    return out


def _markdown_table(headers, rows):
    def line(row):
        if len(row) != len(headers):
            raise ValueError("wrong Markdown column count")
        return "| " + " | ".join(str(v).replace("|", " / ").replace("\n", " ") for v in row) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def verify_markdown(text):
    width = tables = rows = 0
    for i, line in enumerate(text.splitlines(), 1):
        if not line.startswith("|"):
            width = 0
            continue
        if not width:
            tables += 1
            width = line.count("|")
        if width < 3 or line.count("|") != width or not line.endswith("|"):
            raise ValueError(f"invalid Markdown row at {i}")
        rows += 1
    return {"tables": tables, "rows_including_headings": rows}



def run_guided_retrieval(doctor: str, train: Sequence[Mapping[str, Any]], val: Sequence[Mapping[str, Any]],
                         train_d0: Mapping[str, Sequence[str]], val_d0: Mapping[str, Sequence[str]],
                         selected: Mapping[str, Any], cores: Mapping[int, set[str]], active_vocab: set[str]) -> dict[str, Any]:
    """N=500 matched prototype-gated and unfiltered 5-NN using one x feature space."""
    c = int(selected["requested_C"])
    route, base_topk, w_d0 = str(selected["route"]), int(selected["top_k"]), float(selected["w_d0"])
    texts = [str(x["text"]) for x in train]
    gold = [x["gold"] for x in train]
    d0 = [train_d0[str(x["case_id"])] for x in train]
    folds = text_folds([str(x["text_key"]) for x in train], 5, SEED)
    batch = [0] * len(train)
    for fold_id, ix in enumerate(folds):
        for i in ix:
            batch[i] = fold_id
    oos: dict[str, list[dict[str, Any]]] = {"guided_top2": [None] * len(train), "guided_top3": [None] * len(train), "unfiltered": [None] * len(train)}
    index_costs = []
    for fold_id, held in enumerate(folds):
        fit_ix = [i for i in range(len(train)) if batch[i] != fold_id]
        model = fit_prototype_model([texts[i] for i in fit_ix], [gold[i] for i in fit_ix], [d0[i] for i in fit_ix], c)
        xheld = model.transform([texts[i] for i in held])
        index_costs.append(int(model.x_train.data.nbytes + model.x_train.indices.nbytes + model.x_train.indptr.nbytes))
        for j, gi in enumerate(held):
            probs = model.route_probabilities(model.transform([texts[gi]]), route)[0]
            all_order = np.argsort(-probs, kind="stable")
            order = [int(x) for x in all_order[:min(base_topk, len(all_order))]]
            weights = probs[all_order[:min(base_topk, len(all_order))]]
            weights = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1.0 / max(1, len(weights)))
            card = card_score_map(model, order, weights)
            suppressed = card_suppress_union(model, order, weights)
            base = blend(card, [h for h in d0[gi] if h not in suppressed], w_d0)
            sims = (xheld[j] @ model.x_train.T).toarray().ravel()
            for gate_k, name in ((2, "guided_top2"), (3, "guided_top3"), (0, "unfiltered")):
                eligible = set(range(len(fit_ix))) if gate_k == 0 else {idx for ci in all_order[:gate_k] for idx in model.cards[int(ci)]["members"]}
                candidate = np.asarray(sorted(eligible), dtype=int)
                candidate_size = len(candidate)
                order_local = candidate[np.argsort(-sims[candidate], kind="stable")[:min(5, len(candidate))]] if len(candidate) else np.asarray([], dtype=int)
                vals = np.maximum(0.0, sims[order_local])
                vals = vals / vals.sum() if vals.sum() > 0 else np.full(len(order_local), 1.0 / max(1, len(order_local)))
                knn: dict[str, float] = defaultdict(float)
                for idx, sim_weight in zip(order_local, vals):
                    source_global = fit_ix[int(idx)]
                    for herb in set(gold[source_global]):
                        knn[herb] += float(sim_weight)
                oos[name][gi] = {"base": base, "knn": dict(knn), "candidate_count": candidate_size,
                                 "retrieved_count": len(order_local), "neighbor_global_indexes": [fit_ix[int(x)] for x in order_local],
                                 "core": core_sets([train[i] for i in fit_ix])[40], "fold": fold_id}
    configs = []
    for name, records in oos.items():
        for weight in WEIGHTS:
            preds = []
            per_core = []
            for i, rec in enumerate(records):
                knn = rec["knn"]
                knorm = max(knn.values()) if knn else 1.0
                bnorm = max(rec["base"].values()) if rec["base"] else 1.0
                keys = set(rec["base"]) | set(knn)
                scores = {h: (1.0 - weight) * rec["base"].get(h, 0.0) / bnorm + weight * knn.get(h, 0.0) / knorm for h in keys}
                preds.append(ranked_prediction(scores, 30))
                per_core.append(rec["core"])
            vals = [metrics(preds[i], gold[i], per_core[i]) for i in range(len(train))]
            joint = float(np.mean([0.5 * vals[i]["f1@15"] + 0.5 * vals[i]["nc_f1@15"] for i in range(len(vals))]))
            configs.append({"name": name, "w_knn": weight, "joint_f1_nc": joint,
                            "candidate_count_mean": float(np.mean([r["candidate_count"] for r in records])),
                            "oos_retrieved_count_mean": float(np.mean([r["retrieved_count"] for r in records]))})
    guided = [x for x in configs if x["name"] in ("guided_top2", "guided_top3")]
    guided.sort(key=lambda x: (-x["joint_f1_nc"], x["name"], x["w_knn"]))
    best = guided[0]
    selected_name, knn_weight = best["name"], float(best["w_knn"])

    final_model = fit_prototype_model(texts, gold, d0, c)
    val_outputs = {}
    for name, gate_k, weight in (("arch_guided_knn5", 2 if selected_name == "guided_top2" else 3, knn_weight),
                                 ("arch_unfiltered_knn5", 0, knn_weight)):
        preds, det, contexts, context_bytes, candidates = [], [], [], [], []
        for row in val:
            route_probs = final_model.route_probabilities(final_model.transform([str(row["text"])]), route)[0]
            all_order = np.argsort(-route_probs, kind="stable")
            order = [int(x) for x in all_order[:min(base_topk, len(all_order))]]
            card_weights = route_probs[all_order[:min(base_topk, len(all_order))]]
            card_weights = card_weights / card_weights.sum() if card_weights.sum() > 0 else np.full(len(card_weights), 1.0 / max(1, len(card_weights)))
            card = card_score_map(final_model, order, card_weights)
            suppress = card_suppress_union(final_model, order, card_weights)
            base = blend(card, [h for h in val_d0[str(row["case_id"])] if h not in suppress], w_d0)
            xq = final_model.transform([str(row["text"])])
            sims = (xq @ final_model.x_train.T).toarray().ravel()
            if gate_k:
                eligible = sorted({idx for ci in all_order[:gate_k] for idx in final_model.cards[int(ci)]["members"]})
            else:
                eligible = list(range(len(train)))
            cand = np.asarray(eligible, dtype=int)
            neighbors = cand[np.argsort(-sims[cand], kind="stable")[:min(5, len(cand))]] if len(cand) else np.asarray([], dtype=int)
            simw = np.maximum(0.0, sims[neighbors]); simw = simw / simw.sum() if simw.sum() > 0 else np.full(len(neighbors), 1.0 / max(1, len(neighbors)))
            knn: dict[str, float] = defaultdict(float)
            for idx, sw in zip(neighbors, simw):
                for herb in set(gold[int(idx)]):
                    knn[herb] += float(sw)
            bnorm = max(base.values()) if base else 1.0
            knorm = max(knn.values()) if knn else 1.0
            scores = {h: (1.0 - weight) * base.get(h, 0.0) / bnorm + weight * knn.get(h, 0.0) / knorm for h in set(base) | set(knn)}
            pred = ranked_prediction(scores, 30); preds.append(pred)
            retrieved_text = "\n---\n".join(str(train[int(idx)]["text"]) for idx in neighbors)
            context_tokens = estimate_tokens(retrieved_text)
            retrieved_bytes = len(retrieved_text.encode("utf-8"))
            contexts.append(context_tokens); context_bytes.append(retrieved_bytes); candidates.append(len(eligible))
            det.append({"case_ref": _case_ref(str(row["case_id"])),
                        "text_key_hash": hashlib.sha256(str(row["text_key"]).encode()).hexdigest()[:16],
                        "gold": list(row["gold"]), "predicted": pred,
                        "candidate_case_count": len(eligible), "retrieved_case_count": len(neighbors),
                        "retrieved_text_estimate_tokens": context_tokens,
                        "retrieved_text_utf8_bytes": retrieved_bytes})
        scored = score_predictions(val, preds, cores, active_vocab)
        val_outputs[name] = {"summary": scored["summary"], "per_case_metrics": scored["per_case_metrics"],
                             "predictions": preds, "details": [{**det[i], **scored["per_case_metrics"][i]} for i in range(len(det))],
                             "candidate_case_count_mean": float(np.mean(candidates)),
                             "retrieved_case_count_mean": float(np.mean([x["retrieved_case_count"] for x in det])),
                             "retrieval_text_tokens_mean": float(np.mean(contexts)),
                             "retrieval_text_tokens_max": max(contexts, default=0),
                             "retrieval_text_utf8_bytes_mean": float(np.mean(context_bytes)),
                             "retrieval_text_utf8_bytes_max": max(context_bytes, default=0),
                             "sparse_index_bytes": int(final_model.x_train.data.nbytes + final_model.x_train.indices.nbytes + final_model.x_train.indptr.nbytes),
                             "training_cases_accessed": len(train), "w_knn": weight, "eligibility_topk": gate_k,
                             "neighbor_k": 5}
    val_outputs["selection"] = {"best_oos_guided": best, "full_config_grid": configs,
                                "mean_fold_sparse_index_bytes": float(np.mean(index_costs)),
                                "select_scope": "N=500 grouped five-fold training OOS only"}
    return val_outputs


def replay_retrieval(d, data, result, bundle):
    """Reconstruct only from authorized train rows and the previously selected routing."""
    train, val = data["train"], data["val"]
    base = result["arms"][MAIN]
    cards = result["cards_by_C"][str(base["config"]["requested_C"])]
    path = RUN / f"retrieval_{d}.json"
    cores, vocab = core_sets(train), {h for r in train for h in r["gold"]}
    if path.is_file():
        cache = json.loads(path.read_text(encoding="utf-8"))
        assert cache["input_sha256"] == bundle
        retrieval = cache["result"]
    else:
        retrieval = run_guided_retrieval(d, train, val, data["train_d0"], data["val_baselines"]["zero_shot_llm"],
                                         base["config"], cores, vocab)
    vec, x = fit_text_space([r["text"] for r in train])
    sims = (vec.transform([r["text"] for r in val]) @ x.T).toarray()
    best = retrieval["selection"]["best_oos_guided"]
    assert len(retrieval["selection"]["full_config_grid"]) == 15
    for name in GUIDED:
        a = retrieval[name]
        gate, w = a["eligibility_topk"], a["w_knn"]
        assert w == best["w_knn"] and gate == (int(best["name"][-1]) if name == GUIDED[0] else 0)
        assert a["sparse_index_bytes"] == x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
        for i, (meta, rec) in enumerate(zip(base["case_meta"], a["details"], strict=True)):
            assert rec["case_ref"] == _case_ref(val[i]["case_id"])
            eligible = (sorted({j for c in meta["route_top3"][:gate] for j in cards[c]["members"]})
                        if gate else list(range(len(train))))
            assert len(eligible) == rec["candidate_case_count"]
            near = np.array(eligible)[np.argsort(-sims[i, eligible], kind="stable")[:5]]
            assert len(near) == rec["retrieved_case_count"] == 5
            vote = defaultdict(float)
            sw = np.maximum(sims[i, near], 0.)
            sw = sw / sw.sum() if sw.sum() else np.full(5, .2)
            for j, weight in zip(near, sw):
                for h in set(train[j]["gold"]):
                    vote[h] += float(weight)
            b = base["score_maps"][i]
            bn, vn = max(b.values()), max(vote.values())
            scores = {h: (1 - w)*b.get(h, 0.)/bn + w*vote.get(h, 0.)/vn for h in set(b) | set(vote)}
            assert ranked_prediction(scores) == rec["predicted"] == a["predictions"][i]
            raw = "\n---\n".join(train[j]["text"] for j in near)
            assert _cost(raw) == {"tokens": rec["retrieved_text_estimate_tokens"],
                                  "utf8_bytes": rec["retrieved_text_utf8_bytes"]}
            card = render_context([cards[c] for c in meta["route_order"]], [])
            extra = "【检索病例】\n" + "\n---\n".join(train[j]["text"] + "\n" + "、".join(train[j]["gold"]) for j in near)
            rec.pop("gold", None)
            rec.update(card=_cost(card), retrieval=_cost(extra), **_cost(card + extra),
                       neighbor_train_indexes=near.tolist())
        check = score_predictions(val, a["predictions"], cores, vocab)
        assert check["summary"] == a["summary"]
        for rec, scored in zip(a["details"], check["per_case_metrics"], strict=True):
            assert all(rec[k] == v for k, v in scored.items())
        a.update(**_summarize_costs(a["details"]), **_library(cards, []))
        a["card_cost"] = _summarize_costs([r["card"] for r in a["details"]])
        a["retrieved_cost"] = _summarize_costs([r["retrieval"] for r in a["details"]])
    atomic_json(REV / f"retrieval_{d}.json", {"protocol": VERSION, "input_sha256": bundle, "result": retrieval})
    return retrieval


FEATURES = ("p@5", "f1@15", "nc_p@15_40", "nc_r@15_40", "nc_f1@15_40",
            "nc_f1@15_30", "nc_f1@15_50", "cov@5")
HEAD = ["方法", "P5", "F15", "NC-P", "NC-R", "NC-F", "NC-F30", "NC-F50", "Cov5",
        "每例 tokens 均/峰", "每例 B 均/峰", "全库 tokens 均/峰", "全库 B 均/峰"]
L2 = [f"L2_K{k}_{cap or 'all'}" for k in KS for cap in CAPS]
ARMS = [f"{r}|{f}" for r in ROUTES for f in FUSIONS] + [MAIN]


def _mean(items):
    return float(np.mean(list(items)))


def aggregate(items):
    metrics = {k: _mean(a["summary"][k] for a in items) for k in FEATURES}
    out = {"summary": metrics}
    for key in ("tokens", "utf8_bytes"):
        for label, fn in (("mean", _mean), ("max", max)):
            k = f"context_{key}_{label}"
            if all(k in a for a in items):
                out[k] = fn(a[k] for a in items)
            k = "pure_skill_library_" + ("estimate_tokens" if key == "tokens" else key)
            if all(k in a for a in items):
                out[k + "_" + label] = fn(a[k] for a in items)
    return out


def _group(results, baselines, retrieval, n, doctors):
    rows = {}
    for d in doctors:
        res = results[d][n]
        endpoints = baselines[d] if n == 500 else {"zero_shot_llm": res["d0"]}
        for name in (*endpoints, *ARMS, *L2, *(GUIDED if n == 500 else [])):
            if name in endpoints:
                a = endpoints[name]
            elif name in ARMS:
                a = res["arms"][name]
            elif name in L2:
                a = res["rule_budget_arms"][name]
            else:
                a = retrieval[d][name]
            rows.setdefault(name, []).append(a)
    return {name: aggregate(items) for name, items in rows.items()}


def _pair(a, key):
    if key + "_mean" not in a:
        return "—"
    return f"{a[key + '_mean']:.1f}/{a[key + '_max']}"


def _metrics_table(group):
    rows = [[name, *(f"{100*a['summary'][k]:.2f}" for k in FEATURES),
             *(_pair(a, key) for key in ("context_tokens", "context_utf8_bytes",
                                          "pure_skill_library_estimate_tokens", "pure_skill_library_utf8_bytes"))]
            for name, a in group.items()]
    return _markdown_table(HEAD, rows)


def _ci(v):
    x = v["diff"] if "diff" in v else v["diff_macro_equal_doctor"]
    return f"{x*100:+.2f} [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]"


def verify_slice(d, n, result, data):
    assert len(result["grid"]) == 162 and len(result["folds"]) == 5
    assert set(result["arms"]) == set(ARMS) and set(result["rule_budget_arms"]) == set(L2)
    train, val = data["train"][:n], data["val"]
    assert [f["row_indexes"] for f in result["folds"]] == text_folds([r["text_key"] for r in train])
    rules = result["selected_rules"]
    assert len(rules) == len(set(map(rule_key, rules))) and all(
        set(r["source_batches"]).isdisjoint(map(int, r["evidence"]["validation_by_batch"])) for r in rules)
    cores, vocab = core_sets(train), {h for row in train for h in row["gold"]}
    assert result["val_case_refs"] == [_case_ref(r["case_id"]) for r in val]
    for name, a in {**result["arms"], **result["rule_budget_arms"]}.items():
        assert [x["case_ref"] for x in a["details"]] == result["val_case_refs"]
        assert [x["text_key_hash"] for x in a["details"]] == result["val_text_key_hashes"]
        assert [x["predicted"] for x in a["details"]] == a["predictions"]
        scores = score_predictions(val, a["predictions"], cores, vocab)
        assert a["summary"] == scores["summary"]
        assert all(all(row[k] == v for k, v in sc.items())
                   for sc, row in zip(scores["per_case_metrics"], a["details"], strict=True))
        assert all(a[k] == v for k, v in _summarize_costs(a["details"]).items())
        if name in L2:
            ref = result["rule_budget_arms"][f"L2_K{a['K']}_all"]
            assert a["actual_K"] == min(a["K"], len(rules))
            if a["budget"] != "all":
                assert all(row["tokens"] <= int(a["budget"]) for row in a["details"])
                if not a["clipped_cases"]:
                    assert a["details"] == ref["details"]
        else:
            cfg = a["config"]
            assert cfg == result["selected"][name]
            cand = [v for v in result["grid"] if v["fusion"] == cfg["fusion"]
                    and (name == MAIN or v["route"] == cfg["route"])]
            assert cfg == min(cand, key=lambda v: (-v["joint_f1_nc"], v["requested_C"], v["top_k"], v["route"], v["w_d0"]))
    return {k: sum(x["clipped_cases"] for x in result["rule_budget_arms"].values() if x["budget"] == str(k))
            for k in BUDGETS}


def prepare():
    data, audit = load_inputs()
    sig = audit["cache"]["sha256"] + "|" + "|".join(audit["doctors"][d]["files"]["d0_train"]["sha256"] for d in DOCTORS)
    for d in DOCTORS:
        for name in BASELINES:
            sig += "|" + audit["doctors"][d]["files"][name]["sha256"]
    results, retrieval, checks, hashes = {}, {}, {}, {}
    for d in DOCTORS:
        results[d] = {}
        for n in N_GRID:
            results[d][n] = revision_slice(d, n, data[d], sig)
            checks[f"{d}_{n}"] = verify_slice(d, n, results[d][n], data[d])
            print("Verified", d, n, flush=True)
        retrieval[d] = replay_retrieval(d, data[d], results[d][500], sig)
        path = RUN / f"slice_{d}_n500.json"
        if path.exists():
            hashes[path.name] = file_digest(str(path))
    baselines = baseline_results(data)
    for d in DOCTORS:
        assert baselines[d]["zero_shot_llm"]["summary"] == results[d][500]["d0"]["summary"]
    macro = {n: _group(results, baselines, retrieval, n, DOCTORS) for n in N_GRID}
    by_doc = {d: _group(results, baselines, retrieval, 500, [d]) for d in DOCTORS}
    details = {k: {d: a["details"] for d, a in group.items()} for k, group in
               ((key, {d: {**results[d][500]["arms"], **results[d][500]["rule_budget_arms"],
                          **retrieval[d]}[key] for d in DOCTORS}) for key in ARMS + L2 + list(GUIDED))}
    stats = make_statistical_tests({"arm_details_by_name": details, "baseline_details": baselines})
    stats["vs_main"] = {name: paired_bootstrap(details[name], details[MAIN], FIELDS)
                        for name in (*GUIDED, *(f"L2_K{k}_all" for k in KS))}
    for field in FIELDS:
        rows = stats["tests"][field]
        assert len(rows) == 126 == len({(r["arm"], r["baseline"]) for r in rows})
        prev = 0.
        for i, row in enumerate(sorted(rows, key=lambda r: r["p_value"])):
            prev = max(prev, min(1., (126 - i) * row["p_value"]))
            observed = macro[500][row["arm"]]["summary"][field] - macro[500][row["baseline"]]["summary"][field]
            assert row["p_holm"] == prev and abs(row["diff_macro_equal_doctor"] - observed) < 1e-12
            assert row["paired_case_count"] == 300
    summary = {"protocol": VERSION, "macro": macro, "by_doctor_n500": by_doc, "clipped_cases": checks,
               "frozen_n500_sha256": hashes, "bootstrap_comparisons": 252, "retrieval_predictions_verified": 600,
               "budget_rows_verified": 10800, "all_main_predictions_verified": 6300}
    return results, baselines, retrieval, audit, stats, summary


def render_report(results, bases, retrieval, audit, stats, summary):
    macro = summary["macro"]
    nc, f1 = FIELDS
    def m(n, name, metric=nc):
        return 100 * macro[n][name]["summary"][metric]

    def paired(arm, ref, field=nc):
        return next(x for x in stats["tests"][field] if x["arm"] == arm and x["baseline"] == ref)

    def diag(n, key):
        return _mean(results[d][n]["diagnosis_only"][key] for d in DOCTORS) * 100

    def jaccard(r, c, space):
        return _mean(f[space + "_within_cluster_jaccard"]["pair_weighted_mean_jaccard"]
                     for f in r["cluster_audits"][str(c)])

    def avg_j(space):
        return _mean(jaccard(results[d][500], c, space) for d in DOCTORS for c in C_GRID) * 100

    table = _markdown_table
    comp = stats["guided_vs_unfiltered"]
    diff = stats["vs_main"]["L2_K40_all"]
    report = [
        "# ArchSkill v5.2｜处方原型、随症规则与检索的离线检验",
        "## 结论",
        f"1. **处方聚类形成了更一致的主方。** N=500 的三医、三个 C 等权平均，簇内处方 Jaccard 从 x 聚类的 {avg_j('x'):.2f}% 升至 y 聚类的 {avg_j('y'):.2f}%。直接以处方聚类天然占优，这一差距本身不证明能从病历选对卡。",
        f"2. **路由仍有改进空间。** N=500 嵌套训练留出集的 Top1 / 所选 Top-k 命中为 {diag(500,'top1_hit'):.2f}% / {diag(500,'topk_hit'):.2f}%。同批仅用卡片，x 路由 NC-F1 为 {diag(500,'x_nc'):.2f}%，知道 y 后取最近单卡为 {diag(500,'oracle_nc'):.2f}%。后者只用于定位表达与路由损失，不能外推到临床推理。",
        "3. **124126 的历史差距已缩小。** 主卡 NC-F1 为 53.50%，Case RAG 为 48.92%，kNN10 为 51.98%。主卡对 kNN10 的差值为 +1.52 个百分点，95% 区间 [−1.50, +4.69]，尚不能确认超过。旧版 v4 三层 10K 约 39.6% 只作历史参照，未读取旧预测或做跨版配对。",
        f"4. **保留主卡和匹配检索对照，暂缓大规模 LLM 溯因。** N=500 主卡 NC-F1 {m(500,MAIN):.2f}%，相对 ExpeL {_ci(paired(MAIN,'expel'))}，Holm p={paired(MAIN,'expel')['p_holm']:.4f}，相对 kNN10 {_ci(paired(MAIN,'knn_k10'))}。训练内选出的 K=40 对主卡 NC-F1 {_ci(diff[nc])}、F1 {_ci(diff[f1])}，精确匹配规则的联合收益未迁移。引导对无过滤检索 NC-F1 {_ci(comp[nc])}、F1 {_ci(comp[f1])}，不能将整体收益归因于原型过滤。建议先验证路由及规则的跨批稳定性，再考虑小规模盲评。所有结果只衡量与既有处方的统计重合，不能证明用药合理性、疗效或安全性。",
        "差值及区间均为百分点。以下主卡指训练内选定的 global_card_plus_d0，纯卡固定展示质心路由 card_only。各分支均完整列出，未据验证结果更改版本或选型。",
        table(["N", "纯卡 NC-F", "主卡 NC-F", "K10 / Δ", "K20 / Δ", "K40 / Δ", "主卡 F15", "K40 F15"],
              [[n, f"{m(n,PURE):.2f}", f"{m(n,MAIN):.2f}",
                *(f"{m(n,a):.2f} / {m(n,a)-m(n,MAIN):+.2f}" for a in (f"L2_K{k}_all" for k in KS)),
                f"{m(n,MAIN,f1):.2f}", f"{m(n,'L2_K40_all',f1):.2f}"] for n in N_GRID]),
        "## 数据与评分边界",
        "本轮只使用已核验的 1,800 行缓存 p1_3doc_train_val.jsonl、三份既有训练初稿、18 份既有验证预测和本实验的 v5 检查点。缓存 SHA-256 为 " + EXPECTED_CACHE_SHA256 + "。未访问其他病例来源，冻结集交集为零沿用前次核验。离线 CPU，BLAS 最多 2 线程，LLM、API、Judge、网络及 GPU 调用均为零。d0 沿用 P1 输出，部署若需生成新初稿会另有成本。",
        "三医各按 order 0–499 与 0–99 核对有序训练和验证，按唯一 case_id 重排各文件。跨医训练与验证 text_key 交集为 0，验证共 300 个独立簇。每个 N 仅取本医前 N 行，各前缀在同一验证集评分。训练固定 seed=42，按 text_key 分五折。折内独立构建词表、IDF、簇、core、路由和卡片。选定参数后以完整前缀重拟合。没有用验证处方路由、筛词或调整阈值。",
        table(["医生", "训练簇", "验证簇", "重排位置数", "初稿失败/空", "验证失败/空", "dict 药名行", "拒收项"],
              [[d, a["train_text_key_clusters"], a["val_text_key_clusters"],
                sum(f["position_mismatches_reordered_by_id"] for f in a["files"].values()),
                f"{a['files']['d0_train']['failed_rows']}/{a['files']['d0_train']['empty_rows']}",
                "/".join(str(sum(a["files"][b][key] for b in BASELINES)) for key in ("failed_rows", "empty_rows")),
                sum(f["dict_herb_rows"] for f in a["files"].values()), sum(f["rejected_herb_items"] for f in a["files"].values())]
               for d,a in audit["doctors"].items()]),
        "124126 有 1 行训练初稿被标记失败，按空初稿保留位置。无新生成或重试。药名经 HerbNormalizer 规范化并保序去重，兼容字典中的 name / herb。P5 分母为 5，F15 按前 15 味计算，精确率分母固定为 15。NC-P、NC-R、NC-F 从前 15 味和真值中分别剔除训练内出现率 ≥40% 的核心药，按剩余集合计算，双方皆空为 1、单侧空为 0。NC-F30/50 改用 ≥30%/50%。Cov5 为前五预测药的并集大小除以本医训练药表大小。先逐例平均，再三医等权，Cov5 直接按医计算。指标均为百分数。",
        "## 主方与路由诊断",
        "y 用二值药向量乘 log((N+1)/(df+1))+1，再 L2 归一。x 用 char_wb 2–4 gram TF-IDF，次线性词频，min_df=2，至多 80,000 维。两侧同 C、seed=42、KMeans 10 次初始化，初始簇数受样本数除以 3 及处方种类数约束。少于三例的簇归并到最近有效中心后重算统计。表中实 C 为五个训练折范围，另列全前缀 y 实 C。每折对全部同簇无序病例对的处方集合 Jaccard 按对数加权，随后五折等权。各路由命中依次为 Top1/2/3，参照为同折留出 y 与训练 y 中心内积最大的簇。",
    ]
    clusters, settings, diag_rows, rules_rows, budgets = [], [], [], [], []
    for n in N_GRID:
        for d in DOCTORS:
            r = results[d][n]
            for c in C_GRID:
                audits = r["cluster_audits"][str(c)]
                counts = [[a[s + "_cluster_merge"]["actual_cluster_count"] for a in audits] for s in "yx"]
                hits = ["/".join(f"{100*r['oos_diagnostic'][f'{c}|{route}|top{k}']['router_topk_hit_against_y_nearest_reference']:.1f}"
                                 for k in TOP_K) for route in ROUTES]
                full = r["cards_by_C"].get(str(c))
                clusters.append([n, d, c, *(f"{min(v)}–{max(v)}" for v in counts), len(full) if full else "—",
                                 *(f"{100*jaccard(r,c,s):.2f}" for s in "yx"), *hits])
            entry = r["diagnosis_only"]
            diag_rows.append([n, d, *(f"{100*entry[key]:.2f}" for key in
                                  ("top1_hit","topk_hit","x_f1","oracle_f1","x_nc","oracle_nc"))])
            for name in ARMS:
                a = r["arms"][name]
                cfg = a["config"]
                c = cfg["requested_C"]
                settings.append([n, d, name, cfg["route"].removeprefix("router_"), c, len(r["cards_by_C"][str(c)]),
                                 cfg["top_k"],cfg["w_d0"],*(f"{100*cfg[k]:.2f}" for k in ("f1@15","nc_f1@15","joint_f1_nc"))])
            rule = r["rule_summary"]
            rules_rows.append([n,d,rule["raw_proposals"],rule["unique_candidates"],rule["unique_clauses"],rule["unique_static"],
                               rule["selected_by_type"].get("clause",0),rule["selected_by_type"].get("static",0),
                               "/".join(str(rule["selected_by_op"].get(k,0)) for k in ("ADD","SUPPRESS","REPLACE")),
                               "/".join(f"{100*rule['train_complement_joint'][str(k)]:.2f}" for k in KS),rule["selected_K"]])
            for k in KS:
                a = r["rule_budget_arms"][f"L2_K{k}_all"]
                budgets.append([n,d,k,a["actual_K"],a["triggered_cases"],f"{a['mean_rules_triggered']:.2f}",
                                a["changed_cases"],*(f"{100*a['delta_vs_base'][f]:+.2f}" for f in FIELDS),
                                a["pure_skill_library_estimate_tokens"],a["pure_skill_library_utf8_bytes"],
                                _pair(a,"context_tokens"),_pair(a,"context_utf8_bytes"),
                                "/".join(str(r["rule_budget_arms"][f"L2_K{k}_{b}"]["clipped_cases"]) for b in BUDGETS)])
    report += [
        table(["N","医生","请求 C","折 y","折 x","全 y","J y","J x","质心命中","锚点命中","线性命中"], clusters),
        "质心路由使用 x 到处方簇的 x 质心余弦，medoid 路由仅取每卡最接近 x 质心的两个训练样本与查询的最大余弦。线性路由为 L2 多类 logistic，正则参数 C=1，仅输出原型概率。Top-k 内归一加权，未调温。纯卡不使用查询 d0 补槽。融合先剔除所选正权卡抑制药，再按 1/log₂(名次+1) 赋分，卡权重 1−w，初稿权重 w。每医每 N 在 3 个 C × 3 路由 × 3 个 k ×（纯卡或融合 w=0/0.25/0.5/0.75/1）共 162 个组合中，以训练折外 joint=0.5 F1+0.5 NC-F1 最大选择。并列依次偏好较小 C、k、路由字典序与较小 w。完整网格在各切片 grid。",
        "下表在独立的外折内用内五折选择融合参数，诊断时去掉 d0 比较 x 加权卡和 y 辅助单卡，两者卡数可以不同。诊断值只在训练数据上计算，不参与选择。",
        table(["N","医生","Top1","所选 Top-k","x F15","y 辅助 F15","x NC-F","y 辅助 NC-F"],diag_rows),
        "### OOS 所选配置",
        table(["N","医生","分支","路由","C","实 C","k","w","F15","NC-F","联合"], settings),
        "## 随症规则的来源、去重和预算",
        "strict_clause 在标点处分段、去空白，抽取完整 2–12 字短分句，同时在分句内查找 v4 内置静态规范词及完整别名，优先长词，归一去重。任意截取的片段不参与。候选生成、互补验证和最终执行使用同一匹配器。训练残差取自五折外推的 card_plus_d0。每个外折另用其余数据做内五折，在 135 个融合配置中校准，外折病例不参与其上游选权、拟合或核心药统计。按训练 OOS 前 15 的漏药中分数最高两味提 ADD，多药中分数最低两味提 SUPPRESS，首对提 REPLACE。单次增减 0.35，减至最低 0。",
        "每批独立提出至少有两例残差支持的候选。规范条件与动作完全相同即合并，记录各批支持。验证排除所有提出批，互补命中行只数一次。EB 以 0 为先验、强度 10，单条联合差总和除以命中数加 10。仅保留正值，按命中数乘收缩差排序，逐条复算相对已选策略的增量，仍为正才加入。每个动作只改动非来源批的命中行。联合分是筛选依据，受同池重复选择影响，不能当独立泛化成绩。K 取联合分最高前缀，同分取较小 K。124126 在 N=500 的“便秘→抑制山茱萸”五批均提出，合并为一条后互补支持为零，未入选，不占 K、收益或文本。",
        table(["N","医生","批提案","唯一","整句","静态","入选整句","入选静态","加/抑/换","联合 K10/20/40","所选 K"],rules_rows),
        "每张卡展示 P≥0.25 的前 18 味，不足 12 味时保留全部达标项。实际打分使用完整簇内频率，包括其余低频药。抑制药要求簇内初稿至少出现 3 次，FP 后验≥0.80，先验为相应训练集初稿全部误报次数除以全部预测药次，强度 20。卡分跳过本卡抑制项。线索及锚点摘要供阅读，路由由数值向量计算。",
        "v5.2 以 P1 estimate_tokens 和 UTF-8 字节分别计量。原型正文、完整频次尾表、抑制项、标题、分隔符、静态线索、两枚锚点摘要及唯一规则的完整条件和证据全部计入。非静态短句在内存中按原长度计费，落盘时仅保留摘要编号。每例先取路由卡，再取训练排序中能放下的最长规则前缀并重新执行。全库是全部卡加唯一规则各一次，预算约束每次读取。当前查询、已有初稿本身、系统提示及索引均不计入技能阅读。此口径较早期只展示主方的卡片更完整，原始主卡预测未动。",
        "下表各行适用于全量及 3K/5K/8K，末列列出三档被裁剪的例数。每档 2,700 例次均未裁剪，全量最大 2,969 tokens，三个预算分支与全量逐例同分。变化指前 15 集合变化，触发列按每医 100 例计。实际 K 可能小于请求值。",
        table(["N","医生","K","实 K","触发例","每例触发","变化例","ΔNC-F","ΔF15","库 tokens","库 B","例 tokens 均/峰","例 B 均/峰","裁剪 3/5/8"],budgets),
    ]

    report += [
        "## 验证全指标与阅读成本",
        "每张表的 B 指 UTF-8 字节。每例列为均值/最大值，库列为单医完整技能库的均值/最大值。d0 与 kNN10 额外阅读文本记 0，后者仍需要病例索引。破折号表示不适用或无法复原。旧基线的病例参考区按每例最多 320 字加省略号、专家药名、标题与分隔符估算，RAG 相似度按同宽两位小数估算。ExpeL 见解正文不在白名单内，无法给出完整阅读成本。检索行每例列已合计主卡和五例，库列只计主卡。",
        "P1 Casebook 元数据 memory_tokens_clipped 是按条对裁剪后的文本、换行、药名计数再求和。已从获准训练前缀按池内顺序重算，全部 600 行相符。原口径不含记录标题和分隔符，主表采用完整参考区估算，故两者不同。",
        table(["方法",*DOCTORS,"P1 三医均值","历史值"], [[b,*(int(bases[d][b]["p1_clipped"]) for d in DOCTORS),
                f"{_mean(bases[d][b]['p1_clipped'] for d in DOCTORS):.2f}",old] for b,old in (("casebook_10",3218),("casebook_25",7826))]),
        table(["同验证集基线","原 NC-F","复算 NC-F","Δ 百分点"],
              [[b,f"{100*v:.1f}",f"{m(500,b):.3f}",f"{m(500,b)-100*v:+.3f}"] for b,v in HISTORICAL_NC40.items()]),
    ]
    for n in N_GRID:
        report += [f"### N={n} 三医等权宏平均", _metrics_table(macro[n])]
    for d in DOCTORS:
        report += [f"### N=500 医生 {d}", _metrics_table(summary["by_doctor_n500"][d])]
    cost_rows, index_rows = [], []
    for label, docs in [("宏平均", DOCTORS), *((d,[d]) for d in DOCTORS)]:
        for name in GUIDED:
            arms = [retrieval[d][name] for d in docs]
            details = [x for a in arms for x in a["details"]]
            parts = [_summarize_costs([r[k] for r in details]) for k in ("card","retrieval")]
            total = _summarize_costs(details)
            no_anchor = _summarize_costs([x["without_anchors"] for d in docs for x in results[d][500]["arms"][MAIN]["details"]])
            cost_rows.append([label,name,f"{_mean(x['candidate_case_count'] for x in details):.1f}",
                              *(_pair(p,"context_"+key) for key in ("tokens","utf8_bytes") for p in (no_anchor,*parts,total))])
    for d in DOCTORS:
        a = retrieval[d][GUIDED[0]]
        main = results[d][500]["arms"][MAIN]
        cfg = main["config"]
        cards = results[d][500]["cards_by_C"][str(cfg["requested_C"])]
        index_rows.append([d,cfg["requested_C"],len(cards),cfg["top_k"],cfg["w_d0"],a["eligibility_topk"],
                           a["w_knn"],a["training_cases_accessed"],a["sparse_index_bytes"],
                           f"{100*retrieval[d]['selection']['best_oos_guided']['joint_f1_nc']:.2f}"])
    report += [
        "## 匹配检索与额外存储",
        "两臂固定同医 N=500 主卡及同一 x 特征、余弦、k=5 和融合权重。训练五折 OOS 在 Top2/3 与五档权重的组合中最大化联合指标，无过滤对照沿用同一权重。按相似度归一投票，主卡融合分与邻居药票各自除以最大值再加权。引导只允许预测原型的成员入围，无过滤允许全部 500 例。当前实现先计算全部相似度再过滤，候选缩小不代表计算加速。每例均取满五例。",
        "两臂需额外访问 500 份训练 x 及其处方，保存训练向量索引、原型成员关系和药名列表。下表 CSR 字节仅含 data、indices、indptr，未计文本、药名、词典、IDF、容器等。即使纯卡也需要向量化器及质心矩阵、每卡两行锚点向量或线性系数。它们在文本库之外。主卡 centroid 实际路由不必读取原始病例。",
        table(["医生","C","实 C","主卡 k","初稿 w","过滤 k","检索 w","训练例","CSR B","引导 OOS 联合"],index_rows),
        "检索正文按五份完整训练文本加各自药名、检索标题和分隔符序列化。每个总量都将主卡和检索内容拼接后重新调用估算器，取整可能造成分项之和与总量相差一个 token。无锚卡列为移除锚点摘要的参考值，总量计入锚点。实际执行使用向量与药票，列出等价阅读长度，不代表发生了模型调用。旧检索缓存只统计五份 x，已逐例对齐旧长度并核对全部 600 条 Top30 预测。",
        table(["组","方法","候选均","无锚卡 t","卡 t","检索 t","合计 t","无锚卡 B","卡 B","检索 B","合计 B"],cost_rows),
        "## N=500 配对统计",
        "同医同例对齐后以 text_key 为簇，每医独立有放回抽取 100 簇，三医等权。seed=42，5,000 次。95% 区间取配对差的百分位数，双侧 p 比较中心化重采样差的绝对值与观测绝对差，分子分母均加一。NC-F 和 F15 各自构成一个 Holm 族，每族含 7 个主卡分支、12 个 K/预算分支和 2 个检索分支各对 6 条基线，共 126 项。重复的主卡与相同预算分支仍保留，校正偏保守。区间为逐项区间，显著性以校正 p 判断。方法间附加比较与单医分析为探索性，未并入主族。",
        table(["方法差","Δ NC-F [95% CI]","Δ F15 [95% CI]"],
              [[name + " − 主卡",_ci(v[nc]),_ci(v[f1])] for name,v in stats["vs_main"].items()] +
              [["引导 − 无过滤",_ci(comp[nc]),_ci(comp[f1])]]),
        "### 124126 同医配对",
        table(["方法","基线","Δ NC-F [95% CI]","Δ F15 [95% CI]"],
              [[v["arm"],v["baseline"],_ci(v[nc]),_ci(v[f1])] for v in stats["doctor_124126_key_contrasts"]]),
        "### 三医宏平均全配对",
        table(["方法","基线","Δ NC-F [95% CI]","NC p_holm","Δ F15 [95% CI]","F15 p_holm"],
              [[a,b,_ci(x),f"{x['p_holm']:.5f}",_ci(y),f"{y['p_holm']:.5f}"]
               for a in [MAIN,*GUIDED,*[r for r in ARMS if r != MAIN],*L2] for b in BASELINES
               for x,y in [(paired(a,b),paired(a,b,f1))]]),
        "## 脱敏训练样卡",
        "按主卡训练簇优先含抑制项、再按例数降序及簇号抽取。下列仅展示主方，计费包含完整尾表。卡号从 1 起，JSON 的 cluster、members、anchor_rows、route_order 和批号均从 0 起。主方、抑制、锚点与高频词归属该卡。随症规则为同医全部卡共享，专属规则无。按训练排名示例展示静态词，整句仅以数量报告。来源 B 后为批号，乘号后为来源支持例数，互补支持排除了所有来源批。动作只反映训练统计，不应用于临床处方。",
    ]
    printed = set()
    for d, count in (("124126",2),("108635",1)):
        r = results[d][500]
        cards = r["cards_by_C"][str(r["selected"][MAIN]["requested_C"])]
        for card in sorted(cards, key=lambda c:(not c["suppress_herbs"],-c["n"],c["cluster"]))[:count]:
            sample = []
            for rule in r["selected_rules"]:
                if rule["trigger_type"] != "static" or rule_key(rule) in printed:
                    continue
                printed.add(rule_key(rule))
                sample.append(serialize_rule(rule))
                if len(sample) == 2:
                    break
            fence = chr(96) * 3
            report += [f"### 医生 {d} · 簇内 {card['n']} 例",
                       "\n".join([fence+"text",serialize_card(card,include_tail=False),
                                   "共享随症规则节选（该卡专属规则无）",*(sample or ["无可展示静态规则"]),fence])]
    report += [
        "## 复现与审计",
        "运行 python -B -m pytest -p no:cacheprovider tests/test_archskill.py -q，再运行 python -B scripts/analyze_archskill_bound.py。只读上述白名单，所有复现文件位于 runs/archskill_v5_bound/。原根目录 slice 与 retrieval 是冻结的 v5.1 主卡、检索输入，旧规则与旧成本不用于本表。strict_clause/ 下同名切片给出 v5.2 的 grid、folds、selected、逐例得分、裁剪前后开销、触发排名及脱敏规则。rules 文件保留逐条去重来源、互补各批支持和筛选原因，nested 文件保存两层折分与内层配置。统计见 statistical_tests.json，汇总见 results_summary.json，输入核验见 input_audit.json。重用同一验证集比较多个版本仍有研究选择偏差，尚需独立样本复核。",
        table(["冻结文件","SHA-256"], list(summary["frozen_n500_sha256"].items())),
    ]
    text = "\n\n".join(report) + "\n"
    assert "短句#" not in text and "router_centroid|" not in text and text.count("共享随症规则节选") == 3
    summary["markdown"] = verify_markdown(text)
    return text


def run():
    results, bases, retrieval, audit, stats, summary = prepare()
    report = render_report(results, bases, retrieval, audit, stats, summary)
    atomic_json(RUN / "baseline_results.json", bases)
    atomic_json(RUN / "statistical_tests.json", stats)
    atomic_json(RUN / "results_summary.json", summary)
    path = ROOT / "reports/p3_archskill_v5_bound.md"
    tmp = RUN / "report.md.tmp"
    tmp.write_text(report, encoding="utf-8")
    os.replace(tmp, path)
    assert path.read_text(encoding="utf-8") == report
    print("Report verified", summary["markdown"])


if __name__ == "__main__":
    run()



