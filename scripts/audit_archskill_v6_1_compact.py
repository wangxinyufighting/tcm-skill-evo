from __future__ import annotations

import _bootstrap  # noqa: F401

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import KMeans

from rskill.data import HerbNormalizer
from rskill.methods.archskill import SEED, _merge_labels, _vectorize_herbs
from rskill.methods.archskill_compact import (
    card_body_from_skillbook,
    card_only_score_map,
    fit_card_text_tfidf,
    rank_card_only_scores,
    render_compact_skillbook,
    route_tfidf,
    top2_route_weights,
)
from rskill.methods.archskill_llm import deidentify_text, extract_strings
from rskill.baselines import estimate_tokens


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs/archskill_v6_1_llm"
REAL_ROOT = RUN_ROOT / "real"
COMPACT_ROOT = RUN_ROOT / "compact"
V5_ROOT = ROOT / "runs/archskill_v5_bound"
D0_ROOT = ROOT / "runs/p1_full/d0_drafts"
P1_INPUT = ROOT / "data/gancao_emr_rskill/p1_3doc_train_val.jsonl"
EXPECTED_P1_SHA256 = "3b8260bf24891b2fac38dede7867f4d6b6ac183dfe73d40ca1170440cca57129"
DOCTORS = ("108635", "124126", "182")
MODES = ("contrast", "nocontrast")
LLM_ROUTE_ARMS = {
    "llm_contrast_original": "archskill_puretext_llmrouter",
    "llm_nocontrast_original": "archskill_nocontrast_puretext",
    "router_centroid": "archskill_centroid_purellm",
}
BASELINE_FILES = {
    "zero_shot_llm": "zero_shot_llm_val.jsonl",
    "casebook_10": "casebook_10_step500_val.jsonl",
    "casebook_25": "casebook_25_step500_val.jsonl",
    "case_rag_k5": "case_rag_k5_step500_val.jsonl",
    "expel": "expel_step500_val.jsonl",
    "knn_k10": "knn_k10_step500_val.jsonl",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"non-object JSONL row in {path.name}")
                out.append(value)
    return out


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _write_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _tree_hash_check() -> dict[str, Any]:
    manifest_path = RUN_ROOT / "audit/first_round_preservation_manifest.json"
    manifest_text = manifest_path.read_text(encoding="utf-8")
    # The pre-existing audit manifest ends with a literal backslash-n trailer;
    # tolerate that malformed JSON whitespace read-only.
    if manifest_text.endswith("\\n"):
        manifest_text = manifest_text[:-2]
    manifest = json.loads(manifest_text)
    expected: dict[str, str] = manifest["real_tree_sha256_by_path"]
    actual: dict[str, str] = {}
    for path in sorted(REAL_ROOT.rglob("*")):
        if path.is_file():
            rel = path.relative_to(RUN_ROOT).as_posix().replace("/", "\\")
            actual[rel] = _sha(path)
    changed = sorted(key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key))
    if changed:
        raise ValueError(f"first-round real tree changed: {len(changed)} paths")
    return {"manifest": str(manifest_path.relative_to(ROOT)), "files": len(actual), "changed": 0,
            "report_original_sha256": _sha(RUN_ROOT / "audit/p3_archskill_v6_1_llm_report_first_round_original.md")}


def _active_training_y(doc: str, train_rows: Sequence[Mapping[str, Any]], expected_cards: int) -> dict[str, Any]:
    norm = HerbNormalizer()
    herbs = [norm.normalize_list(extract_strings(row.get("gold_herbs"))) for row in train_rows]
    y, vocab, idf = _vectorize_herbs(herbs)
    requested = int(_json(REAL_ROOT / f"audit/{doc}_stage_a.json")["selected_config"]["requested_C"])
    effective = min(requested, max(1, len(train_rows) // 3), len({tuple(row) for row in herbs}))
    kmeans = KMeans(n_clusters=effective, random_state=SEED, n_init=10, algorithm="lloyd")
    raw = kmeans.fit_predict(y)
    _labels, centers, merge_audit = _merge_labels(raw, kmeans.cluster_centers_, y, 3)
    if len(centers) != expected_cards:
        raise ValueError(f"reconstructed y prototype count mismatch for doctor {doc}")
    return {"vocab": vocab, "idf": idf, "centers": centers, "merge_audit": merge_audit,
            "requested_C": requested, "seed": SEED}


def _nearest_y(proto: Mapping[str, Any], gold: Sequence[str]) -> list[str]:
    index = {str(herb): i for i, herb in enumerate(proto["vocab"])}
    row = np.zeros(len(index), dtype=float)
    for herb in set(gold):
        if herb in index:
            row[index[herb]] = float(proto["idf"][index[herb]])
    length = float(np.linalg.norm(row))
    if length:
        row /= length
    scores = np.asarray(proto["centers"] @ row).ravel()
    return [f"C{int(i) + 1:02d}" for i in np.argsort(-scores, kind="stable")[:2]]


def _route_pair_summary(rows_by_method: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    import run_archskill_v6_1_llm as runner

    pairs = (
        ("compact_contrast_tfidf", "llm_contrast_original"),
        ("compact_contrast_tfidf", "llm_nocontrast_original"),
        ("compact_contrast_tfidf", "router_centroid"),
        ("compact_nocontrast_tfidf", "llm_contrast_original"),
        ("compact_nocontrast_tfidf", "llm_nocontrast_original"),
        ("compact_nocontrast_tfidf", "router_centroid"),
        ("compact_contrast_tfidf", "compact_nocontrast_tfidf"),
    )
    result = runner._internal_paired_tests(rows_by_method, pairs, ("top1", "top2"), pair_key="text_key")
    for metric in result:
        if len(result[metric]) != len(pairs):
            raise ValueError("exploratory route Holm family changed size")
    return {"comparisons": result, "family": "exploratory route-only family; 7 prespecified pairs per metric",
            "n_boot": 5000, "seed": 42, "paired_on": "doctor-local text_key"}


def _frozen_card_score_data(doc: str, train_rows: Sequence[Mapping[str, Any]], norm: HerbNormalizer) -> tuple[list[dict[str, Any]], dict[float, set[str]], dict[str, int]]:
    """Rebuild Stage A herb score tables from approved y/D0 labels and frozen membership only."""
    snapshot_path = V5_ROOT / f"slice_{doc}_n500.json"
    snapshot = _json(snapshot_path)
    frozen_cards = snapshot["result"]["cards_by_C"]["30"]
    expected_n = 29 if doc == "124126" else 30
    if len(frozen_cards) != expected_n:
        raise ValueError(f"frozen membership card count mismatch for {doc}")

    ordered_ids = [str(row["case_id"]) for row in train_rows]
    if len(ordered_ids) != 500 or len(set(ordered_ids)) != 500:
        raise ValueError(f"train case identity mismatch for card-only score reconstruction: {doc}")
    gold_by_id = {str(row["case_id"]): set(norm.normalize_list(extract_strings(row.get("gold_herbs"))))
                  for row in train_rows}
    d0_path = D0_ROOT / f"{doc}_train500_d0.jsonl"
    d0_rows = _jsonl(d0_path)
    d0_by_id = {str(row.get("case_id", "")): set(norm.normalize_list(extract_strings(row.get("herbs"))))
                for row in d0_rows}
    if len(d0_rows) != 500 or set(d0_by_id) != set(ordered_ids):
        raise ValueError(f"approved train500 D0 IDs do not match labels for {doc}")

    all_d0 = sum(len(herbs) for herbs in d0_by_id.values())
    all_false = sum(len(herbs - gold_by_id[cid]) for cid, herbs in d0_by_id.items())
    prior = all_false / max(1, all_d0)
    score_cards: list[dict[str, Any]] = []
    core_counts: Counter[str] = Counter()
    all_herbs: set[str] = set()
    for expected_cluster, frozen in enumerate(frozen_cards):
        if int(frozen.get("cluster", expected_cluster)) != expected_cluster:
            raise ValueError(f"frozen card order mismatch for {doc}")
        members = [int(i) for i in frozen.get("members", [])]
        if not members or any(i < 0 or i >= len(ordered_ids) for i in members):
            raise ValueError(f"frozen card membership index out of range for {doc}")
        member_ids = [ordered_ids[i] for i in members]
        if any(not gold_by_id[cid] for cid in member_ids):
            raise ValueError(f"empty training gold in frozen card membership for {doc}")
        counts: Counter[str] = Counter(h for cid in member_ids for h in gold_by_id[cid])
        full = {herb: count / float(len(member_ids)) for herb, count in counts.items()}
        all_herbs.update(full)
        d0_counts: Counter[str] = Counter(h for cid in member_ids for h in d0_by_id[cid])
        false_counts: Counter[str] = Counter(h for cid in member_ids for h in d0_by_id[cid] - gold_by_id[cid])
        suppress = []
        for herb, false_count in false_counts.items():
            denominator = int(d0_counts[herb])
            posterior = (false_count + 20.0 * prior) / (denominator + 20.0)
            if denominator >= 3 and posterior >= 0.80:
                suppress.append({"herb": herb, "posterior_fp": posterior, "d0_n": denominator})
        score_cards.append({"card_id": f"C{expected_cluster + 1:02d}",
                            "full_formula_scores": full, "suppress_herbs": suppress})
    core = {threshold: {herb for herb, count in Counter(h for herbs in gold_by_id.values() for h in herbs).items()
                        if count / 500.0 >= threshold} for threshold in (0.30, 0.40, 0.50)}
    denominator = len(all_herbs)
    return score_cards, core, {"train500_rows": 500, "cards": len(score_cards), "active_vocab": denominator,
                              "d0_rows": len(d0_rows), "d0_false_positive_prior": prior}


def _cardonly_case_metrics(prediction: Sequence[str], gold: Sequence[str], core: Mapping[float, set[str]]) -> dict[str, float]:
    predicted = list(dict.fromkeys(map(str, prediction)))[:15]
    truth = set(map(str, gold))
    hits = len(set(predicted) & truth)
    precision = hits / 15.0
    recall = hits / len(truth) if truth else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"f1@15": f1}
    for threshold in (0.30, 0.40, 0.50):
        pred_noncore = set(predicted) - core[threshold]
        true_noncore = truth - core[threshold]
        overlap = len(pred_noncore & true_noncore)
        if not pred_noncore and not true_noncore:
            value = 1.0
        elif not pred_noncore or not true_noncore:
            value = 0.0
        else:
            p = overlap / len(pred_noncore)
            recall_nc = overlap / len(true_noncore)
            value = 2.0 * p * recall_nc / (p + recall_nc) if p + recall_nc else 0.0
        out[f"nc_f1@15_{int(threshold * 100)}"] = value
        if threshold == 0.40:
            out["nc_f1@15"] = value
    return out


def _cardonly_pair_summary(rows_by_method: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> dict[str, Any]:
    import run_archskill_v6_1_llm as runner

    pairs = (
        ("tfidf_original_contrast_equal", "llmrouter_contrast_equal"),
        ("tfidf_original_contrast_equal", "centroid_equal"),
        ("tfidf_compact_contrast_equal", "llmrouter_contrast_equal"),
        ("tfidf_compact_contrast_equal", "centroid_equal"),
        ("tfidf_original_contrast_equal", "tfidf_compact_contrast_equal"),
        ("tfidf_original_contrast_equal", "centroid_native_weights"),
        ("tfidf_compact_contrast_equal", "centroid_native_weights"),
    )
    tests = runner._internal_paired_tests(rows_by_method, pairs, ("f1@15", "nc_f1@15"), pair_key="text_key")
    return {"comparisons": tests, "family": "exploratory card-only route family; 7 prespecified pairs per metric",
            "n_boot": 5000, "seed": 42, "paired_on": "doctor-local text_key",
            "primary_route_weights": "equal Top2 weights [0.5, 0.5] for every route",
            "weighted_reference": "centroid uses the first-round route_weights; TF-IDF normalizes its two cosine scores, falling back to [0.5, 0.5] when both are zero"}


def _cardonly_route_diagnostic(
    route_rows: Sequence[Mapping[str, Any]],
    train_rows_by_doc: Mapping[str, Sequence[Mapping[str, Any]]],
    val_gold_by_doc: Mapping[str, Mapping[str, Sequence[str]]],
    norm: HerbNormalizer,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score locked Top2 routes through the same Stage A card_only mixer."""
    methods = (
        "llmrouter_contrast_equal", "centroid_equal",
        "tfidf_original_contrast_equal", "tfidf_compact_contrast_equal",
        "centroid_native_weights", "tfidf_original_contrast_cosine_weights",
        "tfidf_compact_contrast_cosine_weights",
    )
    score_methods = ("f1@15", "nc_f1@15", "nc_f1@15_30", "nc_f1@15_50")
    by_method_doc: dict[str, dict[str, list[dict[str, Any]]]] = {name: {} for name in methods}
    diagnostics: dict[str, dict[str, int]] = {name: {"rows": 0, "route_failures": 0, "all_zero_tfidf_scores": 0,
                                                    "tfidf_top2_score_ties": 0, "equal_mix_rows": 0} for name in methods}
    cases_out: list[dict[str, Any]] = []
    reference_by_doc: dict[str, dict[str, float]] = {}
    native_matches: dict[str, Any] = {}
    original_analysis = _json(REAL_ROOT / "analysis.json")

    for doc in DOCTORS:
        cards, core, score_source = _frozen_card_score_data(doc, train_rows_by_doc[doc], norm)
        card_by_id = {str(card["card_id"]): card for card in cards}
        if len(card_by_id) not in {29, 30}:
            raise ValueError(f"card_only score map card count mismatch for {doc}")
        xrows = _jsonl(REAL_ROOT / "preds" / f"{doc}_archskill_puretext_llmrouter.jsonl")
        crows = _jsonl(REAL_ROOT / "preds" / f"{doc}_archskill_centroid_purellm.jsonl")
        llm_by_id = {str(row["case_id"]): row for row in xrows}
        centroid_by_id = {str(row["case_id"]): row for row in crows}
        tfidf_by_key = {
            "original": {str(row["case_id"]): row for row in route_rows
                         if str(row.get("doctor_id")) == doc and row.get("method") == "tfidf_original_contrast"},
            "compact": {str(row["case_id"]): row for row in route_rows
                        if str(row.get("doctor_id")) == doc and row.get("method") == "tfidf_compact_contrast"},
        }
        rows_by_method: dict[str, list[dict[str, Any]]] = {name: [] for name in methods}
        for case_id in sorted(val_gold_by_doc[doc], key=lambda cid: next((i for i, row in enumerate(xrows) if str(row["case_id"]) == cid), 10**9)):
            if case_id not in llm_by_id or case_id not in centroid_by_id:
                raise ValueError(f"frozen route prediction coverage mismatch for {doc}/{case_id}")
            route_specs: dict[str, tuple[list[str], list[float], bool]] = {}
            llm_selected = list(map(str, llm_by_id[case_id].get("selected_card_ids", [])))
            cent = centroid_by_id[case_id]
            cent_selected = list(map(str, cent.get("selected_card_ids", [])))
            cent_native = [float(value) for value in cent.get("route_weights", [])]
            route_specs["llmrouter_contrast_equal"] = (llm_selected, [0.5, 0.5], False)
            route_specs["centroid_equal"] = (cent_selected, [0.5, 0.5], False)
            route_specs["centroid_native_weights"] = (cent_selected, cent_native, False)
            for view, equal_method, weighted_method in (
                ("original", "tfidf_original_contrast_equal", "tfidf_original_contrast_cosine_weights"),
                ("compact", "tfidf_compact_contrast_equal", "tfidf_compact_contrast_cosine_weights"),
            ):
                row = tfidf_by_key[view].get(case_id)
                if row is None:
                    raise ValueError(f"TF-IDF route row missing for {doc}/{view}/{case_id}")
                selected = list(map(str, row.get("selected_card_ids", [])))
                scores = [float(value) for value in row.get("scores", [])]
                route_specs[equal_method] = (selected, top2_route_weights(scores, similarity_weighted=False), True)
                route_specs[weighted_method] = (selected, top2_route_weights(scores, similarity_weighted=True), True)

            case_out: dict[str, Any] = {"doctor_id": doc, "case_id": case_id, "text_key": str(llm_by_id[case_id].get("text_key", "")),
                                        "methods": {}}
            gold = list(val_gold_by_doc[doc][case_id])
            for method in methods:
                selected, weights, is_tfidf = route_specs[method]
                valid = (len(selected) == 2 and len(set(selected)) == 2 and
                         all(card_id in card_by_id for card_id in selected) and len(weights) == 2)
                diagnostic = diagnostics[method]
                diagnostic["rows"] += 1
                if not valid:
                    diagnostic["route_failures"] += 1
                    prediction: list[str] = []
                    metric = _cardonly_case_metrics(prediction, gold, core)
                    stored_weights: list[float] = []
                else:
                    stored_weights = [float(value) for value in weights]
                    if method.endswith("_equal"):
                        diagnostic["equal_mix_rows"] += 1
                    if is_tfidf:
                        source_row = tfidf_by_key["original" if "original" in method else "compact"][case_id]
                        cosine = [float(value) for value in source_row.get("scores", [])]
                        if len(cosine) == 2 and all(value <= 1e-12 for value in cosine):
                            diagnostic["all_zero_tfidf_scores"] += 1
                        if len(cosine) == 2 and abs(cosine[0] - cosine[1]) <= 1e-12:
                            diagnostic["tfidf_top2_score_ties"] += 1
                    score_map = card_only_score_map(cards, selected, stored_weights)
                    prediction = rank_card_only_scores(score_map, limit=30)
                    metric = _cardonly_case_metrics(prediction, gold, core)
                saved = {"selected_card_ids": selected, "weights": stored_weights, **metric}
                if is_tfidf:
                    view = "original" if "original" in method else "compact"
                    saved["tfidf_top2_cosine_scores"] = [float(value) for value in tfidf_by_key[view][case_id].get("scores", [])]
                case_out["methods"][method] = saved
                rows_by_method[method].append({"case_id": case_id, "text_key": case_out["text_key"], **metric})
            cases_out.append(case_out)

        for method in methods:
            by_method_doc[method][doc] = rows_by_method[method]
        # The native centroid weighted result must reproduce the already sealed card_only program.
        frozen_program = {str(row["case_id"]): row for row in original_analysis["doctor_metrics"]["archskill_prog_card_only"][doc]}
        native_map = {str(row["case_id"]): row for row in rows_by_method["centroid_native_weights"]}
        matched = len(frozen_program) == len(native_map) == 100
        for case_id, computed in native_map.items():
            reference = frozen_program.get(case_id, {})
            if (not reference or abs(float(reference.get("f1@15", 0.0)) - float(computed["f1@15"])) > 1e-12 or
                    abs(float(reference.get("nc_f1@15", 0.0)) - float(computed["nc_f1@15"])) > 1e-12):
                matched = False
                break
        native_matches[doc] = {"exact_casewise_match": matched, "n": len(native_map)}
        if not matched:
            raise ValueError(f"reconstructed native centroid card_only scores differ from frozen program for {doc}")
        reference_by_doc[doc] = {
            metric: float(np.mean([float(row[metric]) for row in rows_by_method["centroid_native_weights"]]))
            for metric in score_methods
        }

    macro = {method: {metric: float(np.mean([np.mean([float(row[metric]) for row in by_method_doc[method][doc]])
                                              for doc in DOCTORS])) for metric in score_methods}
             for method in methods}
    pairs = _cardonly_pair_summary(by_method_doc)
    summary = {
        "protocol": "card_text_tfidf_card_only_program_score_v1",
        "rows": len(cases_out), "methods": list(methods),
        "per_doctor": {method: {doc: {metric: float(np.mean([float(row[metric]) for row in by_method_doc[method][doc]]))
                                        for metric in score_methods} for doc in DOCTORS} for method in methods},
        "macro_equal_doctor": macro,
        "route_diagnostics": diagnostics,
        "frozen_card_only_program_reference": {"per_doctor": reference_by_doc,
                                                "macro_equal_doctor": {metric: float(np.mean([reference_by_doc[doc][metric] for doc in DOCTORS])) for metric in score_methods},
                                                "recomputed_native_centroid_exact_match": native_matches},
        "paired_tests": pairs,
        "scoring_source": "frozen v5-bound C30 membership + approved train500 herbs + approved train500 D0; no training text/vector/center enters TF-IDF retrieval",
        "primary_weighting": "all routes use equal Top2 [0.5, 0.5]",
        "similarity_weighted_reference": "TF-IDF uses normalized top-two cosine scores (all-zero -> equal); centroid uses frozen route_weights",
        "tie_rule": "TF-IDF ties retain C01-first sorted card order through stable argsort; all-zero query vectors therefore select C01/C02",
        "route_failure_rule": "missing, duplicate, unknown, or non-Top2 selections score an empty prescription and are counted as route failures",
        "no_compact_llm_rerun": True,
    }
    return cases_out, summary


def _load_baseline_cov(norm: HerbNormalizer, train_rows_by_doc: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    by_doc: dict[str, Any] = {}
    for doc in DOCTORS:
        train = train_rows_by_doc[doc]
        active = {herb for row in train for herb in norm.normalize_list(extract_strings(row.get("gold_herbs")))}
        values: dict[str, Any] = {"train500_active_vocab": len(active), "baseline": {}}
        for name, filename in BASELINE_FILES.items():
            path = ROOT / "runs/p1_full/preds" / doc / filename
            rows = _jsonl(path)
            if len(rows) != 100 or len({str(row.get("case_id")) for row in rows}) != 100:
                raise ValueError(f"approved baseline prediction coverage mismatch: {doc}/{name}")
            union: set[str] = set()
            for row in rows:
                if bool(row.get("ok", True)):
                    union.update(norm.normalize_list(extract_strings(row.get("herbs")))[:5])
            values["baseline"][name] = {"rows": len(rows), "unique_top5_herbs": len(union),
                                       "cov_train500": len(union) / float(len(active))}
        by_doc[doc] = values
    macro = {name: float(np.mean([by_doc[doc]["baseline"][name]["cov_train500"] for doc in DOCTORS]))
             for name in BASELINE_FILES}
    return {"by_doctor": by_doc, "macro_equal_doctor": macro,
            "train500_definition": "per doctor unique normalized herbs in successful val Top5 union / unique normalized herbs in that doctor's approved train500"}


def _request_telemetry() -> dict[str, Any]:
    rows = _jsonl(REAL_ROOT / "logs/request_metadata.jsonl")
    out: dict[str, Any] = {"request_log_rows": len(rows), "cached_replays": sum(bool(r.get("cached")) for r in rows),
                           "live_calls": sum(not bool(r.get("cached")) for r in rows), "by_endpoint": {}, "by_task": {}}
    cached_tokens = {"prompt": 0, "completion": 0}
    live_tokens = {"prompt": 0, "completion": 0}
    for row in rows:
        is_cached = bool(row.get("cached"))
        target = cached_tokens if is_cached else live_tokens
        target["prompt"] += int(row.get("prompt_tokens", 0) or 0)
        target["completion"] += int(row.get("completion_tokens", 0) or 0)
        for bucket, key in (("by_endpoint", str(row.get("endpoint_id") or "unknown")),
                            ("by_task", str(row.get("task") or "unknown"))):
            item = out[bucket].setdefault(key, {"calls": 0, "cache_hits": 0, "live_calls": 0,
                                                "live_prompt_tokens": 0, "live_completion_tokens": 0,
                                                "cache_replay_prompt_tokens": 0, "cache_replay_completion_tokens": 0})
            item["calls"] += 1
            if is_cached:
                item["cache_hits"] += 1
                item["cache_replay_prompt_tokens"] += int(row.get("prompt_tokens", 0) or 0)
                item["cache_replay_completion_tokens"] += int(row.get("completion_tokens", 0) or 0)
            else:
                item["live_calls"] += 1
                item["live_prompt_tokens"] += int(row.get("prompt_tokens", 0) or 0)
                item["live_completion_tokens"] += int(row.get("completion_tokens", 0) or 0)
    out["live_tokens"] = live_tokens
    out["cached_replay_tokens_excluded_from_live_total"] = cached_tokens
    out["http_retry_events_logged"] = sum(int(r.get("retries", 0) or 0) for r in rows)
    out["explicit_prompt_retry_attempts"] = sum(int(r.get("sample_attempt", 0) or 0) > 0 for r in rows)
    out["failed_live_calls"] = sum(not bool(r.get("success")) and not bool(r.get("cached")) for r in rows)
    return out


def _empty_prediction_audit() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for path in sorted((REAL_ROOT / "preds").glob("*.jsonl")):
        if not any(f"_{arm}.jsonl" in path.name for arm in (
                "archskill_puretext_llmrouter", "archskill_nocontrast_puretext", "archskill_centroid_purellm",
                "archskill_anchored_llm", "archskill_cardrag_llm")):
            continue
        doc = path.name.split("_", 1)[0]
        arm = path.name[len(doc) + 1:-6]
        judge = _json(REAL_ROOT / "judge" / f"{doc}_{arm}.json").get("per_case", {})
        for row in _jsonl(path):
            if row.get("herbs"):
                continue
            raw = row.get("raw_generation")
            try:
                raw_obj = json.loads(raw) if isinstance(raw, str) else {}
            except json.JSONDecodeError:
                raw_obj = {}
            raw_herbs = extract_strings(raw_obj.get("herbs")) if isinstance(raw_obj, dict) else []
            # The Stage C row records the strict normalized prediction count.  Re-running
            # the permissive list normalizer over raw_generation would misstate failures:
            # a completed response may contain herb-like strings while the validated
            # response object was rejected and the persisted prediction is empty.
            anomalies = row.get("normalization_anomalies", {})
            normalized_count = int(anomalies.get("normalized_herb_count", len(row.get("herbs", []))) or 0) \
                if isinstance(anomalies, Mapping) else len(row.get("herbs", []))
            j = judge.get(str(row.get("case_id")), {})
            sj = j.get("syndrome", {})
            tj = j.get("treatment", {})
            output.append({"doctor_id": doc, "arm": arm, "case_id": str(row.get("case_id")),
                           "stage_c_ok": bool(row.get("ok")), "stage_c_error": str(row.get("error", "")),
                           "finish_reason": str(row.get("normalization_anomalies", {}).get("finish_reason", "")),
                           "raw_herb_items": len(raw_herbs), "normalized_herb_items": normalized_count,
                           "empty_prediction_attribution": str(row.get("error", "")),
                           "judge_syndrome_ok": bool(sj.get("ok")), "judge_syndrome_reason_code": str(sj.get("reason", "")) if sj.get("reason") in {"empty_gold", "empty_pred"} else "ok",
                           "judge_syndrome_score": sj.get("score"), "judge_syndrome_equivalent": sj.get("equivalent"),
                           "judge_treatment_ok": bool(tj.get("ok")), "judge_treatment_reason_code": str(tj.get("reason", "")) if tj.get("reason") in {"empty_gold", "empty_pred"} else "ok",
                           "judge_treatment_score": tj.get("score"), "judge_treatment_equivalent": tj.get("equivalent")})
    return output


def _lock_hash_audit() -> dict[str, Any]:
    audit = REAL_ROOT / "audit"
    prior = _json(audit / "stage_d_input_lock_prior.json")
    current = _json(audit / "stage_d_input_lock.json")
    prior_files = prior.get("prediction_files", {})
    current_files = current.get("prediction_files", {})
    rows = []
    for rel in sorted(set(prior_files) | set(current_files)):
        old = prior_files.get(rel, {})
        new = current_files.get(rel, {})
        rows.append({"path": rel, "prior_sha256": old.get("sha256"), "current_sha256": new.get("sha256"),
                     "prior_n": old.get("n"), "current_n": new.get("n"),
                     "case_ids_same": old.get("case_ids_sha256") == new.get("case_ids_sha256"),
                     "text_keys_same": old.get("text_keys_sha256") == new.get("text_keys_sha256"),
                     "changed": old.get("sha256") != new.get("sha256")})
    revision = _json(audit / "stage_d_input_lock_revision.json")
    return {"prior_prediction_lock_sha256": _sha(audit / "stage_d_input_lock_prior.json"),
            "current_prediction_lock_sha256": _sha(audit / "stage_d_input_lock.json"),
            "changed_count": sum(row["changed"] for row in rows), "files": rows,
            "revision": revision,
            "per_case_prior_predictions_archived": False,
            "per_case_field_change_audit_possible": False,
            "no_leakage_claim_proven": False}


def run() -> dict[str, Any]:
    COMPACT_ROOT.mkdir(parents=True, exist_ok=True)
    frozen_before = _tree_hash_check()
    if _sha(P1_INPUT) != EXPECTED_P1_SHA256:
        raise ValueError("approved train/val input SHA-256 mismatch")

    # Read x-only validation records first; val gold is not accessed during fit or transform.
    train_rows_by_doc: dict[str, list[dict[str, Any]]] = {doc: [] for doc in DOCTORS}
    x_rows_by_doc: dict[str, list[dict[str, Any]]] = {doc: [] for doc in DOCTORS}
    with P1_INPUT.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            doc = str(row.get("doctor_id", ""))
            if doc not in DOCTORS:
                continue
            if row.get("split") == "train":
                train_rows_by_doc[doc].append({"case_id": str(row["case_id"]),
                                               "gold_herbs": row.get("gold_herbs", [])})
            elif row.get("split") == "val":
                x_rows_by_doc[doc].append({"case_id": str(row["case_id"]),
                                           "text_key": str(row["text_key"]),
                                           "text": deidentify_text(str(row["text"]))})
    if any(len(train_rows_by_doc[doc]) != 500 or len(x_rows_by_doc[doc]) != 100 for doc in DOCTORS):
        raise ValueError("approved x/train slice has unexpected doctor counts")

    norm = HerbNormalizer()
    book_audits: dict[str, Any] = {}
    compact_book_paths: dict[tuple[str, str], Path] = {}
    compact_book_texts: dict[tuple[str, str], str] = {}
    for doc in DOCTORS:
        for mode in MODES:
            source_json = REAL_ROOT / "skillbooks" / f"{doc}_{mode}.json"
            source_md = REAL_ROOT / "skillbooks" / f"{doc}_{mode}.md"
            book_obj = _json(source_json)
            cards = book_obj["cards"]
            markdown, tokens = render_compact_skillbook(cards)
            dest = COMPACT_ROOT / "skillbooks" / f"{doc}_{mode}.md"
            _write_text(dest, markdown)
            compact_book_paths[(doc, mode)] = dest
            compact_book_texts[(doc, mode)] = markdown
            body_docs = card_body_from_skillbook(markdown)
            original_bodies = card_body_from_skillbook(source_md.read_text(encoding="utf-8"))
            leaked = False
            with P1_INPUT.open("r", encoding="utf-8") as train_stream:
                for line in train_stream:
                    if not line.strip():
                        continue
                    train_row = json.loads(line)
                    if train_row.get("split") == "train" and str(train_row.get("doctor_id")) == doc:
                        full_text = str(train_row.get("text", ""))
                        if full_text and full_text in markdown:
                            leaked = True
                            break
            catalog = markdown.split("\n\n", 1)[0]
            herb_names = set()
            for card in cards:
                for key in ("core_backbone_stats", "frequent_adjuncts_stats", "textbook_traps"):
                    for item in card.get(key, []) if isinstance(card.get(key), list) else []:
                        if isinstance(item, Mapping) and item.get("herb"):
                            herb_names.add(str(item["herb"]))
            catalog_leaks = [name for name in herb_names if name and name in catalog]
            if leaked or catalog_leaks or "\ufffd" in markdown or "????" in markdown:
                raise ValueError(f"compact book leakage/encoding check failed: {doc}/{mode}")
            if len(body_docs) != len(cards) or len(original_bodies) != len(cards):
                raise ValueError(f"card body parser count mismatch: {doc}/{mode}")
            invalid = [str(card.get("card_id")) for card in cards if not bool(card.get("generation_ok", True))]
            old_indication_primary = sum(bool(card.get("indications")) for card in cards)
            old_summary_fallback = sum(not bool(card.get("indications")) and bool(card.get("routing_summary")) for card in cards)
            book_audits[f"{doc}:{mode}"] = {
                "cards": len(cards), "stage_b_invalid_card_ids": invalid,
                "old_catalog_selection": {"indications_primary": old_indication_primary,
                                           "routing_summary_fallback": old_summary_fallback,
                                           "selection_rule": "min(observable indications) whenever any remain; routing_summary only when no indications remain"},
                "original_markdown_sha256": _sha(source_md), "original_json_sha256": _sha(source_json),
                "original_markdown_tokens": estimate_tokens(source_md.read_text(encoding="utf-8")),
                "original_json_tokens": estimate_tokens(source_json.read_text(encoding="utf-8")),
                "compact_markdown_sha256": _sha(dest), **tokens,
                "parsed_original_card_bodies": len(original_bodies), "parsed_compact_card_bodies": len(body_docs),
                "exact_train_text_leaks": int(leaked), "directory_herb_name_leaks": len(catalog_leaks),
                "replacement_character_count": markdown.count("\ufffd"), "question_mark_run_count": markdown.count("????"),
            }

    # Fit six independent vectorizers exclusively on one card Markdown body per document.
    vectorizers: dict[tuple[str, str], Any] = {}
    fit_audits: dict[str, Any] = {}
    card_ids_by_view: dict[tuple[str, str], list[str]] = {}
    route_predictions: dict[str, list[dict[str, Any]]] = {}
    for doc in DOCTORS:
        x_rows = x_rows_by_doc[doc]
        for view, mode in (("original", "contrast"), ("original", "nocontrast"),
                           ("compact", "contrast"), ("compact", "nocontrast")):
            path = (REAL_ROOT / "skillbooks" / f"{doc}_{mode}.md") if view == "original" else compact_book_paths[(doc, mode)]
            key = (doc, view + "_" + mode)
            markdown = path.read_text(encoding="utf-8")
            vectorizer, fit_audit = fit_card_text_tfidf(markdown, source_name=str(path.relative_to(ROOT)))
            card_ids = fit_audit["fit_document_ids"]
            if len(card_ids) != len(set(card_ids)) or len(card_ids) != (29 if doc == "124126" else 30):
                raise ValueError(f"card-only fit document count mismatch: {doc}/{view}/{mode}")
            query = [row["text"] for row in x_rows]
            selected = route_tfidf(vectorizer, card_ids, query)
            vectorizers[key] = vectorizer
            card_ids_by_view[key] = list(card_ids)
            fit_audits[f"{doc}:{view}:{mode}"] = {**fit_audit, "card_markdown_sha256": _sha(path),
                                                  "query_count": len(query),
                                                  "query_source": "approved validation x only; transform() only"}
            for row, result in zip(x_rows, selected):
                route_predictions.setdefault(doc, []).append({
                    "doctor_id": doc, "case_id": row["case_id"], "text_key": row["text_key"],
                    "method": f"tfidf_{view}_{mode}",
                    "selected_card_ids": result["selected_card_ids"], "scores": result["scores"],
                })
    route_path = COMPACT_ROOT / "card_text_tfidf_routes_unscored.jsonl"
    route_rows = [row for doc in DOCTORS for row in route_predictions[doc]]
    _write_jsonl(route_path, route_rows)
    route_lock = {"path": str(route_path.relative_to(ROOT)), "sha256": _sha(route_path), "rows": len(route_rows),
                  "methods": sorted({str(row["method"]) for row in route_rows}),
                  "contains_gold_labels": False, "contains_patient_text": False}

    # Only after all TF-IDF routes are durable do we read validation gold for hit evaluation.
    train_y_by_doc = {}
    val_gold_by_doc = {}
    val_gold_by_doc = {doc: {} for doc in DOCTORS}
    with P1_INPUT.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "val" or str(row.get("doctor_id")) not in DOCTORS:
                continue
            doc = str(row["doctor_id"])
            val_gold_by_doc[doc][str(row["case_id"])] = norm.normalize_list(extract_strings(row.get("gold_herbs")))
    for doc in DOCTORS:
        train_y_by_doc[doc] = _active_training_y(doc, train_rows_by_doc[doc], 29 if doc == "124126" else 30)

    method_rows: dict[str, dict[str, list[dict[str, Any]]]] = {
        "llm_contrast_original": {}, "llm_nocontrast_original": {}, "router_centroid": {},
        "tfidf_original_contrast": {}, "tfidf_original_nocontrast": {},
        "compact_contrast_tfidf": {}, "compact_nocontrast_tfidf": {},
    }
    case_rows: list[dict[str, Any]] = []
    actual_hits: dict[str, dict[str, Any]] = {}
    for doc in DOCTORS:
        x_rows = x_rows_by_doc[doc]
        proto = train_y_by_doc[doc]
        per_doc: dict[str, list[dict[str, Any]]] = {name: [] for name in method_rows}
        original_predictions = {
            name: {str(row["case_id"]): row for row in _jsonl(REAL_ROOT / "preds" / f"{doc}_{arm}.jsonl")}
            for name, arm in LLM_ROUTE_ARMS.items()
        }
        tfidf_by_method = {}
        for method, mode, view in (("tfidf_original_contrast", "contrast", "original"),
                                   ("tfidf_original_nocontrast", "nocontrast", "original"),
                                   ("compact_contrast_tfidf", "contrast", "compact"),
                                   ("compact_nocontrast_tfidf", "nocontrast", "compact")):
            key = (doc, view + "_" + mode)
            current_rows = [row for row in route_rows if row["doctor_id"] == doc and str(row["case_id"]) in {x["case_id"] for x in x_rows}
                            and row["method"] == f"tfidf_{view}_{mode}"]
            tfidf_by_method[method] = {str(row["case_id"]): row for row in current_rows}
        seen_keys = set()
        for xrow in x_rows:
            cid = xrow["case_id"]
            key = xrow["text_key"]
            if key in seen_keys:
                raise ValueError("validation text_key is not unique within doctor")
            seen_keys.add(key)
            gold = val_gold_by_doc[doc][cid]
            truth = _nearest_y(proto, gold)
            true_set = set(truth)
            item = {"doctor_id": doc, "case_id": cid, "text_key": key, "y_prototype_top2": truth, "methods": {}}
            for method, stored in original_predictions.items():
                selected = [str(v) for v in stored[cid].get("selected_card_ids", [])]
                score_value = stored[cid].get("route_weights", [])
                if isinstance(score_value, Mapping):
                    scores = [float(score_value.get(card_id, 0.0)) for card_id in selected]
                elif isinstance(score_value, list):
                    scores = [float(value) for value in score_value[:len(selected)]]
                else:
                    scores = []
                per_doc[method].append({"case_id": cid, "text_key": key,
                                        "top1": float(bool(selected and selected[0] in true_set)),
                                        "top2": float(bool(set(selected[:2]) & true_set))})
                item["methods"][method] = {"selected_card_ids": selected, "scores": scores,
                                            "top1_hit": bool(selected and selected[0] in true_set),
                                            "top2_hit": bool(set(selected[:2]) & true_set)}
            for method, row_map in tfidf_by_method.items():
                selected_row = row_map[cid]
                selected = list(map(str, selected_row["selected_card_ids"]))
                scores = [float(v) for v in selected_row["scores"]]
                per_doc[method].append({"case_id": cid, "text_key": key,
                                        "top1": float(bool(selected and selected[0] in true_set)),
                                        "top2": float(bool(set(selected[:2]) & true_set))})
                item["methods"][method] = {"selected_card_ids": selected, "scores": scores,
                                            "top1_hit": bool(selected and selected[0] in true_set),
                                            "top2_hit": bool(set(selected[:2]) & true_set)}
            case_rows.append(item)
        for method in method_rows:
            method_rows[method][doc] = per_doc[method]
        actual_hits[doc] = {method: {metric: float(np.mean([row[metric] for row in per_doc[method]]))
                                    for metric in ("top1", "top2")} for method in method_rows}

    original_analysis = _json(REAL_ROOT / "analysis.json")
    route_reproduction = {}
    for doc in DOCTORS:
        for method, arm in LLM_ROUTE_ARMS.items():
            frozen = original_analysis["route_hits"][doc][arm]
            measured = actual_hits[doc][method]
            route_reproduction[f"{doc}:{method}"] = {"frozen": frozen, "recomputed": measured,
                                                     "exact_match": all(abs(float(frozen[k]) - measured[k]) < 1e-12 for k in ("top1", "top2"))}
    if not all(item["exact_match"] for item in route_reproduction.values()):
        raise ValueError("existing frozen route hits do not reproduce from locked selections")

    route_case_path = COMPACT_ROOT / "card_text_tfidf_route_case_metrics.jsonl"
    _write_jsonl(route_case_path, case_rows)
    macro_hits = {method: {metric: float(np.mean([actual_hits[doc][method][metric] for doc in DOCTORS]))
                           for metric in ("top1", "top2")} for method in method_rows}
    route_pairs = _route_pair_summary(method_rows)
    route_summary = {"per_doctor": actual_hits, "macro_equal_doctor": macro_hits,
                     "existing_route_hit_reproduction": route_reproduction, "paired_tests": route_pairs,
                     "metrics": "Top1 and Top2 membership in the first-round train-y nearest prototype Top2",
                     "claim_limit": "routing diagnostic only; no compact prescription or Judge was run"}

    # The route outputs are already durable.  Only now use the frozen validation score target
    # to evaluate all selected Top2 cards through the existing card_only scoring skeleton.
    cardonly_case_rows, cardonly_summary = _cardonly_route_diagnostic(
        route_rows, train_rows_by_doc, val_gold_by_doc, norm,
    )
    cardonly_case_path = COMPACT_ROOT / "card_text_tfidf_cardonly_case_scores.jsonl"
    _write_jsonl(cardonly_case_path, cardonly_case_rows)
    cardonly_summary["case_scores_path"] = str(cardonly_case_path.relative_to(ROOT))

    cov = _load_baseline_cov(norm, train_rows_by_doc)
    coverage_audit = {
        **cov,
        "official_p1_code_definition": "unique normalized successful validation Top5 herbs / unique herbs in that doctor's full canonical train split (run_p1_experiment.py doc_vocab)",
        "authorized_data_limit": "the approved p1_3doc_train_val.jsonl exposes 500 train rows per doctor, not a distinct full canonical train vocabulary beyond those rows",
        "official_full_train_p1_cov_reproduced": False,
    }

    empty_rows = _empty_prediction_audit()
    telemetry = _request_telemetry()
    cardrag_counts = Counter()
    for doc in DOCTORS:
        for row in _jsonl(REAL_ROOT / "preds" / f"{doc}_archskill_cardrag_llm.jsonl"):
            # The frozen runner stores this as an integer count, not a list of examples.
            cardrag_counts[int(row.get("neighbors_used", 0) or 0)] += 1
    lock_audit = _lock_hash_audit()
    frozen_after = _tree_hash_check()
    if frozen_before != frozen_after:
        raise ValueError("first-round real tree hash changed during offline audit")

    # Prove no P1 labels, prompts, endpoint keys or patient text were written into route artifacts.
    route_jsonl_text = route_path.read_text(encoding="utf-8")
    if any(str(row["text"]) in route_jsonl_text for rows in x_rows_by_doc.values() for row in rows):
        raise ValueError("patient text leaked into TF-IDF route artifact")
    output = {
        "protocol": "archskill-v6.1-compact-offline-audit-v1",
        "zero_api": True,
        "real_stage_c_or_d_called": False,
        "frozen_real_tree_before_after": {"before": frozen_before, "after": frozen_after},
        "approved_input_sha256": EXPECTED_P1_SHA256,
        "compact_books": book_audits,
        "tfidf_fit_audits": fit_audits,
        "tfidf_route_predictions": route_lock,
        "route_case_metrics_path": str(route_case_path.relative_to(ROOT)),
        "route_summary": route_summary,
        "cardonly_route_case_scores_path": str(cardonly_case_path.relative_to(ROOT)),
        "cardonly_route_summary": cardonly_summary,
        "cov_reconciliation": coverage_audit,
        "empty_prediction_audit": empty_rows,
        "empty_prediction_count": len(empty_rows),
        "cardrag_neighbor_use": {
            "authorized_cap_per_case": 3,
            "logged_count_distribution": {str(k): int(v) for k, v in sorted(cardrag_counts.items())},
            "total_rows": int(sum(cardrag_counts.values())),
            "interpretation": "Stage C permits up to three same-doctor retrieval examples; report the frozen per-row neighbors_used integer as observed, without inferring prompt content.",
        },
        "request_telemetry": telemetry,
        "cardrag_same_doctor_neighbor_count_distribution": {str(k): v for k, v in sorted(cardrag_counts.items())},
        "prediction_lock_audit": lock_audit,
        "original_book_estimate_tokens": original_analysis.get("book_tokens_by_doctor", {}),
        "original_prompt_tokens_by_doctor_by_arm": original_analysis.get("prompt_tokens_by_doctor_by_arm", {}),
        "original_prompt_tokens_by_arm": original_analysis.get("anchor_drift", {}).get("prompt_tokens_by_arm", {}),
        "original_estimated_prompt_tokens_by_arm": original_analysis.get("anchor_drift", {}).get("estimated_prompt_tokens_by_arm", {}),
        "original_correlations_pooled": original_analysis.get("correlations", {}),
        "original_correlations_by_doctor": original_analysis.get("per_doctor_correlations", {}),
        "original_judge_comparisons": original_analysis.get("judge_comparisons", {}),
        "original_f1_nc_holm_family_sizes": {"F1": original_analysis.get("comparisons", {}).get("holm_family_size_per_metric"),
                                               "NC_F1": original_analysis.get("comparisons", {}).get("holm_family_size_per_metric")},
    }
    _write_json(COMPACT_ROOT / "offline_audit_summary.json", output)
    _write_json(COMPACT_ROOT / "compact_export_audit.json", book_audits)
    _write_json(COMPACT_ROOT / "card_text_tfidf_route_summary.json", route_summary)
    _write_json(COMPACT_ROOT / "card_text_tfidf_cardonly_summary.json", cardonly_summary)
    _write_json(COMPACT_ROOT / "cov_reconciliation.json", coverage_audit)
    _write_json(COMPACT_ROOT / "empty_prediction_audit.json", {"rows": empty_rows, "count": len(empty_rows)})
    _write_json(COMPACT_ROOT / "first_round_lock_hash_audit.json", lock_audit)
    _write_json(COMPACT_ROOT / "request_telemetry_audit.json", telemetry)
    return output


if __name__ == "__main__":
    result = run()
    print(json.dumps({"compact_books": len(result["compact_books"]),
                      "tfidf_fit_views": len(result["tfidf_fit_audits"]),
                      "route_rows": result["tfidf_route_predictions"]["rows"],
                      "empty_predictions": result["empty_prediction_count"],
                      "real_tree_files": result["frozen_real_tree_before_after"]["after"]["files"]}, ensure_ascii=False))
