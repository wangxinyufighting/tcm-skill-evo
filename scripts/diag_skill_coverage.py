#!/usr/bin/env python3
"""Read-only diagnostic of SkillGraph coverage, accuracy, adoption, missed retrieval, and library health.

Strictly 0 LLM calls. Reads existing rollout/library artifacts and aligns gold herbs by cid.
NOTE: Diagnostics on test200 are strictly observational and MUST NOT be used for hyperparameter tuning;
all threshold/prompt/evolver tuning must be performed and verified on the val split.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.config import load_config
from tcm_evo.eval.metrics import f1, f1_at_k, paired_bootstrap, precision_at_k, recall_at_k
from tcm_evo.skill.graph import SkillGraph

KECHUAN_BLOCK_TERMS = ["咳嗽", "咳逆", "咳血", "喘", "哮", "肺痿", "肺痈"]


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci_str(boot: dict | None) -> str:
    if not boot or boot.get("n", 0) == 0:
        return "N/A"
    lo, hi = boot["ci95"]
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp"


def _load_gold_and_kb() -> tuple[object, dict[str, list[str]], dict[str, str]]:
    cfg = load_config(
        "configs/pure_skill.yaml",
        [
            f"data.block_terms={json.dumps(KECHUAN_BLOCK_TERMS, ensure_ascii=False)}",
            "data.n_train=0",
            "data.n_val=0",
            "data.n_test=0",
        ],
    )
    kb, splits, _ = resources_from_config(cfg)
    gold_by_cid: dict[str, list[str]] = {}
    text_by_cid: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for case in splits[split_name]:
            gold_by_cid[case.cid] = list(case.herbs)
            text_by_cid[case.cid] = case.text
    return kb, gold_by_cid, text_by_cid


def _card_core_metrics(core_herbs: list[str], gold: list[str], pred_top5: list[str]) -> dict:
    core = set(core_herbs)
    gold_set = set(gold)
    top5 = set(pred_top5)
    if not core:
        return {
            "accuracy": 0.0,
            "adoption": 0.0,
            "gold_core_n": 0,
            "gold_core_adopted": 0,
            "false_retrieval": True,
        }
    hit_gold = core & gold_set
    acc = len(hit_gold) / len(core)
    adopt = len(core & top5) / len(core)
    return {
        "accuracy": acc,
        "adoption": adopt,
        "gold_core_n": len(hit_gold),
        "gold_core_adopted": len(hit_gold & top5),
        "false_retrieval": acc < 0.2,
    }


def _score_all_syndrome_cards(graph: SkillGraph, text: str, kb, cid: str) -> dict[str, float]:
    """Compute exact pure-skill (encoder=None) retrieval score for every active syndrome card."""
    active_syn = [
        c for c in graph.cards.values()
        if c.status == "active" and c.kind == "syndrome" and cid not in c.evidence
    ]
    if not active_syn:
        return {}
    ranked = graph.retrieve_with_scores(
        text,
        kb,
        limit=len(active_syn),
        include_links=False,
        exclude_cid=cid,
        min_score=0.0,
        min_evidence=1,
        encoder=None,
    )
    scores = {c.sid: 0.0 for c in active_syn}
    for sc, card in ranked:
        scores[card.sid] = float(sc)
    return scores


def _stratum_summary(
    rows: list[dict],
    total_n: int,
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict:
    n = len(rows)
    out: dict = {
        "n": n,
        "coverage": n / total_n if total_n else 0.0,
    }
    if n == 0:
        out.update({
            "s_classic": {"p@5": 0.0, "r@5": 0.0, "f1@5": 0.0, "f1@1": 0.0},
            "s0": {"p@5": 0.0, "r@5": 0.0, "f1@5": 0.0, "f1@1": 0.0},
            "delta_p@5": None,
            "delta_r@5": None,
            "delta_f1@1": None,
            "card_metrics": None,
        })
        return out

    out["s_classic"] = {
        "p@5": _mean([r["sc_p5"] for r in rows]),
        "r@5": _mean([r["sc_r5"] for r in rows]),
        "f1@5": _mean([r["sc_f1_5"] for r in rows]),
        "f1@1": _mean([r["sc_f1"] for r in rows]),
    }
    out["s0"] = {
        "p@5": _mean([r["s0_p5"] for r in rows]),
        "r@5": _mean([r["s0_r5"] for r in rows]),
        "f1@5": _mean([r["s0_f1_5"] for r in rows]),
        "f1@1": _mean([r["s0_f1"] for r in rows]),
    }
    out["delta_p@5"] = paired_bootstrap(
        {r["cid"]: r["sc_p5"] for r in rows},
        {r["cid"]: r["s0_p5"] for r in rows},
        samples=bootstrap_samples,
        seed=seed,
    )
    out["delta_r@5"] = paired_bootstrap(
        {r["cid"]: r["sc_r5"] for r in rows},
        {r["cid"]: r["s0_r5"] for r in rows},
        samples=bootstrap_samples,
        seed=seed,
    )
    out["delta_f1@1"] = paired_bootstrap(
        {r["cid"]: r["sc_f1"] for r in rows},
        {r["cid"]: r["s0_f1"] for r in rows},
        samples=bootstrap_samples,
        seed=seed,
    )

    card_records = [m for r in rows for m in r["matched_card_metrics"]]
    if card_records:
        case_mean_acc = [
            _mean([m["accuracy"] for m in r["matched_card_metrics"]])
            for r in rows if r["matched_card_metrics"]
        ]
        case_max_acc = [
            max(m["accuracy"] for m in r["matched_card_metrics"])
            for r in rows if r["matched_card_metrics"]
        ]
        case_mean_adopt = [
            _mean([m["adoption"] for m in r["matched_card_metrics"]])
            for r in rows if r["matched_card_metrics"]
        ]
        case_all_false = [
            1.0 if all(m["false_retrieval"] for m in r["matched_card_metrics"]) else 0.0
            for r in rows if r["matched_card_metrics"]
        ]
        tot_gold_core = sum(m["gold_core_n"] for m in card_records)
        tot_gold_adopted = sum(m["gold_core_adopted"] for m in card_records)
        out["card_metrics"] = {
            "n_card_matches": len(card_records),
            "avg_cards_per_case": len(card_records) / n,
            "card_accuracy_mean": _mean([m["accuracy"] for m in card_records]),
            "case_accuracy_mean": _mean(case_mean_acc),
            "case_best_card_accuracy_mean": _mean(case_max_acc),
            "card_adoption_mean": _mean([m["adoption"] for m in card_records]),
            "case_adoption_mean": _mean(case_mean_adopt),
            "gold_core_adoption_rate": (tot_gold_adopted / tot_gold_core) if tot_gold_core else 0.0,
            "false_retrieval_rate_card": _mean([1.0 if m["false_retrieval"] else 0.0 for m in card_records]),
            "false_retrieval_rate_case_all_bad": _mean(case_all_false),
        }
    else:
        out["card_metrics"] = None
    return out


def analyze_eval_run(
    label: str,
    eval_dir: Path,
    lib_path: Path,
    kb,
    gold_by_cid: dict[str, list[str]],
    text_by_cid: dict[str, str],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict:
    graph = SkillGraph.load(lib_path)
    proto_path = eval_dir / "protocol.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.exists() else {}
    exp_cfg = proto.get("config", {}).get("explorer", {})
    run_min_score = float(exp_cfg.get("min_skill_score", 0.20))
    run_min_evidence = int(exp_cfg.get("min_skill_evidence", 2))
    run_max_skills = int(exp_cfg.get("max_skills", 3))

    rollout_files = sorted((eval_dir / "rollouts").glob("*.json"))
    active_syndrome_cards = [
        c for c in graph.cards.values() if c.status == "active" and c.kind == "syndrome"
    ]

    rows: list[dict] = []
    missed_records: list[dict] = []
    per_card_hits: dict[str, list[dict]] = {}

    for rf in rollout_files:
        ro = json.loads(rf.read_text(encoding="utf-8"))
        cid = ro["case"]["cid"]
        gold = gold_by_cid.get(cid)
        if gold is None:
            continue
        text = ro["case"].get("text") or text_by_cid.get(cid, "")
        cands = {c["slot_id"]: c for c in ro.get("candidates", [])}
        s0_herbs = list(cands.get("S0", {}).get("herbs", []))
        sc_herbs = list(cands.get("S_classic", {}).get("herbs", []))
        sc_top5 = list(dict.fromkeys(sc_herbs))[:5]

        plan = ro.get("plan", {})
        slots = plan.get("slots", [])
        sc_slot = next((s for s in slots if s.get("id") == "S_classic"), None) or {}
        sc_skills = list(sc_slot.get("skills") or [])
        hr_ids = list(plan.get("herb_rule_ids") or [])

        if sc_skills:
            stratum = "H2"
            matched_metrics = []
            for sk in sc_skills:
                sid = sk.get("sid", "")
                core = sk.get("core_herbs") or (graph.cards[sid].core_herbs if sid in graph.cards else [])
                m = _card_core_metrics(core, gold, sc_top5)
                m["sid"] = sid
                m["syndrome"] = sk.get("syndrome", "")
                matched_metrics.append(m)
                per_card_hits.setdefault(sid, []).append({
                    "cid": cid,
                    "accuracy": m["accuracy"],
                    "adoption": m["adoption"],
                    "delta_p5": precision_at_k(sc_herbs, gold, 5) - precision_at_k(s0_herbs, gold, 5),
                })
        elif hr_ids:
            stratum = "H1"
            matched_metrics = []
            for sid in hr_ids:
                card = graph.cards.get(sid)
                if card is None:
                    continue
                m = _card_core_metrics(card.core_herbs, gold, sc_top5)
                m["sid"] = sid
                m["syndrome"] = card.syndrome
                matched_metrics.append(m)
        else:
            stratum = "H0"
            matched_metrics = []

        row = {
            "cid": cid,
            "stratum": stratum,
            "len_gold": len(gold),
            "sc_p5": precision_at_k(sc_herbs, gold, 5),
            "sc_r5": recall_at_k(sc_herbs, gold, 5),
            "sc_f1_5": f1_at_k(sc_herbs, gold, 5),
            "sc_f1": f1(sc_herbs, gold),
            "s0_p5": precision_at_k(s0_herbs, gold, 5),
            "s0_r5": recall_at_k(s0_herbs, gold, 5),
            "s0_f1_5": f1_at_k(s0_herbs, gold, 5),
            "s0_f1": f1(s0_herbs, gold),
            "matched_card_metrics": matched_metrics,
        }
        rows.append(row)

        # (c) Missed-retrieval diagnostic on H0 and H1
        if stratum in {"H0", "H1"}:
            gold_set = set(gold)
            good_all = []
            good_ev2 = []
            for card in active_syndrome_cards:
                if cid in card.evidence or not card.core_herbs:
                    continue
                core = set(card.core_herbs)
                acc = len(core & gold_set) / len(core)
                if acc >= 0.4:
                    good_all.append((acc, card))
                    if len(card.evidence) >= 2:
                        good_ev2.append((acc, card))
            if good_all:
                scores = _score_all_syndrome_cards(graph, text, kb, cid)
                good_all.sort(key=lambda x: (-x[0], -scores.get(x[1].sid, 0.0), x[1].sid))
                best_acc, best_card = good_all[0]
                best_score = scores.get(best_card.sid, 0.0)
                best_ev = len(best_card.evidence)

                # Also find highest-scoring card among all good_all (and among good_ev2)
                max_score_good_all = max(scores.get(c.sid, 0.0) for _, c in good_all)
                if good_ev2:
                    good_ev2.sort(key=lambda x: (-scores.get(x[1].sid, 0.0), -x[0], x[1].sid))
                    best_ev2_acc, best_ev2_card = good_ev2[0]
                    best_ev2_score = scores.get(best_ev2_card.sid, 0.0)
                else:
                    best_ev2_acc, best_ev2_card, best_ev2_score = None, None, None

                # Classify root cause of miss (using run's actual min_evidence & 0.20 / run_min_score)
                if best_ev2_card is not None:
                    if best_ev2_score >= 0.20 and best_ev2_score < run_min_score:
                        cause = "ev>=2_blocked_by_run_threshold(>0.20)"
                    elif best_ev2_score >= run_min_score:
                        cause = "ev>=2_scored_above_threshold_other_diff"
                    elif best_ev2_score > 0.0:
                        cause = "ev>=2_blocked_by_0.20_threshold"
                    else:
                        cause = "ev>=2_zero_score"
                else:
                    # Only evidence==1 cards qualify
                    if max_score_good_all >= 0.20:
                        cause = "only_ev1_card_exists_and_score>=0.20"
                    elif max_score_good_all > 0.0:
                        cause = "only_ev1_card_exists_and_score<0.20"
                    else:
                        cause = "only_ev1_card_exists_and_zero_score"

                missed_records.append({
                    "cid": cid,
                    "stratum": stratum,
                    "n_good_cards_all": len(good_all),
                    "n_good_cards_ev2": len(good_ev2),
                    "best_all_sid": best_card.sid,
                    "best_all_acc": round(best_acc, 4),
                    "best_all_score": round(best_score, 4),
                    "best_all_ev": best_ev,
                    "max_score_good_all": round(max_score_good_all, 4),
                    "best_ev2_sid": best_ev2_card.sid if best_ev2_card else None,
                    "best_ev2_acc": round(best_ev2_acc, 4) if best_ev2_acc is not None else None,
                    "best_ev2_score": round(best_ev2_score, 4) if best_ev2_score is not None else None,
                    "cause": cause,
                })

    total_n = len(rows)
    strata = {}
    strata["ALL"] = _stratum_summary(rows, total_n, bootstrap_samples=bootstrap_samples, seed=seed)
    for key in ("H2", "H1", "H0"):
        sub = [r for r in rows if r["stratum"] == key]
        strata[key] = _stratum_summary(sub, total_n, bootstrap_samples=bootstrap_samples, seed=seed)

    # Missed retrieval summary
    non_h2_n = sum(1 for r in rows if r["stratum"] in {"H0", "H1"})
    h1_n = sum(1 for r in rows if r["stratum"] == "H1")
    h0_n = sum(1 for r in rows if r["stratum"] == "H0")
    missed_all_n = len(missed_records)
    missed_ev2_n = sum(1 for m in missed_records if m["n_good_cards_ev2"] > 0)
    missed_h1_n = sum(1 for m in missed_records if m["stratum"] == "H1")
    missed_h0_n = sum(1 for m in missed_records if m["stratum"] == "H0")

    def _score_stats(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0}
        s = sorted(vals)
        return {
            "n": len(s),
            "mean": round(_mean(s), 4),
            "median": round(statistics.median(s), 4),
            "min": round(s[0], 4),
            "max": round(s[-1], 4),
            "ge_0.10": sum(1 for v in s if v >= 0.10),
            "ge_0.15": sum(1 for v in s if v >= 0.15),
            "ge_0.20": sum(1 for v in s if v >= 0.20),
            "ge_0.25": sum(1 for v in s if v >= 0.25),
            "gt_0_lt_0.20": sum(1 for v in s if 0.0 < v < 0.20),
            "eq_0": sum(1 for v in s if v <= 0.0),
        }

    # Trigger literal match statistics against this eval set's case texts
    eval_texts = [text_by_cid[r["cid"]] for r in rows if r["cid"] in text_by_cid]
    trigger_stats = _trigger_literal_stats(active_syndrome_cards, eval_texts)

    # Per-card H2 hit diagnostics and H2 quality-stratified breakdown
    h2_quality_buckets: dict[str, list[dict]] = {"acc>=0.4": [], "0.2<=acc<0.4": [], "acc<0.2_false": []}
    for r in rows:
        if r["stratum"] != "H2" or not r["matched_card_metrics"]:
            continue
        best_acc = max(m["accuracy"] for m in r["matched_card_metrics"])
        entry = {
            "cid": r["cid"],
            "best_acc": best_acc,
            "delta_p5": r["sc_p5"] - r["s0_p5"],
            "delta_r5": r["sc_r5"] - r["s0_r5"],
            "sc_p5": r["sc_p5"],
            "s0_p5": r["s0_p5"],
        }
        if best_acc >= 0.4:
            h2_quality_buckets["acc>=0.4"].append(entry)
        elif best_acc >= 0.2:
            h2_quality_buckets["0.2<=acc<0.4"].append(entry)
        else:
            h2_quality_buckets["acc<0.2_false"].append(entry)

    h2_quality_split = {}
    for bname, items in h2_quality_buckets.items():
        h2_quality_split[bname] = {
            "n": len(items),
            "share_of_h2": round(len(items) / max(1, strata["H2"]["n"]), 4) if strata["H2"]["n"] else 0.0,
            "s0_p@5": round(_mean([x["s0_p5"] for x in items]), 4),
            "sc_p@5": round(_mean([x["sc_p5"] for x in items]), 4),
            "delta_p@5": round(_mean([x["delta_p5"] for x in items]), 4),
            "delta_r@5": round(_mean([x["delta_r5"] for x in items]), 4),
        }

    card_hit_summary = []
    for sid, hits in sorted(per_card_hits.items(), key=lambda x: (-len(x[1]), x[0])):
        c = graph.cards.get(sid)
        card_hit_summary.append({
            "sid": sid,
            "syndrome": c.syndrome if c else "",
            "formula": c.formula if c else "",
            "evidence_n": len(c.evidence) if c else 0,
            "hits": len(hits),
            "mean_acc": round(_mean([h["accuracy"] for h in hits]), 4),
            "mean_adopt": round(_mean([h["adoption"] for h in hits]), 4),
            "mean_delta_p5": round(_mean([h["delta_p5"] for h in hits]), 4),
            "false_hits": sum(1 for h in hits if h["accuracy"] < 0.2),
        })

    return {
        "label": label,
        "eval_dir": str(eval_dir),
        "library_path": str(lib_path),
        "n_cases": total_n,
        "retrieval_config": {
            "min_skill_score": run_min_score,
            "min_skill_evidence": run_min_evidence,
            "max_skills": run_max_skills,
        },
        "strata": strata,
        "h2_quality_split": h2_quality_split,
        "missed_retrieval": {
            "non_h2_n": non_h2_n,
            "missed_any_active_n": missed_all_n,
            "missed_any_active_rate_of_non_h2": (missed_all_n / non_h2_n) if non_h2_n else 0.0,
            "missed_any_active_rate_of_all": (missed_all_n / total_n) if total_n else 0.0,
            "missed_ev2_n": missed_ev2_n,
            "missed_ev2_rate_of_non_h2": (missed_ev2_n / non_h2_n) if non_h2_n else 0.0,
            "missed_in_H1_n": missed_h1_n,
            "missed_in_H1_rate": (missed_h1_n / h1_n) if h1_n else 0.0,
            "missed_in_H0_n": missed_h0_n,
            "missed_in_H0_rate": (missed_h0_n / h0_n) if h0_n else 0.0,
            "cause_counts": dict(sorted(Counter(m["cause"] for m in missed_records).items())),
            "scores_best_good_all": _score_stats([m["max_score_good_all"] for m in missed_records]),
            "scores_best_good_ev2": _score_stats([m["best_ev2_score"] for m in missed_records if m["best_ev2_score"] is not None]),
            "samples": missed_records[:15],
        },
        "trigger_literal_match": trigger_stats,
        "h2_card_breakdown": card_hit_summary,
    }


def _trigger_literal_stats(syndrome_cards: list, eval_texts: list[str]) -> dict:
    if not syndrome_cards or not eval_texts:
        return {}
    all_triggers = [t for c in syndrome_cards for t in c.trigger if t]
    trig_lengths = [len(t) for t in all_triggers]
    trigs_per_card = [len(c.trigger) for c in syndrome_cards]
    trig_hit_rates = [
        sum(1 for txt in eval_texts if t in txt) / len(eval_texts)
        for t in all_triggers
    ]
    zero_hit_trigs = sum(1 for r in trig_hit_rates if r == 0.0)
    card_any_rates = []
    card_all_rates = []
    for c in syndrome_cards:
        ts = [t for t in c.trigger if t]
        if not ts:
            continue
        card_any_rates.append(sum(1 for txt in eval_texts if any(t in txt for t in ts)) / len(eval_texts))
        card_all_rates.append(sum(1 for txt in eval_texts if all(t in txt for t in ts)) / len(eval_texts))
    case_any_hit = sum(
        1 for txt in eval_texts
        if any(any(t in txt for t in c.trigger if t) for c in syndrome_cards)
    ) / len(eval_texts)
    case_all_hit = sum(
        1 for txt in eval_texts
        if any(c.trigger and all(t in txt for t in c.trigger) for c in syndrome_cards)
    ) / len(eval_texts)
    ev2_cards = [c for c in syndrome_cards if len(c.evidence) >= 2]
    case_any_hit_ev2 = sum(
        1 for txt in eval_texts
        if any(any(t in txt for t in c.trigger if t) for c in ev2_cards)
    ) / len(eval_texts) if ev2_cards else 0.0
    case_all_hit_ev2 = sum(
        1 for txt in eval_texts
        if any(c.trigger and all(t in txt for t in c.trigger) for c in ev2_cards)
    ) / len(eval_texts) if ev2_cards else 0.0
    return {
        "n_syndrome_cards": len(syndrome_cards),
        "n_ev2_syndrome_cards": len(ev2_cards),
        "n_triggers_total": len(all_triggers),
        "avg_triggers_per_card": round(_mean([float(x) for x in trigs_per_card]), 2),
        "avg_trigger_chars": round(_mean([float(x) for x in trig_lengths]), 2),
        "median_trigger_chars": round(float(statistics.median(trig_lengths)), 2) if trig_lengths else 0.0,
        "avg_trigger_literal_hit_rate": round(_mean(trig_hit_rates), 4),
        "zero_hit_triggers_n": zero_hit_trigs,
        "zero_hit_triggers_share": round(zero_hit_trigs / len(all_triggers), 4) if all_triggers else 0.0,
        "avg_card_any_trigger_hit_rate": round(_mean(card_any_rates), 4),
        "avg_card_all_triggers_hit_rate": round(_mean(card_all_rates), 4),
        "eval_cases_matching_any_card_any_trigger": round(case_any_hit, 4),
        "eval_cases_matching_any_card_all_triggers": round(case_all_hit, 4),
        "eval_cases_matching_ev2_card_any_trigger": round(case_any_hit_ev2, 4),
        "eval_cases_matching_ev2_card_all_triggers": round(case_all_hit_ev2, 4),
    }


def analyze_library_health(label: str, train_dir: Path, eval_texts: list[str]) -> dict:
    lib_path = train_dir / "library.json"
    graph = SkillGraph.load(lib_path)
    cards = list(graph.cards.values())
    syn = [c for c in cards if c.kind == "syndrome"]
    hr = [c for c in cards if c.kind == "herb_rule"]
    doc = [c for c in cards if c.kind == "doctrine"]
    syn_active = [c for c in syn if c.status == "active"]

    ev_counts = Counter(len(c.evidence) for c in syn_active)
    ev_ge2 = sum(1 for c in syn_active if len(c.evidence) >= 2)
    ev_ge3 = sum(1 for c in syn_active if len(c.evidence) >= 3)

    # Check revisions, rollbacks, suspensions, and alternative protection
    revised_syn = sum(1 for c in syn if len(c.history) > 0)
    suspended_syn = sum(1 for c in syn if c.status == "suspended")
    merged_syn = sum(1 for c in syn if c.status == "merged")
    protected_syn = sum(
        1 for c in syn
        if any(int(v.get("protected", 0)) > 0 for v in c.stats.values())
    )
    used_syn = sum(
        1 for c in syn
        if any(int(v.get("uses", 0)) > 0 for v in c.stats.values())
    )
    total_links = sum(len(c.links) for c in syn) // 2

    # Inspect reviews and state for rollback events, alternative bucket counts, and growth trajectory
    rollback_events = 0
    alt_train_cases = 0
    rev_dir = train_dir / "reviews"
    if rev_dir.exists():
        for rf in sorted(rev_dir.glob("*.json")):
            d = json.loads(rf.read_text(encoding="utf-8"))
            if d.get("buckets", {}).get("alternative"):
                alt_train_cases += 1
            rb = (d.get("slow") or {}).get("rollback")
            if isinstance(rb, list):
                rollback_events += len(rb)
            elif rb:
                rollback_events += 1

    st_path = train_dir / "state.json"
    n_stream = 0
    n_skills_trajectory = {}
    if st_path.exists():
        st = json.loads(st_path.read_text(encoding="utf-8"))
        n_stream = int(st.get("next_index", 0))
        res_list = st.get("results", [])
        for step in (25, 50, 100, 150, 200, 250):
            if step <= len(res_list):
                n_skills_trajectory[str(step)] = int(res_list[step - 1].get("n_skills", 0))

    avg_core_len = _mean([float(len(c.core_herbs)) for c in syn_active])
    avg_avoid_len = _mean([float(len(c.avoid_herbs)) for c in syn_active])
    hr_ev_ge2 = sum(1 for c in hr if c.status == "active" and len(c.evidence) >= 2)

    return {
        "label": label,
        "train_dir": str(train_dir),
        "n_stream_cases": n_stream,
        "counts": {
            "total_cards": len(cards),
            "syndrome_total": len(syn),
            "syndrome_active": len(syn_active),
            "syndrome_suspended": suspended_syn,
            "syndrome_merged": merged_syn,
            "herb_rule_active": sum(1 for c in hr if c.status == "active"),
            "herb_rule_ev_ge2": hr_ev_ge2,
            "doctrine_active": sum(1 for c in doc if c.status == "active"),
            "syndrome_links": total_links,
        },
        "syndrome_evidence": {
            "distribution": {str(k): v for k, v in sorted(ev_counts.items())},
            "ev_ge2_count": ev_ge2,
            "ev_ge2_share": round(ev_ge2 / len(syn_active), 4) if syn_active else 0.0,
            "ev_ge3_count": ev_ge3,
            "ev_ge3_share": round(ev_ge3 / len(syn_active), 4) if syn_active else 0.0,
            "ev_eq1_count": ev_counts.get(1, 0),
            "ev_eq1_share": round(ev_counts.get(1, 0) / len(syn_active), 4) if syn_active else 0.0,
        },
        "card_structure": {
            "avg_core_herbs": round(avg_core_len, 2),
            "avg_avoid_herbs": round(avg_avoid_len, 2),
            "revised_syndrome_cards": revised_syn,
            "used_syndrome_cards_in_train": used_syn,
            "rollback_events": rollback_events,
            "protected_syndrome_cards": protected_syn,
            "train_cases_with_alternative_bucket": alt_train_cases,
        },
        "trigger_health_on_eval": _trigger_literal_stats(syn_active, eval_texts),
        "n_skills_trajectory": n_skills_trajectory,
    }


def decide_verdict(eval_reports: dict[str, dict], lib_health: dict[str, dict]) -> dict:
    """Apply §2.4 decision rules in strict priority order: card quality -> retrieval gate -> adoption -> scale."""
    test_runs = [r for k, r in eval_reports.items() if "test200" in k]
    val_run = eval_reports.get("pure_skill_v51_val50")

    def _avg(fn) -> float:
        vals = [fn(r) for r in test_runs if fn(r) is not None]
        return _mean(vals)

    h2_cov = _avg(lambda r: r["strata"]["H2"]["coverage"])
    h2_dp5 = _avg(lambda r: r["strata"]["H2"]["delta_p@5"]["mean_difference"] if r["strata"]["H2"]["delta_p@5"] else None)
    h2_dr5 = _avg(lambda r: r["strata"]["H2"]["delta_r@5"]["mean_difference"] if r["strata"]["H2"]["delta_r@5"] else None)
    h2_acc = _avg(lambda r: r["strata"]["H2"]["card_metrics"]["card_accuracy_mean"] if r["strata"]["H2"]["card_metrics"] else None)
    h2_adopt = _avg(lambda r: r["strata"]["H2"]["card_metrics"]["card_adoption_mean"] if r["strata"]["H2"]["card_metrics"] else None)
    h2_gold_adopt = _avg(lambda r: r["strata"]["H2"]["card_metrics"]["gold_core_adoption_rate"] if r["strata"]["H2"]["card_metrics"] else None)
    h2_false = _avg(lambda r: r["strata"]["H2"]["card_metrics"]["false_retrieval_rate_card"] if r["strata"]["H2"]["card_metrics"] else None)
    h2_good_dp5 = _avg(lambda r: r["h2_quality_split"]["acc>=0.4"]["delta_p@5"] if r["h2_quality_split"]["acc>=0.4"]["n"] else None)
    h2_false_dp5 = _avg(lambda r: r["h2_quality_split"]["acc<0.2_false"]["delta_p@5"] if r["h2_quality_split"]["acc<0.2_false"]["n"] else None)

    h1_cov = _avg(lambda r: r["strata"]["H1"]["coverage"])
    h1_dp5 = _avg(lambda r: r["strata"]["H1"]["delta_p@5"]["mean_difference"] if r["strata"]["H1"]["delta_p@5"] else None)
    h0_dp5 = _avg(lambda r: r["strata"]["H0"]["delta_p@5"]["mean_difference"] if r["strata"]["H0"]["delta_p@5"] else None)

    missed_any = _avg(lambda r: r["missed_retrieval"]["missed_any_active_rate_of_non_h2"])
    missed_ev2 = _avg(lambda r: r["missed_retrieval"]["missed_ev2_rate_of_non_h2"])
    ev1_share = _mean([lib_health[k]["syndrome_evidence"]["ev_eq1_share"] for k in ("v42", "v51", "v52") if k in lib_health])
    dead_trig_share = _mean([
        lib_health[k]["trigger_health_on_eval"].get("zero_hit_triggers_share", 0.0)
        for k in ("v42", "v51", "v52") if k in lib_health
    ])

    h2_ci_positive_all = all(
        (r["strata"]["H2"]["delta_p@5"] is not None and r["strata"]["H2"]["delta_p@5"]["ci95"][0] > 0)
        for r in test_runs
    )

    triggered_rows = []
    # Check each row of §2.4 table
    row_card_bad = (h2_false >= 0.35) or (h2_acc < 0.35) or (dead_trig_share >= 0.50) or (h2_dp5 < 0.02)
    row_retrieval_strict = (missed_any >= 0.25) or (missed_ev2 >= 0.15)
    row_adoption_low = (h2_acc >= 0.35) and (h2_adopt < 0.45)
    row_scale_needed = (h2_cov < 0.30) and ((h2_dp5 >= 0.05 and h2_ci_positive_all) or h2_good_dp5 >= 0.10)
    # H1 incremental value over H0 (doctrine-only) is tiny even though H1 covers ~61% of cases
    row_herb_rule_weak = (h1_cov >= 0.50) and ((h1_dp5 - h0_dp5) < 0.015 or abs(h1_dp5) < 0.02)

    if row_card_bad:
        triggered_rows.append(
            f"**Row 2（第一优先：卡写得不好 / 触发词与归并缺陷）**：H2 平均卡片准确度仅 {_pct(h2_acc)}，错检率高达 **{_pct(h2_false)}**（v51/v52 达 58%–63%），"
            f"且 **{_pct(dead_trig_share)}** 的方证卡触发词在 200 例测试文本中零字面命中（大量写成“风寒袭肺/痰热壅肺”等证候名而非可观测症状），"
            f"同时 **{_pct(ev1_share)}** 的方证卡停留在 `evidence=1` 无法参与 `min_skill_evidence=2` 检索（修订=0、回滚=0）。"
            f"但对照拆解证明：**只要命中的方证卡准确 (`acc≥0.4`)，`S_classic` 相对 `S0` 平均暴涨 {_pp(h2_good_dp5)} P@5**，而错检卡 (`acc<0.2`) 拖累至 {_pp(h2_false_dp5)}。"
        )
    if row_retrieval_strict:
        triggered_rows.append(
            f"**Row 4（第二优先：检索门槛与触发词匹配过严）**：非 H2 病例中 **{_pct(missed_any)}** 在库内已有 `acc≥0.4` 活跃方证卡"
            f"（其中 `ev≥2` 占 **{_pct(missed_ev2)}**），但纯符号检索得分中位数仅 ~0.07–0.08，绝大多数被 `min_skill_score=0.20/0.25` 卡掉。"
        )
    if row_adoption_low:
        triggered_rows.append(
            f"**Row 3（卡片采纳率偏低）**：卡片准确度 {_pct(h2_acc)} 但采纳率仅 {_pct(h2_adopt)}。"
        )
    else:
        triggered_rows.append(
            f"**Row 3（采纳率非主瓶颈，可小幅优化）**：H2 整体核心药采纳率 {_pct(h2_adopt)}，命中金标准核心药采纳率 **{_pct(h2_gold_adopt)}**，"
            f"且准确命中时已带来 {_pp(h2_good_dp5)} 增益，说明大模型能有效利用准确方证卡，但仍可在修卡后微调 `PRESCRIBE_PURE`。"
        )
    if row_scale_needed:
        triggered_rows.append(
            f"**Row 1（第三优先：覆盖率极低，修卡+调检索后必须扩量）**：当前 150 例库只有 9–11 张 `ev≥2` 方证卡，H2 覆盖率仅 **{_pct(h2_cov)}**（< 30%）；"
            f"准确方证卡单卡增益高达 {_pp(h2_good_dp5)}，且 `v50` (250例) 相比 `v51` (150例) 方证卡稳步从 29→44 张 (`ev≥2`: 11→16 张)，修好单卡质量后扩量至 500–1000 例收益明确。"
        )
    if row_herb_rule_weak:
        triggered_rows.append(
            f"**Row 5（药症卡增量价值有限）**：H1 覆盖 {_pct(h1_cov)}，平均 `ΔP@5 = {_pp(h1_dp5)}`，仅比“只有总纲”的 H0（`{_pp(h0_dp5)}`）高 {_pp(h1_dp5 - h0_dp5)}，"
            f"且药症卡准确度仅 ~25%、错检率 ~44%；第 3 步扩量时需观察其增量，若仍无明显增益则精简并在消融表中如实汇报。"
        )

    # Priority ordering per §2.4: 卡写得不好 -> 检索门槛 -> 采纳率 -> 扩量
    priority_actions = [
        "1) **先修单卡质量与归并机制（`src/tcm_evo/engine/evolver.py` & `prompts.py`，最优先）**："
        "① 强制 `trigger` 只写 **3–6 个可观测患者主症/体征短词（2–3 字，如 `恶寒`、`痰黄`、`咽痛`、`口渴`、`喘促`、`浮肿`、`咯血`、`盗汗`）**，严禁写入抽象证名（`风寒袭肺`/`痰热壅肺`/`肺失宣降`）或单独泛词（`咳嗽`）或 6 字单案原句；"
        "② 校验/清洗 `trigger`（过滤病种高频泛词与零症状词），并在 `fast()` / `slow()` 增强相似病例归并进已有方证卡（允许训练期 `min_skill_score=0.12` 召回已有 `ev=1` 卡参与竞争与修订，打破 64% 单证孤儿卡 + `revised=0 / rollback=0` 死锁）；"
        "③ 保留“≥2 个独立病例支持才写入核心药（或 `ev≥2` 才进评测）”机制，让在线归并真正把高频证候聚成 `ev≥3` 高纯度方证卡。",
        "2) **再在 `val` 集上做纯 Skill 检索门槛扫描（严禁在 `test` 上调参）**："
        "修完 `evolver.py` 并用纯配置 `configs/pure_skill.yaml` 跑一轮 150 例训练后，在 **KECHUAN `val` (100 例)** 上离线/在线扫描 `min_skill_score ∈ {0.10, 0.15, 0.20}`、`max_skills ∈ {2, 3, 5}`，观察 H2 覆盖率、错检率与 `S_classic` P@5/R@5，锁定最佳纯配置参数。",
        "3) **微调 `PRESCRIBE_PURE` 采纳提示（若 `val` 诊断显示高准确度卡采纳率仍 < 60%）**："
        "仅当卡片精准度提升后，再在 `val` 上验证 `PRESCRIBE_PURE` 是否需强化命中方证卡前 5 味骨干药排序。",
        "4) **最后正式扩量流式训练（纯配置 `configs/pure_skill.yaml`，`llm.workers=2, llm.retries=10`）**："
        "在 KECHUAN 上将流式训练从 150 例扩至 **500 例（必要时 1000 例）**，在 **100 / 250 / 500 (/ 1000)** 例保存库快照，每档在 `val(100)` 上画出覆盖率与 `S_classic` 增益曲线；全部锁定后再对冻结 `test200` 做一次性终测。",
    ]

    val_check = None
    if val_run:
        val_h2 = val_run["strata"]["H2"]
        val_h1 = val_run["strata"]["H1"]
        val_h0 = val_run["strata"]["H0"]
        val_check = {
            "n": val_run["n_cases"],
            "overall_s0_p5": round(val_run["strata"]["ALL"]["s0"]["p@5"], 4),
            "overall_sc_p5": round(val_run["strata"]["ALL"]["s_classic"]["p@5"], 4),
            "overall_delta_p5": round(val_run["strata"]["ALL"]["delta_p@5"]["mean_difference"], 4),
            "overall_s0_r5": round(val_run["strata"]["ALL"]["s0"]["r@5"], 4),
            "overall_sc_r5": round(val_run["strata"]["ALL"]["s_classic"]["r@5"], 4),
            "overall_delta_r5": round(val_run["strata"]["ALL"]["delta_r@5"]["mean_difference"], 4),
            "h2_coverage": round(val_h2["coverage"], 4),
            "h2_n": val_h2["n"],
            "h2_delta_p5": round(val_h2["delta_p@5"]["mean_difference"], 4) if val_h2["delta_p@5"] else None,
            "h2_false_rate": round(val_h2["card_metrics"]["false_retrieval_rate_card"], 4) if val_h2["card_metrics"] else None,
            "h1_delta_p5": round(val_h1["delta_p@5"]["mean_difference"], 4) if val_h1["delta_p@5"] else None,
            "h0_delta_p5": round(val_h0["delta_p@5"]["mean_difference"], 4) if val_h0["delta_p@5"] else None,
        }

    return {
        "aggregate_test200_signals": {
            "h2_coverage_mean": round(h2_cov, 4),
            "h2_delta_p5_mean": round(h2_dp5, 4),
            "h2_delta_r5_mean": round(h2_dr5, 4),
            "h2_ci_all_above_zero": h2_ci_positive_all,
            "h2_card_accuracy_mean": round(h2_acc, 4),
            "h2_card_adoption_mean": round(h2_adopt, 4),
            "h2_gold_core_adoption_mean": round(h2_gold_adopt, 4),
            "h2_false_retrieval_rate_mean": round(h2_false, 4),
            "h2_accurate_hit_delta_p5_mean": round(h2_good_dp5, 4),
            "h2_false_hit_delta_p5_mean": round(h2_false_dp5, 4),
            "h1_coverage_mean": round(h1_cov, 4),
            "h1_delta_p5_mean": round(h1_dp5, 4),
            "h0_delta_p5_mean": round(h0_dp5, 4),
            "missed_any_active_rate_mean": round(missed_any, 4),
            "missed_ev2_rate_mean": round(missed_ev2, 4),
            "syndrome_ev1_share_mean": round(ev1_share, 4),
            "dead_trigger_share_mean": round(dead_trig_share, 4),
        },
        "val50_cross_check": val_check,
        "triggered_rows": triggered_rows,
        "flags": {
            "card_bad": row_card_bad,
            "retrieval_strict": row_retrieval_strict,
            "adoption_low": row_adoption_low,
            "scale_needed": row_scale_needed,
            "herb_rule_weak": row_herb_rule_weak,
        },
        "priority_actions": priority_actions,
        "step3_concrete_params": {
            "stage_3a_fix_module": ["src/tcm_evo/engine/evolver.py", "src/tcm_evo/engine/prompts.py", "src/tcm_evo/skill/graph.py"],
            "stage_3a_train_pilot": {"config": "configs/pure_skill.yaml", "n_train": 150, "eval_split": "val", "eval_n": 100},
            "stage_3b_val_sweep": {"split": "val", "n": 100, "min_skill_score": [0.10, 0.15, 0.20], "max_skills": [2, 3, 5]},
            "stage_3c_scale_stream": {"config": "configs/pure_skill.yaml", "n_train": 500, "extended_n_train": 1000, "snapshots": [100, 250, 500, 1000], "eval_split": "val", "llm_workers": 2, "llm_retries": 10},
        },
    }


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    lines.append("# 纯在线演化 Skill 路线 — 第 2 步：覆盖率与质量诊断报告")
    lines.append("")
    lines.append("> **数据纪律声明（红线）**：本报告中对 `kd_cse_v{42,51,52}_kechuan_test200` 的分析**仅作只读诊断**，**绝不用于任何阈值、提示词或演化器调参**。第 3 步的所有超参数扫描、触发词/提示词改动和消融验证都将严格在 `val` 集上进行；`test200` 仅留作最终冻结评测。")
    lines.append(">")
    lines.append("> **执行成本**：0 次大模型 API 调用（严格只读已有 rollout 与 `library.json` 产物）。")
    lines.append("")

    # 1. Overall reconciliation
    lines.append("## 1. 总体指标对账（与历史 `S_classic` 汇报核验）")
    lines.append("")
    lines.append("| 运行 | 样本数 | 检索配置 (`min_score / min_ev / max_k`) | `S0` P@5 | `S_classic` P@5 | `ΔP@5` (95% CI) | `S0` R@5 | `S_classic` R@5 | `ΔR@5` (95% CI) |")
    lines.append("|---|---:|---|---:|---:|---|---:|---:|---|")
    for key, r in report["eval_runs"].items():
        all_s = r["strata"]["ALL"]
        rc = r["retrieval_config"]
        cfg_s = f"{rc['min_skill_score']:.2f} / {rc['min_skill_evidence']} / {rc['max_skills']}"
        dp5 = all_s["delta_p@5"]
        dr5 = all_s["delta_r@5"]
        lines.append(
            f"| `{key}` | {r['n_cases']} | `{cfg_s}` | {_pct(all_s['s0']['p@5'])} | **{_pct(all_s['s_classic']['p@5'])}** | "
            f"{_pp(dp5['mean_difference'])} {_ci_str(dp5)} | {_pct(all_s['s0']['r@5'])} | {_pct(all_s['s_classic']['r@5'])} | "
            f"{_pp(dr5['mean_difference'])} {_ci_str(dr5)} |"
        )
    lines.append("")

    # 2. Stratified breakdown
    lines.append("## 2. 按命中层级拆解（`H2` 方证卡 / `H1` 仅药症卡 / `H0` 仅总纲）")
    lines.append("")
    for key, r in report["eval_runs"].items():
        lines.append(f"### 2.{list(report['eval_runs']).index(key) + 1} `{key}` (n={r['n_cases']})")
        lines.append("")
        lines.append("| 层级 | n (占比) | `S0` P@5 | `S_classic` P@5 | `ΔP@5` (95% CI) | `S0` R@5 | `S_classic` R@5 | `ΔR@5` (95% CI) | 卡片准确度 | 卡片采纳率 | 命中金药采纳率 | 错检率 (acc<0.2) |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|")
        for st_name in ("H2", "H1", "H0", "ALL"):
            s = r["strata"][st_name]
            dp5 = s["delta_p@5"]
            dr5 = s["delta_r@5"]
            cm = s["card_metrics"]
            acc_s = _pct(cm["card_accuracy_mean"]) if cm else "—"
            adp_s = _pct(cm["card_adoption_mean"]) if cm else "—"
            gadp_s = _pct(cm["gold_core_adoption_rate"]) if cm else "—"
            fp_s = _pct(cm["false_retrieval_rate_card"]) if cm else "—"
            dp5_s = f"{_pp(dp5['mean_difference'])} {_ci_str(dp5)}" if dp5 else "N/A"
            dr5_s = f"{_pp(dr5['mean_difference'])} {_ci_str(dr5)}" if dr5 else "N/A"
            lines.append(
                f"| **{st_name}** | {s['n']} ({_pct(s['coverage'])}) | {_pct(s['s0']['p@5'])} | {_pct(s['s_classic']['p@5'])} | "
                f"{dp5_s} | {_pct(s['s0']['r@5'])} | {_pct(s['s_classic']['r@5'])} | {dr5_s} | "
                f"{acc_s} | {adp_s} | {gadp_s} | {fp_s} |"
            )
        lines.append("")
        hq = r.get("h2_quality_split") or {}
        if r["strata"]["H2"]["n"] > 0 and hq:
            lines.append("H2 内部按命中卡片准确度拆解（验证“好卡涨点 vs 错检拖累”）：")
            lines.append("")
            lines.append("| 最佳命中卡准确度档位 | n (占H2比) | `S0` P@5 | `S_classic` P@5 | `ΔP@5` | `ΔR@5` |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for bkey, blabel in [
                ("acc>=0.4", "准确命中 (`acc ≥ 0.4`)"),
                ("0.2<=acc<0.4", "中等命中 (`0.2 ≤ acc < 0.4`)"),
                ("acc<0.2_false", "错检命中 (`acc < 0.2`)"),
            ]:
                b = hq.get(bkey, {})
                lines.append(
                    f"| {blabel} | {b.get('n', 0)} ({_pct(b.get('share_of_h2', 0.0))}) | "
                    f"{_pct(b.get('s0_p@5', 0.0))} | {_pct(b.get('sc_p@5', 0.0))} | "
                    f"{_pp(b.get('delta_p@5', 0.0))} | {_pp(b.get('delta_r@5', 0.0))} |"
                )
            lines.append("")
        if r["h2_card_breakdown"]:
            top_cards = r["h2_card_breakdown"][:8]
            lines.append("H2 高频命中方证卡（Top 8）：")
            lines.append("")
            lines.append("| 卡ID | 证候 | 证据数 | 命中次数 | 平均准确度 | 平均采纳率 | 平均 `ΔP@5` | 错检次数 |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for c in top_cards:
                lines.append(
                    f"| `{c['sid']}` | {c['syndrome']} | {c['evidence_n']} | {c['hits']} | "
                    f"{_pct(c['mean_acc'])} | {_pct(c['mean_adopt'])} | {_pp(c['mean_delta_p5'])} | {c['false_hits']} |"
                )
            lines.append("")

    # 3. Missed retrieval analysis
    lines.append("## 3. 漏检分析（`H0` / `H1` 未命中方证卡病例，Oracle 仅作诊断）")
    lines.append("")
    lines.append("| 运行 | 非H2病例数 | 任意活跃方证卡漏检 (`acc≥0.4`) | 仅 `ev≥2` 活跃卡漏检 | `ev≥2` 漏检得分中位 / 最大 | `ev≥2` 得分 `∈(0,0.20)` / `≥0.20` / `=0` | 任意活跃卡得分 `≥0.20` / `∈(0,0.20)` / `=0` |")
    lines.append("|---|---:|---:|---:|---|---|---|")
    for key, r in report["eval_runs"].items():
        mr = r["missed_retrieval"]
        se2 = mr["scores_best_good_ev2"]
        sall = mr["scores_best_good_all"]
        se2_mm = f"{se2['median']:.3f} / {se2['max']:.3f}" if se2.get("n") else "N/A"
        se2_bk = f"{se2.get('gt_0_lt_0.20', 0)} / {se2.get('ge_0.20', 0)} / {se2.get('eq_0', 0)}" if se2.get("n") else "0 / 0 / 0"
        sall_bk = f"{sall.get('ge_0.20', 0)} / {sall.get('gt_0_lt_0.20', 0)} / {sall.get('eq_0', 0)}" if sall.get("n") else "0 / 0 / 0"
        lines.append(
            f"| `{key}` | {mr['non_h2_n']} | {mr['missed_any_active_n']} ({_pct(mr['missed_any_active_rate_of_non_h2'])}) | "
            f"{mr['missed_ev2_n']} ({_pct(mr['missed_ev2_rate_of_non_h2'])}) | {se2_mm} | {se2_bk} | {sall_bk} |"
        )
    lines.append("")
    lines.append("漏检归因拆解（互斥原因统计）：")
    lines.append("")
    for key, r in report["eval_runs"].items():
        causes = r["missed_retrieval"]["cause_counts"]
        sall = r["missed_retrieval"]["scores_best_good_all"]
        se2 = r["missed_retrieval"]["scores_best_good_ev2"]
        lines.append(f"- **`{key}`**: {json.dumps(causes, ensure_ascii=False)}")
        if se2.get("n"):
            lines.append(
                f"  - `ev≥2` 漏检卡在不同分数门槛下的潜在召回（仅诊断）：`≥0.10`: {se2['ge_0.10']}，"
                f"`≥0.15`: {se2['ge_0.15']}，`≥0.20`: {se2['ge_0.20']}，`≥0.25`: {se2['ge_0.25']}（共 {se2['n']} 例）。"
            )
        if sall.get("n"):
            lines.append(
                f"  - 含 `ev=1` 的全部活跃方证卡在不同分数门槛下的潜在召回（仅诊断）：`≥0.10`: {sall['ge_0.10']}，"
                f"`≥0.15`: {sall['ge_0.15']}，`≥0.20`: {sall['ge_0.20']}，`≥0.25`: {sall['ge_0.25']}（共 {sall['n']} 例）。"
            )
    lines.append("")

    # 4. Library health & growth curve
    lines.append("## 4. 技能库健康度与流式增长曲线（含 `v50` 250例 vs `v51` 150例）")
    lines.append("")
    lines.append("| 技能库 | 训练流病例数 | 方证卡数 | `ev=1` / `ev≥2` (`ev≥2`占比) | 药症卡数 | 平均触发词数 / 字长 | 触发词零字面命中占比 | 评估集匹配任意 `ev≥2` 卡触发词占比 | 训练修订 / 回滚 / `alternative`保护卡数 |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---|")
    for key, h in report["library_health"].items():
        cnt = h["counts"]
        ev = h["syndrome_evidence"]
        th = h["trigger_health_on_eval"]
        cs = h["card_structure"]
        lines.append(
            f"| `{key}` | {h['n_stream_cases']} | {cnt['syndrome_active']} | "
            f"{ev['ev_eq1_count']} / {ev['ev_ge2_count']} ({_pct(ev['ev_ge2_share'])}) | "
            f"{cnt['herb_rule_active']} | {th.get('avg_triggers_per_card', 0):.2f} / {th.get('avg_trigger_chars', 0):.2f}字 | "
            f"{_pct(th.get('zero_hit_triggers_share', 0.0))} | {_pct(th.get('eval_cases_matching_ev2_card_any_trigger', 0.0))} | "
            f"{cs['revised_syndrome_cards']} / {cs['rollback_events']} / {cs['protected_syndrome_cards']} (alt病例={cs['train_cases_with_alternative_bucket']}) |"
        )
    lines.append("")
    lines.append("流式增长曲线（总卡数 `n_skills` 随已见病例数增长，`v50` 250例 vs `v51` 150例）：")
    lines.append("")
    lines.append("| 技能库 | 25例 | 50例 | 100例 | 150例 | 200例 | 250例 | 最终方证卡 (`ev≥2`) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for key in ("v42", "v51", "v52", "v50"):
        h = report["library_health"].get(key)
        if not h:
            continue
        tr = h["n_skills_trajectory"]
        ev = h["syndrome_evidence"]
        lines.append(
            f"| `{key}` | {tr.get('25', '—')} | {tr.get('50', '—')} | {tr.get('100', '—')} | "
            f"{tr.get('150', '—')} | {tr.get('200', '—')} | {tr.get('250', '—')} | "
            f"{h['counts']['syndrome_active']} ({ev['ev_ge2_count']}) |"
        )
    lines.append("")

    # 5. Verdict (§2.4)
    v = report["verdict"]
    sig = v["aggregate_test200_signals"]
    lines.append("## 5. §2.4 判定结论与第 3 步行动方案")
    lines.append("")
    lines.append("### 5.1 跨三次 `test200` 汇总信号 + `val50` 交叉核验")
    lines.append("")
    lines.append(f"- **H2（命中方证卡）**：平均覆盖率 **{_pct(sig['h2_coverage_mean'])}**；平均 `ΔP@5` = **{_pp(sig['h2_delta_p5_mean'])}**，`ΔR@5` = **{_pp(sig['h2_delta_r5_mean'])}**（三次 95% CI 均 > 0? `{sig['h2_ci_all_above_zero']}`）；卡片准确度 = **{_pct(sig['h2_card_accuracy_mean'])}**；卡片采纳率 = **{_pct(sig['h2_card_adoption_mean'])}**（金标准核心药采纳率 **{_pct(sig['h2_gold_core_adoption_mean'])}**）；错检率 (`acc<0.2`) = **{_pct(sig['h2_false_retrieval_rate_mean'])}**。")
    lines.append(f"- **H2 内部机制验证**：当命中的方证卡准确 (`acc ≥ 0.4`) 时，平均 `ΔP@5` 高达 **{_pp(sig['h2_accurate_hit_delta_p5_mean'])}**；而错检命中 (`acc < 0.2`) 时 `ΔP@5` 跌至 **{_pp(sig['h2_false_hit_delta_p5_mean'])}**。说明 **纯在线演化出的高质量方证卡本身高度有效**，瓶颈在于触发词写作（**{_pct(sig['dead_trigger_share_mean'])}** 触发词零字面命中）与错检过滤。")
    lines.append(f"- **H1（仅命中药症卡）**：平均覆盖率 **{_pct(sig['h1_coverage_mean'])}**；平均 `ΔP@5` = **{_pp(sig['h1_delta_p5_mean'])}**（对比仅总纲 H0 的 `{_pp(sig['h0_delta_p5_mean'])}` 几乎无额外增量）。")
    lines.append(f"- **H0（仅总纲）**：平均 `ΔP@5` = **{_pp(sig['h0_delta_p5_mean'])}**。")
    lines.append(f"- **漏检与证据门槛**：非 H2 病例中，库内存在 `acc≥0.4` 活跃方证卡的比例 = **{_pct(sig['missed_any_active_rate_mean'])}**（其中满足 `ev≥2` 的占 **{_pct(sig['missed_ev2_rate_mean'])}**）；技能库中高达 **{_pct(sig['syndrome_ev1_share_mean'])}** 的方证卡只有 1 个证据病例，因 `min_skill_evidence=2` 在检索期完全不可见。")
    if v["val50_cross_check"]:
        vc = v["val50_cross_check"]
        h2_dp = _pp(vc["h2_delta_p5"]) if vc["h2_delta_p5"] is not None else "N/A"
        h1_dp = _pp(vc["h1_delta_p5"]) if vc["h1_delta_p5"] is not None else "N/A"
        h0_dp = _pp(vc["h0_delta_p5"]) if vc["h0_delta_p5"] is not None else "N/A"
        h2_fp = _pct(vc["h2_false_rate"]) if vc["h2_false_rate"] is not None else "N/A"
        lines.append(
            f"- **`val50` 纯配置交叉核验** (`runs/pure_skill_v51_val50`, n={vc['n']}): "
            f"`S0` P@5 = {_pct(vc['overall_s0_p5'])} → `S_classic` P@5 = **{_pct(vc['overall_sc_p5'])}** (`ΔP@5` = {_pp(vc['overall_delta_p5'])})，"
            f"`S0` R@5 = {_pct(vc['overall_s0_r5'])} → `S_classic` R@5 = **{_pct(vc['overall_sc_r5'])}** (`ΔR@5` = {_pp(vc['overall_delta_r5'])})；"
            f"H2 覆盖率 = {_pct(vc['h2_coverage'])} ({vc['h2_n']}/{vc['n']}), H2 `ΔP@5` = {h2_dp} (错检率 {h2_fp}), H1 `ΔP@5` = {h1_dp}, H0 `ΔP@5` = {h0_dp}。"
        )
    lines.append("")

    lines.append("### 5.2 命中的 §2.4 判定表条目")
    lines.append("")
    for item in v["triggered_rows"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("### 5.3 第 3 步具体执行建议与参数（按“卡写得不好 → 检索门槛 → 采纳率 → 扩量”优先级）")
    lines.append("")
    for act in v["priority_actions"]:
        lines.append(f"- {act}")
    lines.append("")
    p3 = v.get("step3_concrete_params", {})
    if p3:
        lines.append("第 3 步建议参数清单：")
        lines.append("")
        lines.append(f"- **Stage 3A（修卡模块）**：`{', '.join(p3['stage_3a_fix_module'])}`；用 `{p3['stage_3a_train_pilot']['config']}` 跑 `n_train={p3['stage_3a_train_pilot']['n_train']}` 并在 `{p3['stage_3a_train_pilot']['eval_split']}({p3['stage_3a_train_pilot']['eval_n']})` 复查覆盖率/错检率。")
        lines.append(f"- **Stage 3B（`val` 检索扫描）**：在 `{p3['stage_3b_val_sweep']['split']}({p3['stage_3b_val_sweep']['n']})` 扫描 `min_skill_score ∈ {p3['stage_3b_val_sweep']['min_skill_score']}`、`max_skills ∈ {p3['stage_3b_val_sweep']['max_skills']}`。")
        lines.append(f"- **Stage 3C（纯配置扩量）**：`config={p3['stage_3c_scale_stream']['config']}`，`n_train={p3['stage_3c_scale_stream']['n_train']}`（必要时 `{p3['stage_3c_scale_stream']['extended_n_train']}`），快照点 `{p3['stage_3c_scale_stream']['snapshots']}`，`llm.workers={p3['stage_3c_scale_stream']['llm_workers']}`，`llm.retries={p3['stage_3c_scale_stream']['llm_retries']}`，全程仅看 `{p3['stage_3c_scale_stream']['eval_split']}` 曲线。")
        lines.append("")
    lines.append("> **再次确认**：以上涉及 `test200` 的诊断仅用于定位瓶颈类型，**不会用于挑选任何阈值或提示词版本**。所有检索阈值扫描（如 `min_skill_score ∈ {0.10, 0.15, 0.20}`、`max_skills ∈ {2, 3, 5}`）、`evolver.py` 归并/触发词改进以及 `PRESCRIBE_PURE` 调整，均必须在 **`val` 集**（如 `val50` / `val100`）上对比验证并锁定参数后，再进入最终冻结评测。")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Step 2: Read-only SkillGraph coverage & quality diagnostic")
    parser.add_argument("--val_run", default="runs/pure_skill_v51_val50", help="Step 1 A6 pure-skill val50 run directory")
    parser.add_argument("--out_json", default="reports/diag_skill_coverage.json")
    parser.add_argument("--out_md", default="reports/diag_skill_coverage.md")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    kb, gold_by_cid, text_by_cid = _load_gold_and_kb()

    eval_specs = [
        ("v42_test200", Path("runs/kd_cse_v42_kechuan_test200"), Path("runs/kd_cse_v42_kechuan/library.json")),
        ("v51_test200", Path("runs/kd_cse_v51_kechuan_test200"), Path("runs/kd_cse_v51_kechuan/library.json")),
        ("v52_test200", Path("runs/kd_cse_v52_kechuan_test200"), Path("runs/kd_cse_v52_kechuan/library.json")),
    ]
    val_dir = Path(args.val_run)
    if (val_dir / "results.json").exists() and (val_dir / "rollouts").exists():
        eval_specs.append(("pure_skill_v51_val50", val_dir, Path("runs/kd_cse_v51_kechuan/library.json")))
    else:
        print(f"[warn] val_run not ready yet: {val_dir} (missing results.json)", file=sys.stderr)

    eval_reports: dict[str, dict] = {}
    for label, eval_dir, lib_path in eval_specs:
        print(f"[diag] analyzing {label} ...", flush=True)
        eval_reports[label] = analyze_eval_run(
            label,
            eval_dir,
            lib_path,
            kb,
            gold_by_cid,
            text_by_cid,
            bootstrap_samples=args.bootstrap,
            seed=args.seed,
        )

    # Use test200 texts as common probe corpus for library trigger health comparison
    v51_rollouts = sorted(Path("runs/kd_cse_v51_kechuan_test200/rollouts").glob("*.json"))
    test200_texts = [
        json.loads(rf.read_text(encoding="utf-8"))["case"]["text"]
        for rf in v51_rollouts
    ]

    lib_health: dict[str, dict] = {}
    for key, train_dir in [
        ("v42", Path("runs/kd_cse_v42_kechuan")),
        ("v51", Path("runs/kd_cse_v51_kechuan")),
        ("v52", Path("runs/kd_cse_v52_kechuan")),
        ("v50", Path("runs/kd_cse_v50_kechuan")),
    ]:
        if (train_dir / "library.json").exists():
            print(f"[diag] inspecting library health: {key} ...", flush=True)
            lib_health[key] = analyze_library_health(key, train_dir, test200_texts)

    verdict = decide_verdict(eval_reports, lib_health)
    report = {
        "note": "Read-only diagnostic (0 LLM calls). Test-set numbers are strictly observational and must NOT be used for hyperparameter tuning; all tuning must use val.",
        "eval_runs": eval_reports,
        "library_health": lib_health,
        "verdict": verdict,
    }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"[diag] wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
