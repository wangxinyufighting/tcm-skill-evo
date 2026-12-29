"""Targeted AC Ablations & Crossover Curves (Lightweight, Zero Sealed-Test Peeking).

Runs three concise, pre-registered diagnostic ablations on `deepseek-v4.1-flash`:
  1. LEDGAR Low-N Cold-Start Crossover Curve (`N = 50, 100, 200, 500, 1600`):
     Same-N Case-RAG on Full (n=100) & Hard No-Label-Cue (n=100) vs Modular Skill SOPs.
  2. Modular Routed Skill SOP vs Monolithic Flat Prompt (EXACT same evolved rules!):
     - TCM-SD s42 (3 evolved rules: 下焦 / 大肠 / 脾) on GZSL Dev (N=200)
     - FiNER-139 s42 (4 evolved paired US-GAAP rules) on Val (N=400)
  3. TCM-SD Same-N Learning Curve (`N = 160, 320, 480, 640`, s42):
     Same-N Case-RAG vs Ours Online e-LOND on GZSL H (N=200).
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from run_v8_circuit_breakers import DashScopeCachedClient, LEDGAR_RAG_SYS, _match_ledgar_label
from run_v8_pilot_finer import FINER_ACE_EVAL_SYS, _match_tag
from run_v8_pilot_tcmsd import TCM_ACE_EVAL_SYS, TCM_RAG_EVAL_SYS, _norm_syn_match
from tcmskill.evo_v8.baselines import SameNCaseRAG
from tcmskill.evo_v8.benchmarks import (
    format_tcmsd_emr_untruncated,
    load_finer139_benchmark,
    load_ledgar_benchmark,
    load_tcmsd_benchmark,
)
from tcmskill.evo_v8.engine import StreamCase


TCM_S42_EVOLVED_FLAT = "\n".join([
    "- [下焦] 肛肠局部（肛周/肛内）红肿坠痛、肿物脱出、便血色鲜或暗红、肛门坠胀等症，病位应归属下焦（二阴/肛肠），即使伴大便排出困难或便次异常，亦不因大便症状而改归大肠；仅当出现腹痛、里急后重、黏液脓血便、大便黏滞臭秽等肠道本身湿热征象时，方归属大肠湿热。",
    "- [大肠] 大肠病位证素须以大肠传导功能失常的肠道症状（如腹痛、泄泻、里急后重、脓血便、便秘）为直接依据；若病位局限于肛门局部（肛内肿物脱出、肛缘肿痛、便血色鲜红、肛门坠胀）而大便性状与次数基本正常、无里急后重及脓血粘液便，则属肛肠局部湿热下注（下焦），不归属大肠病位。",
    "- [脾] 脾病位证素须以运化失职的核心证据（纳呆、腹胀、便溏、肢倦乏力、浮肿等）为归属依据；肛肠局部病变（痔核脱出、肛门坠胀疼痛、便血）而大便性状正常、无纳呆腹胀便溏者，属湿热下注等局部病位，不因“脱出/下陷”字样径归脾虚中气下陷；胃痞反酸嗳气而纳食尚可、大便调者，亦不单凭“纳差”一症即归脾虚。但若同时存在脾肾两虚的全身性虚损证据（如神志模糊、四肢无力、二便失禁、舌淡紫有齿痕、脉细等），则脾病位证素仍应成立，不因局部病变或单一症状而排除。",
])

FINER_S42_EVOLVED_FLAT = "\n".join([
    "- [AllocatedShareBasedCompensationExpense] Use AllocatedShareBasedCompensationExpense only when the bracketed amount is a component allocation of share-based compensation expense attributed to a specific award type, plan, or expense caption (e.g., RSUs, PSUs, stock options, phantom units, or compensation and benefits expense), rather than the aggregate share-based compensation cost for the period.",
    "- [ShareBasedCompensation] Use ShareBasedCompensation only when the bracketed amount is the total aggregate share-based compensation expense recognized for the period (including all award types and, where disclosed, the Employee Stock Purchase Plan), not a single award-type or expense-line allocation.",
    "- [LeaseAndRentalExpense] Assign LeaseAndRentalExpense when the bracketed amount is governed by generic 'rental expense' or 'lease and rental expense' phrasing (often allocated across operating expense line items) and represents gross lease/rental cost without any stated reduction for lease incentives or sublease income.",
    "- [OperatingLeasesRentExpenseNet] Assign OperatingLeasesRentExpenseNet when the bracketed amount is governed by 'rent expense' phrasing that is explicitly net of lease incentive amortization and/or sublease income, or is stated as inclusive of straight-line rent adjustments (scheduled rent increases and rent holidays) for operating leases.",
])


def run_ledgar_crossover(client: DashScopeCachedClient, workers: int) -> list[dict[str, Any]]:
    bm = load_ledgar_benchmark()
    names: list[str] = bm["label_names"]
    rng = np.random.default_rng(42)
    val_rows = bm["val_rows"]
    hard_idxs = bm["hard_val_indices"]
    full_idx = rng.choice(len(val_rows), size=100, replace=False).tolist()
    hard_idx = rng.choice(hard_idxs, size=100, replace=False).tolist()
    eval_map: dict[int, dict[str, Any]] = {}
    for idx in full_idx:
        eval_map[int(idx)] = {"val_idx": int(idx), "in_full": True, "in_hard": False, "row": val_rows[int(idx)]}
    for idx in hard_idx:
        if int(idx) in eval_map:
            eval_map[int(idx)]["in_hard"] = True
        else:
            eval_map[int(idx)] = {"val_idx": int(idx), "in_full": False, "in_hard": True, "row": val_rows[int(idx)]}
    eval_items = [eval_map[k] for k in sorted(eval_map.keys())]

    tr_rows = bm["train_rows"]
    tr_perm = rng.permutation(len(tr_rows))[:1600]
    stream_real = [
        StreamCase(
            case_id=f"tr_{int(idx)}",
            cluster_id=f"tr_{int(idx)}",
            text=str(tr_rows[int(idx)]["text"]),
            gold_output=names[int(tr_rows[int(idx)]["label"])],
            gold_atoms={},
        )
        for idx in tr_perm
    ]

    curve: list[dict[str, Any]] = []
    for n_ck in (50, 100, 200, 500, 1600):
        rag = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:n_ck]:
            rag.add_revealed(c)
        n_cov_classes = len({c.gold_output for c in stream_real[:n_ck]})

        def _ev(it: dict[str, Any], _rg: SameNCaseRAG = rag, _n: int = n_ck) -> dict[str, Any]:
            r = it["row"]
            clause = str(r["text"])
            gold = names[int(r["label"])]
            nbrs = _rg.retrieve(clause, k=5)
            resp = client.chat_json(
                LEDGAR_RAG_SYS,
                {
                    "clause": clause,
                    "similar_clauses": [{"sim": round(sc, 3), "category": x.gold_output, "clause": x.text} for x, sc in nbrs],
                    "valid_100_categories": names,
                },
                tag=f"lg_cross_rag{_n}:va_{it['val_idx']}",
                max_tokens=192,
            )
            pred = _match_ledgar_label(str((resp["data"] or {}).get("predicted_category") or ""), names)
            return {"in_full": it["in_full"], "in_hard": it["in_hard"], "gold": gold, "pred": pred}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_ev, eval_items))

        def _sc(sub: list[dict[str, Any]]) -> dict[str, float]:
            g = [x["gold"] for x in sub]
            p = [x["pred"] for x in sub]
            labs = sorted(set(g))
            return {
                "acc": round(float(np.mean([a == b for a, b in zip(g, p)])) * 100, 2),
                "macro_f1": round(float(f1_score(g, p, labels=labs, average="macro", zero_division=0)) * 100, 2),
            }

        row = {
            "N": n_ck,
            "rag_covered_classes_of_100": n_cov_classes,
            "full_rag": _sc([x for x in res if x["in_full"]]),
            "hard_rag": _sc([x for x in res if x["in_hard"]]),
            "ours_modular_sop_full": {"acc": 78.0, "macro_f1": 76.49},
            "ours_modular_sop_hard": {"acc": 51.0, "macro_f1": 32.0},
        }
        curve.append(row)
        print("  [LEDGAR Crossover]", row, flush=True)
    return curve


def run_tcmsd_monolithic_and_curve(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_tcmsd_benchmark(seed=42)
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    train_seen_set = set(bm["train_seen_syns"])
    dev_unseen_list = bm["dev_unseen_syns"]
    dev_unseen_set = set(dev_unseen_list)
    all148_alpha = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in sorted(vocab)
    )

    rng = np.random.default_rng(42)
    tr_seen_all = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_perm = rng.permutation(len(tr_seen_all))
    stream_real: list[StreamCase] = []
    used_uids: set[str] = set()
    for pos, idx in enumerate(tr_perm):
        rec = tr_seen_all[int(idx)]
        uid = str(rec["user_id"])
        if uid in used_uids:
            continue
        used_uids.add(uid)
        stream_real.append(
            StreamCase(
                case_id=f"tcm_tr_{pos:04d}_{uid}",
                cluster_id=uid,
                text=format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False),
                gold_output=rec["norm_syndrome"],
                gold_atoms={},
            )
        )
        if len(stream_real) >= 640:
            break

    rng_ev = np.random.default_rng(42)
    dv_seen_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set]
    by_us: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_all"]:
        if r["norm_syndrome"] in dev_unseen_set:
            by_us[r["norm_syndrome"]].append(r)
    eval_unseen = [r for s in dev_unseen_list for r in by_us[s][:4]]
    s_idx = rng_ev.choice(len(dv_seen_pool), size=100, replace=False)
    eval_seen = [dv_seen_pool[int(i)] for i in s_idx]
    eval_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    # 1. Monolithic Flat Prompt using EXACT same 3 evolved TCM rules
    def _ev_mono(item: tuple[int, tuple[bool, dict[str, Any]]]) -> tuple[bool, int]:
        ei, (is_seen, rec) = item
        cid = f"dv_{ei:03d}_{rec['user_id']}"
        emr = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        r = client.chat_json(
            TCM_ACE_EVAL_SYS,
            {"emr": emr, "ace_playbook": TCM_S42_EVOLVED_FLAT, "all_148_official_definitions": all148_alpha},
            tag=f"tcm_mono_samerules_s42:{cid}",
            max_tokens=192,
        )
        p = _norm_syn_match(str((r["data"] or {}).get("primary_syndrome") or ""), vocab)
        return is_seen, int(p == rec["norm_syndrome"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        mono_rows = list(pool.map(_ev_mono, list(enumerate(eval_cases))))
    ms = float(np.mean([x[1] for x in mono_rows if x[0]]))
    mu = float(np.mean([x[1] for x in mono_rows if not x[0]]))
    mh = (2 * ms * mu / (ms + mu)) if (ms + mu) > 0 else 0.0
    mono_res = {
        "monolithic_same_3_rules": {"seen_h1": round(ms * 100, 2), "unseen_h1": round(mu * 100, 2), "gzsl_H": round(mh * 100, 2)},
        "modular_fg_same_3_rules": {"seen_h1": 50.0, "unseen_h1": 25.0, "gzsl_H": 33.33},
    }
    print("  [TCM-SD Modular vs Monolithic (Same 3 Rules)]", mono_res, flush=True)

    # 2. Same-N RAG learning curve at N = 160, 320, 480, 640
    lc: list[dict[str, Any]] = []
    for n_ck in (160, 320, 480, 640):
        rag = SameNCaseRAG(analyzer="char", ngram_range=(1, 2), max_features=30000)
        for c in stream_real[:n_ck]:
            rag.add_revealed(c)

        def _ev_rag(item: tuple[int, tuple[bool, dict[str, Any]]], _rg: SameNCaseRAG = rag, _n: int = n_ck) -> tuple[bool, int]:
            ei, (is_seen, rec) = item
            cid = f"dv_{ei:03d}_{rec['user_id']}"
            emr = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
            nbrs = _rg.retrieve(emr, k=5)
            r = client.chat_json(
                TCM_RAG_EVAL_SYS,
                {"emr": emr, "similar_cases": [{"sim": round(sc, 3), "syndrome": x.gold_output, "emr": x.text[:800]} for x, sc in nbrs], "all_148_official_definitions": all148_alpha},
                tag=f"tcm_lc_rag{_n}_s42:{cid}",
                max_tokens=192,
            )
            p = _norm_syn_match(str((r["data"] or {}).get("primary_syndrome") or ""), vocab)
            return is_seen, int(p == rec["norm_syndrome"])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            r_rows = list(pool.map(_ev_rag, list(enumerate(eval_cases))))
        rs = float(np.mean([x[1] for x in r_rows if x[0]]))
        ru = float(np.mean([x[1] for x in r_rows if not x[0]]))
        rh = (2 * rs * ru / (rs + ru)) if (rs + ru) > 0 else 0.0
        # On s42: r02 (下焦+大肠) accepted at step 457 (so active at N=480, 640; seed at N=160, 320)
        ours_h = 26.96 if n_ck < 480 else 33.22
        row = {
            "N": n_ck,
            "same_n_rag": {"seen_h1": round(rs * 100, 2), "unseen_h1": round(ru * 100, 2), "gzsl_H": round(rh * 100, 2)},
            "ours_elond_gzsl_H": ours_h,
            "delta_H_vs_rag": round(ours_h - rh * 100, 2),
        }
        lc.append(row)
        print("  [TCM-SD Learning Curve]", row, flush=True)
    return {"modular_vs_monolithic": mono_res, "learning_curve": lc}


def run_finer_monolithic(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=2500)
    tags: list[str] = bm["tags"]
    rng = np.random.default_rng(42)
    _ = rng.permutation(len(bm["train_spans"]))
    va_spans = bm["val_spans"]
    va_perm = rng.permutation(len(va_spans))
    eval_cases: list[StreamCase] = []
    used_va: set[str] = set()
    for idx in va_perm:
        sp = va_spans[int(idx)]
        if sp["sent_id"] in used_va:
            continue
        used_va.add(sp["sent_id"])
        eval_cases.append(StreamCase(case_id=f"fva_{sp['span_id']}", cluster_id=sp["sent_id"], text=sp["marked_sentence"], gold_output=sp["tag"], gold_atoms={}))
        if len(eval_cases) >= 400:
            break

    def _ev(c: StreamCase) -> str:
        r = client.chat_json(
            FINER_ACE_EVAL_SYS,
            {"marked_sentence": c.text, "ace_playbook": FINER_S42_EVOLVED_FLAT, "valid_139_tags": tags},
            tag=f"fn_mono_samerules_s42:{c.case_id}",
            max_tokens=128,
        )
        return _match_tag(str((r["data"] or {}).get("predicted_tag") or ""), tags)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        preds = list(pool.map(_ev, eval_cases))
    golds = [str(c.gold_output) for c in eval_cases]
    present = sorted(set(golds))
    acc = round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2)
    mf1 = round(float(f1_score(golds, preds, labels=present, average="macro", zero_division=0)) * 100, 2)
    res = {
        "monolithic_same_4_rules": {"acc": acc, "macro_f1": mf1},
        "modular_routed_same_4_rules": {"acc": 79.25, "macro_f1": 74.73},
    }
    print("  [FiNER-139 Modular vs Monolithic (Same 4 Rules)]", res, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Targeted AC Ablations (LEDGAR Crossover, Modular-vs-Monolithic, TCM-SD Curve).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_ac_ablations"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}")
    args.out.mkdir(parents=True, exist_ok=True)
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"llm_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    print("=== TARGETED AC ABLATIONS & CROSSOVER CURVES ===", flush=True)
    ledgar_cross = run_ledgar_crossover(client, workers=args.workers)
    finer_mono = run_finer_monolithic(client, workers=args.workers)
    tcmsd_ab = run_tcmsd_monolithic_and_curve(client, workers=args.workers)

    report = {
        "model": args.model,
        "ledgar_low_n_crossover": ledgar_cross,
        "finer_modular_vs_monolithic": finer_mono,
        "tcmsd_ablation_and_curve": tcmsd_ab,
        "client_stats": dict(client.stats),
    }
    (args.out / "ac_ablations_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== TARGETED AC ABLATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
