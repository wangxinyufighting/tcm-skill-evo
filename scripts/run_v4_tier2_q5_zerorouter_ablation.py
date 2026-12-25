"""Tier-2 Rebuttal Experiment Q5: Zero-Router Cross-Family Transfer Ablation (`Kimi-K3.2-Flash` & `GLM-5.4`).

Uses the EXACT same Tier-1 3-doctor split (n=300) and EXACT same zero-router card selection
protocol (`_route_pure_card_text`, herb-free TF-IDF over Markdown card text -> identical `(c1, c2)`
and weights `(w1, w2)` for every single query) as `run_v4_puretext_transfer.py`, adding two tightly
controlled arms to simultaneously disentangle:
  1. "Does zero-router cross-family transfer gain come from card prose or empirical herb statistics?"
     (`v4_puretext_stats_only` vs `zero_shot`, and `v4_puretext_full` / `v4_puretext_concise` vs `v4_puretext_stats_only`)
     *Note*: Under zero-router mode, herb-free observable card prose is STILL required for card
     *retrieval*; this ablation cleanly separates **retrieval prose** from **reader prose**!
  2. "Does verbose Markdown prose hurt `P@5` / `F1` because of prose CONTENT or prose VERBOSITY?"
     (`v4_puretext_concise_rule`: crisp 1-line routing cue + syndrome/treatment + top-2 differential
     boundaries + compact tiered herb stats + concise conditional mods; strips verbose per-herb role
     essays, long formula prose, traps, and growth ledger — ~45-55% shorter than full prose!).

Reuses existing sealed `zero_shot`, `v4_puretext` (full prose), and `v4_full` (CDM-SP+OSP + full prose)
predictions from `runs/scaling_v4/v4_2_judge_transfer/transfer/`.
Outputs saved to `runs/scaling_v4/v4_8_final_rebuttal/q5_zerorouter_ablation.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling_v2 import IncrementalV2, PolicyV2
from rskill.data import HerbNormalizer
from rskill.methods.archskill_llm import _normal_list, _pct, _prose_items, _prose_text
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from run_v4_blind_test_1k_rebuttal import build_stats_only_card_prompt
from run_v4_factorial_ablation import OUTPUT_SCHEMA
from run_v4_puretext_transfer import OUT as TRANSFER_DIR, V4_LLM_DIR, _route_pure_card_text

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_8_final_rebuttal" / "q5_zerorouter_ablation"
KEYS = ("nc_f1@15", "f1@15", "p@5")


def render_concise_rule_card(card: Mapping[str, Any], *, role_label: str, weight_pct: float) -> str:
    """Compact rule card: keeps essential clinical cues, boundaries & tiered herb stats; strips verbose essays."""
    cid = str(card.get("card_id") or f"U{int(card.get('uid', 0)):04d}")
    title = _prose_text(card.get("title")) or f"技能卡{cid}"
    lines = [f"### [{cid}] {title}（{role_label} {weight_pct:.0%}）"]
    summary = _prose_text(card.get("routing_summary"))
    if summary:
        lines.append(f"线索：{summary[:80]}")
    syn = _prose_items(card.get("abduced_syndrome"))[:2]
    trt = _prose_items(card.get("abduced_treatment"))[:2]
    if syn or trt:
        lines.append(f"证治：{'/'.join(syn)} → {'/'.join(trt)}")
    diffs = _prose_items(card.get("differential_boundaries"))[:2]
    if diffs:
        lines.append("鉴别：" + "；".join(d[:45] for d in diffs))

    stats: dict[str, float] = {}
    for key in ("core_backbone_stats", "frequent_adjuncts_stats"):
        for item in card.get(key, []):
            if isinstance(item, Mapping) and item.get("herb"):
                h = str(item["herb"])
                stats[h] = max(stats.get(h, 0.0), float(item.get("p", 0.0)))
    ordered = sorted(stats.items(), key=lambda kv: (-kv[1], kv[0]))
    t1 = [(h, p) for h, p in ordered if p >= 0.70]
    t2 = [(h, p) for h, p in ordered if 0.40 <= p < 0.70]
    t3 = [(h, p) for h, p in ordered if p < 0.40][:12]
    if t1:
        lines.append("核心(≥70%)：" + "、".join(f"{h}{_pct(p)}" for h, p in t1))
    if t2:
        lines.append("佐药(40-69%)：" + "、".join(f"{h}{_pct(p)}" for h, p in t2))
    if t3:
        lines.append("候选(<40%)：" + "、".join(f"{h}{_pct(p)}" for h, p in t3))

    mods = []
    for item in (card.get("conditional_modifications") or [])[:2]:
        if isinstance(item, Mapping):
            tr = _prose_text(item.get("trigger"))[:30]
            ac = {"ADD": "加", "SUPPRESS": "避", "REPLACE": "换"}.get(_prose_text(item.get("action")), "")
            hs = _normal_list(item.get("herbs"))[:3]
            if tr and hs:
                mods.append(f"{tr}→{ac}{'、'.join(hs)}")
    if mods:
        lines.append("加减：" + "；".join(mods))
    return "\n".join(lines)


def build_concise_rule_card_prompt(
    patient_text: str,
    selected_cards: Sequence[Mapping[str, Any]],
    norm_weights: Sequence[float],
    mode: str,
) -> str:
    """Concise-Rule Card Reader Prompt (~50% shorter than full prose, preserving key cues + tiered stats)."""
    w0 = float(norm_weights[0]) if len(norm_weights) >= 1 else 1.0
    w1 = float(norm_weights[1]) if len(norm_weights) >= 2 else 0.0
    roles = ("主卡", "副卡")
    wts = (w0, w1)
    cards_md = "\n\n".join(
        render_concise_rule_card(c, role_label=roles[i], weight_pct=wts[i])
        for i, c in enumerate(selected_cards[:2])
    )
    material = {
        "patient_text": str(patient_text),
        "mode": str(mode),
        "concise_cards": cards_md,
    }
    return (
        "请结合患者四诊病历与两张精简技能卡进行辨证论治并开具处方：\n"
        "1. 辨证定方：核对线索、鉴别与证治，独立概括证候（syndrome）、治法（treatment）和方名/方义（formula）。\n"
        "2. 排序锚定：herbs 输出按主次确信度由高到低排序的 15 味规范中药（纯字符串数组，无重复）；"
        "将核心骨干药（≥70%及双卡共有高频药）优先排入前 5 位，再结合主副权重、佐药与加减规则补齐其余药位。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()
    g_tr, g_va, *_ = engine.load_isolated_gancao(norm)
    students = ["workbuddy-ai/kimi-k3.2-flash", "workbuddy-ai/glm-5.4"]

    # Reconstruct EXACT same Tier-1 3-doctor splits, active cards, and zero-router selection as run_v4_puretext_transfer.py!
    flow_ctx = {}
    all_ids: list[str] = []
    for doc in engine.DOCS:
        tr, va = engine.get_tier1_doctor_split(g_tr, g_va, doc)
        tr_norm = [{**r, "herbs": tuple(norm.normalize_list(r["herbs"]))} for r in tr[:1800]]
        va_norm = [{**r, "herbs": tuple(norm.normalize_list(r["herbs"]))} for r in va]
        all_ids.extend(r["case_id"] for r in va_norm)
        fdir = V4_LLM_DIR / "tier1" / doc
        st = IncrementalV2(n0=100, arm="v2A", k=30, policy=PolicyV2())
        cur = 0
        for s in (100, 250, 500, 1000, 1800):
            tgt = min(s, len(tr_norm))
            for r in tr_norm[cur:tgt]:
                st.observe(str(r["text"]), tuple(r["herbs"]), "train")
            st.flush_pool()
            cur = tgt
        active_keys = [(int(c.uid), int(c.refreshed)) for c in st.cards]
        card_map: dict[tuple[int, int], dict] = {}
        for croot in (engine.ROOT / "runs/scaling_s3/s3_1_llm/tier1" / doc / "cards", fdir / "cards"):
            if croot.is_dir():
                for p in sorted(croot.glob("*.json")):
                    parts = p.stem.split("_")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        obj = read(p).get("card")
                        if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                            card_map[(int(parts[0]), int(parts[1]))] = obj
        active_cards = []
        for idx, (uid, ver) in enumerate(active_keys):
            c_obj = dict(card_map[(uid, ver)])
            c_obj["card_id"] = f"U{uid:04d}"
            c_obj["cluster"] = idx
            active_cards.append(c_obj)
        ids, nw = _route_pure_card_text(active_cards, [str(r["text"]) for r in va_norm])
        cores = s2.core_herbs(tr_norm, threshold=0.40)
        flow_ctx[doc] = {"va": va_norm, "cards": active_cards, "ids": ids, "nw": nw, "cores": cores}

    # Verify exact prompt length contrast across stats_only vs concise_rule vs full_prose!
    len_stats, len_concise, len_full = [], [], []
    prompts_by_arm: dict[str, list[tuple[str, dict, list[dict], list[float], str]]] = {
        "puretext_stats_only": [],
        "puretext_concise_rule": [],
    }
    for doc in engine.DOCS:
        ctx = flow_ctx[doc]
        for j, row in enumerate(ctx["va"]):
            c1, c2 = int(ctx["ids"][j, 0]), int(ctx["ids"][j, 1])
            sel = [ctx["cards"][c1], ctx["cards"][c2]]
            w = [round(float(ctx["nw"][j, 0]), 4), round(float(ctx["nw"][j, 1]), 4)]
            mode = "dominant_primary" if w[0] >= 0.72 else "complementary_dual"
            txt = clean(row["text"])
            p_st = build_stats_only_card_prompt(txt, sel, w, mode)
            p_co = build_concise_rule_card_prompt(txt, sel, w, mode)
            p_fu = build_v4_reader_prompt(txt, sel, w, mode)
            len_stats.append(len(p_st))
            len_concise.append(len(p_co))
            len_full.append(len(p_fu))
            prompts_by_arm["puretext_stats_only"].append((doc, row, sel, w, p_st))
            prompts_by_arm["puretext_concise_rule"].append((doc, row, sel, w, p_co))

    prompt_chars = {
        "puretext_stats_only": round(float(np.mean(len_stats)), 1),
        "puretext_concise_rule": round(float(np.mean(len_concise)), 1),
        "puretext_full_prose": round(float(np.mean(len_full)), 1),
    }
    print(f"[Q5] Identical zero-router card selection (n={len(all_ids)}) | Mean Prompt Chars: {prompt_chars}", flush=True)

    results_by_student: dict[str, Any] = {}
    for student in students:
        s_tag = student.replace("/", "_").replace(":", "_")
        sdir_orig = TRANSFER_DIR / "transfer" / s_tag
        sdir_new = OUT_DIR / s_tag
        sdir_new.mkdir(parents=True, exist_ok=True)

        # Verify card selection matches existing sealed v4_puretext_predictions.jsonl!
        orig_pt_rows = engine.read_jsonl(sdir_orig / "v4_puretext_predictions.jsonl")
        for r_orig, (_, r_cur, sel, _, _) in zip(orig_pt_rows, prompts_by_arm["puretext_stats_only"]):
            assert r_orig["case_id"] == r_cur["case_id"]
            assert r_orig["route_card_ids"] == [c["card_id"] for c in sel], "Zero-router card mismatch!"

        client, traffic = engine.make_workbuddy_client(sdir_new / f"q5_{s_tag}.sqlite", workers=args.workers, max_tokens=2048)
        client.model = student
        pool = RequestPool(client, traffic, args.workers, {"task": "v4_8_q5_zerorouter_ablation", "student": student}, sdir_new / "q5_req.jsonl")
        new_maps: dict[str, dict[str, dict]] = {}
        try:
            for arm_name in ("puretext_stats_only", "puretext_concise_rule"):
                pred_p = sdir_new / f"{arm_name}_predictions.jsonl"
                seal_p = sdir_new / f"{arm_name}_sealed.json"
                if pred_p.exists() and seal_p.exists() and read(seal_p)["sha256"] == engine.sha256_file(pred_p):
                    print(f"[Q5 {student}] Reusing sealed {arm_name}", flush=True)
                    new_maps[arm_name] = {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
                    continue
                jobs = []
                for doc, row, sel, w, prompt in prompts_by_arm[arm_name]:
                    fut = pool.submit(
                        f"q5_{s_tag}_{arm_name}",
                        [student, arm_name, doc, digest(row["case_id"]), digest(prompt)],
                        messages(_READER_SYSTEM_PROMPT, prompt),
                        lambda d: normalize_reader(d, norm),
                        (1024, 2048),
                    )
                    jobs.append((doc, row, sel, w, fut))
                rows_out = [
                    {
                        "case_id": row["case_id"],
                        "doctor_id": doc,
                        "student": student,
                        "arm": arm_name,
                        **fut.result(),
                        "route_card_ids": [c["card_id"] for c in sel],
                        "route_weights": w,
                    }
                    for doc, row, sel, w, fut in jobs
                ]
                rec = seal(pred_p, rows_out, all_ids)
                rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
                engine.atomic_write_json(seal_p, rec)
                print(f"[SEALED] {student} / {arm_name}: {len(rows_out)} cases (sha={rec['sha256'][:12]})", flush=True)
                new_maps[arm_name] = {r["case_id"]: r for r in rows_out}
        finally:
            usage_snap = pool.snapshot()
            pool.close()

        # Score all 5 arms on identical 300 Tier-1 cases!
        arm_maps = {
            "zero_shot": {r["case_id"]: r for r in engine.read_jsonl(sdir_orig / "zero_shot_predictions.jsonl")},
            "puretext_stats_only": new_maps["puretext_stats_only"],
            "puretext_concise_rule": new_maps["puretext_concise_rule"],
            "puretext_full_prose": {r["case_id"]: r for r in orig_pt_rows},
            "v4_full_router": {r["case_id"]: r for r in engine.read_jsonl(sdir_orig / "v4_full_predictions.jsonl")},
        }
        vals = []
        for doc in engine.DOCS:
            ctx = flow_ctx[doc]
            for r in ctx["va"]:
                cid = r["case_id"]
                vals.append({ak: score(arm_maps[ak][cid]["herbs"], r["herbs"], ctx["cores"]) for ak in arm_maps})

        means = {
            ak: {k: round(float(np.mean([v[ak][i] for v in vals]) * 100.0), 2) for i, k in enumerate(KEYS)}
            for ak in arm_maps
        }

        def _pair(a_k: str, b_k: str) -> dict[str, Any]:
            res = {}
            for i, k in enumerate(KEYS):
                a = np.array([v[a_k][i] for v in vals]) * 100.0
                b = np.array([v[b_k][i] for v in vals]) * 100.0
                res[k] = {
                    a_k: round(float(a.mean()), 2),
                    b_k: round(float(b.mean()), 2),
                    "delta_pp": round(float((a - b).mean()), 2),
                    "bootstrap": s2.paired_bootstrap(a, b, 5000, 42),
                }
            for x, ph in zip(res.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in res.values()])):
                x["bootstrap"]["p_holm"] = ph
            return res

        results_by_student[student] = {
            "n": len(vals),
            "means": means,
            "paired": {
                "stats_only_vs_zero_shot": _pair("puretext_stats_only", "zero_shot"),
                "concise_vs_stats_only": _pair("puretext_concise_rule", "puretext_stats_only"),
                "full_prose_vs_stats_only": _pair("puretext_full_prose", "puretext_stats_only"),
                "concise_vs_full_prose": _pair("puretext_concise_rule", "puretext_full_prose"),
                "full_router_vs_concise": _pair("v4_full_router", "puretext_concise_rule"),
            },
            "usage": usage_snap,
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n": len(all_ids),
        "prompt_chars_mean": prompt_chars,
        "students": results_by_student,
    }
    engine.atomic_write_json(OUT_DIR.parent / "q5_zerorouter_ablation.json", summary)

    lines = [
        "# Tier-2 Rebuttal Experiment Q5: Zero-Router Cross-Family Transfer Ablation (`Kimi-K3.2-Flash` & `GLM-5.4`)",
        "",
        f"> Exact same Tier-1 3-doctor split (`n=300`) and IDENTICAL zero-router card selection (`_route_pure_card_text`, herb-free observable card text TF-IDF). Mean prompt chars: `stats_only={prompt_chars['puretext_stats_only']}`, `concise_rule={prompt_chars['puretext_concise_rule']}`, `full_prose={prompt_chars['puretext_full_prose']}`. Elapsed: {summary['elapsed_sec']}s.",
        "",
    ]
    for stu in students:
        d = results_by_student[stu]
        lines += [
            f"## Student: `{stu}` (`n=300`)",
            "",
            "| Arm | Router | Reader Content | Prompt Chars | `NC-F1@15` (%) | `F1@15` (%) | `P@5` (%) |",
            "|---|---|---|---:|---:|---:|---:|",
            f"| `zero_shot` | None | None | — | {d['means']['zero_shot']['nc_f1@15']:.2f} | {d['means']['zero_shot']['f1@15']:.2f} | {d['means']['zero_shot']['p@5']:.2f} |",
            f"| **`puretext_stats_only`** | Zero-Router (Card-Text TF-IDF) | Herb frequencies ONLY (0 prose) | {prompt_chars['puretext_stats_only']:.0f} | **{d['means']['puretext_stats_only']['nc_f1@15']:.2f}** | **{d['means']['puretext_stats_only']['f1@15']:.2f}** | **{d['means']['puretext_stats_only']['p@5']:.2f}** |",
            f"| **`puretext_concise_rule`** | Zero-Router (Card-Text TF-IDF) | Concise rule cues + tiered stats | {prompt_chars['puretext_concise_rule']:.0f} | **{d['means']['puretext_concise_rule']['nc_f1@15']:.2f}** | **{d['means']['puretext_concise_rule']['f1@15']:.2f}** | **{d['means']['puretext_concise_rule']['p@5']:.2f}** |",
            f"| `puretext_full_prose` | Zero-Router (Card-Text TF-IDF) | Full Markdown card prose | {prompt_chars['puretext_full_prose']:.0f} | {d['means']['puretext_full_prose']['nc_f1@15']:.2f} | {d['means']['puretext_full_prose']['f1@15']:.2f} | {d['means']['puretext_full_prose']['p@5']:.2f} |",
            f"| `v4_full_router` (ref) | `CDM-SP + OSP + NNLS` | Full Markdown card prose | {prompt_chars['puretext_full_prose']:.0f} | {d['means']['v4_full_router']['nc_f1@15']:.2f} | {d['means']['v4_full_router']['f1@15']:.2f} | {d['means']['v4_full_router']['p@5']:.2f} |",
            "",
        ]
        for tag, title in (
            ("stats_only_vs_zero_shot", "Zero-Router Stats-Only − Zero-Shot"),
            ("concise_vs_stats_only", "Concise Rule − Stats-Only (Effect of Concise Prose)"),
            ("full_prose_vs_stats_only", "Full Prose − Stats-Only (Effect of Full Prose)"),
            ("concise_vs_full_prose", "Concise Rule − Full Prose (Effect of Removing Verbosity)"),
        ):
            p = d["paired"][tag]
            lines.append(
                f"- **{title}**: "
                f"`NC {p['nc_f1@15']['delta_pp']:+.2f}pp (p_holm={p['nc_f1@15']['bootstrap']['p_holm']:.4f})` | "
                f"`F1 {p['f1@15']['delta_pp']:+.2f}pp (p_holm={p['f1@15']['bootstrap']['p_holm']:.4f})` | "
                f"`P@5 {p['p@5']['delta_pp']:+.2f}pp (p_holm={p['p@5']['bootstrap']['p_holm']:.4f})`"
            )
        lines.append("")

    md = "\n".join(lines) + "\n"
    (OUT_DIR.parent / "q5_zerorouter_ablation.md").write_text(md, encoding="utf-8")
    print(f"\n[Q5 DONE] Report -> {OUT_DIR.parent / 'q5_zerorouter_ablation.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
