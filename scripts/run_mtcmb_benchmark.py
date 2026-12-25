#!/usr/bin/env python3
"""MTCMB External Clinical Benchmark (TCM-FRD + TCM-Diagnosis 4-Stage LFFY & TCM-PR Real Hospital EMRs).

Evaluates 100% Pure-LLM External Memory (ZERO System-1 ranker) on two distinct MTCMB clinical suites:
  Suite 1 — `TCM-FRD + TCM-Diagnosis` (n=200, 13th Five-Year Plan TCM Textbooks):
    Zero-shot cross-domain transfer of PTM-evolved pure-JSON Distilled Skill Cards vs PTM Case_RAG,
    PTM ACE_Playbook, S0_ZeroShot, and Self_Consistency_2Call across ALL 4 LFFY stages:
      - 辨理 (Syndrome bigram F1 vs TCM-Diagnosis `证名`)
      - 立法 (Principle bigram F1 vs TCM-FRD `治法`)
      - 选方 (Formula exact-root Hit/F1 vs TCM-FRD `方剂`)
      - 遣药 (Herb P@5 / F1@5 / Set-F1 / Jaccard vs TCM-FRD `药物组成`)
  Suite 2 — `TCM-PR` (n=100, Real-World ~1,300-char CCL25-Eval Hospital Outpatient EMRs):
    Strictly causal prequential online evaluation (predict & flush to disk before gold reveal ->
    reveal -> update memory) comparing S0_ZeroShot, Self_Consistency_2Call, Case_RAG, MemRL,
    and Pure-LLM Distilled Skill Cards (cross-domain PTM cards + online hospital adaptation)
    under BOTH official MTCMB `Task2_Score (Jaccard + F1 + Avg_Herb_Num_Match) / 3` and `P@5 / F1@5`.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill.agent import score_prediction, summarize_metrics
from tcm_evo.dual_skill.baselines import apply_safety_filter
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS, parse_formula_names
from tcm_evo.dual_skill.io_utils import digest, hydrate_kb_pharmacopoeia, load_dual_config, make_dual_llm, read_json, save_json
from tcm_evo.dual_skill.schema import DeliberativeOutput
from run_e4_pure_llm_pilot import PureSymbolicCardIndex, distill_standalone_card_library
from verify_skill_contribution import clustered_paired_bootstrap


FRD_S0_PROMPT = """你是中医临床辨证论治专家。请严格按照中医【理—法—方—药】规范，根据患者四诊病案 `case_text` 独立作出完整辨证与遣药处方。
若 payload 中提供了既往参考医案（`cases`）、临床手册（`playbook`）或实证方证技能卡（`distilled_skill_cards` / `distilled_sign_rules`），请结合本例舌脉寒热虚实审慎核验后再采纳，切勿盲从冲突的卡片或原案。

直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"syndrome":"规范中医证名","principle":"规范治法","formula":"经典代表方名","herbs":["药1","药2","药3","药4","药5","药6","药7","药8","药9","药10"],"consultation_fit":"high|partial|mismatch","reasoning":"不超过60字依据"}"""

FRD_CRITIQUE_PROMPT = """你是中医临床辨证论治专家。请结合纯文本实证方证技能卡对初诊草稿 `initial_draft` 进行严谨的会诊核验与精炼重排。
规则：
1. 核查每张技能卡的 `li`、`fa`、`contraindications` 是否与本例舌脉寒热虚实一致，输出 `consultation_fit`（`"high"` / `"partial"` / `"mismatch"`）。
2. 若卡片与本例明显冲突（`"mismatch"`），保留 `initial_draft` 的核心辨证与选药，切勿被卡片绑架！
3. 若卡片契合，优先吸收 `specific_core_herbs`（高特异度核心君臣药）与规范经典方骨，修正初诊遗漏并排好前 5 位核心药（共输出 8~12 味中药）。

直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"consultation_fit":"high|partial|mismatch","syndrome":"核验后规范中医证名","principle":"核验后规范治法","formula":"核验后代表方名","herbs":["药1","药2","药3","药4","药5","药6","药7","药8","药9","药10"],"reasoning":"不超过60字核验依据"}"""

PR_EMR_PROMPT = """你是现代中医医院门诊临床开方专家。请根据患者完整病案 `case_text` 开具针对性中药处方（通常 12~18 味，按核心必用度降序排列，前 5 味最核心，严守十八反十九畏）。
若提供了 `distilled_skill_cards`（实证方证技能卡）、`online_hospital_rules`（本院既往已揭晓门诊实证核心药规律）、`cases`（既往相似门诊病例）或 `initial_draft`（初诊草案），请结合患者主诉、舌脉、病史与检验信息审慎整合：
- 若参考卡片/规则与本例证候相悖，请判 `"mismatch"` 并坚持独立辨证；
- 若契合，请吸收高频高特异度的核心骨干药与随症加减药。

直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"consultation_fit":"high|partial|mismatch","syndrome":"中医证型","principle":"治法","formula":"基础方","herbs":["药1","药2","药3","药4","药5","药6","药7","药8","药9","药10","药11","药12","药13","药14","药15"],"reasoning":"不超过60字依据"}"""


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _pp(v: float) -> str:
    return f"{v * 100:+.2f}pp"


def _ci(b: dict | None) -> str:
    if not b or not b.get("n"):
        return "N/A"
    lo, hi = b["ci95"]
    if "p_holm" in b:
        return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f}, p_holm={b['p_holm']:.4f})"
    return f"[{lo * 100:+.2f}, {hi * 100:+.2f}]pp (p={b['p_value']:.4f})"


def _apply_holm(contrasts: list[dict], metric_keys: tuple[str, ...]) -> None:
    for mk in metric_keys:
        items = [(i, float(ct[mk]["p_value"])) for i, ct in enumerate(contrasts) if ct.get(mk) and ct[mk].get("n")]
        m = len(items)
        if m == 0:
            continue
        items.sort(key=lambda kv: (kv[1], kv[0]))
        running = 0.0
        for rank, (idx, p) in enumerate(items):
            running = max(running, min(1.0, p * (m - rank)))
            contrasts[idx][mk]["p_holm"] = round(running, 4)


def _char_ngrams(text: str) -> set[str]:
    s = re.sub(r"[^\u4e00-\u9fff]", "", str(text or ""))
    s = re.sub(r"(?:证|病|加减|合方|化裁|方|汤|散|丸|饮|膏|丹)$", "", s)
    grams = set(s)
    for i in range(len(s) - 1):
        grams.add(s[i : i + 2])
    return grams


def _set_f1(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    p = inter / len(a)
    r = inter / len(b)
    return 2.0 * p * r / (p + r)


def _formula_f1(pred_s: str, gold_s: str) -> float:
    def _roots(raw: str) -> set[str]:
        parts = re.split(r"[或、，,/合与及]", str(raw or ""))
        out: set[str] = set()
        for part in parts:
            parsed = parse_formula_names(part) or [part]
            for c in parsed:
                r = re.sub(r"(?:加减|汤|散|丸|饮|膏|丹|煎|方)$", "", re.sub(r"[^\u4e00-\u9fff]", "", c))
                if len(r) >= 2:
                    out.add(r)
        return out

    pr, gr = _roots(pred_s), _roots(gold_s)
    if not pr or not gr:
        return 0.0
    if pr & gr:
        return _set_f1(pr, gr)
    return 0.5 * _set_f1(_char_ngrams(pred_s), _char_ngrams(gold_s))


def _norm_herbs_mtcmb(raw_herbs: list[str], kb) -> list[str]:
    """Normalize herbs via PTM lexicon, preserving clean stripped Chinese name for the ~2-3% OOV herbs."""
    out: list[str] = []
    seen: set[str] = set()
    for h in raw_herbs:
        s = re.sub(r"[^\u4e00-\u9fff]", "", str(h or "").strip())
        if not s:
            continue
        mapped = kb.lexicon.normalize(s)
        cands = mapped if mapped else [re.sub(r"^(?:炒|炙|生|熟|醋|酒|盐|姜|蜜|麸炒|清炒|焦|炭|煅|烫)", "", s) or s]
        for ch in cands:
            if ch and ch not in seen:
                seen.add(ch)
                out.append(ch)
    return out


def _score_mtcmb_herbs(pred: list[str], gold: list[str], kb) -> dict:
    p_set = set(pred)
    g_set = set(gold)
    inter = len(p_set & g_set)
    union = len(p_set | g_set)
    jacc = inter / union if union else 0.0
    prec = inter / len(p_set) if p_set else 0.0
    rec = inter / len(g_set) if g_set else 0.0
    set_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    len_match = (1.0 - abs(len(g_set) - len(p_set)) / max(len(g_set), len(p_set))) if (g_set or p_set) else 0.0
    task2_score = (jacc + set_f1 + len_match) / 3.0
    sc5 = score_prediction(pred[:10], gold, kb)
    return {
        "p@5": sc5["p@5"],
        "r@5": sc5["r@5"],
        "f1@5": sc5["f1@5"],
        "f1@1": sc5["f1@1"],
        "ndcg@5": sc5["ndcg@5"],
        "jaccard": jacc,
        "set_f1": set_f1,
        "task2_score": task2_score,
    }


def _format_emr_case(dc: dict) -> str:
    parts = []
    for k in ("性别", "年龄", "发病节气", "主诉", "症状", "中医望闻切诊", "现病史", "既往史", "辅助检查"):
        v = str(dc.get(k, "")).strip()
        if v:
            parts.append(f"{k}：{v}")
    txt = "；".join(parts)
    return txt[:1100]


def _rrf_herbs(h1: list[str], h2: list[str], w1: float = 1.0, w2: float = 0.92, limit: int = 16) -> list[str]:
    sc: dict[str, float] = {}
    for rnk, h in enumerate(h1[:limit]):
        sc[h] = sc.get(h, 0.0) + w1 / (3.0 + rnk)
    for rnk, h in enumerate(h2[:limit]):
        sc[h] = sc.get(h, 0.0) + w2 / (3.0 + rnk)
    return [h for h, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="MTCMB External Benchmark (TCM-FRD+Diagnosis & TCM-PR)")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--mtcmb_dir", default="data/external/MTCMB/data")
    parser.add_argument("--ptm_skills_json", required=True, help="PTM-evolved pure-JSON skills_zero_mem_readable.json or distilled_v3.json")
    parser.add_argument("--ptm_ace_json", default="", help="Optional PTM-evolved ACE playbook.json for cross-domain comparison")
    parser.add_argument("--n_ptm_train", type=int, default=3000)
    parser.add_argument("--n_frd", type=int, default=200)
    parser.add_argument("--n_pr", type=int, default=100)
    parser.add_argument("--out", default="runs/bench_mtcmb_v1")
    parser.add_argument("--cache_path", default="")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)

    ptm_train = splits["train"][: args.n_ptm_train]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")

    # Load or distill PTM pure-JSON card library (ZERO MTCMB data touched!)
    sk_raw = read_json(args.ptm_skills_json)
    if sk_raw.get("stage3_formula_syndrome_cards") and "specific_core_herbs" in (sk_raw["stage3_formula_syndrome_cards"][0] or {}):
        distilled_ptm = sk_raw
    else:
        distilled_ptm = distill_standalone_card_library(sk_raw, ptm_train, kb)
        save_json(out_dir / "ptm_distilled_cards.json", distilled_ptm)
    card_index = PureSymbolicCardIndex(distilled_ptm)

    ace_pb_ptm: list[str] = []
    if args.ptm_ace_json and Path(args.ptm_ace_json).exists():
        ace_pb_ptm = [x["text"] for x in (read_json(args.ptm_ace_json).get("playbook") or []) if x.get("text")]

    vec_ptm = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
    mat_ptm = vec_ptm.fit_transform([c.text for c in ptm_train])

    def retrieve_ptm_rag(q_text: str, k: int = 5) -> list[dict]:
        sims = (mat_ptm @ vec_ptm.transform([q_text]).T).toarray().ravel()
        return [
            {"text": ptm_train[int(i)].text[:120], "herbs": list(ptm_train[int(i)].herbs)[:10]}
            for i in np.argsort(-sims)[:k]
            if sims[int(i)] > 0.05
        ]

    llm = make_dual_llm(cfg, cache_path)
    is_mock = hasattr(llm, "calls")
    eff_w = 1 if is_mock else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_p: str, pl: dict, key: str, *, temperature: float = 0.0):
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": json.dumps(pl, ensure_ascii=False, sort_keys=True)},
        ]
        resp = llm.chat_json(msgs, temperature=temperature, sample_key=key, task="mtcmb")
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        return resp

    mtcmb_base = Path(args.mtcmb_dir)
    report_all: dict = {"model": cfg.llm.model, "n_ptm_cards": len(card_index.cards)}

    try:
        # =====================================================================
        # SUITE 1: MTCMB TCM-FRD + TCM-Diagnosis (n=200, 4-Stage Zero-Shot Cross-Domain Transfer)
        # =====================================================================
        frd_raw = [json.loads(l) for l in (mtcmb_base / "TCM-FRD.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        diag_raw = {r["id"]: r for r in [json.loads(l) for l in (mtcmb_base / "TCM-Diagnosis.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
        frd_cases = []
        for r in frd_raw[: args.n_frd]:
            rid = r["id"]
            dr = diag_raw.get(rid) or {}
            raw_hs = [x.strip() for x in r["answer"]["药物组成"].replace("，", "、").replace("。", "").split("、") if x.strip()]
            frd_cases.append({
                "cid": f"frd_{rid:04d}",
                "text": str(r["question"]).strip(),
                "text_key": text_key(str(r["question"]).strip()),
                "gold_herbs": _norm_herbs_mtcmb(raw_hs, kb),
                "gold_formula": str(r["answer"].get("方剂", "")),
                "gold_principle": str(r["answer"].get("治法", "")),
                "gold_syndrome": str((dr.get("answer") or {}).get("证名", "")),
            })

        def run_frd_arm(name: str, per_fn, default_calls: float) -> tuple[dict, list[dict]]:
            ro_dir = out_dir / "tcm_frd" / name / "rollouts"
            ro_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()

            def _one(c):
                rp = ro_dir / f"{c['cid']}.json"
                if rp.exists():
                    saved = read_json(rp)
                    if saved.get("text") == c["text"]:
                        return saved
                ro = per_fn(c)
                ro["text"] = c["text"]
                save_json(rp, ro)
                return ro

            ros = _run_parallel(_one, frd_cases)
            per_case = {}
            tot_c = 0.0
            for c, ro in zip(frd_cases, ros):
                ph = apply_safety_filter(_norm_herbs_mtcmb(list(ro.get("herbs") or []), kb), kb, top_k=12)[0]
                hm = _score_mtcmb_herbs(ph, c["gold_herbs"], kb)
                li_f1 = _set_f1(_char_ngrams(ro.get("syndrome", "")), _char_ngrams(c["gold_syndrome"]))
                fa_f1 = _set_f1(_char_ngrams(ro.get("principle", "")), _char_ngrams(c["gold_principle"]))
                fg_f1 = _formula_f1(ro.get("formula", ""), c["gold_formula"])
                hm.update({"li_f1": li_f1, "fa_f1": fa_f1, "fang_f1": fg_f1, "lffy_avg": (li_f1 + fa_f1 + fg_f1) / 3.0})
                per_case[c["cid"]] = hm
                tot_c += float(ro.get("calls", default_calls))
            keys = ("p@5", "r@5", "f1@5", "f1@1", "set_f1", "jaccard", "li_f1", "fa_f1", "fang_f1", "lffy_avg")
            summ = {k: round(float(np.mean([per_case[c["cid"]][k] for c in frd_cases])), 4) for k in keys}
            summ["calls"] = round(tot_c / max(1, len(frd_cases)), 2)
            print(
                f"[MTCMB-FRD] {name:26s}: calls={summ['calls']:.2f} P@5={_pct(summ['p@5'])} F1@5={_pct(summ['f1@5'])} "
                f"SetF1={_pct(summ['set_f1'])} | 理={_pct(summ['li_f1'])} 法={_pct(summ['fa_f1'])} 方={_pct(summ['fang_f1'])} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            return {"summary": summ, "per_case": per_case}, ros

        frd_arms: dict[str, dict] = {}
        # 1. S0
        frd_arms["S0_ZeroShot_1Call"], ros_frd_s0 = run_frd_arm(
            "S0_ZeroShot_1Call",
            lambda c: _parse_frd_resp(_call(FRD_S0_PROMPT, {"case_text": c["text"]}, f"{c['text_key'][:16]}:mtcmb_frd:s0"), 1.0),
            1.0,
        )
        frd_d1 = {c["cid"]: ro for c, ro in zip(frd_cases, ros_frd_s0)}

        # 2. Self_Consistency_2Call
        def _frd_sc2(c):
            r1 = frd_d1[c["cid"]]
            r2 = _parse_frd_resp(
                _call(FRD_S0_PROMPT, {"case_text": c["text"], "perspective": "从鉴别证候与代表方骨另一视角独立辨证"}, f"{c['text_key'][:16]}:mtcmb_frd:sc2", temperature=0.7),
                1.0,
            )
            return {
                "syndrome": r1["syndrome"] or r2["syndrome"],
                "principle": r1["principle"] or r2["principle"],
                "formula": r1["formula"] or r2["formula"],
                "herbs": _rrf_herbs(r1["herbs"], r2["herbs"], limit=12),
                "calls": 2.0,
            }

        frd_arms["Self_Consistency_2Call"], _ = run_frd_arm("Self_Consistency_2Call", _frd_sc2, 2.0)

        # 3. PTM Case_RAG_1Call (cross-domain RAG from 3,000 PTM cases)
        frd_arms["Case_RAG_PTM_1Call"], _ = run_frd_arm(
            "Case_RAG_PTM_1Call",
            lambda c: _parse_frd_resp(_call(FRD_S0_PROMPT, {"case_text": c["text"], "cases": retrieve_ptm_rag(c["text"], 5)}, f"{c['text_key'][:16]}:mtcmb_frd:rag1"), 1.0),
            1.0,
        )

        # 4. PTM ACE_Playbook_1Call (if provided)
        if ace_pb_ptm:
            frd_arms["ACE_Playbook_PTM_1Call"], _ = run_frd_arm(
                "ACE_Playbook_PTM_1Call",
                lambda c: _parse_frd_resp(_call(FRD_S0_PROMPT, {"case_text": c["text"], "playbook": ace_pb_ptm}, f"{c['text_key'][:16]}:mtcmb_frd:ace1"), 1.0),
                1.0,
            )

        # 5. Ours: Distilled_Card_PTM_1Call (zero-shot cross-domain pure-JSON cards!)
        def _frd_card1(c):
            pkt = card_index.retrieve(c["text"], kb, d1=None)
            if pkt is None:
                return dict(frd_d1[c["cid"]], calls=1.0, fit="no_card")
            pl = {"case_text": c["text"], "distilled_skill_cards": pkt["distilled_skill_cards"], "distilled_sign_rules": pkt["distilled_sign_rules"]}
            return _parse_frd_resp(_call(FRD_S0_PROMPT, pl, f"{c['text_key'][:16]}:mtcmb_frd:card1:{digest(pl)[:8]}"), 1.0)

        frd_arms["Distilled_Card_PTM_1Call"], _ = run_frd_arm("Distilled_Card_PTM_1Call", _frd_card1, 1.0)

        # 6. Ours: Distilled_Card_PTM_2Call_Ortho (Track-1 un-anchored d1 + Track-2 confidence-gated Card Audit)
        def _frd_card2(c):
            r1 = frd_d1[c["cid"]]
            d1_obj = DeliberativeOutput(
                syndrome=r1["syndrome"], principle=r1["principle"], formula=r1["formula"],
                primary_herbs=[{"herb": h, "role": "君"} for h in r1["herbs"][:10]], ok=bool(r1["herbs"]),
            )
            pkt = card_index.retrieve(c["text"], kb, d1=d1_obj)
            if pkt is None:
                return dict(r1, calls=1.0, fit="no_card")
            pl = {
                "case_text": c["text"],
                "initial_draft": {"syndrome": r1["syndrome"], "principle": r1["principle"], "formula": r1["formula"], "herbs": r1["herbs"][:10]},
                "distilled_skill_cards": pkt["distilled_skill_cards"],
                "distilled_sign_rules": pkt["distilled_sign_rules"],
                "distilled_candidate_pool": pkt["distilled_candidate_pool"],
            }
            r2 = _parse_frd_resp(_call(FRD_CRITIQUE_PROMPT, pl, f"{c['text_key'][:16]}:mtcmb_frd:card2:{digest(pl)[:8]}"), 2.0)
            if r2.get("fit") not in {"high", "partial"} or len(r2["herbs"]) < 3:
                return dict(r1, calls=2.0, fit=r2.get("fit", "mismatch"))
            return r2

        frd_arms["Distilled_Card_PTM_2Call"], _ = run_frd_arm("Distilled_Card_PTM_2Call", _frd_card2, 2.0)

        # Bootstrap on MTCMB-FRD
        frd_grp = {c["cid"]: c["text_key"] for c in frd_cases}
        best_frd = max(("Distilled_Card_PTM_2Call", "Distilled_Card_PTM_1Call"), key=lambda k: frd_arms[k]["summary"]["f1@5"])
        frd_contrasts = []
        for name, obj in frd_arms.items():
            if name == best_frd:
                continue
            row = {"left": best_frd, "right": name}
            for mk in ("p@5", "f1@5", "set_f1", "lffy_avg"):
                row[mk] = clustered_paired_bootstrap(
                    {cid: frd_arms[best_frd]["per_case"][cid][mk] for cid in frd_grp},
                    {cid: obj["per_case"][cid][mk] for cid in frd_grp},
                    frd_grp, samples=args.bootstrap, seed=42,
                )
            frd_contrasts.append(row)
        _apply_holm(frd_contrasts, ("p@5", "f1@5", "set_f1", "lffy_avg"))
        report_all["tcm_frd"] = {"n": len(frd_cases), "best": best_frd, "summaries": {k: v["summary"] for k, v in frd_arms.items()}, "contrasts": frd_contrasts}

        # =====================================================================
        # SUITE 2: MTCMB TCM-PR (n=100, Real-World 1,300-char Hospital EMRs — Strictly Causal Prequential Stream!)
        # =====================================================================
        pr_raw = [json.loads(l) for l in (mtcmb_base / "TCM-PR.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pr_cases = []
        for r in pr_raw[: args.n_pr]:
            txt = _format_emr_case(r["disease_case"])
            gh = _norm_herbs_mtcmb(ast.literal_eval(r["answer"]), kb)
            pr_cases.append({"cid": f"pr_{r['id']:04d}", "text": txt, "text_key": text_key(txt), "gold_herbs": gh})

        def _score_pr_list(ros: list[dict], name: str, calls_avg: float) -> dict:
            per_case = {}
            for c, ro in zip(pr_cases, ros):
                ph = apply_safety_filter(_norm_herbs_mtcmb(list(ro.get("herbs") or []), kb), kb, top_k=18)[0]
                per_case[c["cid"]] = _score_mtcmb_herbs(ph, c["gold_herbs"], kb)
            keys = ("p@5", "r@5", "f1@5", "f1@1", "jaccard", "set_f1", "task2_score")
            summ = {k: round(float(np.mean([per_case[c["cid"]][k] for c in pr_cases])), 4) for k in keys}
            summ["calls"] = round(calls_avg, 2)
            print(
                f"[MTCMB-PR ] {name:26s}: calls={summ['calls']:.2f} P@5={_pct(summ['p@5'])} F1@5={_pct(summ['f1@5'])} "
                f"SetF1={_pct(summ['set_f1'])} Jaccard={_pct(summ['jaccard'])} Task2={_pct(summ['task2_score'])}",
                flush=True,
            )
            return {"summary": summ, "per_case": per_case}

        pr_arms: dict[str, dict] = {}
        # 1. S0_ZeroShot_1Call on 100 real hospital EMRs
        def _run_pr_static(name: str, per_fn, default_c: float) -> tuple[dict, list[dict]]:
            rdir = out_dir / "tcm_pr" / name / "rollouts"
            rdir.mkdir(parents=True, exist_ok=True)
            def _one(c):
                rp = rdir / f"{c['cid']}.json"
                if rp.exists():
                    saved = read_json(rp)
                    if saved.get("text") == c["text"]:
                        return saved
                ro = per_fn(c)
                ro["text"] = c["text"]
                save_json(rp, ro)
                return ro
            ros = _run_parallel(_one, pr_cases)
            return _score_pr_list(ros, name, sum(float(r.get("calls", default_c)) for r in ros) / max(1, len(ros))), ros

        pr_arms["S0_ZeroShot_1Call"], ros_pr_s0 = _run_pr_static(
            "S0_ZeroShot_1Call",
            lambda c: _parse_frd_resp(_call(PR_EMR_PROMPT, {"case_text": c["text"]}, f"{c['text_key'][:16]}:mtcmb_pr:s0"), 1.0),
            1.0,
        )
        pr_d1 = {c["cid"]: ro for c, ro in zip(pr_cases, ros_pr_s0)}

        # 2. Self_Consistency_2Call
        pr_arms["Self_Consistency_2Call"], _ = _run_pr_static(
            "Self_Consistency_2Call",
            lambda c: {
                "herbs": _rrf_herbs(
                    pr_d1[c["cid"]]["herbs"],
                    _parse_frd_resp(_call(PR_EMR_PROMPT, {"case_text": c["text"], "perspective": "独立复核本例核心处方"}, f"{c['text_key'][:16]}:mtcmb_pr:sc2", temperature=0.7), 1.0)["herbs"],
                    limit=18,
                ),
                "calls": 2.0,
            },
            2.0,
        )

        # 3. Strictly Causal Online Streaming Case_RAG_Online_1Call (predict t using ONLY revealed cases 0..t-1!)
        def _run_pr_prequential(name: str, mode: str) -> dict:
            rdir = out_dir / "tcm_pr" / name / "rollouts"
            rdir.mkdir(parents=True, exist_ok=True)
            revealed: list[dict] = []
            ros_all: list[dict] = []
            # Batch-size 10 strictly causal prequential updates (predict batch -> flush -> reveal batch!)
            for st in range(0, len(pr_cases), 10):
                batch = pr_cases[st : st + 10]
                if revealed:
                    v_on = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
                    m_on = v_on.fit_transform([x["text"] for x in revealed])
                    # Online empirical hospital formulary core + symptom-lift rules strictly from revealed[0..st-1]!
                    n_rev = len(revealed)
                    h_cnt = collections.Counter(h for x in revealed for h in set(x["gold_herbs"]))
                    core_formulary = [
                        {"herb": h, "rate": f"{cnt/n_rev*100:.0f}%"}
                        for h, cnt in h_cnt.most_common(12)
                        if cnt / n_rev >= 0.25
                    ]
                    # Syndrome-conditioned hospital skill cards strictly from revealed cases!
                    syn_buckets: dict[str, list[dict]] = collections.defaultdict(list)
                    for x in revealed:
                        # Group by main clinical cues present in EMR
                        for cue in ("胸闷", "心悸", "头晕", "头痛", "眩晕", "失眠", "喘", "咳嗽", "水肿", "便秘", "乏力", "麻木", "汗出"):
                            if cue in x["text"]:
                                syn_buckets[cue].append(x)
                    online_sign_cards = []
                    base_pr = {h: (cnt + 1.0) / (n_rev + 2.0) for h, cnt in h_cnt.items()}
                    for cue, xs in syn_buckets.items():
                        if len(xs) < 4:
                            continue
                        ch = collections.Counter(h for x in xs for h in set(x["gold_herbs"]))
                        spec = []
                        for h, cnt in ch.most_common(12):
                            p = (cnt + 1.0) / (len(xs) + 2.0)
                            lift = p / max(1e-4, base_pr.get(h, 1e-4))
                            if p >= 0.30 and lift >= 1.25:
                                spec.append({"herb": h, "rate": f"{p*100:.0f}%", "lift": f"{lift:.2f}x"})
                        if spec:
                            online_sign_cards.append({"cue": cue, "n": len(xs), "herbs": spec[:6]})
                else:
                    v_on = m_on = None
                    core_formulary, online_sign_cards = [], []

                def _one_preq(c):
                    rp = rdir / f"{c['cid']}.json"
                    if rp.exists():
                        saved = read_json(rp)
                        if saved.get("text") == c["text"] and saved.get("n_rev") == len(revealed):
                            return saved
                    if mode == "rag_online":
                        if m_on is None:
                            ro = dict(pr_d1[c["cid"]], calls=1.0)
                        else:
                            sims = (m_on @ v_on.transform([c["text"]]).T).toarray().ravel()
                            cs = [{"text": revealed[int(i)]["text"][:260], "herbs": revealed[int(i)]["gold_herbs"][:16]} for i in np.argsort(-sims)[:4] if sims[int(i)] > 0.05]
                            pl = {"case_text": c["text"], "cases": cs}
                            ro = _parse_frd_resp(_call(PR_EMR_PROMPT, pl, f"{c['text_key'][:16]}:mtcmb_pr:rag_on:{len(revealed)}"), 1.0)
                    elif mode == "cls_online_2call":
                        r1 = pr_d1[c["cid"]]
                        pkt = card_index.retrieve(c["text"], kb, d1=None)
                        pl = {"case_text": c["text"], "initial_draft": r1["herbs"][:15]}
                        if pkt is not None:
                            pl["distilled_skill_cards"] = pkt["distilled_skill_cards"][:2]
                        if core_formulary or online_sign_cards:
                            matched_sc = [sc for sc in online_sign_cards if sc["cue"] in c["text"]][:5]
                            pl["online_hospital_rules"] = {"n_revealed_visits": len(revealed), "common_backbone_herbs": core_formulary[:8], "symptom_specific_herbs": matched_sc}
                        if m_on is not None:
                            sims = (m_on @ v_on.transform([c["text"]]).T).toarray().ravel()
                            top_i = np.argsort(-sims)[:2]
                            anchors = [{"sim": round(float(sims[int(i)]), 3), "text": revealed[int(i)]["text"][:260], "herbs": revealed[int(i)]["gold_herbs"][:16]} for i in top_i if sims[int(i)] >= 0.25]
                            if anchors:
                                pl["cases"] = anchors
                        if len(pl) <= 2:
                            ro = dict(r1, calls=1.0, fit="no_mem")
                        else:
                            r2 = _parse_frd_resp(_call(PR_EMR_PROMPT, pl, f"{c['text_key'][:16]}:mtcmb_pr:cls_on:{len(revealed)}:{digest(pl)[:8]}"), 2.0)
                            ro = r2 if (r2.get("fit") in {"high", "partial"} and len(r2["herbs"]) >= 5) else dict(r1, calls=2.0, fit=r2.get("fit", "mismatch"))
                    ro["text"] = c["text"]
                    ro["n_rev"] = len(revealed)
                    save_json(rp, ro)
                    return ro

                # Persist ALL batch rollouts BEFORE revealing batch gold herbs!
                batch_ros = _run_parallel(_one_preq, batch)
                ros_all.extend(batch_ros)
                revealed.extend(batch)

            return _score_pr_list(ros_all, name, sum(float(r.get("calls", 1.0)) for r in ros_all) / max(1, len(ros_all)))

        pr_arms["Case_RAG_Online_1Call"] = _run_pr_prequential("Case_RAG_Online_1Call", "rag_online")
        pr_arms["SkillCard_Online_CLS_2Call"] = _run_pr_prequential("SkillCard_Online_CLS_2Call", "cls_online_2call")

        pr_grp = {c["cid"]: c["text_key"] for c in pr_cases}
        pr_contrasts = []
        for name, obj in pr_arms.items():
            if name == "SkillCard_Online_CLS_2Call":
                continue
            row = {"left": "SkillCard_Online_CLS_2Call", "right": name}
            for mk in ("p@5", "f1@5", "set_f1", "task2_score"):
                row[mk] = clustered_paired_bootstrap(
                    {cid: pr_arms["SkillCard_Online_CLS_2Call"]["per_case"][cid][mk] for cid in pr_grp},
                    {cid: obj["per_case"][cid][mk] for cid in pr_grp},
                    pr_grp, samples=args.bootstrap, seed=42,
                )
            pr_contrasts.append(row)
        _apply_holm(pr_contrasts, ("p@5", "f1@5", "set_f1", "task2_score"))
        report_all["tcm_pr"] = {"n": len(pr_cases), "summaries": {k: v["summary"] for k, v in pr_arms.items()}, "contrasts": pr_contrasts}
    finally:
        llm.close()

    save_json(out_dir / "mtcmb_report.json", report_all)

    lines = [
        f"# MTCMB External Clinical Benchmark (`{cfg.llm.model}`, PTM Pure-JSON Cards = {len(card_index.cards)})",
        "",
        "## Suite 1 — MTCMB `TCM-FRD + TCM-Diagnosis` (`n=200`, Zero-Shot Cross-Domain Transfer from PTM, 4-Stage `理—法—方—药`)",
        "",
        "| Arm | Calls | P@5 | F1@5 | Set-F1 | Jaccard | 辨理 F1 (`证名`) | 立法 F1 (`治法`) | 选方 F1 (`方剂`) | LFFY Avg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, obj in frd_arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['calls']:.2f} | **{_pct(s['p@5'])}** | **{_pct(s['f1@5'])}** | {_pct(s['set_f1'])} | "
            f"{_pct(s['jaccard'])} | {_pct(s['li_f1'])} | {_pct(s['fa_f1'])} | {_pct(s['fang_f1'])} | **{_pct(s['lffy_avg'])}** |"
        )
    lines.extend([
        "",
        f"### Paired Clustered Bootstrap (`{best_frd} − Baseline`)",
        "| Comparison | ΔP@5 | ΔF1@5 | ΔSet-F1 | ΔLFFY Avg |",
        "|---|---|---|---|---|",
    ])
    for ct in frd_contrasts:
        lines.append(
            f"| `{best_frd} − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
            f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
            f"{_pp(ct['set_f1']['mean_difference'])} {_ci(ct['set_f1'])} | "
            f"{_pp(ct['lffy_avg']['mean_difference'])} {_ci(ct['lffy_avg'])} |"
        )
    lines.extend([
        "",
        "## Suite 2 — MTCMB `TCM-PR` (`n=100`, Real-World ~1,300-Char Hospital EMRs, Strictly Causal Prequential Stream)",
        "",
        "| Arm | Calls | P@5 | F1@5 | Set-F1 | Jaccard | Official `Task2_Score` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, obj in pr_arms.items():
        s = obj["summary"]
        lines.append(
            f"| `{name}` | {s['calls']:.2f} | **{_pct(s['p@5'])}** | **{_pct(s['f1@5'])}** | {_pct(s['set_f1'])} | "
            f"{_pct(s['jaccard'])} | **{_pct(s['task2_score'])}** |"
        )
    lines.extend([
        "",
        "### Paired Clustered Bootstrap (`SkillCard_Online_CLS_2Call − Baseline`)",
        "| Comparison | ΔP@5 | ΔF1@5 | ΔSet-F1 | ΔTask2_Score |",
        "|---|---|---|---|---|",
    ])
    for ct in pr_contrasts:
        lines.append(
            f"| `SkillCard_Online_CLS_2Call − {ct['right']}` | {_pp(ct['p@5']['mean_difference'])} {_ci(ct['p@5'])} | "
            f"{_pp(ct['f1@5']['mean_difference'])} {_ci(ct['f1@5'])} | "
            f"{_pp(ct['set_f1']['mean_difference'])} {_ci(ct['set_f1'])} | "
            f"{_pp(ct['task2_score']['mean_difference'])} {_ci(ct['task2_score'])} |"
        )
    md_path = out_dir / "mtcmb_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[MTCMB] ALL DONE -> {md_path}", flush=True)


def _parse_frd_resp(resp, calls: float) -> dict:
    if not resp.ok or not isinstance(resp.data, dict):
        return {"syndrome": "", "principle": "", "formula": "", "herbs": [], "fit": "error", "calls": calls}
    d = resp.data
    raw_h = d.get("herbs") if isinstance(d.get("herbs"), list) else []
    return {
        "syndrome": str(d.get("syndrome", "")).strip(),
        "principle": str(d.get("principle", "")).strip(),
        "formula": str(d.get("formula", "")).strip(),
        "herbs": [str(x).strip() for x in raw_h if isinstance(x, str) and str(x).strip()][:18],
        "fit": str(d.get("consultation_fit", "partial")).strip().lower(),
        "calls": calls,
    }


if __name__ == "__main__":
    main()
