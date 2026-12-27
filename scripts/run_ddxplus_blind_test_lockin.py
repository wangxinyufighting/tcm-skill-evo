#!/usr/bin/env python3
"""Route B3 — DDXPlus Official Untouched Blind `test` Final Lock-In (Pre-Registered 32.2 KB Zero-Float Symbolic Cards).

Strictly ONE-SHOT blind test evaluation on `test_head.csv` (`n_eval=200`, patient-isolated from `train_head.csv`),
running ONLY the single pre-registered method locked on `validate_head.csv` (`SymbolicCard_RoleSep_Top15_1Call`,
32.2 KB JSON = 152.5x true byte compression, ZERO float weights, ZERO build-time LLM calls, ZERO raw patient records)
plus transparent comparators across BOTH:
  - Suite A: Standard structured DDXPlus test cases (`test_head.csv`)
  - Suite B: Label-blind Free-Text Paraphrased ED Triage Notes on the EXACT SAME 200 blind test patients
with full Disk Bytes / Build Calls / Prompt KB / Holm-Bonferroni clustered bootstrap (ZERO `best_ours = max(...)`).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import _bootstrap  # noqa: F401
import run_ddxplus_csse_routeA as RA
import run_ddxplus_symbolic_litmus as L
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


def main() -> None:
    parser = argparse.ArgumentParser(description="Route B3: DDXPlus Untouched Blind Test Final Lock-In")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--data_dir", default="data/external/DDXPlus")
    parser.add_argument("--n_train", type=int, default=4000)
    parser.add_argument("--n_eval", type=int, default=200)
    parser.add_argument("--para_path", default="", help="Optional shared test_paraphrased_notes.json for exact cross-backbone input parity")
    parser.add_argument("--out", default="runs/ddxplus_blind_test200_lockin_kimi")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "llm_cache.sqlite"

    evs_dict = read_json(data_dir / "release_evidences.json")
    train_cases = L.load_ddxplus_split(data_dir / "train_head.csv", evs_dict, max_n=args.n_train)
    train_keys = {r["text_key"] for r in train_cases}
    # Strictly official blind test split (test_head.csv), patient-isolated from train!
    eval_cases = [r for r in L.load_ddxplus_split(data_dir / "test_head.csv", evs_dict) if r["text_key"] not in train_keys][: args.n_eval]
    all_diseases = sorted({r["pathology"] for r in train_cases})
    d_set = set(all_diseases)
    group_by_cid = {r["cid"]: r["text_key"] for r in eval_cases}

    raw_train_bytes = len(
        json.dumps([{"findings": r["ev_texts"], "primary": r["pathology"], "ddx": r["ddx"]} for r in train_cases]).encode("utf-8")
    )

    # Compile Pre-Registered Role-Separated Zero-Float Pure-Symbolic Cards (0 build LLM calls!)
    stats = RA.TrainStats(train_cases, all_diseases)
    cards = stats.build_stage1_cards()
    # Remove empty contrastive_rules key for minimal clean schema
    cards_clean = [{k: v for k, v in c.items() if k != "contrastive_rules"} for c in cards]
    L.assert_zero_floats(cards_clean)
    save_json(out_dir / "ddx_rolesep_pure_symbolic_cards.json", cards_clean)
    cards_bytes = len(json.dumps(cards_clean, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    cards_nocoddx_bytes = len(
        json.dumps([{k: v for k, v in c.items() if k != "co_differentials"} for c in cards_clean], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    ret = RA.CSSERetriever(cards)

    print(
        f"[DDX-BLIND-TEST] test_head n={len(eval_cases)} ({len(set(group_by_cid.values()))} groups) | "
        f"raw_train={raw_train_bytes/1024/1024:.2f}MB | pure_symbolic_cards={cards_bytes/1024:.1f}KB "
        f"(TRUE byte compression = {raw_train_bytes/cards_bytes:.1f}x, 0 build calls, ZERO floats!)",
        flush=True,
    )

    oracle_nb = L.OracleBernoulliNB(train_cases, all_diseases, damping=0.50)
    oracle_lr = L.OracleLogRegTFIDF(train_cases, all_diseases)
    rag_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    rag_mat = rag_vec.fit_transform([" ; ".join(r["ev_texts"]) for r in train_cases])

    def retrieve_rag(query_text: str, k: int = 5) -> list[dict]:
        sims = (rag_mat @ rag_vec.transform([query_text]).T).toarray().ravel()
        return [
            {
                "sim": round(float(sims[int(i)]), 3),
                "findings": train_cases[int(i)]["ev_texts"][:12],
                "primary": train_cases[int(i)]["pathology"],
                "differential": train_cases[int(i)]["ddx"],
            }
            for i in np.argsort(-sims)[:k]
            if sims[int(i)] > 0.05
        ]

    ont_json = json.dumps(all_diseases)

    PARAPHRASE_SYS = """You are an emergency triage nurse rewriting a structured symptom checklist into a realistic, natural-language Emergency Department clinical triage note (3-6 sentences).
CRITICAL RULES:
1. Preserve EVERY positive symptom, pain location/character/intensity/radiation, demographic (age, sex), relevant antecedent/risk factor, and explicit negative finding mentioned in `structured_findings`.
2. DO NOT copy the questionnaire phrasing verbatim (avoid "Do you have...", "Have you noticed...", "Characterize your pain:", "Do you feel pain somewhere:"). Instead write natural clinical prose using standard medical terminology and everyday synonyms.
3. Do NOT invent diagnoses or findings not present in the checklist.
Output ONLY valid JSON (no markdown fences):
{"clinical_note": "3-6 sentence natural-language ED triage note"}"""

    S0_SYS = (
        f"You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from the patient presentation.\n"
        f"Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.\n"
        f"If `similar_prior_patients` or `playbook` are provided, evaluate them critically against the patient's presentation.\n"
        f"Return `primary_diagnosis` (single most likely) and `differential_diagnosis` (ALL clinically plausible pathologies, ranked most likely first, typically 3-10).\n"
        f'Output ONLY valid JSON (no markdown fences):\n{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}'
    )

    ROLESEP_SYS = f"""You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from the patient presentation and retrieved `diagnostic_skill_cards`.
Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.
CRITICAL PROTOCOL: These pure-symbolic `diagnostic_skill_cards` are empirically verified from THIS clinic's diagnostic coding protocol (which may include local symptom/rash/pain/history coding conventions that differ from generic textbook heuristics).
Each card contains ONLY human-auditable symbolic fields (zero probabilities):
- `primary_anchors`: defining positive findings when this disease is the PRIMARY diagnosis;
- `primary_prerequisites`: findings usually present when this is PRIMARY (if absent, demote from Primary to secondary DDX or exclude);
- `primary_exclusions`: findings that argue strongly AGAINST this being Primary;
- `co_differentials`: syndrome-cluster diagnoses that commonly belong alongside this primary diagnosis on a comprehensive safety-first differential.
Procedure:
1. Identify the best-matching `primary_diagnosis` by strictly matching the patient's findings (including clinical synonyms/paraphrases) against `primary_anchors`, `primary_prerequisites`, and `primary_exclusions`.
2. Build a **comprehensive** `differential_diagnosis` (typically 5-12 plausible diseases, ranked most likely first) starting with `primary_diagnosis`, adding clinically compatible diseases from its `co_differentials` and other strongly matching cards while excluding diseases clearly ruled out by `primary_exclusions`.
Output ONLY valid JSON (no markdown fences):
{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}"""

    ROLESEP_NOCODDX_SYS = ROLESEP_SYS.replace(
        "- `co_differentials`: syndrome-cluster diagnoses that commonly belong alongside this primary diagnosis on a comprehensive safety-first differential.\n",
        "",
    ).replace("from its `co_differentials` and ", "from ")

    ACE_EXP_SYS = (
        "You are the Curator of an ACE clinical Playbook (up to 49 concise disease-level rules, each <=220 chars) "
        "for 49-disease differential diagnosis.\nGiven `playbook` and recent revealed cases, emit incremental `ops` "
        '(`add`, `edit`, `delete`).\nOutput ONLY valid JSON: {"ops": [{"op": "add|edit|delete", "id": "existing_id_or_empty", "text": "concise rule"}]}'
    )

    llm = make_dual_llm(cfg, cache_path)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_p: str, payload: dict, key: str, *, task: str = "ddx_blind"):
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))},
        ]
        p_chars = len(msgs[0]["content"]) + len(msgs[1]["content"])
        resp = llm.chat_json(msgs, temperature=0.0, sample_key=key, task=task)
        if getattr(resp, "request_failed", False):
            raise RuntimeError(f"Transport/API failure on {key}: {resp.error}")
        in_tok = int(getattr(resp, "input_tokens", 0) or (p_chars // 4))
        out_tok = int(getattr(resp, "output_tokens", 0) or (len(str(getattr(resp, "raw_text", "") or "")) // 4))
        return resp, in_tok, out_tok, p_chars

    def _parse(resp) -> tuple[str, list[str]]:
        if not resp.ok or not isinstance(resp.data, dict):
            return "", []
        p = str(resp.data.get("primary_diagnosis", "")).strip()
        ddx = [str(x).strip() for x in (resp.data.get("differential_diagnosis") or []) if str(x).strip() in d_set]
        if p in d_set and p not in ddx:
            ddx = [p] + ddx
        elif (not p or p not in d_set) and ddx:
            p = ddx[0]
        return p, list(dict.fromkeys(ddx))

    build_stats = {
        "Oracle_BernoulliNB": {"mem_kb": round(len(json.dumps(oracle_nb.models, separators=(",", ":")).encode()) / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "Oracle_LogReg_TFIDF": {"mem_kb": round(len(pickle.dumps((oracle_lr.vec, oracle_lr.clf_p, oracle_lr.clf_d))) / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_NoLLM_RuleScore": {"mem_kb": round(cards_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "S0_ZeroShot_1Call": {"mem_kb": 0.0, "build_calls": 0, "build_tokens": 0},
        "Case_RAG_k5_1Call": {"mem_kb": round(raw_train_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_RoleSep_NoCoDDX_1Call": {"mem_kb": round(cards_nocoddx_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
        "SymbolicCard_RoleSep_Top15_1Call": {"mem_kb": round(cards_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
    }

    try:
        # 1. Generate or reuse label-blind Free-Text ED notes for the 200 blind test patients
        para_path = out_dir / "test_paraphrased_notes.json"
        if para_path.exists():
            para_map = read_json(para_path)
        elif args.para_path and Path(args.para_path).exists():
            para_map = read_json(Path(args.para_path))
            save_json(para_path, para_map)
        else:
            para_map = {}
        missing = [r for r in eval_cases if r["cid"] not in para_map]
        if missing:
            print(f"[DDX-BLIND-TEST] Generating {len(missing)} label-blind free-text ED notes...", flush=True)

            def _gen_para(r):
                pl = {"age": r["age"], "sex": r["sex"], "structured_findings": r["ev_texts"]}
                resp, _, _, _ = _call(PARAPHRASE_SYS, pl, f"{r['text_key'][:16]}:blind_para:v1", task="ddx_paraphrase")
                note = str((resp.data or {}).get("clinical_note", "")).strip() if resp.ok and isinstance(resp.data, dict) else ""
                if not note:
                    note = f"A {r['age']}-year-old {'female' if r['sex']=='F' else 'male'} patient presents with: " + "; ".join(RA.clean_phrase(e) for e in r["ev_texts"][2:])
                return r["cid"], note

            for cid, note in _run_parallel(_gen_para, missing):
                para_map[cid] = note
            save_json(para_path, para_map)
        for r in eval_cases:
            r["free_text"] = para_map[r["cid"]]
            r["clean_ev_texts"] = [RA.clean_phrase(e) for e in r["ev_texts"]]
        n_qcopy = sum(1 for r in eval_cases if ("do you " in r["free_text"].lower() or "have you " in r["free_text"].lower()))
        print(f"[DDX-BLIND-TEST] Free-text notes ready ({len(eval_cases)} notes; questionnaire leakage={n_qcopy}/{len(eval_cases)})", flush=True)

        # 2. Reuse train-only ACE_Expanded playbook if present from Route A same model, else curate strictly from train_head
        ace_f = out_dir / "ACE_Expanded" / "playbook.json"
        routeA_ace = Path("runs/ddxplus_csse_routeA_kimi_val100/ACE_Expanded_matched/playbook.json")
        if ace_f.exists():
            ad = read_json(ace_f)
            ace_pb, ace_c, ace_t = ad["playbook"], ad["build_calls"], ad["build_tokens"]
        elif routeA_ace.exists() and cfg.llm.model == "workbuddy-ai/kimi-k3.2-flash":
            ad = read_json(routeA_ace)
            ace_pb, ace_c, ace_t = ad["playbook"], ad["build_calls"], ad["build_tokens"]
            save_json(ace_f, ad)
        else:
            ace_pb, ace_c, ace_t, nid = [], 0, 0, 1
            for st in list(range(0, len(train_cases), max(1, len(train_cases) // 20)))[:20]:
                exs = [{"findings": x["ev_texts"][:10], "primary": x["pathology"], "ddx": x["ddx"][:6]} for x in train_cases[st : st + 20]]
                resp, it, ot, _ = _call(ACE_EXP_SYS, {"playbook": ace_pb, "cases": exs}, f"ddx_blind_ace20:{st}", task="ace_curate")
                ace_c += 1
                ace_t += it + ot
                if resp.ok and isinstance(resp.data, dict) and isinstance(resp.data.get("ops"), list):
                    for op in resp.data["ops"][:8]:
                        if not isinstance(op, dict):
                            continue
                        kd = str(op.get("op", "")).lower()
                        tx = str(op.get("text", "")).strip()[:220]
                        if kd == "delete":
                            ace_pb = [x for x in ace_pb if x["id"] != op.get("id")]
                        elif kd == "edit" and tx:
                            for x in ace_pb:
                                if x["id"] == op.get("id"):
                                    x["text"] = tx
                        elif kd == "add" and tx and len(ace_pb) < 49:
                            ace_pb.append({"id": f"R{nid:02d}", "text": tx})
                            nid += 1
            save_json(ace_f, {"playbook": ace_pb, "build_calls": ace_c, "build_tokens": ace_t})
        build_stats["ACE_Expanded_1Call"] = {
            "mem_kb": round(len(json.dumps(ace_pb, ensure_ascii=False, separators=(",", ":")).encode()) / 1024.0, 1),
            "build_calls": ace_c,
            "build_tokens": ace_t,
        }

        def run_suite(suite_name: str) -> dict:
            print(f"\n========== BLIND TEST SUITE: {suite_name.upper()} (n={len(eval_cases)}) ==========", flush=True)
            is_free = suite_name == "freetext"
            suite_arms: dict[str, dict] = {}

            def run_arm(name: str, fn, default_calls: float) -> dict:
                ro_dir = out_dir / suite_name / name / "rollouts"
                ro_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()

                def _one(r):
                    rp = ro_dir / f"{r['cid']}.json"
                    pub = {"cid": r["cid"], "mode": suite_name, "input": r["free_text"] if is_free else r["ev_texts"]}
                    if rp.exists():
                        saved = read_json(rp)
                        if saved.get("case") == pub:
                            return saved
                    ro = fn(r)
                    ro["case"] = pub
                    save_json(rp, ro)
                    return ro

                ros = _run_parallel(_one, eval_cases)
                per_case = {}
                tot_c, tot_ch = 0.0, 0
                for r, ro in zip(eval_cases, ros):
                    per_case[r["cid"]] = L.score_ddx(
                        str(ro.get("primary_diagnosis") or ""),
                        list(ro.get("differential_diagnosis") or []),
                        r["pathology"],
                        r["ddx"],
                    )
                    tot_c += float(ro.get("calls", default_calls))
                    tot_ch += int(ro.get("prompt_chars", 0))
                keys = ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1")
                summ = {k: round(float(np.mean([per_case[r["cid"]][k] for r in eval_cases])), 4) for k in keys}
                summ["calls_per_case"] = round(tot_c / max(1, len(eval_cases)), 2)
                summ["avg_prompt_kb"] = round((tot_ch / max(1, len(eval_cases))) / 1024.0, 2)
                summ.update(build_stats[name])
                print(
                    f"[BLIND-{suite_name:10s}] {name:34s}: Top1={L._pct(summ['top1'])} PrimInDDX={L._pct(summ['prim_in_ddx'])} "
                    f"DDP={L._pct(summ['ddp'])} DDR={L._pct(summ['ddr'])} DDF1={L._pct(summ['ddf1'])} "
                    f"(mem={summ['mem_kb']:.1f}KB, prompt={summ['avg_prompt_kb']:.1f}KB, {time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
                return {"summary": summ, "per_case": per_case}

            raw_q = lambda r: r["free_text"] if is_free else " ; ".join(r["ev_texts"])
            raw_inp = lambda r: ({"patient_clinical_note": r["free_text"]} if is_free else {"patient_findings": r["ev_texts"]})
            cln_q = lambda r: r["free_text"] if is_free else " ; ".join(r["clean_ev_texts"])
            cln_inp = lambda r: ({"patient_clinical_note": r["free_text"]} if is_free else {"patient_findings": r["clean_ev_texts"]})

            suite_arms["Oracle_BernoulliNB"] = run_arm(
                "Oracle_BernoulliNB",
                lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(
                    *(oracle_nb.predict_freetext(r["free_text"]) if is_free else oracle_nb.predict_structured(r["ev_texts"]))
                ),
                0.0,
            )
            suite_arms["Oracle_LogReg_TFIDF"] = run_arm(
                "Oracle_LogReg_TFIDF",
                lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(*oracle_lr.predict_text(raw_q(r))),
                0.0,
            )
            suite_arms["SymbolicCard_NoLLM_RuleScore"] = run_arm(
                "SymbolicCard_NoLLM_RuleScore",
                lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(
                    *ret.predict_nollm(cln_q(r), None if is_free else set(r["clean_ev_texts"]))
                ),
                0.0,
            )

            def _llm_arm(sys_p: str, make_pl, tag: str):
                def _fn(r):
                    pl = make_pl(r)
                    resp, it, ot, pc = _call(sys_p, pl, f"{r['text_key'][:16]}:blind:{suite_name}:{tag}:{digest(pl)[:6]}")
                    p, d = _parse(resp)
                    return {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 1.0, "in_tok": it, "out_tok": ot, "prompt_chars": pc}
                return _fn

            suite_arms["S0_ZeroShot_1Call"] = run_arm("S0_ZeroShot_1Call", _llm_arm(S0_SYS, raw_inp, "s0"), 1.0)
            suite_arms["Case_RAG_k5_1Call"] = run_arm(
                "Case_RAG_k5_1Call",
                _llm_arm(S0_SYS, lambda r: {**raw_inp(r), "similar_prior_patients": retrieve_rag(raw_q(r), 5)}, "rag5"),
                1.0,
            )
            suite_arms["ACE_Expanded_1Call"] = run_arm(
                "ACE_Expanded_1Call",
                _llm_arm(S0_SYS, lambda r: {**raw_inp(r), "playbook": [x["text"] for x in ace_pb]}, "ace49"),
                1.0,
            )

            # Frozen Top-15 retriever over ONLY the 32.2 KB zero-float cards!
            top15_clean = {
                r["cid"]: [{k: v for k, v in c.items() if k != "contrastive_rules"} for c in ret.retrieve_top_k(cln_q(r), k=15)]
                for r in eval_cases
            }
            suite_arms["SymbolicCard_RoleSep_NoCoDDX_1Call"] = run_arm(
                "SymbolicCard_RoleSep_NoCoDDX_1Call",
                _llm_arm(
                    ROLESEP_NOCODDX_SYS,
                    lambda r: {**cln_inp(r), "diagnostic_skill_cards": RA.strip_fields(top15_clean[r["cid"]], {"co_differentials"})},
                    "rs_nocoddx",
                ),
                1.0,
            )
            suite_arms["SymbolicCard_RoleSep_Top15_1Call"] = run_arm(
                "SymbolicCard_RoleSep_Top15_1Call",
                _llm_arm(ROLESEP_SYS, lambda r: {**cln_inp(r), "diagnostic_skill_cards": top15_clean[r["cid"]]}, "rs_full"),
                1.0,
            )

            # Strictly pre-registered primary arm (ZERO best_ours=max!)
            prim_arm = "SymbolicCard_RoleSep_Top15_1Call"
            prim_pc = suite_arms[prim_arm]["per_case"]
            cids = sorted(group_by_cid)
            cts = []
            for name, obj in suite_arms.items():
                if name == prim_arm:
                    continue
                pc = obj["per_case"]
                row = {"left": prim_arm, "right": name}
                for mk in ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1"):
                    row[mk] = clustered_paired_bootstrap(
                        {cid: prim_pc[cid][mk] for cid in cids},
                        {cid: pc[cid][mk] for cid in cids},
                        group_by_cid,
                        samples=args.bootstrap,
                        seed=42,
                    )
                cts.append(row)
            L._apply_holm(cts, ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1"))
            return {"summaries": {k: v["summary"] for k, v in suite_arms.items()}, "contrasts": cts}

        res_struct = run_suite("structured")
        res_free = run_suite("freetext")
    finally:
        llm.close()

    report = {
        "split": "official_test_blind",
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "model": cfg.llm.model,
        "raw_train_bytes": raw_train_bytes,
        "pure_symbolic_cards_bytes": cards_bytes,
        "true_byte_compression": round(raw_train_bytes / max(1, cards_bytes), 2),
        "zero_floats_verified": True,
        "pre_registered_primary_arm": "SymbolicCard_RoleSep_Top15_1Call",
        "structured": res_struct,
        "freetext": res_free,
    }
    save_json(out_dir / "ddx_blind_test_report.json", report)

    lines = [
        f"# Route B3 — DDXPlus Official Untouched Blind `test` Lock-In (`{cfg.llm.model}`, test[0:{len(eval_cases)}], {len(set(group_by_cid.values()))} groups)",
        "",
        f"> **Pre-Registered Single Arm**: `SymbolicCard_RoleSep_Top15_1Call` locked strictly on `validate` (`test_head.csv` touched ONCE here; ZERO `best_ours = max(...)`).",
        f"> **Zero Floats / True Byte Compression**: `49` role-separated pure-symbolic cards = **`{cards_bytes/1024:.1f} KB`** vs `{raw_train_bytes/1024/1024:.2f} MB` raw 4,000 train patients (**TRUE `{raw_train_bytes/cards_bytes:.1f}×` byte compression**, `0` build LLM calls, `0` raw patient records stored).",
        "",
    ]
    for sname, sdata in (("Suite A — Standard Structured DDXPlus (Blind Test)", res_struct), ("Suite B — Free-Text Paraphrased ED Notes (Blind Test, Zero Retraining)", res_free)):
        lines.append(f"## {sname}")
        lines.append("")
        lines.append("| Arm | Mem (KB) | Build Calls | Prompt (KB) | Top-1 | Prim-in-DDX | DDP | DDR | **DDF1** |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, s in sdata["summaries"].items():
            lines.append(
                f"| `{name}` | {s['mem_kb']:.1f} | {s['build_calls']} | {s['avg_prompt_kb']:.1f} "
                f"| **{L._pct(s['top1'])}** | {L._pct(s['prim_in_ddx'])} | {L._pct(s['ddp'])} | {L._pct(s['ddr'])} | **{L._pct(s['ddf1'])}** |"
            )
        lines.append("")
        lines.append("### Pre-Registered Paired Bootstrap (`SymbolicCard_RoleSep_Top15_1Call − Comparator`)")
        lines.append("| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |")
        lines.append("|---|---|---|")
        for ct in sdata["contrasts"]:
            t1, f1 = ct["top1"], ct["ddf1"]
            lines.append(
                f"| `{ct['right']}` | {L._pp(t1['mean_difference'])} {L._ci(t1)} | {L._pp(f1['mean_difference'])} {L._ci(f1)} |"
            )
        lines.append("")

    (out_dir / "ddx_blind_test_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DDX-BLIND-TEST] Wrote clean lock-in report -> {out_dir / 'ddx_blind_test_report.md'}", flush=True)


if __name__ == "__main__":
    main()
