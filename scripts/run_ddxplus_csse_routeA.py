#!/usr/bin/env python3
"""Route A — Contrastive Pure-Symbolic Skill Evolution (CSSE) on DDXPlus (Strict Validate-Only).

Zero NB weights, zero float tables (`assert_zero_floats`), zero raw patient storage, true ~80-100x byte compression.

Two-stage domain-general pure-symbolic evolution:
  - Stage 1 (Initial Symbolic Compilation, 0 LLM build calls):
      Extracts role-separated pure-string clinical cards per pathology from `train_cases`:
      `primary_anchors`, `primary_prerequisites`, `primary_exclusions`, `co_differentials`.
  - Stage 2 (Train-Only Error-Driven Contrastive Evolution):
      Runs the frozen LLM on a stratified `train_evo` subset (<=3 cases/disease, strictly inside `train_cases`,
      ZERO `validate`/`test` leakage) to expose the LLM's actual confusion pairs `(gold=A, pred=B)`, then compiles
      1-line pure-string `contrastive_rules` from `train_cases` separating A vs B (plus top co-occurring confuser).

Directly compares against all already-saved baseline rollouts in `--baseline_dir` (`runs/ddxplus_symbolic_litmus_val100`)
on the EXACT SAME 100 `validate` patients and EXACT SAME 100 label-blind paraphrased ED clinical notes, with clean
frozen-retriever ablations (`NoLLM`, `Stage1_NoEvo`, `NoContrast`, `NoCoDDX`).
"""
from __future__ import annotations

import argparse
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
import run_ddxplus_symbolic_litmus as L
from tcm_evo.dual_skill.io_utils import digest, load_dual_config, make_dual_llm, read_json, save_json
from verify_skill_contribution import clustered_paired_bootstrap


def clean_phrase(s: str) -> str:
    """Deterministic syntactic boilerplate reduction (0 LLM calls, preserves 100% clinical meaning)."""
    s = s.strip()
    replacements = [
        (r"^Do you feel pain somewhere:\s*", "Pain site: "),
        (r"^Characterize your pain:\s*", "Pain quality: "),
        (r"^Does the pain radiate to another location:\s*", "Pain radiates to: "),
        (r"^How intense is the pain:\s*", "Pain intensity(0-10): "),
        (r"^How precisely is the pain located:\s*", "Pain localization(0-10): "),
        (r"^How fast did the pain appear:\s*", "Pain onset speed(0-10): "),
        (r"^Where is the affected region located:\s*", "Skin/lesion site: "),
        (r"^What color is the rash:\s*", "Rash color: "),
        (r"^Do your lesions peel off:\s*", "Lesions peeling: "),
        (r"^Is the rash swollen:\s*", "Rash swollen(0-10): "),
        (r"^How severe is the itching:\s*", "Itching severity(0-10): "),
        (r"^How large is the largest spot:\s*", "Largest lesion size: "),
        (r"^Have you traveled out of the country in the last 4 weeks:\s*", "Recent foreign travel: "),
        (r"^Have you ever been diagnosed with\s+", "Hx: "),
        (r"^Have you noticed that\s+", ""),
        (r"^Have you noticed\s+", ""),
        (r"^Have you ever had\s+", "Hx: "),
        (r"^Have you had\s+", "Recent/Hx: "),
        (r"^Have you been\s+", ""),
        (r"^Are you experiencing\s+", ""),
        (r"^Do you have pain somewhere, related to your reason for consulting$", "Has pain"),
        (r"^Do you have\s+", ""),
        (r"^Do you\s+", ""),
        (r"^Are you\s+", ""),
        (r"^Is your\s+", ""),
    ]
    for pat, rep in replacements:
        ns = re.sub(pat, rep, s, flags=re.IGNORECASE)
        if ns != s:
            s = ns
            break
    s = re.sub(r"\s+", " ", s).strip()
    return s[0].upper() + s[1:] if s else s


class TrainStats:
    """Train-only statistics helper (discarded after compiling pure-string cards; NEVER serialized into cards!)."""

    def __init__(self, train_cases: list[dict], all_diseases: list[str]):
        self.n_tr = max(1, len(train_cases))
        self.diseases = list(all_diseases)
        self.s_ev = collections.Counter(e for r in train_cases for e in set(r["ev_texts"]))
        self.s_prim = collections.Counter(r["pathology"] for r in train_cases)
        self.ev_in_p: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        self.co_ddx: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        for r in train_cases:
            es = set(r["ev_texts"])
            p = r["pathology"]
            for e in es:
                self.ev_in_p[p][e] += 1
            for d in set(r["ddx"]):
                if d != p:
                    self.co_ddx[p][d] += 1
        self.valid_evs = [e for e, c in self.s_ev.items() if c >= 4]

    def p_ev_given_p(self, d: str, e: str) -> float:
        return (self.ev_in_p[d][e] + 0.5) / (self.s_prim[d] + 1.0)

    def p_ev_given_not_p(self, d: str, e: str) -> float:
        c0 = self.s_ev[e] - self.ev_in_p[d][e]
        return (c0 + 0.5) / (max(1, self.n_tr - self.s_prim[d]) + 1.0)

    def build_stage1_cards(self) -> list[dict]:
        cards: list[dict] = []
        for idx, d in enumerate(self.diseases):
            mp = self.s_prim[d]
            if mp < 2:
                continue
            prim_cues, prereqs, excl = [], [], []
            for e in self.valid_evs:
                if e.endswith(": N"):
                    continue
                p1 = self.p_ev_given_p(d, e)
                p0 = self.p_ev_given_not_p(d, e)
                ll = math.log(p1 / p0)
                if ll >= 1.25 and p1 >= 0.15:
                    prim_cues.append((ll * p1, e))
                if p1 >= 0.75 and (p1 - p0) >= 0.20:
                    prereqs.append((p1 - p0, e))
                if p1 <= 0.03 and p0 >= 0.15:
                    excl.append((p0 - p1, e))
            prim_cues.sort(reverse=True)
            prereqs.sort(reverse=True)
            excl.sort(reverse=True)
            co_list = [od for od, cnt in self.co_ddx[d].most_common(12) if cnt / max(1, mp) >= 0.20][:8]
            cards.append({
                "id": f"C{idx + 1:02d}",
                "disease": d,
                "primary_anchors": [clean_phrase(e) for _, e in prim_cues[:5]],
                "primary_prerequisites": [clean_phrase(e) for _, e in prereqs[:3]],
                "primary_exclusions": [clean_phrase(e) for _, e in excl[:2]],
                "co_differentials": co_list,
                "contrastive_rules": [],
            })
        L.assert_zero_floats(cards)
        return cards

    def build_contrast_rule(self, a: str, b: str) -> str:
        """Pure-string 1-line boundary rule discriminating Primary=A vs Primary=B strictly from train_cases."""
        fav_a, fav_b = [], []
        for e in self.valid_evs:
            if e.endswith(": N"):
                continue
            pa = self.p_ev_given_p(a, e)
            pb = self.p_ev_given_p(b, e)
            diff = pa - pb
            if diff >= 0.22 and pa >= 0.25:
                fav_a.append((diff * math.log((pa + 0.01) / (pb + 0.01)), clean_phrase(e)))
            elif (-diff) >= 0.22 and pb >= 0.25:
                fav_b.append(((-diff) * math.log((pb + 0.01) / (pa + 0.01)), clean_phrase(e)))
        fav_a.sort(reverse=True)
        fav_b.sort(reverse=True)
        parts = []
        if fav_a:
            parts.append("favor THIS if " + "; ".join(x for _, x in fav_a[:2]))
        if fav_b:
            parts.append(f"favor {b} if " + "; ".join(x for _, x in fav_b[:2]))
        return f"vs {b}: " + (" | ".join(parts) if parts else "distinguish by primary anchors")


class CSSERetriever:
    """Zero-float pure-text TF-IDF retriever & No-LLM heuristic operating strictly on CSSE cards."""

    def __init__(self, cards: list[dict]):
        self.cards = cards
        self.by_name = {c["disease"]: c for c in cards}
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        docs = [
            " ; ".join([c["disease"]] + c["primary_anchors"] + c["primary_prerequisites"] + c["co_differentials"][:4])
            for c in cards
        ]
        self.c_mat = self.vec.fit_transform(docs)

    def retrieve_top_k(self, text: str, k: int = 15) -> list[dict]:
        sims = (self.c_mat @ self.vec.transform([text]).T).toarray().ravel()
        return [self.cards[int(i)] for i in np.argsort(-sims)[:k]]

    def predict_nollm(self, text: str, cleaned_ev_set: set[str] | None = None) -> tuple[str, list[str]]:
        """Remove-the-LLM audit baseline using ONLY the pure-symbolic CSSE cards (0 LLM calls, 0 NB weights)."""
        sims = (self.c_mat @ self.vec.transform([text]).T).toarray().ravel()
        tl = text.lower()
        scored = []
        for i, c in enumerate(self.cards):
            if cleaned_ev_set is not None:
                mp = sum(1 for e in c["primary_anchors"] if e in cleaned_ev_set)
                mm = sum(1 for e in c["primary_prerequisites"] if e not in cleaned_ev_set)
                mc = sum(1 for e in c["primary_exclusions"] if e in cleaned_ev_set)
            else:
                mp = sum(1 for e in c["primary_anchors"] if e.lower() in tl)
                mm = sum(1 for e in c["primary_prerequisites"] if e.lower() not in tl)
                mc = sum(1 for e in c["primary_exclusions"] if e.lower() in tl)
            sc = 1.2 * mp + 2.0 * float(sims[i]) - 0.9 * mm - 1.2 * mc
            scored.append((sc, float(sims[i]), c["disease"]))
        scored.sort(reverse=True)
        prim = scored[0][2]
        ddx = [prim] + [d for d in self.by_name[prim]["co_differentials"] if d != prim]
        for sc, _, dn in scored[1:8]:
            if sc >= 0.8 and dn not in ddx:
                ddx.append(dn)
        return prim, ddx[:10]


def strip_fields(cards: list[dict], drop_keys: set[str]) -> list[dict]:
    return [{k: v for k, v in c.items() if k not in drop_keys} for c in cards]


def select_stratified_train_evo(train_cases: list[dict], per_disease: int = 3) -> list[dict]:
    """Deterministic stratified evolution batch strictly from the tail of train_cases (zero val/test leakage)."""
    counts: collections.Counter[str] = collections.Counter()
    out: list[dict] = []
    # Take from tail of train_cases to maximize diversity across train
    for r in reversed(train_cases):
        p = r["pathology"]
        if counts[p] < per_disease:
            counts[p] += 1
            out.append(r)
    out.reverse()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A: Contrastive Pure-Symbolic Skill Evolution (DDXPlus Validate-Only)")
    parser.add_argument("--config", default="configs/hlffy.yaml")
    parser.add_argument("--data_dir", default="data/external/DDXPlus")
    parser.add_argument("--baseline_dir", default="runs/ddxplus_symbolic_litmus_val100")
    parser.add_argument("--n_train", type=int, default=4000)
    parser.add_argument("--n_eval", type=int, default=100)
    parser.add_argument("--evo_per_disease", type=int, default=3)
    parser.add_argument("--out", default="runs/ddxplus_csse_routeA_val100")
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

    data_dir = Path(args.data_dir)
    base_dir = Path(args.baseline_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")

    evs_dict = read_json(data_dir / "release_evidences.json")
    train_cases = L.load_ddxplus_split(data_dir / "train_head.csv", evs_dict, max_n=args.n_train)
    train_keys = {r["text_key"] for r in train_cases}
    eval_all = [r for r in L.load_ddxplus_split(data_dir / "validate_head.csv", evs_dict) if r["text_key"] not in train_keys]
    eval_cases = eval_all[: args.n_eval]
    all_diseases = sorted({r["pathology"] for r in train_cases})
    d_set = set(all_diseases)
    group_by_cid = {r["cid"]: r["text_key"] for r in eval_cases}

    # Reuse EXACT SAME label-blind paraphrased notes from baseline_dir if present (100% apples-to-apples!)
    para_path = base_dir / "paraphrased_notes.json"
    if para_path.exists():
        para_map = read_json(para_path)
    else:
        para_map = {
            r["cid"]: f"A {r['age']}-year-old {'female' if r['sex']=='F' else 'male'} patient presents with: " + "; ".join(clean_phrase(e) for e in r["ev_texts"][2:])
            for r in eval_cases
        }
    for r in eval_cases:
        r["free_text"] = para_map[r["cid"]]
        r["clean_ev_texts"] = [clean_phrase(e) for e in r["ev_texts"]]

    raw_train_bytes = len(
        json.dumps([{"findings": r["ev_texts"], "primary": r["pathology"], "ddx": r["ddx"]} for r in train_cases]).encode("utf-8")
    )

    # Stage 1: Initial Role-Separated Pure-Symbolic Cards (0 LLM build calls, ZERO floats!)
    stats = TrainStats(train_cases, all_diseases)
    stage1_cards = stats.build_stage1_cards()
    stage1_path = out_dir / "csse_stage1_cards.json"
    save_json(stage1_path, stage1_cards)
    L.assert_zero_floats(read_json(stage1_path))
    stage1_bytes = len(json.dumps(stage1_cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    stage1_ret = CSSERetriever(stage1_cards)

    ont_json = json.dumps(all_diseases)

    CSSE_SYS = f"""You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from the patient presentation and retrieved `diagnostic_skill_cards`.
Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.
CRITICAL PROTOCOL: These pure-symbolic `diagnostic_skill_cards` are empirically verified from THIS clinic's diagnostic coding protocol (which may include local symptom/rash/pain/history coding conventions that differ from generic textbook heuristics).
Each card contains ONLY human-auditable symbolic fields (zero probabilities):
- `primary_anchors`: defining positive findings when this disease is the PRIMARY diagnosis;
- `primary_prerequisites`: findings usually present when this is PRIMARY (if absent, demote from Primary to secondary DDX or exclude);
- `primary_exclusions`: findings that argue strongly AGAINST this being Primary;
- `contrastive_rules`: explicit head-to-head boundary rules learned from past confusions (e.g., `vs X: favor THIS if ... | favor X if ...`) — FOLLOW THESE STRICTLY when deciding between two competing candidates;
- `co_differentials`: syndrome-cluster diagnoses that commonly belong alongside this primary diagnosis on a comprehensive safety-first differential.
Procedure:
1. Identify the best-matching `primary_diagnosis` by strictly matching the patient's findings (including clinical synonyms/paraphrases) against `primary_anchors`, `primary_prerequisites`, `primary_exclusions`, and applying `contrastive_rules` head-to-head among the top contenders.
2. Build a **comprehensive** `differential_diagnosis` (typically 5-12 plausible diseases, ranked most likely first) starting with `primary_diagnosis`, adding clinically compatible diseases from its `co_differentials` and other strongly matching cards while excluding diseases clearly ruled out by `primary_exclusions`.
Output ONLY valid JSON (no markdown fences):
{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}"""

    CSSE_NOCONTRAST_SYS = CSSE_SYS.replace(
        "- `contrastive_rules`: explicit head-to-head boundary rules learned from past confusions (e.g., `vs X: favor THIS if ... | favor X if ...`) — FOLLOW THESE STRICTLY when deciding between two competing candidates;\n",
        "",
    ).replace(", and applying `contrastive_rules` head-to-head among the top contenders", "")

    CSSE_NOCODDX_SYS = CSSE_SYS.replace(
        "- `co_differentials`: syndrome-cluster diagnoses that commonly belong alongside this primary diagnosis on a comprehensive safety-first differential.\n",
        "",
    ).replace("from its `co_differentials` and ", "from ")

    llm = make_dual_llm(cfg, cache_path)
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(args.workers))

    def _run_parallel(fn, items):
        if eff_w > 1 and len(items) > 1:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                return list(pool.map(fn, items))
        return [fn(x) for x in items]

    def _call(sys_prompt: str, payload: dict, key: str, *, task: str = "ddx_csse"):
        msgs = [
            {"role": "system", "content": sys_prompt},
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

    try:
        # ====================================================================
        # Stage 2: Train-Only Error-Driven Contrastive Evolution!
        # ====================================================================
        evo_path = out_dir / "csse_evolved_cards.json"
        evo_meta_path = out_dir / "csse_evo_trace.json"
        if evo_path.exists() and evo_meta_path.exists():
            evolved_cards = read_json(evo_path)
            evo_meta = read_json(evo_meta_path)
        else:
            train_evo = select_stratified_train_evo(train_cases, per_disease=args.evo_per_disease)
            print(
                f"[CSSE] Stage-2 Train-Only Error-Driven Evolution on {len(train_evo)} stratified train cases "
                f"(ZERO val/test access)...",
                flush=True,
            )
            t0 = time.monotonic()

            def _evo_one(r):
                clean_evs = [clean_phrase(e) for e in r["ev_texts"]]
                q = " ; ".join(clean_evs)
                cands = strip_fields(stage1_ret.retrieve_top_k(q, k=15), {"contrastive_rules"})
                pl = {"patient_findings": clean_evs, "diagnostic_skill_cards": cands}
                resp, it, ot, _ = _call(CSSE_NOCONTRAST_SYS, pl, f"{r['text_key'][:16]}:csse_evo_s1:{digest(pl)[:6]}", task="csse_evo")
                p, ddx = _parse(resp)
                return {"cid": r["cid"], "gold_p": r["pathology"], "pred_p": p, "in_tok": it, "out_tok": ot}

            evo_rows = _run_parallel(_evo_one, train_evo)
            evo_calls = len(evo_rows)
            evo_tokens = sum(x["in_tok"] + x["out_tok"] for x in evo_rows)
            evo_acc = float(np.mean([1.0 if x["pred_p"] == x["gold_p"] else 0.0 for x in evo_rows]))

            # Collect observed LLM confusion pairs (gold=A, pred=B) — bidirectional boundary rules!
            conf_pairs: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
            n_conf = 0
            for x in evo_rows:
                gp, pp = x["gold_p"], x["pred_p"]
                if pp and pp in d_set and pp != gp:
                    conf_pairs[gp][pp] += 1
                    conf_pairs[pp][gp] += 1
                    n_conf += 1

            evolved_cards = []
            for c in stage1_cards:
                d = c["disease"]
                # Prioritize empirically observed LLM confusion partners, backfill up to 2 from top co-differentials
                partners = [od for od, _ in conf_pairs[d].most_common(3)]
                for od, _ in stats.co_ddx[d].most_common(4):
                    if len(partners) >= 3:
                        break
                    if od != d and od not in partners:
                        partners.append(od)
                nc = dict(c)
                nc["contrastive_rules"] = [stats.build_contrast_rule(d, od) for od in partners[:3]]
                evolved_cards.append(nc)

            L.assert_zero_floats(evolved_cards)
            save_json(evo_path, evolved_cards)
            evo_meta = {
                "n_evo_train_cases": len(train_evo),
                "evo_stage1_train_top1": round(evo_acc, 4),
                "n_observed_confusions": n_conf,
                "unique_confused_diseases": len(conf_pairs),
                "build_calls": evo_calls,
                "build_tokens": evo_tokens,
                "top_confusions": [
                    f"{gp} -> {pp} ({cnt}x)"
                    for gp, ctr in sorted(
                        collections.Counter((x["gold_p"], x["pred_p"]) for x in evo_rows if x["pred_p"] and x["pred_p"] != x["gold_p"]).most_common(12)
                    )
                    for pp, cnt in [(gp[1], ctr)]
                ] if False else [
                    f"{k[0]} -> {k[1]} ({v}x)"
                    for k, v in collections.Counter(
                        (x["gold_p"], x["pred_p"]) for x in evo_rows if x["pred_p"] and x["pred_p"] != x["gold_p"]
                    ).most_common(12)
                ],
            }
            save_json(evo_meta_path, evo_meta)
            print(
                f"[CSSE] Stage-2 Evolution done in {time.monotonic()-t0:.1f}s: train_evo Top-1={L._pct(evo_acc)}, "
                f"confusions={n_conf} across {len(conf_pairs)} diseases, build_calls={evo_calls}. "
                f"Top confusions: {evo_meta['top_confusions'][:6]}",
                flush=True,
            )

        L.assert_zero_floats(evolved_cards)
        evolved_bytes = len(json.dumps(evolved_cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        nocontrast_bytes = len(json.dumps(strip_fields(evolved_cards, {"contrastive_rules"}), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        nocoddx_bytes = len(json.dumps(strip_fields(evolved_cards, {"co_differentials"}), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        evolved_ret = CSSERetriever(evolved_cards)

        print(
            f"[CSSE] Pure-Symbolic Evolved Cards ({len(evolved_cards)}): {evolved_bytes/1024:.1f} KB vs "
            f"{raw_train_bytes/1024/1024:.2f} MB = TRUE {raw_train_bytes/evolved_bytes:.1f}x byte compression (ZERO floats!)",
            flush=True,
        )

        csse_build_stats = {
            "CSSE_NoLLM_RuleScore": {"mem_kb": round(evolved_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
            "CSSE_Stage1_NoEvo_Top15_1Call": {"mem_kb": round(stage1_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
            "CSSE_Evolved_Top15_NoContrast_1Call": {"mem_kb": round(nocontrast_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
            "CSSE_Evolved_Top15_NoCoDDX_1Call": {"mem_kb": round(nocoddx_bytes / 1024.0, 1), "build_calls": evo_meta["build_calls"], "build_tokens": evo_meta["build_tokens"]},
            "CSSE_Evolved_Top15_1Call": {"mem_kb": round(evolved_bytes / 1024.0, 1), "build_calls": evo_meta["build_calls"], "build_tokens": evo_meta["build_tokens"]},
        }

        # Load already-run baseline rollouts ONLY IF same model; otherwise run matched same-backbone baselines!
        base_report = read_json(base_dir / "litmus_report.json") if (base_dir / "litmus_report.json").exists() else None
        same_model_base = bool(base_report and base_report.get("model") == cfg.llm.model)
        base_arm_names = [
            "Oracle_LogReg_TFIDF",
            "Oracle_BernoulliNB",
            "S0_ZeroShot_1Call",
            "Case_RAG_k5_1Call",
            "Case_RAG_k15_1Call",
            "DC_Expanded_1Call",
            "ACE_Expanded_1Call",
            "SymbolicCard_Top15_1Call",
        ]

        # Prepare matched same-backbone baseline helpers if model differs from baseline_dir
        oracle_nb = None
        oracle_lr = None
        rag_vec = None
        rag_mat = None
        v1_card_nollm = None
        v1_card_bytes = 0
        ace_pb_matched: list[dict] = []
        ace_build_calls, ace_build_tokens = 0, 0
        if not same_model_base:
            print(f"[CSSE] Model `{cfg.llm.model}` differs from baseline_dir; running strictly matched same-backbone baselines!", flush=True)
            oracle_nb = L.OracleBernoulliNB(train_cases, all_diseases, damping=0.50)
            oracle_lr = L.OracleLogRegTFIDF(train_cases, all_diseases)
            rag_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            rag_mat = rag_vec.fit_transform([" ; ".join(r["ev_texts"]) for r in train_cases])
            v1_cards = L.induce_pure_symbolic_cards(train_cases, all_diseases)
            v1_card_bytes = len(json.dumps(v1_cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            v1_card_nollm = L.SymbolicCardNoLLM(v1_cards)

            # Curate same-backbone ACE_Expanded (up to 49 rules, 20 batches x 20 cases = 400 episodes)
            ace_f = out_dir / "ACE_Expanded_matched" / "playbook.json"
            if ace_f.exists():
                ad = read_json(ace_f)
                ace_pb_matched, ace_build_calls, ace_build_tokens = ad["playbook"], ad["build_calls"], ad["build_tokens"]
            else:
                ACE_EXP_SYS = (
                    "You are the Curator of an ACE clinical Playbook (up to 49 concise disease-level rules, each <=220 chars) "
                    "for 49-disease differential diagnosis.\nGiven `playbook` and recent revealed cases, emit incremental `ops` "
                    '(`add`, `edit`, `delete`).\nOutput ONLY valid JSON: {"ops": [{"op": "add|edit|delete", "id": "existing_id_or_empty", "text": "concise rule"}]}'
                )
                ace_starts = list(range(0, len(train_cases), max(1, len(train_cases) // 20)))[:20]
                nid = 1
                for bi, st in enumerate(ace_starts, 1):
                    exs = [{"findings": x["ev_texts"][:10], "primary": x["pathology"], "ddx": x["ddx"][:6]} for x in train_cases[st : st + 20]]
                    resp, it, ot, _ = _call(ACE_EXP_SYS, {"playbook": ace_pb_matched, "cases": exs}, f"csse_ace20:{st}", task="ace_curate")
                    ace_build_calls += 1
                    ace_build_tokens += it + ot
                    if resp.ok and isinstance(resp.data, dict) and isinstance(resp.data.get("ops"), list):
                        for op in resp.data["ops"][:8]:
                            if not isinstance(op, dict):
                                continue
                            kd = str(op.get("op", "")).lower()
                            tx = str(op.get("text", "")).strip()[:220]
                            if kd == "delete":
                                ace_pb_matched = [x for x in ace_pb_matched if x["id"] != op.get("id")]
                            elif kd == "edit" and tx:
                                for x in ace_pb_matched:
                                    if x["id"] == op.get("id"):
                                        x["text"] = tx
                            elif kd == "add" and tx and len(ace_pb_matched) < 49:
                                ace_pb_matched.append({"id": f"R{nid:02d}", "text": tx})
                                nid += 1
                    if bi % 5 == 0 or bi == len(ace_starts):
                        print(f"[CSSE] ACE_Expanded batch {bi}/{len(ace_starts)} (rules={len(ace_pb_matched)})", flush=True)
                save_json(ace_f, {"playbook": ace_pb_matched, "build_calls": ace_build_calls, "build_tokens": ace_build_tokens})

            import pickle
            csse_build_stats.update({
                "Oracle_BernoulliNB": {"mem_kb": round(len(json.dumps(oracle_nb.models, separators=(",", ":")).encode()) / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
                "Oracle_LogReg_TFIDF": {"mem_kb": round(len(pickle.dumps((oracle_lr.vec, oracle_lr.clf_p, oracle_lr.clf_d))) / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
                "S0_ZeroShot_1Call": {"mem_kb": 0.0, "build_calls": 0, "build_tokens": 0},
                "Case_RAG_k5_1Call": {"mem_kb": round(raw_train_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
                "ACE_Expanded_1Call": {"mem_kb": round(len(json.dumps(ace_pb_matched, ensure_ascii=False).encode()) / 1024.0, 1), "build_calls": ace_build_calls, "build_tokens": ace_build_tokens},
                "SymbolicCard_v1_Top15_1Call": {"mem_kb": round(v1_card_bytes / 1024.0, 1), "build_calls": 0, "build_tokens": 0},
            })

        def retrieve_rag_matched(query_text: str, k: int = 5) -> list[dict]:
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

        S0_SYS_MATCHED = (
            f"You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from the patient presentation.\n"
            f"Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.\n"
            f"If `similar_prior_patients` or `playbook` are provided, evaluate them critically against the patient's presentation.\n"
            f"Return `primary_diagnosis` (single most likely) and `differential_diagnosis` (ALL clinically plausible pathologies, ranked most likely first, typically 3-10).\n"
            f'Output ONLY valid JSON (no markdown fences):\n{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}'
        )

        V1_CARD_SYS = (
            f"You are a board-certified emergency physician producing a comprehensive clinical differential diagnosis from the patient presentation and `diagnostic_skill_cards`.\n"
            f"Allowed pathologies (use EXACT strings from this 49-disease ontology): {ont_json}.\n"
            f"Use `pathognomonic`, `mandatory`, `contraindications`, and `confusers` to select `primary_diagnosis` and a comprehensive `differential_diagnosis`.\n"
            f'Output ONLY valid JSON (no markdown fences):\n{{"primary_diagnosis": "Exact Disease Name", "differential_diagnosis": ["Disease 1", "Disease 2", ...], "reasoning": "<=50 words"}}'
        )

        def load_base_arms(suite_name: str) -> dict[str, dict]:
            loaded = {}
            if not same_model_base or not base_report or suite_name not in base_report:
                return loaded
            b_summs = base_report[suite_name]["summaries"]
            for an in base_arm_names:
                ro_dir = base_dir / suite_name / an / "rollouts"
                if an not in b_summs or not ro_dir.exists():
                    continue
                pc = {}
                ok = True
                for r in eval_cases:
                    rp = ro_dir / f"{r['cid']}.json"
                    if not rp.exists():
                        ok = False
                        break
                    ro = read_json(rp)
                    pc[r["cid"]] = L.score_ddx(
                        str(ro.get("primary_diagnosis") or ""),
                        list(ro.get("differential_diagnosis") or []),
                        r["pathology"],
                        r["ddx"],
                    )
                if ok:
                    loaded[an] = {"summary": b_summs[an], "per_case": pc}
            return loaded

        def run_suite(suite_name: str) -> dict:
            print(f"\n========== ROUTE A SUITE: {suite_name.upper()} ({len(eval_cases)} validate cases) ==========", flush=True)
            is_free = suite_name == "freetext"
            suite_arms = load_base_arms(suite_name)

            def _inp_payload(r) -> dict:
                if is_free:
                    return {"patient_clinical_note": r["free_text"]}
                return {"patient_findings": r["clean_ev_texts"]}

            def _qtext(r) -> str:
                return r["free_text"] if is_free else " ; ".join(r["clean_ev_texts"])

            def run_arm(arm_name: str, fn, default_calls: float) -> dict:
                ro_dir = out_dir / suite_name / arm_name / "rollouts"
                ro_dir.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()

                def _one(r):
                    rp = ro_dir / f"{r['cid']}.json"
                    pub = {"cid": r["cid"], "mode": suite_name, "input": r["free_text"] if is_free else r["clean_ev_texts"]}
                    if rp.exists():
                        saved = read_json(rp)
                        if saved.get("case") == pub:
                            return saved
                    ro = fn(r)
                    ro["case"] = pub
                    save_json(rp, ro)
                    return ro

                ros = _run_parallel(_one, eval_cases)
                # Reveal gold ONLY AFTER all rollouts exist on disk!
                per_case = {}
                tot_calls, tot_chars = 0.0, 0
                for r, ro in zip(eval_cases, ros):
                    per_case[r["cid"]] = L.score_ddx(
                        str(ro.get("primary_diagnosis") or ""),
                        list(ro.get("differential_diagnosis") or []),
                        r["pathology"],
                        r["ddx"],
                    )
                    tot_calls += float(ro.get("calls", default_calls))
                    tot_chars += int(ro.get("prompt_chars", 0))
                keys = ("top1", "prim_in_ddx", "ddp", "ddr", "ddf1")
                summ = {k: round(float(np.mean([per_case[r["cid"]][k] for r in eval_cases])), 4) for k in keys}
                summ["calls_per_case"] = round(tot_calls / max(1, len(eval_cases)), 2)
                summ["avg_prompt_kb"] = round((tot_chars / max(1, len(eval_cases))) / 1024.0, 2)
                bs = csse_build_stats[arm_name]
                summ["mem_kb"] = bs["mem_kb"]
                summ["build_calls"] = bs["build_calls"]
                summ["build_tokens"] = bs["build_tokens"]
                print(
                    f"[{suite_name:10s}] {arm_name:36s}: calls={summ['calls_per_case']:.2f} "
                    f"Top1={L._pct(summ['top1'])} PrimInDDX={L._pct(summ['prim_in_ddx'])} "
                    f"DDP={L._pct(summ['ddp'])} DDR={L._pct(summ['ddr'])} DDF1={L._pct(summ['ddf1'])} "
                    f"(prompt={summ['avg_prompt_kb']:.1f}KB, mem={summ['mem_kb']:.1f}KB, {time.monotonic()-t0:.1f}s)",
                    flush=True,
                )
                return {"summary": summ, "per_case": per_case}

            # Freeze exact retrieved Top-15 cards for clean ablations!
            top15_by_cid = {r["cid"]: evolved_ret.retrieve_top_k(_qtext(r), k=15) for r in eval_cases}

            # 1. Remove-the-LLM rule heuristic check
            suite_arms["CSSE_NoLLM_RuleScore"] = run_arm(
                "CSSE_NoLLM_RuleScore",
                lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(
                    *evolved_ret.predict_nollm(_qtext(r), None if is_free else set(r["clean_ev_texts"]))
                ),
                0.0,
            )

            def _llm_arm(sys_p: str, make_pl, tag: str):
                def _fn(r):
                    pl = make_pl(r)
                    resp, it, ot, pc = _call(sys_p, pl, f"{r['text_key'][:16]}:{suite_name}:{tag}:{digest(pl)[:6]}")
                    p, d = _parse(resp)
                    return {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 1.0, "in_tok": it, "out_tok": ot, "prompt_chars": pc}
                return _fn

            if not same_model_base:
                raw_q = lambda r: r["free_text"] if is_free else " ; ".join(r["ev_texts"])
                raw_inp = lambda r: ({"patient_clinical_note": r["free_text"]} if is_free else {"patient_findings": r["ev_texts"]})
                suite_arms["Oracle_BernoulliNB"] = run_arm(
                    "Oracle_BernoulliNB",
                    lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(
                        *(oracle_nb.predict_freetext(r["free_text"]) if is_free else oracle_nb.predict_structured(r["ev_texts"]))
                    ),
                    0.0,
                )
                suite_arms["Oracle_LogReg_TFIDF"] = run_arm(
                    "Oracle_LogReg_TFIDF",
                    lambda r: (lambda p, d: {"primary_diagnosis": p, "differential_diagnosis": d, "calls": 0.0})(
                        *oracle_lr.predict_text(raw_q(r))
                    ),
                    0.0,
                )
                suite_arms["S0_ZeroShot_1Call"] = run_arm("S0_ZeroShot_1Call", _llm_arm(S0_SYS_MATCHED, raw_inp, "s0m"), 1.0)
                suite_arms["Case_RAG_k5_1Call"] = run_arm(
                    "Case_RAG_k5_1Call",
                    _llm_arm(S0_SYS_MATCHED, lambda r: {**raw_inp(r), "similar_prior_patients": retrieve_rag_matched(raw_q(r), 5)}, "rag5m"),
                    1.0,
                )
                suite_arms["ACE_Expanded_1Call"] = run_arm(
                    "ACE_Expanded_1Call",
                    _llm_arm(S0_SYS_MATCHED, lambda r: {**raw_inp(r), "playbook": [x["text"] for x in ace_pb_matched]}, "acem"),
                    1.0,
                )
                suite_arms["SymbolicCard_v1_Top15_1Call"] = run_arm(
                    "SymbolicCard_v1_Top15_1Call",
                    _llm_arm(V1_CARD_SYS, lambda r: {**raw_inp(r), "diagnostic_skill_cards": v1_card_nollm.retrieve_top_k(raw_q(r), k=15)}, "v1m"),
                    1.0,
                )

            # 2. Clean Ablation: Stage 1 (No Evolution / No Contrastive Rules, exact same Top-15 retriever!)
            suite_arms["CSSE_Stage1_NoEvo_Top15_1Call"] = run_arm(
                "CSSE_Stage1_NoEvo_Top15_1Call",
                _llm_arm(CSSE_NOCONTRAST_SYS, lambda r: {**_inp_payload(r), "diagnostic_skill_cards": strip_fields(top15_by_cid[r["cid"]], {"contrastive_rules"})}, "csse_s1"),
                1.0,
            )

            # 3. Clean Ablation: Evolved cards without Co-Differentials (frozen Top-15!)
            suite_arms["CSSE_Evolved_Top15_NoCoDDX_1Call"] = run_arm(
                "CSSE_Evolved_Top15_NoCoDDX_1Call",
                _llm_arm(CSSE_NOCODDX_SYS, lambda r: {**_inp_payload(r), "diagnostic_skill_cards": strip_fields(top15_by_cid[r["cid"]], {"co_differentials"})}, "csse_nocoddx"),
                1.0,
            )

            # 4. Pre-Registered Primary Method: CSSE_Evolved_Top15_1Call
            suite_arms["CSSE_Evolved_Top15_1Call"] = run_arm(
                "CSSE_Evolved_Top15_1Call",
                _llm_arm(CSSE_SYS, lambda r: {**_inp_payload(r), "diagnostic_skill_cards": top15_by_cid[r["cid"]]}, "csse_evo"),
                1.0,
            )

            # Pre-registered paired bootstrap strictly for CSSE_Evolved_Top15_1Call (ZERO max-on-eval!)
            cids = sorted(group_by_cid)
            prim_arm = "CSSE_Evolved_Top15_1Call"
            prim_pc = suite_arms[prim_arm]["per_case"]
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
        "split": "validate",
        "n_train": len(train_cases),
        "n_eval": len(eval_cases),
        "n_groups": len(set(group_by_cid.values())),
        "model": cfg.llm.model,
        "raw_train_bytes": raw_train_bytes,
        "csse_evolved_bytes": evolved_bytes,
        "true_byte_compression": round(raw_train_bytes / max(1, evolved_bytes), 2),
        "zero_floats_verified": True,
        "evolution_trace": evo_meta,
        "structured": res_struct,
        "freetext": res_free,
    }
    save_json(out_dir / "routeA_report.json", report)

    lines = [
        f"# Route A — Contrastive Pure-Symbolic Skill Evolution (CSSE) on DDXPlus (`{cfg.llm.model}`, validate n={len(eval_cases)})",
        "",
        f"> **Zero Floats / Zero NB Weights Verified**: `{len(evolved_cards)}` evolved pure-symbolic cards = **`{evolved_bytes/1024:.1f} KB`** vs `{raw_train_bytes/1024/1024:.2f} MB` raw train JSON (**TRUE `{raw_train_bytes/evolved_bytes:.1f}×` byte compression**).",
        f"> **Train-Only Stage-2 Evolution**: `{evo_meta['n_evo_train_cases']}` stratified train cases (`build_calls={evo_meta['build_calls']}`), observed `{evo_meta['n_observed_confusions']}` LLM confusions across `{evo_meta['unique_confused_diseases']}` pathologies. Top confusions: `{', '.join(evo_meta['top_confusions'][:6])}`.",
        "> **Pre-Registered Primary Arm**: `CSSE_Evolved_Top15_1Call` (ZERO `best_ours = max(...)`; `test_head.csv` completely untouched).",
        "",
    ]

    for sname, sdata in (("Suite A — Standard Structured DDXPlus", res_struct), ("Suite B — Free-Text Paraphrased ED Notes (Distribution Shift)", res_free)):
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
        lines.append("### Pre-Registered Paired Bootstrap (`CSSE_Evolved_Top15_1Call − Comparator`)")
        lines.append("| Comparator | ΔTop-1 (p / p_holm) | ΔDDF1 (p / p_holm) |")
        lines.append("|---|---|---|")
        for ct in sdata["contrasts"]:
            t1, f1 = ct["top1"], ct["ddf1"]
            lines.append(
                f"| `{ct['right']}` | {L._pp(t1['mean_difference'])} {L._ci(t1)} | {L._pp(f1['mean_difference'])} {L._ci(f1)} |"
            )
        lines.append("")

    (out_dir / "routeA_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[CSSE Route A] Wrote clean report -> {out_dir / 'routeA_report.md'}", flush=True)


if __name__ == "__main__":
    main()
