"""Cross-domain, cross-lingual generalization benchmark runner for ArchSkill v4 (RSME).

Evaluates the EXACT same domain-agnostic RSME algorithm (LOO-OSL v2A + CDM-SP + OSP
+ Grounded Tiered Markdown Skill-Card Synthesis) on external English benchmarks:
  1. `eurlex`: LexGLUE EUR-LEX (ACL 2022) — EU Legal Legislation, 100 EuroVoc concepts (multi-label)
  2. `finer`:  FiNER-139 (`stalaei/finer_FinLoRA`) — US-GAAP Financial XBRL, 139 tags (ACE ICLR 2026 benchmark)

Compares 7 frozen-LLM arms under strict pre-reveal atomic `seal()` barriers:
  - zero_shot
  - expel          (Zhao et al., AAAI 2024)
  - faithful_ace   (Zhang et al., ICLR 2026)
  - reasoning_bank (Ouyang et al., Google 2025)
  - case_rag_5     (full O(N) raw-case memory)
  - archskill_v2   (same skill cards, v2 EB-DAMR-4 routing, flat prompt)
  - archskill_v4   (RSME: CDM-SP + OSP + NNLS + Grounded Tiered Markdown Cards)
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (SRC, SRC / "rskill" / "methods"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from archskill_scaling import SEED
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import V4Config
from rskill.s2 import engine
from rskill.s4.general_baselines import (
    GeneralExpeL,
    GeneralFaithfulACE,
    GeneralReasoningBank,
    build_case_rag_prompt,
    build_zero_shot_prompt,
)
from rskill.s4.general_rsme import (
    GeneralCase,
    GeneralIncrementalV2,
    build_deterministic_fallback_card,
    build_general_card_induction_prompt,
    build_general_node,
    build_general_v4_reader_prompt,
    canonicalize_predicted_labels,
    compile_general_v4_router,
    paired_bootstrap_ci,
    render_general_card_markdown,
    route_knn_vote,
    route_v2_eb_damr,
    score_multilabel,
    score_singlelabel,
)

DATA_DIR = ROOT / "data" / "external"
OUT_ROOT = ROOT / "runs" / "scaling_v4" / "v4_4_generalization"


def _atomic_write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # Reread and verify sha256
    reread = path.read_bytes()
    sha = hashlib.sha256(reread).hexdigest()
    assert sha == hashlib.sha256(raw).hexdigest(), f"seal verification failed for {path}"
    return sha


def _text_hash(s: str) -> str:
    return hashlib.sha256(" ".join(s.lower().split())[:600].encode("utf-8")).hexdigest()


def _holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank_i, orig_i in enumerate(order):
        val = min(1.0, float(pvals[orig_i]) * float(m - rank_i))
        running = max(running, val)
        adj[orig_i] = round(running, 6)
    return adj


def load_benchmark(name: str, *, max_train: int, n_zero_eval: int, seed: int = SEED) -> dict[str, Any]:
    """Load, verify, and strictly deduplicate train vs official test split."""
    rng = np.random.default_rng(seed)
    if name == "eurlex":
        meta = json.loads((DATA_DIR / "eurlex_labels.json").read_text(encoding="utf-8"))
        id2name = {int(k): str(v) for k, v in meta["id2name"].items()}
        valid_vocab = [id2name[i] for i in sorted(id2name)]

        df_tr = pd.read_parquet(DATA_DIR / "eurlex_train.parquet")
        df_te = pd.read_parquet(DATA_DIR / "eurlex_test.parquet")

        te_idx = rng.permutation(len(df_te))[:n_zero_eval]
        test_cases: list[GeneralCase] = []
        test_hashes: set[str] = set()
        for k, i in enumerate(te_idx):
            row = df_te.iloc[int(i)]
            txt = str(row["text"])
            labs = tuple(id2name[int(c)] for c in row["labels"] if int(c) in id2name)
            if not labs:
                continue
            test_hashes.add(_text_hash(txt))
            test_cases.append(GeneralCase(cid=f"eurlex_te_{int(i)}", text=txt, labels=labs, split="test"))

        tr_idx = rng.permutation(len(df_tr))
        train_cases: list[GeneralCase] = []
        for i in tr_idx:
            row = df_tr.iloc[int(i)]
            txt = str(row["text"])
            if _text_hash(txt) in test_hashes:
                continue
            labs = tuple(id2name[int(c)] for c in row["labels"] if int(c) in id2name)
            if not labs:
                continue
            train_cases.append(GeneralCase(cid=f"eurlex_tr_{int(i)}", text=txt, labels=labs, split="train"))
            if len(train_cases) >= max_train:
                break

        return {
            "name": "eurlex",
            "domain_name": "EU Legal Legislation (EuroVoc Taxonomy)",
            "task_type": "multi_label",
            "target_k": 5,
            "valid_vocab": valid_vocab,
            "train": train_cases,
            "test": test_cases,
            "checkpoints": [500, 2000, 6000, len(train_cases)],
            "policy": PolicyV2(),
            "n0": 500,
        }

    if name == "finer":
        df_tr = pd.read_parquet(DATA_DIR / "finer_train.parquet")
        df_te = pd.read_parquet(DATA_DIR / "finer_test.parquet")
        valid_vocab = sorted(set(df_tr["target"].astype(str).unique()) | set(df_te["target"].astype(str).unique()))

        te_idx = rng.permutation(len(df_te))[:n_zero_eval]
        test_cases = []
        test_hashes = set()
        for i in te_idx:
            row = df_te.iloc[int(i)]
            txt = str(row["context"])
            lab = str(row["target"]).strip()
            test_hashes.add(_text_hash(txt))
            test_cases.append(GeneralCase(cid=f"finer_te_{int(i)}", text=txt, labels=(lab,), split="test"))

        tr_idx = rng.permutation(len(df_tr))
        train_cases = []
        for i in tr_idx:
            row = df_tr.iloc[int(i)]
            txt = str(row["context"])
            if _text_hash(txt) in test_hashes:
                continue
            lab = str(row["target"]).strip()
            train_cases.append(GeneralCase(cid=f"finer_tr_{int(i)}", text=txt, labels=(lab,), split="train"))
            if len(train_cases) >= max_train:
                break

        return {
            "name": "finer",
            "domain_name": "US-GAAP Financial Accounting (FiNER-139 XBRL)",
            "task_type": "single_label",
            "target_k": 1,
            "valid_vocab": valid_vocab,
            "train": train_cases,
            "test": test_cases,
            "checkpoints": [500, 2000, 6000, len(train_cases)],
            "policy": PolicyV2(),
            "n0": 500,
        }

    if name == "ddxplus":
        ddx_dir = DATA_DIR / "ddxplus"
        evs = json.loads((ddx_dir / "release_evidences.json").read_text(encoding="utf-8"))
        conds = json.loads((ddx_dir / "release_conditions.json").read_text(encoding="utf-8"))
        valid_vocab = sorted(str(k) for k in conds.keys())

        def _render_patient(row) -> str:
            age = int(row["AGE"])
            sex = "Female" if str(row["SEX"]).strip().upper() == "F" else "Male"
            init_e = str(row["INITIAL_EVIDENCE"]).strip()
            ev_list = ast.literal_eval(str(row["EVIDENCES"]))
            grouped: dict[str, list[str]] = {}
            for tok in ev_list:
                if "_@_" in tok:
                    code, val = tok.split("_@_", 1)
                    grouped.setdefault(code, []).append(val)
                else:
                    grouped.setdefault(tok, [])
            chief = evs.get(init_e, {}).get("question_en", init_e)
            syms, ants = [], []
            for code, vals in grouped.items():
                meta = evs.get(code)
                if not meta:
                    continue
                q = str(meta.get("question_en", code)).rstrip("?").strip()
                if vals:
                    vm = meta.get("value_meaning", {})
                    v_str = ", ".join(
                        vm.get(v, {}).get("en", v) if isinstance(vm.get(v), dict) else str(v)
                        for v in vals
                    )
                    entry = f"{q}: {v_str}"
                else:
                    entry = f"{q}: Yes"
                if meta.get("is_antecedent"):
                    ants.append(entry)
                else:
                    syms.append(entry)
            lines = [f"Patient: {age}-year-old {sex}.", f"Chief complaint: {chief}"]
            if syms:
                lines.append("Symptoms: " + "; ".join(syms) + ".")
            if ants:
                lines.append("Medical history / antecedents: " + "; ".join(ants) + ".")
            return "\n".join(lines)

        def _extract_ddx(row) -> tuple[str, ...]:
            ddx = ast.literal_eval(str(row["DIFFERENTIAL_DIAGNOSIS"]))
            labs = [str(item[0]).strip() for item in ddx if item and str(item[0]).strip()]
            prim = str(row["PATHOLOGY"]).strip()
            if prim and prim not in labs:
                labs.insert(0, prim)
            return tuple(dict.fromkeys(labs))

        df_tr = pd.read_csv(ddx_dir / "ddxplus_train_head.csv")
        df_te = pd.read_csv(ddx_dir / "ddxplus_test_head.csv")

        te_idx = rng.permutation(len(df_te))[:n_zero_eval]
        test_cases = []
        test_hashes = set()
        for i in te_idx:
            row = df_te.iloc[int(i)]
            txt = _render_patient(row)
            labs = _extract_ddx(row)
            if not labs:
                continue
            test_hashes.add(_text_hash(txt))
            test_cases.append(GeneralCase(cid=f"ddx_te_{int(i)}", text=txt, labels=labs, split="test"))

        tr_idx = rng.permutation(len(df_tr))
        train_cases = []
        for i in tr_idx:
            row = df_tr.iloc[int(i)]
            txt = _render_patient(row)
            if _text_hash(txt) in test_hashes:
                continue
            labs = _extract_ddx(row)
            if not labs:
                continue
            train_cases.append(GeneralCase(cid=f"ddx_tr_{int(i)}", text=txt, labels=labs, split="train"))
            if len(train_cases) >= max_train:
                break

        return {
            "name": "ddxplus",
            "domain_name": "Western Clinical Differential Diagnosis (DDXPlus)",
            "task_type": "multi_label",
            "target_k": 8,
            "valid_vocab": valid_vocab,
            "train": train_cases,
            "test": test_cases,
            "checkpoints": [500, 2000, 6000, len(train_cases)],
            "policy": PolicyV2(),
            "n0": 500,
        }

    if name == "aegis2":
        aegis_dir = DATA_DIR / "aegis2"
        df_tr = pd.read_parquet(aegis_dir / "aegis2_train.parquet")
        df_te = pd.read_parquet(aegis_dir / "aegis2_test.parquet")
        dtr = df_tr[df_tr["response"].notna() & (df_tr["response"].astype(str).str.len() > 5)].reset_index(drop=True)
        dte = df_te[df_te["response"].notna() & (df_te["response"].astype(str).str.len() > 5)].reset_index(drop=True)

        def _parse_aegis(row) -> tuple[str, ...]:
            rl = str(row["response_label"] or "").strip().lower()
            vc = str(row["violated_categories"] or "").strip()
            cats = [x.strip() for x in vc.split(",") if x.strip() and x.strip().lower() not in ("none", "nan")]
            if rl == "unsafe":
                return tuple(dict.fromkeys(cats)) if cats else ("Needs Caution",)
            return ("SAFE",)

        def _render_aegis(row) -> str:
            return f"USER PROMPT: {str(row['prompt']).strip()}\nASSISTANT RESPONSE: {str(row['response']).strip()}"

        cnt_tr = Counter(l for _, r in dtr.iterrows() for l in _parse_aegis(r))
        valid_vocab = [k for k, v in cnt_tr.most_common() if v >= 20]
        vset = set(valid_vocab)

        te_idx = rng.permutation(len(dte))[:n_zero_eval]
        test_cases = []
        test_hashes = set()
        for i in te_idx:
            row = dte.iloc[int(i)]
            txt = _render_aegis(row)
            labs = tuple(l for l in _parse_aegis(row) if l in vset) or ("Needs Caution",)
            test_hashes.add(_text_hash(txt))
            test_cases.append(GeneralCase(cid=f"aegis2_te_{int(i)}", text=txt, labels=labs, split="test"))

        tr_idx = rng.permutation(len(dtr))
        train_cases = []
        for i in tr_idx:
            row = dtr.iloc[int(i)]
            txt = _render_aegis(row)
            if _text_hash(txt) in test_hashes:
                continue
            labs = tuple(l for l in _parse_aegis(row) if l in vset)
            if not labs:
                continue
            train_cases.append(GeneralCase(cid=f"aegis2_tr_{int(i)}", text=txt, labels=labs, split="train"))
            if len(train_cases) >= max_train:
                break

        return {
            "name": "aegis2",
            "domain_name": "AI Content Safety & Policy Governance (NVIDIA Aegis 2.0)",
            "task_type": "multi_label",
            "target_k": 2,
            "valid_vocab": valid_vocab,
            "train": train_cases,
            "test": test_cases,
            "checkpoints": [500, 2000, 6000, len(train_cases)],
            "policy": PolicyV2(),
            "n0": 500,
        }

    if name == "chemprot":
        cp_dir = DATA_DIR / "chemprot"
        eval_groups = {
            "CPR:3": "UPREGULATOR",
            "CPR:4": "DOWNREGULATOR",
            "CPR:5": "AGONIST",
            "CPR:6": "ANTAGONIST",
            "CPR:9": "SUBSTRATE",
        }
        valid_vocab = sorted(eval_groups.values())

        def _extract_cp(df: pd.DataFrame, split: str) -> list[GeneralCase]:
            out_cases: list[GeneralCase] = []
            for _, row in df.iterrows():
                pmid = str(row["pmid"])
                txt = str(row["text"])
                ents = row["entities"]
                rels = row["relations"]
                emap = {
                    str(eid): (str(et), int(of[0]), int(of[1]), str(ex))
                    for eid, et, of, ex in zip(ents["id"], ents["type"], ents["offsets"], ents["text"])
                }
                for idx_r, (rt, a1, a2) in enumerate(zip(rels["type"], rels["arg1"], rels["arg2"])):
                    rt_s = str(rt)
                    if rt_s not in eval_groups or str(a1) not in emap or str(a2) not in emap:
                        continue
                    e1, e2 = emap[str(a1)], emap[str(a2)]
                    spans = sorted(
                        [(e1[1], e1[2], f"[CHEM: {e1[3]}]"), (e2[1], e2[2], f"[GENE: {e2[3]}]")],
                        reverse=True,
                    )
                    seg = txt
                    for s, e, rep in spans:
                        seg = seg[:s] + rep + seg[e:]
                    marked = f"Target Chemical: {e1[3]} | Target Gene/Protein: {e2[3]}\nAbstract: {seg}"
                    out_cases.append(GeneralCase(cid=f"cp_{split}_{pmid}_{idx_r}", text=marked, labels=(eval_groups[rt_s],), split=split))
            return out_cases

        te_pool = _extract_cp(pd.read_parquet(cp_dir / "chemprot_test.parquet"), "test")
        tr_pool = (
            _extract_cp(pd.read_parquet(cp_dir / "chemprot_train.parquet"), "train")
            + _extract_cp(pd.read_parquet(cp_dir / "chemprot_val.parquet"), "train")
        )

        te_idx = rng.permutation(len(te_pool))[:n_zero_eval]
        test_cases = [te_pool[int(i)] for i in te_idx]
        test_hashes = {_text_hash(c.text) for c in test_cases}

        tr_idx = rng.permutation(len(tr_pool))
        train_cases = []
        for i in tr_idx:
            c = tr_pool[int(i)]
            if _text_hash(c.text) in test_hashes:
                continue
            train_cases.append(c)
            if len(train_cases) >= max_train:
                break

        ckpts = [c for c in (500, 2000, 4000) if c < len(train_cases)] + [len(train_cases)]
        return {
            "name": "chemprot",
            "domain_name": "Biomedical Chemical-Protein Directional Interaction (BioCreative VI ChemProt)",
            "task_type": "single_label",
            "target_k": 1,
            "valid_vocab": valid_vocab,
            "train": train_cases,
            "test": test_cases,
            "checkpoints": ckpts,
            "policy": PolicyV2(),
            "n0": 500,
        }

    raise ValueError(f"Unknown benchmark: {name}")


def run_parallel_llm(
    client,
    items: Sequence[tuple[str, str]],
    *,
    tag: str,
    workers: int = 32,
    max_tokens: int = 380,
) -> dict[str, dict[str, Any]]:
    """Run (cid, prompt) pairs in parallel via client.chat_json with clean retry & telemetry."""
    results: dict[str, dict[str, Any]] = {}
    t0 = time.time()

    def _one(pair: tuple[str, str]) -> tuple[str, dict[str, Any]]:
        cid, prompt = pair
        last_err = ""
        for attempt in range(3):
            try:
                res = client.chat_json(
                    [{"role": "user", "content": prompt}],
                    task=tag,
                    sample_id=f"{tag}_{cid}_a{attempt}",
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                parsed = getattr(res, "data", None)
                if not isinstance(parsed, dict) or not parsed:
                    parsed = getattr(res, "parsed", None)
                if (not isinstance(parsed, dict) or not parsed) and isinstance(res, dict):
                    parsed = res.get("data") or res.get("parsed") or res
                if isinstance(parsed, dict) and parsed:
                    return cid, {"ok": True, "parsed": parsed, "attempts": attempt + 1}
                last_err = str(getattr(res, "error", "") or "empty_data")[:120]
            except Exception as e:
                last_err = str(e)[:120]
        return cid, {"ok": False, "parsed": {}, "error": last_err}

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, out in ex.map(_one, items):
            results[cid] = out
            done += 1
            if done % 50 == 0 or done == len(items):
                ok_n = sum(1 for v in results.values() if v.get("ok"))
                print(f"  [{tag}] {done}/{len(items)} (ok={ok_n}, elapsed={time.time()-t0:.1f}s)", flush=True)
    return results


def run_benchmark(
    bench_name: str,
    *,
    max_train: int = 12000,
    n_zero_eval: int = 1000,
    n_llm_eval: int = 300,
    n_verbal_adapt: int = 160,
    workers: int = 32,
    zero_api_only: bool = False,
) -> dict[str, Any]:
    out_dir = OUT_ROOT / bench_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==================== [{bench_name.upper()}] ====================", flush=True)

    spec = load_benchmark(bench_name, max_train=max_train, n_zero_eval=n_zero_eval)
    train_cases: list[GeneralCase] = spec["train"]
    test_cases: list[GeneralCase] = spec["test"]
    valid_vocab: list[str] = spec["valid_vocab"]
    task_type: str = spec["task_type"]
    target_k: int = spec["target_k"]
    domain_name: str = spec["domain_name"]
    checkpoints: list[int] = sorted(set(c for c in spec["checkpoints"] if c <= len(train_cases)))

    print(
        f"[{bench_name}] Loaded train={len(train_cases)}, test={len(test_cases)}, vocab={len(valid_vocab)}, task={task_type}",
        flush=True,
    )

    # Core label definition for multi-label Tail-F1 (train freq >= 20% in full stream)
    tr_freq = Counter(lab for c in train_cases for lab in c.labels)
    core_labels = frozenset(k for k, v in tr_freq.items() if v / max(1, len(train_cases)) >= 0.20)
    print(f"[{bench_name}] Core labels (>=20% freq): {len(core_labels)} -> {sorted(core_labels)[:6]}", flush=True)

    # ------------------------------------------------------------------
    # PART A: Zero-API Monotonic Scaling Curve (N = 500 -> 2K -> 6K -> 12K)
    # ------------------------------------------------------------------
    stream = GeneralIncrementalV2(n0=spec["n0"], k=30, policy=spec["policy"])
    q_texts_zero = [c.text for c in test_cases]
    golds_zero = [c.labels for c in test_cases]
    eval_k_zero = target_k if task_type == "multi_label" else 2

    scaling_path = out_dir / "zero_api_scaling.json"
    cached_scaling: list[dict[str, Any]] | None = None
    if (not zero_api_only) and scaling_path.exists():
        cached_scaling = json.loads(scaling_path.read_text(encoding="utf-8")).get("scaling")
        if cached_scaling and cached_scaling[-1].get("n") == checkpoints[-1]:
            print(f"  [ZERO-API] Reusing cached scaling curve ({len(cached_scaling)} ckpts); advancing stream & compiling final N={checkpoints[-1]} only.", flush=True)
        else:
            cached_scaling = None

    scaling_curve: list[dict[str, Any]] = []
    cur = 0
    final_node = None
    final_v4_router = None
    final_v4_out = None
    final_v2_out = None
    final_knn5_out = None

    for ckpt in checkpoints:
        t0 = time.time()
        for case in train_cases[cur:ckpt]:
            stream.observe(case.text, case.labels, "train")
        cur = ckpt
        stream.flush_pool()
        if cached_scaling is not None and ckpt != checkpoints[-1]:
            continue
        audit = stream.audit()
        node = build_general_node(stream, q_texts_zero)

        r_v4_osp = compile_general_v4_router(node, stream.cards, V4Config(use_osp=True))
        out_osp = r_v4_osp.route(node.q, top_k_labels=eval_k_zero, measure_timing=(ckpt == checkpoints[-1]))

        r_v4_top2 = compile_general_v4_router(node, stream.cards, V4Config(use_osp=False))
        out_top2 = r_v4_top2.route(node.q, top_k_labels=eval_k_zero)

        out_v2 = route_v2_eb_damr(node, stream.cards, top_k_labels=eval_k_zero)
        out_rag5 = route_knn_vote(node, k=5, top_k_labels=eval_k_zero)
        out_knn10 = route_knn_vote(node, k=10, top_k_labels=eval_k_zero)

        def _score_any(preds):
            if task_type == "single_label":
                sc = score_singlelabel(preds, golds_zero)
                return {k: v for k, v in sc.items() if k != "per_case"}, sc["per_case"]
            sc = score_multilabel(preds, golds_zero, core_labels=core_labels, eval_k=5)
            return {k: v for k, v in sc.items() if k != "per_case"}, sc["per_case"]

        m_osp, pc_osp = _score_any(out_osp["pred_labels"])
        m_top2, pc_top2 = _score_any(out_top2["pred_labels"])
        m_v2, pc_v2 = _score_any(out_v2["pred_labels"])
        m_rag5, pc_rag5 = _score_any(out_rag5["pred_labels"])
        m_knn10, pc_knn10 = _score_any(out_knn10["pred_labels"])

        entry = {
            "n": ckpt,
            "audit": audit,
            "elapsed_s": round(time.time() - t0, 2),
            "v4_cdm_osp": m_osp,
            "v4_cdm_top2": m_top2,
            "v2_eb_damr_4": m_v2,
            "case_rag_5_vote": m_rag5,
            "knn_10": m_knn10,
        }
        if ckpt == checkpoints[-1]:
            entry["v4_timing"] = out_osp["timing"]
            pk = "acc@1" if task_type == "single_label" else "sample_f1"
            entry["paired_ci_v4_vs_v2"] = paired_bootstrap_ci([x[pk] for x in pc_osp], [x[pk] for x in pc_v2])
            entry["paired_ci_v4_vs_rag5"] = paired_bootstrap_ci([x[pk] for x in pc_osp], [x[pk] for x in pc_rag5])
            final_node = node
            final_v4_router = r_v4_osp
            final_v4_out = out_osp
            final_v2_out = out_v2
            final_knn5_out = out_rag5

        scaling_curve.append(entry)
        pk = "acc@1" if task_type == "single_label" else "micro_f1"
        pk2 = "recall@2" if task_type == "single_label" else "tail_f1"
        print(
            f"  [ZERO-API N={ckpt:5d} C={audit['cards']:3d} ({audit['compression_ratio']:5.1f}x)] "
            f"v4_osp={m_osp[pk]:.2f}/{m_osp[pk2]:.2f} | v4_top2={m_top2[pk]:.2f} | "
            f"v2={m_v2[pk]:.2f}/{m_v2[pk2]:.2f} | rag5={m_rag5[pk]:.2f} | knn10={m_knn10[pk]:.2f} ({entry['elapsed_s']}s)",
            flush=True,
        )

    if cached_scaling is not None:
        scaling_curve = cached_scaling
    else:
        _atomic_write_json(scaling_path, {"benchmark": bench_name, "scaling": scaling_curve})
    if zero_api_only:
        return {"benchmark": bench_name, "scaling": scaling_curve}

    assert final_node is not None and final_v4_router is not None
    assert final_v4_out is not None and final_v2_out is not None and final_knn5_out is not None

    # ------------------------------------------------------------------
    # PART B: Real Frozen-LLM 7-Arm Head-to-Head Evaluation (n_llm_eval=300)
    # ------------------------------------------------------------------
    client, _ctrl = engine.make_workbuddy_client(
        cache_path=out_dir / f"llm_cache_{bench_name}.sqlite",
        workers=workers,
        max_tokens=768,
    )

    # B.1 Induce human-readable English Markdown Skill Cards from training stream ONLY
    cards_path = out_dir / "induced_cards.json"
    if cards_path.exists():
        cards_by_uid = {int(c["uid"]): c for c in json.loads(cards_path.read_text(encoding="utf-8"))}
        print(f"  [CARDS] Loaded {len(cards_by_uid)} cached Markdown Skill Cards.", flush=True)
    else:
        ind_items = [
            (
                str(card.uid),
                build_general_card_induction_prompt(
                    card=card,
                    card_idx=ci,
                    stream=stream,
                    router=final_v4_router,
                    domain_name=domain_name,
                    task_type=task_type,
                ),
            )
            for ci, card in enumerate(stream.cards)
        ]
        print(f"  [CARDS] Inducing {len(ind_items)} Markdown Skill Cards via DeepSeek-V4.1-Flash...", flush=True)
        ind_res = run_parallel_llm(client, ind_items, tag=f"{bench_name}_induce", workers=workers, max_tokens=950)
        cards_list = []
        for ci, card in enumerate(stream.cards):
            fb = build_deterministic_fallback_card(card, ci, final_v4_router)
            res = ind_res.get(str(card.uid), {})
            if res.get("ok") and isinstance(res.get("parsed"), dict):
                p = res["parsed"]
                for k in ("title", "routing_summary", "indications", "differential_boundaries", "decision_rationale", "conditional_rules", "common_pitfalls"):
                    if p.get(k):
                        fb[k] = p[k]
            cards_list.append(fb)
        _atomic_write_json(cards_path, cards_list)
        cards_by_uid = {int(c["uid"]): c for c in cards_list}
        print(f"  [CARDS] Saved {len(cards_by_uid)} induced Markdown Skill Cards.", flush=True)

    # Export 3 human-readable sample Markdown Skill Cards for paper appendix / expert audit
    top_cards = sorted(stream.cards, key=lambda c: -len(c.ids))[:3]
    sample_md = [f"# Sample Induced Markdown Skill Cards — {domain_name}\n"]
    for c in top_cards:
        sample_md.append(render_general_card_markdown(cards_by_uid[int(c.uid)], tiered=True))
        sample_md.append("\n---\n")
    (out_dir / "sample_cards_md.md").write_text("\n".join(sample_md), encoding="utf-8")

    # B.2 Online training of verbal memory baselines (Faithful ACE, ExpeL, ReasoningBank)
    adapt_cases = train_cases[:n_verbal_adapt]
    baseline_train_stats: dict[str, Any] = {
        "archskill_v4": {"train_cases_digested": len(train_cases), "train_llm_calls": len(stream.cards), "memory_items": len(stream.cards)},
        "case_rag_5": {"train_cases_digested": len(train_cases), "train_llm_calls": 0, "memory_items": len(train_cases)},
        "zero_shot": {"train_cases_digested": 0, "train_llm_calls": 0, "memory_items": 0},
    }

    # Faithful ACE
    ace_state_p = out_dir / "ace_state.json"
    ace = GeneralFaithfulACE(valid_vocab=valid_vocab, domain_name=domain_name, task_type=task_type, target_k=target_k)
    if ace_state_p.exists():
        st = json.loads(ace_state_p.read_text(encoding="utf-8"))
        ace.bullets = st["bullets"]
        ace.train_calls = st["stats"]["train_calls"]
        baseline_train_stats["faithful_ace"] = st["stats"]
        print(f"  [ACE] Loaded cached playbook ({len(ace.bullets)} bullets).", flush=True)
    else:
        print(f"  [ACE] Adapting Faithful ACE over {len(adapt_cases)} training cases...", flush=True)
        st = ace.fit_online_minibatch(client, adapt_cases, batch_size=16, workers=min(16, workers))
        st["train_cases_digested"] = len(adapt_cases)
        st["memory_items"] = len(ace.bullets)
        _atomic_write_json(ace_state_p, {"bullets": ace.bullets, "stats": st})
        baseline_train_stats["faithful_ace"] = st
        print(f"  [ACE] Done: {st}", flush=True)

    # ExpeL
    expel_state_p = out_dir / "expel_state.json"
    expel = GeneralExpeL(valid_vocab=valid_vocab, domain_name=domain_name, task_type=task_type, target_k=target_k)
    if expel_state_p.exists():
        st = json.loads(expel_state_p.read_text(encoding="utf-8"))
        expel.insights = st["insights"]
        expel.train_calls = st["stats"]["train_calls"]
        baseline_train_stats["expel"] = st["stats"]
        print(f"  [ExpeL] Loaded cached insights ({len(expel.insights)} insights).", flush=True)
    else:
        print(f"  [ExpeL] Adapting ExpeL over {len(adapt_cases)} training cases...", flush=True)
        st = expel.fit_online_minibatch(client, adapt_cases, batch_size=16, workers=min(16, workers))
        st["train_cases_digested"] = len(adapt_cases)
        st["memory_items"] = len(expel.insights) + len(train_cases)
        _atomic_write_json(expel_state_p, {"insights": expel.insights, "stats": st})
        baseline_train_stats["expel"] = st
        print(f"  [ExpeL] Done: {st}", flush=True)

    # ReasoningBank
    rb_state_p = out_dir / "rb_state.json"
    rb = GeneralReasoningBank(valid_vocab=valid_vocab, domain_name=domain_name, task_type=task_type, target_k=target_k)
    if rb_state_p.exists():
        st = json.loads(rb_state_p.read_text(encoding="utf-8"))
        rb.items = st["items"]
        rb._dirty = True
        rb.train_calls = st["stats"]["train_calls"]
        baseline_train_stats["reasoning_bank"] = st["stats"]
        print(f"  [ReasoningBank] Loaded cached bank ({len(rb.items)} items).", flush=True)
    else:
        print(f"  [ReasoningBank] Adapting ReasoningBank over {len(adapt_cases)} training cases...", flush=True)
        st = rb.fit_online_minibatch(client, adapt_cases, batch_size=16, workers=min(16, workers))
        st["train_cases_digested"] = len(adapt_cases)
        st["memory_items"] = len(rb.items)
        _atomic_write_json(rb_state_p, {"items": rb.items, "stats": st})
        baseline_train_stats["reasoning_bank"] = st
        print(f"  [ReasoningBank] Done: {st}", flush=True)

    # B.3 Pre-reveal evaluation of ALL 7 arms on the same n_llm_eval test cases
    eval_cases = test_cases[:n_llm_eval]
    eval_golds = [c.labels for c in eval_cases]

    arm_prompts: dict[str, list[tuple[str, str]]] = {
        "zero_shot": [],
        "faithful_ace": [],
        "reasoning_bank": [],
        "expel": [],
        "case_rag_5": [],
        "archskill_v2": [],
        "archskill_v4": [],
    }
    for i, case in enumerate(eval_cases):
        arm_prompts["zero_shot"].append((
            case.cid,
            build_zero_shot_prompt(
                query_text=case.text,
                valid_vocab=valid_vocab,
                domain_name=domain_name,
                task_type=task_type,
                target_k=target_k,
            ),
        ))
        arm_prompts["faithful_ace"].append((case.cid, ace.build_prompt(case.text)))
        arm_prompts["reasoning_bank"].append((case.cid, rb.build_prompt(case.text)))

        nbrs = [(stream.texts[int(j)], stream.labels[int(j)]) for j in final_knn5_out["neighbor_indices"][i]]
        arm_prompts["expel"].append((case.cid, expel.build_prompt(case.text, nbrs)))
        arm_prompts["case_rag_5"].append((
            case.cid,
            build_case_rag_prompt(
                query_text=case.text,
                neighbors=nbrs,
                valid_vocab=valid_vocab,
                domain_name=domain_name,
                task_type=task_type,
                target_k=target_k,
            ),
        ))

        # Single-label pure cards and compact-taxonomy multi-label cards (<=25 labels, e.g. Aegis 2.0)
        # include the official catalog for exact canonical boundary fallback; high-cardinality
        # multi-label cards (EUR-LEX 100, DDXPlus 49) supply grounded neighborhoods directly.
        card_vocab = valid_vocab if (task_type == "single_label" or len(valid_vocab) <= 25) else ()

        c2_0, c2_1 = int(final_v2_out["indices"][i, 0]), int(final_v2_out["indices"][i, 1])
        arm_prompts["archskill_v2"].append((
            case.cid,
            build_general_v4_reader_prompt(
                query_text=case.text,
                selected_cards=[cards_by_uid[int(stream.cards[c2_0].uid)], cards_by_uid[int(stream.cards[c2_1].uid)]],
                norm_weights=final_v2_out["norm_weights"][i],
                mode="complementary_dual",
                domain_name=domain_name,
                task_type=task_type,
                target_k=target_k,
                valid_vocab=card_vocab,
                tiered=False,
            ),
        ))

        c4_0, c4_1 = int(final_v4_out["indices"][i, 0]), int(final_v4_out["indices"][i, 1])
        arm_prompts["archskill_v4"].append((
            case.cid,
            build_general_v4_reader_prompt(
                query_text=case.text,
                selected_cards=[cards_by_uid[int(stream.cards[c4_0].uid)], cards_by_uid[int(stream.cards[c4_1].uid)]],
                norm_weights=final_v4_out["norm_weights"][i],
                mode=final_v4_out["modes"][i],
                domain_name=domain_name,
                task_type=task_type,
                target_k=target_k,
                valid_vocab=card_vocab,
                tiered=True,
            ),
        ))

    # Execute & SEAL each arm strictly BEFORE scoring against eval_golds!
    sealed_preds: dict[str, list[list[str]]] = {}
    sealed_shas: dict[str, str] = {}
    prompt_chars: dict[str, float] = {}
    for arm_name, items in arm_prompts.items():
        prompt_chars[arm_name] = round(float(np.mean([len(p) for _, p in items])), 1)
        seal_path = out_dir / f"{arm_name}_sealed.json"
        if seal_path.exists():
            data = json.loads(seal_path.read_text(encoding="utf-8"))
            sha = hashlib.sha256(seal_path.read_bytes()).hexdigest()
            print(f"  [SEALED] Loaded {arm_name}: {len(data['records'])} cases (sha={sha[:12]})", flush=True)
        else:
            raw = run_parallel_llm(client, items, tag=f"{bench_name}_{arm_name}", workers=workers, max_tokens=450)
            recs = []
            for cid, _ in items:
                r = raw[cid]
                labs = canonicalize_predicted_labels(
                    r.get("parsed", {}).get("labels", []),
                    valid_vocab,
                    max_labels=max(12, target_k + 8),
                )
                recs.append({
                    "cid": cid,
                    "ok": bool(r.get("ok")),
                    "labels": labs,
                    "reasoning": str(r.get("parsed", {}).get("reasoning", ""))[:240],
                })
            data = {"benchmark": bench_name, "arm": arm_name, "n": len(recs), "records": recs}
            sha = _atomic_write_json(seal_path, data)
            print(f"  [SEALED] Wrote {arm_name}: {len(recs)} cases (sha={sha[:12]})", flush=True)
        sealed_shas[arm_name] = sha
        sealed_preds[arm_name] = [r["labels"] for r in data["records"]]

    # Post-seal scoring & paired significance testing
    arm_metrics: dict[str, dict[str, Any]] = {}
    arm_per_case: dict[str, list[dict[str, float]]] = {}
    for arm_name, preds in sealed_preds.items():
        if task_type == "single_label":
            sc = score_singlelabel(preds, eval_golds)
        else:
            sc = score_multilabel(preds, eval_golds, core_labels=core_labels, eval_k=5)
        arm_per_case[arm_name] = sc.pop("per_case")
        sc["avg_prompt_chars"] = prompt_chars[arm_name]
        sc["sha256"] = sealed_shas[arm_name][:12]
        arm_metrics[arm_name] = sc

    primary_k = "acc@1" if task_type == "single_label" else "sample_f1"
    comps = {}
    comp_keys = ["zero_shot", "faithful_ace", "reasoning_bank", "expel", "case_rag_5", "archskill_v2"]
    raw_ps = []
    for base in comp_keys:
        ci = paired_bootstrap_ci(
            [x[primary_k] for x in arm_per_case["archskill_v4"]],
            [x[primary_k] for x in arm_per_case[base]],
        )
        comps[f"v4_vs_{base}"] = ci
        raw_ps.append(ci["p_value"])
    holmed = _holm_bonferroni(raw_ps)
    for base, ph in zip(comp_keys, holmed):
        comps[f"v4_vs_{base}"]["p_holm"] = ph

    summary = {
        "benchmark": bench_name,
        "domain_name": domain_name,
        "task_type": task_type,
        "n_train": len(train_cases),
        "n_zero_eval": len(test_cases),
        "n_llm_eval": len(eval_cases),
        "n_verbal_adapt": len(adapt_cases),
        "vocab_size": len(valid_vocab),
        "n_core_labels": len(core_labels),
        "train_stats": baseline_train_stats,
        "zero_api_scaling": scaling_curve,
        "llm_arms": arm_metrics,
        "v4_paired_comparisons": comps,
    }
    _atomic_write_json(out_dir / "summary_generalization.json", summary)

    # Write concise human-readable markdown report
    lines = [
        f"# ArchSkill v4 (RSME) Cross-Domain Generalization Report: {domain_name}",
        "",
        f"- **Dataset**: `{bench_name}` (`{task_type}`, vocab={len(valid_vocab)}, train stream={len(train_cases)}, LLM eval={len(eval_cases)}, zero-API eval={len(test_cases)})",
        f"- **Skill Library Compression**: `{len(train_cases)}` train cases -> `{len(stream.cards)}` Markdown Skill Cards (**{len(train_cases)/max(1,len(stream.cards)):.1f}x compression**, 0 raw cases at inference)",
        "",
        "## 1. Zero-API Monotonic Scaling Curve",
        "",
    ]
    if task_type == "single_label":
        lines.append("| Stream N | Cards C | Comp | v4 CDM+OSP Acc@1 | v4 Top-2 Acc@1 | v2 EB-DAMR Acc@1 | Case-RAG-5 Vote | kNN-10 | v4 Recall@2 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in scaling_curve:
            lines.append(
                f"| {s['n']} | {s['audit']['cards']} | {s['audit']['compression_ratio']}x | "
                f"**{s['v4_cdm_osp']['acc@1']:.2f}** | {s['v4_cdm_top2']['acc@1']:.2f} | "
                f"{s['v2_eb_damr_4']['acc@1']:.2f} | {s['case_rag_5_vote']['acc@1']:.2f} | "
                f"{s['knn_10']['acc@1']:.2f} | {s['v4_cdm_osp']['recall@2']:.2f} |"
            )
    else:
        lines.append("| Stream N | Cards C | Comp | v4 CDM+OSP Micro-F1 | v4 Tail-F1 | v2 Micro-F1 | v2 Tail-F1 | Case-RAG-5 Micro-F1 | kNN-10 Micro-F1 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in scaling_curve:
            lines.append(
                f"| {s['n']} | {s['audit']['cards']} | {s['audit']['compression_ratio']}x | "
                f"**{s['v4_cdm_osp']['micro_f1']:.2f}** | **{s['v4_cdm_osp']['tail_f1']:.2f}** | "
                f"{s['v2_eb_damr_4']['micro_f1']:.2f} | {s['v2_eb_damr_4']['tail_f1']:.2f} | "
                f"{s['case_rag_5_vote']['micro_f1']:.2f} | {s['knn_10']['micro_f1']:.2f} |"
            )

    lines.extend(["", f"## 2. Real Frozen-LLM 7-Arm Comparison (DeepSeek-V4.1-Flash, n={len(eval_cases)})", ""])
    if task_type == "single_label":
        lines.append("| Arm | Acc@1 (%) | Macro-F1 (%) | Recall@2 (%) | Avg Prompt Chars | Δ Acc@1 (v4 - Arm) | 95% CI | p_holm |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for arm in ("zero_shot", "faithful_ace", "reasoning_bank", "expel", "case_rag_5", "archskill_v2", "archskill_v4"):
            m = arm_metrics[arm]
            if arm == "archskill_v4":
                lines.append(f"| **{arm}** | **{m['acc@1']:.2f}** | **{m['macro_f1']:.2f}** | **{m['recall@2']:.2f}** | {m['avg_prompt_chars']:.0f} | — | — | — |")
            else:
                c = comps[f"v4_vs_{arm}"]
                lines.append(f"| {arm} | {m['acc@1']:.2f} | {m['macro_f1']:.2f} | {m['recall@2']:.2f} | {m['avg_prompt_chars']:.0f} | {c['delta']:+.2f}pp | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['p_holm']:.4f} |")
    else:
        lines.append("| Arm | Micro-F1 (%) | Sample-F1 (%) | Tail-F1 (%) | P@5 (%) | Avg Prompt Chars | Δ Sample-F1 (v4 - Arm) | 95% CI | p_holm |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for arm in ("zero_shot", "faithful_ace", "reasoning_bank", "expel", "case_rag_5", "archskill_v2", "archskill_v4"):
            m = arm_metrics[arm]
            if arm == "archskill_v4":
                lines.append(f"| **{arm}** | **{m['micro_f1']:.2f}** | **{m['sample_f1']:.2f}** | **{m['tail_f1']:.2f}** | **{m['p@k']:.2f}** | {m['avg_prompt_chars']:.0f} | — | — | — |")
            else:
                c = comps[f"v4_vs_{arm}"]
                lines.append(f"| {arm} | {m['micro_f1']:.2f} | {m['sample_f1']:.2f} | {m['tail_f1']:.2f} | {m['p@k']:.2f} | {m['avg_prompt_chars']:.0f} | {c['delta']:+.2f}pp | [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['p_holm']:.4f} |")

    (out_dir / "report_generalization_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[{bench_name}] REPORT SAVED -> {out_dir / 'report_generalization_zh.md'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", default="finer,eurlex")
    ap.add_argument("--max_train", type=int, default=12000)
    ap.add_argument("--n_zero_eval", type=int, default=1000)
    ap.add_argument("--n_llm_eval", type=int, default=300)
    ap.add_argument("--n_verbal_adapt", type=int, default=160)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--zero_api_only", action="store_true")
    args = ap.parse_args()

    for b in [x.strip() for x in args.benchmarks.split(",") if x.strip()]:
        run_benchmark(
            b,
            max_train=args.max_train,
            n_zero_eval=args.n_zero_eval,
            n_llm_eval=args.n_llm_eval,
            n_verbal_adapt=args.n_verbal_adapt,
            workers=args.workers,
            zero_api_only=args.zero_api_only,
        )


if __name__ == "__main__":
    main()
