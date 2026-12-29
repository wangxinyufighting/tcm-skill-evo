"""Empirical Permuted-Label Null Audit for Ungated / Heuristic Baselines (ACE & HtT).

Directly tests whether ungated monolithic playbooks (ACE) and heuristic-threshold
rule induction (HtT) accept spurious rules and degrade dev accuracy when fed the
EXACT same permuted-label null streams on which our Anytime-Valid Betting e-Process
(`e-LOND` / `e-BH`) achieves 0 false accepts across all domains:
  1. TREC Clinical Trials 2021 (seed=42, N_ace=360 -> N_dev=150)
  2. TCM-SD (seed=42, N_ace=200 -> N_dev=200 GZSL)
  3. FiNER-139 (seed=42, N_ace=400 -> N_val=400)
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
from run_v8_circuit_breakers import DashScopeCachedClient
from run_v8_pilot_finer import (
    FINER_ACE_EVAL_SYS,
    FINER_ACE_REFLECT_SYS,
    _match_tag,
)
from run_v8_pilot_tcmsd import (
    TCM_ACE_EVAL_SYS,
    TCM_ACE_REFLECT_SYS,
    _norm_syn_match,
)
from run_v8_pilot_trec_ct import (
    LABELS as TREC_LABELS,
    TREC_ACE_EVAL_SYS,
    TREC_ACE_REFLECT_SYS,
    _norm_trec_label,
)
from tcmskill.evo_v8.baselines import HtTRuleLibrary, MonolithicACEPlaybook
from tcmskill.evo_v8.benchmarks import (
    format_tcmsd_emr_untruncated,
    format_trec_ct_pair_untruncated,
    load_finer139_benchmark,
    load_tcmsd_benchmark,
    load_trec_ct_benchmark,
)
from tcmskill.evo_v8.engine import StreamCase


def audit_trec_null(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_trec_ct_benchmark(seed=42)

    def _sample_balanced(rows: list[dict[str, Any]], n_total: int, seed_s: int, prefix: str) -> list[StreamCase]:
        rng_s = np.random.default_rng(seed_s)
        by_l: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            by_l[str(r["Label"]).strip().lower()].append(r)
        per_l = n_total // len(TREC_LABELS)
        picked: list[dict[str, Any]] = []
        for lbl in TREC_LABELS:
            pool = by_l[lbl]
            idxs = rng_s.choice(len(pool), size=min(per_l, len(pool)), replace=False)
            picked.extend(pool[int(i)] for i in idxs)
        perm = rng_s.permutation(len(picked))
        return [
            StreamCase(
                case_id=f"{prefix}_{picked[int(i)]['id']}_{picked[int(i)]['query_id']}_{picked[int(i)]['doc_id']}",
                cluster_id=f"pat_{picked[int(i)]['query_id']}_doc_{picked[int(i)]['doc_id']}",
                text=format_trec_ct_pair_untruncated(picked[int(i)]),
                gold_output=str(picked[int(i)]["Label"]).strip().lower(),
                gold_atoms={},
            )
            for i in perm
        ]

    stream_real = _sample_balanced(bm["train_rows"], 720, 42, "tr")
    eval_cases = _sample_balanced(bm["dev_rows"], 150, 1024, "dv")
    rng_null = np.random.default_rng(999 + 42)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null = [
        StreamCase(case_id=c.case_id, cluster_id=c.cluster_id, text=c.text, gold_output=stream_real[int(j)].gold_output, gold_atoms={})
        for c, j in zip(stream_real, null_perm)
    ]

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.55)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = 360
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_null[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 48)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    TREC_ACE_EVAL_SYS,
                    {"patient_and_trial": c_p.text, "ace_playbook": _t},
                    tag=f"trec_null_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=128,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_a, stream_null[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        ra = client.chat_json(
            TREC_ACE_EVAL_SYS,
            {"patient_and_trial": c.text, "ace_playbook": pb_txt},
            tag=f"trec_null_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=128,
        )
        pa = _norm_trec_label(str((ra["data"] or {}).get("label") or ""))
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "pair": c.text[:1800]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(
                    TREC_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"trec_null_ace_ref:b{ace_b:03d}",
                    max_tokens=256,
                )
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("eligibility_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []

    empty_pb = "(no learned rules yet)"
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _ev(c: StreamCase) -> tuple[str, str, str]:
        r0 = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": empty_pb}, tag=f"trec_null_base:{c.case_id}", max_tokens=128)
        ra = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": ace_txt}, tag=f"trec_null_ace_va:{len(ace_pb.bullets)}:{c.case_id}", max_tokens=128)
        rh = client.chat_json(TREC_ACE_EVAL_SYS, {"patient_and_trial": c.text, "ace_playbook": htt_txt}, tag=f"trec_null_htt_va:{len(htt_lib.accepted_rules())}:{c.case_id}", max_tokens=128)
        return (
            _norm_trec_label(str((r0["data"] or {}).get("label") or "")),
            _norm_trec_label(str((ra["data"] or {}).get("label") or "")),
            _norm_trec_label(str((rh["data"] or {}).get("label") or "")),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_ev, eval_cases))
    golds = [str(c.gold_output) for c in eval_cases]

    def _score(preds: list[str]) -> dict[str, float]:
        return {
            "acc3": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=TREC_LABELS, average="macro", zero_division=0)) * 100, 2),
        }

    s0 = _score([x[0] for x in rows])
    sa = _score([x[1] for x in rows])
    sh = _score([x[2] for x in rows])
    return {
        "domain": "TREC_CT_2021",
        "n_null_stream": ace_n,
        "n_dev": len(eval_cases),
        "ace_false_bullets": len(ace_pb.bullets),
        "htt_false_rules": len(htt_lib.accepted_rules()),
        "base_no_rules": s0,
        "ace_on_null": sa,
        "htt_on_null": sh,
        "ace_delta_f1": round(sa["macro_f1"] - s0["macro_f1"], 2),
        "htt_delta_f1": round(sh["macro_f1"] - s0["macro_f1"], 2),
    }


def audit_tcmsd_null(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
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

    rng_null = np.random.default_rng(999 + 42)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null = [
        StreamCase(case_id=c.case_id, cluster_id=c.cluster_id, text=c.text, gold_output=stream_real[int(j)].gold_output, gold_atoms={})
        for c, j in zip(stream_real, null_perm)
    ]

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.60)
    ace_n = 200
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_null[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 48)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    TCM_ACE_EVAL_SYS,
                    {"emr": c_p.text, "ace_playbook": _t, "all_148_official_definitions": all148_alpha},
                    tag=f"tcm_null_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=192,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_a, stream_null[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        ra = client.chat_json(
            TCM_ACE_EVAL_SYS,
            {"emr": c.text, "ace_playbook": pb_txt, "all_148_official_definitions": all148_alpha},
            tag=f"tcm_null_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=192,
        )
        pa = _norm_syn_match(str((ra["data"] or {}).get("primary_syndrome") or ""), vocab)
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "emr": c.text[:1200]})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(
                    TCM_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"tcm_null_ace_ref:b{ace_b:03d}",
                    max_tokens=256,
                )
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("tcm_syndrome_rules", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []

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

    empty_pb = "(no learned rules yet)"
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _ev_one(item: tuple[int, tuple[bool, dict[str, Any]]]) -> tuple[bool, int, int, int]:
        ei, (is_seen, rec) = item
        cid = f"dv_{ei:03d}_{rec['user_id']}"
        gold = rec["norm_syndrome"]
        emr = format_tcmsd_emr_untruncated(rec, mask_disease_shortcut=False)
        r0 = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr, "ace_playbook": empty_pb, "all_148_official_definitions": all148_alpha}, tag=f"tcm_null_base:{cid}", max_tokens=192)
        ra = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr, "ace_playbook": ace_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_null_ace_va:{len(ace_pb.bullets)}:{cid}", max_tokens=192)
        rh = client.chat_json(TCM_ACE_EVAL_SYS, {"emr": emr, "ace_playbook": htt_txt, "all_148_official_definitions": all148_alpha}, tag=f"tcm_null_htt_va:{len(htt_lib.accepted_rules())}:{cid}", max_tokens=192)
        return (
            is_seen,
            int(_norm_syn_match(str((r0["data"] or {}).get("primary_syndrome") or ""), vocab) == gold),
            int(_norm_syn_match(str((ra["data"] or {}).get("primary_syndrome") or ""), vocab) == gold),
            int(_norm_syn_match(str((rh["data"] or {}).get("primary_syndrome") or ""), vocab) == gold),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_ev_one, list(enumerate(eval_cases))))

    def _gzsl(col: int) -> dict[str, float]:
        s = float(np.mean([r[col] for r in rows if r[0]]))
        u = float(np.mean([r[col] for r in rows if not r[0]]))
        h = (2.0 * s * u / (s + u)) if (s + u) > 0 else 0.0
        return {"seen_h1": round(s * 100, 2), "unseen_h1": round(u * 100, 2), "gzsl_H": round(h * 100, 2)}

    s0 = _gzsl(1)
    sa = _gzsl(2)
    sh = _gzsl(3)
    return {
        "domain": "TCM_SD",
        "n_null_stream": ace_n,
        "n_dev": len(eval_cases),
        "ace_false_bullets": len(ace_pb.bullets),
        "htt_false_rules": len(htt_lib.accepted_rules()),
        "base_no_rules": s0,
        "ace_on_null": sa,
        "htt_on_null": sh,
        "ace_delta_H": round(sa["gzsl_H"] - s0["gzsl_H"], 2),
        "htt_delta_H": round(sh["gzsl_H"] - s0["gzsl_H"], 2),
    }


def audit_finer_null(client: DashScopeCachedClient, workers: int) -> dict[str, Any]:
    bm = load_finer139_benchmark(max_train_spans=12000, max_val_spans=2500)
    tags: list[str] = bm["tags"]
    rng = np.random.default_rng(42)
    tr_spans = bm["train_spans"]
    tr_perm = rng.permutation(len(tr_spans))
    stream_real: list[StreamCase] = []
    used_sent: set[str] = set()
    for idx in tr_perm:
        sp = tr_spans[int(idx)]
        if sp["sent_id"] in used_sent:
            continue
        used_sent.add(sp["sent_id"])
        stream_real.append(StreamCase(case_id=f"ftr_{sp['span_id']}", cluster_id=sp["sent_id"], text=sp["marked_sentence"], gold_output=sp["tag"], gold_atoms={}))
        if len(stream_real) >= 1800:
            break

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

    rng_null = np.random.default_rng(999)
    null_perm = rng_null.permutation(len(stream_real))
    stream_null = [
        StreamCase(case_id=c.case_id, cluster_id=c.cluster_id, text=c.text, gold_output=stream_real[int(j)].gold_output, gold_atoms={})
        for c, j in zip(stream_real, null_perm)
    ]

    ace_pb = MonolithicACEPlaybook()
    htt_lib = HtTRuleLibrary(min_freq=3, min_acc=0.65)
    err_buf: list[dict[str, str]] = []
    ace_b = 0
    ace_n = 400
    pre_len, pre_until = -1, 0
    for step_idx, c in enumerate(stream_null[:ace_n], 1):
        pb_txt = ace_pb.render_prompt_text()
        if len(ace_pb.bullets) != pre_len or step_idx > pre_until:
            end_a = min(ace_n, step_idx - 1 + 64)
            cl_now = len(ace_pb.bullets)

            def _pre_a(c_p: StreamCase, _t: str = pb_txt, _l: int = cl_now) -> None:
                client.chat_json(
                    FINER_ACE_EVAL_SYS,
                    {"marked_sentence": c_p.text, "ace_playbook": _t, "valid_139_tags": tags},
                    tag=f"fn_null_ace_tr:{_l}:{c_p.case_id}",
                    max_tokens=128,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_pre_a, stream_null[step_idx - 1 : end_a]))
            pre_len, pre_until = cl_now, end_a

        ra = client.chat_json(
            FINER_ACE_EVAL_SYS,
            {"marked_sentence": c.text, "ace_playbook": pb_txt, "valid_139_tags": tags},
            tag=f"fn_null_ace_tr:{len(ace_pb.bullets)}:{c.case_id}",
            max_tokens=128,
        )
        pa = _match_tag(str((ra["data"] or {}).get("predicted_tag") or ""), tags)
        ok_a = pa == c.gold_output
        for b in ace_pb.bullets[-3:]:
            htt_lib.record_rule_outcome(b.content, correct=ok_a)
        if not ok_a:
            err_buf.append({"cid": c.case_id, "gold": str(c.gold_output), "pred": pa, "sent": c.text})
            if len(err_buf) >= 5:
                ace_b += 1
                ref = client.chat_json(
                    FINER_ACE_REFLECT_SYS,
                    {"recent_mistakes": err_buf},
                    tag=f"fn_null_ace_ref:b{ace_b:03d}",
                    max_tokens=256,
                )
                cnt = str((ref["data"] or {}).get("content") or "").strip()
                if cnt:
                    ace_pb.add_delta("us_gaap_heuristics", cnt, step=step_idx)
                    htt_lib.record_rule_outcome(cnt, correct=True)
                err_buf = []

    empty_pb = "(no learned rules yet)"
    ace_txt = ace_pb.render_prompt_text()
    htt_txt = "\n".join(f"- {r.text}" for r in htt_lib.accepted_rules()) or "(no validated rules)"

    def _ev(c: StreamCase) -> tuple[str, str, str]:
        r0 = client.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": empty_pb, "valid_139_tags": tags}, tag=f"fn_null_base:{c.case_id}", max_tokens=128)
        ra = client.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": ace_txt, "valid_139_tags": tags}, tag=f"fn_null_ace_va:{len(ace_pb.bullets)}:{c.case_id}", max_tokens=128)
        rh = client.chat_json(FINER_ACE_EVAL_SYS, {"marked_sentence": c.text, "ace_playbook": htt_txt, "valid_139_tags": tags}, tag=f"fn_null_htt_va:{len(htt_lib.accepted_rules())}:{c.case_id}", max_tokens=128)
        return (
            _match_tag(str((r0["data"] or {}).get("predicted_tag") or ""), tags),
            _match_tag(str((ra["data"] or {}).get("predicted_tag") or ""), tags),
            _match_tag(str((rh["data"] or {}).get("predicted_tag") or ""), tags),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_ev, eval_cases))
    golds = [str(c.gold_output) for c in eval_cases]
    present = sorted(set(golds))

    def _score(preds: list[str]) -> dict[str, float]:
        return {
            "acc": round(float(np.mean([a == b for a, b in zip(preds, golds)])) * 100, 2),
            "macro_f1": round(float(f1_score(golds, preds, labels=present, average="macro", zero_division=0)) * 100, 2),
        }

    s0 = _score([x[0] for x in rows])
    sa = _score([x[1] for x in rows])
    sh = _score([x[2] for x in rows])
    return {
        "domain": "FiNER_139",
        "n_null_stream": ace_n,
        "n_dev": len(eval_cases),
        "ace_false_bullets": len(ace_pb.bullets),
        "htt_false_rules": len(htt_lib.accepted_rules()),
        "base_no_rules": s0,
        "ace_on_null": sa,
        "htt_on_null": sh,
        "ace_delta_f1": round(sa["macro_f1"] - s0["macro_f1"], 2),
        "htt_delta_f1": round(sh["macro_f1"] - s0["macro_f1"], 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical Permuted-Label Null Failure Audit for ACE & HtT across 3 domains.")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--out", type=Path, default=Path("runs/v8_null_baseline_audit"))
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

    print("=== EMPIRICAL PERMUTED-NULL AUDIT: ACE & HtT ACROSS 3 DOMAINS ===", flush=True)
    res_trec = audit_trec_null(client, workers=args.workers)
    print("  [TREC CT Null]", res_trec, flush=True)
    res_tcm = audit_tcmsd_null(client, workers=args.workers)
    print("  [TCM-SD Null] ", res_tcm, flush=True)
    res_fn = audit_finer_null(client, workers=args.workers)
    print("  [FiNER Null]  ", res_fn, flush=True)

    report = {
        "model": args.model,
        "trec_ct": res_trec,
        "tcmsd": res_tcm,
        "finer139": res_fn,
        "client_stats": dict(client.stats),
    }
    (args.out / "null_baseline_audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== PERMUTED-NULL AUDIT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
