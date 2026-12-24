"""Pure-Text Card-Only Cross-Family Teachability Ablation for ArchSkill v4.

Completely unplugs the numerical router (`CDM-SP + OSP` / `P_t`): routes queries
solely via character 2-gram TF-IDF over each card's herb-free observable Markdown
text (`title + routing_summary + indications + differential_boundaries`), then
feeds the Top-2 Markdown cards to frozen heterogeneous student families
(`kimi-k3.2-flash`, `glm-5.4`) using `build_v4_reader_prompt`.

Proves standalone clinical knowledge transfer of the readable skill cards without
any numerical training projection at inference.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import _bootstrap  # noqa: F401
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rskill" / "methods"))

import analyze_s2_final as s2
from archskill_scaling import csr, rank, terms, unit
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt

V4_LLM_DIR = engine.ROOT / "runs" / "scaling_v4" / "v4_1_llm"
OUT = engine.ROOT / "runs" / "scaling_v4" / "v4_2_judge_transfer"
KEYS = ("nc_f1@15", "f1@15", "p@5")
write = engine.atomic_write_json
read_rows = engine.read_jsonl


def _observable_card_text(card: dict[str, Any]) -> str:
    """Extract strictly herb-free observable clinical text from one Markdown skill card."""
    parts = [
        str(card.get("title", "")),
        str(card.get("routing_summary", "")),
        " ".join(str(x) for x in card.get("indications", [])),
        " ".join(str(x) for x in card.get("differential_boundaries", [])),
    ]
    return " ".join(p for p in parts if p).strip()


def _route_pure_card_text(cards: list[dict[str, Any]], query_texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Zero-training-vector TF-IDF routing purely over herb-free card Markdown descriptions."""
    lex: dict[str, int] = {}
    card_rows = [tuple(lex.setdefault(t, len(lex)) for t in terms(_observable_card_text(c))) for c in cards]
    q_rows = [tuple(lex[t] for t in terms(q) if t in lex) for q in query_texts]
    w = max(1, len(lex))
    xc = csr(card_rows, w)
    xq = csr(q_rows, w)
    idf = np.log((len(cards) + 1.0) / (1.0 + np.asarray(xc.sum(axis=0)).ravel())) + 1.0
    mc = unit(xc.multiply(idf))
    mq = unit(xq.multiply(idf))
    scores = (mq @ mc.T).toarray().astype(np.float64)
    ids = rank(scores, min(2, len(cards)))
    vals = np.maximum(np.take_along_axis(scores, ids, axis=1), 1e-4)
    nw = vals / np.maximum(vals.sum(axis=1, keepdims=True), 1e-8)
    return ids.astype(np.int32), nw.astype(np.float32)


def main() -> None:
    t0 = time.time()
    norm = HerbNormalizer()
    g_tr, g_va, *_ = engine.load_isolated_gancao(norm)
    students = ["workbuddy-ai/kimi-k3.2-flash", "workbuddy-ai/glm-5.4"]

    # Load exact Tier 1 splits and unrevised active PolicyV2 cards
    flow_ctx = {}
    all_ids = []
    for doc in engine.DOCS:
        tr, va = engine.get_tier1_doctor_split(g_tr, g_va, doc)
        tr_norm = [{**r, "herbs": tuple(norm.normalize_list(r["herbs"]))} for r in tr[:1800]]
        va_norm = [{**r, "herbs": tuple(norm.normalize_list(r["herbs"]))} for r in va]
        all_ids.extend(r["case_id"] for r in va_norm)
        fdir = V4_LLM_DIR / "tier1" / doc
        # Active UIDs = union of cards from S3 + v4 caches for this doctor's final active set
        # Reconstruct exact active UIDs from deterministic PolicyV2 state via ArchSkillV4Stream
        from archskill_scaling_v2 import IncrementalV2, PolicyV2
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

    prior_transfer = read(OUT / "transfer_summary_v4.json")
    out_all: dict[str, Any] = {}

    for student in students:
        s_tag = student.replace("/", "_").replace(":", "_")
        sdir = OUT / "transfer" / s_tag
        p_path = sdir / "v4_puretext_predictions.jsonl"
        s_path = sdir / "v4_puretext_sealed.json"

        if not (p_path.exists() and s_path.exists() and read(s_path)["sha256"] == engine.sha256_file(p_path)):
            protocol = {"task": "v4_puretext_transfer", "student": student, "router": "card_text_tfidf_only"}
            client, traffic = engine.make_workbuddy_client(sdir / "cache_puretext.sqlite", workers=32, max_tokens=2048)
            client.model = student
            pool = RequestPool(client, traffic, 32, protocol, sdir / "requests_puretext.jsonl")
            try:
                jobs = []
                for doc in engine.DOCS:
                    ctx = flow_ctx[doc]
                    for j, row in enumerate(ctx["va"]):
                        c1, c2 = int(ctx["ids"][j, 0]), int(ctx["ids"][j, 1])
                        sel = [ctx["cards"][c1], ctx["cards"][c2]]
                        w = [round(float(ctx["nw"][j, 0]), 4), round(float(ctx["nw"][j, 1]), 4)]
                        mode = "dominant_primary" if w[0] >= 0.72 else "complementary_dual"
                        prompt = build_v4_reader_prompt(clean(row["text"]), sel, w, mode)
                        fut = pool.submit(
                            f"pt_{s_tag}",
                            [student, "puretext", doc, digest(row["case_id"]), [c["card_id"] for c in sel]],
                            messages(_READER_SYSTEM_PROMPT, prompt),
                            lambda data: normalize_reader(data, norm),
                            (1024, 2048),
                        )
                        jobs.append((doc, row, sel, w, fut))
                rows_out = []
                for doc, row, sel, w, fut in jobs:
                    rows_out.append({
                        "case_id": row["case_id"],
                        "doctor_id": doc,
                        "student": student,
                        "arm": "v4_puretext",
                        **fut.result(),
                        "route_card_ids": [c["card_id"] for c in sel],
                        "route_weights": w,
                    })
                receipt = seal(p_path, rows_out, all_ids)
                receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
                write(s_path, receipt)
                print(f"[PURETEXT {student}] Sealed {len(rows_out)} predictions", flush=True)
            finally:
                pool.close()

        zs_map = {r["case_id"]: r for r in read_rows(sdir / "zero_shot_predictions.jsonl")}
        pt_map = {r["case_id"]: r for r in read_rows(p_path)}
        full_map = {r["case_id"]: r for r in read_rows(sdir / "v4_full_predictions.jsonl")}
        vals = []
        for doc in engine.DOCS:
            ctx = flow_ctx[doc]
            for r in ctx["va"]:
                cid = r["case_id"]
                vals.append({
                    "zero_shot": score(zs_map[cid]["herbs"], r["herbs"], ctx["cores"]),
                    "v4_puretext": score(pt_map[cid]["herbs"], r["herbs"], ctx["cores"]),
                    "v4_full": score(full_map[cid]["herbs"], r["herbs"], ctx["cores"]),
                })

        def _pair(a_k, b_k):
            res = {}
            for i, k in enumerate(KEYS):
                a = np.array([v[a_k][i] for v in vals]) * 100.0
                b = np.array([v[b_k][i] for v in vals]) * 100.0
                res[k] = {
                    a_k: round(float(a.mean()), 2),
                    b_k: round(float(b.mean()), 2),
                    "delta": round(float((a - b).mean()), 2),
                    "bootstrap": s2.paired_bootstrap(a, b, 5000, 42),
                }
            for x, ph in zip(res.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in res.values()])):
                x["bootstrap"]["p_holm"] = ph
            return res

        out_all[student] = {
            "n": len(vals),
            "puretext_vs_zero_shot": _pair("v4_puretext", "zero_shot"),
            "full_vs_puretext": _pair("v4_full", "v4_puretext"),
            "full_vs_zero_shot": prior_transfer[student]["paired"],
        }

    write(OUT / "puretext_transfer_v4.json", out_all)
    print(f"\n=== PURE-TEXT CARD-ONLY TRANSFER DONE ({time.time()-t0:.1f}s) ===")
    for stu, d in out_all.items():
        p1 = d["puretext_vs_zero_shot"]
        p2 = d["full_vs_puretext"]
        p3 = d["full_vs_zero_shot"]
        print(
            f"{stu:28s} | ZS={p1['nc_f1@15']['zero_shot']:.2f}/{p1['f1@15']['zero_shot']:.2f}/{p1['p@5']['zero_shot']:.2f} "
            f"| PureText={p1['nc_f1@15']['v4_puretext']:.2f}/{p1['f1@15']['v4_puretext']:.2f}/{p1['p@5']['v4_puretext']:.2f} "
            f"(+{p1['nc_f1@15']['delta']:.2f}/+{p1['f1@15']['delta']:.2f}/+{p1['p@5']['delta']:.2f}, p={p1['nc_f1@15']['bootstrap']['p_holm']:.4f}) "
            f"| Full={p3['nc_f1@15']['v4_full']:.2f}/{p3['f1@15']['v4_full']:.2f}/{p3['p@5']['v4_full']:.2f} "
            f"(+{p2['nc_f1@15']['delta']:.2f}/+{p2['f1@15']['delta']:.2f}/+{p2['p@5']['delta']:.2f} vs PT)"
        )


if __name__ == "__main__":
    main()
