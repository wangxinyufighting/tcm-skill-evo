"""Zero-API S1.5 + S1.6 experiment runner (isolated from S1 and Route 2).

Runs on S1's verified isolated train/val-only caches with network/frozen-source
audit hook active (`network_calls=0`, `api_calls=0`). Writes exclusively to
`runs/scaling_s1_5_zero_api/` and `runs/scaling_s1_6_zero_api/`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src/rskill/methods"))
sys.path.insert(0, str(ROOT / "src"))

from scaling_s1_guard import (
    AUDIT, DOCS, GOLD, ORDER, OUT as S1_OUT, PTM, UNIQUE, WORK,
    digest, offline, read, require, rows, save, sha,
)
from run_scaling_s1_zero_api import (
    CLASSIC, L1, MIX, STRESS, dataset, fingerprint, flows, laws, reveal, select_arrivals, source,
)
from scaling_s1_report import core, evaluate, oracle, slices
from archskill_scaling import Node, csr, kmeans, terms
from archskill_scaling_v2 import (
    IncrementalV2, PolicyV2, _card_x_y_from_labels, _card_x_y_matrices,
    build_subprototypes, dual_route_eval,
)

S15_OUT = ROOT / "runs/scaling_s1_5_zero_api"
S16_OUT = ROOT / "runs/scaling_s1_6_zero_api"
S1_SUMMARY = S1_OUT / "summary_s1.json"

DUAL_ROUTERS = ("centroid", "gram_whiten", "contrastive_margin", "eb_damr_1", "eb_damr_4", "eb_damr_4_raw")


def _eval_preds_dict(res_dict, vals, vocab, subsets, resident, fixed, card_token_est=800.0):
    code = {h: i for i, h in enumerate(vocab)}
    j = oracle(res_dict["proto"], vals, code)
    payload = {
        "indices": res_dict["indices"],
        "pred": res_dict["pred"],
        "estimates": [card_token_est] * len(vals),
        "timing": res_dict["timing"],
    }
    return dict(c=res_dict["c"], **evaluate(payload, vals, vocab, j, subsets, resident, fixed, True))


def _arrival_attribution(events, prefix, n, disease):
    """Track BOTH Add cards AND Split child cards created after N=500."""
    add_cards = []
    split_children = []
    for e in events:
        if not (500 < e["n"] <= n):
            continue
        if e["op"] == "add":
            mems = e["members"]
            hits = sum(disease in prefix[j]["disease"] for j in mems)
            add_cards.append((len(mems), hits, hits / max(1, len(mems))))
        elif e["op"] == "split":
            for mems in e["members"]:
                hits = sum(disease in prefix[j]["disease"] for j in mems)
                split_children.append((len(mems), hits, hits / max(1, len(mems))))

    def summarize(items):
        touched = [x for x in items if x[1] > 0]
        maj = [x for x in items if x[2] > 0.5]
        return {
            "total_new_cards": len(items),
            "cards_with_target": len(touched),
            "majority_target_cards": len(maj),
            "target_cases_captured": sum(x[1] for x in touched),
            "max_purity": round(max((x[2] for x in items), default=0.0), 4),
            "mean_touched_purity": round(float(np.mean([x[2] for x in touched])), 4) if touched else 0.0,
            "majority_details": [{"size": sz, "hits": h, "purity": round(p, 4)} for sz, h, p in maj],
        }

    return {
        "arrival_train": sum(disease in r["disease"] for r in prefix),
        "add": summarize(add_cards),
        "split": summarize(split_children),
        "combined_majority_cards": sum(x[2] > 0.5 for x in add_cards) + sum(x[2] > 0.5 for x in split_children),
        "combined_max_purity": round(max((x[2] for x in add_cards + split_children), default=0.0), 4),
    }


def run_experiment(arms: list[str], eval_routers: list[str], eval_batch_routers: bool, out_dir: Path, tag: str):
    t_all = perf_counter()
    inputs = source()
    s1_sum = read(S1_SUMMARY)
    targets = s1_sum["targets"]
    gold = {r["case_id"]: r for r in rows(GOLD)}
    require(len(gold) == 2000)

    results = {
        "tag": tag,
        "arms": arms,
        "routers": eval_routers,
        "eval_batch_routers": eval_batch_routers,
        "policy": asdict_policy(),
        "inputs": inputs,
        "s1_summary_sha256": digest(S1_SUMMARY),
        "flows": {},
        "batch_router_ablation": {},
    }

    # Build flow specs: 5 main streams + 6 arrival streams (exact S1 order & val slices).
    train_gc, val_gc = dataset(False, reveal=True)
    train_ptm, val_ptm = dataset(True, reveal=True)

    flow_list = []
    for item in flows(train_gc, val_gc, False, None):
        flow_list.append((False, *item))
    for item in flows(train_ptm, val_ptm, True, None):
        flow_list.append((True, *item))
    for item in flows(train_gc, val_gc, False, targets):
        flow_list.append((False, *item))

    for is_ptm, name, tr, va, sizes, disease in flow_list:
        val_texts = [r["text"] for r in va]
        vals_gold = [set(r["herbs"]) for r in va]
        fixed = core(tr) if (name in DOCS and not disease) else None
        n0 = 100 if (name in DOCS or disease) else 500
        flow_out = {"disease": disease, "val_n": len(va), "arms": {}}

        # Run each incremental arm cleanly in streaming order.
        for arm in arms:
            st = IncrementalV2(n0=n0, arm=arm, k=30, policy=PolicyV2())
            arm_nodes = []
            seen = set()
            for idx_sz, nominal in enumerate(sizes):
                n = min(nominal, len(tr))
                if n in seen:
                    continue
                seen.add(n)
                t0 = perf_counter()
                for r in tr[len(st.herbs):n]:
                    st.observe(r["text"], r["herbs"], r["split"])
                st.flush_pool()
                audit = st.audit()

                prefix = tr[:n]
                resident = core(prefix)
                subsets = slices(prefix, va, gold, name, disease)
                node = Node(st, val_texts)
                vocab = node.vocab
                cx, _, card_sizes, m_x, m_y, top30 = _card_x_y_matrices(node, st.cards)
                sub_m_x, sub_owner, sub_sizes = build_subprototypes(node, [c.ids for c in st.cards], max_k=4, min_sub_size=8)

                router_metrics = {}
                for rmode in eval_routers:
                    if disease and rmode not in ("centroid", "eb_damr_1", "eb_damr_4"):
                        continue
                    use_sub = rmode in ("eb_damr_4", "eb_damr_4_raw")
                    ro = dual_route_eval(
                        node.q, m_x, m_y, top30, rmode,
                        sizes=sub_sizes if use_sub else card_sizes,
                        sub_m_x=sub_m_x if use_sub else None,
                        sub_owner=sub_owner if use_sub else None,
                    )
                    router_metrics[rmode] = _eval_preds_dict(ro, vals_gold, vocab, subsets, resident, fixed)

                rec = {
                    "n": n,
                    "nominal": nominal,
                    "audit": audit,
                    "subproto_m": int(len(sub_owner)),
                    "routers": router_metrics,
                    "seconds": round(perf_counter() - t0, 3),
                }
                if disease:
                    rec["attribution"] = _arrival_attribution(st.events, prefix, n, disease)
                arm_nodes.append(rec)
                sl = "arrived" if disease else ("doctor_macro" if name == "Gancao" else "all")
                nc_c = router_metrics["centroid"]["metrics"][sl]["nc"] * 100
                extra_s = ""
                if len(router_metrics) > 1:
                    best_r, best_v = max(
                        ((k, v["metrics"][sl]["nc"] * 100) for k, v in router_metrics.items() if k != "centroid"),
                        key=lambda kv: kv[1],
                    )
                    extra_s = f" | best={best_r}:{best_v:5.2f}%"
                print(
                    f"[{tag}] {name:16s} {arm:10s} N={n:5d} C={audit['n_cards']:3d} "
                    f"unass={audit['unassigned']:4d} ind={audit['including_init']:4d} | "
                    f"cent={nc_c:5.2f}%{extra_s} ({rec['seconds']:.2f}s)",
                    flush=True,
                )
            flow_out["arms"][arm] = {"nodes": arm_nodes, "n_events": len(st.events)}
            del st
            gc.collect()

        # Optional Batch endpoint router ablation (isolates routing innovation on identical Batch cards!).
        if eval_batch_routers and not disease:
            n = min(sizes[-1], len(tr))
            prefix = tr[:n]
            resident = core(prefix)
            subsets = slices(prefix, va, gold, name, None)
            # Build minimal Online-like container for Node
            dummy = IncrementalV2(n0=n0, arm="v2A", k=30)
            for r in prefix:
                dummy.herbs.append(tuple(sorted(set(r["herbs"]))))
                dummy.features.append(tuple(dummy.lex.setdefault(t, len(dummy.lex)) for t in terms(r["text"])))
            node = Node(dummy, val_texts)
            q_raw = csr([tuple(dummy.lex[t] for t in terms(q) if t in dummy.lex) for q in val_texts], len(node.words))
            k_batch = 128 if name in DOCS else 400
            labs, _ = kmeans(node.z, k_batch)
            cx, _, card_sizes, m_x, m_y, top30 = _card_x_y_from_labels(node, labs, k_batch)
            sub_m_x, sub_owner, sub_sizes = build_subprototypes(
                node, [np.flatnonzero(labs == j).tolist() for j in range(k_batch)], max_k=4, min_sub_size=8,
            )
            b_out = {}
            for rmode in eval_routers:
                use_sub = rmode in ("eb_damr_4", "eb_damr_4_raw")
                ro = dual_route_eval(
                    node.q, m_x, m_y, top30, rmode,
                    sizes=sub_sizes if use_sub else card_sizes,
                    sub_m_x=sub_m_x if use_sub else None,
                    sub_owner=sub_owner if use_sub else None,
                )
                b_out[rmode] = _eval_preds_dict(ro, vals_gold, node.vocab, subsets, resident, fixed)
            results["batch_router_ablation"][name] = {"n": n, "c": k_batch, "subproto_m": int(len(sub_owner)), "routers": b_out}
            sl = "doctor_macro" if name == "Gancao" else "all"
            line = " | ".join(f"{m}={b_out[m]['metrics'][sl]['nc']*100:.2f}%" for m in eval_routers)
            print(f"[{tag}][BATCH C={k_batch:3d}] {name:8s}: {line}", flush=True)
            del dummy, node
            gc.collect()

        results["flows"][name] = flow_out

    results["offline"] = dict(AUDIT)
    results["total_seconds"] = round(perf_counter() - t_all, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    save(out_dir / f"summary_{tag}.json", results)
    print(f"[{tag}] DONE in {results['total_seconds']}s | network_calls={AUDIT['network_calls']}", flush=True)
    return results


def asdict_policy():
    from dataclasses import asdict
    return asdict(PolicyV2())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("s15", "s16"))
    args = ap.parse_args()
    offline("experiment")
    if args.mode == "s15":
        run_experiment(["v2A", "v2B"], ["centroid"], False, S15_OUT, "s1_5")
    else:
        run_experiment(["v2A", "v2B", "resgate_A"], list(DUAL_ROUTERS), True, S16_OUT, "s1_6")


if __name__ == "__main__":
    main()
