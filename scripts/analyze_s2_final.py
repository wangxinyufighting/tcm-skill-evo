"""Comprehensive NeurIPS/ICLR-grade statistical analysis for S2 Real-LLM Fixed-Budget Knowledge Scaling.

Computes:
1. Full Tier 1 (100 -> 1,800) and Tier 2 (Gancao 18K, PTM 15K) scaling tables:
   - NC-F1@15 (40% primary + 30%/50% sensitivity), F1@15, P@5, Avg Prompt Tokens, Empty Rate.
2. 5,000-resample paired bootstrap 95% CIs + Holm-Bonferroni corrected two-sided p-values
   comparing `archskill_v2_eb_damr_4` against every baseline & against `archskill_v2_centroid`.
3. Independent 5th-family (`gpt-5.6-luna`) rationale judge tables with:
   - Raw paired bootstrap + Holm-Bonferroni correction,
   - Length+Item+Doctor fixed-effects OLS pair-cluster bootstrap (3,000 resamples) + Holm correction.
4. Memory compression, update-call efficiency (`O(Delta C)` vs `O(N)`), and card `ok_rate` audit.

Strictly read-only on isolated train/val & sealed S2 outputs; never touches frozen test splits.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rskill.baselines import estimate_tokens  # noqa: E402
from rskill.s2.engine import (  # noqa: E402
    DOCS,
    atomic_write_json,
    get_tier1_doctor_split,
    get_tier2_gancao_split,
    get_tier2_ptm_split,
    load_isolated_gancao,
    load_isolated_ptm,
    read_jsonl,
)

TIER1_STEPS = (100, 250, 500, 1000, 1800)
TIER2_GANCAO_STEPS = (500, 2000, 6000, 18000)
TIER2_PTM_STEPS = (500, 2000, 5000, 15000)

S2_ROOT = ROOT / "runs/scaling_s2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def core_herbs(train_rows: Sequence[Mapping[str, Any]], threshold: float = 0.4) -> set[str]:
    freq = Counter(h for r in train_rows for h in set(r["herbs"]))
    n = max(1, len(train_rows))
    return {h for h, cnt in freq.items() if (cnt / float(n)) >= threshold}


def score_case(pred_herbs: Sequence[str], gold_herbs: Sequence[str], cores: Mapping[str, set[str]]) -> dict[str, float]:
    p = list(dict.fromkeys(pred_herbs))[:15]
    g = set(gold_herbs)
    hits = len(set(p) & g)
    f15 = (2.0 * hits / (15.0 + len(g))) if g else 0.0
    p5 = len(set(p[:5]) & g) / 5.0
    rec5 = (len(set(p[:5]) & g) / len(g)) if g else 0.0
    out = {"f1@15": f15, "p@5": p5, "r@5": rec5, "empty": 1.0 if not p else 0.0}
    for k, res in cores.items():
        a, b = set(p) - res, g - res
        den = len(a) + len(b)
        out[f"nc_{k}"] = (2.0 * len(a & b) / den) if den else 1.0
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    p = min(1.0, max(p, 1.0 / (n_boot + 1)))
    return {"mean": round(mean_d, 3), "lo": round(lo, 3), "hi": round(hi, 3), "p": round(p, 6)}


def holm_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def ols_length_controlled(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    metric_key: str,
    n_boot: int = 3000,
    seed: int = 42,
) -> dict[str, float]:
    """Pair-cluster bootstrap OLS: y ~ 1 + is_A + chars + items + doctor_FE."""
    map_a = {r["cid"]: r for r in rows_a}
    map_b = {r["cid"]: r for r in rows_b}
    cids = sorted(set(map_a) & set(map_b))
    n = len(cids)
    if n < 5:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
    docs = sorted({map_a[c]["doc"] for c in cids})
    doc_idx = {d: i for i, d in enumerate(docs[1:])}

    X_rows, y_rows = [], []
    for c in cids:
        for is_a, mp in ((1.0, map_a), (0.0, map_b)):
            r = mp[c]
            vec = [1.0, is_a, float(r["chars"]), float(r["items"])]
            dvec = [0.0] * len(doc_idx)
            if r["doc"] in doc_idx:
                dvec[doc_idx[r["doc"]]] = 1.0
            vec.extend(dvec)
            X_rows.append(vec)
            y_rows.append(float(r[metric_key]))
    X0 = np.asarray(X_rows, dtype=np.float64)
    y0 = np.asarray(y_rows, dtype=np.float64)
    beta0, *_ = np.linalg.lstsq(X0, y0, rcond=None)
    est = float(beta0[1])

    pdim = X0.shape[1]
    Xb = X0.reshape(n, 2, pdim)
    yb = y0.reshape(n, 2)
    xtx = np.einsum("ijk,ijl->ikl", Xb, Xb)
    xty = np.einsum("ijk,ij->ik", Xb, yb)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    eye = 1e-10 * np.eye(pdim)
    for b in range(n_boot):
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(np.float64)
        A = np.tensordot(w, xtx, axes=([0], [0]))
        rhs = np.tensordot(w, xty, axes=([0], [0]))
        boots[b] = np.linalg.solve(A + eye, rhs)[1]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    p = min(1.0, max(p, 1.0 / (n_boot + 1)))
    return {"mean": round(est, 3), "lo": round(lo, 3), "hi": round(hi, 3), "p": round(p, 6)}


def pred_file(out_root: Path, tier: str, stream: str, method: str, step: int) -> Path:
    st = 0 if method == "zero_shot_llm" else step
    return out_root / "preds" / tier / stream / f"{method}_step{st}.jsonl"


def collect_per_case_scores(
    out_root: Path,
    tier: str,
    streams: Sequence[str],
    splits: Mapping[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    method: str,
    step: int,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Return {cid: metrics_dict (in %)} across streams if ALL requested streams are sealed."""
    per_case: dict[str, dict[str, float]] = {}
    present_streams: list[str] = []
    for s in streams:
        pf = pred_file(out_root, tier, s, method, step)
        if not pf.is_file():
            continue
        present_streams.append(s)
        tr_s, va_s = splits[s]
        n_eff = min(step, len(tr_s))
        cores = {
            "30": core_herbs(tr_s[:n_eff], 0.30),
            "40": core_herbs(tr_s[:n_eff], 0.40),
            "50": core_herbs(tr_s[:n_eff], 0.50),
        }
        gold_map = {str(r["case_id"]): r["herbs"] for r in va_s}
        tr_text_map = {str(r["case_id"]): str(r.get("text", "")) + " " + " ".join(r.get("herbs") or []) for r in tr_s}
        va_text_map = {str(r["case_id"]): str(r.get("text", "")) for r in va_s}
        # Optional snapshot memory tokens for evolving baselines whose pred rows leave prompt_tokens=0
        snap_mem_tok = 0.0
        snap_p = out_root / "snapshots" / tier / s / method / f"step_{n_eff}.json"
        if snap_p.is_file():
            try:
                snap_mem_tok = float(json.loads(snap_p.read_text(encoding="utf-8")).get("est_tokens", 0.0))
            except Exception:
                snap_mem_tok = 0.0
        for row in read_jsonl(pf):
            cid = str(row["case_id"])
            sc = score_case(row.get("herbs") or [], gold_map[cid], cores)
            pt = float(row.get("prompt_tokens", 0.0))
            if pt <= 0.0:
                base_case_tok = estimate_tokens(va_text_map.get(cid, "")) + 180.0
                if method == "case_rag_k5":
                    nids = (row.get("meta") or {}).get("neighbor_ids") or []
                    pt = base_case_tok + sum(estimate_tokens(tr_text_map.get(str(nid), "")) for nid in nids)
                elif method == "zero_shot_llm":
                    pt = base_case_tok
                elif method == "reasoning_bank":
                    # ReasoningBank retrieves top-k (~4) entries at inference rather than dumping full 32K bank
                    pt = base_case_tok + min(snap_mem_tok, 1200.0)
                elif method == "expel":
                    # ExpeL injects insights + top-k exemplars
                    pt = base_case_tok + snap_mem_tok + 1200.0
                else:
                    pt = base_case_tok + snap_mem_tok
            sc["prompt_tokens"] = pt
            sc["mem_tokens"] = snap_mem_tok
            for k in ("f1@15", "p@5", "r@5", "nc_30", "nc_40", "nc_50", "empty"):
                sc[k] *= 100.0
            per_case[cid] = sc
    return per_case, present_streams


def aggregate_scores(per_case: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    if not per_case:
        return {}
    keys = ("nc_40", "nc_30", "nc_50", "f1@15", "p@5", "r@5", "empty", "prompt_tokens", "mem_tokens")
    return {k: round(float(np.mean([v[k] for v in per_case.values()])), 2) for k in keys}


def run_pairwise_rx_tests(
    out_root: Path,
    tier: str,
    streams: Sequence[str],
    splits: Mapping[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    step: int,
    anchor: str,
    baselines: Sequence[str],
) -> dict[str, Any]:
    anc_map, anc_s = collect_per_case_scores(out_root, tier, streams, splits, anchor, step)
    if len(anc_s) != len(streams):
        return {}
    results: dict[str, Any] = {}
    metrics = ("nc_40", "f1@15", "p@5")
    for mk in metrics:
        raw_p = []
        order_b = []
        tmp = {}
        for b in baselines:
            if b == anchor:
                continue
            b_map, b_s = collect_per_case_scores(out_root, tier, streams, splits, b, step)
            if len(b_s) != len(streams):
                continue
            cids = sorted(set(anc_map) & set(b_map))
            va = np.array([anc_map[c][mk] for c in cids])
            vb = np.array([b_map[c][mk] for c in cids])
            st = paired_bootstrap(va, vb, n_boot=5000, seed=42)
            st["n"] = len(cids)
            st["anchor_mean"] = round(float(np.mean(va)), 2)
            st["base_mean"] = round(float(np.mean(vb)), 2)
            tmp[b] = st
            order_b.append(b)
            raw_p.append(st["p"])
        holm_p = holm_adjust(raw_p)
        for b, hp in zip(order_b, holm_p):
            tmp[b]["p_holm"] = hp
        results[mk] = tmp
    return results


def analyze_judge_block(
    out_root: Path,
    tier: str,
    streams: Sequence[str],
    step: int,
    methods: Sequence[str],
    anchor: str,
    doc_map: Mapping[str, str],
) -> dict[str, Any]:
    loaded: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for m in methods:
        st = 0 if m == "zero_shot_llm" else step
        ok_all = True
        by_field: dict[str, list[dict[str, Any]]] = {"syndrome": [], "treatment": []}
        for s in streams:
            jp = out_root / "judge" / tier / s / f"{m}_step{st}.json"
            pp = pred_file(out_root, tier, s, m, step)
            if not (jp.is_file() and pp.is_file()):
                ok_all = False
                break
            jd = json.loads(jp.read_text(encoding="utf-8"))["per_case"]
            pmap = {str(r["case_id"]): r for r in read_jsonl(pp)}
            for cid, pc in jd.items():
                pr = pmap[cid]
                for f in ("syndrome", "treatment"):
                    if f not in pc:
                        continue
                    terms = pr.get(f) or []
                    by_field[f].append({
                        "cid": cid,
                        "doc": doc_map.get(cid, s),
                        "score": float(pc[f].get("score", 0.0)) * 100.0,
                        "equiv": 100.0 if pc[f].get("equivalent") else 0.0,
                        "chars": sum(len(str(t)) for t in terms),
                        "items": len(terms),
                    })
        if not ok_all:
            continue
        loaded[m] = by_field
        summaries[m] = {}
        for f in ("syndrome", "treatment"):
            rows = by_field[f]
            summaries[m][f] = {
                "n": len(rows),
                "score": round(float(np.mean([r["score"] for r in rows])), 2),
                "equiv": round(float(np.mean([r["equiv"] for r in rows])), 2),
                "avg_chars": round(float(np.mean([r["chars"] for r in rows])), 1),
                "avg_items": round(float(np.mean([r["items"] for r in rows])), 2),
            }

    pairwise: dict[str, Any] = {}
    if anchor in loaded:
        for f in ("syndrome", "treatment"):
            pairwise[f] = {}
            for mk in ("score", "equiv"):
                order_b, raw_ps, ols_ps = [], [], []
                tmp = {}
                for b in loaded:
                    if b == anchor:
                        continue
                    ra, rb = loaded[anchor][f], loaded[b][f]
                    ma, mb = {r["cid"]: r for r in ra}, {r["cid"]: r for r in rb}
                    cids = sorted(set(ma) & set(mb))
                    va = np.array([ma[c][mk] for c in cids])
                    vb = np.array([mb[c][mk] for c in cids])
                    raw_s = paired_bootstrap(va, vb, n_boot=5000, seed=42)
                    ols_s = ols_length_controlled(ra, rb, mk, n_boot=3000, seed=42)
                    tmp[b] = {"n": len(cids), "raw": raw_s, "ols": ols_s}
                    order_b.append(b)
                    raw_ps.append(raw_s["p"])
                    ols_ps.append(ols_s["p"])
                for b, rhp, ohp in zip(order_b, holm_adjust(raw_ps), holm_adjust(ols_ps)):
                    tmp[b]["raw"]["p_holm"] = rhp
                    tmp[b]["ols"]["p_holm"] = ohp
                pairwise[f][mk] = tmp

    return {"summaries": summaries, "pairwise": pairwise}


def audit_archskill_cards(out_root: Path) -> dict[str, Any]:
    cdir = out_root / "archskill_v2_cards"
    out: dict[str, Any] = {}
    if not cdir.is_dir():
        return out
    for p in sorted(cdir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        total = len(d)
        ok = sum(1 for v in d.values() if isinstance(v, dict) and v.get("ok"))
        out[p.stem] = {"total": total, "ok": ok, "ok_rate": round(100.0 * ok / max(1, total), 2)}
    return out


def audit_meta_compression(out_root: Path) -> dict[str, Any]:
    mdir = out_root / "meta"
    out: dict[str, Any] = {}
    if not mdir.is_dir():
        return out
    for p in sorted(mdir.glob("*_fast.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        steps = d.get("steps", {})
        if not steps:
            continue
        last_k = str(max(int(k) for k in steps))
        sm = steps[last_k]
        aud = sm.get("archskill_v2_audit", {})
        n_end = int(sm.get("n", 0))
        c_end = int(aud.get("n_cards", 0))
        out[p.stem.replace("_fast", "")] = {
            "n_end": n_end,
            "n_cards_end": c_end,
            "compression_ratio": round(n_end / max(1, c_end), 1),
            "unassigned": int(aud.get("unassigned", 0)),
            "cum_induced": int(aud.get("cum_induced", 0)) if "cum_induced" in aud else None,
        }
    return out


def render_markdown(res: dict[str, Any]) -> str:
    md: list[str] = ["# S2 Real-LLM Fixed-Budget Knowledge Scaling 完整统计与审计报告\n"]
    md.append("> 模型：`DeepSeek-V4.1-Flash`（纯冻结阅读器，零微调） · 独立第五家族裁判：`gpt-5.6-luna`（Route 2 同口径 2-call） · 隔离数据零泄露（未触碰任何冻结 `test` 集）。\n")

    # 1. Card audit
    md.append("## 1. ArchSkill v2 技能卡生成质量与压缩比审计\n")
    md.append("| 数据流 | 历史卡片版本数 | 有效卡 (`ok=True`) | 有效率 | 终点训练规模 N | 终点在库卡数 C | 压缩比 (N/C) | 终点未归属例 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, cv in res["card_audit"].items():
        short_k = k.replace("_induced_cards", "")
        mv = res["compression_audit"].get(short_k, {})
        md.append(
            f"| {short_k} | {cv['total']} | {cv['ok']} | {cv['ok_rate']:.1f}% | "
            f"{mv.get('n_end', '—')} | {mv.get('n_cards_end', '—')} | "
            f"{mv.get('compression_ratio', '—')}× | {mv.get('unassigned', '—')} |"
        )

    # 2. Tier 1 Scaling Curves
    md.append("\n## 2. Tier 1：三医生扩展曲线（100 → 1,800，300 例 P1 固定验证集）\n")
    md.append("| 方法 | N=100 | N=250 | N=500 | N=1000 (NC / F1 / P@5) | N=1800 (NC / F1 / P@5) | Avg Tok |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    order_t1 = [
        "archskill_v2_eb_damr_4", "archskill_v2_centroid", "case_rag_k5", "expel",
        "casebook_25", "faithful_ace", "dynamic_cheatsheet", "reasoning_bank",
        "training_free_grpo", "zero_shot_llm",
    ]
    for m in order_t1:
        if m not in res["tier1_curves"]:
            continue
        row = res["tier1_curves"][m]
        cells = []
        tok = "—"
        for st in TIER1_STEPS:
            d = row.get(str(st))
            if not d:
                cells.append("—")
                continue
            tag = "" if d["n_streams"] == 3 else f" ({d['n_streams']}/3)"
            if st in (1000, 1800):
                cells.append(f"{d['nc_40']:.2f} / {d['f1@15']:.2f} / {d['p@5']:.2f}{tag}")
            else:
                cells.append(f"{d['nc_40']:.2f}{tag}")
            tok = f"{d['prompt_tokens']:.0f}"
        md.append(f"| {m} | " + " | ".join(cells) + f" | {tok} |")

    # 3. Tier 1 Pairwise Bootstrap + Holm
    for step_tag, title in (("step1000", "N=1,000（全部 10 臂严格对齐）"), ("step1800", "N=1,800（全量 8 臂终点）")):
        pw = res["tier1_pairwise"].get(step_tag, {})
        if not pw or not pw.get("nc_40"):
            continue
        md.append(f"\n### 2.{1 if step_tag=='step1000' else 2} Tier 1 配对 Bootstrap (5,000 次) + Holm 校正 — `EB-DAMR-4` vs 各基线 @ {title}\n")
        md.append("| 对照方法 | Δ NC-F1@15 (95% CI) | p_Holm (NC) | Δ F1@15 (95% CI) | p_Holm (F1) | Δ P@5 (95% CI) | p_Holm (P@5) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for b in pw["nc_40"]:
            nc = pw["nc_40"][b]
            f1 = pw["f1@15"][b]
            p5 = pw["p@5"][b]
            md.append(
                f"| {b} | {nc['mean']:+.2f} [{nc['lo']:+.2f}, {nc['hi']:+.2f}] | {nc['p_holm']:.4f} | "
                f"{f1['mean']:+.2f} [{f1['lo']:+.2f}, {f1['hi']:+.2f}] | {f1['p_holm']:.4f} | "
                f"{p5['mean']:+.2f} [{p5['lo']:+.2f}, {p5['hi']:+.2f}] | {p5['p_holm']:.4f} |"
            )

    # 4. Tier 2 Scaling Curves & Pairwise
    for t2_name, steps_t2 in (("gancao", TIER2_GANCAO_STEPS), ("ptm", TIER2_PTM_STEPS)):
        curves = res["tier2_curves"].get(t2_name, {})
        if not curves:
            continue
        md.append(f"\n## 3. Tier 2 ({t2_name.upper()})：500 例隔离验证集扩展曲线\n")
        md.append("| 方法 | " + " | ".join(f"N={s}" for s in steps_t2) + " | 终点 F1@15 | 终点 P@5 | NC@30% / 50% | Avg Tok |")
        md.append("|---|" + "---:|" * (len(steps_t2) + 4))
        for m in [
            "archskill_v2_eb_damr_4", "archskill_v2_centroid", "case_rag_k5",
            "casebook_25", "faithful_ace", "reasoning_bank", "zero_shot_llm",
        ]:
            if m not in curves:
                continue
            row = curves[m]
            cells = []
            last_d = None
            for s in steps_t2:
                d = row.get(str(s))
                if d:
                    cells.append(f"{d['nc_40']:.2f}")
                    last_d = d
                else:
                    cells.append("—")
            if last_d:
                md.append(
                    f"| {m} | " + " | ".join(cells) +
                    f" | {last_d['f1@15']:.2f} | {last_d['p@5']:.2f} | "
                    f"{last_d['nc_30']:.2f} / {last_d['nc_50']:.2f} | {last_d['prompt_tokens']:.0f} |"
                )
        pw2 = res["tier2_pairwise"].get(t2_name, {})
        if pw2 and pw2.get("nc_40"):
            md.append(f"\n### Tier 2 ({t2_name.upper()}) 终点配对 Bootstrap (5,000 次) + Holm 校正 — `EB-DAMR-4` vs 各基线\n")
            md.append("| 对照方法 | Δ NC-F1@15 (95% CI) | p_Holm | Δ F1@15 (95% CI) | p_Holm | Δ P@5 (95% CI) | p_Holm |")
            md.append("|---|---:|---:|---:|---:|---:|---:|")
            for b in pw2["nc_40"]:
                nc, f1, p5 = pw2["nc_40"][b], pw2["f1@15"][b], pw2["p@5"][b]
                md.append(
                    f"| {b} | {nc['mean']:+.2f} [{nc['lo']:+.2f}, {nc['hi']:+.2f}] | {nc['p_holm']:.4f} | "
                    f"{f1['mean']:+.2f} [{f1['lo']:+.2f}, {f1['hi']:+.2f}] | {f1['p_holm']:.4f} | "
                    f"{p5['mean']:+.2f} [{p5['lo']:+.2f}, {p5['hi']:+.2f}] | {p5['p_holm']:.4f} |"
                )

    # 5. Independent Judge Tables + Length-Controlled OLS
    md.append("\n## 4. 独立第五家族裁判 (`gpt-5.6-luna`) 理法评估与长度控制 OLS 审计\n")
    for jkey, jtitle in (
        ("tier1_step1800", "Tier 1 @ N=1,800 (300 例)"),
        ("tier1_step1000", "Tier 1 @ N=1,000 (300 例，含 Faithful ACE / DC-Cu)"),
        ("tier2_gancao_step18000", "Tier 2 Gancao @ N=18,000 (500 例，跨 10 医生)"),
    ):
        jb = res["judge"].get(jkey, {})
        if not jb or not jb.get("summaries"):
            continue
        md.append(f"\n### 4.{jkey} — {jtitle}\n")
        md.append("| 方法 | 证候分 (%) | 证候等价 (%) | 证候字/条 | 治法分 (%) | 治法等价 (%) | 治法字/条 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for m, sm in jb["summaries"].items():
            sy, tr = sm["syndrome"], sm["treatment"]
            md.append(
                f"| {m} | {sy['score']:.2f} | {sy['equiv']:.1f} | {sy['avg_chars']:.1f}ch / {sy['avg_items']:.2f} | "
                f"{tr['score']:.2f} | {tr['equiv']:.1f} | {tr['avg_chars']:.1f}ch / {tr['avg_items']:.2f} |"
            )
        pwj = jb.get("pairwise", {})
        if pwj:
            md.append(f"\n**`EB-DAMR-4` vs 各基线配对差值与 `chars + items + doctor` 固定效应 OLS 控制结果**\n")
            md.append("| 维度 | 指标 | 对照方法 | 原始 Δ (95% CI) | Raw p_Holm | OLS 控制后 Δ (95% CI) | OLS p_Holm |")
            md.append("|---|---|---|---:|---:|---:|---:|")
            for f in ("syndrome", "treatment"):
                for mk in ("score", "equiv"):
                    for b, v in pwj.get(f, {}).get(mk, {}).items():
                        r, o = v["raw"], v["ols"]
                        md.append(
                            f"| {f} | {mk} | {b} | {r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p_holm']:.4f} | "
                            f"{o['mean']:+.2f} [{o['lo']:+.2f}, {o['hi']:+.2f}] | {o['p_holm']:.4f} |"
                        )

    return "\n".join(md) + "\n"


def main() -> None:
    out_root = S2_ROOT
    tr_gc, va_gc, _ = load_isolated_gancao()
    tr_ptm, va_ptm = load_isolated_ptm()
    doc_map = {str(r["case_id"]): str(r.get("doctor_id", "unk")) for r in va_gc}

    t1_splits = {d: get_tier1_doctor_split(tr_gc, va_gc, d) for d in DOCS}
    t2_splits = {
        "gancao": get_tier2_gancao_split(tr_gc, va_gc),
        "ptm": get_tier2_ptm_split(tr_ptm, va_ptm),
    }

    # Discover all methods
    t1_methods = sorted({
        p.stem.rsplit("_step", 1)[0]
        for d in DOCS
        for p in (out_root / "preds/tier1" / d).glob("*.jsonl")
    })
    t1_curves: dict[str, dict[str, Any]] = {}
    for m in t1_methods:
        t1_curves[m] = {}
        for st in TIER1_STEPS:
            pc, streams_ok = collect_per_case_scores(out_root, "tier1", DOCS, t1_splits, m, st)
            if streams_ok:
                agg = aggregate_scores(pc)
                agg["n_streams"] = len(streams_ok)
                agg["n_cases"] = len(pc)
                t1_curves[m][str(st)] = agg

    t1_pairwise = {
        "step1000": run_pairwise_rx_tests(out_root, "tier1", DOCS, t1_splits, 1000, "archskill_v2_eb_damr_4", t1_methods),
        "step1800": run_pairwise_rx_tests(out_root, "tier1", DOCS, t1_splits, 1800, "archskill_v2_eb_damr_4", t1_methods),
    }

    t2_curves: dict[str, dict[str, Any]] = {}
    t2_pairwise: dict[str, Any] = {}
    for t2_name, steps_t2 in (("gancao", TIER2_GANCAO_STEPS), ("ptm", TIER2_PTM_STEPS)):
        pdir = out_root / "preds/tier2" / t2_name
        ms = sorted({p.stem.rsplit("_step", 1)[0] for p in pdir.glob("*.jsonl")}) if pdir.is_dir() else []
        t2_curves[t2_name] = {}
        for m in ms:
            t2_curves[t2_name][m] = {}
            for st in steps_t2:
                pc, ok_s = collect_per_case_scores(out_root, "tier2", [t2_name], t2_splits, m, st)
                if ok_s:
                    agg = aggregate_scores(pc)
                    agg["n_cases"] = len(pc)
                    t2_curves[t2_name][m][str(st)] = agg
        t2_pairwise[t2_name] = run_pairwise_rx_tests(
            out_root, "tier2", [t2_name], t2_splits, steps_t2[-1], "archskill_v2_eb_damr_4", ms
        )

    # Judge blocks
    all_j_t1_1800 = [
        "archskill_v2_eb_damr_4", "archskill_v2_centroid", "case_rag_k5", "expel",
        "casebook_25", "reasoning_bank", "training_free_grpo", "zero_shot_llm",
    ]
    all_j_t1_1000 = [
        "archskill_v2_eb_damr_4", "faithful_ace", "dynamic_cheatsheet",
        "expel", "reasoning_bank", "training_free_grpo", "zero_shot_llm",
    ]
    all_j_t2_18000 = [
        "archskill_v2_eb_damr_4", "archskill_v2_centroid", "case_rag_k5",
        "casebook_25", "faithful_ace", "reasoning_bank", "zero_shot_llm",
    ]
    judge_res = {
        "tier1_step1800": analyze_judge_block(out_root, "tier1", DOCS, 1800, all_j_t1_1800, "archskill_v2_eb_damr_4", doc_map),
        "tier1_step1000": analyze_judge_block(out_root, "tier1", DOCS, 1000, all_j_t1_1000, "archskill_v2_eb_damr_4", doc_map),
        "tier2_gancao_step18000": analyze_judge_block(out_root, "tier2", ["gancao"], 18000, all_j_t2_18000, "archskill_v2_eb_damr_4", doc_map),
    }

    res = {
        "card_audit": audit_archskill_cards(out_root),
        "compression_audit": audit_meta_compression(out_root),
        "tier1_curves": t1_curves,
        "tier1_pairwise": t1_pairwise,
        "tier2_curves": t2_curves,
        "tier2_pairwise": t2_pairwise,
        "judge": judge_res,
    }
    atomic_write_json(out_root / "analysis_s2_final.json", res)
    md = render_markdown(res)
    (out_root / "report_s2_final_zh.md").write_text(md, encoding="utf-8")
    print(f"[S2][ANALYSIS] Wrote analysis_s2_final.json & report_s2_final_zh.md ({len(md)} chars)", flush=True)


if __name__ == "__main__":
    main()
