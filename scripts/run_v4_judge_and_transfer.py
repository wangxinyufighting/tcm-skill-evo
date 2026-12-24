"""Fast independent cross-family Rationale Judge & Zero-Weight Teachability for ArchSkill v4.

1. Independent Cross-Family Rationale Judge (`workbuddy-ai/kimi-k3.2-flash`, Moonshot Kimi family,
   completely independent from DeepSeek reader):
   - Scores sealed `v4_full`, `S2 v2`, and `S2 Case-RAG-5` identically on Tier 1 (n=300) and
     Tier 2 Gancao (n=500) with paired bootstrap (5,000 resamples, seed=42), Holm correction,
     and length/item/doctor-FE OLS control.
   - Audits inter-judge calibration (Pearson r, Spearman rho, Cohen's kappa) against sealed
     `gpt-5.6-luna` scores on the identical 800 `S2 v2` cases.
2. Cross-Family Zero-Weight Teachability on Tier 1 (n=300):
   - Transfers DeepSeek-induced `ArchSkill v4` cards directly to frozen `kimi-k3.2-flash` and
     `glm-5.4` (Zero-Shot vs `v4_full`, pre-reveal `seal()` before scoring).
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rskill" / "methods"))

import analyze_s2_final as s2
from rskill.data import HerbNormalizer
from rskill.metrics import LLMRationaleJudge
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, check_rows, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt

V4_LLM_DIR = engine.ROOT / "runs" / "scaling_v4" / "v4_1_llm"
OUT = engine.ROOT / "runs" / "scaling_v4" / "v4_2_judge_transfer"
KEYS = ("nc_f1@15", "f1@15", "p@5")
write = engine.atomic_write_json
read_rows = engine.read_jsonl


def _make_proxy_pool(model: str, db_path: Path, journal: Path, workers: int, protocol: dict, max_tokens: int) -> RequestPool:
    client, traffic = engine.make_workbuddy_client(db_path, workers=workers, max_tokens=max_tokens)
    client.model = model
    return RequestPool(client, traffic, workers, protocol, journal)


class _PoolJudgeAdapter:
    def __init__(self, pool: RequestPool, model_tag: str):
        self.pool = pool
        self.model_tag = model_tag

    def chat_json(self, messages_in, *, task, sample_id, **kwargs):
        def validate(obj):
            if (type(obj.get("equivalent")) is bool and type(obj.get("score")) in (int, float)
                    and 0 <= obj["score"] <= 1 and type(obj.get("matched_gold_count")) is int):
                return obj
            return None

        result = self.pool.submit(task, digest(sample_id), messages_in, validate, (256, 384)).result()
        return SimpleNamespace(ok=True, data=result, raw="", endpoint_id=self.model_tag)


def _cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a_bin = (a > 0.5).astype(int)
    b_bin = (b > 0.5).astype(int)
    po = float(np.mean(a_bin == b_bin))
    pa = float(np.mean(a_bin))
    pb = float(np.mean(b_bin))
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    return (po - pe) / max(1e-9, 1.0 - pe)


def _load_tier_splits(norm: HerbNormalizer):
    g_tr, g_va, *_ = engine.load_isolated_gancao(norm)
    def _fmt(rows):
        return [
            {
                "case_id": str(r["case_id"]),
                "text_key": str(r["text_key"]),
                "doctor_id": str(r.get("doctor_id", "")),
                "split": str(r["split"]),
                "text": str(r["text"]),
                "herbs": tuple(norm.normalize_list(r["herbs"])),
            }
            for r in rows
        ]
    t1 = []
    for doc in engine.DOCS:
        tr, va = engine.get_tier1_doctor_split(g_tr, g_va, doc)
        t1.append((doc, _fmt(tr[:1800]), _fmt(va)))
    tr2, va2 = engine.get_tier2_gancao_split(g_tr, g_va, val_per_doc=50, seed=42)
    t2 = [("Gancao", _fmt(tr2), _fmt(va2))]
    return {"tier1": t1, "tier2_gancao": t2}


def run_independent_judge(tier_splits: dict, judge_model: str, workers: int) -> dict[str, Any]:
    """Run independent cross-family Judge on sealed v4_full, S2 v2, and S2 Case-RAG-5."""
    gold_all = {r["case_id"]: r for r in read_rows(engine.GC_GOLD)}
    protocol = {"task": "v4_independent_judge", "judge_model": judge_model, "version": "1"}
    pool = _make_proxy_pool(judge_model, OUT / "judge_kimi.sqlite", OUT / "judge_requests.jsonl", workers, protocol, 384)

    out_summary: dict[str, Any] = {"judge_model": judge_model, "tiers": {}, "calibration_vs_gpt56": {}}
    cal_a_s, cal_b_s, cal_ae_s, cal_be_s = [], [], [], []
    cal_a_t, cal_b_t, cal_ae_t, cal_be_t = [], [], [], []

    try:
        for tier, flows in tier_splits.items():
            s2_tier = "tier1" if tier == "tier1" else "tier2"
            s2_step = 1800 if tier == "tier1" else 18000
            ids: list[str] = []
            doctors: dict[str, str] = {}
            arm_preds: dict[str, dict[str, dict]] = {"v4_full": {}, "v2": {}, "case_rag_5": {}}
            luna_v2: dict[str, dict] = {}

            for flow, _, va_rows in flows:
                p_v4 = V4_LLM_DIR / tier / flow / "v4_full_predictions.jsonl"
                rec = read(V4_LLM_DIR / tier / flow / "v4_full_sealed.json")
                if rec["sha256"] != engine.sha256_file(p_v4):
                    raise ValueError(f"Unsealed v4_full predictions for {tier}/{flow}")
                for r in read_rows(p_v4):
                    arm_preds["v4_full"][r["case_id"]] = r
                for r in read_rows(engine.S2_OUT / "preds" / s2_tier / flow.lower() / f"archskill_v2_eb_damr_4_step{s2_step}.jsonl"):
                    arm_preds["v2"][r["case_id"]] = r
                for r in read_rows(engine.S2_OUT / "preds" / s2_tier / flow.lower() / f"case_rag_k5_step{s2_step}.jsonl"):
                    arm_preds["case_rag_5"][r["case_id"]] = r
                luna_v2.update(read(engine.S2_OUT / "judge" / s2_tier / flow.lower() / f"archskill_v2_eb_damr_4_step{s2_step}.json")["per_case"])
                for r in va_rows:
                    ids.append(r["case_id"])
                    doctors[r["case_id"]] = r["doctor_id"]

            # Submit all 3 arms x len(ids) x 2 fields concurrently
            judge_map = {
                arm: LLMRationaleJudge(_PoolJudgeAdapter(pool, judge_model), task_prefix=f"j_{tier}_{arm}")
                for arm in ("v4_full", "v2", "case_rag_5")
            }
            jobs = [(arm, cid, fld) for arm in ("v4_full", "v2", "case_rag_5") for cid in ids for fld in ("syndrome", "treatment")]

            def _one(job):
                arm, cid, fld = job
                p_list = [clean(t) for t in arm_preds[arm][cid][fld]]
                g_list = [clean(t) for t in gold_all[cid].get(fld, [])]
                return arm, cid, fld, judge_map[arm].judge(cid, fld, p_list, g_list)

            scored = {arm: {cid: {} for cid in ids} for arm in ("v4_full", "v2", "case_rag_5")}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for arm, cid, fld, r_j in ex.map(_one, jobs):
                    if not r_j["ok"]:
                        raise ValueError(f"Judge failed: {arm}/{cid}/{fld}")
                    scored[arm][cid][fld] = r_j
            write(OUT / f"judge_{tier}.json", scored)

            # Calibration check against sealed gpt-5.6-luna on S2 v2
            for cid in ids:
                if cid in luna_v2:
                    cal_a_s.append(float(scored["v2"][cid]["syndrome"]["score"]))
                    cal_b_s.append(float(luna_v2[cid]["syndrome"]["score"]))
                    cal_ae_s.append(float(scored["v2"][cid]["syndrome"]["equivalent"]))
                    cal_be_s.append(float(luna_v2[cid]["syndrome"]["equivalent"]))
                    cal_a_t.append(float(scored["v2"][cid]["treatment"]["score"]))
                    cal_b_t.append(float(luna_v2[cid]["treatment"]["score"]))
                    cal_ae_t.append(float(scored["v2"][cid]["treatment"]["equivalent"]))
                    cal_be_t.append(float(luna_v2[cid]["treatment"]["equivalent"]))

            # Compute paired + OLS tables
            t_out: dict[str, Any] = {"n": len(ids), "means": {}, "paired": {}}
            for arm in ("v4_full", "v2", "case_rag_5"):
                t_out["means"][arm] = {}
                for fld in ("syndrome", "treatment"):
                    t_out["means"][arm][fld] = {
                        "score": round(float(np.mean([scored[arm][cid][fld]["score"] * 100.0 for cid in ids])), 2),
                        "equiv": round(float(np.mean([scored[arm][cid][fld]["equivalent"] * 100.0 for cid in ids])), 2),
                        "avg_chars": round(float(np.mean([sum(len(str(x)) for x in arm_preds[arm][cid][fld]) for cid in ids])), 1),
                    }

            for ctrl in ("v2", "case_rag_5"):
                cmp = {}
                for fld in ("syndrome", "treatment"):
                    def _recs(arm_k):
                        return [
                            {
                                "cid": cid,
                                "doc": doctors[cid],
                                "chars": sum(len(str(x)) for x in arm_preds[arm_k][cid][fld]),
                                "items": len(arm_preds[arm_k][cid][fld]),
                                "score": float(scored[arm_k][cid][fld]["score"]) * 100.0,
                                "equiv": float(scored[arm_k][cid][fld]["equivalent"]) * 100.0,
                            }
                            for cid in ids
                        ]
                    ra, rb = _recs("v4_full"), _recs(ctrl)
                    cmp[fld] = {}
                    for m in ("score", "equiv"):
                        xa = np.array([r[m] for r in ra], dtype=float)
                        xb = np.array([r[m] for r in rb], dtype=float)
                        cmp[fld][m] = {
                            "raw": s2.paired_bootstrap(xa, xb, 5000, 42),
                            "ols": s2.ols_length_controlled(ra, rb, m, 3000, 42),
                        }
                for kind in ("raw", "ols"):
                    rows_p = [cmp[f][m][kind] for f in ("syndrome", "treatment") for m in ("score", "equiv")]
                    for rp, ph in zip(rows_p, s2.holm_adjust([v["p"] for v in rows_p])):
                        rp["p_holm"] = ph
                t_out["paired"][f"v4_full_vs_{ctrl}"] = cmp
            out_summary["tiers"][tier] = t_out
            print(f"[JUDGE {tier}] {json.dumps(t_out['means'], ensure_ascii=False)}", flush=True)
    finally:
        out_summary["usage"] = pool.snapshot()
        pool.close()

    if cal_a_s:
        out_summary["calibration_vs_gpt56"] = {
            "n_common_v2": len(cal_a_s),
            "syndrome": {
                "pearson_r": round(float(pearsonr(cal_a_s, cal_b_s)[0]), 4),
                "spearman_rho": round(float(spearmanr(cal_a_s, cal_b_s)[0]), 4),
                "kappa": round(_cohen_kappa(np.array(cal_ae_s), np.array(cal_be_s)), 4),
            },
            "treatment": {
                "pearson_r": round(float(pearsonr(cal_a_t, cal_b_t)[0]), 4),
                "spearman_rho": round(float(spearmanr(cal_a_t, cal_b_t)[0]), 4),
                "kappa": round(_cohen_kappa(np.array(cal_ae_t), np.array(cal_be_t)), 4),
            },
        }
    write(OUT / "judge_summary_v4.json", out_summary)
    return out_summary


def _zero_shot_prompt(patient_text: str) -> str:
    schema = {"syndrome": ["证候"], "treatment": ["治法"], "formula": "方名或方义", "herbs": ["规范中药名"], "reasoning": "简短理由"}
    return (
        "请根据患者完整四诊病历进行中医辨证论治，输出证候、治法、方名/方义及按临床主次排序的 15 味规范中药（纯字符串数组，无重复）。"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块。\n"
        f"输出字段：{json.dumps(schema, ensure_ascii=False, separators=(',', ':'))}\n"
        f"病历：{patient_text}"
    )


def run_cross_family_transfer(
    tier1_flows: list[tuple[str, list[dict], list[dict]]],
    students: list[str],
    norm: HerbNormalizer,
    workers: int,
) -> dict[str, Any]:
    """Transfer DeepSeek-induced ArchSkill v4 cards zero-weight to independent frozen student families."""
    # Preload exact v4_full routed cards, weights, modes, and card objects from V4_LLM_DIR!
    flow_ctx = {}
    for doc, tr_rows, va_rows in tier1_flows:
        fdir = V4_LLM_DIR / "tier1" / doc
        v4_preds = {r["case_id"]: r for r in read_rows(fdir / "v4_full_predictions.jsonl")}
        # Load cards from S3 + v4 caches by uid
        cards_by_uid: dict[int, dict] = {}
        for croot in (engine.ROOT / "runs/scaling_s3/s3_1_llm/tier1" / doc / "cards", fdir / "cards"):
            if croot.is_dir():
                for p in sorted(croot.glob("*.json")):
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        u = int(obj["uid"])
                        if u not in cards_by_uid or int(obj.get("version", 0)) >= int(cards_by_uid[u].get("version", 0)):
                            cards_by_uid[u] = obj
        ledgers_sample = {int(x["uid"]): x for x in read(fdir / "growth_ledgers_sample.json")} if (fdir / "growth_ledgers_sample.json").exists() else {}
        cores = s2.core_herbs(tr_rows, threshold=0.40)
        flow_ctx[doc] = {"va": va_rows, "v4_preds": v4_preds, "cards": cards_by_uid, "ledgers": ledgers_sample, "cores": cores}

    transfer_out: dict[str, Any] = {}
    for student in students:
        s_tag = student.replace("/", "_").replace(":", "_")
        sdir = OUT / "transfer" / s_tag
        sdir.mkdir(parents=True, exist_ok=True)
        protocol = {"task": "v4_cross_family_transfer", "student": student, "source_teacher": "deepseek-v4.1-flash"}
        pool = _make_proxy_pool(student, sdir / "cache.sqlite", sdir / "requests.jsonl", workers, protocol, 2048)

        try:
            for arm in ("zero_shot", "v4_full"):
                p_path = sdir / f"{arm}_predictions.jsonl"
                s_path = sdir / f"{arm}_sealed.json"
                all_ids = [r["case_id"] for doc, _, va in tier1_flows for r in va]
                if p_path.exists() and s_path.exists() and read(s_path)["sha256"] == engine.sha256_file(p_path):
                    continue
                jobs = []
                for doc, _, va_rows in tier1_flows:
                    ctx = flow_ctx[doc]
                    for row in va_rows:
                        cid = row["case_id"]
                        if arm == "zero_shot":
                            prompt = _zero_shot_prompt(clean(row["text"]))
                        else:
                            ref = ctx["v4_preds"][cid]
                            uids = [int(u) for u in ref["card_uids"]]
                            sel_cards = [ctx["cards"][u] for u in uids]
                            nw = ref["route_weights"]
                            mode = ref["composition_mode"]
                            sel_led = [ctx["ledgers"].get(u) for u in uids]
                            prompt = build_v4_reader_prompt(clean(row["text"]), sel_cards, nw, mode, ledger_records=sel_led)
                        fut = pool.submit(
                            f"tr_{s_tag}_{arm}",
                            [student, arm, doc, digest(cid)],
                            messages(_READER_SYSTEM_PROMPT, prompt),
                            lambda data: normalize_reader(data, norm),
                            (1024, 2048),
                        )
                        jobs.append((doc, row, fut))
                rows_out = []
                for doc, row, fut in jobs:
                    rows_out.append({"case_id": row["case_id"], "doctor_id": doc, "student": student, "arm": arm, **fut.result()})
                receipt = seal(p_path, rows_out, all_ids)
                receipt["sealed_utc"] = datetime.now(timezone.utc).isoformat()
                write(s_path, receipt)
                print(f"[TRANSFER {student} / {arm}] Sealed {len(rows_out)} predictions", flush=True)
        finally:
            usage = pool.snapshot()
            pool.close()

        # Score strictly after sealing
        zs_map = {r["case_id"]: r for r in read_rows(sdir / "zero_shot_predictions.jsonl")}
        v4_map = {r["case_id"]: r for r in read_rows(sdir / "v4_full_predictions.jsonl")}
        vals = []
        for doc, _, va_rows in tier1_flows:
            cores = flow_ctx[doc]["cores"]
            for r in va_rows:
                cid = r["case_id"]
                vals.append({
                    "doc": doc,
                    "zero_shot": score(zs_map[cid]["herbs"], r["herbs"], cores),
                    "v4_full": score(v4_map[cid]["herbs"], r["herbs"], cores),
                })
        paired = {}
        for i, k in enumerate(KEYS):
            a = np.array([v["v4_full"][i] for v in vals]) * 100.0
            b = np.array([v["zero_shot"][i] for v in vals]) * 100.0
            paired[k] = {
                "v4_full": round(float(a.mean()), 2),
                "zero_shot": round(float(b.mean()), 2),
                "delta": round(float((a - b).mean()), 2),
                "bootstrap": s2.paired_bootstrap(a, b, 5000, 42),
            }
        for x, ph in zip(paired.values(), s2.holm_adjust([x["bootstrap"]["p"] for x in paired.values()])):
            x["bootstrap"]["p_holm"] = ph
        transfer_out[student] = {"n": len(vals), "paired": paired, "usage": usage}
        print(f"[TRANSFER EVAL {student}] {json.dumps({k: {m: v[m] for m in ('zero_shot','v4_full','delta')} for k, v in paired.items()})}", flush=True)

    write(OUT / "transfer_summary_v4.json", transfer_out)
    return transfer_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_model", default="workbuddy-ai/kimi-k3.2-flash")
    ap.add_argument("--students", default="workbuddy-ai/kimi-k3.2-flash,workbuddy-ai/glm-5.4")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    norm = HerbNormalizer()
    tier_splits = _load_tier_splits(norm)

    j_res = run_independent_judge(tier_splits, args.judge_model, args.workers)
    students = [s.strip() for s in args.students.split(",") if s.strip()]
    tr_res = run_cross_family_transfer(tier_splits["tier1"], students, norm, args.workers)

    # Render concise Chinese report
    lines = [
        "# ArchSkill v4 (RSME) 独立跨家族理法裁判与零权重跨家族可教性报告",
        "",
        f"> 独立裁判模型：`{args.judge_model}`（Moonshot Kimi 家族，与 DeepSeek 阅读器完全异构）· 总耗时 `{time.time()-t0:.1f}s`。",
        "",
        "## 1. 裁判一致性校准（`kimi-k3.2-flash` vs 封存 `gpt-5.6-luna`，共同 `S2 v2` 病例 `n=800`）",
        "",
        f"- 证候：Pearson $r = {j_res['calibration_vs_gpt56']['syndrome']['pearson_r']}$，Spearman $\\rho = {j_res['calibration_vs_gpt56']['syndrome']['spearman_rho']}$，Cohen $\\kappa = {j_res['calibration_vs_gpt56']['syndrome']['kappa']}$",
        f"- 治法：Pearson $r = {j_res['calibration_vs_gpt56']['treatment']['pearson_r']}$，Spearman $\\rho = {j_res['calibration_vs_gpt56']['treatment']['spearman_rho']}$，Cohen $\\kappa = {j_res['calibration_vs_gpt56']['treatment']['kappa']}$",
        "",
        "## 2. 独立理法裁判结果（同裁判同批配对 + 长度/条目/医生固定效应 OLS 控制）",
        "",
        "| 层级 (n) | 维度 | `Case-RAG-5` (分/等价%) | `S2 v2` (分/等价%) | **`v4_full` (分/等价%)** | v4 vs Case-RAG-5 原始 Δ (Holm p) | v4 vs Case-RAG-5 OLS Δ (Holm p) | v4 vs v2 原始 Δ (Holm p) |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for tier, td in j_res["tiers"].items():
        for fld in ("syndrome", "treatment"):
            mc = td["means"]["case_rag_5"][fld]
            mv2 = td["means"]["v2"][fld]
            mv4 = td["means"]["v4_full"][fld]
            pr = td["paired"]["v4_full_vs_case_rag_5"][fld]
            pv = td["paired"]["v4_full_vs_v2"][fld]
            lines.append(
                f"| {tier} ({td['n']}) | {fld} | {mc['score']:.2f} / {mc['equiv']:.1f} | {mv2['score']:.2f} / {mv2['equiv']:.1f} "
                f"| **{mv4['score']:.2f} / {mv4['equiv']:.1f}** "
                f"| {pr['score']['raw']['mean']:+.2f} ({pr['score']['raw']['p_holm']:.4f}) / eq {pr['equiv']['raw']['mean']:+.1f} ({pr['equiv']['raw']['p_holm']:.4f}) "
                f"| {pr['score']['ols']['mean']:+.2f} ({pr['score']['ols']['p_holm']:.4f}) / eq {pr['equiv']['ols']['mean']:+.1f} ({pr['equiv']['ols']['p_holm']:.4f}) "
                f"| {pv['score']['raw']['mean']:+.2f} ({pv['score']['raw']['p_holm']:.4f}) |"
            )

    lines += [
        "",
        "## 3. 跨家族零权重可教性（DeepSeek 归纳的 `v4` 技能卡 $\\to$ 异构冻结学生模型，Tier 1 `n=300`）",
        "",
        "| 异构学生模型 | 裸考 (`NC / F1 / P@5`) | **读 `v4` 技能卡 (`NC / F1 / P@5`)** | 增益 Δ (`NC / F1 / P@5`, pp) | Holm p (`NC / F1 / P@5`) |",
        "|---|---:|---:|---:|---|",
    ]
    for stu, sd in tr_res.items():
        p = sd["paired"]
        lines.append(
            f"| `{stu}` | {p['nc_f1@15']['zero_shot']:.2f} / {p['f1@15']['zero_shot']:.2f} / {p['p@5']['zero_shot']:.2f} "
            f"| **{p['nc_f1@15']['v4_full']:.2f} / {p['f1@15']['v4_full']:.2f} / {p['p@5']['v4_full']:.2f}** "
            f"| **{p['nc_f1@15']['delta']:+.2f} / {p['f1@15']['delta']:+.2f} / {p['p@5']['delta']:+.2f}** "
            f"| {p['nc_f1@15']['bootstrap']['p_holm']:.4f} / {p['f1@15']['bootstrap']['p_holm']:.4f} / {p['p@5']['bootstrap']['p_holm']:.4f} |"
        )

    rep = "\n".join(lines) + "\n"
    (OUT / "report_v4_2_zh.md").write_text(rep, encoding="utf-8")
    print("\n" + rep, flush=True)


if __name__ == "__main__":
    main()
