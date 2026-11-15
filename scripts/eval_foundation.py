"""第 1 步：先修底座。同一批 test500 上做四组对比，确认底座回到约 0.39 再做技能。

组别（同一中性提示词、同一模型，只改参考材料）：
  zeroshot     只有病例原文
  empty        原文 + 空的【候选药表】栏（隔离"多一栏材料"本身的影响）
  table        原文 + 候选药表（药–症关系，按覆盖本例症状数排序）
  table_cases  原文 + 候选药表 + 全训练集相似医案（前 5，排除自己）
  cases        （可选）原文 + 全训练集相似医案，相当于 CaseRAG all_train，用于拆分两种材料的贡献

生成时不要求逐药引用；依据核查放到事后评分：KnowledgeJudge 的症状覆盖 / 有据用药比例 / 配伍风险，
以及处方落在候选药表、相似医案里的比例。

  python scripts/eval_foundation.py --out runs/foundation_test500 --set llm.workers=8
  python scripts/eval_foundation.py --out runs/foundation_mock --llm mock --n 20      # 流程检查，不花钱
  python scripts/eval_foundation.py --out runs/foundation_test500 --arms table_cases,cases   # 追加组别

同一 --out 重跑：已完成的组直接读结果；未完成的组重新请求（已付费的请求走 sqlite 缓存）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.decision import PrecedentIndex
from tcmskill.foundation import (
    FoundationPolicy,
    FoundationRetriever,
    install_mock_handler,
)
from tcmskill.foundation.judge import RANK_NS, category_f1, rank_metrics
from tcmskill.foundation.policy import FOUNDATION_RX_SYSTEM, build_user
from tcmskill.knowledge import digest
from tcmskill.knowledge_evolution import atomic_json, load_kb
from tcmskill.knowledge_policy import KnowledgeJudge
from tcmskill.llm import build_llm
from tcmskill.metrics import paired_bootstrap, prf
from tcmskill.utils import setup_logging

ARMS = {"zeroshot": (False, False, False), "empty": (True, False, False), "table": (True, True, False),
        "table_cases": (True, True, True), "cases": (False, False, True)}   # (表栏出现, 表有内容, 医案)
COMPARE = [("empty", "zeroshot"), ("table", "empty"), ("table_cases", "table"), ("table_cases", "cases"),
           ("cases", "zeroshot")]
SUBSETS = [("overall", "全部"), ("dedup", "去重"), ("near_dup", "近重复"), ("prec_unique", "唯一先例"),
           ("prec_ambiguous", "先例歧义"), ("prec_none", "无先例"), ("prev_rare", "rare")]


def subsets(res, cids):
    """与 scripts/evaluate.py 相同的定义；先例按清洗后的主治描述判断，与实验记录里的数字口径一致。"""
    mode = res.input_mode
    res.input_mode = "description"
    try:
        pidx = PrecedentIndex(res, res.splits["train"])
        kinds = {c: pidx.lookup(res.cases[c])[0] for c in cids}
    finally:
        res.input_mode = mode
    out = {"overall": set(cids)}
    for c in cids:
        flags = res.cases[c].flags or {}
        out.setdefault("near_dup" if flags.get("near_dup") else "dedup", set()).add(c)
        out.setdefault(f"prec_{kinds[c]}", set()).add(c)
        if flags.get("prev_bucket"):
            out.setdefault(f"prev_{flags['prev_bucket']}", set()).add(c)
    return out


def frac(pred, pool):
    return (sum(h in pool for h in pred) / len(pred)) if pred else None


def score_row(judge, res, case, output, table, cases):
    a = judge.evaluate(res.text(case), output, case.herbs)
    s = dict(a["scores"])
    gold = set(case.herbs)
    table_herbs = {r["herb"] for r in table or []}
    case_herbs = {h for r in cases or [] for h in r["herbs"]}
    pred = output["herbs"]
    # 事后核查（不影响生成）：处方有多少落在给出的材料里；材料本身覆盖了原方多少（材料质量诊断，用到原方）
    s["pred_in_table"] = frac(pred, table_herbs) if table else None
    s["pred_in_cases"] = frac(pred, case_herbs) if cases else None
    s["copy_c1"] = float(set(pred) == set(cases[0]["herbs"])) if cases else None
    s["table_gold_recall"] = (len(gold & table_herbs) / len(gold)) if table and gold else None
    s["cases_gold_recall"] = (len(gold & case_herbs) / len(gold)) if cases and gold else None
    s["c1_sim"] = cases[0]["sim"] if cases else None
    s["category_f1"] = category_f1(pred, case.herbs, res.herb_info.categories) if output["ok"] else 0.0
    s.update(rank_metrics(pred if output["ok"] else [], case.herbs))
    return {"cid": case.cid, "output": output, "scores": s,
            "support": {k: a["support"][k] for k in ("positive_terms", "covered_terms", "unknown_herbs")}}


def summarize(rows, subs):
    by = {r["cid"]: r["scores"] for r in rows}
    out = {}
    for name, _ in SUBSETS:
        ids = [c for c in by if c in subs.get(name, set())]
        if not ids:
            continue
        keys = sorted({k for c in ids for k, v in by[c].items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        agg = {"n": len(ids)}
        for k in keys:
            vals = [by[c][k] for c in ids if by[c].get(k) is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        out[name] = agg
    return out


def reference_rows(retriever, res, cases_list, subs):
    """不调 LLM 的参照：照抄最相似医案 C1（全训练集）。"""
    neigh = retriever.similar_cases(cases_list, 1)
    f1 = {}
    for c, nb in zip(cases_list, neigh):
        f1[c.cid] = prf(nb[0]["herbs"] if nb else [], c.herbs)[2]
    return {name: float(np.mean([f1[c] for c in f1 if c in subs.get(name, set())]))
            for name, _ in SUBSETS if any(c in subs.get(name, set()) for c in f1)}


def report(summary, refs, comparisons, args, usage):
    lines = [f"# 底座四组对比（{args.split} 前 {args.n} 例，同一中性提示词）", ""]
    head = "| 组别 | " + " | ".join(t for _, t in SUBSETS) + " | P | R | 味数 | 有效率 | soft F1 | 治法级 F1 | 处方在表内 | 处方在医案内 | 照抄 C1 |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]

    def g(d, k, digits=3):
        v = d.get(k) if d else None
        return "—" if v is None else f"{v:.{digits}f}"

    for arm, s in summary.items():
        o = s.get("overall", {})
        cells = [g(s.get(name), "f1") for name, _ in SUBSETS]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {g(o, 'p')} | {g(o, 'r')} | {g(o, 'len_pred', 1)} | "
                     f"{g(o, 'valid_output')} | {g(o, 'soft_f1_optimal')} | {g(o, 'category_f1')} | {g(o, 'pred_in_table')} | {g(o, 'pred_in_cases')} | {g(o, 'copy_c1')} |")
    lines.append("| 参照：照抄 C1（不调 LLM） | " + " | ".join(f"{refs[n]:.3f}" if n in refs else "—" for n, _ in SUBSETS)
                 + " | — | — | — | — | — | — | — | — | 1.000 |")
    lines += ["", "## 材料质量（事后诊断，用到原方）", "", "| 组别 | 候选药表覆盖原方 | 前 5 医案合并覆盖原方 | C1 相似度 | 症状覆盖率 | 有据用药比例 | 配伍风险数 |",
              "|---|---|---|---|---|---|---|"]
    for arm, s in summary.items():
        o = s.get("overall", {})
        lines.append(f"| {arm} | {g(o, 'table_gold_recall')} | {g(o, 'cases_gold_recall')} | {g(o, 'c1_sim')} | "
                     f"{g(o, 'symptom_coverage')} | {g(o, 'supported_herb_fraction')} | {g(o, 'risk_flags')} |")
    rank_keys = [f"{m}@{n}" for n in RANK_NS for m in ("p", "r", "ndcg")]
    lines += ["", "## 排序指标（按处方给出的药物顺序；全部 / 无先例）", "",
              "| 组别 | " + " | ".join(rank_keys) + " |", "|---|" + "---|" * len(rank_keys)]
    for arm, s in summary.items():
        o, nn = s.get("overall", {}), s.get("prec_none", {})
        lines.append(f"| {arm} | " + " | ".join(f"{g(o, k)} / {g(nn, k)}" for k in rank_keys) + " |")
    if comparisons:
        lines += ["", "## 配对 bootstrap（F1，全部 / 去重 / 无先例）", "", "| 比较 | ΔF1 | 95% CI | p | 去重 Δ | 无先例 Δ |", "|---|---|---|---|---|---|"]
        for c in comparisons:
            a = c["overall"]
            lines.append(f"| {c['a']} − {c['b']} | {a['diff']:+.4f} | [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}] | {a['p_value']:.3f} | "
                         f"{c.get('dedup', {}).get('diff', float('nan')):+.4f} | {c.get('prec_none', {}).get('diff', float('nan')):+.4f} |")
    lines += ["", f"费用（本次会话，美元）：{usage}", "",
              ("判断标准：table_cases 应回到约 0.39（实验记录：CaseRAG 全训练集 k5 = 0.388–0.394）；"
               "若明显低于此，先查底座（检索、材料呈现、输出解析），不要开始做技能。")]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--arms", default="zeroshot,empty,table,table_cases")
    ap.add_argument("--table_k", type=int, default=30, help="候选药表最多几味")
    ap.add_argument("--case_k", type=int, default=5, help="相似医案几例")
    ap.add_argument("--thinking", action="store_true", help="开模型思考（默认关，与训练中的开方一致）")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ARMS for a in arms):
        ap.error(f"--arms 只能取 {','.join(ARMS)}")
    setup_logging()
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"   # 与知识进化流程一致：完整原文
    cfg.llm.thinking = bool(args.thinking)
    if args.llm:
        cfg.llm.provider = args.llm
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    res = Resources(cfg)
    kb = load_kb(res, cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = res.select(args.split, args.n)
    cases = res.get(ids)
    retriever = FoundationRetriever(res, kb, args.table_k, args.case_k)
    policy = FoundationPolicy(res, max_herbs=int(cfg.prescribe.max_herbs),
                              retry_passes=int(cfg.skillbook.retry_passes), retry_wait=float(cfg.skillbook.retry_wait))
    judge = KnowledgeJudge(kb, res)
    llm = build_llm(cfg)
    llm.call_log_path = str(out / "llm_calls.jsonl")
    install_mock_handler(llm)

    tables = [retriever.herb_table(res.text(c)) for c in cases]
    neighbors = retriever.similar_cases(cases)
    materials = {c.cid: {"table": t, "cases": nb} for c, t, nb in zip(cases, tables, neighbors)}
    atomic_json(out / "materials.json", materials)
    subs = subsets(res, ids)
    base = {"split": args.split, "ids": ids, "system": digest(FOUNDATION_RX_SYSTEM), "table_k": args.table_k,
            "case_k": args.case_k, "model": cfg.llm.model, "provider": cfg.llm.provider, "thinking": bool(args.thinking),
            "materials": digest(materials), "kb_version": kb.version}

    summary, rows_by_arm = {}, {}
    for arm, (show_table, fill_table, show_cases) in ARMS.items():   # 固定顺序，便于读表
        path = out / f"preds_{arm}.json"
        signature = digest({**base, "arm": arm})
        arm_tables = [(t if fill_table else []) if show_table else None for t in tables]
        arm_cases = [nb if show_cases else None for nb in neighbors]
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("signature") == signature:
                # 输出不变，评分按当前代码重算（新增指标对旧结果也生效）
                outs = {r["cid"]: r["output"] for r in saved["rows"]}
                rows_by_arm[arm] = [score_row(judge, res, c, outs[c.cid], t, nb)
                                    for c, t, nb in zip(cases, arm_tables, arm_cases)]
            elif arm in arms:
                print(f"[{arm}] 设置或材料已变化，重新生成（缓存里已有的请求不重复付费）")
        if arm in arms and arm not in rows_by_arm:
            outputs = policy.run(llm, cases, arm_tables, arm_cases, desc=f"foundation_{arm}")
            rows = [score_row(judge, res, c, o, t, nb) for c, o, t, nb in zip(cases, outputs, arm_tables, arm_cases)]
            atomic_json(path, {"signature": signature, "arm": arm, "rows": rows,
                               "example_prompt": build_user(res.text(cases[0]), arm_tables[0], arm_cases[0])})
            rows_by_arm[arm] = rows
        if arm in rows_by_arm:
            summary[arm] = summarize(rows_by_arm[arm], subs)

    comparisons = []
    for a, b in COMPARE:
        if a in rows_by_arm and b in rows_by_arm:
            fa = {r["cid"]: r["scores"]["f1"] for r in rows_by_arm[a]}
            fb = {r["cid"]: r["scores"]["f1"] for r in rows_by_arm[b]}
            item = {"a": a, "b": b}
            for name in ("overall", "dedup", "prec_none"):
                common = [c for c in ids if c in subs.get(name, set())]
                if common:
                    item[name] = paired_bootstrap([fa[c] for c in common], [fb[c] for c in common])
            comparisons.append(item)
    refs = reference_rows(retriever, res, cases, subs)
    usage = llm.usage.summary() if hasattr(llm, "usage") else {}
    cost = round(usage.get("total", {}).get("cost_usd", 0.0), 3) if isinstance(usage, dict) else None
    atomic_json(out / "metrics.json", {"protocol": {k: v for k, v in base.items() if k != "ids"}, "n": len(ids),
                                       "summary": summary, "reference_copy_c1": refs, "comparisons": comparisons,
                                       "usage_this_session": usage})
    (out / "report.md").write_text(report(summary, refs, comparisons, args, cost), encoding="utf-8")
    for arm, s in summary.items():
        o, d, nn = s.get("overall", {}), s.get("dedup", {}), s.get("prec_none", {})
        print(f"{arm:12s} F1 {o.get('f1', 0):.3f} | 去重 {d.get('f1', 0):.3f} | 无先例 {nn.get('f1', 0):.3f} | {o.get('len_pred', 0):.1f} 味")
    print(f"照抄 C1      F1 {refs.get('overall', 0):.3f}\n报告：{out / 'report.md'}")


if __name__ == "__main__":
    main()
