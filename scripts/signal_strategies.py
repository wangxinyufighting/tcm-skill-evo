"""新底座上的候选信号：不同策略的"上限 − 平均" vs 同一策略重复采样的底噪。

候选（都只看原文 + 全训练集相似医案，检索时只排除病例自己）：
  copy    照抄最近医案 C1（不调 API）
  vote    前 k 医案按相似度加权投票（不调 API）
  free    LLM 看医案自由开方（与底座 cases 组同一提示词，温度 --free_temperature，默认 0）
  select  LLM 选方加减（底方 − remove + add）
噪声对照：free 以 --noise_temperature（默认 0.7）独立采样 --noise_samples 次（默认 4），
每次用单独的缓存库，提示词完全相同、可断点续跑。

评分只用原方：F1（主）、soft F1（同功效类别半分）、category F1（治法级，功效类别分布重合）；
优劣对只按 F1 差 ≥ min_gap，没有知识同分比较。

判定：无先例子集上，策略组的"上限 − 平均"比噪声组至少高 --margin（默认 0.03）→ 有可学内容；
否则 PTM 上照抄之外没有可学的程序性规律，应转去带证型的数据集。

  python scripts/signal_strategies.py --out runs/signal_v8_train500 --set llm.workers=8
  python scripts/signal_strategies.py --out runs/signal_v8_mock --llm mock --n 40
  python scripts/measure_signal.py runs/signal_v8_train500/strategies runs/signal_v8_train500/noise
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from scipy.stats import spearmanr

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.decision import PrecedentIndex
from tcmskill.foundation import (
    FoundationPolicy,
    FoundationRetriever,
    install_mock_handler,
)
from tcmskill.foundation.judge import FoundationJudge, preference_pairs
from tcmskill.foundation.policy import FOUNDATION_RX_SYSTEM
from tcmskill.foundation.signal import measure_run
from tcmskill.foundation.strategies import (
    SelectEditPolicy,
    copy_c1,
    install_mock_select,
    vote,
)
from tcmskill.knowledge import digest
from tcmskill.knowledge_evolution import atomic_json
from tcmskill.llm import build_llm
from tcmskill.metrics import paired_bootstrap
from tcmskill.prompts import PRESCRIBE_SELECT_EDIT
from tcmskill.utils import setup_logging

STRATEGIES = ["copy", "vote", "free", "select"]
SUBSETS = [("overall", "全部"), ("dedup", "去重"), ("near_dup", "近重复"), ("prec_unique", "唯一先例"),
           ("prec_ambiguous", "先例歧义"), ("prec_none", "无先例"), ("prev_rare", "rare")]


def subsets(res, cases):
    mode = res.input_mode
    res.input_mode = "description"   # 与实验记录同一口径；lookup 会排除病例自己
    try:
        pidx = PrecedentIndex(res, res.splits["train"])
        kinds = {c.cid: pidx.lookup(c)[0] for c in cases}
    finally:
        res.input_mode = mode
    out = defaultdict(set)
    for c in cases:
        flags = c.flags or {}
        out["overall"].add(c.cid)
        if c.split != "train":   # near_dup 只对留出集有定义；训练病例看先例子集
            out["near_dup" if flags.get("near_dup") else "dedup"].add(c.cid)
        out[f"prec_{kinds[c.cid]}"].add(c.cid)
        if flags.get("prev_bucket"):
            out[f"prev_{flags['prev_bucket']}"].add(c.cid)
    return out


def make_llm(cfg, temperature, cache_path, log_path):
    cfg = copy.deepcopy(cfg)
    cfg.llm.temperature = float(temperature)
    cfg.llm.cache_path = "" if cfg.llm.provider == "mock" else cache_path
    llm = build_llm(cfg)
    llm.call_log_path = str(log_path)
    install_mock_handler(llm)
    install_mock_select(llm)
    return llm


def cached(out, name, signature, compute):
    path = out / f"arm_{name}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("signature") == signature:
            return saved["outputs"]
        print(f"[{name}] 设置已变化，重新生成（缓存里已有的请求不重复付费）")
    outputs = compute()
    atomic_json(path, {"signature": signature, "outputs": outputs})
    return outputs


def write_steps(directory, cases, arms, outputs, scores, min_gap):
    groups = []
    for i, c in enumerate(cases):
        cands = [{"packet": {"view": a}, "output": {"herbs": outputs[a][i]["herbs"], "view": a, "ok": outputs[a][i]["ok"]},
                  "assessment": {"scores": scores[a][i]}} for a in arms]
        groups.append({"cid": c.cid, "raw_text": c.desc_raw, "gold": list(c.herbs), "candidates": cands,
                       "preferences": preference_pairs([scores[a][i] for a in arms], min_gap)})
    atomic_json(Path(directory) / "steps" / "step_00001.json", {"step": 1, "groups": groups})


def gaps(scores, arms, n):
    f = np.array([[scores[a][i]["f1"] for a in arms] for i in range(n)])
    return f.max(1) - f.mean(1), f


def fmt(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--split", choices=["train", "val"], default="train",
                    help="train：练习病例（之后学技能用的分布）；val：与测试同分布的留出集")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--case_k", type=int, default=5)
    ap.add_argument("--free_temperature", type=float, default=0.0)
    ap.add_argument("--noise_temperature", type=float, default=0.7)
    ap.add_argument("--noise_samples", type=int, default=4)
    ap.add_argument("--min_gap", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.03, help="无先例子集上策略组须比噪声组多出的上限−平均")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"
    cfg.llm.thinking = False
    if args.llm:
        cfg.llm.provider = args.llm
    res = Resources(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = res.get(res.select(args.split, args.n))
    retriever = FoundationRetriever(res, None, table_k=0, case_k=args.case_k)
    neighbors = retriever.similar_cases(cases)
    judge = FoundationJudge(res)
    base = {"split": args.split, "ids": [c.cid for c in cases], "case_k": args.case_k, "model": cfg.llm.model,
            "provider": cfg.llm.provider, "neighbors": digest(neighbors)}
    max_herbs = int(cfg.prescribe.max_herbs)
    free_policy = FoundationPolicy(res, max_herbs=max_herbs, retry_passes=int(cfg.skillbook.retry_passes),
                                   retry_wait=float(cfg.skillbook.retry_wait))
    select_policy = SelectEditPolicy(res, max_herbs=max_herbs)
    global_cache = str(cfg.llm.cache_path)

    def det(fn):
        return [{"cid": c.cid, "herbs": fn(nb), "ok": bool(nb), "oov": []} for c, nb in zip(cases, neighbors)]

    outputs = {"copy": det(copy_c1), "vote": det(vote)}
    llm_free = make_llm(cfg, args.free_temperature, global_cache, out / "calls_free.jsonl")
    outputs["free"] = cached(out, "free", digest({**base, "arm": "free", "t": args.free_temperature, "sys": FOUNDATION_RX_SYSTEM}),
                             lambda: free_policy.run(llm_free, cases, [None] * len(cases), neighbors, desc="signal_free"))
    llm_sel = make_llm(cfg, args.free_temperature, global_cache, out / "calls_select.jsonl")
    outputs["select"] = cached(out, "select", digest({**base, "arm": "select", "t": args.free_temperature, "sys": PRESCRIBE_SELECT_EDIT}),
                               lambda: select_policy.run(llm_sel, cases, neighbors, desc="signal_select"))
    noise_arms, usages = [], [llm_free.usage.summary(), llm_sel.usage.summary()]
    for k in range(args.noise_samples):
        name = f"free_s{k}"
        llm_k = make_llm(cfg, args.noise_temperature, str(out / f"noise_cache_s{k}.sqlite"), out / f"calls_{name}.jsonl")
        outputs[name] = cached(out, name, digest({**base, "arm": name, "t": args.noise_temperature, "sys": FOUNDATION_RX_SYSTEM}),
                               lambda llm_k=llm_k, name=name: free_policy.run(llm_k, cases, [None] * len(cases), neighbors, desc=f"signal_{name}"))
        noise_arms.append(name)
        usages.append(llm_k.usage.summary())

    scores = {a: [judge.scores(o["herbs"], c.herbs, o["ok"]) for o, c in zip(outputs[a], cases)] for a in outputs}
    write_steps(out / "strategies", cases, STRATEGIES, outputs, scores, args.min_gap)
    write_steps(out / "noise", cases, noise_arms, outputs, scores, args.min_gap)
    n = len(cases)
    gap_s, f_s = gaps(scores, STRATEGIES, n)
    gap_n, _ = gaps(scores, noise_arms, n)
    subs = subsets(res, cases)
    idx = {c.cid: i for i, c in enumerate(cases)}

    rows = {}
    for name, _ in SUBSETS:
        ii = [idx[c] for c in subs.get(name, ()) if c in idx]
        if not ii:
            continue
        ii.sort()
        row = {"n": len(ii), "gap_strategies": float(gap_s[ii].mean()), "gap_noise": float(gap_n[ii].mean()),
               "oracle_strategies": float(f_s[ii].max(1).mean()),
               "test": paired_bootstrap(gap_s[ii].tolist(), gap_n[ii].tolist()) if len(ii) > 1 else None}
        for a in STRATEGIES + noise_arms:
            row[a] = {m: float(np.mean([scores[a][i][m] for i in ii])) for m in ("f1", "soft_f1", "category_f1", "len_pred")}
        wins = Counter()
        for i in ii:
            best = f_s[i].max()
            winners = [a for a, v in zip(STRATEGIES, f_s[i]) if v >= best - 1e-12]
            wins["全部相同" if len(winners) == len(STRATEGIES) else "+".join(winners) if len(winners) > 1 else winners[0]] += 1
        row["oracle_choice"] = dict(wins.most_common())
        rows[name] = row

    by_cat = defaultdict(list)
    for i, c in enumerate(cases):
        by_cat[c.cat].append(i)
    cat_rows = []
    for cat, ii in sorted(by_cat.items()):
        means = {a: float(np.mean([scores[a][i]["f1"] for i in ii])) for a in STRATEGIES}
        cat_rows.append({"cat": cat, "n": len(ii), **means, "best": max(means, key=means.get),
                         "gap_strategies": float(gap_s[ii].mean()), "gap_noise": float(gap_n[ii].mean())})

    all_scores = [s for a in STRATEGIES for s in scores[a]]
    f1 = [s["f1"] for s in all_scores]
    agree = {}
    for m in ("soft_f1", "category_f1"):
        rho = spearmanr(f1, [s[m] for s in all_scores]).statistic
        pairs = [(scores[STRATEGIES[p["better"]]][i][m], scores[STRATEGIES[p["worse"]]][i][m])
                 for i in range(n) for p in preference_pairs([scores[a][i] for a in STRATEGIES], args.min_gap)]
        agree[m] = {"spearman_with_f1": float(rho) if not np.isnan(rho) else None,
                    "pairs_same_direction": (sum(b > w for b, w in pairs) / len(pairs)) if pairs else None,
                    "pairs_opposite": (sum(b < w for b, w in pairs) / len(pairs)) if pairs else None}

    key = rows.get("prec_none") or rows["overall"]
    diff = key["gap_strategies"] - key["gap_noise"]
    passed = diff >= args.margin
    signal = {"strategies": measure_run(out / "strategies"), "noise": measure_run(out / "noise")}
    cost = round(sum(u["total"]["cost_usd"] for u in usages), 3)
    verdict = {"subset": "prec_none" if "prec_none" in rows else "overall", "diff": diff, "margin": args.margin,
               "ci95": key["test"]["ci95"] if key["test"] else None, "pass": passed}
    atomic_json(out / "metrics.json", {"args": vars(args), "verdict": verdict, "subsets": rows, "by_category": cat_rows,
                                       "metric_agreement": agree, "signal": signal, "cost_usd_this_session": cost})

    L = [f"# 新底座候选信号（{args.split} 前 {n} 例；全训练集医案 k={args.case_k}，排除自己）", ""]
    ci = verdict["ci95"]
    L.append(f"**判定：{'通过' if passed else '未通过'}**。{('无先例' if verdict['subset'] == 'prec_none' else '全部')}子集上，"
             f"策略组上限−平均 − 噪声组 = {diff:+.3f}" + (f"（95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]）" if ci else "")
             + f"，阈值 {args.margin:.2f}。")
    L.append("通过 → 按病证类别先统计、后总结，配 200–300 例门控；未通过 → 照抄之外没有可学的程序性规律，转向带证型的数据集。")
    L += ["", "## 上限 − 平均：策略组 vs 噪声组", "",
          "| 子集 | 例数 | 策略组上限 | 策略组 上限−平均 | 噪声组 上限−平均 | 差 | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
    for name, title in SUBSETS:
        if name in rows:
            r, t = rows[name], rows[name]["test"]
            L.append(f"| {title} | {r['n']} | {fmt(r['oracle_strategies'])} | {fmt(r['gap_strategies'])} | {fmt(r['gap_noise'])} | "
                     f"{fmt(r['gap_strategies'] - r['gap_noise'], sign=True)} | "
                     + (f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p_value']:.3f} |" if t else "— | — |"))
    L += ["", "## 各策略 F1（soft F1 / category F1）", "",
          "| 子集 | " + " | ".join(STRATEGIES) + " | 噪声采样平均 |", "|" + "---|" * (len(STRATEGIES) + 2)]
    for name, title in SUBSETS:
        if name in rows:
            r = rows[name]
            cells = [f"{r[a]['f1']:.3f} ({r[a]['soft_f1']:.2f}/{r[a]['category_f1']:.2f})" for a in STRATEGIES]
            noise = np.mean([r[a]["f1"] for a in noise_arms])
            L.append(f"| {title} | " + " | ".join(cells) + f" | {noise:.3f} |")
    o = rows["overall"]
    L.append("")
    L.append("平均味数：" + "、".join(f"{a} {o[a]['len_pred']:.1f}" for a in STRATEGIES))
    L += ["", "## 事后最好的策略（并列合并显示）", ""]
    for name, title in SUBSETS:
        if name in rows:
            L.append(f"- {title}：" + "；".join(f"{k} {v}" for k, v in rows[name]["oracle_choice"].items()))
    L += ["", "## 按病证类别（cat，PTM 的 20 个类别）", "",
          "| cat | 例数 | " + " | ".join(STRATEGIES) + " | 最好 | 策略 上限−平均 | 噪声 上限−平均 |", "|" + "---|" * (len(STRATEGIES) + 5)]
    for r in cat_rows:
        L.append(f"| {r['cat']} | {r['n']} | " + " | ".join(f"{r[a]:.3f}" for a in STRATEGIES)
                 + f" | {r['best']} | {r['gap_strategies']:.3f} | {r['gap_noise']:.3f} |")
    L += ["", "## 评分方向检查（soft F1、category F1 是否与 F1 同向）", "",
          "| 指标 | 与 F1 的 Spearman | F1 优劣对中同向 | 反向 |", "|---|---|---|---|"]
    for m, v in agree.items():
        L.append(f"| {m} | {fmt(v['spearman_with_f1'])} | {fmt(v['pairs_same_direction'])} | {fmt(v['pairs_opposite'])} |")
    L += ["", "## measure_signal 摘要", "", "| 组 | 平均 F1 | 上限 | 上限−平均 | 全 0 | 处方全同 | 优劣对 | 只差一味 |", "|---|---|---|---|---|---|---|---|"]
    for k, s in signal.items():
        L.append(f"| {k} | {fmt(s['mean_f1'])} | {fmt(s['oracle_f1'])} | {fmt(s['oracle_minus_mean'])} | {fmt(s['all_zero_rate'])} | "
                 f"{fmt(s['identical_prescriptions_rate'])} | {s['preference_pairs']} | {fmt(s['pairs_one_herb_diff_rate'])} |")
    L += ["", (f"费用（本次会话，美元；mock 为估算）：{cost}。free / select 温度 {args.free_temperature}；"
               f"噪声组 free 温度 {args.noise_temperature}，{args.noise_samples} 次独立采样。"), "",
          "说明：上限是事后按原方挑出的最好候选，只说明候选之间有没有可学的差异；噪声组给出同一策略因采样随机性就能得到的上限−平均。"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:4]))
    print(f"报告：{out / 'report.md'}")


if __name__ == "__main__":
    main()
