"""两个不花 API 的确认，读 signal_strategies.py 的输出目录（500 × 4 个策略候选 + 4 次噪声采样）。

1. 上限对上限：每例 max(策略组) − max(噪声组)，配对 bootstrap 给 95% CI。
   上一版的"上限−平均"受各组平均水平影响（copy / vote 平均低会把策略组的差距撑大），这里直接比两组能达到的上限。
2. 交叉验证的策略选择器：只用事前可知的特征
   —— C1 相似度、C1 与 C2 的相似度差、是否并列、病证类别（cat）、描述长度 ——
   为每个病例从 copy / vote / free / select 中选一个；与"全用 free""照抄规则 + free"比较。
   按描述分组做 K 折（同描述的病例不跨折），重复多次取平均。

  python scripts/analyze_signal.py runs/signal_v8_train500
  python scripts/analyze_signal.py runs/signal_v8_train500 --copy_sim 0.9 --folds 5 --repeats 20
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from signal_strategies import STRATEGIES, SUBSETS, subsets
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.decision import text_key
from tcmskill.foundation import FoundationRetriever
from tcmskill.knowledge_evolution import atomic_json
from tcmskill.metrics import paired_bootstrap

TIE_EPS = 1e-6


def load_group(run_dir, name):
    row = json.loads(Path(run_dir, name, "steps", "step_00001.json").read_text(encoding="utf-8"))
    return row["groups"]


def f1_matrix(groups, arms=None):
    arms = arms or [c["packet"]["view"] for c in groups[0]["candidates"]]
    m = np.zeros((len(groups), len(arms)))
    for i, g in enumerate(groups):
        by = {c["packet"]["view"]: c for c in g["candidates"]}
        for j, a in enumerate(arms):
            m[i, j] = by[a]["assessment"]["scores"]["f1"]
    return arms, m


def features(res, cases, neighbors, n_cat):
    rows = []
    for c, nb in zip(cases, neighbors):
        s1 = nb[0]["sim"] if nb else 0.0
        s2 = nb[1]["sim"] if len(nb) > 1 else 0.0
        onehot = [0.0] * n_cat
        if c.cat is not None and 0 <= int(c.cat) < n_cat:
            onehot[int(c.cat)] = 1.0
        rows.append([s1, s1 - s2, float(abs(s1 - s2) <= TIE_EPS and len(nb) > 1),
                     float(np.log1p(len(res.text(c)))), float(len(nb[0]["herbs"]) if nb else 0.0)] + onehot)
    names = ["c1_sim", "c1_c2_gap", "tie", "log_desc_len", "c1_n_herbs"] + [f"cat_{k}" for k in range(n_cat)]
    return np.array(rows), names


def group_folds(groups, k, rng):
    uniq = sorted(set(groups))
    rng.shuffle(uniq)
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])


def fit_predict(kind, X_tr, F_tr, X_te, seed):
    """返回测试集上每个策略的预测得分（越大越该选）。"""
    if kind == "regress":   # 每个策略单独回归 F1，选预测最高的
        preds = []
        for j in range(F_tr.shape[1]):
            m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                              min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
            m.fit(X_tr, F_tr[:, j])
            preds.append(m.predict(X_te))
        return np.stack(preds, 1)
    # classify：多分类预测"哪个策略最好"，并列时按 F1 加权平分样本
    Xs, ys, ws = [], [], []
    for x, f in zip(X_tr, F_tr):
        best = np.flatnonzero(f >= f.max() - 1e-12)
        for j in best:
            Xs.append(x)
            ys.append(j)
            ws.append(1.0 / len(best))
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=0.5, max_iter=2000)
    clf.fit(scaler.transform(np.array(Xs)), np.array(ys), sample_weight=np.array(ws))
    proba = np.zeros((len(X_te), F_tr.shape[1]))
    proba[:, clf.classes_] = clf.predict_proba(scaler.transform(X_te))
    return proba


def cross_validate(kind, X, F, groups, folds, repeats, seed):
    """每例的期望 F1（多次重复的平均）与每次选择的策略分布。"""
    chosen_f1 = np.zeros(len(X))
    counts = np.zeros(F.shape[1])
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        fold = group_folds(groups, folds, rng)
        for k in range(folds):
            te, tr = fold == k, fold != k
            if not te.any() or not tr.any():
                continue
            score = fit_predict(kind, X[tr], F[tr], X[te], seed + r)
            pick = score.argmax(1)
            chosen_f1[te] += F[te][np.arange(te.sum()), pick]
            np.add.at(counts, pick, 1)
    return chosen_f1 / repeats, counts / counts.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--copy_sim", type=float, default=0.9, help="照抄规则：C1 相似度 ≥ 此值且无并列 → copy，否则 free")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run_dir)
    meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["args"]
    strat_groups, noise_groups = load_group(run, "strategies"), load_group(run, "noise")
    arms, F = f1_matrix(strat_groups, STRATEGIES)
    _, N = f1_matrix(noise_groups)
    cids = [g["cid"] for g in strat_groups]
    if cids != [g["cid"] for g in noise_groups]:
        raise SystemExit("strategies 与 noise 的病例顺序不一致")

    cfg = load_config(args.config)
    cfg.data.input_mode = "raw_description"   # 与 signal_strategies 生成时一致
    res = Resources(cfg)
    if cids != res.select(meta["split"], meta["n"]):
        raise SystemExit("病例与 signal_strategies 的设置对不上（split / n / 数据版本变了？）")
    cases = res.get(cids)
    neighbors = FoundationRetriever(res, None, table_k=0, case_k=int(meta["case_k"])).similar_cases(cases)
    for g, nb in zip(strat_groups, neighbors):   # 确认重算的 C1 与生成时一致
        copy = next(c for c in g["candidates"] if c["packet"]["view"] == "copy")
        if list(copy["output"]["herbs"]) != (list(nb[0]["herbs"]) if nb else []):
            raise SystemExit(f"{g['cid']}：重算的最相似医案与生成时不一致，检索设置或数据变了")
    subs = subsets(res, cases)
    idx = {c: i for i, c in enumerate(cids)}
    sub_idx = {name: sorted(idx[c] for c in subs.get(name, ()) if c in idx) for name, _ in SUBSETS}
    sub_idx = {k: v for k, v in sub_idx.items() if v}

    # ---------------------------------------------------------------- 1. 上限对上限
    max_s, max_n = F.max(1), N.max(1)
    ceiling = {}
    for name, ii in sub_idx.items():
        t = paired_bootstrap(max_s[ii].tolist(), max_n[ii].tolist()) if len(ii) > 1 else None
        ceiling[name] = {"n": len(ii), "oracle_strategies": float(max_s[ii].mean()), "oracle_noise": float(max_n[ii].mean()),
                         "diff": float(max_s[ii].mean() - max_n[ii].mean()), "test": t,
                         "mean_free": float(F[ii, arms.index("free")].mean()), "mean_noise": float(N[ii].mean())}
    key = "prec_none" if "prec_none" in ceiling else "overall"
    kc = ceiling[key]
    ci_lo = kc["test"]["ci95"][0] if kc["test"] else float("nan")
    passed = kc["diff"] >= args.margin

    # ---------------------------------------------------------------- 2. 策略选择器
    n_cat = int(max((c.cat for c in cases if c.cat is not None), default=0)) + 1
    X, feat_names = features(res, cases, neighbors, n_cat)
    groups = [text_key(c.desc) for c in cases]
    sim, tie = X[:, 0], X[:, 2].astype(bool)
    j_free, j_copy = arms.index("free"), arms.index("copy")
    rule_pick = np.where((sim >= args.copy_sim) & ~tie, j_copy, j_free)
    policies = {f"全用 {a}": F[:, j] for j, a in enumerate(arms)}
    policies[f"照抄规则（sim ≥ {args.copy_sim:g} 且无并列）+ free"] = F[np.arange(len(F)), rule_pick]
    selector_mix = {}
    for kind, title in (("regress", "选择器：逐策略回归 F1"), ("classify", "选择器：多分类选最好策略")):
        f, mix = cross_validate(kind, X, F, groups, args.folds, args.repeats, args.seed)
        policies[title] = f
        selector_mix[title] = dict(zip(arms, mix.round(3).tolist()))
    policies["上限（事后最好，不可部署）"] = max_s

    free_f, rule_f = F[:, j_free], policies[f"照抄规则（sim ≥ {args.copy_sim:g} 且无并列）+ free"]
    table = {}
    for p, vals in policies.items():
        table[p] = {name: float(vals[ii].mean()) for name, ii in sub_idx.items()}
    tests = {}
    for p in ("选择器：逐策略回归 F1", "选择器：多分类选最好策略"):
        tests[p] = {}
        for ref_name, ref in (("全用 free", free_f), ("照抄规则 + free", rule_f)):
            tests[p][ref_name] = {name: paired_bootstrap(policies[p][ii].tolist(), ref[ii].tolist())
                                  for name, ii in sub_idx.items() if len(ii) > 1}

    by_cat = defaultdict(list)
    for i, c in enumerate(cases):
        by_cat[c.cat].append(i)
    reg = policies["选择器：逐策略回归 F1"]
    cat_rows = [{"cat": k, "n": len(ii), "free": float(free_f[ii].mean()), "rule": float(rule_f[ii].mean()),
                 "selector": float(reg[ii].mean()), "oracle": float(max_s[ii].mean())} for k, ii in sorted(by_cat.items())]

    atomic_json(run / "analysis.json", {"args": vars(args), "ceiling": ceiling, "verdict": {"subset": key, "diff": kc["diff"],
                "ci95": kc["test"]["ci95"] if kc["test"] else None, "pass": passed}, "policies": table,
                "selector_mix": selector_mix, "tests": tests, "by_category": cat_rows, "features": feat_names})

    titles = dict(SUBSETS)
    names = [n for n, _ in SUBSETS if n in sub_idx]
    L = [f"# 不花 API 的两个确认（{run.name}：{meta['split']} 前 {meta['n']} 例）", ""]
    L.append(f"**判定（上限对上限）：{'通过' if passed else '未通过'}**。{titles[key]}子集上 max(策略组) − max(噪声组) = "
             f"{kc['diff']:+.3f}（95% CI [{kc['test']['ci95'][0]:+.3f}, {kc['test']['ci95'][1]:+.3f}]），阈值 {args.margin:.2f}"
             + ("；CI 下限也高于阈值。" if ci_lo >= args.margin else "；CI 下限低于阈值，结论不稳。" if passed else "。"))
    L += ["", "## 1. 上限对上限", "", "| 子集 | 例数 | 策略组上限 | 噪声组上限 | 差 | 95% CI | p | free 平均 | 噪声采样平均 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        c, t = ceiling[name], ceiling[name]["test"]
        L.append(f"| {titles[name]} | {c['n']} | {c['oracle_strategies']:.3f} | {c['oracle_noise']:.3f} | {c['diff']:+.3f} | "
                 + (f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p_value']:.3f}" if t else "— | —")
                 + f" | {c['mean_free']:.3f} | {c['mean_noise']:.3f} |")
    L += ["", "## 2. 交叉验证的策略选择器", "",
          f"特征：{', '.join(feat_names[:5])}、cat 独热（{n_cat} 类）；按描述分组 {args.folds} 折 × {args.repeats} 次重复，表中为平均。", "",
          "| 策略 | " + " | ".join(titles[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for p, row in table.items():
        L.append(f"| {p} | " + " | ".join(f"{row[n]:.3f}" for n in names) + " |")
    L += ["", "配对 bootstrap（选择器 − 参照）：", "", "| 选择器 | 参照 | " + " | ".join(titles[n] for n in names) + " |",
          "|---|---|" + "---|" * len(names)]
    for p, refs in tests.items():
        for ref_name, by in refs.items():
            cells = [f"{by[n]['diff']:+.3f} (p {by[n]['p_value']:.2f})" if n in by else "—" for n in names]
            L.append(f"| {p} | {ref_name} | " + " | ".join(cells) + " |")
    L += ["", "选择器选中各策略的比例：", ""]
    for p, mix in selector_mix.items():
        L.append(f"- {p}：" + "、".join(f"{a} {v:.2f}" for a, v in mix.items()))
    L += ["", "## 按病证类别（逐策略回归选择器）", "", "| cat | 例数 | 全用 free | 照抄规则 + free | 选择器 | 上限 |", "|---|---|---|---|---|---|"]
    for r in cat_rows:
        L.append(f"| {r['cat']} | {r['n']} | {r['free']:.3f} | {r['rule']:.3f} | {r['selector']:.3f} | {r['oracle']:.3f} |")
    L += ["", "读法：上限对上限通过，只说明策略之间的差异超过采样噪声；能不能事前利用，看选择器是否显著好于\"照抄规则 + free\"。",
          "两者都不显著 → 照抄之外没有可学的程序性规律。"]
    (run / "analysis.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:3]))
    print(f"报告：{run / 'analysis.md'}")


if __name__ == "__main__":
    main()
