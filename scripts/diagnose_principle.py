"""动手前的两个诊断：治法（功效类别构成）能不能从描述预测？判对治法对开方有没有用？

predict（不调 API）：在全训练集上训练简单模型，从主治描述预测处方的功效类别构成，
  在 val 上选超参、在 test 上报告治法级 category F1；与底座（eval_foundation 的 cases 组）
  实际开出的处方的 category F1 比较。明显更高才说明输入里有底座没用上的治法信息。
oracle（约 n 次调用）：把原方的功效类别构成当提示给底座（cases 组同一提示词 + 一栏治法提示），
  看药物 F1；无先例子集明显上升才说明"判对治法"对开方有用。可选再加一组"预测的治法"作提示。

  python scripts/diagnose_principle.py predict --foundation_dir runs/foundation_test500 --out runs/principle_diag
  python scripts/diagnose_principle.py oracle --out runs/principle_diag --set llm.workers=8
  python scripts/diagnose_principle.py oracle --out runs/principle_diag --arms base,oracle,predicted --set llm.workers=8

功效类别来自 PTM herb_category（30 类；每味药 1 份权重平分到它的类别上，无类别的药不计）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from eval_foundation import SUBSETS, subsets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.foundation import (
    FoundationPolicy,
    FoundationRetriever,
    install_mock_handler,
)
from tcmskill.foundation.judge import FoundationJudge, category_profile
from tcmskill.foundation.policy import FOUNDATION_RX_SYSTEM
from tcmskill.knowledge import digest
from tcmskill.knowledge_evolution import atomic_json
from tcmskill.llm import build_llm
from tcmskill.metrics import paired_bootstrap
from tcmskill.stats import SeenStore
from tcmskill.utils import setup_logging

HINT_TITLE = "【治法提示】（本例处方应有的功效类别构成；数字为大约几味药，一味药属多类时平分）"
HINT_TITLE_SET = "【治法提示】（本例处方应包含的主要功效类别）"


# ---------------------------------------------------------------------- 类别向量
class Categories:
    def __init__(self, res):
        self.res = res
        self.names = sorted({c for h in res.lexicon.labels for c in res.herb_info.categories(h)})
        self.index = {c: i for i, c in enumerate(self.names)}

    def vec(self, herbs) -> np.ndarray:
        v = np.zeros(len(self.names))
        for c, w in category_profile(herbs, self.res.herb_info.categories).items():
            v[self.index[c]] = w
        return v

    def hint(self, v, min_weight=0.25, level="counts") -> str:
        if level == "set":   # 只给主要类别，不给味数（diagnose_hypotheses leak 显示带味数的构成泄漏严重）
            items = sorted(((w, c) for c, w in zip(self.names, v) if w >= 0.5), reverse=True)
            return "、".join(c for _, c in items) or "（无）"
        items = sorted(((w, c) for c, w in zip(self.names, v) if w >= min_weight), reverse=True)
        return "、".join(f"{c} {round(w * 2) / 2:g}" for w, c in items) or "（无）"


def cat_f1(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """逐行的治法级 F1：2·Σmin(p,g)/(Σp+Σg)；两者都空记 0。"""
    p, g = np.atleast_2d(np.clip(p, 0, None)), np.atleast_2d(g)
    den = p.sum(1) + g.sum(1)
    return np.where(den > 0, 2 * np.minimum(p, g).sum(1) / np.maximum(den, 1e-12), 0.0)


# ---------------------------------------------------------------------- 预测器
class Predictors:
    """prior / C1 / kNN 加权平均 / Ridge（TF-IDF 字符 1–3 元）。全部只用训练集。"""

    def __init__(self, res, cats, ks=(5, 20)):
        self.res, self.cats, self.ks = res, cats, ks
        train = res.get(res.splits["train"])
        self.train_ids = [c.cid for c in train]
        self.Y = np.stack([cats.vec(c.herbs) for c in train])
        self.prior = self.Y.mean(0)
        self.store = SeenStore(res)
        self.store.add(train)
        self.row = {cid: i for i, cid in enumerate(self.train_ids)}
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
        self.X = self.tfidf.fit_transform([res.text(c) for c in train])
        self.ridge = None

    def fit_ridge(self, alpha):
        self.ridge = Ridge(alpha=alpha).fit(self.X, self.Y)
        return self

    def predict(self, cases) -> dict[str, np.ndarray]:
        n = len(cases)
        out = {"prior（训练集平均构成）": np.tile(self.prior, (n, 1))}
        hits = self.store.neighbors_by_text([self.res.text(c) for c in cases], max(self.ks),
                                            exclude=[{c.cid} for c in cases])
        out["C1 的构成"] = np.stack([self.Y[self.row[h[0][0]]] if h else self.prior for h in hits])
        for k in self.ks:
            rows = []
            for h in hits:
                top = h[:k]
                w = np.array([max(s, 1e-6) for _, s in top])
                rows.append((w[:, None] * self.Y[[self.row[c] for c, _ in top]]).sum(0) / w.sum() if top else self.prior)
            out[f"kNN{k} 加权平均"] = np.stack(rows)
        if self.ridge is not None:
            out["Ridge（字符 TF-IDF）"] = np.clip(self.ridge.predict(self.tfidf.transform([self.res.text(c) for c in cases])), 0, None)
        return out


def size_oracle(pred, gold):
    """诊断：把预测的总味数换成原方的，只看"构成比例"预测得如何。"""
    s = pred.sum(1, keepdims=True)
    return np.where(s > 0, pred / np.maximum(s, 1e-12), 0) * gold.sum(1, keepdims=True)


def load_cfg(args):
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"   # 与底座一致
    cfg.llm.thinking = False
    if getattr(args, "llm", None):
        cfg.llm.provider = args.llm
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    return cfg


def by_subset(values: np.ndarray, ids, subs):
    pos = {c: i for i, c in enumerate(ids)}
    return {name: float(values[[pos[c] for c in ids if c in subs.get(name, ())]].mean())
            for name, _ in SUBSETS if any(c in subs.get(name, ()) for c in ids)}


def fit_predictors(res, cats, alphas, n_val):
    preds = Predictors(res, cats)
    val = res.get(res.select("val", n_val))
    gval = np.stack([cats.vec(c.herbs) for c in val])
    Xv = preds.tfidf.transform([res.text(c) for c in val])
    scores = {}
    for a in alphas:
        m = Ridge(alpha=a).fit(preds.X, preds.Y)
        scores[a] = float(cat_f1(np.clip(m.predict(Xv), 0, None), gval).mean())
    best = max(scores, key=scores.get)
    preds.fit_ridge(best)
    return preds, best, scores, val, gval


# ---------------------------------------------------------------------- predict
def cmd_predict(args):
    cfg = load_cfg(args)
    res = Resources(cfg)
    cats = Categories(res)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds, alpha, alpha_scores, val, gval = fit_predictors(res, cats, [float(a) for a in args.alphas.split(",")], args.n_val)
    test_ids = res.select(args.split, args.n)
    test = res.get(test_ids)
    gtest = np.stack([cats.vec(c.herbs) for c in test])
    subs = subsets(res, test_ids)
    rows, per_case = {}, {}
    for name, p in preds.predict(test).items():
        per_case[name] = cat_f1(p, gtest)
        rows[name] = by_subset(per_case[name], test_ids, subs)
        rows[name + " · 味数换成原方（诊断）"] = by_subset(cat_f1(size_oracle(p, gtest), gtest), test_ids, subs)
    val_rows = {name: float(cat_f1(p, gval).mean()) for name, p in preds.predict(val).items()}

    base_rows, tests = {}, {}
    fdir = Path(args.foundation_dir) if args.foundation_dir else None
    if fdir:
        for arm in ("cases", "zeroshot", "table_cases"):
            path = fdir / f"preds_{arm}.json"
            if not path.exists():
                continue
            saved = {r["cid"]: r for r in json.loads(path.read_text(encoding="utf-8"))["rows"]}
            if not all(c in saved for c in test_ids):
                print(f"[{arm}] 病例与本次 test 不一致，跳过")
                continue
            v = np.array([float(cat_f1(cats.vec(saved[c]["output"]["herbs"]), g)[0]) if saved[c]["output"]["ok"] else 0.0
                          for c, g in zip(test_ids, gtest)])
            per_case[f"底座 {arm} 组实际处方"] = v
            base_rows[f"底座 {arm} 组实际处方"] = by_subset(v, test_ids, subs)
        if "底座 cases 组实际处方" in per_case:
            base = per_case["底座 cases 组实际处方"]
            pos = {c: i for i, c in enumerate(test_ids)}
            for name in [k for k in per_case if not k.startswith("底座")]:
                tests[name] = {s: paired_bootstrap(per_case[name][ii].tolist(), base[ii].tolist())
                               for s, _ in SUBSETS
                               if len(ii := [pos[c] for c in test_ids if c in subs.get(s, ())]) > 1}
    best = max((k for k in per_case if not k.startswith("底座")), key=lambda k: per_case[k].mean())
    base_ref = base_rows.get("底座 cases 组实际处方", {})
    margin_ok = base_ref and rows[best]["overall"] - base_ref["overall"] >= args.margin
    atomic_json(out / "predict.json", {"args": vars(args), "categories": cats.names, "ridge_alpha": alpha,
                                       "alpha_val_scores": alpha_scores, "val": val_rows, "test": rows, "base": base_rows,
                                       "tests": tests, "best": best})

    names = [n for n, _ in SUBSETS if n in rows[best]]
    titles = dict(SUBSETS)
    L = [f"# 治法可预测性（{args.split} 前 {args.n} 例；治法级 category F1）", ""]
    if base_ref:
        d = rows[best]["overall"] - base_ref["overall"]
        L.append(f"**判断：{'输入里有底座没用上的治法信息' if margin_ok else '没有明显高于底座'}**。最好的预测器（{best}）"
                 f" {rows[best]['overall']:.3f}，底座 cases 组实际处方 {base_ref['overall']:.3f}，差 {d:+.3f}（阈值 {args.margin:.2f}）。")
    else:
        L.append("未给 --foundation_dir：只报告预测器本身。")
    L += ["", "| 方法 | " + " | ".join(titles[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    for name, r in {**base_rows, **rows}.items():
        L.append(f"| {name} | " + " | ".join(f"{r[n]:.3f}" if n in r else "—" for n in names) + " |")
    if tests:
        L += ["", "配对 bootstrap（预测器 − 底座 cases 组实际处方）：", "",
              "| 预测器 | " + " | ".join(titles[n] for n in names) + " |", "|---|" + "---|" * len(names)]
        for name, t in tests.items():
            L.append(f"| {name} | " + " | ".join(f"{t[n]['diff']:+.3f} (p {t[n]['p_value']:.2f})" if n in t else "—" for n in names) + " |")
    L += ["", f"val 前 {args.n_val} 例（选 Ridge 的 alpha={alpha:g}）：" + "；".join(f"{k} {v:.3f}" for k, v in val_rows.items()),
          "", f"功效类别 {len(cats.names)} 类（PTM herb_category）。“味数换成原方”只用于诊断：区分是构成比例没预测对，还是味数没预测对。",
          "读法：预测器明显高于底座实际处方，说明描述里有底座没利用的治法信息；接近或更低，说明治法层面也没有额外可学的东西。"]
    (out / "predict.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:3]))
    print(f"报告：{out / 'predict.md'}")


# ---------------------------------------------------------------------- oracle
class HintPolicy(FoundationPolicy):
    """底座 cases 组同一提示词，在医案之后加一栏治法提示。"""

    def __init__(self, res, hints: dict[str, str], title=HINT_TITLE, **kw):
        super().__init__(res, **kw)
        self.hints, self.title = hints, title

    def messages(self, case, table, cases):
        msgs = super().messages(case, table, cases)
        user = msgs[1]["content"]
        tail = "请输出 JSON。"
        msgs[1] = {"role": "user", "content": user[: -len(tail)] + f"{self.title}\n{self.hints[case.cid]}\n\n" + tail}
        return msgs


def cmd_oracle(args):
    setup_logging()
    cfg = load_cfg(args)
    res = Resources(cfg)
    cats = Categories(res)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = res.select(args.split, args.n)
    cases = res.get(ids)
    neighbors = FoundationRetriever(res, None, table_k=0, case_k=args.case_k).similar_cases(cases)
    gold = np.stack([cats.vec(c.herbs) for c in cases])
    hints = {"oracle": {c.cid: cats.hint(g, level=args.hint_level) for c, g in zip(cases, gold)}}
    if "predicted" in arms:
        preds, _, _, _, _ = fit_predictors(res, cats, [float(a) for a in args.alphas.split(",")], args.n_val)
        p = preds.predict(cases)["Ridge（字符 TF-IDF）"]
        hints["predicted"] = {c.cid: cats.hint(v, level=args.hint_level) for c, v in zip(cases, p)}
    llm = build_llm(cfg)
    llm.call_log_path = str(out / "llm_calls_oracle.jsonl")
    install_mock_handler(llm)
    kw = {"max_herbs": int(cfg.prescribe.max_herbs), "retry_passes": int(cfg.skillbook.retry_passes),
          "retry_wait": float(cfg.skillbook.retry_wait)}
    judge = FoundationJudge(res)
    base_sig = {"split": args.split, "ids": ids, "case_k": args.case_k, "model": cfg.llm.model,
                "provider": cfg.llm.provider, "sys": digest(FOUNDATION_RX_SYSTEM), "neighbors": digest(neighbors)}
    results = {}
    for arm in arms:
        path = out / f"oracle_{arm}.json"
        title = HINT_TITLE_SET if args.hint_level == "set" else HINT_TITLE
        sig = digest({**base_sig, "arm": arm, "hint": digest(hints.get(arm)), "title": title})
        if path.exists() and (saved := json.loads(path.read_text(encoding="utf-8"))).get("signature") == sig:
            outputs = saved["outputs"]
        else:
            policy = FoundationPolicy(res, **kw) if arm == "base" else HintPolicy(res, hints[arm], title=title, **kw)
            outputs = policy.run(llm, cases, [None] * len(cases), neighbors, desc=f"principle_{arm}")
            example = policy.messages(cases[0], None, neighbors[0])[1]["content"]
            atomic_json(path, {"signature": sig, "outputs": outputs, "example_prompt": example})
        results[arm] = [judge.scores(o["herbs"], c.herbs, o["ok"]) for o, c in zip(outputs, cases)]
        results[arm + "_herbs"] = outputs

    subs = subsets(res, ids)
    titles = dict(SUBSETS)
    table = {a: {m: by_subset(np.array([s[m] for s in results[a]]), ids, subs) for m in ("f1", "soft_f1", "category_f1", "len_pred")}
             for a in arms}
    tests = {}
    if "base" in arms:
        pos = {c: i for i, c in enumerate(ids)}
        for a in arms:
            if a == "base":
                continue
            tests[a] = {}
            for s, _ in SUBSETS:
                ii = [pos[c] for c in ids if c in subs.get(s, ())]
                if len(ii) > 1:
                    tests[a][s] = paired_bootstrap([results[a][i]["f1"] for i in ii], [results["base"][i]["f1"] for i in ii])
    usage = llm.usage.summary()
    cost = round(usage.get("total", {}).get("cost_usd", 0.0), 3)
    atomic_json(out / "oracle.json", {"args": vars(args), "table": table, "tests": tests, "cost_usd_this_session": cost})

    names = [n for n, _ in SUBSETS if n in table[arms[0]]["f1"]]
    L = [f"# 治法神谕（{args.split} 前 {args.n} 例；底座 = 全训练集医案 k={args.case_k}）", ""]
    if "oracle" in tests and "prec_none" in tests["oracle"]:
        t = tests["oracle"]["prec_none"]
        up = t["diff"] >= args.margin and t["ci95"][0] > 0
        L.append(f"**判断：{'判对治法对开方有用' if up else '判对治法也没有明显帮助'}**。无先例子集 药物 F1：base "
                 f"{table['base']['f1']['prec_none']:.3f} → oracle {table['oracle']['f1']['prec_none']:.3f}（{t['diff']:+.3f}，"
                 f"95% CI [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]，阈值 {args.margin:.2f}）。")
    for metric, title in (("f1", "药物 F1"), ("category_f1", "治法级 category F1（检查是否按提示开方）"), ("soft_f1", "soft F1"), ("len_pred", "味数")):
        L += ["", f"## {title}", "", "| 组 | " + " | ".join(titles[n] for n in names) + " |", "|---|" + "---|" * len(names)]
        for a in arms:
            r = table[a][metric]
            L.append(f"| {a} | " + " | ".join(f"{r[n]:.3f}" if n in r else "—" for n in names) + " |")
    if tests:
        L += ["", "## 配对 bootstrap（药物 F1，相对 base）", "", "| 组 | " + " | ".join(titles[n] for n in names) + " |",
              "|---|" + "---|" * len(names)]
        for a, t in tests.items():
            L.append(f"| {a} − base | " + " | ".join(f"{t[n]['diff']:+.3f} [{t[n]['ci95'][0]:+.3f}, {t[n]['ci95'][1]:+.3f}]"
                                                    if n in t else "—" for n in names) + " |")
    L += ["", f"费用（本次会话，美元）：{cost}。base 与 eval_foundation 的 cases 组提示完全相同，同一缓存下不重复付费。",
          "oracle 的提示来自原方，不可部署，只回答“如果治法判对了，开方能好多少”；predicted 用 Ridge 预测的构成，是可部署的版本。"]
    (out / "oracle.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:3]))
    print(f"报告：{out / 'oracle.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "oracle"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", action="append", default=[])
        p.add_argument("--split", choices=["val", "test"], default="test")
        p.add_argument("--n", type=int, default=500)
        p.add_argument("--n_val", type=int, default=1000, help="选 Ridge alpha 用的 val 病例数")
        p.add_argument("--alphas", default="0.03,0.1,0.3,1,3")
        p.add_argument("--margin", type=float, default=0.03)
    sub.choices["predict"].add_argument("--foundation_dir", help="eval_foundation.py 的输出目录，用来计算底座实际处方的 category F1")
    o = sub.choices["oracle"]
    o.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    o.add_argument("--arms", default="base,oracle", help="base / oracle / predicted")
    o.add_argument("--case_k", type=int, default=5)
    o.add_argument("--hint_level", choices=["counts", "set"], default="counts",
                   help="counts：各类别约几味（泄漏较大）；set：只给主要类别，不给味数")
    args = ap.parse_args()
    if args.cmd == "predict":
        setup_logging()
        cmd_predict(args)
    else:
        bad = {a.strip() for a in args.arms.split(",")} - {"base", "oracle", "predicted"}
        if bad:
            ap.error(f"--arms 不认识：{bad}")
        cmd_oracle(args)


if __name__ == "__main__":
    main()
