"""set-evolution-v8 评测入口。

m0（不调 API）：完整训练集病例库；主方取 eval_foundation 的 cases 组输出，噪声组取 diagnose_hypotheses multi 的 3 次采样。
    P1 模糊度能否预测多输出增益（自适应 vs 平均分配，2 折交叉拟合阈值）；P2 G2 分型组方 F1@3 vs 重采样 3 次；
    多次采样投票的 F1@1。（"医案旁标注治法是否改善主方"要调 API，放在 run。）
run（M1 / 最终测试，调 API）：同预算对比全套基线；可用 --skills 载入冻结的技能库。
    val 上做 M1；最终测试用 --split test --skip 500（前 500 例已作开发集）。

  python scripts/eval_sets.py m0 --main_dir runs/foundation_test500 --noise_dir runs/hyp_diag --out runs/sets_m0
  python scripts/eval_sets.py run --split val --n 500 --out runs/sets_m1_val --set llm.workers=8
  python scripts/eval_sets.py run --split test --skip 500 --n 2000 --skills runs/sets_v8_s5000 --out runs/sets_test --set llm.workers=8

预先定下的判定线（docs/v8 指南 4.4）：P1 无先例子集、预算 1.5，自适应 − 平均分配 F1@K ≥ +0.02 且 CI 不含 0；
P2 无先例子集，G2 F1@3 − 重采样 3 次 ≥ +0.03；P3 F1@1 相对底座 ≥ −0.005。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from eval_foundation import SUBSETS, subsets
from scipy.stats import spearmanr

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.decision import text_key
from tcmskill.foundation.judge import (
    RANK_NS,
    FoundationJudge,
    merged_ranking,
    rank_metrics,
)
from tcmskill.knowledge import digest
from tcmskill.knowledge_evolution import atomic_json
from tcmskill.metrics import paired_bootstrap
from tcmskill.sets import PROTOCOL
from tcmskill.sets.candidates import (
    ListPolicy,
    MainPolicy,
    candidate,
    install_mock_handlers,
    precedent_candidates,
    sample_llm,
    type_candidates,
)
from tcmskill.sets.curator import Library
from tcmskill.sets.policy import (
    alternatives,
    fit_thresholds,
    k_adaptive,
    k_uniform,
    unit_hash,
)
from tcmskill.sets.principle import Categories
from tcmskill.sets.uncertainty import U_DEFS, Memory, ambiguity
from tcmskill.utils import setup_logging

BUDGETS = (1.5, 2.0)
TITLES = dict(SUBSETS)
RANK_KEYS = [f"{m}@{n}" for n in RANK_NS for m in ("p", "r", "ndcg")]


# ---------------------------------------------------------------------- 准备
def prepare(args):
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"
    cfg.llm.thinking = False
    if getattr(args, "llm", None):
        cfg.llm.provider = args.llm
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    res = Resources(cfg)
    ids = res.select(args.split, args.skip + args.n)[args.skip:]
    cases = res.get(ids)
    if any(c.split == "train" for c in cases):
        raise SystemExit("评测病例不能来自训练集")
    cats = Categories(res)
    mem = Memory(res, cats)
    mem.add(res.get(res.splits["train"]))   # 完整病例库：val / test 永不入库
    nbs = mem.neighbors(cases, 20)
    lib = Library(Path(args.skills) / "skills", json.loads((Path(args.skills) / "state.json").read_text())["library"]) \
        if getattr(args, "skills", None) else None
    att = {c.cid: lib.attachment(f"cat_{c.cat}") if lib and lib.active(f"cat_{c.cat}") else None for c in cases}
    plans = []
    for c, nb in zip(cases, nbs):
        prec = mem.precedent(c)
        same = set(mem.by_key.get(text_key(c.desc), ()))
        g1 = precedent_candidates(nb[:5], cats, same, k=3)
        g2 = type_candidates(nb, cats, dict(res.herb_freq), att[c.cid], k=3)
        plans.append({"precedent": prec, "u": ambiguity(nb, cats, k=5), "g1": g1, "g2": g2,
                      "alts": alternatives(prec, g1, g2), "same": sorted(same)})
    return cfg, res, ids, cases, cats, mem, nbs, plans, lib


def as_cands(outputs, source, cats):
    return [candidate(o["herbs"], source, cats) if o.get("ok", bool(o.get("herbs"))) else None for o in outputs]


def ordered(main, rest, k=3):
    out, seen = [], set()
    for c in [main] + list(rest):
        if c and c["herbs"] and frozenset(c["herbs"]) not in seen:
            seen.add(frozenset(c["herbs"]))
            out.append(c)
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------------- 打分
def score_sets(lists, ks, cases, judge):
    """lists：每例有序候选；ks：每例实际给几个。返回逐例指标。"""
    rows = []
    for c, lst, k in zip(cases, lists, ks):
        out = lst[:k]
        per = [judge.scores(x["herbs"], c.herbs) for x in out] or [judge.scores([], c.herbs, ok=False)]
        r = {"n_out": len(out), "f1@1": per[0]["f1"], "f1@K": max(p["f1"] for p in per),
             "category_f1@K": max(p["category_f1"] for p in per), "soft_f1@1": per[0]["soft_f1"],
             **{f"single_{k_}": per[0][k_] for k_ in RANK_KEYS},
             **{f"merged_{k_}": v for k_, v in rank_metrics(merged_ranking([x['herbs'] for x in out]), c.herbs).items()}}
        r["_f1s"] = [p["f1"] for p in per]
        rows.append(r)
    return rows


def allocation(name, cids, u=None, thresholds=None, budget=1.0, seed=0):
    if name == "always":
        return [int(budget)] * len(cids)
    if name == "uniform":
        return [k_uniform(c, budget, 3, seed) for c in cids]
    return [k_adaptive(x, thresholds) for x in u]


def oracle_allocation(f1_at, budget):
    """事后神谕分配（不可部署）：按实际的多输出增益贪心分配额外名额，平均方数等于预算。
    给出"任何模糊度定义最多能让分配带来多少"的上限。"""
    n = len(f1_at)
    extra = round((budget - 1) * n)
    ks = np.ones(n, int)
    while extra > 0:
        best, best_rate, best_step = None, -1.0, 1
        for i in range(n):
            if ks[i] >= 3:
                continue
            one = f1_at[i, ks[i]] - f1_at[i, ks[i] - 1]
            if one > best_rate:
                best, best_rate, best_step = i, one, 1
            if ks[i] == 1 and extra >= 2 and (f1_at[i, 2] - f1_at[i, 0]) / 2 > best_rate:
                best, best_rate, best_step = i, (f1_at[i, 2] - f1_at[i, 0]) / 2, 2
        if best is None:
            break
        ks[best] += best_step
        extra -= best_step
    return ks.tolist()


def add_oracle(entries, methods, ours, cases, ids, judge, subs):
    fm = f1_at_matrix(methods[ours], cases, judge)
    for b in BUDGETS:
        ks = oracle_allocation(fm, b)
        rows = score_sets(methods[ours], ks, cases, judge)
        entries.append({"name": f"{ours}（神谕分配，不可部署）", "method": ours, "alloc": "oracle", "budget": b, "rows": rows,
                        "ks": ks, "summary": summarize(rows, ids, subs), "_lists": methods[ours]})


def crossfit_adaptive(u, f1_at, cids, budget, seed=0):
    """2 折交叉拟合：一折上拟合阈值，用到另一折。"""
    fold = np.array([unit_hash("fold", seed, c) < 0.5 for c in cids])
    ks = np.zeros(len(cids), int)
    for f in (True, False):
        tr, te = fold == f, fold != f
        t1, t2, _, _ = fit_thresholds(u[tr], f1_at[tr], budget)
        ks[te] = [k_adaptive(x, (t1, t2)) for x in u[te]]
    return ks.tolist()


def f1_at_matrix(lists, cases, judge):
    m = np.zeros((len(cases), 3))
    for i, (c, lst) in enumerate(zip(cases, lists)):
        f = [judge.scores(x["herbs"], c.herbs)["f1"] for x in lst[:3]] or [0.0]
        f += [f[-1]] * (3 - len(f))
        m[i] = np.maximum.accumulate(f)
    return m


def type_coverage(res, cases, lists, ks):
    """训练集里同描述有 ≥2 首不同原方的病例：输出覆盖了几种（与某首 F1 ≥ 0.5 即算覆盖）。"""
    from tcmskill.metrics import prf
    groups = {}
    for cid in res.splits["train"]:
        groups.setdefault(text_key(res.cases[cid].desc), set()).add(frozenset(res.cases[cid].herbs))
    vals = []
    for c, lst, k in zip(cases, lists, ks):
        types = groups.get(text_key(c.desc), set())
        if len(types) >= 2:
            vals.append(np.mean([any(prf(x["herbs"], t)[2] >= 0.5 for x in lst[:k]) for t in types]))
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


# ---------------------------------------------------------------------- 报告
def summarize(rows, ids, subs):
    pos = {c: i for i, c in enumerate(ids)}
    out = {}
    for name, _ in SUBSETS:
        ii = [pos[c] for c in ids if c in subs.get(name, ())]
        if ii:
            out[name] = {k: float(np.mean([rows[i][k] for i in ii])) for k in rows[0] if not k.startswith("_")}
    return out


def boot(a_rows, b_rows, key, ids, subs, name):
    pos = {c: i for i, c in enumerate(ids)}
    ii = [pos[c] for c in ids if c in subs.get(name, ())]
    return paired_bootstrap([a_rows[i][key] for i in ii], [b_rows[i][key] for i in ii]) if len(ii) > 1 else None


def table(entries, subs_names, key):
    L = ["| 方法 | 预算 | 平均方数 | " + " | ".join(TITLES[n] for n in subs_names) + " |", "|---|---|---|" + "---|" * len(subs_names)]
    for e in entries:
        s = e["summary"]
        L.append(f"| {e['name']} | {e['budget']:g} | {s['overall']['n_out']:.2f} | "
                 + " | ".join(f"{s[n][key]:.3f}" if n in s else "—" for n in subs_names) + " |")
    return L


def budget_check(entries, tol, allow):
    bad = [e for e in entries if abs(e["summary"]["overall"]["n_out"] - e["budget"]) > tol]
    if bad and not allow:
        raise SystemExit("预算不一致，拒绝比较：" + "；".join(f"{e['name']} 预算 {e['budget']} 实际 {e['summary']['overall']['n_out']:.2f}" for e in bad)
                         + "（确需比较加 --allow_budget_mismatch，报告会标注）")
    for e in bad:
        e["name"] += "（⚠ 预算不符）"


def build_entries(methods, ours, cases, ids, cids, u, judge, subs, seed, adaptive_lists=None):
    """methods：名称 → 每例有序候选；ours：参与自适应分配的方法名。返回各预算下的条目。"""
    entries = []
    for name, lists in methods.items():
        for alloc, b in [("always", 1)] + [("uniform", x) for x in BUDGETS] + [("always", 3)]:
            ks = allocation(alloc, cids, budget=b, seed=seed)
            rows = score_sets(lists, ks, cases, judge)
            label = f"{name}" + ("" if alloc == "always" else "（平均分配）")
            entries.append({"name": label, "method": name, "alloc": alloc, "budget": b, "rows": rows, "ks": ks,
                            "summary": summarize(rows, ids, subs)})
    for name in ours:
        fm = f1_at_matrix(methods[name], cases, judge)
        for b in BUDGETS:
            ks = crossfit_adaptive(u, fm, cids, b, seed)
            rows = score_sets(methods[name], ks, cases, judge)
            entries.append({"name": f"{name}（自适应）", "method": name, "alloc": "adaptive", "budget": b, "rows": rows,
                            "ks": ks, "summary": summarize(rows, ids, subs)})
    return entries


def find(entries, method, alloc, budget):
    return next(e for e in entries if e["method"] == method and e["alloc"] == alloc and e["budget"] == budget)


def verdict_lines(entries, ids, subs, ours, base, noise, g2, focus="prec_none"):
    L, out = [], {}
    a, uni = find(entries, ours, "adaptive", 1.5), find(entries, ours, "uniform", 1.5)
    t = boot(a["rows"], uni["rows"], "f1@K", ids, subs, focus)
    out["P1"] = t and (t["diff"] >= 0.02 and t["ci95"][0] > 0)
    L.append("- **P1 名额分配**（无先例，预算 1.5，自适应 − 平均分配 F1@K ≥ +0.02 且 CI 不含 0）："
             + (f"{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] → {'通过' if out['P1'] else '未通过'}" if t else "—"))
    for b in BUDGETS:
        orc = next((e for e in entries if e["method"] == ours and e["alloc"] == "oracle" and e["budget"] == b), None)
        if orc:
            t = boot(orc["rows"], find(entries, ours, "uniform", b)["rows"], "f1@K", ids, subs, focus)
            out[f"P1_ceiling_{b:g}"] = t["diff"] if t else None
            L.append(f"  - 参考上限（不可部署）：预算 {b:g} 神谕分配 − 平均分配 = "
                     + (f"{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]" if t else "—")
                     + ("；上限不到 +0.02，任何模糊度定义都不可能通过 P1" if t and b == 1.5 and t["diff"] < 0.02 else ""))
    if noise and g2:
        t = boot(find(entries, g2, "always", 3)["rows"], find(entries, noise, "always", 3)["rows"], "f1@K", ids, subs, focus)
        out["P2"] = t and t["diff"] >= 0.03
        L.append("- **P2 分型候选**（无先例，G2 F1@3 − 重采样 3 次 ≥ +0.03）："
                 + (f"{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] → {'通过' if out['P2'] else '未通过'}" if t else "—"))
    if base and base != ours:
        t = boot(find(entries, ours, "always", 1)["rows"], find(entries, base, "always", 1)["rows"], "f1@1", ids, subs, "overall")
        out["P3"] = t and t["diff"] >= -0.005
        L.append(f"- **P3 不伤主方**（F1@1 相对底座 ≥ −0.005）：{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] → "
                 f"{'通过' if out['P3'] else '未通过'}")
    return L, out


def write_report(path, title, entries, ids, subs, u, cases, res, verdict, extra=(), cost=None, mismatch=False):
    names = [n for n, _ in SUBSETS if any(c in subs.get(n, ()) for c in ids)]
    L = [f"# {title}", "", "## 判定（预先定下的阈值）", ""] + verdict + [""]
    if mismatch:
        L.append("⚠ 本报告用 --allow_budget_mismatch 放行了预算不一致的比较。")
    for b in [1] + list(BUDGETS) + [3]:
        group = [e for e in entries if e["budget"] == b]
        if not group:
            continue
        L += ["", f"## 预算 {b:g}", "", "F1@K（集合中事后最好的一个，不可部署；预算 1 即 F1@1）：", ""] + table(group, names, "f1@K")
        L += ["", "category F1@K：", ""] + table(group, names, "category_f1@K")
        L += ["", "排序指标（全部；单方 = 主方顺序，多方 = 按出现次数合并；两者分列不混比）：", "",
              "| 方法 | " + " | ".join(f"单方 {k}" for k in RANK_KEYS) + " | " + " | ".join(f"合并 {k}" for k in RANK_KEYS) + " |",
              "|---|" + "---|" * (2 * len(RANK_KEYS))]
        for e in group:
            o = e["summary"]["overall"]
            L.append(f"| {e['name']} | " + " | ".join(f"{o['single_' + k]:.3f}" for k in RANK_KEYS) + " | "
                     + " | ".join(f"{o['merged_' + k]:.3f}" for k in RANK_KEYS) + " |")
        cov = [(e["name"], *type_coverage(res, cases, e["_lists"], e["ks"])) for e in group if "_lists" in e]
        if cov and cov[0][2]:
            L += ["", f"分型覆盖率（训练集同描述有多首不同原方的 {cov[0][2]} 例）：" + "；".join(f"{n} {v:.3f}" for n, v, _ in cov)]
    ordered_u = np.argsort(u)
    single = [e for e in entries if e["budget"] == 1]
    L += ["", "## 把握度曲线（按 u 从低到高，累计 F1@1）", "", "| 方法 | " + " | ".join(f"{q}%" for q in (20, 40, 60, 80, 100)) + " |",
          "|---|" + "---|" * 5]
    for e in single:
        f = np.array([r["f1@1"] for r in e["rows"]])[ordered_u]
        L.append(f"| {e['name']} | " + " | ".join(f"{f[: max(1, int(len(f) * q / 100))].mean():.3f}" for q in (20, 40, 60, 80, 100)) + " |")
    L += [""] + list(extra)
    if cost is not None:
        L.append(f"\n费用（本次会话，美元）：{cost}")
    L.append("\n用到原方的事后量（F1@K、category F1@K、覆盖率）均不可部署，只用于比较候选集合。")
    Path(path).write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------------- m0
def cmd_m0(args):
    setup_logging()
    _, res, ids, cases, cats, _, nbs, plans, _ = prepare(args)
    judge, subs = FoundationJudge(res), subsets(res, ids)
    saved = {r["cid"]: r["output"] for r in json.loads(Path(args.main_dir, "preds_cases.json").read_text(encoding="utf-8"))["rows"]}
    if not all(c in saved for c in ids):
        raise SystemExit("main_dir 的病例与本次不一致")
    main = as_cands([saved[c] for c in ids], "G0", cats)
    methods = {"底座单方 + 备选（本方法）": [ordered(m, p["alts"]) for m, p in zip(main, plans)],
               "照抄前 K 医案": [ordered(None, [candidate(n["herbs"], f"G1:C{i + 1}", cats) for i, n in enumerate(nb[:3])]) for nb in nbs],
               "G2 分型组方": [ordered(None, p["g2"]) for p in plans]}
    extra, noise_name = [], None
    if args.noise_dir:
        noise = [json.loads(Path(args.noise_dir, f"multi_noise_s{k}.json").read_text(encoding="utf-8"))["outputs"] for k in range(3)]
        by = [{o["cid"]: o for o in n} for n in noise]
        noise_name = "重采样 3 次"
        methods[noise_name] = [ordered(main[i], [candidate(b[c]["herbs"], f"G3:s{k}", cats) for k, b in enumerate(by) if b[c]["ok"]])
                               for i, c in enumerate(ids)]
        vote = []
        for c in cases:
            sets_ = [by[k][c.cid]["herbs"] for k in range(3) if by[k][c.cid]["ok"]]
            m = merged_ranking(sets_)
            cnt = {h: sum(h in s for s in sets_) for h in m}
            vote.append(judge.scores([h for h in m if cnt[h] >= 2] or (sets_[0] if sets_ else []), c.herbs)["f1"])
        base_f1 = [judge.scores(m["herbs"], c.herbs)["f1"] if m else 0.0 for m, c in zip(main, cases)]
        t = paired_bootstrap(vote, base_f1)
        extra.append(f"多次采样投票（3 次中出现 ≥ 2 次的药）的 F1@1：{np.mean(vote):.3f}，相对底座单方 {t['diff']:+.3f} "
                     f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]")
    cids = ids
    ours = "底座单方 + 备选（本方法）"
    all_u = {d: np.array([p["u"][d] for p in plans]) for d in U_DEFS}
    fm = f1_at_matrix(methods[ours], cases, judge)
    gain = fm[:, 2] - fm[:, 0]
    extra += ["## 模糊度能否预测多输出增益（F1@3 − F1@1，事后量）", "", "| 定义 | Spearman | 增益：u 最低 20% | 最高 20% |", "|---|---|---|---|"]
    for d, u in all_u.items():
        q = np.argsort(u)
        n5 = max(1, len(u) // 5)
        extra.append(f"| {d} | {spearmanr(u, gain).statistic:+.3f} | {gain[q[:n5]].mean():.3f} | {gain[q[-n5:]].mean():.3f} |")
    entries = build_entries(methods, [ours], cases, ids, cids, all_u[args.u_def], judge, subs, args.seed)
    add_oracle(entries, methods, ours, cases, ids, judge, subs)
    for e in entries:
        e["_lists"] = methods[e["method"]]
    budget_check([e for e in entries if e["alloc"] != "adaptive"], 0.05, True)
    budget_check([e for e in entries if e["alloc"] == "adaptive"], args.budget_tol, args.allow_budget_mismatch)
    verdict, flags = verdict_lines(entries, ids, subs, ours, None, noise_name, "G2 分型组方")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_report(out / "m0.md", f"{PROTOCOL} M0（{args.split} {args.skip}–{args.skip + args.n}，不调 API；u = {args.u_def}）",
                 entries, ids, subs, all_u[args.u_def], cases, res, verdict, extra)
    atomic_json(out / "m0.json", {"args": vars(args), "flags": flags,
                                  "entries": [{k: v for k, v in e.items() if k in ("name", "budget", "summary")} for e in entries]})
    print("\n".join(verdict))
    print(f"报告：{out / 'm0.md'}")


# ---------------------------------------------------------------------- run（M1 / 最终测试）
def cmd_run(args):
    setup_logging()
    cfg, res, ids, cases, cats, _, nbs, plans, lib = prepare(args)
    judge, subs = FoundationJudge(res), subsets(res, ids)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = {"max_herbs": int(cfg.prescribe.max_herbs), "retry_passes": int(cfg.skillbook.retry_passes),
          "retry_wait": float(cfg.skillbook.retry_wait)}
    nb5 = [nb[:5] for nb in nbs]
    sig = {"protocol": PROTOCOL, "ids": ids, "model": cfg.llm.model, "provider": cfg.llm.provider, "nb": digest(nb5)}
    llms = []

    def cached(name, extra_sig, compute):
        p = out / f"arm_{name}.json"
        s = digest({**sig, **extra_sig, "arm": name})
        if p.exists() and (d := json.loads(p.read_text(encoding="utf-8"))).get("signature") == s:
            return d["outputs"]
        o = compute()
        atomic_json(p, {"signature": s, "outputs": o})
        return o

    llm = sample_llm(cfg, cfg.llm.temperature, cfg.llm.cache_path, out / "calls_main.jsonl")
    install_mock_handlers(llm)
    llms.append(llm)
    plain = MainPolicy(res, cats, annotate=False, **kw)
    annot = MainPolicy(res, cats, annotate=True, **kw)
    docs = {}
    if lib:
        for c in cases:
            ds = [d for d in ("general", f"cat_{c.cat}") if lib.active(d)]
            docs[c.cid] = "\n\n".join(f"〔{d} v{lib.current(d)}〕\n{lib.text(d)}" for d in ds)
    g0_plain = cached("g0_plain", {}, lambda: plain.generate(llm, cases, nb5, desc="G0_plain"))
    g0 = cached("g0", {"annotate": True, "docs": digest(docs)}, lambda: annot.generate(llm, cases, nb5, docs, desc="G0"))
    noise = []
    for k in range(3):
        lk = sample_llm(cfg, args.noise_temperature, out / f"noise_cache_s{k}.sqlite", out / f"calls_noise_s{k}.jsonl")
        llms.append(lk)
        noise.append(cached(f"noise_s{k}", {"t": args.noise_temperature},
                            lambda lk=lk, k=k: plain.generate(lk, cases, nb5, desc=f"G3_s{k}")))
    lst = cached("list3", {}, lambda: ListPolicy(res, cats, 3, kw["max_herbs"]).run(llm, cases, nb5))

    base_main, our_main = as_cands(g0_plain, "G0", cats), as_cands(g0, "G0", cats)
    methods = {"底座单方": [ordered(m, []) for m in base_main],
               "重采样 3 次": [ordered(m, [x for k, n in enumerate(noise) for x in as_cands([n[i]], f"G3:s{k}", cats)])
                            for i, m in enumerate(base_main)],
               "照抄前 K 医案": [ordered(None, [candidate(n["herbs"], f"G1:C{i + 1}", cats) for i, n in enumerate(nb[:3])]) for nb in nbs],
               "LLM 一次列 K 种治法": [ordered(None, o["sets"]) for o in lst],
               "G2 分型组方": [ordered(None, p["g2"]) for p in plans],
               "永远 K 个（底座主方 + 备选）": [ordered(m, p["alts"]) for m, p in zip(base_main, plans)],
               "本方法": [ordered(m, p["alts"]) for m, p in zip(our_main, plans)]}
    u = np.array([p["u"][args.u_def] for p in plans])
    entries = build_entries(methods, ["本方法"], cases, ids, ids, u, judge, subs, args.seed)
    add_oracle(entries, methods, "本方法", cases, ids, judge, subs)
    for e in entries:
        e["_lists"] = methods[e["method"]]
    budget_check([e for e in entries if e["alloc"] == "adaptive"], args.budget_tol, args.allow_budget_mismatch)
    verdict, flags = verdict_lines(entries, ids, subs, "本方法", "底座单方", "重采样 3 次", "G2 分型组方")
    t = boot(score_sets(methods["本方法"], [1] * len(ids), cases, judge), score_sets(methods["底座单方"], [1] * len(ids), cases, judge),
             "f1@1", ids, subs, "overall")
    extra = [f"医案旁标注治法{'+ 技能' if lib else ''}对主方的影响（F1@1，本方法 − 底座单方）：{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]"]
    cost = round(sum(x.usage.summary().get("total", {}).get("cost_usd", 0.0) for x in llms), 3)
    title = f"{PROTOCOL} {'最终测试' if lib else 'M1 静态版本'}（{args.split} {args.skip}–{args.skip + args.n}；u = {args.u_def}）"
    write_report(out / "report.md", title, entries, ids, subs, u, cases, res, verdict, extra, cost, args.allow_budget_mismatch)
    atomic_json(out / "metrics.json", {"args": vars(args), "flags": flags, "cost_usd": cost,
                                       "entries": [{k: v for k, v in e.items() if k in ("name", "budget", "summary")} for e in entries]})
    print("\n".join(verdict))
    print(f"报告：{out / 'report.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("m0", "run"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--config", default="configs/default.yaml")
        p.add_argument("--set", action="append", default=[])
        p.add_argument("--split", choices=["val", "test"], default="test" if name == "m0" else "val")
        p.add_argument("--n", type=int, default=500)
        p.add_argument("--skip", type=int, default=0, help="跳过前若干例（最终测试用 --skip 500 避开开发集）")
        p.add_argument("--u_def", choices=U_DEFS, default="dispersion")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--budget_tol", type=float, default=0.1)
        p.add_argument("--allow_budget_mismatch", action="store_true")
    sub.choices["m0"].add_argument("--main_dir", required=True, help="eval_foundation 的输出目录（用 preds_cases.json 作主方）")
    sub.choices["m0"].add_argument("--noise_dir", help="diagnose_hypotheses multi 的输出目录（3 次温度采样）")
    r = sub.choices["run"]
    r.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    r.add_argument("--skills", help="冻结的技能库：evolve_sets 的运行目录")
    r.add_argument("--noise_temperature", type=float, default=0.7)
    args = ap.parse_args()
    {"m0": cmd_m0, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
