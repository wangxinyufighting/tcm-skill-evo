"""set-evolution-v8（第 2 版）评测入口：M1（未学习的 agent，val）与最终测试（冻结的技能库，未碰过的测试病例）。

  python scripts/eval_sets.py --split val --n 500 --out runs/sets2_m1_val --set llm.workers=8
  python scripts/eval_sets.py --split val --n 500 --out runs/sets2_m1_val --ablate case_types,principle_herbs,herb_knowledge,symptom_relations,lookup
  python scripts/eval_sets.py --split test --skip 500 --n 2000 --skills runs/sets_v8_s2000 --out runs/sets2_test --set llm.workers=8
  python scripts/eval_sets.py --split val --n 40 --out runs/sets2_mock --llm mock                     # 流程检查 + 估费

评测时 agent 每例都给出 K−1 个备选（同预算比较需要），同时记录它自己要求的备选个数：
"agent 自主分配"只取它要求的个数；平均分配、永远 K 个都从同一组候选里截取。所有基线走同一候选集合接口。
判定线（指南 4.4，在 agent 的真实结果上判）：P1 自主分配 − 平均分配 F1@K ≥ +0.02；
P2 无先例子集，同分配下 agent F1@K − 重采样 ≥ +0.03；P3 F1@1 相对底座 ≥ −0.005。P0 在数据流上判（evolve_sets）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from eval_foundation import SUBSETS, subsets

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
from tcmskill.knowledge_evolution import atomic_json, load_kb
from tcmskill.metrics import paired_bootstrap, prf
from tcmskill.sets import PROTOCOL
from tcmskill.sets.agent import Agent, install_mock_agent
from tcmskill.sets.baselines_sets import (
    BasePolicy,
    ListPolicy,
    candidate,
    install_mock_handlers,
    k_uniform,
    sample_llm,
    type_candidates,
)
from tcmskill.sets.curator import Library
from tcmskill.sets.principle import Categories
from tcmskill.sets.resources import DEFAULT_ON, RESOURCES, CaseLibrary, Knowledge
from tcmskill.utils import setup_logging

TITLES = dict(SUBSETS)
RANK_KEYS = [f"{m}@{n}" for n in RANK_NS for m in ("p", "r", "ndcg")]
AGENT = "agent（本方法）"
BASE, RESAMPLE = "底座单方", "重采样"


# ---------------------------------------------------------------------- 打分与汇总
def ordered(cands, k=3):
    out, seen = [], set()
    for c in cands:
        if c and c["herbs"] and frozenset(c["herbs"]) not in seen:
            seen.add(frozenset(c["herbs"]))
            out.append(c)
    return out[:k]


def score_sets(lists, ks, cases, judge):
    rows = []
    for c, lst, k in zip(cases, lists, ks):
        out = lst[:k]
        per = [judge.scores(x["herbs"], c.herbs) for x in out] or [judge.scores([], c.herbs, ok=False)]
        rows.append({"n_out": len(out), "f1@1": per[0]["f1"], "f1@K": max(p["f1"] for p in per),
                     "category_f1@1": per[0]["category_f1"], "category_f1@K": max(p["category_f1"] for p in per),
                     "soft_f1@1": per[0]["soft_f1"], **{f"single_{k_}": per[0][k_] for k_ in RANK_KEYS},
                     **{f"merged_{k_}": v for k_, v in rank_metrics(merged_ranking([x["herbs"] for x in out]), c.herbs).items()}})
    return rows


def summarize(rows, ids, subs):
    pos = {c: i for i, c in enumerate(ids)}
    out = {}
    for name, _ in SUBSETS:
        ii = [pos[c] for c in ids if c in subs.get(name, ())]
        if ii:
            out[name] = {k: float(np.mean([rows[i][k] for i in ii])) for k in rows[0]}
    return out


def boot(a, b, key, ids, subs, name):
    pos = {c: i for i, c in enumerate(ids)}
    ii = [pos[c] for c in ids if c in subs.get(name, ())]
    return paired_bootstrap([a[i][key] for i in ii], [b[i][key] for i in ii]) if len(ii) > 1 else None


def fmt_t(t):
    return f"{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]" if t else "—"


def type_coverage(res, cases, lists, ks):
    """训练集里同描述有 ≥2 首不同原方的病例：输出覆盖了几种（与某首 F1 ≥ 0.5 即算覆盖）。"""
    groups = {}
    for cid in res.splits["train"]:
        groups.setdefault(text_key(res.cases[cid].desc), set()).add(frozenset(res.cases[cid].herbs))
    vals = [np.mean([any(prf(x["herbs"], t)[2] >= 0.5 for x in lst[:k]) for t in groups[text_key(c.desc)]])
            for c, lst, k in zip(cases, lists, ks) if len(groups.get(text_key(c.desc), ())) >= 2]
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


# ---------------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--skip", type=int, default=0, help="跳过前若干例（最终测试用 --skip 500 避开开发集）")
    ap.add_argument("--k_max", type=int, default=3)
    ap.add_argument("--skills", help="冻结的技能库：evolve_sets 的运行目录")
    ap.add_argument("--res", action="append", default=[], help="资源开关 name=on|off，可多次给")
    ap.add_argument("--kg_dir", default="", help="方剂与证治知识图谱目录（tcm_kg）")
    ap.add_argument("--ablate", default="", help="逐项关闭的资源，逗号分隔；每项一整套 agent 调用")
    ap.add_argument("--noise_temperature", type=float, default=0.7)
    ap.add_argument("--budget_tol", type=float, default=0.05)
    ap.add_argument("--allow_budget_mismatch", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"
    cfg.llm.thinking = False
    if args.llm:
        cfg.llm.provider = args.llm
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    res = Resources(cfg)
    ids = res.select(args.split, args.skip + args.n)[args.skip:]
    cases = res.get(ids)
    if any(c.split == "train" for c in cases):
        raise SystemExit("评测病例不能来自训练集")
    cats, judge = Categories(res), FoundationJudge(res)
    lib = CaseLibrary(res, cats)
    lib.add(res.get(res.splits["train"]))   # 完整病例库；val / test 永不入库
    nbs = lib.neighbors(cases, 20)
    subs = subsets(res, ids)
    enabled = dict(DEFAULT_ON)
    for kv in args.res:
        k, v = kv.split("=", 1)
        if k not in RESOURCES:
            raise SystemExit(f"未知资源 {k}；可选：{', '.join(RESOURCES)}")
        enabled[k] = v.lower() in ("on", "true", "1", "yes")
    if not args.kg_dir:
        enabled["formula_kg"] = False
    kb = load_kb(res, cfg) if (enabled["herb_knowledge"] or enabled["symptom_relations"]) else None
    agent = Agent(res, cats, Knowledge(res, cats, kb, args.kg_dir or None), enabled, k_max=args.k_max,
                  max_herbs=int(cfg.prescribe.max_herbs))
    skills = None
    if args.skills:
        st = json.loads((Path(args.skills) / "state.json").read_text(encoding="utf-8"))
        skills = Library(Path(args.skills) / "skills", st["library"])
    docs = {}
    for c in cases:
        if skills:
            names = dict.fromkeys(["general", "policy", skills.resolve(f"cat_{c.cat}")])
            docs[c.cid] = "\n\n".join(f"〔{d}〕\n{skills.text(d)}" for d in names if skills.active(d))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sig = {"protocol": PROTOCOL, "version": 2, "ids": ids, "model": cfg.llm.model, "provider": cfg.llm.provider,
           "nb": digest([[n["cid"] for n in nb] for nb in nbs]), "k_max": args.k_max}
    llms, calls = [], {}

    def cached(name, extra, compute):
        p = out / f"arm_{name}.json"
        s = digest({**sig, **extra, "arm": name})
        if p.exists() and (d := json.loads(p.read_text(encoding="utf-8"))).get("signature") == s:
            return d["outputs"]
        o = compute()
        atomic_json(p, {"signature": s, "outputs": o})
        return o

    llm = sample_llm(cfg, cfg.llm.temperature, cfg.llm.cache_path, out / "calls_main.jsonl")
    install_mock_handlers(llm)
    install_mock_agent(llm)
    llms.append(llm)
    kw = {"max_herbs": int(cfg.prescribe.max_herbs), "retry_passes": int(cfg.skillbook.retry_passes),
          "retry_wait": float(cfg.skillbook.retry_wait)}

    # agent 与资源消融
    agent_runs = {AGENT: cached("agent", {"enabled": enabled, "docs": digest(docs), "kg": args.kg_dir},
                                lambda: agent.run(llm, cases, nbs, docs, enabled, alternatives="force"))}
    for r in [x.strip() for x in args.ablate.split(",") if x.strip()]:
        if r not in RESOURCES:
            raise SystemExit(f"未知资源 {r}")
        off = {**enabled, r: False}
        agent_runs[f"agent·关 {r}"] = cached(f"agent_off_{r}", {"enabled": off, "docs": digest(docs), "kg": args.kg_dir},
                                             lambda off=off, r=r: agent.run(llm, cases, nbs, docs, off, alternatives="force", desc=f"agent_off_{r}"))
    # 基线
    base = cached("base", {}, lambda: BasePolicy(res, **kw).generate(llm, cases, nbs))
    noise = []
    for k in range(args.k_max):
        lk = sample_llm(cfg, args.noise_temperature, out / f"noise_cache_s{k}.sqlite", out / f"calls_noise_s{k}.jsonl")
        llms.append(lk)
        noise.append(cached(f"noise_s{k}", {"t": args.noise_temperature},
                            lambda lk=lk, k=k: BasePolicy(res, **kw).generate(lk, cases, nbs, desc=f"resample_{k}")))
    lst = cached("list", {"k": args.k_max}, lambda: ListPolicy(res, cats, args.k_max, kw["max_herbs"]).run(llm, cases, [nb[:5] for nb in nbs]))

    def c_of(o, src):
        return candidate(o["herbs"], src, cats) if o.get("ok") else None

    K = args.k_max
    methods = {name: [agent.candidate_set(r, K) for r in runs] for name, runs in agent_runs.items()}
    methods[BASE] = [ordered([c_of(b, "base")]) for b in base]
    methods[RESAMPLE] = [ordered([c_of(base[i], "base")] + [c_of(n[i], f"s{k}") for k, n in enumerate(noise)], K) for i in range(len(cases))]
    methods["照抄前 K 医案（基线，非上限）"] = [ordered([candidate(n["herbs"], f"C{j + 1}", cats) for j, n in enumerate(nb[:K])], K) for nb in nbs]
    methods["程序分型组方（基线，非上限）"] = [ordered(type_candidates(nb, cats, dict(res.herb_freq), k=K), K) for nb in nbs]
    methods["未学习的一次列 K 种治法"] = [ordered(o["sets"], K) for o in lst]
    for name, runs in agent_runs.items():
        calls[name] = float(np.mean([r["calls"] for r in runs]))
    calls.update({BASE: 1.0, RESAMPLE: 1.0 + (K - 1), "未学习的一次列 K 种治法": 1.0,
                  "照抄前 K 医案（基线，非上限）": 0.0, "程序分型组方（基线，非上限）": 0.0})

    # 分配：agent 自己要求的个数 → 预算 B；所有方法在同一分配、平均分配（预算 B）、永远 K 个下比较
    own = [1 + min(r["main"]["need"], K - 1) for r in agent_runs[AGENT]]
    B = float(np.mean(own))
    allocs = {"1": [1] * len(ids), "agent 自主": own, "平均分配": [k_uniform(c, B, K, args.seed) for c in ids], f"永远 {K}": [K] * len(ids)}
    entries = []
    for alloc, ks in allocs.items():
        for name, lists in methods.items():
            rows = score_sets(lists, ks, cases, judge)
            entries.append({"name": name, "alloc": alloc, "ks": ks, "rows": rows, "summary": summarize(rows, ids, subs), "lists": lists})
    budgets = {a: float(np.mean(ks)) for a, ks in allocs.items()}
    if abs(budgets["平均分配"] - B) > args.budget_tol and not args.allow_budget_mismatch:
        raise SystemExit(f"平均分配的预算 {budgets['平均分配']:.2f} 与 agent 自主 {B:.2f} 不一致（加 --allow_budget_mismatch 放行）")

    def find(name, alloc):
        return next(e for e in entries if e["name"] == name and e["alloc"] == alloc)

    names = [n for n, _ in SUBSETS if any(c in subs.get(n, ()) for c in ids)]
    t1 = boot(find(AGENT, "agent 自主")["rows"], find(AGENT, "平均分配")["rows"], "f1@K", ids, subs, "overall")
    t1n = boot(find(AGENT, "agent 自主")["rows"], find(AGENT, "平均分配")["rows"], "f1@K", ids, subs, "prec_none")
    t2 = boot(find(AGENT, "agent 自主")["rows"], find(RESAMPLE, "agent 自主")["rows"], "f1@K", ids, subs, "prec_none")
    t3 = boot(find(AGENT, "1")["rows"], find(BASE, "1")["rows"], "f1@1", ids, subs, "overall")
    flags = {"P1": bool(t1 and t1["diff"] >= 0.02), "P2": bool(t2 and t2["diff"] >= 0.03), "P3": bool(t3 and t3["diff"] >= -0.005)}
    cost = round(sum(x.usage.summary().get("total", {}).get("cost_usd", 0.0) for x in llms), 3)

    L = [f"# {PROTOCOL}（第 2 版）{'最终测试（冻结技能库）' if skills else 'M1：未学习的 agent'}（{args.split} {args.skip}–{args.skip + args.n}）", "",
         "## 判定线（指南 4.4，预先定下）", "",
         f"- **P1 知道何时不确定**：同预算（{B:.2f} 个方）agent 自主分配 − 平均分配 F1@K ≥ +0.02：{fmt_t(t1)} → {'通过' if flags['P1'] else '未通过'}（无先例 {fmt_t(t1n)}）",
         f"- **P2 备选有质量**：无先例子集，同分配下 agent F1@K − 重采样 ≥ +0.03：{fmt_t(t2)} → {'通过' if flags['P2'] else '未通过'}",
         f"- **P3 不伤主方**：agent F1@1 − 底座单方 ≥ −0.005：{fmt_t(t3)} → {'通过' if flags['P3'] else '未通过'}",
         "- P0 在数据流上判（evolve_sets 报告首行）。", ""]
    for alloc in allocs:
        group = [e for e in entries if e["alloc"] == alloc]
        key = "f1@1" if alloc == "1" else "f1@K"
        L += [f"## 分配：{alloc}（平均 {budgets[alloc]:.2f} 个方）", "",
              f"{'F1@1' if alloc == '1' else 'F1@K（集合中事后最好，不可部署）'}：", "",
              "| 方法 | 平均方数 | 每例调用 | " + " | ".join(TITLES[n] for n in names) + " |", "|---|---|---|" + "---|" * len(names)]
        for e in group:
            s = e["summary"]
            L.append(f"| {e['name']} | {s['overall']['n_out']:.2f} | {calls.get(e['name'], 0):.2f} | "
                     + " | ".join(f"{s[n][key]:.3f}" if n in s else "—" for n in names) + " |")
        ck = "category_f1@1" if alloc == "1" else "category_f1@K"
        L += ["", f"{'category F1@1' if alloc == '1' else 'category F1@K'}（全部 / 无先例）：" +
              "；".join(f"{e['name']} {e['summary']['overall'][ck]:.3f} / {e['summary'].get('prec_none', {}).get(ck, float('nan')):.3f}" for e in group)]
        if alloc != "1":
            cov = [(e["name"], *type_coverage(res, cases, e["lists"], e["ks"])) for e in group]
            if cov and cov[0][2]:
                L.append(f"分型覆盖率（训练集同描述有多首不同原方的 {cov[0][2]} 例）：" + "；".join(f"{n} {v:.3f}" for n, v, _ in cov))
        L.append("")
    L += ["## 排序指标（全部；单方按输出顺序，多方按出现次数合并；两者分列不混比）", "",
          "| 方法 | 分配 | " + " | ".join(f"单方 {k}" for k in RANK_KEYS) + " | " + " | ".join(f"合并 {k}" for k in RANK_KEYS) + " |",
          "|---|---|" + "---|" * (2 * len(RANK_KEYS))]
    for e in entries:
        if e["alloc"] in ("1", "agent 自主"):
            o = e["summary"]["overall"]
            L.append(f"| {e['name']} | {e['alloc']} | " + " | ".join(f"{o['single_' + k]:.3f}" for k in RANK_KEYS) + " | "
                     + " | ".join(f"{o['merged_' + k]:.3f}" for k in RANK_KEYS) + " |")
    conf = np.array([r["main"]["confidence"] for r in agent_runs[AGENT]])
    order = np.argsort(-conf, kind="stable")
    f_agent = np.array([r["f1@1"] for r in find(AGENT, "1")["rows"]])[order]
    f_base = np.array([r["f1@1"] for r in find(BASE, "1")["rows"]])[order]
    L += ["", "## 把握度曲线（按 agent 自评把握从高到低，累计 F1@1）", "", "| 方法 | 20% | 40% | 60% | 80% | 100% |", "|---|---|---|---|---|---|"]
    for name, f in ((AGENT, f_agent), (f"{BASE}（同一顺序）", f_base)):
        L.append(f"| {name} | " + " | ".join(f"{f[: max(1, int(len(f) * q / 100))].mean():.3f}" for q in (20, 40, 60, 80, 100)) + " |")
    if len(agent_runs) > 1:
        L += ["", "## 资源消融（关掉一项 − 全开；F1@1 与 agent 自主分配下的 F1@K）", "", "| 关闭 | 每例调用 | ΔF1@1 | ΔF1@K |", "|---|---|---|---|"]
        for name in agent_runs:
            if name != AGENT:
                d1 = boot(find(name, "1")["rows"], find(AGENT, "1")["rows"], "f1@1", ids, subs, "overall")
                dk = boot(find(name, "agent 自主")["rows"], find(AGENT, "agent 自主")["rows"], "f1@K", ids, subs, "overall")
                L.append(f"| {name} | {calls[name]:.2f} | {fmt_t(d1)} | {fmt_t(dk)} |")
    q = [r for r in agent_runs[AGENT] if r["results"]]
    L += ["", (f"查询：{len(q)}/{len(ids)} 例提出过查询；要求备选的病例 {sum(r['main']['need'] > 0 for r in agent_runs[AGENT])} 例；"
               f"资源 " + "、".join(f"{k}{'开' if v else '关'}" for k, v in enabled.items()) + "。"),
          f"费用（本次会话，美元）：{cost}。评测中 agent 每例都生成 K−1 个备选（同预算比较需要），所以每例调用多于部署时。",
          "程序基线（照抄前 K、程序分型组方）为零成本对照：基线，非上限，不用于判断 agent 这条路能不能走。"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    atomic_json(out / "metrics.json", {"args": vars(args), "flags": flags, "budget": B, "calls": calls, "cost_usd": cost,
                                       "entries": [{"name": e["name"], "alloc": e["alloc"], "summary": e["summary"]} for e in entries]})
    print("\n".join(L[:8]))
    print(f"报告：{out / 'report.md'}")


if __name__ == "__main__":
    main()
