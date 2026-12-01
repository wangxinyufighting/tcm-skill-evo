"""v9 开方技能库冻结评测（第 3 版 15.7）：库不再更新，战绩不再变化。

  python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split val
  python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split final_test
  python scripts/eval_skill_library.py --run_dir runs/sl_mock --split val --n 10 --llm mock

评测组（同一批病例）：
  full        读题排序，取排序前「输出张数」条思路各开一张方（温度 0）            每例 2–4 次调用
  seeds_only  与 full 完全相同的流程，但技能库里只有种子卡（病例库相同）           每例 2–4 次
  no_skill    只按 S0 开一张方                                                    每例 1 次
  resample3   S0 在 resample_temperature 下采样 3 次                              每例 3 次
  copy3       不调 LLM，照抄前 3 个相似医案的原方                                  0 次
评测时不强制加入种子卡，输出完全由排序决定。只排除病例自身；同文先例照常给出。
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcmskill.config import apply_override, to_cfg
from tcmskill.data import Resources
from tcmskill.metrics import bootstrap_ci, default_subsets, paired_bootstrap
from tcmskill.skilllib import IMPLEMENTATION_NOTES, PROTOCOL
from tcmskill.skilllib.blocks import resolve_block
from tcmskill.skilllib.card import Library
from tcmskill.skilllib.reader import PrecedentMap, Reader
from tcmskill.skilllib.rollout import Rollout
from tcmskill.skilllib.scoring import RANK_KS, merged_ranking, rank_metrics, score
from tcmskill.skilllib.stream import digest, load_kg, make_llm
from tcmskill.textindex import TextIndex
from tcmskill.utils import setup_logging, write_jsonl

GROUPS = ("full", "seeds_only", "no_skill", "resample3", "copy3")
MAIN = ["p", "r", "soft_f1"] + [f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")]
SUBMIT = ["f1@1", "f1@out", "f1@3", "category_f1@1", "category_f1@out", "category_f1@3"] + \
         [f"merged_{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")] + ["n_out"]


def row_for(rxs, gold, res) -> dict:
    """rxs 按交卷顺序排列。F1@1 = 第一张；F1@out = 全部交卷方的最高分；F1@3 = 前 3 张的最高分。"""
    rxs = [list(r) for r in rxs] or [[]]
    sc = [score(r, gold, res) for r in rxs]
    row = {k: sc[0][k] for k in MAIN}
    for name, top in (("1", sc[:1]), ("out", sc), ("3", sc[:3])):
        row[f"f1@{name}"] = max(s["f1"] for s in top)
        row[f"category_f1@{name}"] = max(s["category_f1"] for s in top)
    row.update({f"merged_{k}": v for k, v in rank_metrics(merged_ranking([r for r in rxs if r]), gold).items()})
    row["n_out"] = sum(bool(r) for r in rxs) or 1
    return row


def precedent_kind(case, res, pm: PrecedentMap) -> str:
    prec = pm.get(case)
    if not prec:
        return "无先例"
    sets = {frozenset(res.cases[c].herbs) for c in prec}
    return "唯一先例" if len(sets) == 1 else "先例歧义"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split", required=True, choices=["val", "dev_test", "final_test"])
    ap.add_argument("--n", type=int, help="只评前 n 例")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--set", action="append", default=[], help="只允许改 llm.*（并发、缓存位置等）")
    args = ap.parse_args()
    setup_logging()
    run_dir = Path(args.run_dir)
    raw_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    for o in args.set:
        if not o.startswith("llm."):
            raise SystemExit("冻结评测只允许覆盖 llm.*；方法设置来自训练 run 的 config.json")
        apply_override(raw_cfg, o)
    cfg = to_cfg(raw_cfg)
    if args.llm:
        cfg.llm.provider = args.llm
    o = raw_cfg["skilllib"]
    proto = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    if proto["protocol"] != PROTOCOL:
        raise SystemExit(f"{run_dir} 的协议是 {proto['protocol']}，本脚本评测 {PROTOCOL}")
    res = Resources(cfg)
    block = resolve_block(o["block_file"], res)
    if {k: digest(block[k]) for k in ("stream", "val", "dev_test", "final_test")} != proto["lists"]:
        raise SystemExit("块文件与训练时不一致，拒绝评测")
    groups = [g for g in args.groups.split(",") if g]
    kg = load_kg(o)
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    lib = Library.from_json(json.loads((run_dir / "library.json").read_text(encoding="utf-8")), res.vectorizer)
    if lib.version != state["lib_version"]:
        raise SystemExit("library.json 与 state.json 不一致（训练可能中断在提交中途）；先续跑训练")
    seeds_lib = Library(res.vectorizer)
    memory = state["done"]
    index = TextIndex(res.vectorizer)
    index.add(memory, [res.text(res.cases[c]) for c in memory])
    pm = PrecedentMap(res, memory)
    cids = block[args.split][: args.n] if args.n else list(block[args.split])
    if set(cids) & set(memory):
        raise SystemExit("评测病例出现在病例库中")
    out_dir = run_dir / (f"eval_{args.split}" if not args.n else f"eval_{args.split}_n{args.n}")
    out_dir.mkdir(parents=True, exist_ok=True)
    agent = make_llm(cfg, out_dir, "agent")
    t_re = float(o["resample_temperature"])
    samplers = [make_llm(cfg, out_dir, "agent", temperature=t_re, cache_suffix=f"_e{i}") for i in (1, 2, 3)] \
        if "resample3" in groups else []
    reader, roll = Reader(res, kg, o), Rollout(res, o)

    def submit(case, library, use_skills):
        retr = reader.retrieve(case, index, library, pm, use_skills=use_skills)
        plan = reader.plan(agent, case, retr, library)
        ideas = plan["排序"][: plan["输出张数"]]
        drafts = {d["编号"]: d for d in plan["临时思路"]}
        slots = [{"位置": i + 1, "id": iid, "sample": 0, "resample": False,
                  "kind": "临时" if iid.startswith("D") else ("种子" if library.cards[iid].is_seed else "技能")}
                 for i, iid in enumerate(ideas)]
        sols = roll.run(agent, None, case, retr, library, slots, drafts)
        return {"plan": plan, "candidates": retr["candidates"], "sols": sols}, retr

    def one(cid):
        case = res.cases[cid]
        out = {"cid": cid}
        retr = None
        if "full" in groups:
            out["full"], retr = submit(case, lib, True)
        if "seeds_only" in groups:
            out["seeds_only"], retr = submit(case, seeds_lib, False)
        if retr is None:
            retr = reader.retrieve(case, index, seeds_lib, pm, use_skills=False)
        s0 = {"位置": 1, "id": "S0", "sample": 0, "resample": False, "kind": "种子"}
        if "no_skill" in groups:
            out["no_skill"] = {"sols": roll.run(agent, None, case, retr, seeds_lib, [s0], {})}
        if "resample3" in groups:
            out["resample3"] = {"sols": [roll.run(s, None, case, retr, seeds_lib, [s0], {})[0] for s in samplers]}
        if "copy3" in groups:
            out["copy3"] = {"rxs": [c["herbs"] for c in retr["cases"][:3]]}
        out["retrieval"] = {"cases": [c["cid"] for c in retr["cases"]], "precedents": [p["cid"] for p in retr["precedents"]]}
        return out

    t0 = time.time()
    outs = agent.map(one, cids, desc="eval", workers=max(1, int(cfg.llm.workers)))
    per = defaultdict(dict)
    for out in outs:
        gold = res.cases[out["cid"]].herbs
        for g in groups:
            rxs = out[g]["rxs"] if g == "copy3" else [s["药物"] for s in out[g]["sols"]]
            per[g][out["cid"]] = row_for(rxs, gold, res)
        if "full" in groups:
            n = per["full"][out["cid"]]["n_out"]
            for g, src in (("resample_same_n", "resample3"), ("copy_same_n", "copy3")):
                if src in groups:
                    rxs = out[src]["rxs"] if src == "copy3" else [s["药物"] for s in out[src]["sols"]]
                    per[g][out["cid"]] = row_for(rxs[:n], gold, res)
    write_jsonl(str(out_dir / "per_case.jsonl"), [{**out, "scores": {g: per[g][out["cid"]] for g in per}} for out in outs])

    subsets = default_subsets(res.cases, cids)
    for c in cids:
        subsets.setdefault(precedent_kind(res.cases[c], res, pm), set()).add(c)

    def mean(g, key, ids=None):
        vals = [per[g][c][key] for c in (ids or cids) if c in per[g]]
        return float(np.mean(vals)) if vals else float("nan")

    names = [g for g in list(groups) + ["resample_same_n", "copy_same_n"] if per.get(g)]
    cols = SUBMIT + MAIN
    L = [f"# {PROTOCOL} 冻结评测（{run_dir.name}，{args.split}，{len(cids)} 例）", "",
         f"病例库 {len(memory)} 例；学到的技能卡 {len(lib.learned())} 张（库 v{lib.version}）；块 {block['block']}。", "",
         "## 全部指标（F1@1 = 第一张；F1@out = 全部交卷方最高；F1@3 = 前 3 张最高；主方 P/R/soft F1/p,r,ndcg@5,10 取第一张）", "",
         "| 组 | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for g in names:
        L.append(f"| {g} | " + " | ".join(f"{mean(g, m):.3f}" for m in cols) + " |")
    ci = {g: bootstrap_ci([per[g][c]["f1@1"] for c in cids if c in per[g]]) for g in names}
    L += ["", "F1@1 的 95% 置信区间：" + "；".join(f"{g} [{ci[g][0]:.3f}, {ci[g][1]:.3f}]" for g in names), "",
          "## 分层（F1@1 / F1@out / 例数）", "", "| 子集 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for s in sorted(subsets):
        ids = sorted(subsets[s])
        L.append(f"| {s}（{len(ids)}） | " + " | ".join(f"{mean(g, 'f1@1', ids):.3f} / {mean(g, 'f1@out', ids):.3f}" for g in names) + " |")
    L += ["", "## 配对 bootstrap", ""]
    pairs = [("full", "f1@1", "no_skill", "f1@1", "full 的 F1@1 − no_skill"),
             ("full", "ndcg@5", "no_skill", "ndcg@5", "full 的 ndcg@5 − no_skill"),
             ("full", "ndcg@10", "no_skill", "ndcg@10", "full 的 ndcg@10 − no_skill"),
             ("full", "merged_ndcg@5", "no_skill", "ndcg@5", "full 合并 ndcg@5 − no_skill"),
             ("full", "merged_ndcg@10", "no_skill", "ndcg@10", "full 合并 ndcg@10 − no_skill"),
             ("full", "f1@1", "seeds_only", "f1@1", "full − seeds_only（F1@1）"),
             ("full", "f1@out", "seeds_only", "f1@out", "full − seeds_only（F1@out）"),
             ("full", "f1@out", "resample_same_n", "f1@out", "同张数：full − 重采样前 n 张（最高 F1@out）"),
             ("full", "merged_ndcg@10", "resample_same_n", "merged_ndcg@10", "同张数：full − 重采样前 n 张（合并 ndcg@10）"),
             ("full", "f1@out", "copy_same_n", "f1@out", "同张数：full − 照抄前 n 个医案（最高 F1@out）"),
             ("full", "merged_ndcg@10", "copy_same_n", "merged_ndcg@10", "同张数：full − 照抄前 n 个医案（合并 ndcg@10）")]
    for a, ka, b, kb, label in pairs:
        if per.get(a) and per.get(b):
            t = paired_bootstrap([per[a][c][ka] for c in cids], [per[b][c][kb] for c in cids])
            L.append(f"- {label}：{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]，p={t['p_value']:.3f}，{t['n']} 对")
    if "full" in groups:
        dropped = np.mean([len(o["full"]["plan"]["剔除"]) for o in outs])
        drafts = np.mean([len(o["full"]["plan"]["临时思路"]) for o in outs])
        first = defaultdict(int)
        for o in outs:
            iid = o["full"]["plan"]["排序"][0]
            first["临时思路" if iid.startswith("D") else (iid if lib.cards[iid].is_seed else "学到的卡")] += 1
        L += ["", f"full 的排序：每例平均临时思路 {drafts:.2f} 条、剔除 {dropped:.2f} 项；排第一的思路："
              + "、".join(f"{k} {v}" for k, v in sorted(first.items())) + "。"]
    usage = {"agent": agent.usage.summary(), **{f"sample{i + 1}": s.usage.summary() for i, s in enumerate(samplers)}}
    cost = sum(u["total"]["cost_usd"] for u in usage.values())
    L += ["", f"调用 {sum(u['total']['calls'] for u in usage.values())} 次，约 ${cost:.3f}，用时 {time.time() - t0:.0f}s。", "",
          "## 实现说明", ""] + [f"- {n}" for n in IMPLEMENTATION_NOTES if "冻结评测" in n] + [
          "- full 与 seeds_only 只执行交卷的思路，因此这两组的 F1@3 = 前 min(3, 输出张数) 张的最高分，与 F1@out 相同。"]
    (out_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(L)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
