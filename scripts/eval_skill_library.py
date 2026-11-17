"""v9 开方技能库冻结评测（指南 14.7）：库不再更新，战绩不再变化。

  python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split val
  python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split final_test
  python scripts/eval_skill_library.py --run_dir runs/sl_mock --split val --n 10 --llm mock

评测组（同一批病例）：
  full              读题分路 + 部署路，病例库和技能库都用
  no_skill          同样的提示词，不给技能，只给医案
  cases_with_cards  不做技能检索，只给相似医案及其所挂的技能卡
  resample3         no_skill 的部署提示在温度 0.7 下采样 3 次，各取主方
  copy3             不调 LLM，照抄前 3 个相似医案的原方
另报"同张数"版本：resample 与 copy 只取前 n 张，n = full 在该例输出的张数（不增加调用）。
冻结评测只排除病例自己；与训练病例描述相同的情形作为先例保留。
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
from tcmskill.decision import PrecedentIndex
from tcmskill.metrics import bootstrap_ci, default_subsets, paired_bootstrap
from tcmskill.skilllib import IMPLEMENTATION_NOTES, PROTOCOL
from tcmskill.skilllib.card import Library
from tcmskill.skilllib.reader import Reader
from tcmskill.skilllib.rollout import Rollout
from tcmskill.skilllib.scoring import RANK_KS, multi, score
from tcmskill.skilllib.stream import digest, load_kg, make_llm
from tcmskill.textindex import TextIndex
from tcmskill.utils import setup_logging, write_jsonl

GROUPS = ("full", "no_skill", "cases_with_cards", "resample3", "copy3")
MAIN = ["f1", "p", "r", "soft_f1", "category_f1"] + [f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")]
SET = ["f1@k", "category_f1@k"] + [f"merged_{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")] + ["n_out"]
EVAL_N_HYP = 2


def row_for(rxs, gold, res) -> dict:
    rxs = [r for r in rxs if r] or [[]]
    row = {k: v for k, v in score(rxs[0], gold, res).items() if k in MAIN}
    row.update(multi(rxs, gold, res))
    return row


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
    block = json.loads(Path(o["block_file"]).read_text(encoding="utf-8"))
    if {k: digest(block[k]) for k in ("stream", "val", "dev_test", "final_test")} != proto["lists"]:
        raise SystemExit("块文件与训练时不一致，拒绝评测")
    groups = [g for g in args.groups.split(",") if g]
    res = Resources(cfg)
    kg = load_kg(o)
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    lib = Library.from_json(json.loads((run_dir / "library.json").read_text(encoding="utf-8")), res.vectorizer)
    if lib.version != state["lib_version"]:
        raise SystemExit("library.json 与 state.json 不一致（训练可能中断在提交中途）；先续跑训练")
    memory = state["done"]
    index = TextIndex(res.vectorizer)
    index.add(memory, [res.text(res.cases[c]) for c in memory])
    cids = block[args.split][: args.n] if args.n else list(block[args.split])
    if set(cids) & set(memory):
        raise SystemExit("评测病例出现在病例库中")
    out_dir = run_dir / f"eval_{args.split}" if not args.n else run_dir / f"eval_{args.split}_n{args.n}"
    out_dir.mkdir(parents=True, exist_ok=True)
    agent = make_llm(cfg, out_dir, "agent")
    samplers = [make_llm(cfg, out_dir, "agent", temperature=0.7, cache_suffix=f"_s{i}") for i in (1, 2, 3)] \
        if "resample3" in groups else []
    reader, roll = Reader(res, kg, o), Rollout(res, o)
    k = int(o["k_skills_deploy"])

    def one(cid):
        case = res.cases[cid]
        retr = reader.retrieve(case, index, lib, {cid})
        out = {"cid": cid, "retrieval": {"cases": [c["cid"] for c in retr["cases"]], "skills": retr["skills"][:k]}}
        bare = {**retr, "skills": [], "attached": {}}
        if "full" in groups:
            ids = lib.linked([s for s, _ in retr["skills"][:k]], {cid}, 2 * k)
            plan = reader.plan(agent, case, retr, lib, EVAL_N_HYP)
            sol = roll.run(agent, case, retr, lib, [{"路": 1, "type": "部署"}], ids)[0]
            out["full"] = {"plan": plan, "cards": ids, "sol": sol}
        if "no_skill" in groups or "resample3" in groups:
            plan = reader.plan(agent, case, bare, lib, EVAL_N_HYP, skill_ids=[])
            sol = roll.run(agent, case, bare, lib, [{"路": 1, "type": "部署"}], [])[0]
            out["no_skill"] = {"plan": plan, "cards": [], "sol": sol}
        if "cases_with_cards" in groups:
            att = list(dict.fromkeys(s for c in retr["cases"] for s in retr["attached"].get(c["cid"], [])))[: 2 * k]
            plan = reader.plan(agent, case, retr, lib, EVAL_N_HYP, skill_ids=att)
            slot = {"路": 1, "type": "部署", "cards_title": "【相似医案所挂的技能卡】"}
            sol = roll.run(agent, case, retr, lib, [slot], att)[0]
            out["cases_with_cards"] = {"plan": plan, "cards": att, "sol": sol}
        if "resample3" in groups:
            out["resample3"] = {"sols": [roll.run(s, case, bare, lib, [{"路": 1, "type": "部署"}], [])[0] for s in samplers]}
        if "copy3" in groups:
            out["copy3"] = {"rxs": [c["herbs"] for c in retr["cases"][:3]]}
        return out

    t0 = time.time()
    outs = agent.map(one, cids, desc="eval", workers=max(1, int(cfg.llm.workers)))
    per = defaultdict(dict)
    for out in outs:
        gold = res.cases[out["cid"]].herbs
        for g in groups:
            if g == "resample3":
                rxs = [s["药物"] for s in out[g]["sols"]]
            elif g == "copy3":
                rxs = out[g]["rxs"]
            else:
                rxs = [p["药物"] for p in out[g]["sol"]["方案"]] or [out[g]["sol"]["药物"]]
            per[g][out["cid"]] = row_for(rxs, gold, res)
        if "full" in groups:
            n_full = max(1, per["full"][out["cid"]]["n_out"])
            for g, rxs in (("resample_same_n", [s["药物"] for s in out.get("resample3", {}).get("sols", [])]),
                           ("copy_same_n", out.get("copy3", {}).get("rxs", []))):
                if rxs:
                    per[g][out["cid"]] = row_for(rxs[:n_full], gold, res)
    write_jsonl(str(out_dir / "per_case.jsonl"), [{**out, "scores": {g: per[g][out["cid"]] for g in per}} for out in outs])

    subsets = default_subsets(res.cases, cids)
    pi = PrecedentIndex(res, memory)
    for c in cids:
        subsets[f"先例_{pi.lookup(res.cases[c])[0]}"] = subsets.get(f"先例_{pi.lookup(res.cases[c])[0]}", set()) | {c}

    def mean(g, key, ids=None):
        vals = [per[g][c][key] for c in (ids or cids) if c in per[g]]
        return float(np.mean(vals)) if vals else float("nan")

    names = [g for g in list(groups) + ["resample_same_n", "copy_same_n"] if per.get(g)]
    L = [f"# {PROTOCOL} 冻结评测（{run_dir.name}，{args.split}，{len(cids)} 例）", "",
         f"病例库 {len(memory)} 例；技能库 {len(lib.cards)} 张（v{lib.version}）；块 {block['block']}。", "",
         "## 全部指标（主方：F1、P、R、soft F1、category F1、p/r/ndcg@5/10；方集：F1@3、category F1@3、合并排序指标、平均张数）", "",
         "| 组 | " + " | ".join(MAIN + SET) + " |", "|---" * (len(MAIN + SET) + 1) + "|"]
    for g in names:
        L.append(f"| {g} | " + " | ".join(f"{mean(g, m):.3f}" for m in MAIN + SET) + " |")
    ci = {g: bootstrap_ci([per[g][c]["f1"] for c in cids if c in per[g]]) for g in names}
    L += ["", "F1@1 的 95% 置信区间：" + "；".join(f"{g} [{ci[g][0]:.3f}, {ci[g][1]:.3f}]" for g in names), "",
          "## 分层（F1@1 / F1@3 / 例数）", "", "| 子集 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for s in sorted(subsets):
        ids = sorted(subsets[s])
        L.append(f"| {s}（{len(ids)}） | " + " | ".join(f"{mean(g, 'f1', ids):.3f} / {mean(g, 'f1@k', ids):.3f}" for g in names) + " |")
    L += ["", "## 配对 bootstrap", ""]
    pairs = [("full", "no_skill", "f1", "有技能库 − 无技能库（F1@1）"),
             ("cases_with_cards", "no_skill", "f1", "医案加所挂技能卡 − 只看医案（F1@1）"),
             ("full", "resample3", "f1@k", "full − 重采样 3 次（F1@3）"),
             ("full", "copy3", "f1@k", "full − 照抄前 3 个医案（F1@3）"),
             ("full", "resample_same_n", "f1@k", "full − 同张数重采样（F1@K）"),
             ("full", "copy_same_n", "f1@k", "full − 同张数照抄（F1@K）")]
    for a, b, key, label in pairs:
        if per.get(a) and per.get(b):
            t = paired_bootstrap([per[a][c][key] for c in cids], [per[b][c][key] for c in cids])
            L.append(f"- {label}：{t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]，p={t['p_value']:.3f}，{t['n']} 对")
    usage = {"agent": agent.usage.summary(), **{f"sample{i + 1}": s.usage.summary() for i, s in enumerate(samplers)}}
    cost = sum(u["total"]["cost_usd"] for u in usage.values())
    L += ["", f"调用 {sum(u['total']['calls'] for u in usage.values())} 次，约 ${cost:.3f}，用时 {time.time() - t0:.0f}s。", "",
          "## 实现说明", ""] + [f"- {n}" for n in IMPLEMENTATION_NOTES if "冻结评测" in n] + [
          (f"- 评测时读题分路要求 {EVAL_N_HYP} 个假设；部署路的输入按指南第 16 节不含读题结果（与训练时的部署路一致），"
           "读题结果只记录在 per_case.jsonl 里供分析。")]
    (out_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(L)
    (out_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
