"""set-evolution-v8（第 2 版）训练入口（M2）：agent 在数据流上先预测后揭晓，账本 + 单例心得 + 流内技能整理。

  python scripts/evolve_sets.py --run runs/sets_v8_s2000 --llm mock --n_stream 64 --batch 16      # 端到端检查 + 费用估算
  python scripts/evolve_sets.py --run runs/sets_v8_s2000 --n_stream 2000 --set llm.workers=8
  python scripts/evolve_sets.py --run runs/sets_v8_s2000 --opt stop_loss=false                       # 消融：止损关
  python scripts/evolve_sets.py --run runs/sets_v8_kg --opt kg_dir=data/external/tcm_kg --opt res_formula_kg=true
  python scripts/evolve_sets.py --run runs/sets_v8_s2000 --report                                    # 只出报告

同一 --run 重跑即续跑；设置与 protocol.json 不一致时拒绝。可调项见 tcmskill/sets/stream.py 的 DEFAULTS，用 --opt key=value 覆盖。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcmskill.config import load_config
from tcmskill.data import Resources
from tcmskill.metrics import paired_bootstrap
from tcmskill.sets import PROTOCOL
from tcmskill.sets.stream import DEFAULTS, StreamRunner
from tcmskill.utils import setup_logging


def parse_opt(kv):
    k, v = kv.split("=", 1)
    if k not in DEFAULTS:
        raise SystemExit(f"未知选项 {k}；可选：{', '.join(DEFAULTS)}")
    d = DEFAULTS[k]
    if isinstance(d, bool):
        return k, v.lower() in ("1", "true", "yes", "on")
    return k, type(d)(v)


def report(runner) -> str:
    r, c, o = runner.records, runner.curve, runner.o
    sub = [x for x in r if x["noskill_f1"] is not None]
    L = [f"# {PROTOCOL}（第 2 版）数据流报告（{Path(runner.dir).name}）", ""]
    if len(sub) > 1:
        t = paired_bootstrap([x["f1_main"] for x in sub], [x["noskill_f1"] for x in sub])
        ok = t["ci95"][0] > 0
        L.append(f"**P0 学到了东西**（判定线：有技能库 − 无技能库的配对 ΔF1@1 置信区间在 0 以上）：{t['diff']:+.3f} "
                 f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]，{len(sub)} 对 → {'通过' if ok else '未通过'}")
    else:
        L.append("**P0**：抽样配对不足（技能文档生成后才开始抽样），暂无判定。")
    L += ["", (f"设置：止损 {'开' if o['stop_loss'] else '关'}（配对 ≥ {o['min_pairs']} 且 ΔF1 CI 上界 < 0 退回上一版）；"
               f"K ≤ {o['k_max']}；练习时排除同描述病例 {'是' if o['exclude_same_text'] else '否'}；单例心得 {'开' if o['reflect'] else '关'}；"
               "资源 " + "、".join(f"{k}{'开' if v else '关'}" for k, v in runner.enabled.items()) + "。"), ""]
    if not r:
        return "\n".join(L + ["（尚无已揭晓病例）"])
    L += [(f"已揭晓 {len(r)} 例；平均输出 {np.mean([x['k'] for x in r]):.2f} 个方；每例平均 {np.mean([x['calls'] for x in r]):.2f} 次开方调用"
           f"（另有单例心得 1 次、账本配对与曲线抽样的额外调用）；费用 ${runner.cost():.3f}。"), "",
          "## 两条曲线（累计）", "",
          "| 已揭晓 | F1@1 | F1@K（不可部署） | 平均方数 | 照抄 C1 | 抽样例数 | 抽样：病例库 + 技能 | 抽样：只有病例库 | 活跃文档 |",
          "|---|---|---|---|---|---|---|---|---|"]
    step = max(1, len(c) // 20)

    def f(x):
        return "—" if x is None else f"{x:.3f}"

    for p in c[::step] + ([c[-1]] if (len(c) - 1) % step else []):
        L.append(f"| {p['n']} | {p['f1_at_1']:.3f} | {p['f1_at_k']:.3f} | {p['mean_k']:.2f} | {p['copy_c1']:.3f} | {p['curve_n']} | "
                 f"{f(p['curve_skill'])} | {f(p['curve_memory_only'])} | {p['docs_active']} |")
    L += ["", "“只有病例库”与“病例库 + 技能”在同一批抽样病例（抽样率 curve_p，且只在已有技能文档的病例上）比较。", "",
          "## 账本（技能文档）", ""]
    for doc in sorted(runner.lib.index):
        e = runner.lib.index[doc]
        L.append(f"- **{doc}**（当前 v{e['version']}" + (f"，已并入 {e['alias']}" if e.get("alias") else "") + "）：")
        L += [f"  - {line}" for line in runner.ledger.lines(doc)]
    L += ["", "## 账本（知识资源）", ""]
    for res_name, on in runner.enabled.items():
        if on:
            L += [f"- {res_name}：{line}" for line in runner.ledger.lines(f"res:{res_name}")] or [f"- {res_name}：尚无记录"]
    q = Counter(t for x in r for t in x["query_types"])
    L += ["", f"查询：{sum(bool(x['query_types']) for x in r)} 例提出过查询；" + ("、".join(f"{k} {v} 次" for k, v in q.most_common()) or "无")]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--n_stream", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--opt", action="append", default=[], help="key=value，覆盖 DEFAULTS")
    ap.add_argument("--max_batches", type=int)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config, overrides=args.set)
    cfg.data.input_mode = "raw_description"
    if args.llm:
        cfg.llm.provider = args.llm
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    opts = dict(parse_opt(kv) for kv in args.opt)
    for k in ("n_stream", "batch"):
        if getattr(args, k):
            opts[k] = getattr(args, k)
    runner = StreamRunner(cfg, Resources(cfg), args.run, opts)
    if not args.report:
        runner.run(args.max_batches)
    text = report(runner)
    Path(args.run, "report.md").write_text(text, encoding="utf-8")
    Path(args.run, "curve.json").write_text(json.dumps(runner.curve, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text[:1500])


if __name__ == "__main__":
    main()
