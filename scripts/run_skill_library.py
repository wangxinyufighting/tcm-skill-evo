"""v9 开方技能库训练入口：每例 读题分路 → 8 路开方 → 揭晓评分 → 复盘写卡入库；每 organize.every 例定期复习。

  python scripts/run_skill_library.py --llm mock --run_name sl_mock --set skilllib.n_stream=40      # 不花钱的全流程检查与费用估算
  python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan --set skilllib.n_stream=200
  python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan                   # 续跑到整块
  python scripts/run_skill_library.py --run_name sl_kechuan --report                                 # 只出报告

同一 --run_name 重跑即续跑（n_stream、workers、log_every、snapshot_every 可改）；其余设置与 protocol.json 不一致时拒绝。
配置：configs/default.yaml + configs/skilllib.yaml，--set skilllib.xxx=... 覆盖。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcmskill.data import Resources
from tcmskill.skilllib import IMPLEMENTATION_NOTES, PROTOCOL
from tcmskill.skilllib.card import Library
from tcmskill.skilllib.stream import (
    StreamRunner,
    load_config,
    load_kg,
    make_llm,
    read_log,
)
from tcmskill.utils import setup_logging


def build_report(run_dir: Path, usage: dict | None = None) -> str:
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    proto = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    lib = Library.from_json(json.loads((run_dir / "library.json").read_text(encoding="utf-8"))) \
        if (run_dir / "library.json").exists() else Library()
    o = proto["opts"]
    L = [f"# {PROTOCOL} 训练报告（{run_dir.name}）", "",
         (f"块：{proto['block']}；已处理 {state['cursor']} 例；每例 {o['n_paths']} 路；部署路最多 {o['k_output']} 张方；"
          f"图谱 {'开' if o['kg']['enabled'] else '关'}；复盘看各路 {'是' if o['review']['see_rollouts'] else '否'}；"
          f"药物功效 {'用' if o['review']['use_herb_info'] else '不用'}；定期复习 {'开' if o['organize']['enabled'] else '关'}。"), ""]
    log = read_log(run_dir)
    if log:
        types = [t for t in ("自主", "医案", "技能", "假设", "部署") if any(t in r["mean_f1_by_type"] for r in log)]

        def f(x):
            return "—" if x is None else f"{x:.3f}"

        L += ["## 数据流曲线（每行是最近一个窗口的均值）", "",
              "| 已处理 | " + " | ".join(f"{t}路 F1" for t in types) + " | 技能−自主 | 部署−自主 | 部署 F1@3 | 部署张数 | 8 方最高 | 卡数 |",
              "|---" * (len(types) + 7) + "|"]
        for r in log:
            L.append(f"| {r['n']} | " + " | ".join(f(r["mean_f1_by_type"].get(t)) for t in types) +
                     f" | {f(r['skill_minus_self'])} | {f(r['deploy_minus_self'])} | {f(r['deploy_f1@3'])} | "
                     f"{f(r['deploy_n_out'])} | {f(r['best_of_n'])} | {r['cards']} |")
        L.append("")
    st = lib.stats()
    ops = state.get("ops", {})
    L += ["## 技能库", "",
          (f"共 {st['cards']} 张：正常 {st['正常']}、存疑 {st['存疑']}、已并入总纲 {st['已并入总纲']}（其中总纲卡 {st['总纲']}）；"
           f"needs_fix {st['needs_fix']}；用过的 {st['used']}；链接 {st['links']} 对；平均来源病例 {st['sources_mean']:.2f} 个。"),
          "入库操作：" + "、".join(f"{k} {v}" for k, v in sorted(ops.items())) + "。"]
    if state.get("organize"):
        L.append("定期复习：" + "；".join(f"第 {e['step']} 例 改写 {e['改写']}、存疑 {e['存疑']}、保持 {e['保持']}、总纲 {e['总纲']}"
                                     for e in state["organize"]) + "。")
    used = [c for c in lib.cards.values() if c.record]
    if used:
        md = [c.mean_delta() for c in used if c.mean_delta() is not None]
        L.append(f"用过的卡平均使用 {np.mean([c.uses() for c in used]):.1f} 次；比自主路平均差值的均值 "
                 f"{np.mean(md) if md else float('nan'):+.3f}；好于自主路的卡 {sum(d > 0 for d in md)} 张，不如的 {sum(d <= 0 for d in md)} 张。")
    if usage:
        L += ["", "## 调用量（本次会话）", ""]
        for k, u in usage.items():
            t = u["total"]
            L.append(f"- {k}：{t['calls']} 次（缓存命中 {t['cached']}），约 ${t['cost_usd']:.3f}")
    L += ["", "## 实现说明（指南未规定、由实现自行决定之处）", ""] + [f"- {n}" for n in IMPLEMENTATION_NOTES]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--skilllib_config", default="configs/skilllib.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--llm", choices=["mock", "deepseek", "openai_compatible"])
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--max_cases", type=int, help="本次最多处理多少例（调试用）")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config, args.set, args.skilllib_config)
    if args.llm:
        cfg.llm.provider = args.llm
    run_dir = Path(cfg.paths.runs_dir) / args.run_name
    if args.report:
        text = build_report(run_dir)
        (run_dir / "report.md").write_text(text, encoding="utf-8")
        print(text)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    res = Resources(cfg)
    kg = load_kg(cfg.skilllib)
    agent, review = make_llm(cfg, run_dir, "agent"), make_llm(cfg, run_dir, "review")
    runner = StreamRunner(cfg, res, run_dir, agent, review, kg)
    t0, start = time.time(), runner.state["cursor"]
    try:
        runner.run(args.max_cases)
    finally:
        usage = {"agent": agent.usage.summary(), "review": review.usage.summary()}
        (run_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
        with open(run_dir / "usage_sessions.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "from": start, "to": runner.state["cursor"],
                                "seconds": round(time.time() - t0, 1), **usage}, ensure_ascii=False) + "\n")
    text = build_report(run_dir, usage)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    print(agent.usage.pretty())
    print(review.usage.pretty())
    n_done = runner.state["cursor"] - start
    if cfg.llm.provider == "mock" and n_done:
        per = (usage["agent"]["total"]["cost_usd"] + usage["review"]["total"]["cost_usd"]) / n_done
        print(f"\n费用估算（mock，按真实提示词长度、典型输出长度）：每例约 ${per:.4f}；整块 {len(runner.block['stream'])} 例约 "
              f"${per * len(runner.block['stream']):.2f}（不含复盘的思考 token 与定期复习的增长，真实费用会更高）。")
    print(f"\n已处理 {runner.state['cursor']}/{len(runner.order)} 例；报告：{run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
