"""v9 开方技能库训练入口（第 3 版）：每例 读题排序 → 按思路开 8 个方案 → 揭晓评分 → 复盘写卡入库；每 organize.every 例定期复习。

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
from tcmskill.skilllib.card import R_F1, Library
from tcmskill.skilllib.scoring import RANK_KS
from tcmskill.skilllib.stream import (
    Samplers,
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
         (f"块：{proto['block']}；已处理 {state['cursor']} 例；每例 {o['n_paths']} 个方案；交卷最多 {o['k_output']} 张；"
          f"临时思路 {'允许' if o['allow_drafts'] else '不允许'}；重复采样温度 {o['resample_temperature']}；"
          f"图谱 {'开' if o['kg']['enabled'] else '关'}；复盘看方案 {'是' if o['review']['see_rollouts'] else '否'}；"
          f"药物功效 {'用' if o['review']['use_herb_info'] else '不用'}；定期复习 {'开' if o['organize']['enabled'] else '关'}。"), ""]
    log = read_log(run_dir)

    def f(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"

    rank_keys = [f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")]
    merged_keys = [f"merged_{k}" for k in rank_keys]
    if log:
        kinds = ("S0", "技能", "临时")
        L += ["## 数据流曲线（每行是最近一个窗口的均值；各思路只算首次执行）", "",
              "| 已处理 | " + " | ".join(f"{k} F1" for k in kinds) +
              " | F1@1 | F1@1−S0 | F1@out | F1@3 | 8 方最高 | 交卷张数 | 适用技能数 | 临时思路数 | 重复采样数 | spread | 剔除 | 卡数 |",
              "|---" * (len(kinds) + 13) + "|"]
        for r in log:
            L.append(f"| {r['n']} | " + " | ".join(f(r["mean_f1"].get(k)) for k in kinds) +
                     f" | {f(r['f1@1'])} | {f(r['f1@1_minus_s0'])} | {f(r['f1@out'])} | {f(r['f1@3'])} | {f(r['best_of_n'])} | "
                     f"{f(r['n_out'], 2)} | {f(r['n_applicable'], 2)} | {f(r['n_drafts'], 2)} | {f(r['n_resample'], 2)} | "
                     f"{f(r['spread'])} | {f(r['n_dropped'], 2)} | {r['cards']} |")
        L.append("")

    # 从 cases/*.json 汇总逐窗口与整体的 p@N / r@N / ndcg@N（N=5, 10）及多维指标（兼容已有旧运行目录直接 --report）
    case_rows = []
    for cid in state.get("done", []):
        cf = run_dir / "cases" / f"{cid}.json"
        if cf.exists():
            case_rows.append(json.loads(cf.read_text(encoding="utf-8")))
    if case_rows:
        win = max(1, int(log[0]["window"]) if log and log[0].get("window") else int(o.get("log_every", 50)))
        L += ["## 排序与多维指标曲线（p@N / r@N / nDCG@N，N=5, 10；主方 @1 vs 交卷多方合并 merged）", "",
              "| 窗口 | F1@1 | Soft-F1 | Cat-F1@1 | p@5 | r@5 | ndcg@5 | p@10 | r@10 | ndcg@10 | "
              "合并p@5 | 合并r@5 | 合并ndcg@5 | 合并p@10 | 合并r@10 | 合并ndcg@10 |",
              "|---" * 16 + "|"]
        buckets_w = [case_rows[i : i + win] for i in range(0, len(case_rows), win)]
        for idx, chunk in enumerate(buckets_w, 1):
            step_n = (idx - 1) * win + len(chunk)
            subs = [c.get("submit", {}) for c in chunk]
            L.append(
                f"| {step_n} | {f(np.mean([s.get('f1@1', 0.0) for s in subs]))} | "
                f"{f(np.mean([s.get('soft_f1', 0.0) for s in subs]))} | "
                f"{f(np.mean([s.get('category_f1@1', 0.0) for s in subs]))} | "
                + " | ".join(f(np.mean([s.get(k, 0.0) for s in subs])) for k in rank_keys + merged_keys)
                + " |"
            )
        all_subs = [c.get("submit", {}) for c in case_rows]
        s0_scores = [
            next((s.get("score", {}) for s in c.get("solutions", []) if s.get("id") == "S0" and s.get("sample") == 0), {})
            for c in case_rows
        ]
        L += ["", "## 整体累计指标对比（主方 @1 vs 交卷合并 merged vs 无技能基线 S0）", "",
              "| 方案口径 | F1 | Soft-F1 | Cat-F1 | p@5 | r@5 | ndcg@5 | p@10 | r@10 | ndcg@10 |",
              "|---|---|---|---|---|---|---|---|---|---|",
              f"| 主方单方（@1） | {f(np.mean([s.get('f1@1', 0.0) for s in all_subs]))} | "
              f"{f(np.mean([s.get('soft_f1', 0.0) for s in all_subs]))} | "
              f"{f(np.mean([s.get('category_f1@1', 0.0) for s in all_subs]))} | "
              + " | ".join(f(np.mean([s.get(k, 0.0) for s in all_subs])) for k in rank_keys) + " |",
              f"| 交卷多方合并（@out / merged） | {f(np.mean([s.get('f1@out', 0.0) for s in all_subs]))} | — | "
              f"{f(np.mean([s.get('category_f1@out', 0.0) for s in all_subs]))} | "
              + " | ".join(f(np.mean([s.get(k, 0.0) for s in all_subs])) for k in merged_keys) + " |",
              f"| 无技能基线（S0） | {f(np.mean([s.get('f1', 0.0) for s in s0_scores]))} | "
              f"{f(np.mean([s.get('soft_f1', 0.0) for s in s0_scores]))} | "
              f"{f(np.mean([s.get('category_f1', 0.0) for s in s0_scores]))} | "
              + " | ".join(f(np.mean([s.get(k, 0.0) for s in s0_scores])) for k in rank_keys) + " |",
              ""]
    st = lib.stats()
    ops = state.get("ops", {})
    L += ["## 技能库（不含种子卡）", "",
          (f"共 {st['cards']} 张：正常 {st['正常']}、存疑 {st['存疑']}、已并入总纲 {st['已并入总纲']}（另有总纲卡 {st['总纲']}）；"
           f"needs_fix {st['needs_fix']}；用过的 {st['used']}；链接 {st['links']} 对；平均来源病例 {st['sources_mean']:.2f} 个。"),
          "入库操作：" + "、".join(f"{k} {v}" for k, v in sorted(ops.items())) + "。"]
    if state.get("organize"):
        L.append("定期复习：" + "；".join(f"第 {e['step']} 例 改写 {e['改写']}、存疑 {e['存疑']}、保持 {e['保持']}、"
                                     f"总纲 {e['总纲']}、不归纳 {e.get('不归纳', 0)}" for e in state["organize"]) + "。")
    seeds = [c for c in lib.cards.values() if c.is_seed and c.record]
    if seeds:
        L.append("种子卡：" + "；".join(f"{c.id}「{c.title}」用过 {c.uses()} 次，平均 F1 {np.mean([r[R_F1] for r in c.record]):.3f}"
                                    for c in seeds) + "。")
    used = [c for c in lib.cards.values() if not c.is_seed and c.record]
    if used:
        md = [c.mean_delta() for c in used if c.mean_delta() is not None]
        L.append(f"用过的学到的卡平均使用 {np.mean([c.uses() for c in used]):.1f} 次；比 S0 平均差值的均值 "
                 f"{np.mean(md) if md else float('nan'):+.3f}；好于 S0 的卡 {sum(d > 0 for d in md)} 张，不如的 {sum(d <= 0 for d in md)} 张。")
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
    samplers = Samplers(cfg, run_dir, float(cfg.skilllib.resample_temperature))
    runner = StreamRunner(cfg, res, run_dir, agent, review, kg, samplers)
    t0, start = time.time(), runner.state["cursor"]
    try:
        runner.run(args.max_cases)
    finally:
        usage = {"agent": agent.usage.summary(), **samplers.usage(), "review": review.usage.summary()}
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
        per = sum(u["total"]["cost_usd"] for u in usage.values()) / n_done
        print(f"\n费用估算（mock，按真实提示词长度、典型输出长度）：每例约 ${per:.4f}；整块 {len(runner.block['stream'])} 例约 "
              f"${per * len(runner.block['stream']):.2f}（不含复盘的思考 token 与定期复习的增长，真实费用会更高）。")
    print(f"\n已处理 {runner.state['cursor']}/{len(runner.order)} 例；报告：{run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
