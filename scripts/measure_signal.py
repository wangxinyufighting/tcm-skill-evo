"""第 2 步：先量信号再学习。只读已有训练运行的 steps 文件，不调 API。

  python scripts/measure_signal.py runs/knowledge_v7_auditfix64 runs/knowledge_v7_auditfix_n500_seed42
  python scripts/measure_signal.py runs/knowledge_v7_auditfix64 --out reports/signal.md --threshold 0.05

输出：各视角平均 F1、k 选 1 上限、上限−平均、全 0 病例占比、处方全同占比、只差一味药的优劣对占比。
上限−平均 < threshold（默认 0.05）→ 这组候选没有可学内容，先换候选的生成方式，再谈技能学习。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from tcmskill.foundation.signal import measure_run, signal_report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--threshold", type=float, default=0.05, help="上限−平均低于此值判为无可学内容")
    ap.add_argument("--min_gap", type=float, default=0.05, help="旧 steps 没存优劣对时，按此 F1 差重算")
    ap.add_argument("--out", help="Markdown 报告路径；同名 .json 保存数字")
    args = ap.parse_args()
    results = [measure_run(Path(d), args.threshold, args.min_gap) for d in args.run_dirs]
    text = signal_report(results)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
