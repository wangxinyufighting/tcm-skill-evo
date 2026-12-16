"""Show paired differences for both depths on the pre-specified PTM validation endpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json

COMPARISONS = (
    ("LR", "原文逻辑回归"), ("previous", "上一轮技能"), ("uniform", "三种读法等权"),
    ("masked", "屏蔽提案反馈"), ("always", "强制每例执行"), ("sham", "随机触发"),
    ("first", "只留首版"), ("fixed_pair", "固定药对支持"), ("probe_best", "训练内选固定程序"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path", type=Path, default=Path("docs/case_skills/scoped"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    result = read_json(a.path / "scores.json")["hba"]["valid"]["deltas"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True)
    fig.subplots_adjust(left=.18, right=.976, top=.77, bottom=.14, wspace=.11)
    fig.text(.035, .92, "原文技能超过监督回归，后续改写的收益集中在前二十",
             fontsize=16, color="#142D42", weight="bold")
    fig.text(.035, .855, "PTM 五组验证  /  终版减去各对照，单位为百分点  /  横线为按主治分组的 95% 配对区间",
             color="#435766", fontsize=10)
    for ax, metric, limits in zip(axes, ("p5", "p20"), ((-.2, .95), (-.1, .6)), strict=True):
        ax.set_title("前五精确率" if metric == "p5" else "前二十精确率", loc="left",
                     fontsize=12, weight="bold", color="#142D42")
        ax.set_xlim(*limits)
        ax.set_ylim(len(COMPARISONS)-.5, -.5)
        ax.set_yticks(range(len(COMPARISONS)), [k for _, k in COMPARISONS])
        ax.tick_params(length=0, pad=8, colors="#364F60")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E0E7EA", linewidth=.7)
        ax.axvline(0, color="#40566B", lw=1)
        ax.axhspan(5.5, 6.5, color="#ECF5FA", zorder=-1)
        for y, (key, _) in enumerate(COMPARISONS):
            cell = result[key][metric]
            mean = cell["delta"]*100
            lo, hi = [v*100 for v in cell["ci95"]]
            color = "#007965" if lo > 0 else "#B74B29" if hi < 0 else "#516880"
            ax.plot([lo, hi], [y, y], lw=2, color=color, solid_capstyle="round")
            ax.scatter(mean, y, s=35, color=color, zorder=3)
            ax.annotate(f"{mean:+.3f}" if abs(mean) > .0005 else "0.000", (hi, y),
                        xytext=(6, 0), textcoords="offset points", va="center", size=9, color=color)
    fig.text(.035, .025, "同一条主治在不同划分中的预测一起重采样。区间未校正多重比较。", color="#556978", fontsize=9)
    fig.savefig(a.path / "differences.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
