"""Summarize changes to program, feedback and data using recorded paired differences."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json

INK, TEAL, BLUE, GREY = "#173048", "#00786F", "#56789D", "#4E647A"


def draw(ax, title, values, ticks, limits):
    ax.set_title(title, loc="left", fontsize=11.4, color=INK, weight="bold", pad=14)
    ax.set(xticks=ticks, xlim=limits, ylim=(len(values)-.43, -.52))
    ax.set_yticks(range(len(values)), list(values))
    ax.tick_params(length=0, colors=GREY, pad=6)
    ax.spines[:].set_visible(False)
    ax.axvline(0, color=GREY, linewidth=.85, linestyle="--")
    width = limits[1]-limits[0]
    for i, y in enumerate(values.values()):
        m = y["delta"]*100
        lo, hi = [v*100 for v in y["ci95"]]
        c = TEAL if lo > 0 else BLUE
        ax.plot([lo, hi], [i, i], lw=2.1, color=c)
        ax.scatter(m, i, s=52, color=c, zorder=4, edgecolor="white", linewidth=.65)
        label = f"{m:+.3f}" if abs(m) >= .0005 else "0.000"
        ax.text(limits[1]-.005*width, i, label, ha="right", va="center", color=INK)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/case_skills"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    p1 = read_json(a.root / "feedback/scores.json")["hba"]["effects"]
    p2 = read_json(a.root / "portability/scores.json")["effects"]
    feedback = {"均隐藏 → 仅样例": "examples_alone", "均隐藏 → 仅汇总": "table_alone",
                "仅样例 → 完整": "with_table", "仅汇总 → 完整": "with_examples", "均隐藏 → 完整": "both"}
    transfer = {"扩充历史病例": "original_agent", "旧阅读程序": "reader", "隐藏反馈": "pooled_hidden",
                "首次准入版本": "pooled_first", "固定择优": "pooled_grid"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.55))
    fig.subplots_adjust(top=.708, bottom=.242, wspace=.51, left=.145, right=.956)
    fig.text(.034, .907, "病例经验如何影响前五命中", weight="bold", fontsize=16, color=INK)
    fig.text(.034, .835, "逐行 P@5 的配对变化，单位为百分点。两组实验的横轴尺度不同，蓝色表示区间覆盖零。", color=GREY)
    draw(left, "五个 PTM 划分  /  改变提案时可见的信息",
         {label: p1[k]["p5"] for label, k in feedback.items()}, [0, .2, .4, .6], (-.08, .88))
    draw(right, "词表外留出  /  迁移终版相对不同对照",
         {label: p2[k]["p5"] for label, k in transfer.items()}, [0, 1, 2, 3, 4, 5], (-.45, 6.3))
    fig.text(.034, .088, "左图保持后续准入不变。右图首行只把训练历史从 21,755 条扩至 70,021 条，其余各行均使用扩展历史。",
             color=GREY, size=9.3)
    fig.text(.034, .038, "线段为按规范化主治聚类的 95% 配对区间。两组均来自 PTM，区间未纳入重训和多轮研究选择。", color=GREY, size=9.3)
    fig.savefig(a.root / "portability/feedback.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
