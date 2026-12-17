"""Show the two different questions about more cases and about changing the proposed skill."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.ticker import MaxNLocator

from tcm_evo.io import read_json

INK, MUTED = "#16324A", "#53687A"
TEAL, RUST, GREY = "#067564", "#A34727", "#586E89"


def panel(ax, title, records, labels, line, lim):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED, labelsize=9)
    ax.set_title(title, loc="left", size=11.5, weight="bold", color=INK, pad=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EBEF", linewidth=.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(0, lw=1., color=MUTED, ls=(0, (3, 3)))
    ax.axhline(line-.5, color="#D5DFE7", lw=.8)
    for i, key in enumerate(labels):
        s = records[key]["p5"]
        low, high = [x*100 for x in s["ci95"]]
        value = 100*s["delta"]
        color = TEAL if low > 0 else RUST if high < 0 else GREY
        ax.plot([low, high], [i, i], lw=2.2, color=color, solid_capstyle="round")
        ax.scatter([value], [i], s=50, color=color, edgecolor="white", linewidth=.8, zorder=4)
        ax.text(1.032, i, f"{value:+.3f}", transform=ax.get_yaxis_transform(), va="center", size=10,
                color=color, weight="bold")
    ax.set(yticks=list(range(len(labels))), yticklabels=list(labels.values()), ylim=(len(labels)-.48, -.52),
           xlim=lim)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/bridge"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    left = read_json(a.docs / "scores.json")["hba"]["deltas"]
    right = read_json(a.docs / "order/scores.json")["effects"]
    base = {"keep": "未补充历史", "previous_grid": "原版统一择优", "grid": "扩充后统一择优", "hidden": "提案时隐藏反馈",
            "partition": "按档位择优", "pilot": "连续减权"}
    order = {"initial": "原顺序", "reverse": "倒序", "shuffle": "固定打乱", "display_mean": "三次差值均值",
             "average": "三份程序等权"}
    limits = [0., *(100*x for data, labels in ((left, base), (right, order))
                    for k in labels for x in data[k]["p5"]["ci95"])]
    margin = (max(limits)-min(limits))*.08
    lim = min(limits)-margin, max(limits)+margin
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    fig.subplots_adjust(left=.15, right=.922, wspace=.73, top=.69, bottom=.218)
    fig.text(.036, .907, "更多历史病例带来的收益，有多少来自智能体看到的反馈？", color=INK, weight="bold", size=16)
    fig.text(.036, .831, "PTM 五个划分的逐行 P@5 差值，单位为百分点。正值代表完整反馈组多命中。", color=MUTED)
    panel(axes[0], "原顺序完整反馈组减去各对照", left, base, 4, lim)
    panel(axes[1], "在相同顺序下，完整反馈减去隐藏反馈", right, order, 3, lim)
    fig.text(.036, .081, "点为差值，线段为按主治跨划分聚类的配对 95% 区间。左图前四项为主比较。右图末行为先平均候选加分再排名。",
             color=MUTED, size=9.2)
    fig.text(.036, .034, "所有反馈组共享真实准入判据。区间仅反映病例抽样差异，未校正反复使用已有划分的影响。", color=MUTED, size=9.2)
    fig.savefig(a.docs / "transfer.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    main()
