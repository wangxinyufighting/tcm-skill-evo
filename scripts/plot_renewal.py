"""Show the net effects and their two-way breakdown within the same 20-label lists."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import GREY, INK, MUTED, RUST, TEAL

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default="Microsoft YaHei")
    font = p.parse_args().font
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    folder = Path("docs/case_skills/renewal")
    data = read_json(folder / "allocation.json")["results"]
    labels = {"agent": "完整反馈", "hidden": "隐藏反馈", "restart": "只读新版",
              "stale": "沿用旧版", "refresh": "只换记忆", "online": "逐窗选优", "grid": "固定搜索", "pilot": "先导规则"}
    fig, ax = plt.subplots(figsize=(11.9, 6.4))
    fig.subplots_adjust(left=.157, right=.64, top=.757, bottom=.18)
    fig.text(.038, .908, "纠错增加了高频标签的席位，组内排序抵消了部分收益", size=16, weight="bold", color=INK)
    fig.text(.038, .842, "相对不纠错的前五命中变化。左图按操作分解，右表按命中的标签分组，两者的总和相同。", color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.set(yticks=range(len(labels)), yticklabels=list(labels.values()), ylim=(len(labels)-.5, -.5),
           xlim=(-.092, .082), xticks=[-.08, -.04, 0, .04, .08])
    ax.grid(axis="x", color="#e3edf1", linewidth=.8)
    ax.axvline(0, color=MUTED, lw=1., ls=(0, (3, 3)))
    for r in (2.5, 4.5):
        ax.axhline(r, color="#DAE3EB", lw=.9)
    parts = [(.709, "高频", "head5"), (.805, "其余", "other5"), (.9, "合计", "total")]
    for x, title, key in parts:
        fig.text(x, .782, title, ha="center", color=INK, weight="bold")
    fig.text(.157, .782, "P@5 差值，百分点", color=GREY, size=9.5)
    fig.text(.389, .782, "●  席位分配", color=TEAL, weight="bold")
    fig.text(.523, .782, "■  组内排序", color=RUST, weight="bold")
    for i, arm in enumerate(labels):
        for k, color, off, shape in (("allocation", TEAL, -.138, "o"), ("ordering", RUST, .138, "s")):
            v = data[arm][k]
            lo, hi = (100*x for x in v["ci95"])
            ax.plot([lo, hi], [i+off]*2, color=color, solid_capstyle="round", lw=2)
            ax.scatter([v["delta"]*100], [i+off], s=42, marker=shape, color=color,
                       edgecolors="white", linewidths=.85, zorder=4)
        for x, _, key in parts:
            fig.text(x, .757-(.757-.18)*(i+.5)/len(labels), f"{int(data[arm][key]['net']):+d}",
                     va="center", ha="center", weight="bold" if key == "total" else "normal", color=INK, fontsize=11)
    fig.text(.038, .068, "高频指各训练集出现最频繁的 20 个标签。分别交换席位与组内顺序，交互项由两者平分。", color=MUTED, size=9.5)
    fig.text(.038, .024, "五个 PTM 测试划分，共 33,765 次预测。横线为按 18,362 个文本簇重抽的 95% 区间。事后分析。", color=MUTED, size=9.5)
    fig.savefig(folder / "allocation.png", dpi=124, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
