"""Contrast calibration and association terms with a paired estimate for the terminal policy."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import INK, MUTED, RUST, TEAL, panel

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/within"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    data = read_json(a.docs / "scores.json")
    hba = data["hba"]
    refs = {"parent": "上一轮终版", "old_grid": "上轮固定搜索", "hidden": "提案隐藏反馈",
            "grid": "本轮固定搜索", "pilot": "手工组合", "zero": "清零关联项", "first": "首轮准入版"}
    limits = [0., *(100*v for k in refs for v in hba["deltas"][k]["p5"]["ci95"])]
    margin = (max(limits)-min(limits))*.07
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.9))
    fig.subplots_adjust(left=.135, right=.926, wspace=.68, top=.71, bottom=.19)
    fig.text(.034, .905, "固定二十项后，学习标签间的关联有帮助吗？", weight="bold", color=INK, fontsize=16)
    fig.text(.034, .83, "正值代表完整反馈组多命中。右图只改变同一份程序的关联项系数，其余计算均保留。", color=MUTED)
    panel(axes[0], "五个 PTM 划分的 P@5 差，百分点", hba["deltas"], refs, 5,
          (min(limits)-margin, max(limits)+margin))
    ax = axes[1]
    ax.set_title("比清零关联项多命中的前五位置数", loc="left", color=INK, size=11.5, weight="bold", pad=13)
    runs = {**hba["runs"], **{k: data[k] for k in ("fresh", "grouped", "sdpr")}}
    labels = {"fresh": "隔离 6,728", "grouped": "隔离 6,665", "sdpr": "SDPR"}
    values = [r["edits"]["zero"]["5"]["net"] for r in runs.values()]
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="both", length=0, pad=8, labelcolor=MUTED, labelsize=10)
    ax.set(yticks=range(len(values)), yticklabels=[labels.get(k, k) for k in runs], ylim=(len(values)-.45, -.55))
    bound = max(map(abs, values))+1
    ax.set_xlim(-bound*1.35, bound*1.35)
    ax.axvline(0, lw=.9, color=MUTED)
    ax.axhline(4.5, color="#D5DFE7", lw=.8)
    for i, v in enumerate(values):
        color = TEAL if v > 0 else RUST if v < 0 else MUTED
        ax.barh(i, v, color=color, height=.48)
        ax.text(v+bound*(.055 if v >= 0 else -.055), i, f"{v:+d}" if v else "0", color=color,
                weight="bold", va="center", ha="left" if v >= 0 else "right")
    fig.text(.034, .084, "左图为跨划分按原文聚类的配对 95% 区间，前五行为主比较。右图按各划分分别计数，后三行不计入五组均值。",
             color=MUTED, fontsize=9.2)
    fig.text(.034, .042, "各组均使用已经学习的父技能。两个原文隔离划分和 SDPR 的测试行数不同，净命中数不能当作同一分母的比例。",
             color=MUTED, fontsize=9.2)
    fig.savefig(a.docs / "effects.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
