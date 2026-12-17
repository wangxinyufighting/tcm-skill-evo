"""Visualize the two locked outcomes and separate displacement from retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import INK, MUTED, panel

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default="Microsoft YaHei")
    font = p.parse_args().font
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    folder = Path("docs/case_skills/register")
    records = read_json(folder / "scores.json")["hba"]
    edits, delta = records["edits"]["all"], records["deltas"]
    front, general, rare = [edits[k+"_in"]-edits[k+"_out"] for k in ("front", "general", "rare")]
    labels = {"base": "上轮技能", "grid": "固定搜索", "online": "逐窗选优", "pilot": "训练先导",
              "hidden": "提案时隐藏反馈", "matched": "等额后两组之差"}
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5))
    fig.subplots_adjust(left=.152, right=.932, top=.705, bottom=.228, wspace=.66)
    fig.text(.035, .89, f"前五少命中 {-front} 项，前二十多命中 {general+rare} 项",
             size=17, color=INK, weight="bold")
    fig.text(.035, .801, f"与上轮技能相比，普通候选替换多命中 {general} 项，稀有候选替换少命中 {-rare} 项。", color=MUTED)
    for ax, metric, title in zip(axes, ("p5", "p20"), ("P@5 差值，百分点", "P@20 差值，百分点"), strict=True):
        series = {k: {"p5": (records["matched_deltas"] if k == "matched" else delta[k])[metric]} for k in labels}
        panel(ax, title, series, labels, 4, (-.083, .059))
    fig.text(.035, .09, "前五行为完整反馈终版减去各对照。末行只比较双方提案数对齐后的完整与隐藏反馈。", color=MUTED, size=9.2)
    fig.text(.035, .034, "五个 PTM 划分，33,765 次预测。按规范文本聚类重抽 10,000 次，横线为配对 95% 区间。", color=MUTED, size=9.2)
    fig.savefig(folder / "effects.png", dpi=132, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
