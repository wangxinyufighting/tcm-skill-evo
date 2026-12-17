"""Compare a single learned program with and without the newly admitted candidates."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import INK, MUTED, TEAL, panel

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/reopen"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    data = read_json(a.docs / "scores.json")["hba"]
    refs = {"base": "起点程序", "hidden": "隐藏反馈", "grid": "固定搜索", "pilot": "手工组合",
            "closed": "终版只用原候选"}
    limits = [0., *(100*v for k in refs for v in data["deltas"][k]["p5"]["ci95"])]
    margin = (max(limits)-min(limits))*.075
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.35))
    fig.subplots_adjust(left=.13, right=.946, wspace=.55, top=.69, bottom=.225)
    fig.text(.037, .9, "学会重排之后，再放入 16 个候选有多少用？", weight="bold", color=INK, fontsize=16)
    fig.text(.037, .821, "五个 PTM 划分共 33,765 次测试，其中 29,739 次原文未在相应训练历史出现。", color=MUTED)
    panel(axes[0], "完整反馈版减去各对照的 P@5，百分点", data["deltas"], refs, 4,
          (min(limits)-margin, max(limits)+margin))
    ax = axes[1]
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, labelcolor=MUTED, labelsize=10)
    ax.set_title("相对起点多命中的位置数", loc="left", size=11.5, weight="bold", color=INK, pad=13)
    ax.set(yticks=[1, 0], yticklabels=["前五", "前二十"], ylim=(-.65, 1.65))
    ax.set_xticks([])
    counts = []
    for k in ("5", "20"):
        total, extra = [sum(t["edits"][a][k]["net"] for t in data["runs"].values()) for a in ("base", "closed")]
        counts.append((total-extra, extra))
    colors = [INK, TEAL]
    for j, (name, color) in enumerate(zip(("池内重新排序", "开放新增候选"), colors, strict=True)):
        for i, pair in enumerate(counts):
            width = pair[j]
            start = sum(pair[:j])
            ax.barh(1-i, width, left=start, height=.42, color=color, label=name if i == 0 else None)
            if width > .125*max(map(sum, counts)):
                ax.text(start+width/2, 1-i, f"{width:+,}", ha="center", va="center", color="white", weight="bold")
            else:
                ax.text(start+width/2, 1.31-i, f"{width:+,}", ha="center", va="center", color=color, weight="bold")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, .065), fontsize=9.5, frameon=False, labelcolor=INK)
    fig.text(.037, .079, "左图线段为按原文跨划分聚类的配对 95% 区间。主检验为前四行，所有对照共享此前已学的技能。",
             color=MUTED, fontsize=9.2)
    fig.text(.037, .032, "右图先对原 48 个候选执行终版程序，再允许同一程序使用 16 个新增候选。每段扣除被挤出的正确项。",
             color=MUTED, fontsize=9.2)
    fig.savefig(a.docs / "effects.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
