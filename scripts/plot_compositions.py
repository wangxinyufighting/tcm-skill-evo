"""Contrast trial uplift and transfer, including negative effects."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/compositions"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    stages = read_json(a.docs / "audit.json")["averages"]["curves"]
    effects = read_json(a.docs / "scores.json")["fresh"]["deltas"]
    ink, grey, deep, shade = "#152F46", "#52677A", "#007A77", "#8AA3B7"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.05), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(top=.73, left=.075, right=.946, bottom=.22, wspace=.44)
    fig.text(.034, .905, "病例反馈能筛出当期赢家，后续增益却不稳定", size=16, color=ink, weight="bold")
    fig.text(.035, .83, "逐行 P@5 差值，单位为百分点。左图以每轮现任为参照，右图以各对照为参照。",
             color=grey)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=grey, pad=7)
    left.set_title("八条训练轨迹的平均变化", fontsize=11.5, weight="bold", color=ink, loc="left")
    left.axhline(0, color=shade, lw=.9)
    for k, color, marker, label in (("trial", shade, "s", "用于选拔的两窗"), ("later", deep, "o", "紧接着的下一窗")):
        y = [s[k+"_pp"] for s in stages]
        left.plot(range(3), y, marker=marker, ms=7, lw=2, color=color, label=label)
        for i, value in enumerate(y):
            left.text(i, value+.028, f"{value:+.2f}", ha="center", size=9, color=ink)
    left.set(xticks=range(3), xticklabels=["第一轮", "第二轮", "第三轮"], xlim=(-.29, 2.29),
             ylim=(-.015, .59), yticks=[0., .2, .4])
    left.legend(loc="upper right", frameon=False, fontsize=9, ncol=2, handlelength=1.3, columnspacing=1.)
    right.set_title("新划分上，完整反馈终版相对各对照的变化", fontsize=11.5, weight="bold", color=ink, loc="left")
    right.axvline(0, color=shade, linestyle="--", lw=1)
    names = {"best_fixed": "固定优选", "hidden": "隐藏反馈", "unit": "单强度", "first": "第一轮", "second": "第二轮"}
    values = [effects[k]["p5"] for k in names]
    bound = max(abs(r)*100 for v in values for r in v["ci95"])
    for i, v in enumerate(values):
        lo, hi = [x*100 for x in v["ci95"]]
        d = v["delta"]*100
        right.plot([lo, hi], [i, i], color=deep, lw=2)
        right.scatter(d, i, color=deep, s=42, zorder=5, edgecolor="white", linewidth=.8)
        right.text(bound*1.14, i, f"{d:+.3f}", va="center", ha="left", color=ink, size=9.5)
    right.set(yticks=range(len(names)), yticklabels=list(names.values()), ylim=(len(names)-.5, -.5),
              xlim=(-bound*1.1, bound*1.54))
    fig.text(.035, .051, "左图未晋升计零，各划分等权且共享病例。右图为 6,728 行、5,332 个主治组的配对 95% 自助区间。",
             color=grey, size=9.5)
    fig.savefig(a.docs / "transfer.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
