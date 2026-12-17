"""Plot paired overall and long-tail effects of phrase-based skills."""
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
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/fragments"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    data = read_json(a.docs / "scores.json")
    hba = data["hba"]
    cap = read_json(a.docs / "capacity.json")["hba"]
    refs = {"base": "共同起点", "parent": "上轮终版", "old_grid": "上轮固定搜索", "hidden": "提案隐藏反馈",
            "grid": "本轮单项搜索", "pilot": "手工组合", "combo": "枚举 577 项",
            "uniform": "随机组合", "gated": "随机条件组合"}
    records = {**hba["deltas"], **{("combo" if k == "grid" else k): v for k, v in cap["deltas"].items()
                                   if k != "base"}}
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.1))
    fig.subplots_adjust(left=.135, right=.915, wspace=.73, top=.71, bottom=.19)
    fig.text(.034, .902, "新技能增加了长尾命中，总命中仍接近固定搜索", weight="bold", color=INK, fontsize=16)
    fig.text(.034, .831, "五个 PTM 划分共 33,765 次预测。每行显示完整反馈终版减去该对照的差值，横线为配对 95% 区间。",
             color=MUTED)
    for ax, key, title in zip(axes, ("p5", "tail5"), ("总命中数除以五，百分点", "长尾命中数除以五，百分点"), strict=True):
        values = {k: {"p5": records[k][key]} for k in refs}
        bounds = [0., *(100*v for k in refs for v in values[k]["p5"]["ci95"])]
        margin = .08*(max(bounds)-min(bounds))
        panel(ax, title, values, refs, 6, (min(bounds)-margin, max(bounds)+margin))
    fig.text(.034, .084, "上六行是计分前指定的总命中对照。长尾的预定比较为前两行。下三行是事后补充的搜索对照，随机组按 64 个种子取均值。",
             color=MUTED, fontsize=9.2)
    fig.text(.034, .042, "长尾指各自训练集中出现最多的二十个标签以外的标签。两图横轴范围不同。按规范化原文跨划分聚类重采样 10,000 次。",
             color=MUTED, fontsize=9.2)
    fig.savefig(a.docs / "effects.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
