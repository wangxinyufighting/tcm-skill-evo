"""Plot the trade-off and paired uncertainty from the frozen aggregate tables only."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib import font_manager

from tcm_evo.io import read_json

INK, MUTED, GRID = "#182F45", "#485E70", "#E1E8EC"
CYAN, BRICK, GREY = "#006C6D", "#AC4C25", "#576B83"


def figure(data, target):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
                   if f in fonts), None)
    if not family:
        raise RuntimeError("A Chinese Matplotlib font is needed, for example Noto Sans CJK SC")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": GRID, "font.size": 11})
    fig = plt.figure(figsize=(13, 6.85))
    fig.text(.046, .91, "加入同症组经验，匹配哪一张参考方会影响结论", fontsize=20, weight="bold")
    fig.text(.046, .845, "SDPR 原训练划分    /    21,755 条训练记录    /    3,443 条测试记录    /    事后分析",
             color=MUTED, fontsize=11)
    fig.text(.046, .748, "两种评价下的前五精确率", fontsize=14, weight="bold")
    fig.text(.56, .748, "相对各对照的增益与 95% 区间", fontsize=14, weight="bold")
    ax = fig.add_axes((.082, .224, .399, .475))
    ax.set(xlim=(26, 40.5), ylim=(51.5, 69.8), xticks=range(26, 41, 2), yticks=range(54, 69, 2),
           xlabel="逐行 P@5（%）", ylabel="多参考 P@5（%）")
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=.75)

    def point(key):
        scores = data["metrics"][key]["all"]
        return scores["row_p5"]*100, scores["sdpr_p5"]*100

    ax.annotate("", xy=point("joint"), xytext=point("reader"),
                arrowprops={"arrowstyle": "-|>", "color": BRICK, "lw": 1.6, "shrinkA": 8, "shrinkB": 8})
    locations = [("DeepSeek", "无技能", (8, 0)), ("RAG", "病例 RAG", (-34, -16)),
                 ("LR", "原文回归", (-23, -16)), ("SDPR", "SDPR", (5, 10)),
                 ("SMGCN42", "SMGCN", (12, -7)), ("V8", "V8", (-32, 1)),
                 ("reader", "逐行技能", (-1, -18)), ("joint", "多参考技能", (-65, 4))]
    for key, label, offset in locations:
        primary = key in ("reader", "joint")
        color = {"reader": CYAN, "joint": BRICK}.get(key, GREY)
        ax.scatter(*point(key), s=100 if primary else 50, color=color, edgecolor="white", zorder=3)
        ax.annotate(label, point(key), xytext=offset, textcoords="offset points", color=color, size=10,
                    weight="bold" if primary else "normal")

    err = fig.add_axes((.685, .224, .245, .475))
    err.set(xlim=(-2, 6.2), ylim=(-.8, 7.75), xticks=(-2, 0, 2, 4, 6), xlabel="P@5 差值（百分点）", yticks=[])
    err.spines[["left", "right", "top"]].set_visible(False)
    err.grid(axis="x", color=GRID, lw=.75)
    err.axvline(0, color=GREY, lw=1)
    for j, (field, metric, title, color, names) in enumerate((
        ("differences", "row_p5", "逐行技能按本行原方计分", CYAN,
         [("LR", "原文回归"), ("start", "上一版技能"), ("uniform", "等权规则")]),
        ("joint_differences", "sdpr_p5", "多参考技能按同组最佳参考计分", BRICK,
         [("SDPR", "SDPR"), ("joint_first", "首个通过的版本"), ("fixed_joint_on_reader", "固定组内调整")])
    )):
        err.text(-6.25, 7.1-4.1*j, title, color=color, weight="bold", fontsize=11)
        for i, (name, desc) in enumerate(names):
            y = 6.3-4.1*j-i*.97
            stat = data[field][name][metric]
            x = stat["delta"]*100
            lo, hi = [100*v for v in stat["ci95"]]
            err.text(-2.42, y, desc, va="center", ha="right", fontsize=10)
            err.plot([lo, hi], [y, y], lw=2, color=color)
            err.scatter(x, y, color=color, edgecolor="white", zorder=3, s=65)
            err.text(6.45, y, f"{x:+.2f}", color=color, va="center", fontsize=10)
    fig.text(.046, .055, "同一方法按同一份排名计算两项结果。按 1,043 个有序症状组配对重采样 10,000 次，未校正多重比较。",
             color=MUTED, fontsize=10)
    fig.savefig(target, dpi=155, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("docs/case_skills/readings"))
    args = p.parse_args()
    figure(read_json(args.out / "original_test/comparison.json"), args.out / "tradeoff.png")


if __name__ == "__main__":
    main()
