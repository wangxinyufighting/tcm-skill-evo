"""Show post-admission transfer in training and the distinct test-set comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import INK, MUTED, RUST, TEAL

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", default="Microsoft YaHei")
    font = p.parse_args().font
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    folder = Path("docs/case_skills/conditional")
    audit = read_json(folder / "audit.json")["studies"]
    data = read_json(folder / "scores.json")["hba"]
    trials = [(seed, v) for seed in ("42", "3407", "1234", "2024", "777")
              for v in audit[seed]["shown"]["outcomes"] if v["next"]]
    labels = {"prior": "不改动", "hidden": "隐藏反馈", "total_only": "只按命中验收", "no_local": "替换局部证据",
              "grid": "固定搜索", "online": "逐窗选优", "old_online": "上轮逐窗选优", "renewal": "上轮纠错"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.1), gridspec_kw={"width_ratios": [1, 1.08]})
    fig.subplots_adjust(left=.113, right=.95, top=.706, bottom=.193, wspace=.47)
    fig.text(.037, .907, "通过验收的鉴别技能，在后续病例上能否保持收益？", size=16, color=INK, weight="bold")
    fig.text(.037, .833, "左侧跟踪尚有后续训练窗的六次决定，右侧用各划分最后验收的程序。两图的评估病例和单位不同。", color=MUTED)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=9, labelcolor=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3edf1", lw=.8)
        ax.axvline(0, color=MUTED, lw=.9, ls=(0, (3, 3)))
    left.set_title("训练流  /  相对原判的前五净命中", fontweight="bold", color=INK, loc="left", pad=16)
    left.set(yticks=range(len(trials)), yticklabels=[f"{s}  ·  第{r['stage']}次" for s, r in trials],
             xlim=(-22, 35), xticks=[-20, -10, 0, 10, 20, 30], ylim=(len(trials)-.55, -.6))
    for i, (_, r) in enumerate(trials):
        a, b = (sum(row[0] for row in r[k]) for k in ("admission", "next"))
        left.plot([a, b], [i, i], lw=2.6, color="#cddadd")
        for v, shift, marker, col, align in ((a, 1.6, "o", TEAL, "left"), (b, -1.6, "s", RUST, "right")):
            left.scatter(v, i, s=45, color=col, marker=marker, edgecolors="white", zorder=5)
            left.text(v+shift, i, f"{v:+d}" if v else "0", color=col, ha=align, va="center", size=10)
    right.set_title("测试集  /  完整技能减对照的 P@5 差值，百分点", fontweight="bold", color=INK, loc="left", pad=16)
    span = 1.15*max(abs(x)*100 for k in labels for x in data["deltas"][k]["p5"]["ci95"])
    right.set(yticks=range(len(labels)), yticklabels=list(labels.values()), xlim=(-span, span),
              ylim=(len(labels)-.55, -.6))
    for j, k in enumerate(labels):
        entry = data["deltas"][k]["p5"]
        a, b = (100*x for x in entry["ci95"])
        color = TEAL if a > 0 else (RUST if b < 0 else MUTED)
        right.plot([a, b], [j, j], lw=2., color=color, solid_capstyle="round")
        right.scatter(entry["delta"]*100, j, s=46, color=color, edgecolors="white", zorder=5)
    fig.text(.038, .081, "●  准入两窗", color=TEAL, weight="bold")
    fig.text(.164, .081, "■  接着使用的两窗", color=RUST, weight="bold")
    fig.text(.554, .081, "横线表示按规范原文聚类的配对 95% 区间。", color=MUTED)
    fig.text(.038, .026, "五个 PTM 划分。训练图按划分与验收次序排列，后续两窗也参与下一轮验收。测试图另有先导规则对照，见主表。", size=9.5, color=MUTED)
    fig.savefig(folder / "transfer.png", dpi=120, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
