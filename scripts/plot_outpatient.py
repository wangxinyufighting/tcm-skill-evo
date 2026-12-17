"""Visualize paired uncertainty and the test-set allocation of top-five hits."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from plot_bridge import GREY, INK, MUTED, RUST, TEAL

from tcm_evo.io import read_json


def plot(folder):
    test = read_json(folder / "scores.json")["splits"]["test"]
    arms = read_json(folder / "diagnosis.json")["splits"]["test"]["arms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": (1.16, 1)})
    fig.subplots_adjust(left=.137, right=.964, top=.715, bottom=.194, wspace=.52)
    fig.text(.034, .905, "在新患者上，按病例反馈修改技能带来了多少收益？", color=INK, weight="bold", size=16)
    fig.text(.035, .83, "997 人，2,764 条测试记录   /   每行前五的精确率    ·    完整技能 49.37%    ·    隐藏反馈 49.31%",
             color=MUTED, size=10.8)
    for ax, name in ((a, "完整技能减对照的 P@5 差值（百分点）"), (b, "相对 MLP 的前五净命中（项）")):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E9EF", linewidth=.8)
        ax.tick_params(axis="both", length=0, pad=7, labelcolor=MUTED, labelsize=9.5)
        ax.axvline(0, lw=1., color=MUTED, ls=(0, (3, 3)))
        ax.set_title(name, loc="left", color=INK, size=11, weight="bold", pad=15)
    labels = {"hidden": "提案隐藏反馈", "history": "只读现病史", "error_history": "固定误差校正",
              "mlp16": "MLP（16 轮）", "context": "综合读法", "nearest": "最近 50 条"}
    a.set_xlim(-2.3, 5.65)
    a.set_xticks([-2, 0, 2, 4])
    a.set_ylim(len(labels)-.55, -.52)
    a.set_yticks(range(len(labels)), labels.values())
    for i, key in enumerate(labels):
        row = test["paired_P5"][key]
        x = row["delta"]*100
        left, right = [100*v for v in row["ci"]]
        color = INK if i == 0 else (TEAL if left > 0 else GREY)
        a.plot([left, right], [i]*2, color=color, lw=2.3, solid_capstyle="round")
        a.scatter([x], [i], s=50, color=color, edgecolors="white", zorder=4)
        a.text(right+.15, i, f"{x:+.2f}", va="center", color=color, size=9.5)
    a.axhline(.5, color="#CCD9E4", lw=.8)
    bands = ("first20", "next80", "rest")
    values = [arms["agent"]["bands"][k]["hits"]-arms["mlp16"]["bands"][k]["hits"] for k in bands]
    values.append(sum(values))
    b.set_ylim(3.55, -.55)
    b.set_xlim(-970, 990)
    b.set_xticks([-800, -400, 0, 400, 800])
    b.set_yticks(range(4), ["高频前 20", "第 21 至 100", "第 101 以后", "全部标签"])
    for i, x in enumerate(values):
        color = INK if i == 3 else TEAL if x > 0 else RUST
        b.barh(i, x, color=color, height=.4)
        b.text(x+(42 if x > 0 else -42), i, f"{x:+d}", color=color, va="center",
               ha="left" if x > 0 else "right", size=10, weight="bold")
    b.axhline(2.5, color="#CCD9E4", lw=.8)
    fig.text(.035, .055, "左图按患者配对重采样 10,000 次，横线为 95% 区间。右图按训练集频次分组。只检验历史标签复现。", color=MUTED, size=9.6)
    fig.savefig(folder / "patients.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--font", default="Microsoft YaHei")
    font = ap.parse_args().font
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    plot(Path("docs/case_skills/outpatient"))
