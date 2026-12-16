"""Visualize matched per-row effects and seed-level feedback contrasts."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json

INK, TEAL, BLUE, GREY = "#173048", "#00786F", "#56789D", "#4E647A"


def differences(ax, data):
    refs = {"previous": "上一版智能体", "hidden": "隐藏反馈", "grid": "训练自动择优",
            "fixed_route": "固定路由", "first": "本轮首版", "uniform": "去掉条件例外"}
    effects = [data["deltas"][k]["p5"] for k in refs]
    high = max(v["ci95"][1]*100 for v in effects)
    low = min(0, min(v["ci95"][0]*100 for v in effects))
    spread = high-low
    ax.set_title("完整反馈减各对照，单位为百分点", loc="left", size=11, weight="bold", color=INK)
    ax.axvline(0, color=GREY, ls="--", lw=.8)
    ax.axhline(3.5, color="#DFE7EE", lw=.8)
    for i, item in enumerate(effects):
        lo, hi = [z*100 for z in item["ci95"]]
        color = TEAL if lo > 0 else BLUE
        value = item["delta"]*100
        ax.plot([lo, hi], [i, i], color=color, lw=2.)
        ax.scatter(value, i, s=44, color=color, edgecolor="white", lw=.65, zorder=4)
        ax.text(high+.08*spread, i, f"{value:+.3f}", va="center", color=INK, fontsize=9.5)
    ax.set(yticks=range(len(refs)), yticklabels=list(refs.values()), xlim=(low-.06*spread, high+.29*spread),
           ylim=(len(refs)-.45, -.52))


def seeds(ax, data):
    groups = sorted(data["runs"], key=int)
    ax.set_title("五个划分的逐行 P@5，单位为 %", loc="left", size=11, weight="bold", color=INK)
    values = []
    for i, key in enumerate(groups):
        row = data["runs"][key]["scores"]
        hidden, agent = [row[k]["p5"]*100 for k in ("hidden", "agent")]
        values.extend([hidden, agent])
        ax.plot([hidden, agent], [i, i], color="#CDD9E2", lw=2.5, zorder=1)
        for v, color, label, direction in ((hidden, BLUE, "隐藏反馈", -1), (agent, TEAL, "完整反馈", 1)):
            ax.scatter(v, i, s=42, color=color, label=label if i == 0 else None, zorder=2)
            ax.text(v+direction*.06, i, f"{v:.2f}", va="center", ha="left" if direction > 0 else "right",
                    size=9, color=color)
    ax.set(yticks=range(len(groups)), yticklabels=groups, ylim=(len(groups)-.5, -1.3),
           xlim=(min(values)-.32, max(values)+.32))
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, handlelength=1., columnspacing=1.3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/procedure"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    data = read_json(a.docs / "scores.json")["hba"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 5.35))
    fig.subplots_adjust(top=.73, left=.14, right=.96, bottom=.245, wspace=.34)
    fig.text(.035, .91, "完整反馈提高了命中率，仍未超过固定对照", fontsize=16, weight="bold", color=INK)
    fig.text(.035, .837, "HBA-Net 五个 PTM 划分，每组 6,753 行。隐藏组写提案时看不到得失，晋升仍由后续病例检验。",
             color=GREY)
    for ax in (left, right):
        ax.tick_params(length=0, colors=GREY, pad=7)
        ax.spines[:].set_visible(False)
    differences(left, data)
    seeds(right, data)
    fig.text(.035, .045, "左图前四行为事先指定的主要比较。线段为按规范化主治跨划分聚类的 95% 配对区间，未校正多轮研究选择。",
             color=GREY, size=9.2)
    fig.savefig(a.docs / "effects.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
