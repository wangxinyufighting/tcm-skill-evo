"""First-window comparison: same states, same view, only the scope of the action changes."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/interventions"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    records = [r["history"][0]["comparison"] for r in read_json(a.docs / "lock.json")["studies"].values()]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.6))
    fig.subplots_adjust(top=.75, left=.095, right=.965, bottom=.20, wspace=.25)
    fig.text(.037, .91, "把全量执行的得失按候选分组，会高估限定条件的收益",
             fontsize=15, weight="bold", color="#1C3349")
    fig.text(.037, .84, "七个实验的第一窗  /  每图 168 个条件  /  点的大小表示相同坐标的次数",
             color="#4A6276", size=10)
    for ax, k in zip(axes, ("5", "20"), strict=True):
        points = [(v[k][role], r["execution"][key][k][role]) for r in records
                  for key, v in r["accounting"].items() for role in ("direct", "indirect", "common", "rare")]
        positive = sum(x > 0 for x, _ in points)
        false = sum(x > 0 >= y for x, y in points)
        lim = max(abs(c) for t in points for c in t)+4
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        ax.axhspan(-lim, 0, xmin=.5, facecolor="#FFF0E6")
        ax.plot([-lim, lim], [-lim, lim], color="#ADBBC5", linestyle="--", lw=1.)
        ax.axvline(0, color="#62778B", lw=.85)
        ax.axhline(0, color="#62778B", lw=.85)
        ax.set_title(f"前{k}位    {false}/{positive} 个正值实际没有增益", loc="left",
                     fontsize=11, weight="bold", color="#1C3349")
        for (x, y), n in Counter(points).items():
            ax.scatter(x, y, s=20*n, marker="o", edgecolor="white", linewidth=.45,
                       color="#BF4C20" if x > 0 >= y else "#0A777E", alpha=.85, zorder=3)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("分项统计的净命中", labelpad=6)
        ax.tick_params(length=0, colors="#485869")
    axes[0].set_ylabel("单独执行的净命中", labelpad=6)
    fig.text(.035, .037, "橙点表示分项看来有益，单独执行却持平或变差。虚线表示两种计算结果相同。各点共享病例。", color="#475E70")
    fig.savefig(a.docs / "accounting.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
