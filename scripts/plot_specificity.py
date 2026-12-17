"""Visualize within-ID assignment effects and a hindsight diagnostic. All values are row P@5."""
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
    folder = Path("docs/case_skills/renewal")
    a = read_json(folder / "specificity.json")["hba"]
    b = read_json(folder / "controls.json")["sdpr"]["arms"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.04, 1]})
    fig.subplots_adjust(left=.081, right=.978, top=.715, bottom=.197, wspace=.36)
    fig.text(.034, .91, "症状 ID 相同，原文还能帮智能体区分哪些病例？", size=16, color=INK, weight="bold")
    fig.text(.034, .84, "同组内随机调换已提交的排名，保留每个标签出现的次数。两图均用逐行 P@5，单位为 %。", color=MUTED)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=8, labelcolor=MUTED)
        ax.grid(axis="x", color="#e3edf1", lw=.8)
        ax.set_axisbelow(True)
    left.set_title("PTM 五份测试集  /  按同组病例数分层", color=INK, fontweight="bold", loc="left", pad=14)
    left.set(yticks=range(4), yticklabels=["1 例", "2–9 例", "10–99 例", "≥100 例"],
             ylim=(3.65, -.61), xlim=(15, 98), xticks=[20, 40, 60, 80])
    for j, name in enumerate(("1", "2-9", "10-99", "100+")):
        v = a[name]["p5"]
        left.plot([100*v["shuffle"], 100*v["matched"]], [j, j], lw=3, color="#b7dcd6")
        for k, shape, col, dy in (("shuffle", "s", MUTED, .25), ("id_bound", "D", RUST, .25),
                                  ("matched", "o", TEAL, -.24)):
            x = 100*v[k]
            left.scatter(x, j, s=62 if k != "shuffle" else 90, marker=shape, color=col, edgecolors="white", zorder=3)
            left.text(x, j+dy, f"{x:.1f}", ha="center", va="center", color=col, size=9.5)
    right.set_title("SDPR 3,443 行  /  更换病例的影响", color=INK, fontweight="bold", loc="left", pad=14)
    labels = {"SDPR": "SDPR", "SMGCN42": "SMGCN", "DeepSeek": "无技能", "RAG_plus": "扩充 RAG",
              "LR_plus": "扩充回归", "agent": "完整技能"}
    right.set(yticks=range(len(labels)), yticklabels=list(labels.values()), ylim=(len(labels)-.48, -.5),
              xlim=(19, 44.8), xticks=[20, 25, 30, 35, 40])
    for j, key in enumerate(labels):
        x, y = 100*b[key]["shuffle"], 100*b[key]["matched"]
        right.plot([x, y], [j, j], lw=3, color="#b7dcd6")
        right.scatter([x], [j], marker="s", s=90, color=MUTED, edgecolors="white", zorder=3)
        right.scatter([y], [j], marker="o", s=62, color=TEAL, edgecolors="white", zorder=3)
        right.text(y+.67, j, f"{y:.1f}", color=TEAL, size=9.5, va="center")
        right.text(x-.65, j, f"{x:.1f}", color=MUTED, size=9.5, va="center", ha="right")
    for x, label, color in ((.033, "●  正常匹配", TEAL), (.164, "■  组内重配期望", MUTED),
                            (.326, "◆  每组固定一张排名的事后上界", RUST)):
        fig.text(x, .085, label, color=color, weight="bold")
    fig.text(.033, .028, "事后上界使用测试参考，仅用于分析。单例组重配无效。图模型只读症状 ID，文本系统可用主治原文。", color=MUTED, size=9.5)
    fig.savefig(folder / "specificity.png", dpi=120, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
