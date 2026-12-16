"""Show where the trained rule gains and what is left after matching the evidence."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import findfont

from tcm_evo.io import read_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, default=Path("docs/case_skills/moments"))
    p.add_argument("--font", default="Microsoft YaHei")
    a = p.parse_args()
    findfont(a.font, fallback_to_default=False)
    mpl.rcParams.update({"font.family": a.font, "axes.unicode_minus": False, "font.size": 10})
    data = read_json(a.docs / "scores.json")["hba"]
    panels = list(data["runs"].values())
    ink, teal, blue, yellow, grey = "#173048", "#00786F", "#56789D", "#CB742A", "#4E647A"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.35), gridspec_kw={"width_ratios": [1, 1.18]})
    fig.subplots_adjust(top=.73, left=.075, right=.947, bottom=.245, wspace=.50)
    fig.text(.035, .91, "哪些病例从共同匹配中受益", fontsize=16, weight="bold", color=ink)
    fig.text(.035, .837, "HBA-Net 五个 PTM 测试划分，逐行 P@5 差值，单位为百分点。两图的参照不同。",
             color=grey)
    for ax in (left, right):
        ax.tick_params(length=0, colors=grey, pad=7)
        ax.spines[:].set_visible(False)
    left.set_title("不同证据量下，各程序相对共同起点的变化", loc="left", size=11, weight="bold", color=ink)
    left.axhline(0, color=grey, lw=.7)
    x = np.arange(3)
    cases = [[item["bands"][k] for item in panels] for k in ("weak", "mid", "rich")]
    counts = [sum(item["n"] for item in group) for group in cases]
    vals = []
    for j, (key, label, color) in enumerate((("long1", "一阶", blue), ("long3", "三阶", yellow),
                                             ("agent", "终版", teal))):
        y = [20*sum(o["net5_over_base"][key] for o in group)/n for group, n in zip(cases, counts, strict=True)]
        vals.extend(y)
        left.bar(x+(j-1)*.25, y, width=.21, label=label, color=color)
        if key == "agent":
            for i, v in enumerate(y):
                left.text(i+.25, v+(.045 if v >= 0 else -.05), f"{v:+.2f}", ha="center",
                          va="bottom" if v >= 0 else "top", color=teal, size=9)
    left.set(xticks=x, xticklabels=[f"{name}\n{n:,} 行" for name, n in zip(("弱", "中", "强"), counts, strict=True)],
             ylim=(min(0, *vals)-.2, max(vals)*1.45+.12))
    left.legend(loc="upper left", frameon=False, fontsize=9, ncol=3, handlelength=1.3, columnspacing=1.)
    right.set_title("终版相对不同对照的配对差", loc="left", size=11, weight="bold", color=ink)
    refs = {"earlier_agent": "上一版智能体", "hidden": "隐藏反馈", "grid": "训练择优固定", "pilot": "固定混合",
            "first": "本轮首版", "all_mid": "全用中档"}
    effects = [data["deltas"][k]["p5"] for k in refs]
    high = max(v["ci95"][1]*100 for v in effects)
    low = min(0, min(v["ci95"][0]*100 for v in effects))
    spread = high-low
    right.axvline(0, color=grey, ls="--", lw=.8)
    for i, item in enumerate(effects):
        lo, hi = [z*100 for z in item["ci95"]]
        color = teal if lo > 0 else (yellow if hi < 0 else blue)
        value = item["delta"]*100
        right.plot([lo, hi], [i, i], color=color, lw=2.)
        right.scatter(value, i, s=44, color=color, edgecolor="white", lw=.65, zorder=4)
        right.text(high+.10*spread, i, f"{value:+.3f}", va="center", color=ink, fontsize=9.5)
    right.set(yticks=range(len(refs)), yticklabels=list(refs.values()), xlim=(low-.06*spread, high+.30*spread),
              ylim=(len(refs)-.45, -.52))
    fig.text(.035, .045, "左图按远距三次匹配的总量分组，合计 33,765 次测试出现，含重复病例。右图按规范化主治聚类，线段为 95% 自助区间。",
             color=grey, size=9.2)
    fig.savefig(a.docs / "evidence.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
