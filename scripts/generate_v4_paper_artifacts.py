"""Generate publication-ready NeurIPS/ICML vector figures (PDF/PNG) and LaTeX tables for ArchSkill v4 (RSME)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
V4_ROOT = ROOT / "runs" / "scaling_v4"
OUT_DIR = ROOT / "reports" / "archskill_v4_sota_20261224" / "paper_artifacts"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_fig1_scaling(v4_0: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    by_name = {s["stream"]: s for s in v4_0["streams"]}

    # Panel A: Gancao 18K Monotonic Scaling (Zero-API v4 vs v2 + S2 Real-LLM verbal baselines reference)
    ax = axes[0]
    gc = by_name["Gancao"]["curve"]
    ns = [p["n"] for p in gc["v4_cdm_osp"]]
    ax.plot(ns, [p["nc_f1@15"] for p in gc["v4_cdm_osp"]], "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (CDM-SP+OSP)")
    ax.plot(ns, [p["nc_f1@15"] for p in gc["v4_cdm_top2"]], "--s", color="#56B4E9", lw=1.6, ms=4.5, label="ArchSkill v4 (CDM-SP Top-2)")
    ax.plot(ns, [p["nc_f1@15"] for p in gc["v2_eb_damr_4"]], "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (EB-DAMR-4)")
    # S2 Real-LLM reference curves from report_s2_final_zh.md (same checkpoints 500/2000/6000/18000)
    ax.plot(ns, [32.22, 31.15, 31.93, 31.58], ":d", color="#999999", lw=1.5, ms=4.5, label="Casebook-25 (S2 LLM)")
    ax.plot(ns, [29.17, 29.88, 29.90, 30.84], ":v", color="#CC79A7", lw=1.5, ms=4.5, label="ReasoningBank (S2 LLM)")
    ax.plot(ns, [27.23, 26.34, 27.48, 27.70], ":x", color="#D55E00", lw=1.5, ms=5.0, label="Faithful ACE (S2 LLM)")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(["0.5K", "2K", "6K", "18K"])
    ax.set_xlabel("Training Stream Size N (log scale)")
    ax.set_ylabel("NC-F1@15 (%)")
    ax.set_title("(a) Gancao-EMR 10-Doctor Scaling (18K)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel B: PTM-Unique 15K Monotonic Scaling
    ax = axes[1]
    ptm = by_name["PTM"]["curve"]
    ns_p = [p["n"] for p in ptm["v4_cdm_osp"]]
    ax.plot(ns_p, [p["nc_f1@15"] for p in ptm["v4_cdm_osp"]], "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (CDM-SP+OSP)")
    ax.plot(ns_p, [p["nc_f1@15"] for p in ptm["v4_cdm_top2"]], "--s", color="#56B4E9", lw=1.6, ms=4.5, label="ArchSkill v4 (CDM-SP Top-2)")
    ax.plot(ns_p, [p["nc_f1@15"] for p in ptm["v2_eb_damr_4"]], "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (EB-DAMR-4)")
    ax.axhline(24.37, color="#009E73", ls="--", lw=1.4, label="Case-RAG-5 offline (15K cases)")
    ax.axhline(26.85, color="#333333", ls=":", lw=1.4, label="kNN-10 (15K raw cases)")
    ax.set_xscale("log")
    ax.set_xticks(ns_p)
    ax.set_xticklabels(["0.5K", "2K", "5K", "15K"])
    ax.set_xlabel("Training Stream Size N (log scale)")
    ax.set_ylabel("NC-F1@15 (%)")
    ax.set_title("(b) PTM-Unique Scaling (15K)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel C: Single-Doctor Macro Scaling (3 doctors mean)
    ax = axes[2]
    docs = ("108635", "124126", "182")
    ns_d = [100, 250, 500, 1000, 1800]
    v4_mean = [np.mean([by_name[d]["curve"]["v4_cdm_osp"][i]["nc_f1@15"] for d in docs]) for i in range(5)]
    v2_mean = [np.mean([by_name[d]["curve"]["v2_eb_damr_4"][i]["nc_f1@15"] for d in docs]) for i in range(5)]
    ax.plot(ns_d, v4_mean, "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (3-Doc Macro)")
    ax.plot(ns_d, v2_mean, "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (3-Doc Macro)")
    for d, col in zip(docs, ("#56B4E9", "#009E73", "#CC79A7")):
        ax.plot(ns_d, [p["nc_f1@15"] for p in by_name[d]["curve"]["v4_cdm_osp"]], "--", color=col, lw=1.1, alpha=0.75, label=f"v4 Doc {d}")
    ax.set_xscale("log")
    ax.set_xticks(ns_d)
    ax.set_xticklabels(["100", "250", "500", "1K", "1.8K"])
    ax.set_xlabel("Training Stream Size N (log scale)")
    ax.set_ylabel("NC-F1@15 (%)")
    ax.set_title("(c) Single-Doctor Monotonic Curves")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, ncol=1)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_scaling_monotonicity.pdf")
    fig.savefig(out_dir / "fig1_scaling_monotonicity.png")
    plt.close(fig)


def make_fig2_blind_test(bt: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))

    # Panel A: 1,000-case Blind Test Real-LLM Prescription Metrics
    ax = axes[0]
    arms = [("zero_shot_llm", "Zero-Shot", "#999999"),
            ("case_rag_5", "Case-RAG-5\n(18K raw)", "#009E73"),
            ("archskill_v2", "ArchSkill v2\n(451 cards)", "#E69F00"),
            ("archskill_v4", "ArchSkill v4\n(451 cards)", "#0072B2")]
    metrics = [("nc_f1@15", "NC-F1@15"), ("f1@15", "F1@15"), ("p@5", "P@5")]
    x = np.arange(len(metrics))
    w = 0.19
    for idx, (ak, lbl, col) in enumerate(arms):
        vals = [bt["part_b_real_llm_1k"]["means"][ak][m] for m, _ in metrics]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.6)
        if ak == "archskill_v4":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#004C78")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(bt["part_b_real_llm_1k"]["means"]["archskill_v4"]["p@5"] + 10, 75))
    ax.set_title("(a) Canonical Blind Test (n=1,000 LLM)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel B: 1,000-case Blind Test Independent Rationale Judge
    ax = axes[1]
    jc = bt.get("part_c_judge_1k", {})
    if jc and jc.get("means"):
        j_metrics = [("syndrome", "score", "Syn.\nScore"), ("syndrome", "equiv", "Syn.\nEquiv%"),
                     ("treatment", "score", "Trt.\nScore"), ("treatment", "equiv", "Trt.\nEquiv%")]
        x2 = np.arange(len(j_metrics))
        for idx, (ak, lbl, col) in enumerate(arms):
            vals = [jc["means"][ak][f][m] for f, m, _ in j_metrics]
            bars = ax.bar(x2 + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.6)
            if ak == "archskill_v4":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#004C78")
        ax.set_xticks(x2)
        ax.set_xticklabels([lbl for _, _, lbl in j_metrics])
        ax.set_ylabel("Independent Judge (%)")
        ax.set_ylim(0, 68)
        ax.set_title("(b) Blind Test Unseen Rationale Judge")
    else:
        ax.text(0.5, 0.5, "Judge Pending", ha="center", va="center")

    # Panel C: 10-Doctor Per-Doctor Gains (v4 vs Case-RAG-5 & v4 vs v2 on F1@15)
    ax = axes[2]
    by_d_v2 = bt["part_b_real_llm_1k"]["by_doctor_v4_vs_v2"]
    by_d_rag = bt["part_b_real_llm_1k"]["by_doctor_v4_vs_rag5"]
    docs = sorted(by_d_v2.keys(), key=lambda d: by_d_rag[d]["f1@15"]["delta"])
    y = np.arange(len(docs))
    d_rag = [by_d_rag[d]["f1@15"]["delta"] for d in docs]
    d_v2 = [by_d_v2[d]["f1@15"]["delta"] for d in docs]
    ax.barh(y + 0.18, d_rag, height=0.34, color="#0072B2", label="ΔF1 vs Case-RAG-5")
    ax.barh(y - 0.18, d_v2, height=0.34, color="#E69F00", label="ΔF1 vs ArchSkill v2")
    ax.axvline(0.0, color="#222222", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"D-{d[-4:]}" for d in docs], fontsize=7.8)
    ax.set_xlabel("Paired Δ F1@15 (pp)")
    ax.set_title("(c) Per-Doctor Consistency (10 Doctors)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_blind_test_main.pdf")
    fig.savefig(out_dir / "fig2_blind_test_main.png")
    plt.close(fig)


def make_fig3_transfer(pt_tr: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), sharey=True)
    students = [("workbuddy-ai/kimi-k3.2-flash", "Kimi-K3.2-Flash (Moonshot)"),
                ("workbuddy-ai/glm-5.4", "GLM-5.4 (Zhipu)")]
    metrics = [("nc_f1@15", "NC-F1@15"), ("f1@15", "F1@15"), ("p@5", "P@5")]
    x = np.arange(len(metrics))
    w = 0.25

    for ax, (sk, title) in zip(axes, students):
        d = pt_tr[sk]
        zs = [d["puretext_vs_zero_shot"][m]["zero_shot"] for m, _ in metrics]
        pt = [d["puretext_vs_zero_shot"][m]["v4_puretext"] for m, _ in metrics]
        fl = [d["full_vs_zero_shot"][m]["v4_full"] for m, _ in metrics]
        b1 = ax.bar(x - w, zs, width=w, color="#999999", label="Zero-Shot")
        b2 = ax.bar(x, pt, width=w, color="#56B4E9", label="v4 Pure-Text Card-Only (0 router)")
        b3 = ax.bar(x + w, fl, width=w, color="#0072B2", label="v4 Full (Cards + CDM-SP+OSP)")
        for bars, col in ((b1, "#555555"), (b2, "#1F6F9F"), (b3, "#004C78")):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_title(title)
        ax.set_ylim(0, 88)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.6)
    axes[0].set_ylabel("Score (%) — Tier 1 (n=300)")
    fig.suptitle("Cross-Family Zero-Weight Teachability (DeepSeek v4 Cards → Frozen Heterogeneous Students)", fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_cross_family_teachability.pdf")
    fig.savefig(out_dir / "fig3_cross_family_teachability.png")
    plt.close(fig)


def make_latex_tables(bt: dict, v4_1: dict, v4_ptm: dict, pt_tr: dict, out_dir: Path) -> None:
    pb = bt["part_b_real_llm_1k"]
    pc = bt.get("part_c_judge_1k", {})
    tex = [
        "% Auto-generated LaTeX tables for ArchSkill v4 (RSME)",
        "% Requires \\usepackage{booktabs,multirow}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{One-Shot Canonical Blind Test on Frozen \\textsc{Gancao-EMR} Test ($n=1{,}000$ stratified across 10 doctors; trained solely on $N=18{,}000$ train cases with frozen \\texttt{DeepSeek-V4.1-Flash}). Rationale alignment scored by independent cross-family Judge (\\texttt{kimi-k3.2-flash}).}",
        "\\label{tab:blind_test}",
        "\\small",
        "\\begin{tabular}{l l r r r r r}",
        "\\toprule",
        "Method & Inference Memory & NC-F1@15 & F1@15 & P@5 & Syn. (Eq.\\%) & Trt. (Eq.\\%) \\\\",
        "\\midrule",
    ]
    for arm, lbl, mem in (
        ("zero_shot_llm", "Zero-Shot LLM", "0", ),
        ("case_rag_5", "Case-RAG-5", "18,000 raw cases"),
        ("archskill_v2", "ArchSkill v2 (EB-DAMR-4)", "451 cards (40$\\times$)"),
        ("archskill_v4", "\\textbf{ArchSkill v4 (RSME)}", "\\textbf{451 cards (40$\\times$)}"),
    ):
        m = pb["means"][arm]
        if pc and pc.get("means"):
            js = pc["means"][arm]["syndrome"]
            jt = pc["means"][arm]["treatment"]
            jstr = f"{js['score']:.2f} ({js['equiv']:.1f}) & {jt['score']:.2f} ({jt['equiv']:.1f})"
        else:
            jstr = "--- & ---"
        if arm == "archskill_v4":
            tex.append(f"{lbl} & {mem} & \\textbf{{{m['nc_f1@15']:.2f}}} & \\textbf{{{m['f1@15']:.2f}}} & \\textbf{{{m['p@5']:.2f}}} & \\textbf{{{jstr.split(' & ')[0]}}} & \\textbf{{{jstr.split(' & ')[1]}}} \\\\")
        else:
            tex.append(f"{lbl} & {mem} & {m['nc_f1@15']:.2f} & {m['f1@15']:.2f} & {m['p@5']:.2f} & {jstr} \\\\")
    tex += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cross-Family Zero-Weight Teachability on Tier 1 ($n=300$): DeepSeek-induced \\textsc{ArchSkill v4} Markdown cards transferred without fine-tuning to frozen heterogeneous model families.}",
        "\\label{tab:transfer}",
        "\\small",
        "\\begin{tabular}{l l r r r}",
        "\\toprule",
        "Frozen Student Family & Setting & NC-F1@15 & F1@15 & P@5 \\\\",
        "\\midrule",
    ]
    for sk, lbl in (("workbuddy-ai/kimi-k3.2-flash", "Kimi-K3.2-Flash"), ("workbuddy-ai/glm-5.4", "GLM-5.4")):
        d = pt_tr[sk]
        p1 = d["puretext_vs_zero_shot"]
        p3 = d["full_vs_zero_shot"]
        tex.append(f"\\multirow{{3}}{{*}}{{{lbl}}} & Zero-Shot & {p1['nc_f1@15']['zero_shot']:.2f} & {p1['f1@15']['zero_shot']:.2f} & {p1['p@5']['zero_shot']:.2f} \\\\")
        tex.append(f" & v4 Pure-Text Card-Only (0 router) & {p1['nc_f1@15']['v4_puretext']:.2f} & {p1['f1@15']['v4_puretext']:.2f} & {p1['p@5']['v4_puretext']:.2f} \\\\")
        tex.append(f" & \\textbf{{v4 Full (Cards + CDM-SP+OSP)}} & \\textbf{{{p3['nc_f1@15']['v4_full']:.2f}}} & \\textbf{{{p3['f1@15']['v4_full']:.2f}}} & \\textbf{{{p3['p@5']['v4_full']:.2f}}} \\\\")
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex += ["\\end{tabular}", "\\end{table}", ""]
    (out_dir / "tables_v4_paper.tex").write_text("\n".join(tex), encoding="utf-8")


def make_fig4_generalization(finer: dict, eurlex: dict, out_dir: Path, ddxplus: dict | None = None) -> None:
    ncols = 3 if ddxplus is not None else 2
    fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols + 0.8, 7.6))
    arm_spec = [
        ("zero_shot", "Zero-Shot", "#999999"),
        ("faithful_ace", "Faithful ACE", "#D55E00"),
        ("reasoning_bank", "ReasoningBank", "#CC79A7"),
        ("expel", "ExpeL", "#8C564B"),
        ("case_rag_5", "Case-RAG-5", "#009E73"),
        ("archskill_v2", "ArchSkill v2", "#E69F00"),
        ("archskill_v4", "ArchSkill v4\n(RSME)", "#0072B2"),
    ]
    x = np.arange(len(arm_spec))

    # Col 0: FiNER-139 (Finance)
    ax = axes[0, 0]
    sc_f = finer["zero_api_scaling"]
    ns = [p["n"] for p in sc_f]
    ax.plot(ns, [p["v4_cdm_osp"]["acc@1"] for p in sc_f], "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (CDM-SP+OSP)")
    ax.plot(ns, [p["v2_eb_damr_4"]["acc@1"] for p in sc_f], "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (EB-DAMR-4)")
    ax.plot(ns, [p["case_rag_5_vote"]["acc@1"] for p in sc_f], "--s", color="#009E73", lw=1.6, ms=4.5, label="Case-RAG-5 Vote (Full N)")
    ax.plot(ns, [p["knn_10"]["acc@1"] for p in sc_f], ":d", color="#555555", lw=1.5, ms=4.5, label="kNN-10 (Full N)")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n//1000}K" if n >= 1000 else str(n) for n in ns])
    ax.set_xlabel("Training Stream Size N (log scale)")
    ax.set_ylabel("Pass@1 Accuracy (%)")
    ax.set_title("(a) FiNER-139 (US-GAAP Finance) Scaling")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5)

    ax = axes[1, 0]
    vals = [finer["llm_arms"][k]["acc@1"] for k, _, _ in arm_spec]
    bars = ax.bar(x, vals, color=[c for _, _, c in arm_spec], edgecolor="white", linewidth=0.6)
    for b, v, (k, _, _) in zip(bars, vals, arm_spec):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if k == "archskill_v4" else "normal", color="#004C78" if k == "archskill_v4" else "#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_spec], rotation=20, ha="right", fontsize=7.6)
    ax.set_ylabel("Pass@1 Accuracy (%)")
    ax.set_ylim(0, max(vals) + 12)
    ax.set_title(f"(d) FiNER-139 Frozen-LLM 7-Arm (n={finer['n_llm_eval']})")

    # Col 1: LexGLUE EUR-LEX (Law)
    ax = axes[0, 1]
    sc_e = eurlex["zero_api_scaling"]
    ns_e = [p["n"] for p in sc_e]
    ax.plot(ns_e, [p["v4_cdm_osp"]["micro_f1"] for p in sc_e], "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (CDM-SP+OSP)")
    ax.plot(ns_e, [p["v4_cdm_top2"]["micro_f1"] for p in sc_e], "--s", color="#56B4E9", lw=1.6, ms=4.5, label="ArchSkill v4 (Top-2, no OSP)")
    ax.plot(ns_e, [p["v2_eb_damr_4"]["micro_f1"] for p in sc_e], "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (EB-DAMR-4)")
    ax.plot(ns_e, [p["case_rag_5_vote"]["micro_f1"] for p in sc_e], "--d", color="#009E73", lw=1.5, ms=4.5, label="Case-RAG-5 Vote (Full N)")
    ax.plot(ns_e, [p["knn_10"]["micro_f1"] for p in sc_e], ":x", color="#555555", lw=1.5, ms=5.0, label="kNN-10 (Full N)")
    ax.set_xscale("log")
    ax.set_xticks(ns_e)
    ax.set_xticklabels([f"{n//1000}K" if n >= 1000 else str(n) for n in ns_e])
    ax.set_xlabel("Training Stream Size N (log scale)")
    ax.set_ylabel("Micro-F1 (%)")
    ax.set_title("(b) LexGLUE EUR-LEX (EU Law) Scaling")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.4)

    ax = axes[1, 1]
    w = 0.36
    mf1 = [eurlex["llm_arms"][k]["micro_f1"] for k, _, _ in arm_spec]
    tf1 = [eurlex["llm_arms"][k]["tail_f1"] for k, _, _ in arm_spec]
    b1 = ax.bar(x - w / 2, mf1, width=w, color="#0072B2", alpha=0.92, label="Micro-F1 (%)")
    b2 = ax.bar(x + w / 2, tf1, width=w, color="#56B4E9", alpha=0.92, label="Tail-F1 (<20% freq, %)")
    for b, v in zip(b1, mf1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#004C78")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in arm_spec], rotation=20, ha="right", fontsize=7.6)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max(max(mf1), max(tf1)) + 12)
    ax.set_title(f"(e) EUR-LEX Frozen-LLM 7-Arm (n={eurlex['n_llm_eval']})")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Col 2: DDXPlus (Western Clinical Medicine, NeurIPS 2022)
    if ddxplus is not None:
        ax = axes[0, 2]
        sc_d = ddxplus["zero_api_scaling"]
        ns_d = [p["n"] for p in sc_d]
        ax.plot(ns_d, [p["v4_cdm_osp"]["micro_f1"] for p in sc_d], "-o", color="#0072B2", lw=2.3, ms=5.5, label="ArchSkill v4 (CDM-SP+OSP)")
        ax.plot(ns_d, [p["v4_cdm_top2"]["micro_f1"] for p in sc_d], "--s", color="#56B4E9", lw=1.6, ms=4.5, label="ArchSkill v4 (Top-2, no OSP)")
        ax.plot(ns_d, [p["v2_eb_damr_4"]["micro_f1"] for p in sc_d], "-^", color="#E69F00", lw=1.8, ms=5.0, label="ArchSkill v2 (EB-DAMR-4)")
        ax.plot(ns_d, [p["case_rag_5_vote"]["micro_f1"] for p in sc_d], "--d", color="#009E73", lw=1.5, ms=4.5, label="Case-RAG-5 Vote (Full N)")
        ax.plot(ns_d, [p["knn_10"]["micro_f1"] for p in sc_d], ":x", color="#555555", lw=1.5, ms=5.0, label="kNN-10 (Full N)")
        ax.set_xscale("log")
        ax.set_xticks(ns_d)
        ax.set_xticklabels([f"{n//1000}K" if n >= 1000 else str(n) for n in ns_d])
        ax.set_xlabel("Training Stream Size N (log scale)")
        ax.set_ylabel("DDF1 / Micro-F1 (%)")
        ax.set_title("(c) DDXPlus (Western Clinical DDX) Scaling")
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.4)

        ax = axes[1, 2]
        sf1_d = [ddxplus["llm_arms"][k]["sample_f1"] for k, _, _ in arm_spec]
        tf1_d = [ddxplus["llm_arms"][k]["tail_f1"] for k, _, _ in arm_spec]
        b1 = ax.bar(x - w / 2, sf1_d, width=w, color="#0072B2", alpha=0.92, label="DDF1 / Sample-F1 (%)")
        b2 = ax.bar(x + w / 2, tf1_d, width=w, color="#56B4E9", alpha=0.92, label="Tail-F1 (<20% freq, %)")
        for b, v in zip(b1, sf1_d):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#004C78")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in arm_spec], rotation=20, ha="right", fontsize=7.6)
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, max(max(sf1_d), max(tf1_d)) + 14)
        ax.set_title(f"(f) DDXPlus Frozen-LLM 7-Arm (n={ddxplus['n_llm_eval']})")
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.suptitle("Cross-Domain & Cross-Lingual Generalization Across Finance, Law, and Western Medicine (Zero Domain Hacks, λ=1.0, α=0.8)", fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_generalization.pdf")
    fig.savefig(out_dir / "fig4_generalization.png")
    plt.close(fig)


def append_generalization_latex(finer: dict, eurlex: dict, out_dir: Path, ddxplus: dict | None = None) -> None:
    tex_path = out_dir / "tables_v4_paper.tex"
    cur = tex_path.read_text(encoding="utf-8")
    f_c = finer["zero_api_scaling"][-1]["audit"]["cards"]
    e_c = eurlex["zero_api_scaling"][-1]["audit"]["cards"]
    if ddxplus is not None:
        d_c = ddxplus["zero_api_scaling"][-1]["audit"]["cards"]
        rows = [
            "",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Cross-Domain, Cross-Lingual Generalization on \\textsc{{FiNER-139}} (Finance, $12\\text{{K}} \\to {f_c}$ cards), \\textsc{{LexGLUE EUR-LEX}} (EU Law, $12\\text{{K}} \\to {e_c}$ cards), and \\textsc{{DDXPlus}} (Western Clinical DDX, $12\\text{{K}} \\to {d_c}$ cards) with frozen \\texttt{{DeepSeek-V4.1-Flash}} ($n={finer['n_llm_eval']}$ each).}}",
            "\\label{tab:generalization}",
            "\\small",
            "\\begin{tabular}{l r r r r r r r}",
            "\\toprule",
            " & \\multicolumn{2}{c}{\\textsc{FiNER-139} (Finance)} & \\multicolumn{2}{c}{\\textsc{EUR-LEX} (Law)} & \\multicolumn{3}{c}{\\textsc{DDXPlus} (Western Clinical)} \\\\",
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-8}",
            "Method & Acc@1 & R@2 & Micro-F1 & Tail-F1 & Micro-F1 & Sample-F1 & Tail-F1 \\\\",
            "\\midrule",
        ]
    else:
        rows = [
            "",
            "\\begin{table}[t]",
            "\\centering",
            f"\\caption{{Cross-Domain, Cross-Lingual Generalization on \\textsc{{FiNER-139}} ($12\\text{{K}} \\to {f_c}$ cards) and \\textsc{{LexGLUE EUR-LEX}} ($12\\text{{K}} \\to {e_c}$ cards) with frozen \\texttt{{DeepSeek-V4.1-Flash}} ($n={finer['n_llm_eval']}$ each).}}",
            "\\label{tab:generalization}",
            "\\small",
            "\\begin{tabular}{l r r r r r}",
            "\\toprule",
            " & \\multicolumn{2}{c}{\\textsc{FiNER-139} (Finance)} & \\multicolumn{3}{c}{\\textsc{LexGLUE EUR-LEX} (Law)} \\\\",
            "\\cmidrule(lr){2-3} \\cmidrule(lr){4-6}",
            "Method & Pass@1 Acc & Macro-F1 & Micro-F1 & Sample-F1 & Tail-F1 \\\\",
            "\\midrule",
        ]
    for arm, lbl in (
        ("zero_shot", "Zero-Shot LLM"),
        ("faithful_ace", "Faithful ACE (ICLR 2026)"),
        ("reasoning_bank", "ReasoningBank (2025)"),
        ("expel", "ExpeL (AAAI 2024)"),
        ("case_rag_5", "Case-RAG-5 (12K raw cases)"),
        ("archskill_v2", "ArchSkill v2 (EB-DAMR-4)"),
        ("archskill_v4", "\\textbf{ArchSkill v4 (RSME)}"),
    ):
        fm = finer["llm_arms"][arm]
        em = eurlex["llm_arms"][arm]
        if ddxplus is not None:
            dm = ddxplus["llm_arms"][arm]
            if arm == "archskill_v4":
                rows.append(
                    f"{lbl} & \\textbf{{{fm['acc@1']:.2f}}} & \\textbf{{{fm['recall@2']:.2f}}} & "
                    f"\\textbf{{{em['micro_f1']:.2f}}} & \\textbf{{{em['tail_f1']:.2f}}} & "
                    f"\\textbf{{{dm['micro_f1']:.2f}}} & \\textbf{{{dm['sample_f1']:.2f}}} & \\textbf{{{dm['tail_f1']:.2f}}} \\\\"
                )
            else:
                rows.append(
                    f"{lbl} & {fm['acc@1']:.2f} & {fm['recall@2']:.2f} & "
                    f"{em['micro_f1']:.2f} & {em['tail_f1']:.2f} & "
                    f"{dm['micro_f1']:.2f} & {dm['sample_f1']:.2f} & {dm['tail_f1']:.2f} \\\\"
                )
        else:
            if arm == "archskill_v4":
                rows.append(
                    f"{lbl} & \\textbf{{{fm['acc@1']:.2f}}} & \\textbf{{{fm['macro_f1']:.2f}}} & "
                    f"\\textbf{{{em['micro_f1']:.2f}}} & \\textbf{{{em['sample_f1']:.2f}}} & \\textbf{{{em['tail_f1']:.2f}}} \\\\"
                )
            else:
                rows.append(
                    f"{lbl} & {fm['acc@1']:.2f} & {fm['macro_f1']:.2f} & "
                    f"{em['micro_f1']:.2f} & {em['sample_f1']:.2f} & {em['tail_f1']:.2f} \\\\"
                )
    rows += ["\\bottomrule", "\\end{tabular}", "\\end{table*}" if ddxplus is not None else "\\end{table}", ""]
    tex_path.write_text(cur + "\n".join(rows), encoding="utf-8")


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v4_0 = _read(V4_ROOT / "v4_0_zero_api" / "summary_v4_0.json")
    v4_1 = _read(V4_ROOT / "v4_1_llm" / "summary_v4_1.json")
    v4_ptm = _read(V4_ROOT / "v4_1_llm" / "summary_v4_1_ptm.json")
    pt_tr = _read(V4_ROOT / "v4_2_judge_transfer" / "puretext_transfer_v4.json")
    bt = _read(V4_ROOT / "v4_3_canonical_blind_test" / "summary_blind_test.json")

    make_fig1_scaling(v4_0, OUT_DIR)
    make_fig2_blind_test(bt, OUT_DIR)
    make_fig3_transfer(pt_tr, OUT_DIR)
    make_latex_tables(bt, v4_1, v4_ptm, pt_tr, OUT_DIR)

    gen_f = V4_ROOT / "v4_4_generalization" / "finer" / "summary_generalization.json"
    gen_e = V4_ROOT / "v4_4_generalization" / "eurlex" / "summary_generalization.json"
    gen_d = V4_ROOT / "v4_4_generalization" / "ddxplus" / "summary_generalization.json"
    if gen_f.exists() and gen_e.exists():
        finer_d = _read(gen_f)
        eurlex_d = _read(gen_e)
        ddx_d = _read(gen_d) if gen_d.exists() else None
        make_fig4_generalization(finer_d, eurlex_d, OUT_DIR, ddxplus=ddx_d)
        append_generalization_latex(finer_d, eurlex_d, OUT_DIR, ddxplus=ddx_d)

    print("Generated publication figures & LaTeX tables in:", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*")):
        print(f"  {p.stat().st_size:8d} B  {p.name}")


if __name__ == "__main__":
    main()
