from __future__ import annotations

import argparse
from pathlib import Path

from ..io import atomic_text, read_json, save_json
from .metrics import paired_bootstrap

COLUMNS = [("p@5", "P@5"), ("r@5", "R@5"), ("f1@5", "F1@5"), ("f1@1", "F1@1"),
           ("ndcg@5", "NDCG@5"), ("soft_f1", "Soft-F1"),
           ("cat_f1", "Cat-F1"), ("safety", "Safety"), ("set_f1@3", "Set-F1@3"),
           ("multi_ref_f1", "Multi-Ref F1")]


def _escape(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "&": r"\&", "%": r"\%",
                    "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$", "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in text)


def _load_result(path: str) -> tuple[str, dict]:
    root = Path(path)
    result = read_json(root / "results.json" if root.is_dir() else root)
    if "library_hash" not in result:
        raise ValueError(f"{path}: paper tables require frozen evaluation results, not training metrics")
    return root.name, result


def latex_table(results: list[tuple[str, dict]], subset: str = "all") -> str:
    lines = [r"\begin{tabular}{l" + "r" * len(COLUMNS) + "}", r"\hline",
             "Method & " + " & ".join(_escape(title) for _, title in COLUMNS) + r" \\", r"\hline"]
    for label, result in results:
        summary = result["summary"].get(subset, {"n": 0})
        values = [f"{summary[key]:.4f}" if key in summary else "--" for key, _ in COLUMNS]
        name = label + (" [MOCK]" if result.get("mock") else "")
        lines.append(_escape(name) + " & " + " & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def export_paper(results, out_dir, *, ablations=(), train_runs=(), bootstrap_samples=2000, seed=42):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [_load_result(path) for path in results]
    if not loaded:
        raise ValueError("at least one frozen evaluation result is required")
    for subset in ("all", "test_unseen", "test_rich", "test_ambiguous"):
        atomic_text(out / f"main_{subset}.tex", latex_table(loaded, subset))
    if ablations:
        atomic_text(out / "ablations.tex", latex_table([_load_result(path) for path in ablations]))
    comparisons = []
    control_name, control = loaded[0]
    for name, result in loaded[1:]:
        for metric, _ in COLUMNS:
            left = {row["cid"]: row["metrics"][metric] for row in result["cases"]}
            right = {row["cid"]: row["metrics"][metric] for row in control["cases"]}
            comparisons.append({"method": name, "control": control_name, "metric": metric,
                                **paired_bootstrap(left, right, samples=bootstrap_samples, seed=seed)})
    save_json(out / "paired_bootstrap.json", comparisons)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, metric, label in zip(axes, ("jaccard_distance", "principle_entropy", "best_of_n"),
                                  ("1 - Jaccard", "Principle entropy", "Best-of-N F1")):
        axis.bar(range(len(loaded)), [r["summary"]["all"].get(metric, 0) for _, r in loaded], color="#3988a3")
        axis.set_xticks(range(len(loaded)), [name for name, _ in loaded], rotation=25, ha="right")
        axis.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(out / "diversity.png", dpi=180)
    plt.close(fig)
    if train_runs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for run in train_runs:
            root = Path(run)
            checkpoints = sorted((root / "validation").glob("step_*/results.json"))
            if checkpoints:
                steps = [int(p.parent.name.split("_")[1]) for p in checkpoints]
                scores = [read_json(p)["summary"]["all"]["f1@1"] for p in checkpoints]
                axes[0].plot(steps, scores, marker=".", label=root.name)
            state = read_json(root / "state.json")
            axes[1].plot(range(1, len(state["results"]) + 1),
                         [row["n_skills"] for row in state["results"]], label=root.name)
        axes[0].set_ylabel("Frozen validation F1@1")
        axes[1].set_ylabel("Active skills")
        for axis in axes:
            axis.set_xlabel("Revealed training cases")
            if axis.lines:
                axis.legend()
        fig.tight_layout()
        fig.savefig(out / "learning_curve.png", dpi=180)
        plt.close(fig)
    save_json(out / "manifest.json", {"evaluations": list(results), "ablations": list(ablations),
        "train_runs": list(train_runs), "mock_present": any(r.get("mock") for _, r in loaded),
        "bootstrap_samples": bootstrap_samples, "seed": seed,
        "notes": ["Safety measures only configured incompatibility pairs, not clinical safety.",
                  "NDCG uses reference herb order as a proxy, not verified monarch/minister annotations.",
                  "Empty subsets are reported as --, not as zero.",
                  "Mock results verify plumbing only and must not be reported as research performance."]})


def paper_main(argv=None):
    parser = argparse.ArgumentParser(description="Export frozen metrics to paper tables and figures")
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--ablations", nargs="*", default=[])
    parser.add_argument("--train_runs", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    export_paper(args.results, args.out, ablations=args.ablations, train_runs=args.train_runs,
                 bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    print(f"Wrote paper artifacts to {args.out}")
