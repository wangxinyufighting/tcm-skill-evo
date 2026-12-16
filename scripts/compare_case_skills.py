"""Compare complete, already frozen rankings. Never fit, rerank, or select a test winner."""
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, average, load, metric_rows
from tcm_evo.io import atomic_text, digest, read_json, save_json

ENDPOINTS = ("row_p5", "sdpr_p5", "row_p20", "sdpr_p20", "row_tail5")


def match(path, rows):
    blob = read_json(path)
    if blob["split"] != rows[0].split:
        raise ValueError(f"different split in {path}")
    for attr in ("key", "group"):
        keys = [getattr(c, attr) for c in rows]
        if (digest([(c.cid, k) for c, k in zip(rows, keys)]) == blob["cases"]
                and set(blob["rankings"]) == set(keys)):
            return {c.key: blob["rankings"][k] for c, k in zip(rows, keys)}
    raise ValueError(f"case alignment failed for {path}")


def paired_ci(groups, delta, *, repeats=10000, seed=42):
    """Paired cluster bootstrap on fixed scored rows, proportional to original row counts."""
    _, indices, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    n = len(sizes)
    sums = np.zeros((n, delta.shape[1]), dtype=float)
    np.add.at(sums, indices, delta)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, repeats, 128):
        draws = rng.integers(0, n, size=(min(128, repeats-start), n))
        counts = np.vstack([np.bincount(draw, minlength=n) for draw in draws])
        means.append((counts @ sums) / (counts @ sizes[:, None]))
    return np.percentile(np.concatenate(means), [2.5, 97.5], axis=0).T


def compare(rows, rankings, audit, train, primary, repeats):
    if any(c.split != "train" for c in train):
        raise ValueError("head and seen inputs must be defined from training rows")
    head = [h for h, _ in Counter(h for c in train for h in c.herbs).most_common(20)]
    seen, ambiguous = set(audit["seen_text"]), set(audit["ambiguous"])
    known = {c.group for c in train}
    names = re.compile("|".join(re.escape(h) for h in train[0].vocabulary if len(h) >= 2))
    subsets = {"all": list(range(len(rows))),
               "unambiguous": [i for i, c in enumerate(rows) if c.cid not in ambiguous],
               "novel_text": [i for i, c in enumerate(rows) if c.cid not in seen],
               "novel_symptoms": [i for i, c in enumerate(rows) if c.group not in known],
               "no_herb_mention": [i for i, c in enumerate(rows) if not names.pattern or not names.search(c.text)],
               "clean_novel": [i for i, c in enumerate(rows) if c.cid not in seen and c.cid not in ambiguous
                               and (not names.pattern or not names.search(c.text))],
               "short": [i for i, c in enumerate(rows) if len(c.text) < 9],
               "long": [i for i, c in enumerate(rows) if len(c.text) >= 40],
               "single": [i for i, c in enumerate(rows) if len(c.cues) == 1],
               "multi": [i for i, c in enumerate(rows) if len(c.cues) > 1]}
    metrics, paired = {}, {}
    for name, rank in rankings.items():
        scores = metric_rows(rows, rank, head=head, extended=True)
        metrics[name] = {sub: average([scores[i] for i in ids]) for sub, ids in subsets.items() if ids}
        paired[name] = np.array([[score[k] for k in ENDPOINTS] for score in scores])
    keys = [c.group for c in rows]
    others = [name for name in rankings if name != primary]
    delta = np.hstack([paired[primary] - paired[name] for name in others])
    intervals = paired_ci(keys, delta, repeats=repeats)
    results = {name: {k: {"delta": metrics[primary]["all"][k] - metrics[name]["all"][k],
                          "ci95": intervals[i*len(ENDPOINTS) + j].tolist()} for j, k in enumerate(ENDPOINTS)}
               for i, name in enumerate(others)}
    return {"split": rows[0].split, "primary": primary, "n_groups": len(set(keys)), "bootstrap": repeats,
            "n": {name: len(ids) for name, ids in subsets.items()}, "metrics": metrics, "differences": results}


def report(summary):
    primary = summary["primary"]
    lines = [f"# {summary['split']} · {primary}", "",
             f"{summary['n']['all']} 行，{summary['n_groups']} 个症状组。分数为百分数，差值为百分点。",
             (f"差值为 {primary} 减对照，按症状组配对重采样 {summary['bootstrap']} 次，报告双侧 95% 区间。"
             "区间未经多重比较校正。SDPR 列使用作者的多参考计分。尾部排除训练频次最高的 20 个标签。"), "",
             "| 方法 | 逐行 P@5 | 逐行 P@20 | SDPR P@5 | SDPR P@20 | 尾部 P@5 | 未见原文 P@5 | 逐行 P@5 差值与区间 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, metrics in summary["metrics"].items():
        columns = ("row_p5", "row_p20", "sdpr_p5", "sdpr_p20", "row_tail5")
        values = [metrics["all"][k] for k in columns] + [metrics["novel_text"]["row_p5"]]
        diff = "—"
        if name != primary:
            result = summary["differences"][name]["row_p5"]
            lo, hi = result["ci95"]
            diff = f"{100*result['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
        lines.append("| " + name + " | " + " | ".join(f"{v*100:.2f}" for v in values) + f" | {diff} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--arm", action="append", required=True, help="name=directory with predictions.json")
    p.add_argument("--primary", required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    args = p.parse_args()
    paths = {k: Path(v) / "predictions.json" for k, v in (s.split("=", 1) for s in args.arm)}
    if len(paths) != len(args.arm) or len(paths) < 2 or args.primary not in paths:
        p.error("use unique arm names, include the primary and one or more comparisons")
    audit = read_json(args.texts / "audit.json")
    for split in ("train", args.split):
        path = args.data / f"{split}_id.txt"
        if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != audit["sha256"][path.name]:
            raise ValueError("SDPR source changed since alignment")
    rows = load(args.data, args.split, args.texts)
    rankings = {name: match(path, rows) for name, path in paths.items()}
    train = load(args.data, "train", args.texts)
    summary = compare(rows, rankings, audit[args.split], train, args.primary, args.bootstrap)
    summary["sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    save_json(args.out / "comparison.json", summary)
    atomic_text(args.out / "comparison.md", report(summary))
    print(report(summary))


if __name__ == "__main__":
    main()
