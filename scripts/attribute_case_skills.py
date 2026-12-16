"""On validation, cross the early and final programs with early and final evidence."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from compare_case_skills import match, paired_ci
from credit_case_skills import STATIC
from eval_case_skills import draft_input, freeze, replay

from tcm_evo.caseskills import credit
from tcm_evo.caseskills.benchmark import DEFAULT_DATA, load, publish
from tcm_evo.caseskills.evolve import stream_order, windows
from tcm_evo.io import atomic_text, digest, directory_lock, read_json, save_json


def plan(exp, validation, train, root, report):
    locked = read_json(report / "selection.json")
    skill = locked["library"]["program"]
    edits = locked["library"]["rules"]
    if digest(read_json(exp / "practice/state.json")) != locked["development"]["v8"]["state_sha256"]:
        raise ValueError("this decomposition is for the selected V8 study")
    study = read_json(report / "routed_growth.json")
    if digest(study) != digest(read_json(exp / "routed/state.json")):
        raise ValueError("different routed run")
    first_route = study["proposed"][0]
    if first_route != study["history"][-1]["selected"]["rank"]:
        raise ValueError("the routed winner was not the first proposal")
    drafts = draft_input(exp / "text_llm/valid/bare/predictions.json", validation)
    queries = list({r.key: r for r in validation}.values())
    batches = list(windows(stream_order(train, 42), 64, 2048))
    stream = [c for batch in batches for c in batch]
    first, paths = None, {}
    for n, book, program, rules in replay(train, exp / "practice"):
        if first is None:
            first = program
        if n not in (2112, 6208, 12352, 16448, 21755):
            continue
        current = freeze(book, program, validation, drafts, ["agent", "smoothed"], rules=rules)
        arms = {"observed": current["agent"], "static": current["smoothed"],
                "early": freeze(book, first, validation, drafts, ["agent"], rules={})["agent"],
                "late": freeze(book, skill, validation, drafts, ["agent"], rules=edits)["agent"]}
        if n >= 12352:
            env = credit.signals(book, stream[:n], queries, program, drafts)
            arms["routed"] = credit.rank(book, {"rank": first_route}, env, queries, drafts)
            arms["fixed"] = credit.rank(book, STATIC, env, queries, drafts)
        paths[n] = {}
        for name, rank in arms.items():
            path = root / str(n) / name
            publish(path, validation, rank, score=False, checkpoint=n, application=name)
            paths[n][name] = path / "predictions.json"
        print(n, list(arms), flush=True)
    return paths


def precision(rows, ranks):
    return np.array([len(set(ranks[c.key][:5]) & set(c.herbs))/5 for c in rows])


def analyze(rows, paths, exp):
    if any(c.split != "valid" for c in rows):
        raise ValueError("retrospective attribution only uses validation")
    values = {}
    for n, dirs in paths.items():
        arms = {name: match(path, rows) for name, path in dirs.items()}
        saved = "agent" if n == 21755 else f"agent_{n}"
        if arms["observed"] != match(exp / "v8/valid" / saved / "predictions.json", rows):
            raise ValueError("deployment curve differs")
        if n == 21755:
            for name, arm in (("routed", "credit"), ("fixed", "fixed")):
                if arms[name] != match(exp / "routed/valid" / arm / "predictions.json", rows):
                    raise ValueError("credit curve differs")
        values[n] = {name: precision(rows, rank) for name, rank in arms.items()}
    return decompose(rows, values)


def decompose(rows, values):
    a, b = values[2112], values[21755]
    if not np.array_equal(a["early"], a["observed"]) or not np.array_equal(b["late"], b["observed"]):
        raise ValueError("incorrect endpoints")
    deltas = {"total": b["late"]-a["early"], "evidence_first": b["early"]-a["early"],
              "evidence_last": b["late"]-a["late"], "program_early": a["late"]-a["early"],
              "program_late": b["late"]-b["early"], "program_vs_static": b["late"]-b["static"],
              "routed_accumulation": b["routed"]-values[12352]["routed"],
              "routed_vs_fixed": b["routed"]-b["fixed"]}
    deltas["mean_evidence"] = .5*(deltas["evidence_first"]+deltas["evidence_last"])
    deltas["mean_program"] = .5*(deltas["program_early"]+deltas["program_late"])
    deltas["interaction"] = deltas["program_late"]-deltas["program_early"]
    if not np.allclose(deltas["mean_evidence"]+deltas["mean_program"], deltas["total"]):
        raise ValueError("non-additive attribution")
    ci = paired_ci([c.group for c in rows], np.column_stack(list(deltas.values())))
    return {"split": "valid", "rows": len(rows), "bootstrap": 10000, "unit": "ordered symptom group",
            "curve": {n: {k: float(v.mean()) for k, v in scores.items()} for n, scores in values.items()},
            "effects": {key: {"delta": float(x.mean()), "ci95": interval.tolist()}
                        for (key, x), interval in zip(deltas.items(), ci, strict=True)}}


def render(summary):
    lines = ["# 证据积累与程序变化", "",
             "同一批验证集上的逐行 P@5，单位为百分数。每列共用同一份原文草稿。",
             ("每行只改变训练证据簿的时间点。同期列使用当时最新程序。早期列固定 2,112 例的程序和术语表，"
             "末期列固定 21,755 例的程序和术语表。静态列使用 smoothed。分流列固定 12,352 例后产生的首条分流规则，"
             "首次通过两窗检验是在 16,448 例。固定列使用相同的重叠核算工具和开发期手工公式。"
             "早期使用末期技能只是回顾性对照，不能计作在线预测。"), "",
             "| 累计已揭晓 | 同期 | 早期 | 末期 | 静态 | 分流 | 固定 |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for n, row in summary["curve"].items():
        vals = [f"{row[k]*100:.2f}" if k in row else "—"
                for k in ("observed", "early", "late", "static", "routed", "fixed")]
        lines.append(f"| {n:,} | " + " | ".join(vals) + " |")
    lines.extend(["", ("端点分解对两种变化顺序等权，差值单位为百分点。区间按有序症状组配对重采样 10,000 次。"
                  "误报和漏报簿来自历史真实首选，未在反事实程序下重学。分解只能描述已生成的这段轨迹。"), "",
                  "| 对比 | 差值 | 95% 区间 |", "|---|---:|---:|"])
    labels = ("同期总变化", "固定早期程序时增加证据", "固定末期程序时增加证据", "固定早期证据时更换程序",
              "固定末期证据时更换程序", "末期相对静态对照", "固定分流规则时增加证据", "分流相对同工具的固定公式",
              "两种顺序平均的证据贡献", "两种顺序平均的程序贡献", "末期与早期的程序收益差")
    for name, item in zip(labels, summary["effects"].values(), strict=True):
        low, high = item["ci95"]
        lines.append(f"| {name} | {100*item['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", type=Path, default=Path("runs/exp"))
    p.add_argument("--report", type=Path, default=Path("docs/case_skills"))
    args = p.parse_args()
    train, val = [load(DEFAULT_DATA, s, args.exp / "inputs") for s in ("train", "valid")]
    root = args.exp / "attribution"
    with directory_lock(root):
        paths = plan(args.exp, val, train, root, args.report)
        result = analyze(val, paths, args.exp)
        save_json(args.report / "attribution.json", result)
        atomic_text(args.report / "attribution.md", render(result))
        print(render(result))
