"""Summarize growth, measuring the actual pre-reveal choice separately from the winner."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.caseskills.benchmark import DEFAULT_DATA, average, load, metric_rows
from tcm_evo.caseskills.evolve import settings, stream_order, windows
from tcm_evo.io import atomic_text, digest, read_json, save_json


def deployed(artifact, previous):
    if previous.get("practised"):
        return artifact["attempts"][artifact["practice"].index(previous["practised"])]
    if previous.get("repair"):
        return artifact["shadows"][artifact["repairs"].index(previous["repair"])]
    return artifact["arms"][0]


def summarize(train, run, evaluation):
    state = read_json(run / "state.json")
    cfg = state["config"]
    protocol = cfg["protocol"]
    if cfg != settings(train, cfg["seed"], cfg["cold"], cfg["size"], cfg["drafts"],
                       protocol == 2, protocol >= 3, protocol >= 4, protocol == 5,
                       protocol >= 6, protocol >= 7, protocol == 8):
        raise ValueError("different training inputs or protocol")
    batches = windows(stream_order(train, cfg["seed"]), cfg["cold"], cfg["size"])
    previous, curve, unique_drafts = {}, [], set()
    for i, (batch, item) in enumerate(zip(batches, state["history"], strict=True)):
        artifact = read_json(run / "rollouts" / f"{i:03d}.json")
        if (item["rollout"] != digest(artifact)
                or artifact["plan"] != [{"cid": r.cid, "key": r.key} for r in batch]):
            raise ValueError("invalid pre-reveal artifact")
        if i > 1 and previous["skill"] != artifact["candidates"][0]:
            raise ValueError("different incumbent")
        predicted = deployed(artifact, previous)
        baseline = artifact["arms"][0]
        if item["reveal"] != digest([(r.cid, r.herbs) for r in batch]):
            raise ValueError("different labels")
        unique_drafts.update(artifact["drafts"])
        gains = Counter()
        changed = 0
        for c in batch:
            a, b = set(predicted[c.key][:5]), set(baseline[c.key][:5])
            if a != b:
                changed += 1
                gold = set(c.herbs)
                delta = len(a & gold) - len(b & gold)
                gains["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
        stats = average(metric_rows(batch, predicted, ks=(5, 20)))
        step = item["step"]
        path = evaluation / "valid" / ("agent" if step == len(train) else f"agent_{step}") / "scores.json"
        validation = read_json(path) if i else None
        curve.append({"step": step, "size": len(batch), "pre_reveal": stats["row_p5"],
                      "without_repair": item["scores"][0]["row_p5"], "changes": changed,
                      "win": gains["win"], "loss": gains["loss"], "tie": gains["tie"],
                      "new_base_chosen": item["winner"] != 0,
                      "active_edits": len(artifact.get("terminology", {})),
                      "validation": validation["row_p5"] if validation else None,
                      "sdpr_validation": validation["sdpr_p5"] if validation else None})
        previous = item
    library = read_json(evaluation / "valid/summary.json")
    expected = dict(previous["skill"])
    repair = previous.get("practised") or previous.get("repair")
    if repair:
        expected["repair"] = repair
    if library["program"] != expected or library["step"] != len(train):
        raise ValueError("different terminal procedure")
    return {"config": cfg, "state_sha256": digest(state), "curve": curve, "drafted": len(unique_drafts),
            "online_row_p5": sum(r["pre_reveal"]*r["size"] for r in curve)/len(train),
            "training": {"proposed": sum(item["proposed"] for item in state["history"]),
                         "adopted": sum(row["new_base_chosen"] for row in curve),
                         "edits": len(state.get("rules", {})), "repairs": len(state.get("proposed_repairs", [])),
                         "refinements": len(state.get("practice", {}).get("proposed_repairs", []))},
            "frozen": library}


def report(data):
    lines = ["# 逐窗学习记录", "",
             ("在线列用揭晓前保存的首选程序。若上一轮已通过纠错检验，就用本轮预存的这条纠错排名。"
             "不使用本轮揭晓后才选出的胜者。胜负只统计改变了前五集合的行，比较同一主程序开关当时采用的纠错。"),
             "", ("验证列用窗末更新后的证据和胜出的技能，评估同一个开发集。"
             "训练多数病例无草稿，验证全部提供草稿。两列面对的病例和信息量不同。数字为百分数。"), "",
             "| 累计病例 | 本窗行数 | 在线逐行 P@5 | 本窗纠错胜 / 负 / 平 | 验证逐行 P@5 | 验证 SDPR P@5 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for r in data["curve"]:
        fields = ["—" if r[k] is None else f"{100*r[k]:.2f}" for k in ("validation", "sdpr_validation")]
        lines.append(f"| {r['step']:,} | {r['size']:,} | {100*r['pre_reveal']:.2f} | "
                     f"{r['win']} / {r['loss']} / {r['tie']} | {fields[0]} | {fields[1]} |")
    lines.extend(["", (f"在线按行加权 P@5 为 {100*data['online_row_p5']:.2f}%。"
                  f"训练抽取 {data['drafted']} 个不同输入生成额外草稿。"
                  "本记录不涉及测试集。完整程序与计数保存在同目录的 JSON 文件。")])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary = summarize(load(args.data, "train", args.texts), args.run, args.eval)
    save_json(args.out / "growth.json", summary)
    atomic_text(args.out / "growth.md", report(summary))
    print(report(summary))


if __name__ == "__main__":
    main()
