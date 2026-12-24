"""Post-hoc checks on sealed S3.1 results and matched numeric predictions. No network."""

from __future__ import annotations

import argparse
import itertools
from collections import Counter

import _bootstrap  # noqa: F401
import compare_s3_1_policies as policy
import replay_s3_1_routes as replay
import run_scaling_s3_1_llm as base

# isort: split
import numpy as np

from rskill.s2 import engine
from rskill.s3.archskill_v3_llm import check_rows, digest, read, score

KEYS = base.KEYS
OUT = replay.OUT
DOCS = set(base.TIERS["tier1"])


def paired(a, b):
    """Both arrays must be in percentage points and in identical case order."""
    if a.shape != b.shape or not len(a) or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("Expected aligned nonempty sets of three scores")
    result = {}
    for key, aa, bb in zip(KEYS, a.T, b.T, strict=True):
        boot = base.s2.paired_bootstrap(aa, bb, n_boot=5000, seed=42)
        result[key] = {"delta": float((aa - bb).mean()), "ci": [boot["lo"], boot["hi"]], "p": boot["p"]}
    for r, p in zip(result.values(), base.s2.holm_adjust([x["p"] for x in result.values()]), strict=True):
        r["holm3"] = p
    return result


def doctor_check(diffs, docs):
    """Equal-weight physician means, exact sign flips, and case-weighted deletion ranges."""
    labels = np.array(docs)
    names = sorted(set(docs))
    if len(labels) != len(diffs) or not 2 <= len(names) <= 10:
        raise ValueError("Expected 2 to 10 groups aligned with scores")
    means = np.array([diffs[labels == doc].mean(axis=0) for doc in names])
    dropped = np.array([diffs[labels != doc].mean(axis=0) for doc in names])
    signs = np.array(list(itertools.product((-1, 1), repeat=len(names))))
    p = (np.abs(signs @ means) >= np.abs(means.sum(axis=0)) - 1.0e-10).mean(axis=0)
    return {
        "doctors": len(names),
        "assignments": len(signs),
        "p": p.tolist(),
        "holm3": base.s2.holm_adjust(p),
        "macro": means.mean(axis=0).tolist(),
        "positive": (means > 0).sum(axis=0).tolist(),
        "delete_min": dropped.min(axis=0).tolist(),
        "delete_max": dropped.max(axis=0).tolist(),
    }


def load_original(tier):
    folder = base.OUT / tier
    gate = read(folder / "gate.json")
    if (
        digest(read(base.OUT / "protocol.json")) != replay.SOURCE
        or gate != read(base.OUT / "summary_s3_1.json")["tiers"][tier]
    ):
        raise ValueError("Inconsistent archive")
    rows = engine.read_jsonl(folder / "paired_scores.jsonl")
    pred = engine.read_jsonl(folder / "predictions.jsonl")
    ids = [r["case_id"] for r in pred]
    if (
        base.verify_seal(tier, ids) != pred
        or [digest(cid) for cid in ids] != [r["cid_hash"] for r in rows]
        or gate["sealed"] != read(folder / "sealed.json")
    ):
        raise ValueError("Unmatched sealed scores")
    archived = []
    checks = {}
    for flow in base.TIERS[tier]:
        old = base.basefile(tier, flow)
        if engine.sha256_file(old) != gate["v2_sha256"][flow]:
            raise ValueError("S2 predictions changed")
        archived.extend(engine.read_jsonl(old))
        checks[flow] = base.audit_flow(tier, flow, gate["flows"][flow], base.load_lock(base.LOCK)[0])
    s2 = {r["case_id"]: r for r in archived}
    if len(s2) != len(ids) or len(s2) != len(archived) or set(s2) != set(ids):
        raise ValueError("Incomplete paired reference")
    if [s2[cid]["doctor_id"] for cid in ids] != [r["doc"] for r in rows]:
        raise ValueError("Incorrect doctor identity")
    edits = np.array([any(v[1] for v in r["versions"]) for r in pred])
    exposed = {row["cid_hash"] for row, hit in zip(rows, edits, strict=True) if hit}
    if exposed != {x for audit in checks.values() for x in audit["case_hashes"]}:
        raise ValueError("Edit coverage verification failed")
    return rows, edits, archived, checks


def slice_stats(rows, edits, mask):
    if not mask.any():
        raise ValueError("Empty subset")
    v3, v2 = [np.array([row[k] for row in rows], dtype=float)[mask] * 100 for k in ("v3", "v2")]
    docs = np.array([row["doc"] for row in rows])[mask]
    hit = edits[mask]
    diff = v3 - v2
    return {
        "n": len(docs),
        "hits": int(hit.sum()),
        "hit_by_doctor": dict(Counter(docs[hit].tolist())),
        "paired": paired(v3, v2),
        "physician": doctor_check(diff, docs),
        "hit_contribution": (diff[hit].sum(axis=0) / len(docs)).tolist(),
        "other_contribution": (diff[~hit].sum(axis=0) / len(docs)).tolist(),
    }


def tier1_routes(scores, hits, v2):
    """Classify changes only when S2 and S3.1 share the same library policy."""
    routes = {}
    for flow in base.TIERS["tier1"]:
        manifest = read(OUT / "routes" / f"{flow}.json")
        if manifest["inputs"]["protocol"] != replay.SOURCE or manifest["route_digest"] != digest(
            manifest["routes"]
        ):
            raise ValueError("Unverified Tier 1 routes")
        routes.update({r["cid_hash"]: r for r in manifest["routes"]})
    baseline = {digest(p["case_id"]): [int(x.removeprefix("U")) for x in p["route_card_ids"]] for p in v2}
    groups = []
    for row in scores:
        cid = row["cid_hash"]
        if baseline[cid] != routes[cid]["unadapted_uids"]:
            raise ValueError("Cannot match Tier 1 library identities")
        uids = routes[cid]["uids"]
        if uids[0] != baseline[cid][0]:
            groups.append("primary")
        else:
            groups.append("secondary" if uids[1] != baseline[cid][1] else "same")
    a, b = [np.array([r[k] for r in scores]) * 100 for k in ("v3", "v2")]
    result = {}
    for g in sorted(set(groups)):
        mask = np.array(groups) == g
        result[g] = {
            "n": int(mask.sum()),
            "hits": int(hits[mask].sum()),
            "delta": (a[mask] - b[mask]).mean(axis=0).tolist(),
            "contribution": ((a[mask] - b[mask]).sum(axis=0) / len(groups)).tolist(),
        }
    return result


def split_window(revisions, threshold):
    """Retrospective consistency, not a prospective selection rule."""
    histories = [r["gate_history"] for r in revisions if len(r["gate_history"]) == 8]
    first = np.array([sum(g["delta_nc"] for g in h[:4]) / 4 for h in histories])
    last = np.array([sum(g["delta_nc"] for g in h[4:]) / 4 for h in histories])
    selected = first >= threshold
    return {
        "complete": len(histories),
        "pass_first": int(selected.sum()),
        "pass_last": int((last >= threshold).sum()),
        "pass_both": int((selected & (last >= threshold)).sum()),
        "mean_first_passing_pp": float(first[selected].mean() * 100) if selected.any() else None,
        "mean_later_given_first_pp": float(last[selected].mean() * 100) if selected.any() else None,
        "different_blocks": sum(h[3]["prefix"] != h[4]["prefix"] for h in histories),
    }


def sensitivity():
    result = {}
    seen = set()
    requests = engine.read_jsonl(base.OUT / "requests.jsonl")
    for tier in base.TIERS:
        rows, hits, ref, audit = load_original(tier)
        stats = slice_stats(rows, hits, np.ones(len(rows), dtype=bool))
        original = read(base.OUT / tier / "gate.json")["paired"]
        for k, v in stats["paired"].items():
            if (
                abs(v["delta"] - original[k]["delta"]) > 1.0e-9
                or v["holm3"] != original[k]["bootstrap"]["p_holm"]
            ):
                raise ValueError("Could not reproduce original paired results")
        if tier == "tier1":
            stats["routes"] = tier1_routes(rows, hits, ref)
        if tier == "tier2":
            result["no_overlap"] = slice_stats(
                rows, hits, np.array([r["cid_hash"] not in seen for r in rows])
            )
            result["other_doctors"] = slice_stats(rows, hits, np.array([r["doc"] not in DOCS for r in rows]))
            exposed_docs = set(stats["hit_by_doctor"])
            result["no_exposed_doctor"] = slice_stats(
                rows, hits, np.array([r["doc"] not in exposed_docs for r in rows])
            )
        seen.update(r["cid_hash"] for r in rows)
        readers = [r for r in requests if r["ok"] and r["stage"] == f"{tier}_reader"]
        if len(readers) != len(rows):
            raise ValueError("Unmatched reader usage")
        stats["prompt_tokens"] = [
            float(np.mean([r["prompt_tokens"] for r in ref])),
            float(np.mean([r["usage"]["prompt_tokens"] for r in readers])),
        ]
        stats["active_cards"] = [
            [
                read(engine.S2_OUT / "meta" / f"{tier}_{f.lower()}_fast.json")["steps"][
                    "1800" if tier == "tier1" else "18000"
                ]["archskill_v2_audit"]["n_cards"]
                for f in base.TIERS[tier]
            ],
            [read(base.OUT / tier / f / "summary.json")["cards"] for f in base.TIERS[tier]],
        ]
        stats["verified_blocks"] = sum(a["blocks"] for a in audit.values())
        revisions = [r for flow in base.TIERS[tier] for r in read(base.OUT / tier / flow / "revisions.json")]
        accepted = [r for r in revisions if r["status"] == "accepted"]
        threshold = read(base.OUT / "protocol.json")["lock"]["config"]["gate_min_gain"]
        stats["halves"] = split_window(revisions, threshold)
        retained = []
        for r in accepted:
            gains = [x["delta_nc"] for x in r["gate_history"]]
            if len(gains) != 8:
                raise ValueError("Unverified decision")
            retained.append((sum(gains) - max(gains)) / 7 >= threshold)
        stats["accepted"] = len(accepted)
        stats["retained_without_best_pair"] = sum(retained)
        result[tier] = stats
    return result


def seal_check(path, receipt, ids):
    if (
        receipt["count"] != len(ids)
        or receipt["ids_sha256"] != digest(ids)
        or receipt["sha256"] != engine.sha256_file(path)
    ):
        raise ValueError("Changed numeric forecasts")
    predictions = engine.read_jsonl(path)
    check_rows(predictions, ids)
    return predictions


def policy_scores(data, cfg):
    """Verify all four numeric arms before opening any validation labels."""
    folder = policy.OUT
    spec = policy.register(cfg)
    tr, va = data.splits[policy.FLOW]
    ids = [r["case_id"] for r in va]
    receipts, audits = {}, {}
    for kind in ("compact", "default"):
        audit = read(folder / f"{kind}_audit.json")
        if audit["policy"] != spec[kind] or audit["n_train"] != len(tr):
            raise ValueError("Policy or training stream mismatch")
        receipts.update(audit["receipts"])
        audits[kind] = audit
    preds = {k: seal_check(folder / f"{k}.jsonl", receipts[k], ids) for k in policy.ARMS}
    core = base.s2.core_herbs(data.train_labels(tr))
    val = data.val_labels(policy.TIER)
    if [r["case_id"] for r in val] != ids:
        raise ValueError("Validation identity mismatch")
    scores = {
        k: np.array([score(p["herbs"], row["herbs"], core) for p, row in zip(rows, val, strict=True)]) * 100
        for k, rows in preds.items()
    }
    tests = {}
    for a, b in spec["contrasts"]:
        tests[f"{a}-{b}"] = paired(scores[a], scores[b])
    family = [item for test in tests.values() for item in test.values()]
    for item, p in zip(family, base.s2.holm_adjust([item["p"] for item in family]), strict=True):
        item["holm12"] = p
    changes = {}
    for kind in ("compact", "default"):
        a, b = (preds[f"{kind}_{router}"] for router in ("base", "adapted"))
        changes[kind] = {
            "top1_changed": sum(x["uids"][0] != y["uids"][0] for x, y in zip(a, b, strict=True)),
            "top2_changed": sum(x["uids"] != y["uids"] for x, y in zip(a, b, strict=True)),
            "prescription_changed": sum(x["herbs"] != y["herbs"] for x, y in zip(a, b, strict=True)),
        }
    return {
        "audit": audits,
        "n": len(val),
        "changed": changes,
        "tests": tests,
        "scores": {k: v.mean(axis=0).tolist() for k, v in scores.items()},
    }


def tri(values):
    return " / ".join(f"{v:+.3f}" for v in values)


def substitutions(a, b):
    """Count replacements among equally sized top-15 sets, ignoring permutations."""
    counts = []
    for left, right in zip(a, b, strict=True):
        first, second = (set(list(dict.fromkeys(row["herbs"]))[:15]) for row in (left, right))
        if len(first) != 15 or len(second) != 15:
            raise ValueError("Expected exactly 15 unique items per prescription")
        counts.append(len(first - second))
    if not counts:
        raise ValueError("No affected predictions to compare")
    return {
        "n": len(counts),
        "median": float(np.median(counts)),
        "unchanged": counts.count(0),
        "one": counts.count(1),
        "two": counts.count(2),
        "three_or_more": sum(x >= 3 for x in counts),
    }


def compare_sets(folder, edits):
    sealed = read(folder / "sealed.json")
    original, repeat, rollback = [], [], []
    for tier in ("tier1", "tier2"):
        src = engine.read_jsonl(base.OUT / tier / "predictions.jsonl")
        ids = [r["case_id"] for r in src]
        if base.verify_seal(tier, ids) != src:
            raise ValueError("Original prescription seal mismatch")
        arms = []
        for arm in ("repeat", "rollback"):
            name = f"{tier}_{arm}.jsonl"
            arms.append(seal_check(folder / name, sealed[name], ids))
        start = len(original)
        for old, new, control in zip(src, *arms, strict=True):
            hit = any(v[1] for v in old["versions"])
            if new["affected"] != hit or control["affected"] != hit:
                raise ValueError("Mismatched edit coverage")
            if hit:
                original.append(old)
                repeat.append(new)
                rollback.append(control)
        if len(original) - start != edits[tier]["changed"]:
            raise ValueError("Mismatched count of affected inputs")
    return {"same_prompt": substitutions(original, repeat), "new_card": substitutions(rollback, repeat)}


def report(result):
    cuts = result["sensitivity"]
    big = cuts["tier2"]
    lines = ["# S3.1 补充核验", ""]
    if "edits" in result:
        edits = result["edits"]
        first, second = edits["tier1"], edits["tier2"]
        n = sum(t["changed"] for t in edits.values())
        order = sum(t["stability"]["same_order"] for t in edits.values())
        sets = sum(t["stability"]["same_set"] for t in edits.values())
        nc = KEYS[0]
        lines += [
            "## 修订卡贡献了多少",
            "",
            (
                f"同期重测 {n} 对原卡和修订卡。折算到完整验证层，修订使 NC-F1@15 的估计值在三医变化 "
                f"{first['all'][nc]['delta']:+.4f} 个百分点，在甘草变化 "
                f"{second['all'][nc]['delta']:+.4f} 个百分点。两项 95% 区间均跨零。"
                f"仅在最终读卡时恢复原卡后，甘草相对 S2 仍高 "
                f"{second['rollback_minus_v2'][nc]['delta']:.4f} 个百分点。"
                "现有样本无法证明末点修订有独立收益。"
            ),
            "",
            (
                f"修订卡使用完全相同的提示重测，与原封存结果相比，{order}/{n} 份的前 15 味药顺序相同，"
                f"{sets}/{n} 份的药物集合相同。每个提示只复测一次，无法据此估算长期波动。"
            ),
            "",
        ]
        if "policy" in result:
            tests = result["policy"]["tests"]
            effects = [tests[f"{k}_adapted-{k}_base"][nc]["delta"] for k in ("compact", "default")]
            lines += [
                (
                    f"在相同卡库内只换路由，离线投票的 NC-F1@15 分别变化 {effects[0]:+.4f} 和 "
                    f"{effects[1]:+.4f} 个百分点。12 项比较经 Holm 校正均未达显著。"
                    "要判断真实 LLM 的路由收益，还需固定同一套卡片及其文字做配对读卡。"
                ),
                "",
            ]
    lines += [
        "## 先区分完整系统、路由和修订",
        "",
        (
            "甘草的 S2 v2 采用低预算分卡策略，S3.1 采用默认分卡策略。"
            f"两者在 18,000 例后的活跃卡数为 {big['active_cards'][0][0]} 和 {big['active_cards'][1][0]}。"
            "每次都读两张卡。按有效响应计算，平均提示词用量分别为 "
            f"{big['prompt_tokens'][0]:,.1f} 和 {big['prompt_tokens'][1]:,.1f} tokens。"
            "两套系统的病例相同，建库策略和存储预算不同，不能把全部提升归给学习路由或反思。"
        ),
        "",
        (
            "以下均为事后验证集分析。按病例 ID 和封存摘要匹配，无新抽样，未读取冻结测试集。"
            "同一验证集曾参与探索，本页不能替代独立测试。差值均为百分点。"
        ),
        "",
        "## 真实 LLM 的配对差值",
        "",
        "|范围|例数|读到晋升卡|ΔNC-F1@15|ΔF1@15|ΔP@5|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {
        "tier1": "三医",
        "tier2": "甘草十医",
        "no_overlap": "甘草去除重叠病例",
        "no_exposed_doctor": "甘草去除读到晋升卡的医生",
        "other_doctors": "甘草去除三医的全部病例",
    }
    for k, name in names.items():
        x = cuts[k]
        lines.append(
            f"|{name}|{x['n']}|{x['hits']}|" + "|".join(f"{x['paired'][m]['delta']:+.4f}" for m in KEYS) + "|"
        )
    lines += [
        "",
        (
            "剔除仅用于验证时的统计汇总，未重新训练。其余七位医生的训练病例仍在甘草训练流中。"
            "不能据此宣称可以迁移到未见医生。"
        ),
        "",
        (
            "按 NC-F1@15、F1@15、P@5 排列，甘草命中晋升卡的 11 例均来自 124126。"
            f"这 11 例对整层分差的贡献为 {tri(big['hit_contribution'])}，"
            f"其余 489 例的贡献为 {tri(big['other_contribution'])}。"
            "这是相对 S2 的分组加总，不能替代同一病例原卡与修订卡的直接对照。"
        ),
        "",
    ]
    if "edits" in result:
        add_edits(lines, result["edits"], result["timing"], result["sets"])
    lines += [
        "## 以病例或医生为统计单位",
        "",
        (
            "病例检验沿用原 5,000 次配对 Bootstrap 和种子 42。医生敏感性分析先求每位医生的均值差，"
            "在医生间差值独立且零假设下符号可交换的假设下，枚举整组符号翻转，做双侧检验。"
            "两种检验分别在每个切片的三指标内做 Holm 校正。切片之间有重叠，未作跨切片确认性推断。"
        ),
        "",
        "|切片|病例 Holm p，NC / F1 / P@5|医生 Holm p，NC / F1 / P@5|逐一剔除医生后的 NC 范围|",
        "|---|---|---|---|",
    ]
    for k, name in names.items():
        x = cuts[k]
        d = x["physician"]
        case_p = " / ".join(f"{x['paired'][m]['holm3']:.4f}" for m in KEYS)
        doc_p = " / ".join(f"{v:.4f}" for v in d["holm3"])
        lines.append(f"|{name}|{case_p}|{doc_p}|{d['delete_min'][0]:+.3f} 至 {d['delete_max'][0]:+.3f}|")
    lines += [
        "",
        (
            "甘草十医的两项 F1 在原病例级检验中显著。以医生为单位时仅有十个组，校正后未达 0.05。"
            "逐一剔除医生后，甘草两项 F1 的点估计均保持正向。"
        ),
        "",
        "## 三医的主副卡变化",
        "",
        (
            "三医两轮采用相同的分卡策略。关掉路由修正后，重放的 300 组有序卡号和原 S2 逐一相同。"
            "下表按开启修正后卡号的变化给真实 LLM 分差分组。"
            "即使卡号不变，卡片文字和权重也可能变。分组仅描述分差，不能当作单个路由模块的独立效果。"
        ),
        "",
        "|有序卡号变化|病例数|读到晋升卡|组内 ΔNC / ΔF1 / ΔP@5|折算到整层的分差|",
        "|---|---:|---:|---|---|",
    ]
    for key, title in (("primary", "主卡改变"), ("secondary", "仅副卡改变"), ("same", "两卡相同")):
        info = cuts["tier1"]["routes"][key]
        lines.append(f"|{title}|{info['n']}|{info['hits']}|{tri(info['delta'])}|{tri(info['contribution'])}|")
    lines += [
        "",
        "## 八例验收窗口的敏感性",
        "",
        (
            "保持原门槛 0.2 个百分点，事后从每张晋升卡的 8 个训练对中移去收益最大的 1 对，"
            "用其余 7 对的均值检验该卡是否仍达标。此检查不改变任何晋升和预测。"
        ),
        "",
    ]
    for k in ("tier1", "tier2"):
        x = cuts[k]
        lines.append(
            f"- {names[k]}的 {x['accepted']} 张晋升卡中有 {x['retained_without_best_pair']} 张仍达标。"
        )
    lines += [
        "",
        "再看所有满 8 对的提案，含被拒绝的卡。按时间将同一张卡的 8 对记录拆成前后两半，各沿用 0.2 个百分点的门槛。",
        "",
        "|层级|满 8 对的提案|前 4 对达标|后 4 对也达标|前半达标卡的前半 ΔNC|同批卡后半 ΔNC|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("tier1", "tier2"):
        h = cuts[k]["halves"]
        lines.append(
            f"|{names[k]}|{h['complete']}|{h['pass_first']}|{h['pass_both']}|"
            f"{h['mean_first_passing_pp']:+.3f}|{h['mean_later_given_first_pp']:+.3f}|"
        )
    lines += [
        "",
        "前后两半可能来自同一训练块，且正式门控已使用全部 8 对。这项事后诊断衡量窗口内的一致性，不能当作独立外推。",
    ]
    if "policy" in result:
        add_policy(lines, result["policy"])
    lines += [
        "",
        "## 核验范围",
        "",
        (
            "历史结果只读。分医统计、置信区间和完整精度差值见同目录的 controls.json。"
            "训练锁、四态候选和逐条请求的核对依据为原始封存及 routes 下的重放结果。"
            "本报告分析脚本不调用外部模型。"
        ),
        "",
    ]
    lines += [
        "## 离线复现",
        "",
        "在 rationale-induction 工作区执行。需要保留 S2 和 S3.1 的原始产物及隔离缓存。",
        (
            "重放命令按流复用已经核对的路由结果。修订对照还需保留 edit_check 中的计划、日志与封存预测。"
            "verify 模式只从本地复算，文件缺失时停止，不发送新请求。"
        ),
        "",
        "```powershell",
        "python -B -X utf8 scripts/replay_s3_1_routes.py",
        "python -B -X utf8 scripts/compare_s3_1_policies.py compact",
        "python -B -X utf8 scripts/compare_s3_1_policies.py default",
        "python -B -X utf8 scripts/check_s3_1_edits.py --mode " + ("verify" if "edits" in result else "plan"),
        "python -B -X utf8 scripts/analyze_s3_1_controls.py --include-policy",
        "```",
        "",
    ]
    return "\n".join(lines)


def add_edits(lines, edits, clock, sets):
    lines += [
        "## 只撤销末点卡片修订的同期对照",
        "",
        (
            f"在原训练结果上重建 800 个验证读卡输入并核对请求指纹。只对实际命中修订卡的 24 个输入重测。"
            f"两层之间有 1 个命中病例重叠，共 23 个不同的病例 ID。每个输入各读一次原卡和修订卡，"
            f"病例、主副卡顺序、另一张卡、权重、模型及参数保持一致。"
            f"模型为 {clock['returned_models'][0]}，温度为 0。"
            f"两个版本交错发出，共 {clock['attempts']} 次有效请求，零重试，消耗 {clock['tokens']:,} tokens，"
            f"用时 {clock['elapsed']:.2f} 秒。"
            f"同一对起始时差的中位数为 {clock['start_gap_median']:.3f} 秒，"
            f"最大为 {clock['start_gap_max']:.3f} 秒。"
        ),
        "",
        (
            "以下差值为本次修订卡减本次原卡。命中组只统计发生替换的提示，整层的其余 776 份预测沿用封存值，"
            "对应的修订差值为零。按层用 5,000 次病例配对 Bootstrap，在每层、每个统计范围内对三个结局做 Holm 校正。"
            "完整层和命中组是同一组变化的两种口径。甘草只涉及一张晋升卡，病例间的不确定性不能代表卡片间的不确定性。"
        ),
        "",
        "|层级|统计范围|指标|修订版减原版|95% 区间|Holm p|",
        "|---|---|---|---:|---|---:|",
    ]
    for t, name in (("tier1", "三医"), ("tier2", "甘草")):
        z = edits[t]
        for k, label in (("exposed", f"命中 {z['changed']} 例"), ("all", f"整层 {z['n']} 例")):
            for m in KEYS:
                v = z[k][m]
                lo, hi = v["ci"]
                lines.append(
                    f"|{name}|{label}|{m}|{v['delta']:+.4f}|[{lo:+.4f}, {hi:+.4f}]|{v['holm3']:.4f}|"
                )
    lines += [
        "",
        "### 同一提示的重复读卡波动",
        "",
        (
            "把本次修订版与历史封存的同版输出逐条对比。比较的是去重后的前 15 味药。"
            "两次输出之间可能有采样或服务差异，单次重测无法识别长期方差。"
        ),
        "",
        "|层级|药物顺序全同|药物集合相同|平均 Jaccard|同版 NC 平均绝对差|两版 NC 平均绝对差|修订版 NC 胜 / 平 / 负|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for t, name in (("tier1", "三医"), ("tier2", "甘草")):
        original, changed = edits[t]["stability"], edits[t]["card_change"]
        n = edits[t]["changed"]
        outcomes = " / ".join(str(x) for x in changed["nc_win_tie_loss"])
        lines.append(
            f"|{name}|{original['same_order']}/{n}|{original['same_set']}/{n}|{original['jaccard']:.3f}|"
            f"{original['mean_abs_pp'][0]:.4f}|{changed['mean_abs_pp'][0]:.4f}|{outcomes}|"
        )
    lines += [
        "",
        "### 每份处方换了几味药",
        "",
        (
            "所有受影响的输出都含 15 味不同的药。忽略顺序，一味药被另一味替代计作一次。"
            "下表合计两个验证层的 24 个输入，只描述这批输出，不将重叠病例视作独立样本进行检验。"
        ),
        "",
        "|比较|未替换|替换 1 味|替换 2 味|替换至少 3 味|中位数|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("same_prompt", "相同修订卡与历史封存结果"), ("new_card", "同期原卡与修订卡")):
        info = sets[key]
        lines.append(
            f"|{label}|{info['unchanged']}|{info['one']}|{info['two']}|"
            f"{info['three_or_more']}|{info['median']:g} 味|"
        )
    lines += [
        "",
        "替换数量相同也可能涉及不同药物，不能据此认定两种变化的效果相等。",
        "",
        "### 分开看修订与总体增益",
        "",
        "单位为百分点，三列数字按 NC-F1@15、F1@15、P@5 排列。",
        "",
        "|层级|仅恢复原卡后减 S2|同期重测修订版减 S2|同版重测减封存，限命中病例|",
        "|---|---|---|---|",
    ]
    for t, name in (("tier1", "三医"), ("tier2", "甘草")):
        cells = [
            tri(edits[t][k][m]["delta"] for m in KEYS)
            for k in ("rollback_minus_v2", "repeat_minus_v2", "repeat_minus_sealed")
        ]
        lines.append(f"|{name}|" + "|".join(cells) + "|")
    lines += [
        "",
        (
            "恢复原卡保留了 v3 的建库、路由、归纳和历史晋升决策。只替换验证读卡时看到的文本，"
            "不会消除反思过程可能造成的其他间接影响。本次没有重做证候或治法的外部评审。"
        ),
        "",
    ]


def add_policy(lines, x):
    lines += [
        "",
        "## 分卡策略与路由的离线对照",
        "",
        (
            "同一甘草训练顺序、同一 500 例验证、同一常用药掩码。"
            "基线为 EB-DAMR-4，改进路由为锁定的 G1_B_norm_D。"
            "每张卡只取频次最高的 30 味药，用两卡分数投票取前 15 味。"
            "这一对照不生成卡片文本，不做 LLM 读卡或反思。结果衡量数值路由，不能替代生成式系统的因果消融。"
        ),
        "",
        "|分卡策略|路由|NC-F1@15 (%)|F1@15 (%)|P@5 (%)|",
        "|---|---|---:|---:|---:|",
    ]
    names = {
        "compact_base": "低预算基线",
        "compact_adapted": "低预算改进",
        "default_base": "默认基线",
        "default_adapted": "默认改进",
    }
    for k, label in names.items():
        lines.append(f"|{label[:-2]}|{label[-2:]}|" + "|".join(f"{v:.4f}" for v in x["scores"][k]) + "|")
    lines += [
        "",
        "四项对照共 12 个结局一起做 Holm 校正。区间为未经多重校正的病例配对 95% 区间。",
        "",
        "|对照|指标|差值|95% 区间|Holm p|",
        "|---|---|---:|---|---:|",
    ]
    for key, results in x["tests"].items():
        a, b = key.split("-")
        for m, val in results.items():
            lo, hi = val["ci"]
            lines.append(
                f"|{names[a]} 减 {names[b]}|{m}|{val['delta']:+.4f}|"
                f"[{lo:+.3f}, {hi:+.3f}]|{val['holm12']:.4f}|"
            )
    lines.append("")
    counts = x["audit"]["compact"]
    lines.append(
        f"低预算基线路由对上原 S2 的有序双卡组合 {counts['s2_top2_matches']}/{counts['s2_total']} 例。"
        "原 S2 给 LLM 展示的权重下限和数值投票的下限不同，此处只核对有序卡号。"
    )
    for key, label in (("compact", "低预算"), ("default", "默认")):
        ch = x["changed"][key]
        lines.append(
            f"- {label}策略下，改进路由改变 {ch['top1_changed']} 例的主卡，"
            f"{ch['top2_changed']} 例的有序双卡，{ch['prescription_changed']} 例的有序药物列表。"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-policy", action="store_true")
    args = parser.parse_args()
    result = {"parent": replay.SOURCE, "sensitivity": sensitivity()}
    edit_folder = OUT / "edit_check" / "paired"
    if (edit_folder / "edit_results.json").exists():
        result["edits"] = read(edit_folder / "edit_results.json")
        result["sets"] = compare_sets(edit_folder, result["edits"])
        result["timing"] = read(edit_folder / "timing.json")
        if not result["timing"]["all_valid_no_retry"] or result["timing"]["attempts"] != 48:
            raise ValueError("Unverified paired experiment")
    if args.include_policy:
        data, cfg, _ = replay.verified_inputs()
        result["policy"] = policy_scores(data, cfg)
    elif (OUT / "controls.json").exists() and "policy" in read(OUT / "controls.json"):
        raise ValueError("Use --include-policy to retain all completed contrasts")
    engine.atomic_write_json(OUT / "controls.json", result)
    base.write_markdown(OUT / "report_zh.md", report(result))
    print(OUT / "report_zh.md")


if __name__ == "__main__":
    main()
