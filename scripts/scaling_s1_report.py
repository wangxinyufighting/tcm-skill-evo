"""Read sealed S1 predictions, score, render and verify the Chinese report."""
from __future__ import annotations

from collections import Counter
import gzip
import json
import math
from pathlib import Path
import platform

import numpy as np

from archskill_scaling import ROUTERS, csr
from run_scaling_s1_zero_api import (
    BASELINES, CLASSIC, DOCS, L1, MAIN, MIX, MODEL, NOVEL, ORDER, SEALS, STRESS, dataset, fingerprint,
    flows, laws, reveal, select_arrivals, source, verify,
)
from scaling_s1_guard import AUDIT, GOLD, OUT, PTM, atomic, digest, read, require, save

SUMMARY = OUT / "summary_s1.json"
REPORT = OUT / "report_s1_zh.md"
CB = BASELINES[0]
INC = "incremental/router_centroid"


def core(train):
    freq = Counter(h for r in train for h in set(r["herbs"]))
    return {h for h, n in freq.items() if n*5 >= len(train)*2}


def scores(pred, gold, resident):
    p = list(dict.fromkeys(pred))[:15]
    g = set(gold)
    hits = len(set(p) & g)
    a, b = set(p)-resident, g-resident
    num, den = 2*len(a & b), len(a)+len(b)
    return (2*hits/(15+len(g)), num/den if den else 1., len(set(p[:5]) & g)/5,
            2*hits, 15+len(g), num, den)


def oracle(proto, labels, code):
    z = csr(proto, len(code))
    size = np.asarray(z.sum(axis=1)).ravel()
    transform = z.T.tocsr()
    chunks = []
    for a in range(0, len(labels), 64):
        batch = labels[a:a+64]
        y = csr([[code[h] for h in row if h in code] for row in batch], len(code))
        hits = (y @ transform).toarray()
        den = np.array([len(r) for r in batch], np.float32)[:, None] + size[None, :] - hits
        chunks.append(hits / np.maximum(den, 1))
    return np.vstack(chunks)


def slices(prefix, val, gold, name, disease):
    indices = list(range(len(val)))
    if disease:
        return {"arrived": [j for j in indices if disease in gold[val[j]["case_id"]]["disease"]]}
    result = {"all": indices}
    if name == "Gancao":
        for doc in sorted({v["doctor_id"] for v in val}):
            result["doc_"+doc] = [j for j in indices if val[j]["doctor_id"] == doc]
    if name not in DOCS:
        return result
    df, sf = [Counter(h for r in prefix for h in set(r[key])) for key in ("disease", "syndrome")]
    p1 = set(read(ORDER)[name]["val"])
    result["p1"] = [j for j in indices if val[j]["case_id"] in p1]
    require(len(result["p1"]) == 100)
    for pop in ("all", "p1"):
        for key in ("head", "tail", "rare", "unseen"):
            result[pop+"_"+key] = []
        for j in result[pop]:
            r = gold[val[j]["case_id"]]
            f = max((df[h] for h in r["disease"]), default=0)
            result[pop+("_head" if f >= 10 else "_tail")].append(j)
            if not f:
                result[pop+"_unseen"].append(j)
            if r["syndrome"] and min(sf[h] for h in r["syndrome"]) <= 2:
                result[pop+"_rare"].append(j)
    return result


def average(rows):
    return {key: (float(np.mean([m[key] for m in rows])) if rows[0][key] is not None else None)
            for key in rows[0] if key != "n"}


def evaluate(result, vals, vocab, jaccard, subsets, resident, fixed, is_arch):
    ids = np.asarray(result["indices"])
    served = np.take_along_axis(jaccard, ids, 1)
    best = jaccard.max(axis=1)
    hit = (served == best[:, None]) & (best[:, None] > 0)
    proto_cov = best >= .30
    routed = served.max(axis=1) >= .30
    pred = [[vocab[h] for h in row] for row in result["pred"]]
    require(len(pred) == len(vals) and all(len(set(r)) == len(r) <= 15 for r in pred))
    raw = np.array([scores(p, v, resident) for p, v in zip(pred, vals)])
    fixed_nc = np.array([scores(p, v, fixed)[1] for p, v in zip(pred, vals)]) if fixed is not None else None
    estimates = np.asarray(result["estimates"])
    require(not is_arch or estimates.max() <= 2300)

    def one(idx):
        if not idx:
            return {"n": 0}
        x = raw[idx]
        tp, denom, ntp, nden = x[:, 3:].sum(axis=0)
        return dict(n=len(idx), f1=float(x[:, 0].mean()), nc=float(x[:, 1].mean()),
                    p5=float(x[:, 2].mean()), micro_f1=float(tp/denom),
                    micro_nc=float(ntp/nden if nden else 1),
                    fixed_nc=float(fixed_nc[idx].mean()) if fixed_nc is not None else None,
                    cov5=len({h for i in idx for h in pred[i][:5]})/len(vocab),
                    coverage=float(proto_cov[idx].mean()), routed_cov=float(routed[idx].mean()),
                    hit1=float(hit[idx, 0].mean()), hit2=float(hit[idx, :2].any(axis=1).mean())
                    if ids.shape[1] >= 2 else None, oracle_j=float(best[idx].mean()),
                    tokens=float(estimates[idx].mean()), budget=2300. if is_arch else float(estimates[idx].mean()))
    metrics = {s: one(ix) for s, ix in subsets.items()}
    docs = [row for k, row in metrics.items() if k.startswith("doc_")]
    if docs:
        require(len(docs) == 10 and all(d["n"] == 200 for d in docs))
        metrics["doctor_macro"] = dict(n=sum(d["n"] for d in docs), **average(docs))
    return dict(metrics=metrics, timing=result.get("timing"))


def score_node(name, train, val, disease, node, events, gold):
    n = node["n"]
    prefix = train[:n]
    require(node["train_order"] == fingerprint(prefix))
    with gzip.open(SEALS / node["file"], "rt", encoding="utf-8") as f:
        obj = json.load(f)
    vocab = obj["vocab"]
    code = {h: i for i, h in enumerate(vocab)}
    require(sorted({h for r in prefix for h in r["herbs"]}) == vocab)
    vals = [set(r["herbs"]) for r in val]
    resident = core(prefix)
    fixed = core(train) if name in DOCS else None
    subsets = slices(prefix, val, gold, name, disease)
    result = {}
    all_proto = None
    for method, payload in obj["baselines"].items():
        if "proto" in payload:
            j = oracle(payload["proto"], vals, code)
        else:
            if all_proto is None:
                all_proto = oracle([[code[h] for h in r["herbs"][:15]] for r in prefix], vals, code)
            j = all_proto
        result[method] = dict(c=payload["c"], **evaluate(payload, vals, vocab, j, subsets, resident, fixed, False))
    del all_proto, j
    for method, lib in obj["arch"].items():
        j = oracle(lib["proto"], vals, code)
        for router, payload in lib["routers"].items():
            result[method+"/"+router] = dict(c=lib["c"], **evaluate(payload, vals, vocab, j, subsets,
                                                                  resident, fixed, True))
    for obj in result.values():
        for s, metric in obj["metrics"].items():
            if metric["n"]:
                ref = result[CB]["metrics"][s]
                metric["delta_nc_cb25"] = metric["nc"]-ref["nc"]
                metric["delta_cov_cb25"] = metric["coverage"]-ref["coverage"]
    extra = {}
    if disease:
        counts = [sum(disease in prefix[j]["disease"] for j in e["members"])
                  for e in events if e["op"] == "add" and 500 < e["n"] <= n]
        touched = [v for v in counts if v]
        extra = dict(arrival_train=sum(disease in r["disease"] for r in prefix),
                     add_with_disease=len(touched), majority_add=sum(v > 2 for v in touched),
                     disease_cases_in_add=sum(touched), purity_histogram=dict(Counter(map(str, counts))),
                     birth_purity=sum(touched)/(len(touched)*4) if touched else None)
        require(n != 500 or extra["arrival_train"] == 0)
    return dict(**node, vocab_size=len(vocab), core_size=len(resident), methods=result, **extra)


def budget(data):
    settings = {
        "ReasoningBank": "k=5，200 条，P@5≥0.60 成功，逐例提炼",
        "ACE": "生成→反思→增量编辑，保留计数与标签，字符二元组 J≥.85 或序列相似≥.88 去重",
        "DC-Cu": "逐例预测与策展，策展上限 4096 tokens",
        "TF-GRPO": "G=4，T=.7，独立样本，逐例优势，每 5 例合并",
        "ExpeL": "k=5，25 条，P@5≥.60 成功，每 5 成功合并，失败逐例对照",
        "Casebook-25": "训练前缀重选 25 原型，全注入",
        "Case-RAG Top-5": "前缀索引 5 近邻，单次生成",
        "ArchSkill Top-2": "本次增量策略与质心 Top-2，1150 tokens/卡，初始化及每次刷新各调一次",
    }
    tiers = {}
    for tier, names in (("Tier 1", DOCS), ("Tier 2", ("Gancao", "PTM"))):
        tracks = [data[n] for n in names]
        sizes = [t["nodes"][-1]["n"] for t in tracks]
        total = sum(sizes)
        infer = sum(len(t["nodes"])*t["val_n"] for t in tracks)
        judge = sum(len(t["nodes"])*t["val_n"]*2 for t in tracks if t["disease_labels"])
        arch = [t["nodes"][-1]["audit"]["including_init"] for t in tracks]
        counts = {
            "ReasoningBank": ([2*n for n in sizes], "2N"),
            "ACE": ([3*n for n in sizes], "3N"),
            "DC-Cu": ([2*n for n in sizes], "2N"),
            "TF-GRPO": ([5*n+math.ceil(n/5) for n in sizes], "5N+∑⌈n/5⌉"),
            "ExpeL": ([2*n for n in sizes], "≤2N"),
            "Casebook-25": ([0]*len(sizes), "0"),
            "Case-RAG Top-5": ([0]*len(sizes), "0"),
            "ArchSkill Top-2": (arch, "∑初始化及触发")
        }
        methods = {}
        slowest = 0
        for name, (per_track, formula) in counts.items():
            train = sum(per_track)
            if name == "TF-GRPO":
                chain = max(2*n+math.ceil(n/5) for n in sizes)
            elif name == "ArchSkill Top-2":
                chain = max(per_track)
            else:
                chain = max(per_track)
            slowest = max(slowest, chain)
            methods[name] = dict(params=settings[name], formula=formula, train=train, infer=infer, judge=judge,
                                 total=train+infer+judge, per_stream_train=per_track, chain_steps=chain,
                                 hours=max((train+infer)*6/12, chain*6, judge*4/8)/3600)
        totals = {key: sum(v[key] for v in methods.values()) for key in ("train", "infer", "judge", "total")}
        gen = (totals["train"]+totals["infer"])*6/12
        rev = totals["judge"]*4/8
        tiers[tier] = dict(methods=methods, totals=totals, streams=list(names), sizes=sizes, N=total,
                           gen_hours=gen/3600, review_hours=rev/3600, chain_hours=slowest*6/3600,
                           ideal_hours=max(gen, rev, slowest*6)/3600,
                           planning_hours=max(gen, rev, slowest*6)*1.25/3600)
    overall = {k: sum(t["totals"][k] for t in tiers.values()) for k in ("train", "infer", "judge", "total")}
    return dict(tiers=tiers, overall=overall, planning_hours=sum(t["planning_hours"] for t in tiers.values()),
                wb_global=12, go_global=8, go_per_key=4, wb_seconds=6, go_seconds=4,
                workbuddy_steps=[8, 12, 16, 20], go_steps=[6, 8, 10], step_seconds=30)


def calculate():
    main, stress = read(MAIN), read(NOVEL)
    require(main["input"] == stress["input"] == source())
    require(stress["predictions_sha256"] == digest(MAIN))
    verify(stress)
    gold = reveal(main)
    data, diseases = {}, {}
    for ptm in (False, True):
        train, val = dataset(ptm, reveal=True)
        if not ptm:
            require(set(gold) == {r["case_id"] for r in val})
            require(all(gold[v["case_id"]]["doctor_id"] == v["doctor_id"] for v in val))
            train_d = {h for r in train for h in r["disease"]}
            val_d = {h for r in gold.values() for h in r["disease"]}
            diseases = dict(train=len(train_d), val=len(val_d), combined=len(train_d | val_d),
                            val_only=len(val_d - train_d))
            require(stress["targets"] == select_arrivals(train, val, gold))
        for index in ([main] if ptm else [main, stress]):
            for name, tr, va, sizes, d in flows(train, val, ptm, index.get("targets")):
                item = index["flows"][name]
                require(item["disease"] == d and item["val_order"] == fingerprint(va))
                events = read(SEALS / f"{name}_events.json")
                nodes = [score_node(name, tr, va, d, node, events, gold) for node in item["nodes"]]
                data[name] = dict(nodes=nodes, disease=d, disease_labels=not ptm, val_n=len(va),
                                  events_sha256=item["events_sha256"], val_order=item["val_order"])
                print("scored", name, len(nodes), flush=True)
    return dict(offline=AUDIT, inputs=main["input"], main_sha256=digest(MAIN), arrival_sha256=digest(NOVEL),
                main_offline=main["offline"], arrival_offline=stress["offline"], diseases=diseases,
                targets=stress["targets"], policy=main["policy"], seed=42, data=data, s2=budget(data),
                python=platform.python_version(), numpy=np.__version__, model_sha256=digest(MODEL),
                definitions=dict(core_threshold=.4, coverage_jaccard=.3, head_min=10, rare_max=2,
                                 card_limit=1150, support_min=5, arrival_min_train=20,
                                 hit="positive max Jaccard, any tied card", nc="prefix core removed after top15"))


def check(summary):
    main, stress = read(MAIN), read(NOVEL)
    verify(main)
    verify(stress)
    require(main["input"] == stress["input"] == source() == summary["inputs"])
    require(digest(MAIN) == summary["main_sha256"] == stress["predictions_sha256"])
    require(digest(NOVEL) == summary["arrival_sha256"])
    require(digest(GOLD) == main["input"]["materialization"]["sha256"][GOLD.name])
    require(digest(PTM) == main["input"]["dedup"]["source_sha256"])
    require(digest(Path(__file__).with_name("run_scaling_s1_zero_api.py")) == main["script"] == stress["script"])
    require(summary["model_sha256"] == digest(MODEL))
    require(set(summary["data"]) == set(main["flows"]) | set(stress["flows"]))
    require(set(main["flows"]) == set(DOCS) | {"Gancao", "PTM"})
    expected_stress = {f"{d}_arrival{i+1}" for d in DOCS for i in range(len(summary["targets"][d]))}
    require(expected_stress == set(stress["flows"]) and all(1 <= len(summary["targets"][d]) <= 2 for d in DOCS))
    for stage in [summary["offline"], main["offline"], stress["offline"],
                  main["input"]["materialization"]["offline"], main["input"]["dedup"]["offline"]]:
        require(stage["network_calls"] == stage["api_calls"] == 0)
    cells, total = 0, 0
    main_n = 0
    for name, track in summary["data"].items():
        disease = track["disease"]
        sealed = (stress if disease else main)["flows"][name]
        require(all(track[k] == sealed[k] for k in ("val_n", "events_sha256", "disease", "val_order")))
        sizes = STRESS if disease else L1 if name in DOCS else MIX if name == "Gancao" else CLASSIC
        require([n["nominal"] for n in track["nodes"]] == sizes)
        expected_n = (2000 if name == "Gancao" else main["input"]["dedup"]["after"]["counts"]["val"]
                      if name == "PTM" else 200)
        require(track["val_n"] == expected_n)
        prev, bc = Counter(), Counter()
        events = read(SEALS / (name+"_events.json"))
        for i, node in enumerate(track["nodes"]):
            require(all(node[k] == v for k, v in sealed["nodes"][i].items()))
            total += 1
            if not disease:
                main_n += 1
            n = node["n"]
            cap = (main["input"]["dedup"]["after"]["counts"]["train"] if name == "PTM" else
                   18000 if name == "Gancao" else
                   main["input"]["materialization"]["gancao"]["counts"]["train"][name.split("_")[0]])
            require(n == min(cap, sizes[i]))
            a = node["audit"]
            counts = Counter(e["op"] for e in events if e["n"] <= n)
            require(a["including_init"] == 30+counts["add"]+counts["split"]*2+counts["refine"])
            require(a["n_cards"] == 30+counts["add"]+counts["split"])
            require(a["cumulative"]["split_llm_trigger"] == 2*counts["split"])
            require(a["cumulative"]["refine_refresh"] == counts["refine"])
            require(a["cumulative"]["add_llm_trigger"] == counts["add"])
            require(a["unassigned"] == a["middle"] + a["pool"] <= n)
            for key, v in a["cumulative"].items():
                require(v-prev[key] == a["stage"][key] >= 0)
            prev.update(a["stage"])
            reg = {} if disease else laws(name, i, n)
            bc.update(reg)
            require(node["batch_stage"] == reg and node["batch_total"] == dict(bc))
            expected = {CB} if disease else set(BASELINES)
            for kind, c in dict(incremental=a["n_cards"], **reg).items():
                for router in ROUTERS[:3 if c >= 100 else 2]:
                    key = kind+"/"+router
                    expected.add(key)
                    require(node["methods"][key]["c"] == c and node["methods"][key]["timing"]["samples"] == 64)
            require(expected == set(node["methods"]))
            require(node["methods"][CB]["c"] == 25)
            if not disease:
                require(node["methods"]["Casebook-5%"]["c"] == math.ceil(n/20))
            for obj in node["methods"].values():
                cells += 1
                values = obj["metrics"]
                if disease:
                    require(values["arrived"]["n"] >= 5 and (n != 500 or node["arrival_train"] == 0))
                else:
                    require(values["all"]["n"] == expected_n)
                if name in DOCS:
                    require(values["p1"]["n"] == 100)
                    for s in ("p1", "all"):
                        require(values[s+"_head"]["n"]+values[s+"_tail"]["n"] == values[s]["n"])
                for v in values.values():
                    if v["n"]:
                        require(all(0 <= v[k] <= 1 for k in ["f1", "nc", "p5", "cov5", "coverage", "hit1"]))
                        require(v["hit2"] is None or v["hit2"] >= v["hit1"])
    require(summary["s2"] == budget(summary["data"]))
    return dict(nodes=total, main=main_n, stress=total-main_n, method_nodes=cells,
                network_calls=0, api_calls=0, cached_hashes_verified=True, report_regenerated_identical=True)


def report(verify_only=False):
    if not verify_only:
        summary = calculate()
        save(SUMMARY, summary)
        atomic(REPORT, [render(read(SUMMARY))])
    summary = read(SUMMARY)
    audit = check(summary)
    if verify_only:
        require(calculate() == summary, "rescoring disagrees with summary")
    audit["independently_rescored"] = verify_only
    require(REPORT.read_bytes() == render(summary).encode("utf-8"))
    audit.update(summary_sha256=digest(SUMMARY), report_sha256=digest(REPORT),
                 report_code_sha256=digest(Path(__file__)), offline=AUDIT,
                 guard_sha256=digest(Path(__file__).with_name("scaling_s1_guard.py")),
                 tests_sha256=digest(Path(__file__).resolve().parents[1] / "tests/test_scaling_s1.py"))
    save(OUT / "audit_s1.json", audit)
    print(audit, flush=True)


def pct(x):
    return "—" if x is None else f"{100*x:.2f}"


def delta(x):
    return f"{100*x:+.2f}"


def table(out, cols, rows):
    out.extend(["", "| " + " | ".join(cols) + " |", "|" + "---|"*len(cols)])
    for row in rows:
        require(len(row) == len(cols), "table width mismatch")
        out.append("| " + " | ".join(map(str, row)) + " |")
    out.append("")


def alias(name):
    for s, tag in zip(ROUTERS, ("质心", "卡文", "两段")):
        name = name.replace("/"+s, "·"+tag)
    return name.replace("incremental", "增量").replace("batch_", "批量·")


def get(node, method=INC, sliced="all"):
    return node["methods"][method]["metrics"][sliced]


def describe(data):
    out = ["# S1  固定上下文下的处方知识扩展", "",
           "**研究范围**　两个隔离验证集的离线代理评估。无生成模型、无评审模型，网络与 API 实调均为 0。"
           "下表质量与命中率用百分数，差值用百分点，时间用毫秒。", "",
           "## 主要结果", "",
           "终点以单医平方根增长律和跨域 B 律作为固定参照。各方法预测的选择、卡数和阈值在评分前封存。"]
    rows = []
    for name in (*DOCS, "Gancao", "PTM"):
        first, last = data[name]["nodes"][0], data[name]["nodes"][-1]
        ref = ("batch_sqrt" if name in DOCS else "batch_B")+"/router_centroid"
        end = get(last)
        rows.append([name, last["n"], pct(get(first)["nc"]), pct(end["nc"]), pct(get(last, CB)["nc"]),
                     pct(get(last, ref)["nc"]), delta(end["nc"]-get(last, ref)["nc"]),
                     pct(end["coverage"]), pct(get(last, CB)["coverage"]), last["audit"]["including_init"],
                     list(last["batch_total"].values())[1]])
    table(out, ["流", "终点 N", "增量起点 NC", "增量终点 NC", "CB25 NC", "批量 NC", "增量−批量",
                "增量库覆盖", "CB25 库覆盖", "累计增量成本", "累计批量成本"], rows)
    for name in ("Gancao", "PTM"):
        nodes = data[name]["nodes"]
        last = nodes[-1]
        routes = [get(last, "batch_B/"+r) for r in ROUTERS]
        base = get(last, CB)
        inc = get(last)
        out.extend([f"- **{name}**　批量 B 从 100 到 500 卡，质心 Top-2 命中 "
                    f"{pct(get(nodes[1], 'batch_B/'+ROUTERS[0])['hit2'])}% → {pct(routes[0]['hit2'])}%。"
                    f"500 卡时，卡文与两段分别命中 {pct(routes[1]['hit2'])}% 和 {pct(routes[2]['hit2'])}%。"
                    f"三者 NC 依次为 {' / '.join(pct(v['nc']) for v in routes)}%。"
                    f"终点增量与 CB25 的 NC 差 {delta(inc['nc']-base['nc'])} 点，"
                    f"估算上下文 {inc['tokens']:.0f} 与 {base['tokens']:.0f} tokens。"])
    out += ["", "**完整病例检索是强对照。** 十医与 PTM 终点 kNN-10 的 NC 分别为 "
            f"{pct(get(data['Gancao']['nodes'][-1], 'kNN-10')['nc'])}% 和 "
            f"{pct(get(data['PTM']['nodes'][-1], 'kNN-10')['nc'])}%，均超过增量和批量 B。"
            "十医混流的 Casebook-5% 增至 900 条，估算 36 万 tokens。PTM 病例较短，"
            "固定 25 条在末点比增量卡代理文本更省上下文，低预算优势不普遍成立。",
            "", "两场的批量 B 质心路由在 500 卡仍保留部分命中，NC 相较 100 卡均上升。"
            "没有观察到质量随规模同步崩塌。命中率下降、PTM 大量未归属和纯卡文与质心的差距，均限制了扩展效果。"
            "卡数与训练量同时变化，不能把收益单独归因于卡数。两段式增加了稀疏索引开销，终点 NC 未超过质心。",
            "", "增量在两场终点低于批量 B。Gancao 的新卡主要来自拆分，PTM 的新增更多来自新颖池。"
            "单医中部分流完全没有 Add。末点共有 3,617 / 18,000 条十医记录和 7,101 / 15,000 条 PTM 记录未归属。"
            "长尾和新病种存在退步，不能据此断言增量发现了新的辨证规律。"
            "所有差异均为单种子验证集描述，不作显著性或临床有效性推断。"]
    return out


def protocol(s):
    inp = s["inputs"]
    g = inp["materialization"]["gancao"]
    p = inp["dedup"]
    d = s["diseases"]
    return ["", "## 数据与封存", "",
            f"- Gancao 使用 GroupSplit seed 42，训练 18,000、验证 2,000、冻结 5,000。训练疾病 {d['train']}，"
            f"验证 {d['val']}，并集 {d['combined']}，验证独有 {d['val_only']}。允许的两集合并未得到预期 547 种，"
            "未用冻结标签补齐。10 医各 200 条验证。108635、124126 各 1,798 条训练，182 有 1,800 条，100065 有 1,804 条。"
            "单医末点按实数封顶，保留名义 1,800 节点。",
            "- 独立制备进程依据规范 ID 和来源分区的绝对五行块，按批投影 Arrow 列。来源分区前缀不表示冻结身份。"
            f"共核对 {g['task_rows_verified']:,} 个获准任务行的顺序、医生及原始索引，{g['repeated_task_indices']} 个重复任务索引"
            "由绝对行号区分且同组同划分。底层会解压共享页。冻结块只提取首任务的隔离键散列，"
            "用正文、现病史和医师与索引的散列做传递合并，未创建冻结病例、未解析冻结答案。"
            "采用与 load_gancao_emr 相同的用户文本清洗、答案解析与药名归一。"
            "工作缓存与冻结、训练与验证的 case_id / text_key / patient_group_id 交集各为 0 / 0 / 0，回读通过。",
            "- P1 三医每人前 500 训练和 100 验证，1,800 条顺序与来源指纹逐一吻合。单医按规范 ID 排序，"
            "混流与 PTM 在缓存顺序上各用 Random(42) 洗牌一次，所有节点均为嵌套前缀。"
            "训练只用前缀，预测查询仅输入临床文本。工作缓存验证字段无疾病、证候、治法。"
            "处方列在数据制备时物理保留，预测入口剥离该列。常规预测写盘和哈希验证后才读独立理法文件确定压力病种。"
            "压力预测封存后，统一使用验证处方和理法事后计分。",
            "- PTM 的生成器将训练与冻结记录交错写入。独立制备只在 JSONL 行首匹配 ID，在 JSON 解码前跳过 5,019 条冻结记录。"
            "训练 27,746、验证 1,000，原有 279 个跨集文本键。"
            f"仅在物理隔离的 train+val 内调用 load_ptm_unique，精确文本唯一后 {p['filter']['n_cond_a']:,} 条，"
            f"char_wb 2–4 gram、min_df=2、最多 100,000 特征、最大他例余弦 <0.90 后 {p['filter']['n_cond_ab']:,} 条。"
            f"仍有 {p['residual_keys']} 个跨集规范键，对称删除 {p['residual_rows_removed']} 条，"
            f"最终 {p['after']['counts']['train']:,} 训练、{p['after']['counts']['val']} 验证，text_key 交集为 0。"
            "此处 train+val 的 TF-IDF 仅定义独立去重样本，未提供给模型。与含冻结语料的全库 Unique 口径不等价。",
            "- 缓存哈希见 whitelist.json 与 unique.json，逐节点顺序哈希、预测文件及耗时见 predictions.json、arrival.json。"
            "sealed 内含前缀词表索引化的原型、预测、路由以及按训练位置编号的事件。"
            "制备、去重、主预测、压力流、评分均独立运行。CPython 审计钩子拒绝 socket、DNS 和 HTTP，"
            "无 API 客户端调用路径，数值库单线程，未加载联网分词器。首次制备记录 1 次被拒事件但未细分，"
            "复查依赖导入与去重记录为本机 socket.gethostname，被拦截前未发起通信。"
            "network_calls=0、api_calls=0 为进程内口径，未做系统级抓包。",
            "", "## 固定规则与可比性", "",
            "- 训练处方二值向量乘平滑 IDF（1+ln((N+1)/(df+1))）再 L2 归一。"
            "Lloyd KMeans 单次 seed 42 抽取初始中心，最多 12 轮，空簇从最远且可移出的点补齐。"
            "Batch 每节点全量重建。单医 fixed=30、sqrt=⌈3√N⌉、20=⌈N/20⌉。"
            "跨域 A 为 30/80/200/400，B 为 30/100/250/500。"
            "增量单医 N₀=100，跨域 N₀=500，初始化 30 张，此后不重聚全库。",
            "- 训练时取卡内药频前 15，前 8 权重 2，其余（含查询额外药）权重 1。"
            "按加权 Jaccard 最大值，≥.34 更新症状二元组累加器和全部药频，骨干对上次刷新版本 J<.60 且至少新收 4 例才 Refine。"
            "[.25,.34) 永久暂置，<.25 入池。新例在最近 1,024 个流位置内取池中 J≥.24 的前三，"
            "四例两两平均处方 J≥.27 才 Add，旧池未匹配者仍计未归属。"
            "卡达到 96 例后每增 32 例检查一次，均匀取最多 32 例两两 J 均值 <.34 时本卡局部二分（seed=42+步数），"
            "每子卡至少 8 例。拆分当步替代刷新。统计始终在线更新，模拟刷新仅估计生成成本。",
            "- 固定词表与单例长度下，计数及质心更新对既往病例量为 O(1)，全卡匹配 O(C)，"
            "药频排序取决于卡内药种数，局部拆分取决于该卡支持量。保留成员用于局部拆分使空间随训练量增长。"
            "Batch 的 Lloyd 计算随轮数、样本量和卡数增长，完整 kNN 为线性扫描。"
            "评测快照才归一质心和生成代理文案，这些本地计算不计 LLM 实调。",
            "- 文本仅取相邻字母或数字（含汉字）二元组，每病例二值出现。质心为卡内文档频次和乘当前训练前缀 IDF 后归一，"
            "查询同权。卡文从训练支持病例选 df×IDF 前 120 个症状词，按词串重新建卡文自己的 TF-IDF，路由不读取质心、药单、医生或理法。"
            "C≥100 另测质心粗排前 16，再将候选质心与卡文余弦等权合成。均取前 2 卡，"
            "以相似度（下限 .0001）乘卡内前 30 药的出现率投票。相似度并列按内存序，投票并列按药名。"
            "单次时延为预计算查询向量后的相似度及排序，首例预热，随后 64 条逐条 perf_counter_ns 计时，"
            "逐一校验与批量输出一致，不含分词、建库、投票。共享机器上的时延有波动。",
            "- Casebook 用同一前缀 TF-IDF 经 seed 42 的 96 维 CountSketch，KMeans 每簇取最接近中心的真实病例，"
            "库内按原 TF-IDF 余弦取最近一张，沿处方原序截前 15 作代理。上下文按全库原型计。"
            "25 指固定容量，每节点重选。5% 向上取整，单医 5/13/25/50/90。"
            "Case-RAG-5 与全库 kNN-10 按相似度投票，前者计 5 个完整病例，后者纯数值检索计 0 上下文。"
            "所有质量均为离线处方代理，不能解释为 LLM 读卡后得分。",
            "- 固定预算为 Top-2×1,150=2,300 tokens。表内同时给出代理文案估算用量，含支持数、症状词及前 30 味频次，"
            "短卡不填充。非 ASCII 每字符 1、ASCII 非空白 .35、ASCII 空白 .1，不含公共问题与指令，未实测 tokenizer。",
            "- P@5 分母 5，F1@15=2×交集/(15+真实药数)，不足 15 仍按 15。NC 先截断再从两侧删除"
            "该前缀出现率≥40% 的药，按剩余集合算 F1，双空为 1、单空为 0。混流主结果按混合前缀定义核心。"
            "P1 原用医生全部训练固定核心和词表，附表另列按固定核心事后复算的 NC，主 Cov@5 为切片 Top-5 药名并集/前缀药种数。"
            "默认对病例取均值，微平均另列汇总分子除汇总分母，医生宏平均对十位医生分别计算再等权平均。",
            "- 原型覆盖为验证处方与库内任一单卡前 15 药 J≥.30 的比例，路由覆盖只看送达的候选，"
            "病例原型按原序前 15。Oracle 为库内最高正 J，所有并列最优均算，最高为零算未命中。"
            "Hit1/2 表示实际路由前 1/2 含该最优的比例，仅事后计算。单原型路由无 Hit2。"
            "覆盖阈值是描述性设定，库覆盖不代表已送到模型。空切片 n=0 不计分，以 — 表示。"]



def curves(out, name, tr, labels):
    out += ["", "### "+name]
    for sliced, section in labels:
        out += ["", "**"+section+"**"]
        rows = []
        for node in tr["nodes"]:
            for method, obj in node["methods"].items():
                m = obj["metrics"][sliced]
                t = obj["timing"]
                line = [node["n"], alias(method), obj["c"], m["n"]]
                line.extend(pct(m[k]) for k in ("f1", "nc", "p5", "cov5", "coverage", "routed_cov",
                                                "hit1", "hit2", "fixed_nc", "micro_f1", "micro_nc"))
                line.extend([f"{m['tokens']:.0f}", f"{m['budget']:.0f}", f"{t['mean_ms']:.3f}" if t else "—"])
                rows.append(line)
        table(out, ["N", "方法", "C", "n", "F1", "NC", "P5", "Cov5", "库覆盖", "送达覆盖",
                    "Hit1", "Hit2", "固定 NC", "微 F1", "微 NC", "估算量", "预算", "ms"], rows)


def tails(out, data):
    out += ["", "## 单医长尾", "",
            "训练前缀中疾病支持≥10 为 Head，低于 10 为 Tail（含未见）。稀证为至少一个有标注证候支持≤2，"
            "可与疾病切片重叠。Δ 相对同节点 CB25，单位为百分点。切片成员随前缀变化，端点差异含样本构成变化。"
            "JSON 另列切片全指标与未见疾病。", "", "增量质心在 200 例验证集的长尾表现如下。"]
    rows = []
    for d in DOCS:
        for n in data[d]["nodes"]:
            for cut in ("tail", "rare"):
                v = get(n, INC, "all_"+cut)
                rows.append([d, n["n"], cut, v["n"], pct(v.get("nc")),
                             delta(v["delta_nc_cb25"]) if v["n"] else "—", pct(v.get("coverage")),
                             pct(v.get("routed_cov"))])
    table(out, ["医生", "N", "切片", "n", "NC", "Δ NC", "库覆盖", "送达覆盖"], rows)
    for doc in DOCS:
        for pop in ("all", "p1"):
            out += [f"<details><summary>{doc} · {pop} 各法长尾明细</summary>", ""]
            records = []
            for node in data[doc]["nodes"]:
                for method in node["methods"]:
                    line = [node["n"], alias(method)]
                    for cut in ("head", "tail", "rare"):
                        v = get(node, method, pop+"_"+cut)
                        line.append(" / ".join([str(v["n"]), pct(v["nc"]), delta(v["delta_nc_cb25"]),
                                                pct(v["coverage"]), delta(v["delta_cov_cb25"])])
                                    if v["n"] else "0 / —")
                    records.append(line)
            out.append("格内依次为 n / NC / Δ NC / 库覆盖 / Δ 库覆盖。")
            table(out, ["N", "方法", "Head", "Tail", "稀证"], records)
            out += ["</details>", ""]


def arrival(out, data):
    out += ["", "## 新病种延迟到达", "",
            "各医选训练支持≥20、剩余非目标≥500、验证支持≥10 的前两病种，依次按验证支持降序、训练支持降序、名称升序。"
            "若无则取验证≥5 的第一名。仅用疾病支持量。每种独立洗牌非目标，取前 500，"
            "将其余与目标训练例一起按 seed 42 洗牌接续，固定该病验证子集。"
            "归因仅统计 500 后 Add 当刻的四个成员，后续并入或 Split 不回溯算作 Add。"]
    records = []
    for name, track in data.items():
        if not track["disease"]:
            continue
        for node in track["nodes"]:
            m = get(node, INC, "arrived")
            b = get(node, CB, "arrived")
            records.append([name.split("_")[0], track["disease"], node["n"], node["arrival_train"], m["n"],
                            pct(m["nc"]), pct(b["nc"]), pct(m["coverage"]), pct(b["coverage"]),
                            pct(m["routed_cov"]), node["add_with_disease"], node["disease_cases_in_add"],
                            pct(node["birth_purity"]), node["majority_add"]])
    table(out, ["医", "病", "N", "已注入", "验证", "增量 NC", "CB25 NC", "增量覆盖", "CB25 覆盖",
                "增量送达", "含目标 Add", "目标例数", "所涉卡纯度", "过半卡"], records)
    out += ["6 条流在 500 例时均无目标病例。仅 182 的眩晕流出现 1 张含目标的新卡，其中 2/4 例为眩晕，"
            "无一条流产生目标占多数的 Add。108635 的小儿咳嗽与 124126 的小儿性早熟在末点 NC 低于注入前。"
            "其他流的分数上升也不能归因为新增专病卡，既有卡更新与同期病例同样可能影响结果。"
            "该结果不支持自动稳定建立专病卡的假设。", "",
            "<details><summary>延迟流各方法逐节点指标</summary>", ""]
    for name, tr in data.items():
        if tr["disease"]:
            curves(out, name.split("_")[0]+" "+tr["disease"], tr, [("arrived", "该疾病验证子集")])
    out += ["</details>", ""]


def cost(out, data):
    out += ["", "## 演化开销", "",
            "各格按 Add 张 / Split 事件 / Split 张 / Refine 次 / 合计展示。合计=Add+2×Split 事件+Refine。"
            "初始化另列，含初为累计总成本。全为模拟触发，真实调用数为零。Batch 每个节点重新归纳当期全部卡，"
            "格内为当期/累计，单医顺序 fixed、sqrt、20，跨域 A、B。逐例参照每例一次。"
            "中间区与池中病例均不加入卡，仍进入完整训练前缀的 IDF、统计与 kNN。"]
    def fmt(x):
        return "/".join(str(x[k]) for k in ("add_llm_trigger", "split_events", "split_llm_trigger",
                                             "refine_refresh", "updates"))
    lines = []
    for key, tr in data.items():
        for n in tr["nodes"]:
            a = n["audit"]
            stage = n["batch_stage"]
            batch = " · ".join(f"{stage[k]}/{n['batch_total'][k]}" for k in stage)
            lines.append([key if not tr["disease"] else key.split("_")[0]+" "+tr["disease"], n["n"],
                          a["n_cards"], a["middle"], a["pool"], a["unassigned"], a["init"],
                          fmt(a["stage"]), fmt(a["cumulative"]), a["including_init"], batch or "—",
                          a["per_case_reference"]])
    table(out, ["流", "N", "存量", "中间", "池", "未归属", "初", "阶段", "累计", "含初", "Batch", "逐例"], lines)


def route_table(out, data):
    out.extend(["", "## 大库路由", "", "时延列依次为均值 / 中位数 / P95。"])
    lines = []
    for name in ("Gancao", "PTM"):
        for n in data[name]["nodes"]:
            for kind in ("batch_A", "batch_B", "incremental"):
                if n["methods"][kind+"/router_centroid"]["c"] < 100:
                    continue
                for router in ROUTERS:
                    obj = n["methods"][kind+"/"+router]
                    t = obj["timing"]
                    v = obj["metrics"]["all"]
                    lines.append([name, n["n"], obj["c"], alias(kind+"/"+router),
                                  *[pct(v[k]) for k in ("hit1", "hit2", "nc", "routed_cov")],
                                  " / ".join(f"{t[k]:.3f}" for k in ("mean_ms", "p50_ms", "p95_ms"))])
    table(out, ["流", "N", "C", "路由", "Hit1", "Hit2", "NC", "送达覆盖", "单例 ms"], lines)



def s2_report(out, s):
    b = s["s2"]
    out += ["", "## S2 设计与算量（未联测）", "",
            "仅作排期。按给定的本机 Magpie WorkBuddy 生成与两把 OpenCode Go 钥匙评审设计。"
            "未读凭据，未验证模型可用性、配额和延迟。Tier 1 采用三医×8 方法外层矩阵，"
            "各流内部按到达顺序更新。Tier 2 采用十医混流和 PTM 两个独立流×8 方法。"
            "每个方法每条流只训练一次，中间节点留快照。验证覆盖全部节点的完整验证集，P1 子集复用，不另计压力流。",
            "", "### 30 秒阶梯压测草案", "",
            "各级均为提供方全局并发。Go 双钥均分，6/8/10 分别为每钥 3/4/5。"
            "阶梯只用合成短请求，禁用自动重试，记录两钥分项及总计。"
            "0-429 指窗口内发出且全部结清的请求里 HTTP 429 为零，要求有成功响应，超时、其他失败或单钥 429 同样不晋级。",
            "", "~~~text",
            "for provider, steps in [(WorkBuddy, [8,12,16,20]), (Go, [6,8,10])]:",
            "    safe = none",
            "    for global_cap in steps:",
            "        set_global_semaphore(global_cap)",
            "        if provider == Go: round_robin(two_keys, per_key=global_cap/2)",
            "        requests = submit_synthetic_only_for(30 seconds, retry=0)",
            "        stats = drain_and_count(requests, per_key=True, include_429_timeout_p95=True)",
            "        if any_key_missing_success_or_any_error(stats):",
            "            pause_until_retry_after_or_60s()",
            "            if safe == none: stop_provider()",
            "            else: confirm_once_for_30s(safe) or stop_provider()",
            "            break",
            "        safe = global_cap",
            "    production_cap = min(safe, 12 if provider == WorkBuddy else 8) if safe else 0",
            "~~~", "",
            "生产按切片（建议 20 例）原子封存结果与哈希后立即推送 Go gpt-5.6-luna，"
            "证候、治法分字段并行，合计受全局 8、每钥 4 的限流器约束。"
            "后续方法生成与评审重叠，评审结果不反馈训练。PTM 无理法标签，只做程序评分。"
            "遇 429 停发并回退上一安全阶，按 Retry-After 冷却，失败请求幂等重试，不记零分。",
            "", "### 各方法开销", "",
            "设计假设为 WorkBuddy 全局 12、平均每次 6 秒，Go 全局 8、平均 4 秒。"
            "N 是各流训练长度 n 之和，V=∑节点数×验证数。每次验证预测 1 调，"
            "Gancao 每例 2 调评审，PTM 为 0。训练预算包含逐例预测和更新，TF-GRPO 预留全量优势提炼与末批，"
            "ExpeL 按每例最多一次提炼预留。ArchSkill 直接用 S1 触发数规划归纳，不另计逐例 LLM 训练草稿。"
            "表内不含压测、重试及传输开销。"]
    for name, tier in b["tiers"].items():
        out += ["", f"**{name}**　训练量 {' + '.join(map(str,tier['sizes']))}。"]
        lines = []
        for method, v in tier["methods"].items():
            lines.append([method, v["params"], v["formula"], v["train"], v["infer"], v["judge"], v["total"],
                          f"{v['hours']:.2f}"])
        t = tier["totals"]
        lines.append(["合计", "全局共享并发", "—", t["train"], t["infer"], t["judge"], t["total"],
                      f"{tier['ideal_hours']:.2f}"])
        table(out, ["方法", "参数", "训练公式", "训练", "推理", "评审", "总调", "理想小时"], lines)
        out += [f"生成池 {tier['gen_hours']:.2f} h，评审池 {tier['review_hours']:.2f} h，最长有序训练链"
                f" {tier['chain_hours']:.2f} h。预留 25% 后约 {tier['planning_hours']:.1f} h。"]
    total = b["overall"]
    out += ["", f"两层合计训练 {total['train']:,}、推理 {total['infer']:,}、评审 {total['judge']:,}，"
            f"共 **{total['total']:,} 次**。分层顺序执行约 **{b['planning_hours']:.1f} 小时**。"
            "理想小时取 max((训练+推理)×6/12，评审×4/8，最长有序训练链步数×6)/3600。"
            "链长按最长单流计算，TF-GRPO 的四次 rollout 并发算一步，优势提炼及合并另计。"
            "总计用全局资源与最长链重新计算，不累加逐方法小时。实际排期受首片等待、长输出、尾批与限流影响，"
            "25% 为设计余量，待压测后代入有效吞吐重算。", ""]


def render(s):
    data = s["data"]
    out = describe(data) + protocol(s)
    route_table(out, data)
    arrival(out, data)
    cost(out, data)
    out += ["", "## Layer 1 单医与 P1 子集"]
    for doc in DOCS:
        curves(out, doc, data[doc], [("all", "完整验证"), ("p1", "P1 固定子集")])
    tails(out, data)
    out += ["", "## Layer 2 跨域"]
    curves(out, "Gancao", data["Gancao"], [("all", "全量"), ("doctor_macro", "十医宏平均")])
    curves(out, "PTM-Unique", data["PTM"], [("all", "独立去重验证")])
    out += ["", "## 复现与检查", "",
            "白名单制备是一次性操作。有现成缓存时从 predict 开始。每步单独启动进程。"
            "verify 重算文件哈希和规模、卡数、事件与预算关系，从封存文件再次评分，并以 JSON 重渲染报告逐字节比较。",
            "", "~~~powershell", "python -B scripts/prepare_scaling_s1_zero_api.py prepare",
            "python -B scripts/prepare_scaling_s1_zero_api.py unique",
            *["python -B scripts/run_scaling_s1_zero_api.py "+stage for stage in ("predict", "arrival", "report", "verify")],
            "$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'",
            "python -B -m pytest -q -p no:cacheprovider --capture=sys tests/test_scaling_s1.py", "~~~",
            "", f"常规预测清单 SHA-256 {s['main_sha256']}，压力流 {s['arrival_sha256']}。"
            "完整机器结果见 summary_s1.json，核验见 audit_s1.json。"]
    s2_report(out, s)
    return "\n".join(out)
