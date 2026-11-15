"""先预测、后揭晓的主循环（第 2 版 3.5，M2）。

每批：① 计划（检索、先例、技能文档、账本抽样、曲线抽样）先落盘；② agent 开方（含查询与结果）落盘；
③ 揭晓：打分、记账、agent 写单例心得、病例入库；④ 触发整理；⑤ 止损；⑥ state.json 单点原子提交。
中断后从 state.json 恢复：已落盘的计划和生成结果直接读回，不重新决策；LLM 请求走 sqlite 缓存。
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np

from ..foundation.judge import FoundationJudge
from ..knowledge import digest
from ..knowledge_evolution import atomic_json, load_kb
from ..llm import build_llm
from . import PROTOCOL
from .agent import Agent, install_mock_agent, reflect_messages
from .curator import (
    Library,
    category_stats,
    curate,
    general_stats,
    install_mock_curator,
    policy_stats,
    validate,
)
from .ledger import Ledger, sampled, unit_hash
from .principle import Categories
from .resources import DEFAULT_ON, RESOURCES, CaseLibrary, Knowledge

LOG = logging.getLogger(__name__)

DEFAULTS = {"n_stream": 2000, "batch": 16, "case_k": 5, "type_k": 20, "k_max": 3, "ledger_p": 0.25, "curve_p": 0.1,
            "seed": 0, "curate_cat_every": 30, "curate_general_every": 200, "min_curate_cases": 20, "stop_loss": True,
            "min_pairs": 50, "exclude_same_text": True, "annotate": True, "warm_start": False, "examples": 6,
            "notes": 20, "reflect": True, "kg_dir": "", **{f"res_{r}": DEFAULT_ON[r] for r in RESOURCES}}


def enabled_from(opts):
    on = {r: bool(opts[f"res_{r}"]) for r in RESOURCES}
    if not opts.get("kg_dir"):
        on["formula_kg"] = False
    return on


class StreamRunner:
    def __init__(self, cfg, res, run_dir, opts: dict):
        self.cfg, self.res, self.dir = cfg, res, Path(run_dir)
        self.o = {**DEFAULTS, **opts}
        self.enabled = enabled_from(self.o)
        self.cats = Categories(res)
        self.judge = FoundationJudge(res)
        self.ids = res.select("train", None)[: self.o["n_stream"]]
        kb = load_kb(res, cfg) if (self.enabled["herb_knowledge"] or self.enabled["symptom_relations"]) else None
        self.kn = Knowledge(res, self.cats, kb, self.o["kg_dir"] or None)
        self.llm = self._llm(thinking=False, log="llm_calls.jsonl")
        self.curator_llm = self._llm(thinking=True, log="curator_calls.jsonl")
        self.agent = Agent(res, self.cats, self.kn, self.enabled, k_max=self.o["k_max"],
                           max_herbs=int(cfg.prescribe.max_herbs), annotate=self.o["annotate"])
        self.protocol = {"protocol": PROTOCOL, "version": 2, "opts": self.o, "resources": self.enabled,
                         "model": cfg.llm.model, "provider": cfg.llm.provider, "stream": digest(self.ids)}
        self._load()

    def _llm(self, thinking, log):
        c = copy.deepcopy(self.cfg)
        c.llm.thinking = thinking
        llm = build_llm(c)
        llm.call_log_path = str(self.dir / log)
        install_mock_agent(llm)
        install_mock_curator(llm)
        return llm

    # ------------------------------------------------------------------ 状态
    def _load(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        for d in ("plans", "outputs", "records"):
            (self.dir / d).mkdir(exist_ok=True)
        pfile = self.dir / "protocol.json"
        if pfile.exists():
            if json.loads(pfile.read_text(encoding="utf-8")) != json.loads(json.dumps(self.protocol, ensure_ascii=False)):
                raise SystemExit(f"{pfile} 与当前设置不一致；换一个运行目录，或恢复原设置后续跑")
        else:
            atomic_json(pfile, self.protocol)
        st = json.loads((self.dir / "state.json").read_text(encoding="utf-8")) if (self.dir / "state.json").exists() else {}
        self.cursor = st.get("cursor", 0)
        self.ledger = Ledger(st.get("ledger"))
        self.lib = Library(self.dir / "skills", st.get("library"))
        self.counters = st.get("counters", {"since_general": 0, "since_cat": {}})
        self.curve = st.get("curve", [])
        self.memory = CaseLibrary(self.res, self.cats)
        if self.o["warm_start"]:
            stream = set(self.ids)
            self.memory.add(self.res.get([c for c in self.res.splits["train"] if c not in stream]))
        self.records = []
        for b in range(self.cursor):
            self.records += json.loads((self.dir / "records" / f"b{b:05d}.json").read_text(encoding="utf-8"))
        self.memory.add(self.res.get([r["cid"] for r in self.records]))

    def _commit(self, batch_records):
        atomic_json(self.dir / "records" / f"b{self.cursor:05d}.json", batch_records)
        self.cursor += 1
        atomic_json(self.dir / "state.json", {"cursor": self.cursor, "ledger": self.ledger.rows, "library": self.lib.index,
                                              "counters": self.counters, "curve": self.curve})

    # ------------------------------------------------------------------ 计划
    def docs_for(self, cat):
        names = ["general", "policy", self.lib.resolve(f"cat_{cat}")]
        return {d: self.lib.current(d) for d in dict.fromkeys(names) if self.lib.active(d)}

    def doc_text(self, docs, skip=None):
        return "\n\n".join(f"〔{d}〕\n{self.lib.text(d, v)}" for d, v in sorted(docs.items()) if d != skip)

    def plan(self, cases):
        o = self.o
        nbs = self.memory.neighbors(cases, max(o["case_k"], o["type_k"]), exclude_same_text=o["exclude_same_text"])
        rows = []
        for c, nb in zip(cases, nbs):
            docs = self.docs_for(c.cat)
            items = sorted(docs) + [f"res:{r}" for r, on in self.enabled.items() if on]
            drop = items[int(unit_hash("drop", o["seed"], c.cid) * len(items))] if items and sampled(c.cid, o["seed"], o["ledger_p"]) else None
            rows.append({"cid": c.cid, "cat": c.cat, "precedent": self.memory.precedent(c, o["exclude_same_text"]),
                         "neighbors": nb, "docs": docs, "drop": drop,
                         "curve": bool(docs) and unit_hash("curve", o["seed"], c.cid) < o["curve_p"]})
        return rows

    # ------------------------------------------------------------------ 生成
    def generate(self, cases, plans):
        nbs = [p["neighbors"] for p in plans]
        out = {"agent": self.agent.run(self.llm, cases, nbs, {p["cid"]: self.doc_text(p["docs"]) for p in plans}, desc="agent")}
        out["drop"] = {}
        groups = {}
        for i, p in enumerate(plans):   # 去掉一份文档（按文档分组无妨，文本逐例给）或关掉一种资源（按资源分组），只重做主方
            if p["drop"]:
                groups.setdefault(p["drop"] if p["drop"].startswith("res:") else "doc", []).append(i)
        for key, idx in groups.items():
            off = {key[4:]: False} if key.startswith("res:") else {}
            docs = {plans[i]["cid"]: self.doc_text(plans[i]["docs"], skip=plans[i]["drop"]) for i in idx}
            res = self.agent.run(self.llm, [cases[i] for i in idx], [nbs[i] for i in idx], docs, off, alternatives="none",
                                 desc=f"agent_drop_{key}")
            out["drop"].update({plans[i]["cid"]: r for i, r in zip(idx, res)})
        idx = [i for i, p in enumerate(plans) if p["curve"]]
        res = self.agent.run(self.llm, [cases[i] for i in idx], [nbs[i] for i in idx], {}, alternatives="none",
                             desc="agent_noskill") if idx else []
        out["noskill"] = {plans[i]["cid"]: r for i, r in zip(idx, res)}
        return out

    # ------------------------------------------------------------------ 揭晓
    def score_set(self, cands, gold):
        f = [self.judge.scores(c["herbs"], gold)["f1"] for c in cands] or [0.0]
        return [max(f[:k]) if f[:k] else f[-1] for k in range(1, self.o["k_max"] + 1)]

    def reveal(self, cases, plans, gen):
        recs = []
        msgs = []
        for c, p, result in zip(cases, plans, gen["agent"]):
            cands = self.agent.candidate_set(result, self.o["k_max"])
            main = self.judge.scores(result["main"]["herbs"], c.herbs, result["main"]["ok"])
            f1_at = self.score_set(cands, c.herbs)
            k = max(1, len(cands))
            for d, v in p["docs"].items():
                self.ledger.use(d, v)
            used = {"lookup": bool(result["results"]), "case_types": bool(result["alternatives"])}
            used.update({r: any(q.get("type") == t for q in result["queries"]) for t, r in
                         (("herb", "herb_knowledge"), ("symptom", "symptom_relations"), ("formula", "formula_kg"), ("principle", "principle_herbs"))})
            for r, u in used.items():
                if u and self.enabled.get(r):
                    self.ledger.use(f"res:{r}", 0)
            if p["drop"]:
                alt = gen["drop"][c.cid]
                w = self.judge.scores(alt["main"]["herbs"], c.herbs, alt["main"]["ok"])
                swapped = self.agent.candidate_set({**result, "main": alt["main"]}, self.o["k_max"])
                unit, ver = (p["drop"], 0) if p["drop"].startswith("res:") else (p["drop"], p["docs"][p["drop"]])
                self.ledger.pair(unit, ver, c.cid, {"f1": main["f1"], "f1_at_k": f1_at[k - 1], "category_f1": main["category_f1"]},
                                 {"f1": w["f1"], "f1_at_k": self.score_set(swapped, c.herbs)[k - 1], "category_f1": w["category_f1"]})
            ns = gen["noskill"].get(c.cid)
            gold_principle = self.cats.cat_set(self.cats.vec(c.herbs))
            nb = p["neighbors"]
            recs.append({"cid": c.cid, "cat": c.cat, "text": self.res.text(c), "gold": list(c.herbs), "precedent": p["precedent"],
                         "c1_sim": nb[0]["sim"] if nb else 0.0,
                         "copy_c1": self.judge.scores(nb[0]["herbs"], c.herbs)["f1"] if nb else 0.0,
                         "f1_main": main["f1"], "cat_main": main["category_f1"], "soft_main": main["soft_f1"],
                         "gold_len": len(c.herbs), "main_len": len(result["main"]["herbs"]),
                         "confidence": result["main"]["confidence"], "k": k, "f1_at": f1_at, "f1_at_k": f1_at[k - 1],
                         "candidates": [{"source": x["source"], "principle_text": x["principle_text"], "principle": x["principle"],
                                         "herbs": x["herbs"]} for x in cands],
                         "query_types": [q.get("type") for q in result["queries"]], "queries": result["results"],
                         "calls": result["calls"], "gold_principle": gold_principle, "docs": p["docs"], "drop": p["drop"],
                         "noskill_f1": self.judge.scores(ns["main"]["herbs"], c.herbs, ns["main"]["ok"])["f1"] if ns else None})
            msgs.append(reflect_messages(self.res, c, cands, result, gold_principle))
        if self.o["reflect"]:   # 单例心得：原料，存入记录，不直接进提示词
            notes = self.llm.map(lambda m: self.llm.chat_json(m[1], task="agent_reflect", meta={"cid": m[0]}),
                                 [(r["cid"], m) for r, m in zip(recs, msgs)], desc="agent_reflect")
            for r, n in zip(recs, notes):
                r["note"] = {k: str(v)[:80] for k, v in (n.data or {}).items()} if n.ok and isinstance(n.data, dict) else {}
        return recs

    # ------------------------------------------------------------------ 整理与止损
    def maintain(self, recs):
        o = self.o
        self.counters["since_general"] += len(recs)
        for r in recs:
            key = self.lib.resolve(f"cat_{r['cat']}")
            self.counters["since_cat"][key] = self.counters["since_cat"].get(key, 0) + 1
        due = []
        if self.counters["since_general"] >= o["curate_general_every"] and len(self.records) >= o["min_curate_cases"]:
            due += ["general", "policy"]
            self.counters["since_general"] = 0
        for key, n in list(self.counters["since_cat"].items()):
            if n >= o["curate_cat_every"] and len(self.cat_records(key)) >= o["min_curate_cases"]:
                due.append(key)
                self.counters["since_cat"][key] = 0
        for doc in due:
            self._curate(doc)
        if o["stop_loss"]:
            for doc, e in self.lib.index.items():
                if e["version"] and self.ledger.should_revert(doc, e["version"], o["min_pairs"]):
                    bad, back = self.lib.revert(doc, "stop_loss", len(self.records))
                    self.ledger.event(doc, bad, f"止损：第 {len(self.records)} 例时退回 v{back}")
                    LOG.warning("止损：%s v%d → v%d", doc, bad, back)

    def cat_records(self, doc):
        return [r for r in self.records if self.lib.resolve(f"cat_{r['cat']}") == doc]

    def _curate(self, doc):
        if doc == "general":
            pool, (stats, att) = self.records, general_stats(self.records)
        elif doc == "policy":
            res_lines = [line for r in self.enabled if self.enabled[r] for line in self.ledger.lines(f"res:{r}")]
            pool, (stats, att) = self.records, policy_stats(self.records, res_lines)
        else:
            pool = self.cat_records(doc)
            stats, att = category_stats(pool, self.cats)
        notes = [f"- {r['text'][:40]}｜{r['note'].get('closest', '')}｜线索：{r['note'].get('cues', '')}｜{r['note'].get('lesson', '')}"
                 for r in pool[-self.o["notes"]:] if r.get("note")]
        worst = sorted(pool, key=lambda r: r["f1_main"] - r["f1_at_k"])[: self.o["examples"]]
        examples = [f"- {r['text'][:80]}｜原方类别 {'、'.join(r['gold_principle'])}｜主方 {r['f1_main']:.2f}，F1@K {r['f1_at_k']:.2f}"
                    for r in worst]
        targets = sorted(d for d in self.lib.index if d.startswith("cat_") and d != doc and self.lib.active(d)) if doc.startswith("cat_") else []
        result = curate(self.curator_llm, doc, stats, notes, examples, self.lib.text(doc), self.ledger.lines(doc), targets)
        log = {"doc": doc, "at_case": len(self.records), **{k: result[k] for k in ("action", "target", "changes", "error")}}
        if result["action"] == "rewrite":
            log["validation"] = validate(doc, result["document"], stats)
            if not log["validation"]:
                log["version"] = self.lib.new_version(doc, result["document"], att, result["changes"], len(self.records))[0]
        elif result["action"] in ("delete", "merge") and self.lib.current(doc):
            log["version"] = self.lib.new_version(doc, "", att, result["changes"] or result["action"], len(self.records))[0]
        if result["action"] == "merge":
            self.lib.index.setdefault(doc, {"version": 0, "history": []})["alias"] = result["target"]
        with open(self.dir / "curation_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**log, "stats": stats}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ 主循环
    def run(self, max_batches=None):
        B, done = self.o["batch"], 0
        while self.cursor * B < len(self.ids) and (max_batches is None or done < max_batches):
            b = self.cursor
            cases = self.res.get(self.ids[b * B:(b + 1) * B])
            ppath, gpath = self.dir / "plans" / f"b{b:05d}.json", self.dir / "outputs" / f"b{b:05d}.json"
            plans = json.loads(ppath.read_text(encoding="utf-8")) if ppath.exists() else None
            if plans is None:
                plans = self.plan(cases)
                atomic_json(ppath, plans)
            gen = json.loads(gpath.read_text(encoding="utf-8")) if gpath.exists() else None
            if gen is None:
                gen = self.generate(cases, plans)
                atomic_json(gpath, gen)
            recs = self.reveal(cases, plans, gen)
            self.records += recs
            self.memory.add(cases)
            self.maintain(recs)
            self.curve.append(self.curve_point())
            self._commit(recs)
            done += 1
            LOG.info("批 %d：累计 %d 例，F1@1 %.3f，F1@K %.3f，平均 %.2f 方", b, len(self.records), self.curve[-1]["f1_at_1"],
                     self.curve[-1]["f1_at_k"], self.curve[-1]["mean_k"])
        return self.cursor * B >= len(self.ids)

    def curve_point(self):
        r = self.records
        sub = [x for x in r if x["noskill_f1"] is not None]
        return {"n": len(r), "f1_at_1": float(np.mean([x["f1_main"] for x in r])), "f1_at_k": float(np.mean([x["f1_at_k"] for x in r])),
                "mean_k": float(np.mean([x["k"] for x in r])), "copy_c1": float(np.mean([x["copy_c1"] for x in r])),
                "calls_per_case": float(np.mean([x["calls"] for x in r])), "curve_n": len(sub),
                "curve_skill": float(np.mean([x["f1_main"] for x in sub])) if sub else None,
                "curve_memory_only": float(np.mean([x["noskill_f1"] for x in sub])) if sub else None,
                "docs_active": sum(self.lib.active(d) for d in self.lib.index), "cost_usd": self.cost()}

    def cost(self):
        return round(sum(x.usage.summary().get("total", {}).get("cost_usd", 0.0) for x in (self.llm, self.curator_llm)), 4)
