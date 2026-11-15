"""先预测、后揭晓的主循环（M2）。

每批：① 计划（检索、先例、模糊度、K、技能文档、账本抽样）先落盘；② 生成；③ 揭晓：打分、记账、单例记录、病例入库；
④ 触发整理；⑤ 止损；⑥ 原子提交 state.json（游标、账本、技能库索引、计数、阈值一起写）。
中断后从 state.json 恢复：已落盘的计划和生成结果直接读回，不重新决策；LLM 请求走 sqlite 缓存。
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np

from ..decision import text_key
from ..foundation.judge import FoundationJudge
from ..knowledge import digest
from ..knowledge_evolution import atomic_json
from ..llm import build_llm
from . import PROTOCOL
from .candidates import (
    MainPolicy,
    assemble,
    candidate,
    install_mock_handlers,
    precedent_candidates,
    type_candidates,
)
from .curator import (
    Library,
    category_stats,
    curate,
    general_stats,
    install_mock_curator,
    validate,
)
from .ledger import Ledger, sampled
from .policy import alternatives, fit_thresholds, k_adaptive, k_uniform, unit_hash
from .principle import Categories
from .uncertainty import Memory, ambiguity

LOG = logging.getLogger(__name__)

DEFAULTS = {"n_stream": 2000, "batch": 16, "case_k": 5, "type_k": 20, "k_max": 3, "budget": 1.5, "u_def": "dispersion",
            "ledger_p": 0.25, "curve_p": 0.1, "seed": 0, "curate_cat_every": 30, "curate_general_every": 200,
            "min_curate_cases": 20, "stop_loss": True, "min_pairs": 50, "exclude_same_text": True, "annotate": True,
            "warm_start": False, "fit_after": 100, "examples": 6}


class StreamRunner:
    def __init__(self, cfg, res, run_dir, opts: dict):
        self.cfg, self.res, self.dir = cfg, res, Path(run_dir)
        self.o = {**DEFAULTS, **opts}
        self.cats = Categories(res)
        self.judge = FoundationJudge(res)
        self.ids = res.select("train", None)[: self.o["n_stream"]]
        self.gfreq = dict(res.herb_freq)
        c = copy.deepcopy(cfg)
        c.llm.thinking = False
        self.llm = build_llm(c)
        self.llm.call_log_path = str(self.dir / "llm_calls.jsonl")
        install_mock_handlers(self.llm)
        c = copy.deepcopy(cfg)
        c.llm.thinking = True
        self.curator_llm = build_llm(c)
        self.curator_llm.call_log_path = str(self.dir / "curator_calls.jsonl")
        install_mock_curator(self.curator_llm)
        self.main = MainPolicy(res, self.cats, annotate=self.o["annotate"], max_herbs=int(cfg.prescribe.max_herbs),
                               retry_passes=int(cfg.skillbook.retry_passes), retry_wait=float(cfg.skillbook.retry_wait))
        self.protocol = {"protocol": PROTOCOL, "opts": self.o, "model": cfg.llm.model, "provider": cfg.llm.provider,
                         "stream": digest(self.ids)}
        self._load()

    # ------------------------------------------------------------------ 状态
    def _load(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        for d in ("plans", "outputs", "records"):
            (self.dir / d).mkdir(exist_ok=True)
        pfile = self.dir / "protocol.json"
        if pfile.exists():
            saved = json.loads(pfile.read_text(encoding="utf-8"))
            if saved != json.loads(json.dumps(self.protocol, ensure_ascii=False)):
                raise SystemExit(f"{pfile} 与当前设置不一致；换一个运行目录，或恢复原设置后续跑")
        else:
            atomic_json(pfile, self.protocol)
        sfile = self.dir / "state.json"
        st = json.loads(sfile.read_text(encoding="utf-8")) if sfile.exists() else {}
        self.cursor = st.get("cursor", 0)
        self.ledger = Ledger(st.get("ledger"))
        self.lib = Library(self.dir / "skills", st.get("library"))
        self.counters = st.get("counters", {"since_general": 0, "since_cat": {}})
        self.thresholds = st.get("thresholds")
        self.curve = st.get("curve", [])
        self.memory = Memory(self.res, self.cats)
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
                                              "counters": self.counters, "thresholds": self.thresholds, "curve": self.curve})

    # ------------------------------------------------------------------ 计划
    def docs_for(self, cat):
        return [d for d in ("general", f"cat_{cat}") if self.lib.active(d)]

    def plan(self, cases):
        o = self.o
        nbs = self.memory.neighbors(cases, max(o["case_k"], o["type_k"]), exclude_same_text=o["exclude_same_text"])
        rows = []
        for c, nb in zip(cases, nbs):
            prec = self.memory.precedent(c, exclude_same_text=o["exclude_same_text"])
            u = ambiguity(nb, self.cats, k=o["case_k"])
            k = k_adaptive(u[o["u_def"]], self.thresholds) if self.thresholds else k_uniform(c.cid, o["budget"], o["k_max"], o["seed"])
            docs = {d: self.lib.current(d) for d in self.docs_for(c.cat)}
            drop = None
            if docs and sampled(c.cid, o["seed"], o["ledger_p"]):
                names = sorted(docs)
                drop = names[int(unit_hash("drop", o["seed"], c.cid) * len(names))]
            same = set() if o["exclude_same_text"] else set(self.memory.by_key.get(text_key(c.desc), ()))
            g1 = precedent_candidates(nb[:o["case_k"]], self.cats, same, k=o["k_max"])
            g2 = type_candidates(nb, self.cats, self.gfreq, self.lib.attachment(f"cat_{c.cat}") if f"cat_{c.cat}" in docs else None,
                                 k=o["k_max"], n_neighbors=o["type_k"])
            rows.append({"cid": c.cid, "cat": c.cat, "precedent": prec, "u": u, "k": int(k), "docs": docs, "drop": drop,
                         "curve": bool(unit_hash("curve", o["seed"], c.cid) < o["curve_p"]), "neighbors": nb[:o["case_k"]],
                         "alts": alternatives(prec, g1, g2), "c1_sim": nb[0]["sim"] if nb else 0.0})
        return rows

    def doc_text(self, docs, skip=None):
        return "\n\n".join(f"〔{d} v{v}〕\n{self.lib.text(d, v)}" for d, v in sorted(docs.items()) if d != skip)

    # ------------------------------------------------------------------ 生成
    def generate(self, cases, plans):
        nbs = [p["neighbors"] for p in plans]
        out = {"G0": self.main.generate(self.llm, cases, nbs, {p["cid"]: self.doc_text(p["docs"]) for p in plans}, desc="G0")}
        idx = [i for i, p in enumerate(plans) if p["drop"]]
        res = self.main.generate(self.llm, [cases[i] for i in idx], [nbs[i] for i in idx],
                                 {plans[i]["cid"]: self.doc_text(plans[i]["docs"], plans[i]["drop"]) for i in idx}, desc="G0_drop") if idx else []
        out["G0_drop"] = {plans[i]["cid"]: r for i, r in zip(idx, res)}
        idx = [i for i, p in enumerate(plans) if p["curve"] and p["docs"]]
        res = self.main.generate(self.llm, [cases[i] for i in idx], [nbs[i] for i in idx], {}, desc="G0_noskill") if idx else []
        out["G0_noskill"] = {plans[i]["cid"]: r for i, r in zip(idx, res)}
        return out

    # ------------------------------------------------------------------ 揭晓
    def reveal(self, cases, plans, gen):
        recs = []
        for c, p, g0 in zip(cases, plans, gen["G0"]):
            main = candidate(g0["herbs"], "G0", self.cats) if g0["ok"] else None
            full = assemble(main, p["alts"], self.o["k_max"])
            scores = {x["source"]: self.judge.scores(x["herbs"], c.herbs) for x in [main] + p["alts"] if x}
            f1 = {s: v["f1"] for s, v in scores.items()}
            if main is None:
                f1["G0"] = 0.0
            # 实际输出集合的前 k 个（主方失败时由备选顶上）
            f1_at = [max([0.0] + [f1[x["source"]] for x in full[:k]]) for k in range(1, self.o["k_max"] + 1)]
            for d, v in p["docs"].items():
                self.ledger.use(d, v)
            if p["drop"]:
                alt = gen["G0_drop"][c.cid]
                with_ = self._triple(main, p, c)
                m2 = candidate(alt["herbs"], "G0", self.cats) if alt["ok"] else None
                without = self._triple(m2, p, c)
                self.ledger.pair(p["drop"], p["docs"][p["drop"]], c.cid, with_, without)
            noskill = gen["G0_noskill"].get(c.cid, g0) if p["curve"] else None
            gold_vec = self.cats.vec(c.herbs)
            best = max(f1, key=f1.get)
            recs.append({"cid": c.cid, "cat": c.cat, "text": self.res.text(c), "gold": list(c.herbs), "precedent": p["precedent"],
                         "u": p["u"], "c1_sim": p["c1_sim"], "k": p["k"], "output": [x["source"] for x in full[:p["k"]]],
                         "scores": f1, "f1_at": f1_at, "f1_at_k": f1_at[p["k"] - 1],
                         "category_f1": scores["G0"]["category_f1"] if "G0" in scores else 0.0,
                         "g0_len": len(g0["herbs"]), "gold_principle": self.cats.cat_set(gold_vec), "best_source": best,
                         "docs": p["docs"], "drop": p["drop"],
                         "noskill_f1": self.judge.scores(noskill["herbs"], c.herbs, noskill["ok"])["f1"] if noskill else None})
        return recs

    def _triple(self, main, p, c):
        s = self.judge.scores(main["herbs"], c.herbs) if main else {"f1": 0.0, "category_f1": 0.0}
        full = assemble(main, p["alts"], p["k"])
        at_k = max([self.judge.scores(x["herbs"], c.herbs)["f1"] for x in full] + [0.0])
        return {"f1": s["f1"], "f1_at_k": at_k, "category_f1": s["category_f1"]}

    # ------------------------------------------------------------------ 整理与止损
    def maintain(self, recs):
        o = self.o
        self.counters["since_general"] += len(recs)
        for r in recs:
            key = str(r["cat"])
            self.counters["since_cat"][key] = self.counters["since_cat"].get(key, 0) + 1
        due = []
        if self.counters["since_general"] >= o["curate_general_every"] and len(self.records) >= o["min_curate_cases"]:
            due.append("general")
            self.counters["since_general"] = 0
        for key, n in list(self.counters["since_cat"].items()):
            pool = [r for r in self.records if str(r["cat"]) == key]
            if n >= o["curate_cat_every"] and len(pool) >= o["min_curate_cases"]:
                due.append(f"cat_{key}")
                self.counters["since_cat"][key] = 0
        for doc in due:
            self._curate(doc)
        if o["stop_loss"]:
            for doc, e in self.lib.index.items():
                if e["version"] and self.ledger.should_revert(doc, e["version"], o["min_pairs"]):
                    bad, back = self.lib.revert(doc, "stop_loss", len(self.records))
                    self.ledger.event(doc, bad, f"止损：第 {len(self.records)} 例时退回 v{back}")
                    LOG.warning("止损：%s v%d → v%d", doc, bad, back)

    def _curate(self, doc):
        if doc == "general":
            pool, (stats, att) = self.records, general_stats(self.records)
        else:
            pool = [r for r in self.records if f"cat_{r['cat']}" == doc]
            stats, att = category_stats(pool, self.cats, self.res)
        worst = sorted(pool, key=lambda r: r["scores"].get("G0", 0) - max(r["scores"].values()))[: self.o["examples"]]
        examples = [f"- {r['text'][:80]}｜原方类别 {'、'.join(r['gold_principle'])}｜最接近：{r['best_source']}"
                    f"（{r['scores'][r['best_source']]:.2f}），主方 {r['scores'].get('G0', 0):.2f}" for r in worst]
        cur_v = self.lib.current(doc)
        result = curate(self.curator_llm, doc, stats, examples, self.lib.text(doc), self.ledger.lines(doc))
        log = {"doc": doc, "at_case": len(self.records), "action": result["action"], "changes": result["changes"],
               "error": result["error"]}
        if result["action"] == "rewrite":
            errs = validate(doc, result["document"], stats)
            log["validation"] = errs
            if not errs:
                v, _ = self.lib.new_version(doc, result["document"], att, result["changes"], len(self.records))
                log["version"] = v
        elif result["action"] == "delete" and cur_v:
            v, _ = self.lib.new_version(doc, "", att, result["changes"] or "删除", len(self.records))
            log["version"] = v
        with open(self.dir / "curation_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**log, "stats": stats}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ 主循环
    def run(self, max_batches=None):
        B = self.o["batch"]
        done = 0
        while self.cursor * B < len(self.ids) and (max_batches is None or done < max_batches):
            b = self.cursor
            cases = self.res.get(self.ids[b * B:(b + 1) * B])
            ppath, gpath = self.dir / "plans" / f"b{b:05d}.json", self.dir / "outputs" / f"b{b:05d}.json"
            if ppath.exists():
                plans = json.loads(ppath.read_text(encoding="utf-8"))
            else:
                plans = self.plan(cases)
                atomic_json(ppath, plans)
            if gpath.exists():
                gen = json.loads(gpath.read_text(encoding="utf-8"))
            else:
                gen = self.generate(cases, plans)
                atomic_json(gpath, gen)
            recs = self.reveal(cases, plans, gen)
            self.records += recs
            self.memory.add(cases)
            if len(self.records) >= self.o["fit_after"]:
                tail = self.records
                fit = fit_thresholds([r["u"][self.o["u_def"]] for r in tail], [r["f1_at"] for r in tail], self.o["budget"])
                self.thresholds = [fit[0], fit[1]]
            self.maintain(recs)
            self.curve.append(self._curve_point())
            self._commit(recs)
            done += 1
            LOG.info("批 %d：累计 %d 例，F1@1 %.3f，F1@K %.3f，平均 %.2f 方", b, len(self.records), self.curve[-1]["f1_at_1"],
                     self.curve[-1]["f1_at_k"], self.curve[-1]["mean_k"])
        return self.cursor * B >= len(self.ids)

    def _curve_point(self):
        r = self.records
        sub = [x for x in r if x["noskill_f1"] is not None]
        return {"n": len(r), "f1_at_1": float(np.mean([x["f1_at"][0] for x in r])),
                "f1_at_k": float(np.mean([x["f1_at_k"] for x in r])), "mean_k": float(np.mean([x["k"] for x in r])),
                "copy_c1": float(np.mean([x["scores"].get("G1:C1", 0.0) for x in r])),
                "curve_n": len(sub), "curve_skill": float(np.mean([x["scores"]["G0"] for x in sub])) if sub else None,
                "curve_memory_only": float(np.mean([x["noskill_f1"] for x in sub])) if sub else None,
                "docs_active": sum(self.lib.active(d) for d in self.lib.index), "cost_usd": self.cost()}

    def cost(self):
        return round(sum(x.usage.summary().get("total", {}).get("cost_usd", 0.0) for x in (self.llm, self.curator_llm)), 4)
