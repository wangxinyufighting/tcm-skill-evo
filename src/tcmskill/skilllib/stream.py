"""主循环、提交与续跑（第 3 版 15.2、18）。每处理完一个病例原子提交一次；重跑同一命令从断点继续。"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from ..config import apply_override, deep_update, to_cfg, to_plain
from ..llm import build_llm
from ..textindex import TextIndex
from ..utils import append_jsonl, read_jsonl
from . import PROTOCOL
from .blocks import resolve_block
from .card import OPS, Library
from .kb import PTMKnowledge, diagnose_contrast
from .kg import KG
from .organize import Organizer, summarize
from .reader import LLMTransportError, PrecedentMap, Reader
from .review import Reviewer, apply_review, idea_stats, update_records
from .rollout import Rollout, allocate
from .scoring import RANK_KS, bucket_solutions, score, submit_metrics
LOG = logging.getLogger(__name__)
NON_PROTOCOL = ("n_stream", "workers", "log_every", "snapshot_every")


# ---------------------------------------------------------------------- 配置与工具
def load_config(path="configs/default.yaml", overrides=(), skilllib_path="configs/skilllib.yaml"):
    """default.yaml → 合并 skilllib.yaml → 应用 --set。"""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    with open(skilllib_path, encoding="utf-8") as f:
        deep_update(cfg, yaml.safe_load(f) or {})
    for o in overrides or ():
        apply_override(cfg, o)
    return to_cfg(cfg)


def make_llm(cfg, run_dir, kind: str, temperature: float | None = None, cache_suffix: str = ""):
    """kind=agent：开方类，不开思考，默认温度 0（首次执行）；kind=review：复盘与复习，开思考。"""
    cfg = copy.deepcopy(cfg)
    cfg.llm.thinking = kind == "review"
    if kind == "agent":
        cfg.llm.temperature = 0.0 if temperature is None else float(temperature)
    if cfg.llm.provider == "mock":
        cfg.llm.cache_path = ""
    elif cache_suffix and cfg.llm.cache_path:
        root, ext = os.path.splitext(cfg.llm.cache_path)
        cfg.llm.cache_path = f"{root}{cache_suffix}{ext}"
    llm = build_llm(cfg)
    llm.call_log_path = str(Path(run_dir) / f"{kind}{cache_suffix}_calls.jsonl")
    llm.temperature_used = float(cfg.llm.temperature)
    if cfg.llm.provider == "mock":
        from .mockllm import install
        install()
    return llm


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_kg(o, root_dir="."):
    if not o["kg"]["enabled"]:
        return None
    d = Path(o["kg_dir"])
    if not d.is_absolute():
        d = Path(root_dir) / d
    if not (d / "kg_final_two_hop.txt").exists():
        raise FileNotFoundError(f"{d} 下没有 kg_final_two_hop.txt；把 entitymapping.txt、relationmapping.txt、"
                                "kg_final_two_hop.txt 放进去，或 --set skilllib.kg.enabled=false")
    return KG(d)


class Samplers:
    """重复采样：第 k 次采样用一个设了 resample_temperature 的独立实例，缓存文件带后缀 _r{k}。
    缓存键不含 meta；这样同一条思路的各次采样提示词逐字相同，又不会命中同一条缓存。"""

    def __init__(self, cfg, run_dir, temperature: float):
        self.cfg, self.dir, self.t = cfg, run_dir, float(temperature)
        self.llms: dict[int, object] = {}

    def __call__(self, k: int):
        if k not in self.llms:
            self.llms[k] = make_llm(self.cfg, self.dir, "agent", temperature=self.t, cache_suffix=f"_r{k}")
        return self.llms[k]

    def usage(self) -> dict:
        return {f"resample_{k}": llm.usage.summary() for k, llm in sorted(self.llms.items())}


# ---------------------------------------------------------------------- 主循环
class StreamRunner:
    def __init__(self, cfg, res, run_dir, agent_llm, review_llm, kg=None, samplers=None, kb=None):
        self.cfg, self.res = cfg, res
        self.o = to_plain(cfg.skilllib)
        self.dir = Path(run_dir)
        for sub in ("plans", "rollouts", "cases", "snapshots"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.agent, self.reviewer_llm = agent_llm, review_llm
        self.samplers = samplers or Samplers(cfg, self.dir, float(self.o["resample_temperature"]))
        self.kg = kg
        ptm_dir = cfg.paths.get("ptm_dir") if hasattr(cfg, "paths") and isinstance(cfg.paths, dict) else None
        self.kb = kb if kb is not None else PTMKnowledge.load(ptm_dir, res.lexicon)
        self.block = resolve_block(self.o["block_file"], res)
        stream = self.block["stream"]
        n = int(self.o["n_stream"] or 0)
        self.order = stream[:n] if n > 0 else list(stream)
        eval_cids = set(self.block["val"]) | set(self.block["dev_test"]) | set(self.block["final_test"])
        if eval_cids & set(stream):
            raise ValueError("块文件的训练流与评测列表有重叠")
        if int(self.o["n_paths"]) < 4:
            raise ValueError("skilllib.n_paths 不得小于 4")
        self.eval_cids = eval_cids
        self.reader, self.roll = Reader(res, kg, self.o), Rollout(res, self.o)
        self.review, self.organizer = Reviewer(res, kg, self.o), Organizer(res, self.o)
        self.protocol = {"protocol": PROTOCOL, "block": self.block["block"], "words": self.block.get("words"),
                         "lists": {k: digest(self.block[k]) for k in ("stream", "val", "dev_test", "final_test")},
                         "kg": kg.signature() if kg is not None else None, "model": cfg.llm.model, "provider": cfg.llm.provider,
                         "input_mode": res.input_mode,
                         "opts": {k: v for k, v in self.o.items() if k not in NON_PROTOCOL}}
        self._check_protocol()
        self._load()

    # ------------------------------------------------------------------ 持久化
    def _check_protocol(self):
        p = self.dir / "protocol.json"
        cur = json.loads(json.dumps(self.protocol, ensure_ascii=False))
        if p.exists():
            old = json.loads(p.read_text(encoding="utf-8"))
            if old != cur:
                diff = sorted(k for k in set(old) | set(cur) if old.get(k) != cur.get(k))
                raise SystemExit(f"{self.dir} 的 protocol.json 与当前设置不一致（{', '.join(diff)}），拒绝续跑；换一个 --run_name")
        else:
            atomic_json(p, cur)
            atomic_json(self.dir / "config.json", to_plain(self.cfg))

    def _load(self):
        sp = self.dir / "state.json"
        self.state = (json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else
                      {"cursor": 0, "done": [], "lib_version": 0, "organized": [], "ops": {}, "review_failed": 0, "organize": []})
        lib = None
        for name in ("library.json", "library.prev.json"):
            f = self.dir / name
            if f.exists():
                d = json.loads(f.read_text(encoding="utf-8"))
                if int(d.get("version", 0)) == int(self.state["lib_version"]):
                    lib = Library.from_json(d, self.res.vectorizer)
                    break
        if lib is None:
            if self.state["cursor"]:
                raise RuntimeError("library.json 与 state.json 的库版本对不上，无法续跑")
            lib = Library(self.res.vectorizer)
        self.lib = lib
        done = self.state["done"]
        self.case_index = TextIndex(self.res.vectorizer)
        self.case_index.add(done, [self.res.text(self.res.cases[c]) for c in done])
        self.precedents = PrecedentMap(self.res, done)
        self.rows = []
        for c in done:
            f = self.dir / "cases" / f"{c}.json"
            if f.exists():
                self.rows.append(json.loads(f.read_text(encoding="utf-8"))["summary"])

    def _commit(self):
        lib_json = self.lib.to_json()
        cur = self.dir / "library.json"
        if cur.exists():
            os.replace(cur, self.dir / "library.prev.json")
        atomic_json(cur, lib_json)
        self.state["lib_version"] = self.lib.version
        atomic_json(self.dir / "state.json", self.state)

    def _rollback(self):
        self._load()

    def case_log(self, cid, sid):
        """复习时取某张卡在某病例上当时开的方（首次执行）。"""
        f = self.dir / "cases" / f"{cid}.json"
        if not f.exists():
            return []
        for s in json.loads(f.read_text(encoding="utf-8"))["solutions"]:
            if s["id"] == sid and s["sample"] == 0:
                return s["药物"]
        return []

    # ------------------------------------------------------------------ 一个病例
    def prepare(self, case, step):
        """揭晓前：检索、读题排序、8 个位置的分配，落盘 plans/<cid>.json；已存在则读回。"""
        pf = self.dir / "plans" / f"{case.cid}.json"
        if pf.exists():
            return json.loads(pf.read_text(encoding="utf-8"))
        retr = self.reader.retrieve(case, self.case_index, self.lib, self.precedents)
        plan = self.reader.plan(self.agent, case, retr, self.lib)
        slots = allocate(retr["seeds"], plan["排序"], int(self.o["n_paths"]), self.lib)
        p = {"cid": case.cid, "step": step, "lib_version": self.lib.version, "retrieval": retr, "plan": plan, "slots": slots}
        atomic_json(pf, p)
        return p

    def rollouts(self, case, p):
        drafts = {d["编号"]: d for d in p["plan"]["临时思路"]}
        sols = self.roll.run(self.agent, self.samplers, case, p["retrieval"], self.lib, p["slots"], drafts)
        atomic_json(self.dir / "rollouts" / f"{case.cid}.json", sols)
        return sols

    def reveal(self, case, sols, plan):
        """所有方案落盘之后才读取原方，结合原方与 PTM 知识库计算多维评分。"""
        if not (self.dir / "rollouts" / f"{case.cid}.json").exists():
            raise RuntimeError("评分必须发生在各方案全部落盘之后")
        gold = case.herbs
        case_text = self.res.text(case)
        scores = [score(s["药物"], gold, self.res, kb=self.kb, case_text=case_text) for s in sols]
        first = {s["id"]: s["药物"] for s in sols if s["sample"] == 0}
        sub = submit_metrics(plan["排序"], first, int(plan["输出张数"]), gold, self.res, int(self.o["k_output"]))
        return scores, sub

    def process(self, case, step):
        p = self.prepare(case, step)
        sols = self.rollouts(case, p)
        scores, sub = self.reveal(case, sols, p["plan"])
        st = idea_stats(sols, scores)
        buckets = bucket_solutions(sols, scores, case.herbs, self.res)
        diag = diagnose_contrast(self.res.text(case), case.herbs, buckets["good"], buckets["bad"],
                                 self.res, kb=self.kb, kg=self.kg if self.o["kg"]["enabled"] else None)
        review_sols = buckets["ranked"]
        used = list(dict.fromkeys(s["id"] for s in sols if s["kind"] == "技能"))
        rv = self.review.run(self.reviewer_llm, case, review_sols, p["retrieval"], self.lib, used,
                             buckets=buckets, diagnosis=diag)
        applied = apply_review(self.lib, rv, case, step, self.res, buckets=buckets)
        records = update_records(self.lib, case.cid, sols, scores, p["plan"]["排序"])
        first = {s["id"]: sc["f1"] for s, sc in zip(sols, scores) if s["sample"] == 0}
        s0_sc = next((sc for s, sc in zip(sols, scores) if s["id"] == "S0" and s["sample"] == 0), {})
        by_kind = defaultdict(list)
        for s, sc in zip(sols, scores):
            if s["sample"] == 0:
                by_kind[s["id"] if s["kind"] == "种子" else s["kind"]].append(sc["f1"])
        spreads = [max(b["f1"]) - min(b["f1"]) for b in st.values() if len(b["f1"]) > 1]
        rank_keys = [f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")]
        merged_keys = [f"merged_{k}" for k in rank_keys]
        summary = {"cid": case.cid, "step": step, "by_kind": {k: float(np.mean(v)) for k, v in by_kind.items()},
                   "s0": first.get("S0"), "s0_soft_f1": s0_sc.get("soft_f1"), "s0_category_f1": s0_sc.get("category_f1"),
                   **{f"s0_{k}": s0_sc.get(k) for k in rank_keys},
                   "f1@1": sub["f1@1"], "f1@out": sub["f1@out"], "f1@3": sub["f1@3"],
                   "soft_f1": sub.get("soft_f1"), "category_f1@1": sub.get("category_f1@1"),
                   "category_f1@out": sub.get("category_f1@out"), "category_f1@3": sub.get("category_f1@3"),
                   **{k: sub.get(k) for k in rank_keys + merged_keys},
                   "n_out": sub["n_out"], "best": max(sc["f1"] for sc in scores),
                   "n_applicable": sum(j["适用"] for j in p["plan"]["技能判断"]), "n_drafts": len(p["plan"]["临时思路"]),
                   "n_resample": sum(s["resample"] for s in sols), "spread": float(np.mean(spreads)) if spreads else None,
                   "n_dropped": len(p["plan"]["剔除"]), "op": applied["op"], "card": applied["card"],
                   "needs_fix": applied.get("needs_fix", False), "n_candidates": len(p["retrieval"]["candidates"]),
                   "n_precedents": len(p["retrieval"]["precedents"]),
                   "n_good": len(buckets["good"]), "n_bad": len(buckets["bad"]),
                   "contrastive": buckets["contrastive"]}
        log = {"cid": case.cid, "step": step, "summary": summary, "plan": p["plan"], "submit": sub,
               "solutions": [{**s, "score": sc} for s, sc in zip(sols, scores)],
               "buckets": {"good": [g["位置"] for g in buckets["good"]], "bad": [b["位置"] for b in buckets["bad"]],
                           "noise": [n["位置"] for n in buckets["noise"]], "failed_skills": buckets["failed_skills"],
                           "contrastive": buckets["contrastive"]},
               "diagnosis": diag, "drafts": p["plan"]["临时思路"],
               "review": rv, "applied": applied, "records": records}
        atomic_json(self.dir / "cases" / f"{case.cid}.json", log)
        self.case_index.add([case.cid], [self.res.text(case)])
        self.precedents.add(case.cid)
        return summary

    # ------------------------------------------------------------------ 运行
    def run(self, max_cases: int | None = None) -> dict:
        n_new = 0
        self._maybe_organize()
        while self.state["cursor"] < len(self.order):
            if max_cases is not None and n_new >= max_cases:
                break
            cid = self.order[self.state["cursor"]]
            case = self.res.cases[cid]
            if cid in self.eval_cids:
                raise RuntimeError(f"{cid} 属于评测列表，不得入库")
            step = self.state["cursor"] + 1
            try:
                summary = self.process(case, step)
            except LLMTransportError as e:
                self._rollback()
                raise SystemExit(f"传输失败，已回滚到上次提交（{self.state['cursor']} 例）；重跑同一命令续跑。{e}") from e
            except BaseException:
                self._rollback()
                raise
            self.rows.append(summary)
            self.state["cursor"] = step
            self.state["done"].append(cid)
            ops = Counter(self.state["ops"])
            ops[summary["op"] or "未写卡"] += 1
            self.state["ops"] = dict(ops)
            self.state["review_failed"] += int(summary["op"] is None)
            self._commit()
            n_new += 1
            self._after(step)
        return self.state

    def _after(self, step):
        if step % int(self.o["log_every"]) == 0 or step == len(self.order):
            append_jsonl(str(self.dir / "stream_log.jsonl"), [self.log_line(step)])
        if step % int(self.o["snapshot_every"]) == 0:
            atomic_json(self.dir / "snapshots" / f"library_{step:05d}.json", self.lib.to_json())
        self._maybe_organize()

    def _maybe_organize(self):
        step = self.state["cursor"]
        oc = self.o["organize"]
        if not oc["enabled"] or step == 0 or step % int(oc["every"]) or step in self.state["organized"]:
            return
        try:
            events = self.organizer.run(self.reviewer_llm, self.lib, step, self.case_log)
        except LLMTransportError as e:
            self._rollback()
            raise SystemExit(f"复习时传输失败，已回滚；重跑同一命令续跑。{e}") from e
        except BaseException:
            self._rollback()
            raise
        append_jsonl(str(self.dir / "organize_log.jsonl"), [{"step": step, "events": events}])
        self.state["organized"].append(step)
        self.state["organize"].append({"step": step, **summarize(events)})
        self._commit()

    def log_line(self, step) -> dict:
        """S0、S1、S2、学到的技能、临时思路各自的平均 F1（只算首次执行）；交卷指标；最高分；张数；
        每例适用技能数、临时思路数、重复采样数；重复采样的平均 spread；库的张数；四种操作的次数。"""
        w = self.rows[-int(self.o["log_every"]):]

        def m(vals):
            vals = [v for v in vals if v is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        kinds = ("S0", "技能", "临时")
        rank_keys = [f"{m}@{k}" for k in RANK_KS for m in ("p", "r", "ndcg")]
        merged_keys = [f"merged_{k}" for k in rank_keys]
        return {"n": step, "window": len(w), "mean_f1": {k: m([r["by_kind"].get(k) for r in w]) for k in kinds},
                "f1@1": m([r["f1@1"] for r in w]), "f1@out": m([r["f1@out"] for r in w]), "f1@3": m([r["f1@3"] for r in w]),
                "f1@1_minus_s0": m([r["f1@1"] - r["s0"] for r in w if r["s0"] is not None]),
                "soft_f1": m([r.get("soft_f1") for r in w]),
                "category_f1@1": m([r.get("category_f1@1") for r in w]),
                "category_f1@out": m([r.get("category_f1@out") for r in w]),
                **{k: m([r.get(k) for r in w]) for k in rank_keys + merged_keys},
                "best_of_n": m([r["best"] for r in w]), "n_out": m([r["n_out"] for r in w]),
                "n_applicable": m([r["n_applicable"] for r in w]), "n_drafts": m([r["n_drafts"] for r in w]),
                "n_resample": m([r["n_resample"] for r in w]), "spread": m([r["spread"] for r in w]),
                "n_dropped": m([r["n_dropped"] for r in w]), "cards": self.lib.stats()["cards"],
                "ops": dict(self.state["ops"]), "lib": self.lib.stats()}


def read_log(run_dir) -> list[dict]:
    f = Path(run_dir) / "stream_log.jsonl"
    rows = {}
    for r in read_jsonl(str(f)) if f.exists() else []:
        rows[r["n"]] = r
    return [rows[k] for k in sorted(rows)]


__all__ = ["OPS", "Samplers", "StreamRunner", "load_config", "load_kg", "make_llm", "read_log"]
