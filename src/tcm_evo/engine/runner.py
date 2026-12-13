from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import protocol_signature
from ..data.dataset import RevealedHistory, _check_ids
from ..eval.baselines import BaselineMemory
from ..eval.evaluator import aggregate, case_metrics, evaluate_frozen
from ..io import digest, directory_lock, read_json, save_json
from ..skill.graph import SkillGraph
from ..types import Prescription
from .evaluator import Evaluator
from .evolver import Evolver
from .explorer import Explorer


class StreamRunner:
    """state.json is the sole commit record; library.json is a repairable projection."""

    def __init__(self, cfg, kb, llm, cases, run_dir: str | Path, *, resources: dict | None = None,
                 val_cases=(), hook=None):
        cfg = copy.deepcopy(cfg)
        self.cfg, self.kb, self.llm = cfg, kb, llm
        self.cases, self.val_cases, self.hook = list(cases), list(val_cases), hook
        _check_ids(self.cases)
        if any(case.split != "train" for case in self.cases):
            raise ValueError("stream accepts only train cases")
        self.root = Path(run_dir)
        self.resources = resources or {}
        self.protocol = protocol_signature(cfg, {**self.resources, "kb": kb.signature(),
            "stream": [case.public() for case in self.cases], "val": [case.public() for case in self.val_cases]})
        self.explorer, self.evaluator, self.evolver = Explorer(cfg, kb, llm), Evaluator(cfg, kb), Evolver(cfg, kb, llm)
        with directory_lock(self.root):
            protocol_path = self.root / "protocol.json"
            if protocol_path.exists():
                if read_json(protocol_path)["signature"] != self.protocol["signature"]:
                    raise ValueError("protocol, implementation, data or knowledge changed; use a new run directory")
            else:
                if (self.root / "state.json").exists():
                    raise ValueError("checkpoint exists without its protocol")
                save_json(protocol_path, self.protocol)
            if not (self.root / "state.json").exists():
                save_json(self.root / "state.json", {"protocol": self.protocol["signature"], "next_index": 0,
                    "graph": SkillGraph().to_dict(), "history": [], "window": [], "results": [], "baseline_rules": []})
            self._restore()

    def _restore(self) -> None:
        self.state = read_json(self.root / "state.json")
        if self.state.get("protocol") != self.protocol["signature"]:
            raise ValueError("checkpoint protocol mismatch")
        index = self.state["next_index"]
        if not 0 <= index <= len(self.cases) or len(self.state["results"]) != index:
            raise ValueError("inconsistent checkpoint cursor")
        self.graph = SkillGraph.from_dict(self.state["graph"])
        self.history = RevealedHistory(self.state["history"])
        if set(self.history.rows) != {case.cid for case in self.cases[:index]}:
            raise ValueError("checkpoint history is not the committed stream prefix")
        self.baseline = BaselineMemory(self.state["baseline_rules"])
        self.graph.save(self.root / "library.json")

    def _event(self, event: str, case=None) -> None:
        if self.hook:
            self.hook(event, case, self)

    def _validate(self, step: int, *, verbose: bool = True) -> None:
        every = self.cfg.evaluation.val_every
        if not every or not self.val_cases or step % every:
            return
        out = self.root / "validation" / f"step_{step:06d}"
        if not (out / "results.json").exists():
            t0 = time.monotonic()
            if verbose:
                print(f"[tcm_evo] validation step={step} (n_val={len(self.val_cases)})...", flush=True)
            res = evaluate_frozen(self.cfg, self.kb, self.llm, self.graph, self.history,
                                  self.val_cases, out, baseline=self.baseline, resources=self.resources)
            if verbose:
                s = res["summary"]["all"]
                print(f"[tcm_evo] validation step={step} done in {time.monotonic() - t0:.1f}s | "
                      f"p@5={s.get('p@5', 0.0):.4f} r@5={s.get('r@5', 0.0):.4f} "
                      f"f1@1={s.get('f1@1', 0.0):.4f} s0_p@5={s.get('s0_p@5', 0.0):.4f} s0_r@5={s.get('s0_r@5', 0.0):.4f}", flush=True)

    def run(self, *, stop_after: int | None = None, progress_every: int = 10) -> dict:
        stop = len(self.cases) if stop_after is None else min(stop_after, len(self.cases))
        if stop < 0:
            raise ValueError("stop_after must be nonnegative")
        verbose = progress_every > 0
        with directory_lock(self.root):
            self._restore()
            start_idx = self.state["next_index"]
            t_start = time.monotonic()
            if verbose:
                active = sum(c.status == "active" for c in self.graph.cards.values())
                print(f"[tcm_evo] start run={self.root} method={self.cfg.method} "
                      f"cursor={start_idx}->{stop} active_skills={active}", flush=True)
            self._validate(start_idx, verbose=verbose)
            batch_size = int(getattr(self.cfg.evolver, "stream_batch_size", 1))
            max_fast = int(getattr(self.cfg.evolver, "max_fast_per_batch", 0))
            if batch_size <= 1 or self.cfg.method != "kd_cse":
                for index in range(start_idx, stop):
                    case = self.cases[index]
                    try:
                        context = digest({"protocol": self.protocol["signature"], "index": index,
                                          "graph": self.graph.to_dict(), "baseline": self.baseline.rules})
                        path = self.root / "rollouts" / f"{case.cid}.json"
                        if path.exists():
                            rollout = read_json(path)
                            if rollout.get("context") != context or rollout.get("case") != case.public():
                                raise ValueError("uncommitted rollout does not match checkpoint context")
                        else:
                            rollout = self.explorer.explore(case, self.graph, self.history, self.baseline)
                            rollout["context"] = context
                            save_json(path, rollout)
                        self._event("after_rollout", case)
                        # This is the first access to this case's labels in the online loop.
                        gold = list(case.herbs)
                        seen = self.history.references(case)
                        prescriptions = [Prescription.from_dict(p) for p in rollout["candidates"]]
                        buckets = self.evaluator.bucket(prescriptions, case.text, gold, seen)
                        row = case_metrics(case, gold, rollout, buckets, self.kb, seen)
                        if self.cfg.method == "kd_cse":
                            evolution = self.evolver.fast(case, gold, prescriptions, buckets, self.graph, set(self.history.rows))
                            window = self.state["window"] + [evolution.pop("record")]
                        else:
                            evolution = self.baseline.update(case, gold, prescriptions, self.llm, self.cfg.method)
                            window = []
                        self.history.add(case, gold, revealed=True)
                        slow = {}
                        if self.cfg.method == "kd_cse" and (index + 1) % self.cfg.evolver.consolidate_every == 0:
                            t_slow = time.monotonic()
                            slow = self.evolver.slow(self.graph, window, set(self.history.rows), index + 1)
                            window = []
                            if verbose:
                                n_up = sum(not str(u.get("action", "")).startswith("rejected") for u in slow.get("updates", []))
                                n_rb = len(slow.get("rollback", []))
                                active = sum(c.status == "active" for c in self.graph.cards.values())
                                print(f"[tcm_evo] consolidate step={index + 1} in {time.monotonic() - t_slow:.1f}s | "
                                      f"updates={n_up} rollbacks={n_rb} active_skills={active}", flush=True)
                        row["n_skills"] = sum(card.status == "active" for card in self.graph.cards.values())
                        self._event("after_evolution", case)
                        save_json(self.root / "reviews" / f"{case.cid}.json",
                                  {"gold": gold, "buckets": buckets.to_dict(), "fast": evolution, "slow": slow})
                        committed = {"protocol": self.protocol["signature"], "next_index": index + 1,
                                     "graph": self.graph.to_dict(), "history": self.history.to_list(),
                                     "window": window, "results": self.state["results"] + [row],
                                     "baseline_rules": self.baseline.rules}
                        self._event("before_commit", case)
                        save_json(self.root / "state.json", committed)
                        self.state = committed
                        self._event("after_commit", case)
                        self.graph.save(self.root / "library.json")
                        step = index + 1
                        done_now = step - start_idx
                        if verbose and (done_now == 1 or step % progress_every == 0 or step == stop):
                            recent = self.state["results"][-min(progress_every, len(self.state["results"])):]
                            p5_mean = sum(r["metrics"]["p@5"] for r in recent) / len(recent)
                            r5_mean = sum(r["metrics"]["r@5"] for r in recent) / len(recent)
                            f1_mean = sum(r["metrics"]["f1@1"] for r in recent) / len(recent)
                            diff_mean = sum(r["metrics"]["diff_s0"] for r in recent) / len(recent)
                            con_rate = sum(r["metrics"]["contrastive"] for r in recent) / len(recent)
                            elapsed = time.monotonic() - t_start
                            eta = elapsed * (stop - step) / max(1, done_now)
                            print(f"[tcm_evo] {step}/{stop} ({100 * step / max(1, stop):.1f}%) | "
                                  f"p@5={p5_mean:.4f} r@5={r5_mean:.4f} f1@1={f1_mean:.4f} diff_s0={diff_mean:+.4f} contrast={100 * con_rate:.0f}% | "
                                  f"skills={row['n_skills']} | {elapsed:.1f}s (ETA {eta:.0f}s)", flush=True)
                        self._validate(step, verbose=verbose)
                    except BaseException:
                        self._restore()
                        raise
            else:
                # Window-parallel prequential streaming: all rollouts in a window use the exact same
                # frozen skill snapshot and persist to disk BEFORE any gold in the window is revealed.
                cursor = start_idx
                while cursor < stop:
                    next_end = min(stop, cursor + batch_size)
                    for boundary in (self.cfg.evolver.consolidate_every, self.cfg.evaluation.val_every):
                        if boundary and boundary > 0:
                            b_step = ((cursor // boundary) + 1) * boundary
                            if b_step < next_end:
                                next_end = b_step
                    batch = self.cases[cursor:next_end]
                    try:
                        snap_graph = copy.deepcopy(self.graph)
                        snap_history = copy.deepcopy(self.history)
                        snap_baseline = copy.deepcopy(self.baseline)
                        batch_ctx = digest({"protocol": self.protocol["signature"], "cursor": cursor,
                                            "graph": snap_graph.to_dict(), "baseline": snap_baseline.rules})

                        def run_rollout(case):
                            path = self.root / "rollouts" / f"{case.cid}.json"
                            if path.exists():
                                rollout = read_json(path)
                                if rollout.get("context") == batch_ctx and rollout.get("case") == case.public():
                                    return rollout
                            rollout = self.explorer.explore(case, snap_graph, snap_history, snap_baseline)
                            rollout["context"] = batch_ctx
                            save_json(path, rollout)
                            return rollout

                        case_workers = 1 if self.cfg.llm.provider == "mock" else max(1, min(3, self.cfg.llm.workers))
                        if case_workers > 1 and len(batch) > 1:
                            with ThreadPoolExecutor(max_workers=case_workers) as pool:
                                rollouts = list(pool.map(run_rollout, batch))
                        else:
                            rollouts = [run_rollout(c) for c in batch]
                        for case in batch:
                            self._event("after_rollout", case)

                        # Reveal gold sequentially after ALL batch rollouts are safely persisted to disk.
                        scored_items = []
                        for case, rollout in zip(batch, rollouts):
                            gold = list(case.herbs)
                            seen = self.history.references(case)
                            prescriptions = [Prescription.from_dict(p) for p in rollout["candidates"]]
                            buckets = self.evaluator.bucket(prescriptions, case.text, gold, seen)
                            row = case_metrics(case, gold, rollout, buckets, self.kb, seen)
                            good_u = max((buckets.scores[s].utility for s in buckets.good if s != "SYN"), default=0.0)
                            bad_u = min((buckets.scores[s].utility for s in buckets.bad if s != "SYN"), default=1.0)
                            gap = (good_u - bad_u) if (buckets.good and buckets.bad) else -1.0
                            scored_items.append((gap, case, gold, prescriptions, buckets, row))
                            self.history.add(case, gold, revealed=True)

                        # Select top-contrast cases in the window for fast LLM evolution (or all if max_fast == 0).
                        if max_fast > 0:
                            fast_cids = {
                                item[1].cid for item in sorted(scored_items, key=lambda x: (-x[0], x[1].cid))[:max_fast]
                                if item[0] > 0
                            }
                        else:
                            fast_cids = {item[1].cid for item in scored_items}

                        window = list(self.state["window"])
                        batch_rows = []
                        revealed_set = set(self.history.rows)
                        for idx_in_batch, (_, case, gold, prescriptions, buckets, row) in enumerate(scored_items):
                            by_id = {p.slot_id: p for p in prescriptions}
                            if case.cid in fast_cids:
                                evolution = self.evolver.fast(case, gold, prescriptions, buckets, self.graph, revealed_set)
                                rec = evolution.pop("record")
                            else:
                                self.evolver._record(self.graph, prescriptions, buckets)
                                good_slots = [s for s in buckets.good if s != "SYN"] or list(buckets.good)
                                bad_slots = [s for s in buckets.bad if s != "SYN"]
                                if getattr(self.cfg.evolver, "distill_doctrine", False) or getattr(self.cfg.evolver, "distill_herb_rules", False):
                                    self.graph.ledger.update(case.text, gold, [by_id[s].herbs for s in good_slots],
                                                             [by_id[s].herbs for s in bad_slots], self.kb, split=case.split)
                                rec = {"cid": case.cid, "text": case.text, "gold": list(gold),
                                       "good": [by_id[s].to_dict() for s in good_slots],
                                       "bad": [{**by_id[s].to_dict(), "failure_type": buckets.scores[s].failure_type}
                                               for s in bad_slots],
                                       "alternative": [by_id[s].to_dict() for s in buckets.alternative],
                                       "skill_ids": sorted({p.skill_id for p in prescriptions if p.skill_id}),
                                       "protected": sorted(self.evolver._protected(prescriptions, buckets))}
                                evolution = {"status": "pooled_for_slow", "updates": []}
                            window.append(rec)
                            slow = {}
                            abs_step = cursor + idx_in_batch + 1
                            if abs_step % self.cfg.evolver.consolidate_every == 0:
                                t_slow = time.monotonic()
                                slow = self.evolver.slow(self.graph, window, revealed_set, abs_step)
                                # Keep a rolling archive of recent contrastive cases (capped at 250) so rare
                                # syndromes across all disease domains accumulate multi-case support.
                                consolidated_cids = {
                                    cid for u in slow.get("updates", [])
                                    if u.get("action") in {"create", "revise", "merge"} and u.get("sid") in self.graph.cards
                                    for cid in self.graph.cards[u["sid"]].evidence
                                }
                                window = [r for r in window if r["cid"] not in consolidated_cids and r.get("good") and r.get("bad")][-250:]
                                if verbose:
                                    n_up = sum(not str(u.get("action", "")).startswith("rejected") for u in slow.get("updates", []))
                                    n_rb = len(slow.get("rollback", []))
                                    active = sum(c.status == "active" for c in self.graph.cards.values())
                                    print(f"[tcm_evo] consolidate step={abs_step} in {time.monotonic() - t_slow:.1f}s | "
                                          f"updates={n_up} rollbacks={n_rb} active_skills={active}", flush=True)
                            row["n_skills"] = sum(card.status == "active" for card in self.graph.cards.values())
                            batch_rows.append(row)
                            save_json(self.root / "reviews" / f"{case.cid}.json",
                                      {"gold": gold, "buckets": buckets.to_dict(), "fast": evolution, "slow": slow})
                        self._event("after_evolution", batch[-1])
                        committed = {"protocol": self.protocol["signature"], "next_index": next_end,
                                     "graph": self.graph.to_dict(), "history": self.history.to_list(),
                                     "window": window, "results": self.state["results"] + batch_rows,
                                     "baseline_rules": self.baseline.rules}
                        self._event("before_commit", batch[-1])
                        save_json(self.root / "state.json", committed)
                        self.state = committed
                        self._event("after_commit", batch[-1])
                        self.graph.save(self.root / "library.json")
                        if next_end in {50, 100, 150, 250, 500, 1000}:
                            self.graph.save(self.root / "snapshots" / f"library_{next_end:06d}.json")
                        cursor = next_end
                        done_now = cursor - start_idx
                        if verbose:
                            recent = self.state["results"][-len(batch_rows):]
                            p5_mean = sum(r["metrics"]["p@5"] for r in recent) / len(recent)
                            r5_mean = sum(r["metrics"]["r@5"] for r in recent) / len(recent)
                            f1_mean = sum(r["metrics"]["f1@1"] for r in recent) / len(recent)
                            diff_mean = sum(r["metrics"]["diff_s0"] for r in recent) / len(recent)
                            con_rate = sum(r["metrics"]["contrastive"] for r in recent) / len(recent)
                            elapsed = time.monotonic() - t_start
                            eta = elapsed * (stop - cursor) / max(1, done_now)
                            print(f"[tcm_evo] {cursor}/{stop} ({100 * cursor / max(1, stop):.1f}%) | "
                                  f"p@5={p5_mean:.4f} r@5={r5_mean:.4f} f1@1={f1_mean:.4f} diff_s0={diff_mean:+.4f} contrast={100 * con_rate:.0f}% | "
                                  f"skills={batch_rows[-1]['n_skills']} | {elapsed:.1f}s (ETA {eta:.0f}s)", flush=True)
                        self._validate(cursor, verbose=verbose)
                    except BaseException:
                        self._restore()
                        raise
            if verbose:
                print(f"[tcm_evo] finished completed={self.state['next_index']} total={time.monotonic() - t_start:.1f}s", flush=True)
            summary = {"method": self.cfg.method, "mock": self.cfg.llm.provider == "mock",
                       "completed": self.state["next_index"], "summary": aggregate(self.state["results"]),
                       "cases": self.state["results"]}
            save_json(self.root / "metrics.json", summary)
            save_json(self.root / "usage.json", self.llm.usage_snapshot())
            return summary
