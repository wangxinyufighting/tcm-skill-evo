from __future__ import annotations

import copy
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

    def _validate(self, step: int) -> None:
        every = self.cfg.evaluation.val_every
        if not every or not self.val_cases or step % every:
            return
        out = self.root / "validation" / f"step_{step:06d}"
        if not (out / "results.json").exists():
            evaluate_frozen(self.cfg, self.kb, self.llm, self.graph, self.history,
                            self.val_cases, out, baseline=self.baseline, resources=self.resources)

    def run(self, *, stop_after: int | None = None) -> dict:
        stop = len(self.cases) if stop_after is None else min(stop_after, len(self.cases))
        if stop < 0:
            raise ValueError("stop_after must be nonnegative")
        with directory_lock(self.root):
            self._restore()
            self._validate(self.state["next_index"])
            for index in range(self.state["next_index"], stop):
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
                        slow = self.evolver.slow(self.graph, window, set(self.history.rows), index + 1)
                        window = []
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
                    self._validate(index + 1)
                except BaseException:
                    self._restore()
                    raise
            summary = {"method": self.cfg.method, "mock": self.cfg.llm.provider == "mock",
                       "completed": self.state["next_index"], "summary": aggregate(self.state["results"]),
                       "cases": self.state["results"]}
            save_json(self.root / "metrics.json", summary)
            save_json(self.root / "usage.json", self.llm.usage_snapshot())
            return summary
