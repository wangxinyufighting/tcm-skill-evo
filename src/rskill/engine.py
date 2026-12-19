"""Strict predict -> flush/fsync -> reveal -> update online execution engine."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from .schema import BaseAgent, CaseGold, CaseInput, GoldStore, MemoryState, Prediction


class OnlineEngine:
    """Enforces physical separation between pre-reveal prediction and post-reveal learning.

    Exact execution invariant for every case:
      1. `pred = agent.predict(case_input, memory)`   (no access to GoldStore)
      2. Persist `pred` to `out_path` JSONL with `flush()` + `os.fsync()`
      3. `gold = gold_store.reveal(case_input.case_id, require_persisted_file=out_path)`
      4. If `update=True`: `agent.update(memory, case_input, pred, gold)` (train split only)
    """

    def __init__(self, *, fsync: bool = True) -> None:
        self.fsync = fsync

    def _load_existing(self, out_path: Path) -> dict[str, Prediction]:
        existing: dict[str, Prediction] = {}
        if not out_path.exists():
            return existing
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pred = Prediction.from_dict(rec)
                existing[pred.case_id] = pred
        return existing

    def _append_durable(self, out_path: Path, pred: Prediction) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(pred.to_dict(), ensure_ascii=False) + "\n"
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            if self.fsync:
                os.fsync(fh.fileno())

    def run(
        self,
        cases: Sequence[CaseInput],
        gold_store: GoldStore,
        agent: BaseAgent,
        memory: MemoryState,
        out_path: str | Path,
        *,
        update: bool = False,
        workers: int = 1,
        resume: bool = True,
    ) -> tuple[dict[str, Prediction], dict[str, CaseGold]]:
        """Run online streaming (`update=True`) or frozen eval (`update=False`)."""
        path = Path(out_path)
        if not update:
            memory.assert_disjoint_from(list(cases))
        else:
            if workers != 1:
                raise ValueError("Online streaming (update=True) must run sequentially with workers=1")
            if any(c.split != "train" for c in cases):
                raise ValueError("Online streaming (update=True) accepts ONLY train split cases")

        existing = self._load_existing(path) if resume else {}
        if not resume and path.exists():
            path.unlink()

        preds: dict[str, Prediction] = {}
        golds: dict[str, CaseGold] = {}

        if not update and workers > 1:
            # Frozen parallel prediction: every prediction is durably flushed before ANY gold is revealed.
            write_lock = threading.Lock()
            to_run = [c for c in cases if c.case_id not in existing]
            for c in cases:
                if c.case_id in existing:
                    preds[c.case_id] = existing[c.case_id]

            def _predict_and_save(c: CaseInput) -> tuple[str, Prediction]:
                pred = agent.predict(c, memory)
                with write_lock:
                    self._append_durable(path, pred)
                return c.case_id, pred

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for cid, pred in pool.map(_predict_and_save, to_run):
                    preds[cid] = pred

            # Reveal gold strictly AFTER all predictions are durably on disk.
            for c in cases:
                golds[c.case_id] = gold_store.reveal(c.case_id, require_persisted_file=path)
            return preds, golds

        # Strict sequential online / frozen loop
        for c in cases:
            if c.case_id in existing:
                pred = existing[c.case_id]
            else:
                pred = agent.predict(c, memory)
                self._append_durable(path, pred)
            preds[c.case_id] = pred
            gold = gold_store.reveal(c.case_id, require_persisted_file=path)
            golds[c.case_id] = gold
            if update:
                agent.update(memory, c, pred, gold)

        return preds, golds
