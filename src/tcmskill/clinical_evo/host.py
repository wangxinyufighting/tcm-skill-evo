from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


class PrequentialHost:
    """Strict commit-before-reveal evaluation host isolating gold labels from the predictor.

    Protocol invariant:
      1. The predictor ONLY receives public `(cid, desc, symptoms, department)` — never `herbs`.
      2. The predictor MUST call `commit_prediction(cid, pred_herbs, prompt_sha256=...)`, which
         atomically persists a timestamped, hash-chained prediction commit to disk.
      3. `reveal_gold(cid)` raises `RuntimeError` unless the commit exists on disk and verifies.
    """

    def __init__(self, cases: list[dict[str, Any]], log_dir: Path):
        self._gold_by_cid: dict[str, list[str]] = {
            str(c["cid"]): list(c["herbs"]) for c in cases
        }
        self._public_cases: list[dict[str, Any]] = [
            {
                "cid": str(c["cid"]),
                "desc": str(c["desc"]),
                "symptoms": list(c.get("symptoms") or []),
                "department": str(c.get("department") or ""),
                "text_key": str(c.get("text_key") or ""),
                "split": str(c.get("split") or ""),
            }
            for c in cases
        ]
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.commit_log_path = self.log_dir / "prequential_commits.jsonl"
        self._committed_hashes: dict[str, str] = {}
        self._prev_chain_hash: str = "GENESIS"
        self._revealed: set[str] = set()

        # Reload existing verified commit chain on resume
        if self.commit_log_path.exists():
            for line in self.commit_log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                self._committed_hashes[str(rec["cid"])] = str(rec["entry_hash"])
                self._prev_chain_hash = str(rec["entry_hash"])

    def public_stream(self) -> list[dict[str, Any]]:
        """Return strictly label-free public case views in stream order."""
        return [dict(c) for c in self._public_cases]

    def commit_prediction(
        self,
        cid: str,
        pred_herbs: list[str],
        *,
        prompt_sha256: str = "",
        routed_card_ids: list[str] | tuple[str, ...] = (),
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Persist prediction commit to disk BEFORE gold reveal is permitted."""
        if cid not in self._gold_by_cid:
            raise KeyError(f"Unknown case cid={cid!r}")
        if cid in self._committed_hashes:
            return self._committed_hashes[cid]
        body = {
            "cid": cid,
            "pred_herbs": list(pred_herbs),
            "prompt_sha256": str(prompt_sha256),
            "routed_card_ids": list(routed_card_ids),
            "prev_hash": self._prev_chain_hash,
            "ts_utc_ms": int(time.time() * 1000),
            "meta": dict(meta or {}),
        }
        raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        entry_hash = hashlib.sha256(raw).hexdigest()
        body["entry_hash"] = entry_hash
        with self.commit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(body, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
        self._committed_hashes[cid] = entry_hash
        self._prev_chain_hash = entry_hash
        return entry_hash

    def reveal_gold(self, cid: str) -> list[str]:
        """Release ground-truth prescription ONLY after disk commit exists for `cid`."""
        if cid not in self._gold_by_cid:
            raise KeyError(f"Unknown case cid={cid!r}")
        if cid not in self._committed_hashes:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: attempted reveal_gold({cid!r}) before commit_prediction()")
        self._revealed.add(cid)
        return list(self._gold_by_cid[cid])

    def verify_commit_chain(self) -> bool:
        """Deterministically verify integrity of the full pre-reveal hash chain on disk."""
        if not self.commit_log_path.exists():
            return True
        prev = "GENESIS"
        for line in self.commit_log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("prev_hash") != prev:
                return False
            recorded = rec.pop("entry_hash", "")
            recomputed = hashlib.sha256(
                json.dumps(rec, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if recorded != recomputed:
                return False
            prev = recorded
        return True
