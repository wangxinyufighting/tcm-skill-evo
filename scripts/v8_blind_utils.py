"""Shared Frozen-Artifact Loader & Pre-Unseal Manifest Verifier for Evo-v8.8 Sealed Blind Tests.

Guarantees 100% zero post-unseal parameter/rule drift:
  1. Verifies the SHA-256 of frozen Dev evolved SOP files against `runs/v8_pre_unseal_manifest_sha256.json`.
  2. Reconstructs frozen `SkillLibrary` (`Fixed-Milestone e-BH` primary & `Online e-LOND` secondary)
     verbatim from locked `evolved_*_sops.md` artifacts (ZERO re-evolution on blind test!).
  3. Extracts exact frozen `ACE` & `HtT` playbooks by cache-backed replay against the locked Dev SQLite DB.
  4. Aggregates exact optimization compute accounting (`calls`, `prompt_tokens`, `completion_tokens`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any

import _bootstrap  # noqa: F401
from tcmskill.evo_v8.spec import FrozenSkillConfig, SkillLibrary, SkillRule


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

RTYPE_MAP = {
    "Positive Grounding Cues": "positive_cue",
    "Exclusion Boundaries": "exclusion_boundary",
    "Confusable Differentials": "confusable_differential",
    "Unit / Scope Rules": "unit_or_scope_rule",
    "Expert Overrides (Manual Hot-Edits)": "expert_override",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_artifact(rel_path: str) -> str:
    """Assert a frozen artifact matches its SHA-256 in `runs/v8_pre_unseal_manifest_sha256.json`."""
    mpath = RUNS / "v8_pre_unseal_manifest_sha256.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing pre-unseal lock manifest: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    norm = rel_path.replace("\\", "/")
    expected = manifest.get("frozen_dev_artifacts_sha256", {}).get(norm)
    if expected is None:
        raise KeyError(f"Artifact not found in pre-unseal manifest: {norm}")
    actual = sha256_file(ROOT / norm)
    if actual != expected:
        raise ValueError(f"SHA-256 DRIFT DETECTED for {norm}: expected={expected[:16]}, actual={actual[:16]}")
    return actual


def parse_frozen_sops_md(md_path: Path) -> list[dict[str, str]]:
    """Parse exact frozen rules verbatim from an `evolved_*_sops.md` artifact."""
    rules: list[dict[str, str]] = []
    cur_sid: str | None = None
    cur_rtype = "confusable_differential"
    for raw_line in md_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        m_sk = re.match(r"^## Skill SOP: .*\(`([^`]+)`\)\s*$", line)
        if m_sk:
            cur_sid = m_sk.group(1)
            continue
        m_rt = re.match(r"^-\s+\*\*([^*]+)\*\*:\s*$", line)
        if m_rt:
            cur_rtype = RTYPE_MAP.get(m_rt.group(1).strip(), "confusable_differential")
            continue
        m_r = re.match(r"^-\s+`([^`]+)`:\s*(.+?)(?:\s+_\[.*\]_)?\s*$", line)
        if m_r and cur_sid:
            rules.append(
                {
                    "skill_id": cur_sid,
                    "rule_id": m_r.group(1),
                    "rule_type": cur_rtype,
                    "statement": m_r.group(2).strip(),
                }
            )
    return rules


def load_frozen_library_from_dev_run(
    seed_lib: SkillLibrary,
    dev_dir_name: str,
    md_filename: str,
    *,
    rule_id_include_substrings: tuple[str, ...] | None = None,
) -> tuple[SkillLibrary, list[dict[str, str]], str]:
    """Verify SHA-256 lock and load exact frozen evolved rules onto a clean clone of `seed_lib`."""
    rel = f"runs/{dev_dir_name}/{md_filename}"
    digest = verify_manifest_artifact(rel)
    parsed = parse_frozen_sops_md(ROOT / rel)
    if rule_id_include_substrings is not None:
        parsed = [r for r in parsed if any(sub in r["rule_id"] for sub in rule_id_include_substrings)]
    lib = seed_lib.clone()
    cfg = FrozenSkillConfig()
    for r in parsed:
        sr = SkillRule(
            rule_id=r["rule_id"],
            skill_id=r["skill_id"],
            rule_type=r["rule_type"],
            statement=r["statement"],
            status="active",
            source="evolved",
        )
        lib.skills[sr.skill_id].add_or_consolidate_rule(sr, max_rules_per_skill=cfg.max_rules_per_skill)
    return lib, parsed, digest


def detect_cache_base_url(cache_path: Path, probe_fn_maker: Any) -> str:
    """Detect which base_url populated an existing SQLite cache so replay hits 100% offline cache."""
    candidates = [
        "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ]
    if not cache_path.exists():
        return candidates[0]
    con = sqlite3.connect(str(cache_path))
    try:
        for url in candidates:
            key = probe_fn_maker(url)
            row = con.execute("SELECT 1 FROM cache WHERE k=? LIMIT 1", (key,)).fetchone()
            if row is not None:
                return url
    finally:
        con.close()
    return candidates[0]


def make_replay_client(
    *,
    dev_cache: Path,
    tmp_cache: Path,
    replay_base_url: str,
    live_base_url: str,
    api_key: str,
    model: str,
    replay_model: str | None = None,
) -> Any:
    """Create a cached client that hits `replay_base_url`+`replay_model` keys offline and falls back to `live_base_url`+`model`."""
    from run_v8_circuit_breakers import DashScopeCachedClient

    copy_dev_cache_if_missing(dev_cache, tmp_cache)
    rmodel = replay_model or model.split("/")[-1]

    class _SafeReplayClient(DashScopeCachedClient):
        def _cache_key(self, system: str, user_text: str, max_tokens: int, temperature: float, tag: str) -> str:
            blob = json.dumps(
                {
                    "v": "v8_cb_1",
                    "base_url": replay_base_url.rstrip("/"),
                    "model": rmodel,
                    "enable_thinking": self.enable_thinking,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": system,
                    "user": user_text,
                    "tag": tag,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    return _SafeReplayClient(
        base_url=live_base_url,
        api_key=api_key,
        model=model,
        cache_path=tmp_cache,
        enable_thinking=False,
    )


def copy_dev_cache_if_missing(src_cache: Path, dst_cache: Path) -> None:
    dst_cache.parent.mkdir(parents=True, exist_ok=True)
    if src_cache.exists() and not dst_cache.exists():
        shutil.copy2(src_cache, dst_cache)


def load_dev_opt_budget(dev_dir_name: str, report_filename: str) -> dict[str, Any]:
    """Read exact optimization-phase LLM call & token totals from the locked Dev report."""
    rel = f"runs/{dev_dir_name}/{report_filename}"
    verify_manifest_artifact(rel)
    rep = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    cs = rep.get("client_stats") or {}
    return {
        "dev_run": dev_dir_name,
        "opt_live_calls": int(cs.get("misses", 0)),
        "opt_cached_calls": int(cs.get("hits", 0)),
        "opt_prompt_tokens": int(cs.get("prompt_tokens", 0)),
        "opt_completion_tokens": int(cs.get("completion_tokens", 0)),
        "opt_total_tokens": int(cs.get("prompt_tokens", 0)) + int(cs.get("completion_tokens", 0)),
        "null_proposed": int((rep.get("gate_null_elond") or {}).get("total_proposed", 0)),
        "null_accepted": int((rep.get("gate_null_elond") or {}).get("n_accepted", 0))
        + int((rep.get("gate_null_ebh") or {}).get("n_selected", 0)),
    }
