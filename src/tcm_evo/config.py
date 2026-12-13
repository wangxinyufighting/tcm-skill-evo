from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import yaml

from . import PROTOCOL_VERSION
from .io import digest

DEFAULTS = {
    "seed": 42,
    "data": {"cases": "data/processed/cases.jsonl", "ptm_dir": "data/raw/PTM/data",
             "aliases": "kb/herb_aliases.json", "incompatibility": "kb/incompatibility.json",
             "merge_processed": True, "block_terms": [], "val_fraction": 0.15,
             "test_fraction": 0.15, "n_train": 1000, "n_val": 300, "n_test": 500,
             "rich_min_chars": 20},
    "kb": {"kg_dir": None, "external_kb_path": None, "external_clean_mode": "ultra", "use_frozen_semantic": False},
    "llm": {"provider": "mock", "base_url": "http://127.0.0.1:3425/v1",
            "model": "workbuddy-ai/hy4flash-free", "api_key_env": "DEEPSEEK_API_KEY",
            "workers": 4, "timeout": 300, "retries": 2, "max_tokens": 8192,
            "reasoning_effort": None,
            "json_mode": False, "strip_fences": True,
            "input_cost_per_million": 0.0, "output_cost_per_million": 0.0},
    "explorer": {"min_skill_score": 0.0, "min_skill_evidence": 1, "n_paths": 6, "eval_n_paths": 0, "max_skills": 3,
                 "use_case_rag": False, "max_drafts": 3,
                 "resample_temp": 0.7, "k_output": 3, "case_rag_k": 5,
                 "structured": True, "max_herbs": 30, "strict_vocab": False,
                 "consensus_synthesis": False, "use_corpus_prior": False, "use_neural_prior": False,
                 "pure_skill": False, "inject_kg_context": True, "use_skillgraph": True, "use_rulebook": False, "w_rulebook": 0.0,
                 "use_panel": False, "w_panel": 1.45, "use_hyde": False,
                 "w_prior": 0.90, "prior_gamma": 0.75, "prior_gate_c0": 0.25,
                 "w_skill": 0.08, "w_rule": 0.08,
                 "w_doctrine": 0.05, "w_pair": 0.05, "w_kb": 0.01, "w_avoid": 0.08, "w_s0": 0.70},
    "evaluator": {"kb_weight": 0.2, "gold_weights": [0.5, 0.15, 0.2, 0.15],
                  "top5_weight": 0.0,
                  "kb_tau": 0.15, "gold_calibration": True, "risk_penalty": 0.15,
                  "length_penalty": 0.05, "good_margin": 0.04, "bad_gap": 0.06,
                  "noise_max_diff": 1, "multiref_thr": 0.6, "multiref_shield": True},
    "evolver": {"skip_non_contrastive": True, "consolidate_every": 40,
                "cross_case": True, "rollback": True, "rollback_min_uses": 5,
                "rollback_delta": -0.02, "differential_links": True,
                "max_card_chars": 800, "max_updates": 3,
                "distill_doctrine": False, "distill_herb_rules": False,
                "fast_min_p5": 0.0, "max_trigger_chars": 60,
                "stream_batch_size": 1, "max_fast_per_batch": 0},
    "evaluation": {"val_every": 0, "bootstrap_samples": 2000},
    "method": "kd_cse",
}


class Cfg(dict):
    def __setattr__(self, name: str, value) -> None:
        self[name] = _wrap(value)

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def get_path(self, path: str, default=None):
        value = self
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value


def _wrap(value):
    if isinstance(value, dict):
        return Cfg({key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def to_plain(value):
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_plain(item) for item in value]
    return value


def _merge(target: dict, source: dict, prefix: str = "") -> None:
    for key, value in source.items():
        if key not in target:
            raise ValueError(f"unknown configuration key: {prefix}{key}")
        if isinstance(target[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"expected mapping: {prefix}{key}")
            _merge(target[key], value, f"{prefix}{key}.")
        else:
            target[key] = value


def load_config(path: str | Path | None = None, overrides: list[str] = ()) -> Cfg:
    result = copy.deepcopy(DEFAULTS)
    if path:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError("configuration must be a mapping")
        _merge(result, payload)
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"expected key=value: {override}")
        parts, target = key.split("."), result
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise ValueError(f"unknown configuration path: {key}")
            target = target[part]
        _merge(target, {parts[-1]: yaml.safe_load(raw)})
    cfg = _wrap(result)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Cfg) -> None:
    import math

    for section, names in {
        "data": ["merge_processed"], "kb": ["use_frozen_semantic"], "llm": ["json_mode", "strip_fences"],
        "explorer": ["use_case_rag", "structured", "strict_vocab", "consensus_synthesis",
                     "use_corpus_prior", "use_neural_prior", "pure_skill", "inject_kg_context", "use_skillgraph",
                     "use_rulebook", "use_panel", "use_hyde"],
        "evaluator": ["gold_calibration", "multiref_shield"],
        "evolver": ["skip_non_contrastive", "cross_case", "rollback", "differential_links",
                    "distill_doctrine", "distill_herb_rules"],
    }.items():
        for name in names:
            if type(cfg[section][name]) is not bool:
                raise ValueError(f"{section}.{name} must be boolean")
    if type(cfg.seed) is not int:
        raise ValueError("seed must be an integer")
    if cfg.llm.reasoning_effort is not None and cfg.llm.reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("llm.reasoning_effort must be null or one of low/medium/high/xhigh/max")
    if not isinstance(cfg.data.block_terms, list) or any(not isinstance(t, str) or not t for t in cfg.data.block_terms):
        raise ValueError("block_terms must be a list of nonempty strings")
    for section, names in {"llm": ["timeout", "input_cost_per_million", "output_cost_per_million"],
                           "explorer": ["resample_temp", "min_skill_score", "w_prior", "prior_gamma",
                                        "prior_gate_c0", "w_rulebook", "w_panel", "w_skill", "w_rule",
                                        "w_doctrine", "w_pair", "w_kb", "w_avoid", "w_s0"],
                           "data": ["val_fraction", "test_fraction"],
                           "evaluator": ["kb_weight", "top5_weight", "kb_tau", "risk_penalty", "length_penalty",
                                         "good_margin", "bad_gap", "multiref_thr"],
                           "evolver": ["rollback_delta", "fast_min_p5"]}.items():
        for name in names:
            value = cfg[section][name]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{section}.{name} must be a finite number")
            if name != "rollback_delta" and value < 0:
                raise ValueError(f"{section}.{name} must be nonnegative")
    if cfg.llm.timeout <= 0 or not 0 <= cfg.explorer.resample_temp <= 2:
        raise ValueError("timeout must be positive and resample_temp must be in [0, 2]")
    if cfg.method not in {"kd_cse", "s0", "case_rag", "copy_top3", "resample", "reflexion", "expel", "naive_contrastive"}:
        raise ValueError("unsupported method")

    for section, names in {
        "llm": ["workers", "max_tokens"],
        "explorer": ["n_paths", "max_skills", "k_output", "max_herbs", "case_rag_k", "min_skill_evidence"],
        "evolver": ["consolidate_every", "rollback_min_uses", "max_card_chars", "max_updates",
                    "max_trigger_chars", "stream_batch_size"],
    }.items():
        for name in names:
            value = cfg[section][name]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{section}.{name} must be a positive integer")
    for section, names in {"data": ["n_train", "n_val", "n_test", "rich_min_chars"],
                           "llm": ["retries"], "explorer": ["eval_n_paths", "max_drafts"],
                           "evaluator": ["noise_max_diff"],
                           "evolver": ["max_fast_per_batch"],
                           "evaluation": ["val_every", "bootstrap_samples"]}.items():
        for name in names:
            if type(cfg[section][name]) is not int or cfg[section][name] < 0:
                raise ValueError(f"{section}.{name} must be a nonnegative integer")
    weights = cfg.evaluator.gold_weights
    if (not isinstance(weights, list) or len(weights) != 4
            or any(not isinstance(x, (float, int)) or not math.isfinite(x) or x < 0 for x in weights)
            or abs(sum(weights) - 1) > 1e-8):
        raise ValueError("gold_weights must contain four nonnegative weights summing to one")
    for name in ("kb_weight", "top5_weight", "good_margin", "bad_gap", "multiref_thr"):
        if not 0 <= cfg.evaluator[name] <= 1:
            raise ValueError(f"evaluator.{name} must be in [0, 1]")
    if not 0 < cfg.evaluator.kb_tau <= 1:
        raise ValueError("kb_tau must be in (0, 1]")
    if not 0 <= cfg.data.val_fraction < 1 or not 0 <= cfg.data.test_fraction < 1:
        raise ValueError("split fractions must be in [0, 1)")
    if cfg.data.val_fraction + cfg.data.test_fraction >= 1:
        raise ValueError("split fractions must leave training groups")
    if cfg.explorer.k_output > cfg.explorer.n_paths or cfg.explorer.max_drafts > 3:
        raise ValueError("k_output must not exceed n_paths; max_drafts must not exceed 3")
    if cfg.kb.external_clean_mode not in {"ultra", "strict", "full"}:
        raise ValueError("kb.external_clean_mode must be ultra, strict, or full")
    if cfg.llm.provider not in {"mock", "openai_compatible"}:
        raise ValueError("unsupported LLM provider")
    if cfg.explorer.pure_skill:
        assert_pure_skill_config(cfg)


def assert_pure_skill_config(cfg: Cfg) -> None:
    """Hard purity guard for explorer.pure_skill=true: forbid non-pure components at config level."""
    violations: list[str] = []
    if not cfg.explorer.use_skillgraph:
        violations.append("explorer.use_skillgraph must be true")
    for flag in (
        "use_rulebook", "use_corpus_prior", "use_neural_prior",
        "use_panel", "use_case_rag", "use_hyde",
    ):
        if cfg.explorer[flag]:
            violations.append(f"explorer.{flag} must be false")
    if cfg.kb.use_frozen_semantic:
        violations.append("kb.use_frozen_semantic must be false")
    if cfg.kb.external_kb_path is not None:
        violations.append("kb.external_kb_path must be null")
    if cfg.explorer.w_rulebook != 0:
        violations.append("explorer.w_rulebook must be 0")
    if cfg.explorer.w_prior != 0:
        violations.append("explorer.w_prior must be 0")
    if violations:
        raise ValueError("pure_skill config violation: " + "; ".join(violations))


def assert_pure_skill_runtime(cfg: Cfg, kb, *, prior=None, rulebook=None) -> None:
    """Hard runtime object guard for explorer.pure_skill=true."""
    if not getattr(cfg.explorer, "pure_skill", False):
        return
    assert_pure_skill_config(cfg)
    violations: list[str] = []
    if rulebook is not None:
        violations.append("rulebook object must be None")
    if prior is not None:
        violations.append("prior object must be None")
    if getattr(kb, "external_kb", None) is not None:
        violations.append("kb.external_kb must be None")
    sem = getattr(kb, "semantic", None)
    if sem is not None and getattr(sem, "available", False):
        violations.append("kb.semantic must be disabled")
    if violations:
        raise ValueError("pure_skill runtime violation: " + "; ".join(violations))


def component_manifest(cfg: Cfg) -> dict:
    """Explicit component switch manifest signed into protocol.json for auditability."""
    return {
        "pure_skill": bool(getattr(cfg.explorer, "pure_skill", False)),
        "inject_kg_context": bool(getattr(cfg.explorer, "inject_kg_context", True)),
        "use_skillgraph": bool(getattr(cfg.explorer, "use_skillgraph", True)),
        "use_rulebook": bool(getattr(cfg.explorer, "use_rulebook", False)),
        "w_rulebook": float(getattr(cfg.explorer, "w_rulebook", 0.0)),
        "use_frozen_semantic": bool(getattr(cfg.kb, "use_frozen_semantic", False)),
        "external_kb_path": getattr(cfg.kb, "external_kb_path", None),
        "kg_dir": getattr(cfg.kb, "kg_dir", None),
        "use_corpus_prior": bool(getattr(cfg.explorer, "use_corpus_prior", False)),
        "use_neural_prior": bool(getattr(cfg.explorer, "use_neural_prior", False)),
        "w_prior": float(getattr(cfg.explorer, "w_prior", 0.0)),
        "use_panel": bool(getattr(cfg.explorer, "use_panel", False)),
        "use_case_rag": bool(getattr(cfg.explorer, "use_case_rag", False)),
        "use_hyde": bool(getattr(cfg.explorer, "use_hyde", False)),
        "consensus_synthesis": bool(getattr(cfg.explorer, "consensus_synthesis", False)),
        "eval_n_paths": int(getattr(cfg.explorer, "eval_n_paths", 0)),
    }


def protocol_signature(cfg: Cfg, resources: dict | None = None) -> dict:
    root = Path(__file__).parent
    source = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob("*.py"))}
    plain_cfg = to_plain(cfg)
    hash_cfg = copy.deepcopy(plain_cfg)
    if isinstance(hash_cfg.get("llm"), dict):
        for runtime_key in ("workers", "timeout", "retries"):
            hash_cfg["llm"].pop(runtime_key, None)
    manifest = component_manifest(cfg)
    payload = {"version": PROTOCOL_VERSION, "config": hash_cfg, "component_manifest": manifest,
               "implementation": source, "resources": resources or {}}
    return {"version": PROTOCOL_VERSION, "config": plain_cfg, "component_manifest": manifest,
            "implementation": source, "resources": resources or {},
            "signature": digest(payload)}
