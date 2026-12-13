from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from .config import assert_pure_skill_runtime, load_config, protocol_signature
from .data.dataset import load_cases, load_raw_ptm, split_cases
from .data.lexicon import HerbLexicon, IncompatibilityChecker
from .engine.runner import StreamRunner
from .eval.baselines import BaselineMemory, METHODS
from .eval.evaluator import evaluate_frozen, export_blind_review
from .io import read_json, save_json
from .kb.store import TCMKnowledgeBase
from .llm import make_llm
from .skill.graph import SkillGraph
from .skill.prior import CorpusSkillPrior
from .skill.rulebook import TCMRuleBook


def resources_from_config(cfg):
    lexicon = HerbLexicon.load(Path(cfg.data.ptm_dir) / "herbs_contains.txt", cfg.data.aliases,
                              cfg.data.merge_processed)
    safety = IncompatibilityChecker.load(cfg.data.incompatibility, lexicon)
    use_sem = bool(getattr(cfg.kb, "use_frozen_semantic", False)) and cfg.llm.provider != "mock"
    kb = TCMKnowledgeBase.load(
        cfg.data.ptm_dir, lexicon, safety, cfg.kb.kg_dir,
        external_kb_path=getattr(cfg.kb, "external_kb_path", None),
        external_clean_mode=getattr(cfg.kb, "external_clean_mode", "ultra"),
        use_frozen_semantic=use_sem,
    )
    exclusions = []
    cases = (load_cases(cfg.data.cases, lexicon, audit=exclusions) if cfg.data.cases
             else load_raw_ptm(cfg.data.ptm_dir, lexicon, audit=exclusions))
    splits = split_cases(cases, cfg)
    paths = [Path(cfg.data.aliases), Path(cfg.data.incompatibility),
             Path(cfg.data.ptm_dir) / "herbs_contains.txt"]
    if cfg.data.cases:
        paths.append(Path(cfg.data.cases))
    else:
        paths.extend(Path(cfg.data.ptm_dir) / name for name in ("prescriptions.txt", "symptom_contains.txt"))
    signatures = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    signatures["excluded_cases"] = exclusions
    return kb, splits, signatures


def train_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="KD-CSE prequential skill evolution")
    parser.add_argument("--config", default="configs/tcm_evo.yaml")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--run_name")
    destination.add_argument("--out")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"])
    parser.add_argument("--method", choices=sorted(METHODS))
    parser.add_argument("--n_stream", type=int, help="cumulative stopping point; omitted resumes to the end")
    parser.add_argument("--log_every", type=int, default=10, help="print progress every N cases (0 to disable)")
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)
    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    if args.method:
        overrides.append(f"method={args.method}")
    cfg = load_config(args.config, overrides)
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}):
        parser.error("--run_name must be a single directory name; use --out for a path")
    out = Path(args.out) if args.out else Path("runs") / args.run_name
    if args.log_every > 0:
        print("[tcm_evo] loading dataset and knowledge base...", flush=True)
    kb, splits, signatures = resources_from_config(cfg)
    assert_pure_skill_runtime(cfg, kb)
    if args.log_every > 0:
        print(f"[tcm_evo] ready: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}", flush=True)
    if not splits["train"]:
        parser.error("the selected block/split has no training cases")
    if args.prepare_only:
        from .io import directory_lock
        with directory_lock(out):
            if (out / "state.json").exists():
                parser.error("prepare_only cannot overwrite an existing training run")
            save_json(out / "dataset_manifest.json", {"sources": signatures,
                "splits": {key: [case.public() for case in values] for key, values in splits.items()}})
        print({key: len(values) for key, values in splits.items()})
        return
    llm = make_llm(cfg, out / "llm_cache.sqlite")
    try:
        runner = StreamRunner(cfg, kb, llm, splits["train"], out,
                              resources=signatures, val_cases=splits["val"])
        save_json(out / "dataset_manifest.json", {"sources": signatures,
            "splits": {key: [case.public() for case in values] for key, values in splits.items()}})
        result = runner.run(stop_after=args.n_stream, progress_every=args.log_every)
        print({"run_dir": str(out), "completed": result["completed"], "mock": result["mock"],
               "metrics": result["summary"]["all"]})
    finally:
        llm.close()


def eval_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Frozen KD-CSE evaluation / cross-model transfer")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--run_dir")
    src_group.add_argument("--library", help="Standalone frozen library.json path (used with --config)")
    parser.add_argument("--config", default="configs/pure_skill.yaml", help="Config YAML for --library mode")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--n", type=int)
    parser.add_argument("--llm", choices=["mock", "openai_compatible"])
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--blind_review", type=int, default=0)
    args = parser.parse_args(argv)
    from .config import _wrap, validate_config
    from .data.dataset import RevealedHistory

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")

    if args.library:
        cfg = load_config(args.config, overrides)
        kb, splits, signatures = resources_from_config(cfg)
        graph = SkillGraph.load(args.library)
        history = RevealedHistory()
        baseline = BaselineMemory()
        if args.n is not None and args.n <= 0:
            parser.error("--n must be positive")
        cases = splits[args.split][:args.n]
        if not cases:
            parser.error("evaluation split is empty")
        eval_cids = {c.cid for c in cases}
        leaked = [card.sid for card in graph.cards.values() if set(card.evidence) & eval_cids]
        if leaked:
            raise ValueError(f"library leaks evaluation case IDs in cards: {leaked[:5]}")
        assert_pure_skill_runtime(cfg, kb, prior=None, rulebook=None)
        llm = make_llm(cfg, Path(args.out) / "llm_cache.sqlite")
        try:
            result = evaluate_frozen(
                cfg, kb, llm, graph, history, cases, args.out,
                baseline=baseline, source_model=cfg.llm.model,
                resources=signatures, prior=None, rulebook=None,
            )
            if args.blind_review:
                export_blind_review(graph, Path(args.out) / "blind_review", n=args.blind_review, seed=cfg.seed)
            save_json(Path(args.out) / "usage.json", llm.usage_snapshot())
            print(result["summary"])
        finally:
            llm.close()
        return

    run = Path(args.run_dir)
    training_protocol = read_json(run / "protocol.json")
    cfg = _wrap(training_protocol["config"])
    # Transfer changes inference settings, never the data partition or learned memory.
    allowed_eval_keys = {
        "kb.external_clean_mode", "kb.external_kb_path", "kb.use_frozen_semantic",
        "explorer.pure_skill", "explorer.use_case_rag", "explorer.k_output", "explorer.eval_n_paths",
        "explorer.consensus_synthesis", "explorer.use_skillgraph", "explorer.use_rulebook", "explorer.w_rulebook",
        "explorer.use_panel", "explorer.w_panel", "explorer.use_hyde",
        "explorer.use_corpus_prior", "explorer.use_neural_prior",
        "explorer.w_prior", "explorer.prior_gamma", "explorer.prior_gate_c0",
        "explorer.min_skill_score", "explorer.min_skill_evidence",
        "explorer.w_skill", "explorer.w_rule", "explorer.w_doctrine",
        "explorer.w_pair", "explorer.w_kb", "explorer.w_avoid", "explorer.w_s0",
    }
    for override in overrides:
        key = override.partition("=")[0]
        if not (key.startswith("llm.") or key in allowed_eval_keys):
            parser.error(f"frozen evaluation does not allow override: {key}")
    current = protocol_signature(cfg, training_protocol["resources"])
    if current["signature"] != training_protocol["signature"]:
        parser.error("training implementation/config changed; evaluate with the original code")
    orig_clean_mode = getattr(cfg.kb, "external_clean_mode", "ultra")
    orig_ext_path = getattr(cfg.kb, "external_kb_path", None)
    kb, splits, signatures = resources_from_config(cfg)
    expected_resources = {**signatures, "kb": kb.signature(),
                          "stream": [case.public() for case in splits["train"]],
                          "val": [case.public() for case in splits["val"]]}
    if expected_resources != training_protocol["resources"]:
        parser.error("training data or knowledge changed")
    import yaml
    for override in overrides:
        key, separator, raw = override.partition("=")
        if not separator:
            parser.error("expected key=value")
        section, name = key.split(".", 1)
        if name not in cfg[section]:
            parser.error(f"unknown override: {key}")
        cfg[section][name] = yaml.safe_load(raw)
    validate_config(cfg)
    kb_changed = (
        getattr(cfg.kb, "external_clean_mode", "ultra") != orig_clean_mode
        or getattr(cfg.kb, "external_kb_path", None) != orig_ext_path
    )
    if kb_changed:
        kb, _, _ = resources_from_config(cfg)
    state = read_json(run / "state.json")
    if state["protocol"] != training_protocol["signature"]:
        parser.error("checkpoint protocol mismatch")
    graph = SkillGraph.from_dict(state["graph"])
    history = RevealedHistory(state["history"])
    baseline = BaselineMemory(state["baseline_rules"])
    if args.n is not None and args.n <= 0:
        parser.error("--n must be positive")
    cases = splits[args.split][:args.n]
    if not cases:
        parser.error("evaluation split is empty")
    rulebook = None
    if cfg.method == "kd_cse" and getattr(cfg.explorer, "use_rulebook", False):
        # IRON RULE: Seen-only lightweight symbolic RuleBook MUST accumulate ONLY from the exact
        # revealed cases in `history.rows` (NEVER peeking at unseen training cases!).
        seen_ids = set(history.rows)
        seen_train = [c for c in splits["train"] if c.cid in seen_ids]
        if len(seen_train) != len(seen_ids):
            raise RuntimeError("revealed history does not match committed training stream prefix")
        use_sg = bool(getattr(cfg.explorer, "use_skillgraph", True))
        rb_suffix = "" if use_sg else "_nosg"
        rb_path = (
            Path(args.out) / f"rulebook_seen_{len(seen_train)}{rb_suffix}.json"
            if (kb_changed or not use_sg)
            else run / f"rulebook_seen_{len(seen_train)}.json"
        )
        if rb_path.exists():
            rulebook = TCMRuleBook.load(rb_path)
            if rulebook.n_train != len(seen_train):
                rulebook = None
        if rulebook is None:
            ledger_arg = graph.ledger if use_sg else None
            rulebook = TCMRuleBook().fit(seen_train, kb, ledger=ledger_arg)
            rulebook.save(rb_path)
        rulebook.assert_disjoint(cases)
    prior = None
    if cfg.method == "kd_cse" and getattr(cfg.explorer, "use_corpus_prior", False):
        import copy
        prior_path = run / "corpus_prior.pkl"
        if prior_path.exists():
            prior = CorpusSkillPrior.load(prior_path)
        else:
            from .data.dataset import text_key as _text_key
            full_cfg = copy.deepcopy(cfg)
            full_cfg.data.n_train = 0
            _, full_splits, _ = resources_from_config(full_cfg)
            bg_cases = ()
            if cfg.data.block_terms:
                all_cfg = copy.deepcopy(cfg)
                all_cfg.data.block_terms = []
                all_cfg.data.n_train = 0
                all_cfg.data.n_val = 0
                all_cfg.data.n_test = 0
                _, all_splits, _ = resources_from_config(all_cfg)
                excl_cids = {c.cid for sp in ("train", "val", "test") for c in full_splits[sp]}
                excl_keys = {_text_key(c.text) for sp in ("train", "val", "test") for c in full_splits[sp]}
                bg_cases = [
                    c for sp in ("train", "val", "test") for c in all_splits[sp]
                    if c.cid not in excl_cids and _text_key(c.text) not in excl_keys
                ]
            use_neural = bool(getattr(cfg.explorer, "use_neural_prior", False)) and cfg.llm.provider != "mock"
            prior = CorpusSkillPrior().fit(full_splits["train"], kb, use_neural=use_neural, background_cases=bg_cases)
            prior.save(prior_path)
        prior.assert_disjoint(cases)
    assert_pure_skill_runtime(cfg, kb, prior=prior, rulebook=rulebook)
    llm = make_llm(cfg, Path(args.out) / "llm_cache.sqlite")
    try:
        result = evaluate_frozen(cfg, kb, llm, graph, history, cases, args.out,
            baseline=baseline, source_model=training_protocol["config"]["llm"]["model"],
            resources=signatures, prior=prior, rulebook=rulebook)
        if args.blind_review:
            export_blind_review(graph, Path(args.out) / "blind_review", n=args.blind_review, seed=cfg.seed)
        save_json(Path(args.out) / "usage.json", llm.usage_snapshot())
        print(result["summary"])
    finally:
        llm.close()
