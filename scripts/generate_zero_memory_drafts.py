#!/usr/bin/env python3
"""Generate clean, strictly zero-memory Track-1 independent LLM drafts (`d1`).

Each case is deliberated independently with ZERO playbook bullets, ZERO syndrome skills,
ZERO formula cards, and ZERO case-memory context. Results are persisted pre-reveal to
`<out>/rollouts/<cid>.json` using the exact schema expected by `run_decision_experiments.py`
and `run_hlffy.py --reuse_d1_rollouts`.

Transport/API failures (`resp.request_failed`) are never persisted as empty predictions,
so interrupted runs can resume safely by re-running the same command.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from tcm_evo.cli import resources_from_config
from tcm_evo.data.dataset import text_key
from tcm_evo.dual_skill import prompts
from tcm_evo.dual_skill.agent import install_mock_handlers, parse_deliberative_output
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS
from tcm_evo.dual_skill.io_utils import (
    digest,
    hydrate_kb_pharmacopoeia,
    load_dual_config,
    make_dual_llm,
    read_json,
    save_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate zero-memory Track-1 independent LLM drafts")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=0, help="0 = all remaining cases from --start")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache_path", default="")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.llm:
        overrides.append(f"llm.provider={args.llm}")
    cfg = load_dual_config(args.config, overrides)
    kb, splits, _ = resources_from_config(cfg)
    hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)

    rows = splits[args.split][args.start :]
    cases = rows[: args.count] if args.count > 0 else rows

    out_dir = Path(args.out)
    ro_dir = out_dir / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path) if args.cache_path else (out_dir / "llm_cache.sqlite")

    llm = make_dual_llm(cfg, cache_path)
    is_mock = hasattr(llm, "calls")
    if is_mock:
        install_mock_handlers(llm)
    vocab_text = "、".join(kb.lexicon.labels)
    cog_sig = digest({"pb": [], "syn": []})[:12]

    pending = []
    cached_n = 0
    for c in cases:
        rf = ro_dir / f"{c.cid}.json"
        if rf.exists():
            saved = read_json(rf)
            if saved.get("case") == c.public() and saved.get("zero_memory") is True and (saved.get("deliberative") or {}).get("ok"):
                cached_n += 1
                continue
        pending.append(c)

    print(
        f"[zero_mem_d1] split={args.split}[{args.start}:{args.start+len(cases)}] total={len(cases)} "
        f"already_done={cached_n} pending={len(pending)} model={cfg.llm.model}",
        flush=True,
    )
    if not pending:
        llm.close()
        return

    def _run_one(case) -> tuple[str, bool, str]:
        tkey = getattr(case, "text_key", "") or text_key(case.text)
        payload: dict = {"case_text": case.text}
        if is_mock:
            payload["vocabulary"] = kb.lexicon.labels
        req = prompts.build_deliberate_messages(payload, None if is_mock else vocab_text)
        resp = llm.chat_json(req, temperature=0.0, sample_key=f"{tkey[:16]}:dp_delib:{cog_sig}", task="deliberate")
        if getattr(resp, "request_failed", False):
            return case.cid, False, f"request_failed: {resp.error}"
        d1 = parse_deliberative_output(resp, kb)
        save_json(
            ro_dir / f"{case.cid}.json",
            {
                "case": case.public(),
                "text_key": tkey,
                "zero_memory": True,
                "model": cfg.llm.model,
                "deliberative": d1.to_dict(),
            },
        )
        return case.cid, bool(d1.ok), d1.error

    workers = args.workers or cfg.llm.workers
    try:
        results = llm.map(_run_one, pending, desc="zero_mem_d1", workers=workers)
    finally:
        llm.close()

    ok_n = sum(1 for _, ok, _ in results if ok)
    req_fail = [r for r in results if r[2].startswith("request_failed")]
    parse_fail = [r for r in results if (not r[1]) and not r[2].startswith("request_failed")]
    print(
        f"[zero_mem_d1] DONE new={len(results)} ok={ok_n} parse_fail={len(parse_fail)} request_fail={len(req_fail)} -> {ro_dir}",
        flush=True,
    )
    if req_fail:
        raise RuntimeError(f"{len(req_fail)} cases had transport/request_failed; re-run to resume cleanly.")


if __name__ == "__main__":
    main()
