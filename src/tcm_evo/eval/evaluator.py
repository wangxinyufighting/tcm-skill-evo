from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import assert_pure_skill_runtime, protocol_signature
from ..data.dataset import text_key
from ..engine.evaluator import Evaluator
from ..engine.explorer import Explorer
from ..io import digest, directory_lock, save_json
from ..types import Prescription
from .metrics import diversity, multi_ref_f1, set_f1


def case_metrics(case, gold, rollout, buckets, kb, references=()) -> dict:
    predictions = [Prescription.from_dict(p) for p in rollout["candidates"]]
    by_id = {p.slot_id: p for p in predictions}
    selected = [by_id[s] for s in rollout["selected"]]
    first = selected[0]
    score = buckets.scores[first.slot_id]
    valid_rx = [p.herbs for p in selected if p.ok]
    baseline = buckets.scores.get("S0")
    measures = {"f1@1": score.f1, "p@5": score.p5, "r@5": score.r5, "f1@5": score.f1_5,
                "p@10": score.p10, "r@10": score.r10,
                "ndcg@5": score.ndcg5, "soft_f1": score.soft_f1,
                "cat_f1": score.cat_f1, "safety": float(score.ok and score.risk == 0),
                "set_f1@3": set_f1(valid_rx, gold, 3),
                "multi_ref_f1": multi_ref_f1(first.herbs if first.ok else [], [gold, *references]),
                "best_of_n": max((s.f1 for s in buckets.scores.values()), default=0.0),
                "best_of_n_p@5": max((s.p5 for s in buckets.scores.values()), default=0.0),
                "best_of_n_r@5": max((s.r5 for s in buckets.scores.values()), default=0.0),
                "s0_f1": baseline.f1 if baseline else 0.0,
                "s0_p@5": baseline.p5 if baseline else 0.0,
                "s0_r@5": baseline.r5 if baseline else 0.0,
                "diff_s0": score.f1 - (baseline.f1 if baseline else 0.0),
                "diff_s0_p@5": score.p5 - (baseline.p5 if baseline else 0.0),
                "diff_s0_r@5": score.r5 - (baseline.r5 if baseline else 0.0),
                "len_pred": float(len(set(first.herbs))) if first.ok else 0.0,
                "len_gold": float(len(set(gold))),
                "invalid_rate": sum(not p.ok for p in predictions) / max(1, len(predictions)),
                "contrastive": float(buckets.contrastive),
                **diversity([p.herbs for p in predictions if p.ok],
                            [p.principle for p in predictions if p.ok])}
    return {"cid": case.cid, "text_key": text_key(case.text), "strata": list(case.strata),
            "selected": list(rollout["selected"]), "metrics": measures,
            "buckets": {name: list(getattr(buckets, name)) for name in ("good", "bad", "noise", "alternative")}}


def aggregate(rows: list[dict]) -> dict:
    groups = {"all": rows}
    for name in ("test_unseen", "test_rich", "test_ambiguous"):
        groups[name] = [row for row in rows if name in row["strata"]]
    result = {}
    for name, members in groups.items():
        keys = sorted({key for row in members for key in row["metrics"]})
        result[name] = {"n": len(members), **{
            key: sum(row["metrics"][key] for row in members) / len(members) for key in keys}}
    return result


def evaluate_frozen(cfg, kb, llm, graph, history, cases, out_dir, *, baseline=None,
                    source_model: str | None = None, resources: dict | None = None,
                    prior=None, rulebook=None) -> dict:
    assert_pure_skill_runtime(cfg, kb, prior=prior, rulebook=rulebook)
    cases = list(cases)
    if any(case.split not in {"val", "test"} for case in cases):
        raise ValueError("frozen evaluation accepts only val/test cases")
    if len({c.cid for c in cases}) != len(cases):
        raise ValueError("duplicate evaluation IDs")
    train_ids = set(history.rows)
    train_keys = {row["text_key"] for row in history.rows.values()}
    if any(case.cid in train_ids or text_key(case.text) in train_keys for case in cases):
        raise ValueError("evaluation leaks a training ID or text_key")
    if prior is not None and hasattr(prior, "assert_disjoint"):
        prior.assert_disjoint(cases)
    if rulebook is not None and hasattr(rulebook, "assert_disjoint"):
        rulebook.assert_disjoint(cases)
    if getattr(kb, "external_kb", None) is not None and hasattr(kb.external_kb, "assert_disjoint"):
        kb.external_kb.assert_disjoint(cases)
    before = digest({"graph": graph.to_dict(), "history": history.to_list(),
                     "baseline": baseline.rules if baseline else []})
    out_dir = Path(out_dir)
    explorer, evaluator = Explorer(cfg, kb, llm, prior=prior, rulebook=rulebook), Evaluator(cfg, kb)
    prior_sig = getattr(prior, "signature", "") if prior is not None else ""
    rb_sig = getattr(rulebook, "signature", "") if rulebook is not None else ""
    protocol = protocol_signature(cfg, {**(resources or {}), "kb": kb.signature(), "library": before,
                                        "prior": prior_sig, "rulebook": rb_sig,
                                        "cases": [c.public() for c in cases]})
    rows, revealed = [], []
    with directory_lock(out_dir):
        from ..io import read_json
        protocol_path = out_dir / "protocol.json"
        if protocol_path.exists() and read_json(protocol_path)["signature"] != protocol["signature"]:
            raise ValueError("evaluation output belongs to a different protocol or frozen library")
        save_json(protocol_path, protocol)
        def run_case_rollout(case):
            artifact = out_dir / "rollouts" / f"{case.cid}.json"
            if artifact.exists():
                rollout = read_json(artifact)
                if rollout.get("protocol") != protocol["signature"] or rollout.get("case") != case.public():
                    raise ValueError("evaluation rollout provenance mismatch")
                return rollout
            rollout = explorer.explore(case, graph, history, baseline, eval_mode=True)
            rollout["protocol"] = protocol["signature"]
            save_json(artifact, rollout)
            return rollout

        case_workers = 1 if cfg.llm.provider == "mock" else max(1, min(3, cfg.llm.workers))
        if case_workers > 1 and len(cases) > 1:
            with ThreadPoolExecutor(max_workers=case_workers) as pool:
                rollouts = list(pool.map(run_case_rollout, cases))
        else:
            rollouts = [run_case_rollout(case) for case in cases]
        for case, rollout in zip(cases, rollouts):
            gold = list(case.herbs)
            predictions = [Prescription.from_dict(p) for p in rollout["candidates"]]
            buckets = evaluator.bucket(predictions, case.text, gold)
            row = case_metrics(case, gold, rollout, buckets, kb)
            rows.append(row)
            selected = next(p for p in predictions if p.slot_id == rollout["selected"][0])
            revealed.append((case, gold, selected.herbs if selected.ok else []))
        # Held-out references are used only for reporting, after every rollout is persisted.
        references = defaultdict(list)
        for case, gold, _ in revealed:
            references[text_key(case.text)].append(gold)
        for row, (case, _, pred) in zip(rows, revealed):
            row["metrics"]["multi_ref_f1"] = multi_ref_f1(pred, references[text_key(case.text)])
        after = digest({"graph": graph.to_dict(), "history": history.to_list(),
                        "baseline": baseline.rules if baseline else []})
        if before != after:
            raise RuntimeError("frozen evaluation mutated training memory")
        result = {"method": cfg.method, "mode": "hybrid" if cfg.explorer.use_case_rag else "pure_skill",
                  "source_model": source_model or cfg.llm.model, "target_model": cfg.llm.model,
                  "mock": cfg.llm.provider == "mock", "protocol": protocol["signature"],
                  "library_hash": before, "summary": aggregate(rows), "cases": rows}
        save_json(out_dir / "results.json", result)
    return result


def export_blind_review(graph, path: str | Path, *, n: int = 50, seed: int = 42) -> dict:
    import random

    cards = [card for card in graph.cards.values() if card.status == "active"]
    cards.sort(key=lambda card: card.sid)
    random.Random(seed).shuffle(cards)
    forms, key = [], {}
    for index, card in enumerate(cards[:n], 1):
        blind_id = f"B{index:03d}"
        key[blind_id] = {"sid": card.sid, "version": card.version}
        body = card.body()
        body.pop("evidence", None)
        for modification in body["modifications"]:
            modification.pop("evidence", None)
        forms.append({"blind_id": blind_id, "card": body, "ratings": {
            "syndrome_reasoning": None, "compatibility": None, "clinical_actionability": None,
            "nontriviality": None}, "comment": ""})
    path = Path(path)
    save_json(path / "blind_cards.json", forms)
    save_json(path / "private_key.json", key)
    return {"n": len(forms)}
