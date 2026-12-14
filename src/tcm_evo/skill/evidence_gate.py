from __future__ import annotations

import copy
from collections import Counter, defaultdict
from collections.abc import Collection, Sequence

from ..data.dataset import text_key as compute_text_key
from ..types import Case, SkillCard
from .graph import SkillGraph


def build_train_text_key_map(train_cases: Sequence[Case]) -> dict[str, str]:
    """Build cid -> text_key mapping strictly from train-split cases."""
    mapping: dict[str, str] = {}
    for case in train_cases:
        if case.split != "train":
            raise ValueError(f"evidence gate only accepts train split cases, got split={case.split!r} ({case.cid})")
        if case.cid in mapping:
            raise ValueError(f"duplicate train case cid: {case.cid}")
        mapping[case.cid] = case.text_key or compute_text_key(case.text)
    return mapping


def top_k_train_herbs(train_cases: Sequence[Case], k: int = 20) -> list[str]:
    """Return top-k most frequent herbs in train_cases (matching decomp.py / retrieval.py)."""
    if k <= 0:
        return []
    counts: Counter[str] = Counter()
    for case in train_cases:
        if case.split != "train":
            raise ValueError(f"top_k_train_herbs only accepts train split cases, got split={case.split!r} ({case.cid})")
        counts.update(case.herbs)
    return [herb for herb, _ in counts.most_common(k)]


def summarize_gate_stats(graph: SkillGraph, top20_herbs: Collection[str]) -> dict:
    """Summarize active card counts and avoid_herbs statistics (including Top-20 overlap)."""
    top20 = set(top20_herbs)
    active_cards = [c for c in graph.cards.values() if c.status == "active"]
    herb_rule_active = sum(1 for c in active_cards if c.kind == "herb_rule")
    syndrome_active = sum(1 for c in active_cards if c.kind == "syndrome")
    doctrine_active = sum(1 for c in active_cards if c.kind == "doctrine")

    avoid_all = [h for c in active_cards for h in c.avoid_herbs]
    avoid_top20 = [h for h in avoid_all if h in top20]

    retrievable_cards = [
        c for c in active_cards if c.kind != "syndrome" or len(c.evidence) >= 2
    ]
    ret_avoid_all = [h for c in retrievable_cards for h in c.avoid_herbs]
    ret_avoid_top20 = [h for h in ret_avoid_all if h in top20]

    by_kind: dict[str, dict[str, int]] = {}
    for kind in ("syndrome", "herb_rule", "doctrine"):
        kind_av = [h for c in active_cards if c.kind == kind for h in c.avoid_herbs]
        by_kind[kind] = {
            "active_cards": sum(1 for c in active_cards if c.kind == kind),
            "avoid_total": len(kind_av),
            "avoid_top20": sum(1 for h in kind_av if h in top20),
        }

    return {
        "herb_rule_active": herb_rule_active,
        "syndrome_active": syndrome_active,
        "doctrine_active": doctrine_active,
        "avoid_total": len(avoid_all),
        "avoid_unique_herbs": len(set(avoid_all)),
        "avoid_top20_total": len(avoid_top20),
        "avoid_top20_unique_herbs": len(set(avoid_top20)),
        "retrievable_avoid_total": len(ret_avoid_all),
        "retrievable_avoid_top20_total": len(ret_avoid_top20),
        "by_kind": by_kind,
    }


def _card_distinct_text_keys(card: SkillCard, cid_to_tk: dict[str, str]) -> set[str]:
    tks: set[str] = set()
    for cid in card.evidence:
        if cid not in cid_to_tk:
            raise ValueError(
                f"evidence gate rejected non-train or unknown evidence cid {cid!r} on card {card.sid}"
            )
        tks.add(cid_to_tk[cid])
    return tks


def apply_evidence_gate(
    graph: SkillGraph,
    train_cases: Sequence[Case],
    *,
    avoid_min_support: int = 0,
    clear_syndrome_avoid: bool = False,
    top_k_herbs: int = 20,
) -> tuple[SkillGraph, dict]:
    """Return an evidence-gated deep copy of `graph` along with before/after statistics.

    Revised protocol:
    - `herb_rule` cards are NOT evidence-gated because `evolver.py` populates their `evidence`
      with the 12 most recent revealed CIDs rather than rule-specific supporting cases (and
      `herb_rule` is already statistically screened by `ledger.symptom_contrast_candidates`).
      Likewise, `doctrine.evidence` holds the 20 most recent CIDs and is not used for support.
    - Support is strictly counted by distinct `text_key` values mapped from `train_cases` only.
    - Non-train cases in `train_cases` or non-train evidence CIDs on active `syndrome` cards
      raise `ValueError`.
    - When `avoid_min_support > 0`: for every herb `h`, `support(h)` is the total number of
      distinct `text_key` values across the `evidence` of all active `syndrome` cards that list
      `h` in `avoid_herbs`. If `support(h) < avoid_min_support`, `h` is removed from `avoid_herbs`
      on ALL cards (`syndrome`, `herb_rule`, `doctrine`, etc.).
    - When `clear_syndrome_avoid=True`: clears `avoid_herbs` on all `syndrome` cards (reference
      ablation arm).
    - When `avoid_min_support == 0` and `clear_syndrome_avoid=False`, returns an unmodified deep
      copy without mutating any card.
    """
    if avoid_min_support < 0:
        raise ValueError("avoid_min_support must be nonnegative")

    cid_to_tk = build_train_text_key_map(train_cases)
    top20 = top_k_train_herbs(train_cases, top_k_herbs)
    gated = copy.deepcopy(graph)
    before = summarize_gate_stats(gated, top20)
    enabled = avoid_min_support > 0 or bool(clear_syndrome_avoid)

    removed_avoid_herbs: list[str] = []

    if enabled:
        # Validate all active syndrome cards' evidence strictly belongs to train split.
        syndrome_tks: dict[str, set[str]] = {}
        for sid in sorted(gated.cards):
            card = gated.cards[sid]
            if card.status == "active" and card.kind == "syndrome":
                syndrome_tks[sid] = _card_distinct_text_keys(card, cid_to_tk)

        # Gate avoid_herbs using ONLY active syndrome cards' evidence.
        if avoid_min_support > 0:
            support_by_herb: dict[str, set[str]] = defaultdict(set)
            all_active_avoid_herbs: set[str] = set()
            for sid in sorted(gated.cards):
                card = gated.cards[sid]
                if card.status != "active":
                    continue
                for herb in card.avoid_herbs:
                    all_active_avoid_herbs.add(herb)
                if card.kind == "syndrome":
                    tks = syndrome_tks[sid]
                    for herb in card.avoid_herbs:
                        support_by_herb[herb].update(tks)
            kept_herbs = {
                herb for herb, tks in support_by_herb.items() if len(tks) >= avoid_min_support
            }
            removed_avoid_herbs = sorted(h for h in all_active_avoid_herbs if h not in kept_herbs)
            for card in gated.cards.values():
                if card.avoid_herbs:
                    card.avoid_herbs = [h for h in card.avoid_herbs if h in kept_herbs]

        # Optional reference arm: clear avoid_herbs on all syndrome cards.
        if clear_syndrome_avoid:
            cleared_set: set[str] = set(removed_avoid_herbs)
            for card in gated.cards.values():
                if card.kind == "syndrome" and card.avoid_herbs:
                    cleared_set.update(card.avoid_herbs)
                    card.avoid_herbs = []
            removed_avoid_herbs = sorted(cleared_set)

    after = summarize_gate_stats(gated, top20)
    stats = {
        "enabled": enabled,
        "avoid_min_support": int(avoid_min_support),
        "clear_syndrome_avoid": bool(clear_syndrome_avoid),
        "herb_rule_gated": False,
        "top_k_herbs": int(top_k_herbs),
        "top20_herbs": top20,
        "before": before,
        "after": after,
        "removed_avoid_herbs": removed_avoid_herbs,
        "removed_avoid_herb_count": len(removed_avoid_herbs),
        "removed_avoid_entry_count": before["avoid_total"] - after["avoid_total"],
        "removed_avoid_top20_entry_count": before["avoid_top20_total"] - after["avoid_top20_total"],
    }
    return gated, stats
