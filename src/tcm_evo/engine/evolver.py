from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict

from ..kb.verifier import KnowledgeVerifier
from ..skill.graph import COLD_CUES, HEAT_CUES, MODERN_STYLE_CUES, SPECIALTY_GROUPS
from ..skill.validator import core_overlap, validate_card
from ..types import SkillCard
from . import prompts

BODY_FIELDS = {"trigger", "reasoning", "syndrome", "principle", "formula", "core_herbs", "core_roles",
               "modifications", "pitfalls", "evidence", "kind", "avoid_herbs", "herb_weights"}

ABSTRACT_TRIGGER_RE = re.compile(
    r"(?:证$|袭肺|犯肺|壅肺|宣降|中阻|不和|上攻|内阻|上扰|动风|壅盛|伤肺|灼肺|内结|互结|"
    r"气逆不降|失于|兼津伤|两燔|蒙蔽|犯胃|上冲|郁肺|不宣|肺胃气逆|脾虚气滞|肺气不足)"
)


def _polarity_compatible(text_a: str, text_b: str) -> bool:
    cold_a, heat_a = any(c in text_a for c in COLD_CUES), any(c in text_a for c in HEAT_CUES)
    cold_b, heat_b = any(c in text_b for c in COLD_CUES), any(c in text_b for c in HEAT_CUES)
    if (heat_a and not cold_a and cold_b and not heat_b) or (cold_a and not heat_a and heat_b and not cold_b):
        return False
    mod_a = any(c in text_a for c in MODERN_STYLE_CUES)
    mod_b = any(c in text_b for c in MODERN_STYLE_CUES)
    if mod_a != mod_b:
        return False
    for grp in SPECIALTY_GROUPS:
        in_a = any(c in text_a for c in grp)
        in_b = any(c in text_b for c in grp)
        if in_a != in_b:
            return False
    return True


class Evolver:
    def __init__(self, cfg, kb, llm):
        self.cfg, self.kb, self.llm = cfg.evolver, kb, llm
        self.pure_skill = bool(getattr(getattr(cfg, "explorer", None), "pure_skill", False))
        self.verifier = KnowledgeVerifier(kb)

    def _clean_avoid(self, raw) -> list[str]:
        if not isinstance(raw, list):
            return []
        herbs = [h for h in raw if isinstance(h, str)]
        norm, _ = self.kb.lexicon.normalize_list(herbs)
        return norm[:10]

    def _observable_alignment(self, text: str, card: SkillCard, graph) -> bool:
        """Domain-agnostic check that text shares at least one non-generic observable cue with card."""
        if not text or not (card.trigger or card.syndrome):
            return False
        n_led = max(1, graph.ledger.n_cases)

        def is_generic(term: str) -> bool:
            return graph.ledger.n_cases >= 20 and (graph.ledger.sym_cases.get(term, 0) / n_led) > 0.28

        for t in card.trigger:
            if not isinstance(t, str) or len(t) < 2:
                continue
            if is_generic(t):
                continue
            if t in text:
                return True
            if len(t) >= 4:
                bigrams = [t[i:i + 2] for i in range(0, len(t) - 1, 2)]
                if any(bg in text and not is_generic(bg) for bg in bigrams):
                    return True
        match_fn = self.kb.match_cues if hasattr(self.kb, "match_cues") else self.kb.match_symptoms
        case_cues = {c for c in match_fn(text) if len(c) >= 2 and not is_generic(c)}
        card_cues = {
            c for c in match_fn(" ".join(list(card.trigger) + [card.syndrome]))
            if len(c) >= 2 and not is_generic(c)
        }
        return bool(case_cues & card_cues)

    def _ground_triggers(
        self,
        raw_triggers: list[str],
        source_texts: list[str],
        graph,
        *,
        prior_triggers: list[str] = (),
        max_triggers: int = 5,
    ) -> list[str]:
        """Ground syndrome-card triggers into concise, observable clinical cues while anchoring prior identity."""
        n_led = max(1, graph.ledger.n_cases)

        def is_generic(term: str) -> bool:
            return graph.ledger.n_cases >= 20 and (graph.ledger.sym_cases.get(term, 0) / n_led) > 0.40

        def cue_idf(term: str) -> float:
            if graph.ledger.n_cases < 15:
                return 1.0
            sc = graph.ledger.sym_cases.get(term, 0)
            return math.log((n_led + 2.0) / (sc + 1.0)) / math.log(n_led + 2.0)

        joined = " ".join(source_texts)
        cleaned_prior: list[str] = []
        for t in prior_triggers:
            if not isinstance(t, str):
                continue
            s = t.strip()
            if not s or len(s) > 10 or s in cleaned_prior:
                continue
            if not is_generic(s) and not (ABSTRACT_TRIGGER_RE.search(s) and s not in joined):
                cleaned_prior.append(s)

        cleaned_raw: list[str] = []
        for t in raw_triggers:
            if not isinstance(t, str):
                continue
            s = t.strip()
            if not s or len(s) > 10 or s in cleaned_raw:
                continue
            in_source = s in joined
            # Reject abstract pathogenesis/syndrome labels unless literally observed in patient text.
            if not in_source and (ABSTRACT_TRIGGER_RE.search(s) or len(s) > 6):
                continue
            cleaned_raw.append(s)

        match_fn = self.kb.match_cues if hasattr(self.kb, "match_cues") else self.kb.match_symptoms
        cue_df: Counter[str] = Counter()
        for txt in source_texts:
            for c in set(match_fn(txt)):
                if 2 <= len(c) <= 6:
                    cue_df[c] += 1
        extracted = [
            c for c, _ in sorted(
                cue_df.items(),
                key=lambda kv: (-kv[1], -cue_idf(kv[0]), len(kv[0]), kv[0]),
            )
            if not is_generic(c)
        ]

        out: list[str] = []
        if cleaned_prior:
            # Anti-drift trigger anchoring: preserve replicated & established prior identity triggers FIRST,
            # leaving up to 2 slots for genuinely new discriminating cues from the revision case(s).
            replicated_prior = [p for p in cleaned_prior if p in joined]
            other_prior = [p for p in cleaned_prior if p not in replicated_prior]
            max_anchor = max(2, max_triggers - 2)
            for term in replicated_prior + other_prior:
                if term not in out:
                    out.append(term)
                if len(out) >= min(max_anchor, max_triggers):
                    break
            for bucket in (
                [t for t in cleaned_raw if t in joined and not is_generic(t)],
                extracted,
                other_prior,
                [t for t in cleaned_raw if not is_generic(t)],
            ):
                for term in bucket:
                    if term not in out:
                        out.append(term)
                    if len(out) >= max_triggers:
                        return out
            return out

        # Brand-new card: (1) non-generic raw triggers observed literally in source texts,
        # (2) non-generic observable KB cues from source texts (multi-case first),
        # (3) remaining cleaned non-generic raw triggers.
        for bucket in (
            [t for t in cleaned_raw if t in joined and not is_generic(t)],
            extracted,
            [t for t in cleaned_raw if not is_generic(t)],
        ):
            for term in bucket:
                if term not in out:
                    out.append(term)
                if len(out) >= max_triggers:
                    return out
        if not out:
            for bucket in (
                cleaned_raw,
                [t.strip() for t in prior_triggers if isinstance(t, str) and t.strip()],
                [t.strip() for t in raw_triggers if isinstance(t, str) and t.strip()],
            ):
                for term in bucket:
                    if term not in out:
                        out.append(term)
                    if len(out) >= max_triggers:
                        return out
        return out

    def _matching_existing_cards(
        self,
        graph,
        text: str,
        gold: list[str],
        *,
        protected: set[str],
        exclude: set[str] = frozenset(),
        limit: int = 2,
    ) -> list[SkillCard]:
        """Post-reveal train-only lookup requiring BOTH herb overlap AND observable cue alignment."""
        gold_set = set(gold)
        if len(gold_set) < 2:
            return []
        scored = []
        for sid in sorted(graph.cards):
            if sid in protected or sid in exclude:
                continue
            card = graph.cards[sid]
            if card.status != "active" or card.kind != "syndrome" or not card.core_herbs:
                continue
            card_blob = " ".join(card.trigger + [card.syndrome, card.principle])
            if not _polarity_compatible(text, card_blob):
                continue
            if not self._observable_alignment(text, card, graph):
                continue
            shared = len(set(card.core_herbs) & gold_set)
            overlap = shared / max(1, len(set(card.core_herbs)))
            min_ov = 0.55 if len(card.evidence) >= 3 else 0.45
            if shared >= 2 and overlap >= min_ov:
                scored.append((overlap, shared, len(card.evidence), sid, card))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        return [c for _, _, _, _, c in scored[:limit]]

    def _card(self, value: dict, evidence: list[str], allowed: set[str], *,
              kind: str = "syndrome", herb_weights: dict[str, float] | None = None) -> SkillCard:
        if not isinstance(value, dict) or set(value) - BODY_FIELDS:
            raise ValueError("unexpected skill body fields")
        body = copy.deepcopy(value)
        body["evidence"] = sorted(set(evidence))
        body["kind"] = kind
        body["formula"] = str(body.get("formula") or "").strip()[:80]
        body["avoid_herbs"] = self._clean_avoid(body.get("avoid_herbs", []))
        if herb_weights is not None:
            body["herb_weights"] = dict(herb_weights)
        elif not isinstance(body.get("herb_weights"), dict):
            body["herb_weights"] = {}
        # Normalize core_herbs and keep core_roles aligned when LLM uses aliases.
        if isinstance(body.get("core_herbs"), list) and all(isinstance(h, str) for h in body["core_herbs"]):
            norm_core, unknown = self.kb.lexicon.normalize_list(body["core_herbs"])
            if not unknown and norm_core != body["core_herbs"]:
                old_roles = body.get("core_roles") if isinstance(body.get("core_roles"), dict) else {}
                new_roles = {}
                for raw_h in body["core_herbs"]:
                    mapped = self.kb.lexicon.normalize(raw_h)
                    for mh in mapped:
                        if mh not in new_roles and raw_h in old_roles:
                            new_roles[mh] = old_roles[raw_h]
                for mh in norm_core:
                    new_roles.setdefault(mh, "核心配伍")
                body["core_herbs"] = norm_core
                body["core_roles"] = new_roles
        card = SkillCard(sid="", **body)
        validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed,
                      max_trigger_chars=getattr(self.cfg, "max_trigger_chars", 60))
        return card

    def _protected(self, prescriptions, buckets) -> set[str]:
        return {p.skill_id for p in prescriptions if p.skill_id and p.slot_id in buckets.alternative}

    def _record(self, graph, prescriptions, buckets) -> None:
        baseline = buckets.scores.get("S0")
        if baseline is None:
            return
        grouped = defaultdict(list)
        protected = self._protected(prescriptions, buckets)
        for p in prescriptions:
            if p.skill_id in graph.cards:
                sc = buckets.scores[p.slot_id]
                grouped[(p.skill_id, p.skill_version)].append((sc.f1, sc.p5, sc.r5))
        for (sid, version), rows in grouped.items():
            n = len(rows)
            graph.record(
                sid, version,
                sum(x[0] for x in rows) / n, baseline.f1,
                protected=sid in protected,
                p5=sum(x[1] for x in rows) / n, r5=sum(x[2] for x in rows) / n,
                base_p5=baseline.p5, base_r5=baseline.r5,
            )

    def fast(self, case, gold, prescriptions, buckets, graph, revealed_ids: set[str]) -> dict:
        if case.split != "train":
            raise ValueError("skill evolution is train-only")
        self._record(graph, prescriptions, buckets)
        by_id = {p.slot_id: p for p in prescriptions}
        # Exclude composite SYN slot from raw trajectory contrast so Good vs Bad compares real diagnostic paths.
        good_slots = [s for s in buckets.good if s != "SYN"] or list(buckets.good)
        bad_slots = [s for s in buckets.bad if s != "SYN"]
        if getattr(self.cfg, "distill_doctrine", False) or getattr(self.cfg, "distill_herb_rules", False):
            graph.ledger.update(case.text, gold, [by_id[s].herbs for s in good_slots],
                                [by_id[s].herbs for s in bad_slots], self.kb, split=case.split)
        record = {"cid": case.cid, "text": case.text, "gold": list(gold),
                  "good": [by_id[s].to_dict() for s in good_slots],
                  "bad": [{**by_id[s].to_dict(), "failure_type": buckets.scores[s].failure_type}
                          for s in bad_slots],
                  "alternative": [by_id[s].to_dict() for s in buckets.alternative],
                  "skill_ids": sorted({p.skill_id for p in prescriptions if p.skill_id}),
                  "protected": sorted(self._protected(prescriptions, buckets))}
        if self.cfg.skip_non_contrastive and not (good_slots and bad_slots):
            return {"status": "not_contrastive", "updates": [], "record": record}
        if not good_slots:
            return {"status": "no_good", "updates": [], "record": record}
        if max(buckets.scores[s].f1 for s in good_slots) <= 0.0:
            return {"status": "low_gold_alignment", "updates": [], "record": record}
        min_p5 = float(getattr(self.cfg, "fast_min_p5", 0.0))
        if min_p5 > 0.0 and max(buckets.scores[s].p5 for s in good_slots) < min_p5:
            return {"status": "low_top5_signal", "updates": [], "record": record}
        diagnosis = self.verifier.contrast(case.text, gold, [by_id[s].herbs for s in good_slots],
                                           [by_id[s].herbs for s in bad_slots])
        protected = self._protected(prescriptions, buckets)
        bad_cards = {p.skill_id for p in prescriptions if p.skill_id and p.slot_id in bad_slots}
        used = set(record["skill_ids"])
        match_cards = self._matching_existing_cards(
            graph, case.text, gold, protected=protected, exclude=used, limit=2
        )
        revisable = used | {c.sid for c in match_cards}
        payload = {"case": case.public(), "gold": gold,
                   "good": [{**row, "p5": round(buckets.scores[row["slot_id"]].p5, 3),
                             "r5": round(buckets.scores[row["slot_id"]].r5, 3),
                             "f1": round(buckets.scores[row["slot_id"]].f1, 3)} for row in record["good"]],
                   "bad": [{**row, "p5": round(buckets.scores[row["slot_id"]].p5, 3),
                            "r5": round(buckets.scores[row["slot_id"]].r5, 3),
                            "f1": round(buckets.scores[row["slot_id"]].f1, 3)} for row in record["bad"]],
                   "alternative": record["alternative"], "diagnosis": diagnosis,
                   "skills": [graph.cards[sid].prompt_view() for sid in sorted(used) if sid in graph.cards],
                   "max_card_chars": self.cfg.max_card_chars}
        if match_cards:
            payload["existing_matching_skills"] = [c.prompt_view() for c in match_cards]
        response = self.llm.chat_json(prompts.messages(prompts.EVOLVE, payload),
                                      sample_key=f"{case.cid}:evolve", task="evolve")
        updates = response.data.get("updates", []) if response.ok else []
        if not isinstance(updates, list):
            updates = []
        events = []
        allowed = revealed_ids | {case.cid}
        for update in updates[:self.cfg.max_updates]:
            try:
                if not isinstance(update, dict) or update.get("action") not in {"create", "revise"}:
                    raise ValueError("invalid update action")
                sources = update.get("source_slots", [])
                if not isinstance(sources, list) or not sources or any(not isinstance(s, str) for s in sources) or not set(sources) <= set(buckets.good):
                    raise ValueError("updates must cite good slots")
                target = update.get("target_id")
                action = update["action"]
                if action == "revise" and (not isinstance(target, str) or target not in revisable or target not in graph.cards):
                    raise ValueError("revision target must have competed in this case")
                evidence = sorted(set(graph.cards[target].evidence) | {case.cid}) if action == "revise" else [case.cid]
                card = self._card(update.get("card"), evidence, allowed, kind="syndrome")
                downgrade = ""
                if action == "revise" and target in protected:
                    action, downgrade = "create", "parallel_protection"
                elif (action == "revise" and target not in used
                      and not self._observable_alignment(case.text, graph.cards[target], graph)):
                    action, downgrade = "create", "alignment_protection"
                elif (action == "revise"
                      and core_overlap(graph.cards[target], card) < (0.60 if len(graph.cards[target].evidence) >= 3 else 0.50)
                      and (self.cfg.differential_links and target in bad_cards
                           or target not in used or len(graph.cards[target].evidence) >= 3)):
                    action, downgrade = "create", "identity_protection"
                elif action == "create":
                    # Anti-orphan consolidation: merge near-duplicate new cards into an existing compatible card
                    # ONLY when both core herbs AND observable cues align.
                    for cand in match_cards:
                        if cand.sid in bad_cards or cand.sid in protected:
                            continue
                        if not self._observable_alignment(case.text, cand, graph):
                            continue
                        if core_overlap(cand, card) >= 0.60 and core_overlap(card, cand) >= 0.50:
                            action, target, downgrade = "revise", cand.sid, "auto_consolidate"
                            break
                gold_set = set(gold)
                min_gold = min(2, len(card.core_herbs), len(gold_set))
                if action == "revise":
                    old_card = graph.cards[target]
                    old_core = set(old_card.core_herbs)
                    if not any(set(card.core_herbs) <= (old_core | gold_set | set(by_id[s].herbs))
                               and len(set(card.core_herbs) & (gold_set | set(by_id[s].herbs))) >= min_gold for s in sources):
                        raise ValueError("revised core herbs must come from old skill, gold, or good prescription with current support")
                    card.evidence = sorted((set(old_card.evidence) & allowed) | {case.cid})
                    card.trigger = self._ground_triggers(
                        card.trigger, [case.text], graph, prior_triggers=old_card.trigger, max_triggers=5
                    )
                    validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed,
                                  max_trigger_chars=getattr(self.cfg, "max_trigger_chars", 60))
                    saved = graph.revise(target, card)
                else:
                    if not any(set(card.core_herbs) <= (gold_set | set(by_id[s].herbs)) for s in sources):
                        raise ValueError("core herbs must come from gold or a good prescription")
                    if len(set(card.core_herbs) & gold_set) < min_gold:
                        raise ValueError("new skill core herbs must have gold prescription support")
                    card.evidence = [case.cid]
                    card.modifications = [m for m in card.modifications if set(m["evidence"]) <= {case.cid}]
                    card.trigger = self._ground_triggers(card.trigger, [case.text], graph, max_triggers=5)
                    # Clean avoid_herbs on 1-case cards: never ban classical or specialty herbs.
                    if graph.ledger.n_cases >= 10:
                        card.avoid_herbs = [h for h in card.avoid_herbs
                                            if graph.ledger.gold_counts.get(h, 0) / graph.ledger.n_cases < 0.035]
                    validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed,
                                  max_trigger_chars=getattr(self.cfg, "max_trigger_chars", 60))
                    saved = graph.add(card)
                if self.cfg.differential_links:
                    for sid in sorted(protected):
                        graph.link(sid, saved.sid, "parallel", [case.cid])
                    for sid in sorted(bad_cards - protected):
                        if sid == saved.sid or core_overlap(graph.cards[sid], saved) >= 0.5:
                            continue
                        visible = [t for t in saved.trigger if t in case.text and t not in graph.cards[sid].trigger]
                        if visible:
                            graph.link(sid, saved.sid, "differential", [case.cid], "；".join(visible))
                events.append({"action": action, "sid": saved.sid, "version": saved.version,
                               "downgrade": downgrade})
            except (ValueError, TypeError, KeyError) as exc:
                events.append({"action": "rejected", "reason": str(exc)})
        record["skill_ids"] = sorted(set(record["skill_ids"]) | {e["sid"] for e in events if "sid" in e})
        return {"status": "reviewed" if response.ok else "invalid_review", "updates": events,
                "diagnosis": diagnosis, "record": record}

    def _distill_doctrine(self, graph, revealed_ids: set[str], step: int) -> list[dict]:
        if not getattr(self.cfg, "distill_doctrine", False) or graph.ledger.n_cases < 8:
            return []
        summary = graph.ledger.global_contrast_summary(self.kb, top_k=14)
        existing = [c for c in graph.cards.values() if c.status == "active" and c.kind == "doctrine"]
        payload = {"contrast_summary": summary,
                   "existing_doctrine": existing[0].prompt_view() if existing else None,
                   "max_card_chars": max(self.cfg.max_card_chars, 1200)}
        response = self.llm.chat_json(prompts.messages(prompts.DISTILL_DOCTRINE, payload),
                                      sample_key=f"slow:{step}:doctrine", task="distill_doctrine")
        raw = response.data.get("card") if response.ok and isinstance(response.data, dict) else None
        if not isinstance(raw, dict):
            return []
        try:
            evidence = sorted(revealed_ids)[-20:]
            n = max(1, graph.ledger.n_cases)
            # Ground core_herbs and avoid_herbs strictly in observed training statistics.
            valid_gold = {item["herb"]: item["rate"] for item in summary["top_gold_herbs"]}
            for item in summary["top_missed_gold_top5"]:
                valid_gold.setdefault(item["herb"], graph.ledger.gold_counts.get(item["herb"], 0) / n)
            valid_avoid = {item["herb"] for item in summary["top_bad_top5_false_positives"]}
            raw = copy.deepcopy(raw)
            norm_core, _ = self.kb.lexicon.normalize_list(raw.get("core_herbs", []) if isinstance(raw.get("core_herbs"), list) else [])
            filtered_core = [h for h in norm_core if h in valid_gold][:10]
            if len(filtered_core) < 2:
                filtered_core = [item["herb"] for item in summary["top_gold_herbs"][:8]]
            raw["core_herbs"] = filtered_core
            old_roles = raw.get("core_roles") if isinstance(raw.get("core_roles"), dict) else {}
            raw["core_roles"] = {h: (old_roles.get(h) or "古方高频核心骨干") for h in filtered_core}
            raw["avoid_herbs"] = [h for h in self._clean_avoid(raw.get("avoid_herbs", [])) if h in valid_avoid][:10]
            if not raw["avoid_herbs"]:
                raw["avoid_herbs"] = [item["herb"] for item in summary["top_bad_top5_false_positives"][:8]]
            raw["modifications"] = []
            raw["trigger"] = ["全局古方总纲"]
            weights = {h: round(valid_gold.get(h, 0.1), 4) for h in filtered_core}
            card = self._card(raw, evidence, revealed_ids, kind="doctrine", herb_weights=weights)
            if existing:
                saved = graph.revise(existing[0].sid, card)
                return [{"action": "revise_doctrine", "sid": saved.sid, "version": saved.version}]
            saved = graph.add(card)
            return [{"action": "create_doctrine", "sid": saved.sid, "version": saved.version}]
        except (ValueError, TypeError, KeyError) as exc:
            return [{"action": "rejected_doctrine", "reason": str(exc)}]

    def _distill_herb_rules(self, graph, revealed_ids: set[str], step: int) -> list[dict]:
        if not getattr(self.cfg, "distill_herb_rules", False) or graph.ledger.n_cases < 8:
            return []
        n_cases = graph.ledger.n_cases
        if self.pure_skill:
            # Step 1.5 & P0-A showed low-precision/generic-pair herb_rules add noise; keep only
            # high-precision, strict-lift, non-generic micro-skills and prune stale early rules.
            min_cases = max(5, min(10, n_cases // 60 + 3))
            min_support = max(3, min(6, n_cases // 100 + 2))
            max_cue_rate = 0.25
            max_herbs = 4
            candidates = graph.ledger.symptom_contrast_candidates(
                self.kb,
                min_cases=min_cases,
                min_support=min_support,
                limit=80,
                max_cue_rate=max_cue_rate,
                min_prec=0.45,
                min_lift=1.70,
                max_herbs=max_herbs,
                strict_lift=True,
            )
        else:
            min_cases = max(3, min(8, n_cases // 80 + 2))
            min_support = max(2, min(5, n_cases // 120 + 2))
            max_cue_rate = 0.35
            max_herbs = 6
            candidates = graph.ledger.symptom_contrast_candidates(
                self.kb, min_cases=min_cases, min_support=min_support, limit=120)
        if not candidates:
            return []
        by_sym = {item["symptom"]: item for item in candidates}
        existing_by_key = {
            "+".join(c.trigger): c for c in graph.cards.values()
            if c.status == "active" and c.kind == "herb_rule" and c.trigger
        }
        # Suspend obsolete generic rules AND stale small-sample rules that fail to hold up as evidence grows.
        valid_keys = {"+".join(c["triggers"]) for c in candidates}
        for key, card in list(existing_by_key.items()):
            if key in valid_keys:
                continue
            if len(card.trigger) == 1:
                sc = graph.ledger.sym_cases.get(card.trigger[0], 0)
                if n_cases >= 25 and sc / n_cases > max_cue_rate:
                    card.status = "suspended"
                elif self.pure_skill and n_cases >= 50 and sc >= min_cases:
                    card.status = "suspended"
            elif self.pure_skill and n_cases >= 50:
                sc_pair = graph.ledger.pair_sym_cases.get(key, 0)
                if sc_pair >= min_cases or any(
                    graph.ledger.sym_cases.get(t, 0) / n_cases > max_cue_rate for t in card.trigger
                ):
                    card.status = "suspended"
        # Incrementally distill only new cues or cues whose top-3 recommended herbs shifted,
        # while refreshing numeric herb_weights in-place on unchanged active rules.
        to_distill = []
        for cand in candidates:
            key = "+".join(cand["triggers"])
            rec_top3 = [r["herb"] for r in cand["recommended"][:3]]
            rec_map = {r["herb"]: r for r in cand["recommended"]}
            if key in existing_by_key:
                card = existing_by_key[key]
                old_top3 = card.core_herbs[:3]
                if old_top3 == rec_top3 and set(card.core_herbs) <= set(rec_map):
                    card.herb_weights = {h: float(rec_map[h]["weight"]) for h in card.core_herbs}
                    card.avoid_herbs = [h for h in card.avoid_herbs if h in set(cand["avoid_herbs"])]
                    continue
            to_distill.append(cand)
        if not to_distill:
            return []
        chunks = [to_distill[i:i + 16] for i in range(0, len(to_distill), 16)]

        def fetch_chunk(item):
            idx, chunk = item
            payload = {"symptom_candidates": chunk,
                       "existing_symptoms": sorted(existing_by_key),
                       "max_card_chars": self.cfg.max_card_chars}
            resp = self.llm.chat_json(prompts.messages(prompts.DISTILL_HERB_RULES, payload),
                                      sample_key=f"slow:{step}:herb_rules:{idx}", task="distill_herb_rules")
            return resp.data.get("rules", []) if resp.ok and isinstance(resp.data, dict) else []

        chunk_outputs = self.llm.map(fetch_chunk, list(enumerate(chunks)), desc="distill_herb_rules") if len(chunks) > 1 else [fetch_chunk((0, chunks[0]))]
        rules = [r for batch in chunk_outputs if isinstance(batch, list) for r in batch]
        events = []
        evidence = sorted(revealed_ids)[-12:]
        for item in rules:
            if not isinstance(item, dict) or item.get("symptom") not in by_sym:
                continue
            sym = item["symptom"]
            cand = by_sym[sym]
            triggers = list(cand.get("triggers", [sym]))
            rule_key = "+".join(triggers)
            rec_map = {r["herb"]: r for r in cand["recommended"]}
            try:
                raw_core = item.get("core_herbs", []) if isinstance(item.get("core_herbs"), list) else []
                norm_core, _ = self.kb.lexicon.normalize_list(raw_core)
                filtered = [h for h in norm_core if h in rec_map][:max_herbs]
                if len(filtered) < 2:
                    filtered = [r["herb"] for r in cand["recommended"][:min(5, max_herbs)]]
                old_roles = item.get("core_roles") if isinstance(item.get("core_roles"), dict) else {}
                roles = {h: (str(old_roles.get(h) or "主症对应核心药")[:40]) for h in filtered}
                avoid = [h for h in self._clean_avoid(item.get("avoid_herbs", [])) if h in set(cand["avoid_herbs"])]
                if not avoid:
                    avoid = list(cand["avoid_herbs"])
                pitfalls = item.get("pitfalls", [])
                if not isinstance(pitfalls, list) or not pitfalls:
                    pitfalls = [f"{sym}需辨寒热虚实，勿堆砌无据杂药。"]
                pitfalls = [str(p)[:120] for p in pitfalls if isinstance(p, str) and p.strip()][:3]
                weights = {h: float(rec_map[h]["weight"]) for h in filtered}
                body = {
                    "trigger": triggers,
                    "syndrome": str(item.get("syndrome") or f"{sym}核心证候")[:60],
                    "principle": str(item.get("principle") or "辨证施治")[:60],
                    "reasoning": str(item.get("reasoning") or f"{sym}古方高频核心配伍规律。")[:240],
                    "core_herbs": filtered,
                    "core_roles": roles,
                    "avoid_herbs": avoid,
                    "modifications": [],
                    "pitfalls": pitfalls,
                }
                card = self._card(body, evidence, revealed_ids, kind="herb_rule", herb_weights=weights)
                if rule_key in existing_by_key:
                    saved = graph.revise(existing_by_key[rule_key].sid, card)
                    events.append({"action": "revise_herb_rule", "sid": saved.sid, "symptom": sym})
                else:
                    saved = graph.add(card)
                    existing_by_key[rule_key] = saved
                    events.append({"action": "create_herb_rule", "sid": saved.sid, "symptom": sym})
            except (ValueError, TypeError, KeyError) as exc:
                events.append({"action": "rejected_herb_rule", "symptom": sym, "reason": str(exc)})
        return events

    def slow(self, graph, window: list[dict], revealed_ids: set[str], step: int) -> dict:
        rollback = graph.stop_loss(self.cfg.rollback_min_uses, self.cfg.rollback_delta) if self.cfg.rollback else []
        if not self.cfg.cross_case:
            return {"rollback": rollback, "updates": []}
        events = []
        events.extend(self._distill_doctrine(graph, revealed_ids, step))
        events.extend(self._distill_herb_rules(graph, revealed_ids, step))

        protected = {sid for row in window for sid in row["protected"]}
        groups = defaultdict(list)
        card_groups: dict[str, list[dict]] = defaultdict(list)
        ungrouped = []
        for row in window:
            if not row["good"] or not row["bad"]:
                continue
            keys = {graph.cards[sid].syndrome for sid in row["skill_ids"]
                    if sid in graph.cards and graph.cards[sid].kind == "syndrome"}
            if keys:
                for key in sorted(keys):
                    groups[key].append(row)
            else:
                # Cross-window match: attach compatible cases to existing active syndrome cards
                # (including ev=1 cards from earlier windows) so they consolidate instead of remaining orphans.
                matched = self._matching_existing_cards(
                    graph, row.get("text", ""), row.get("gold", []), protected=protected, limit=1
                )
                if matched and row["cid"] not in matched[0].evidence:
                    card_groups[matched[0].sid].append(row)
                else:
                    ungrouped.append(row)
        # Cluster remaining ungrouped contrastive cases by shared clinical cues + Good/Gold herb overlap.
        match_fn = self.kb.match_cues if hasattr(self.kb, "match_cues") else self.kb.match_symptoms
        n_led = max(1, graph.ledger.n_cases)
        clusters: list[tuple[set[str], set[str], list[dict]]] = []
        for row in ungrouped:
            herbs = set(row.get("gold", [])) | set().union(*(set(p["herbs"][:6]) for p in row["good"]))
            cues = {c for c in match_fn(row.get("text", ""))
                    if len(c) >= 2 and (n_led < 25 or graph.ledger.sym_cases.get(c, 0) / n_led <= 0.30)}
            placed = False
            for seed_herbs, seed_cues, members in clusters:
                jacc = len(herbs & seed_herbs) / max(1, len(herbs | seed_herbs))
                shared_cue = bool(cues & seed_cues)
                # Require observable cue alignment alongside herb overlap so unrelated patterns do not fuse.
                can_join = (shared_cue and jacc >= 0.22) if (cues and seed_cues) else (jacc >= 0.35)
                if can_join and len(members) < 8:
                    if _polarity_compatible(row.get("text", ""), members[0].get("text", "")):
                        members.append(row)
                        seed_herbs |= herbs
                        seed_cues |= cues
                        placed = True
                        break
            if not placed:
                clusters.append((set(herbs), set(cues), [row]))
        for idx, (_, _, members) in enumerate(clusters):
            if len({r["cid"] for r in members}) >= 2:
                key = next((p["principle"] for r in members for p in r["good"] if p.get("principle")), f"cluster_{idx}")
                groups[key].extend(members)

        # Cap and sort candidate clusters (cross-window upgrades + largest multi-case clusters first).
        eligible_groups: list[tuple[str, list[dict], str | None]] = []
        for sid, rows in sorted(card_groups.items()):
            seen_cids, dedup_rows = set(), []
            for row in rows:
                if row["cid"] not in seen_cids:
                    seen_cids.add(row["cid"])
                    dedup_rows.append(row)
            old_card = graph.cards.get(sid)
            if old_card is not None and old_card.status == "active" and dedup_rows:
                prior_ev = (set(old_card.evidence) & revealed_ids) - seen_cids
                if len(prior_ev) + len(dedup_rows) >= 2:
                    eligible_groups.append((f"card:{sid}", dedup_rows[:5], sid))
        for key in sorted(groups):
            rows = groups[key]
            seen_cids, dedup_rows = set(), []
            for row in rows:
                if row["cid"] not in seen_cids:
                    seen_cids.add(row["cid"])
                    dedup_rows.append(row)
            if len(dedup_rows) >= 2:
                eligible_groups.append((key, dedup_rows[:6], None))
        eligible_groups.sort(key=lambda x: (0 if x[2] is not None else 1, -len(x[1]), x[0]))
        eligible_groups = eligible_groups[:8]

        def compact_case(row: dict) -> dict:
            return {
                "cid": row["cid"],
                "text": str(row.get("text", ""))[:180],
                "gold": row.get("gold", []),
                "good": [
                    {k: p.get(k, "") for k in ("slot_id", "syndrome", "principle", "formula", "herbs") if p.get(k)}
                    for p in row.get("good", [])[:2]
                ],
                "bad": [
                    {k: p.get(k, "") for k in ("slot_id", "herbs", "failure_type") if p.get(k)}
                    for p in row.get("bad", [])[:2]
                ],
                "skill_ids": row.get("skill_ids", []),
                "protected": row.get("protected", []),
            }

        def fetch_consolidation(item):
            key, rows, anchor_sid = item
            used = {sid for row in rows for sid in row["skill_ids"]
                    if sid in graph.cards and graph.cards[sid].kind == "syndrome"}
            if anchor_sid and anchor_sid in graph.cards:
                used.add(anchor_sid)
            else:
                # Surface up to 2 overlapping existing cards so CONSOLIDATE can revise/merge instead of duplicating.
                cluster_gold = [h for r in rows for h in r.get("gold", [])]
                top_gold = [h for h, _ in Counter(cluster_gold).most_common(8)]
                rep_text = " ".join(r.get("text", "") for r in rows[:3])
                for c in self._matching_existing_cards(graph, rep_text, top_gold, protected=protected, exclude=used, limit=2):
                    used.add(c.sid)
            payload = {"group": key, "cases": [compact_case(r) for r in rows],
                       "skills": [graph.cards[sid].prompt_view() for sid in sorted(used)[:3]],
                       "protected": sorted(protected)[:6], "max_card_chars": self.cfg.max_card_chars}
            resp = self.llm.chat_json(prompts.messages(prompts.CONSOLIDATE, payload),
                                      sample_key=f"slow:{step}:{key}", task="consolidate")
            return key, rows, anchor_sid, used, resp

        responses = self.llm.map(fetch_consolidation, eligible_groups, desc="consolidate") if eligible_groups else []
        for key, rows, anchor_sid, used, response in responses:
            ids = {row["cid"] for row in rows}
            updates = response.data.get("updates", []) if response.ok else []
            if not isinstance(updates, list):
                continue
            for update in updates[:self.cfg.max_updates]:
                try:
                    if not isinstance(update, dict) or update.get("action") not in {"create", "revise", "merge"}:
                        raise ValueError("invalid consolidation action")
                    target, action = update.get("target_id"), update["action"]
                    sources = update.get("evidence_cids", [])
                    if not isinstance(sources, list) or any(not isinstance(cid, str) for cid in sources):
                        raise ValueError("invalid evidence_cids")
                    is_cross_window_upgrade = (
                        anchor_sid is not None and action == "revise" and target == anchor_sid
                        and target in graph.cards and graph.cards[target].status == "active"
                    )
                    if is_cross_window_upgrade:
                        prior_ev = (set(graph.cards[target].evidence) & revealed_ids) - ids
                        new_sources = [c for c in sources if c in ids]
                        if not new_sources or len(prior_ev | set(new_sources)) < 2:
                            raise ValueError("consolidation needs two independent revealed cases")
                        all_evidence = sorted(prior_ev | set(new_sources))
                    else:
                        if len(set(sources)) < 2 or not set(sources) <= ids:
                            raise ValueError("consolidation needs two independent revealed cases")
                        new_sources = list(dict.fromkeys(sources))
                        all_evidence = list(new_sources)
                        if action in {"revise", "merge"} and isinstance(target, str) and target in graph.cards:
                            all_evidence = sorted((set(graph.cards[target].evidence) & revealed_ids) | set(new_sources))
                    card = self._card(update.get("card"), all_evidence, revealed_ids, kind="syndrome")
                    if graph.ledger.n_cases >= 10:
                        card.avoid_herbs = [h for h in card.avoid_herbs
                                            if graph.ledger.gold_counts.get(h, 0) / graph.ledger.n_cases < 0.035]
                    src_rows = [row for row in rows if row["cid"] in set(new_sources)]
                    counts = Counter(h for row in src_rows
                                     for h in set().union(*(set(p["herbs"]) for p in row["good"])))
                    if is_cross_window_upgrade:
                        old_core = set(graph.cards[target].core_herbs)
                        gold_in_src = Counter(h for row in src_rows for h in set(row.get("gold", [])))
                        for h in card.core_herbs:
                            cur_sup = counts[h] + (1 if counts[h] == 0 and gold_in_src[h] > 0 else 0)
                            prior_sup = 1 if h in old_core else 0
                            if cur_sup + prior_sup < 2:
                                raise ValueError("core herbs lack replicated cross-case support")
                    else:
                        if any(counts[h] < 2 for h in card.core_herbs):
                            raise ValueError("core herbs lack replicated cross-case support")
                    gold_counts = Counter(h for row in src_rows for h in set(row.get("gold", [])))
                    card.herb_weights = {
                        h: round((0.6 * gold_counts[h] + 0.4 * counts[h]) / max(1, len(src_rows)), 3)
                        for h in card.core_herbs
                    }
                    risks = set(self.kb.safety.violations(card.core_herbs))
                    if risks and not all(risks <= set(self.kb.safety.violations(row["gold"]))
                                         for row in src_rows):
                        raise ValueError("consolidation introduces contraindications")
                    merge_ids = update.get("merge_ids", []) if action == "merge" else []
                    if not isinstance(merge_ids, list) or any(not isinstance(s, str) for s in merge_ids):
                        raise ValueError("invalid merge_ids")
                    if action != "create":
                        if not isinstance(target, str) or target not in used or target in protected or graph.cards[target].status != "active":
                            raise ValueError("protected, unavailable or inactive revision target")
                        min_ov = 0.60 if len(graph.cards[target].evidence) >= 3 else 0.50
                        if core_overlap(graph.cards[target], card) < min_ov:
                            raise ValueError("cross-case revision would overwrite skill identity")
                        if is_cross_window_upgrade and not any(
                            self._observable_alignment(r.get("text", ""), graph.cards[target], graph) for r in src_rows
                        ):
                            raise ValueError("cross-window revision lacks observable cue alignment")
                    if action == "merge":
                        if not merge_ids or target in merge_ids or not set(merge_ids) <= used or set(merge_ids) & protected:
                            raise ValueError("invalid or protected merge source")
                        for sid in merge_ids:
                            source = graph.cards[sid]
                            if source.status != "active" or core_overlap(source, card) < 0.5:
                                raise ValueError("merge source has a different identity")
                            if any(e.target == target and e.kind in {"parallel", "differential"} for e in source.links):
                                raise ValueError("cannot merge explicit differential or parallel branches")
                    prior_trigs = graph.cards[target].trigger if (action != "create" and isinstance(target, str) and target in graph.cards) else ()
                    card.trigger = self._ground_triggers(
                        card.trigger, [r.get("text", "") for r in src_rows], graph,
                        prior_triggers=prior_trigs, max_triggers=5,
                    )
                    validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, revealed_ids,
                                  max_trigger_chars=getattr(self.cfg, "max_trigger_chars", 60))
                    if action == "merge":
                        saved = graph.merge(target, card, merge_ids, all_evidence)
                    else:
                        saved = graph.add(card) if action == "create" else graph.revise(target, card)
                    events.append({"action": action, "sid": saved.sid, "group": key})
                except (ValueError, TypeError, KeyError) as exc:
                    events.append({"action": "rejected", "reason": str(exc), "group": key})
        return {"rollback": rollback, "updates": events}
