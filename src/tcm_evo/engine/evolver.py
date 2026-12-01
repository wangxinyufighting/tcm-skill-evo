from __future__ import annotations

import copy
from collections import Counter, defaultdict

from ..kb.verifier import KnowledgeVerifier
from ..skill.validator import core_overlap, validate_card
from ..types import SkillCard
from . import prompts

BODY_FIELDS = {"trigger", "reasoning", "syndrome", "principle", "core_herbs", "core_roles",
               "modifications", "pitfalls", "evidence"}


class Evolver:
    def __init__(self, cfg, kb, llm):
        self.cfg, self.kb, self.llm = cfg.evolver, kb, llm
        self.verifier = KnowledgeVerifier(kb)

    def _card(self, value: dict, evidence: list[str], allowed: set[str]) -> SkillCard:
        if not isinstance(value, dict) or set(value) - BODY_FIELDS:
            raise ValueError("unexpected skill body fields")
        body = copy.deepcopy(value)
        body["evidence"] = sorted(set(evidence))
        card = SkillCard(sid="", **body)
        validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed)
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
                grouped[(p.skill_id, p.skill_version)].append(buckets.scores[p.slot_id].f1)
        for (sid, version), scores in grouped.items():
            graph.record(sid, version, sum(scores) / len(scores), baseline.f1, protected=sid in protected)

    def fast(self, case, gold, prescriptions, buckets, graph, revealed_ids: set[str]) -> dict:
        if case.split != "train":
            raise ValueError("skill evolution is train-only")
        self._record(graph, prescriptions, buckets)
        by_id = {p.slot_id: p for p in prescriptions}
        record = {"cid": case.cid, "text": case.text, "gold": list(gold),
                  "good": [by_id[s].to_dict() for s in buckets.good],
                  "bad": [{**by_id[s].to_dict(), "failure_type": buckets.scores[s].failure_type}
                          for s in buckets.bad],
                  "alternative": [by_id[s].to_dict() for s in buckets.alternative],
                  "skill_ids": sorted({p.skill_id for p in prescriptions if p.skill_id}),
                  "protected": sorted(self._protected(prescriptions, buckets))}
        if self.cfg.skip_non_contrastive and not buckets.contrastive:
            return {"status": "not_contrastive", "updates": [], "record": record}
        if not buckets.good:
            return {"status": "no_good", "updates": [], "record": record}
        diagnosis = self.verifier.contrast(case.text, gold, [by_id[s].herbs for s in buckets.good],
                                           [by_id[s].herbs for s in buckets.bad])
        protected = self._protected(prescriptions, buckets)
        bad_cards = {p.skill_id for p in prescriptions if p.skill_id and p.slot_id in buckets.bad}
        used = set(record["skill_ids"])
        payload = {"case": case.public(), "gold": gold, "good": record["good"], "bad": record["bad"],
                   "alternative": record["alternative"], "diagnosis": diagnosis,
                   "skills": [graph.cards[sid].prompt_view() for sid in sorted(used) if sid in graph.cards],
                   "max_card_chars": self.cfg.max_card_chars}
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
                if action == "revise" and (not isinstance(target, str) or target not in used or target not in graph.cards):
                    raise ValueError("revision target must have competed in this case")
                evidence = sorted(set(graph.cards[target].evidence) | {case.cid}) if action == "revise" else [case.cid]
                card = self._card(update.get("card"), evidence, allowed)
                downgrade = ""
                if action == "revise" and target in protected:
                    action, downgrade = "create", "parallel_protection"
                elif (action == "revise" and self.cfg.differential_links and target in bad_cards
                      and core_overlap(graph.cards[target], card) < 0.5):
                    action, downgrade = "create", "identity_protection"
                if action == "revise":
                    old_core = set(graph.cards[target].core_herbs)
                    min_cur = min(2, len(card.core_herbs))
                    if not any(set(card.core_herbs) <= (old_core | set(by_id[s].herbs))
                               and len(set(card.core_herbs) & set(by_id[s].herbs)) >= min_cur for s in sources):
                        raise ValueError("revised core herbs must come from old skill or good prescription with current support")
                    card.evidence = sorted(set(graph.cards[target].evidence) | {case.cid})
                    validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed)
                    saved = graph.revise(target, card)
                else:
                    if not any(set(card.core_herbs) <= set(by_id[s].herbs) for s in sources):
                        raise ValueError("core herbs must be supported together by a good prescription")
                    card.evidence = [case.cid]
                    card.modifications = [m for m in card.modifications if set(m["evidence"]) <= {case.cid}]
                    validate_card(card, self.kb.lexicon, self.cfg.max_card_chars, allowed)
                    saved = graph.add(card)
                if self.cfg.differential_links:
                    for sid in sorted(protected):
                        graph.link(sid, saved.sid, "parallel", [case.cid])
                    for sid in sorted(bad_cards - protected):
                        if sid == saved.sid or core_overlap(graph.cards[sid], saved) >= 0.5:
                            continue
                        # Use observed trigger differences, not an invented clinical discriminator.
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

    def slow(self, graph, window: list[dict], revealed_ids: set[str], step: int) -> dict:
        rollback = graph.stop_loss(self.cfg.rollback_min_uses, self.cfg.rollback_delta) if self.cfg.rollback else []
        if not self.cfg.cross_case:
            return {"rollback": rollback, "updates": []}
        protected = {sid for row in window for sid in row["protected"]}
        groups = defaultdict(list)
        for row in window:
            if not row["good"] or not row["bad"]:
                continue
            keys = {graph.cards[sid].syndrome for sid in row["skill_ids"] if sid in graph.cards}
            if not keys:
                keys = {p["principle"] for p in row["good"] if p["principle"]}
            for key in sorted(keys):
                groups[key].append(row)
        events = []
        for key in sorted(groups):
            rows = groups[key]
            if len({row["cid"] for row in rows}) < 2:
                continue
            ids = {row["cid"] for row in rows}
            used = {sid for row in rows for sid in row["skill_ids"] if sid in graph.cards}
            payload = {"group": key, "cases": rows,
                       "skills": [graph.cards[sid].prompt_view() for sid in sorted(used)],
                       "protected": sorted(protected), "max_card_chars": self.cfg.max_card_chars}
            response = self.llm.chat_json(prompts.messages(prompts.CONSOLIDATE, payload),
                sample_key=f"slow:{step}:{key}", task="consolidate")
            updates = response.data.get("updates", []) if response.ok else []
            if not isinstance(updates, list):
                continue
            for update in updates[:self.cfg.max_updates]:
                try:
                    if not isinstance(update, dict) or update.get("action") not in {"create", "revise", "merge"}:
                        raise ValueError("invalid consolidation action")
                    sources = update.get("evidence_cids", [])
                    if not isinstance(sources, list) or any(not isinstance(cid, str) for cid in sources):
                        raise ValueError("invalid evidence_cids")
                    if len(set(sources)) < 2 or not set(sources) <= ids:
                        raise ValueError("consolidation needs two independent revealed cases")
                    card = self._card(update.get("card"), sources, revealed_ids)
                    counts = Counter(h for row in rows if row["cid"] in sources
                                     for h in set().union(*(set(p["herbs"]) for p in row["good"])))
                    if any(counts[h] < 2 for h in card.core_herbs):
                        raise ValueError("core herbs lack replicated cross-case support")
                    risks = set(self.kb.safety.violations(card.core_herbs))
                    if risks and not all(risks <= set(self.kb.safety.violations(row["gold"]))
                                         for row in rows if row["cid"] in sources):
                        raise ValueError("consolidation introduces contraindications")
                    target, action = update.get("target_id"), update["action"]
                    merge_ids = update.get("merge_ids", []) if action == "merge" else []
                    if not isinstance(merge_ids, list) or any(not isinstance(s, str) for s in merge_ids):
                        raise ValueError("invalid merge_ids")
                    if action != "create":
                        if not isinstance(target, str) or target not in used or target in protected or graph.cards[target].status != "active":
                            raise ValueError("protected, unavailable or inactive revision target")
                        if core_overlap(graph.cards[target], card) < 0.5:
                            raise ValueError("cross-case revision would overwrite skill identity")
                    if action == "merge":
                        if not merge_ids or target in merge_ids or not set(merge_ids) <= used or set(merge_ids) & protected:
                            raise ValueError("invalid or protected merge source")
                        for sid in merge_ids:
                            source = graph.cards[sid]
                            if source.status != "active" or core_overlap(source, card) < 0.5:
                                raise ValueError("merge source has a different identity")
                            if any(e.target == target and e.kind in {"parallel", "differential"} for e in source.links):
                                raise ValueError("cannot merge explicit differential or parallel branches")
                    if action == "merge":
                        saved = graph.merge(target, card, merge_ids, sources)
                    else:
                        saved = graph.add(card) if action == "create" else graph.revise(target, card)
                    events.append({"action": action, "sid": saved.sid, "group": key})
                except (ValueError, TypeError, KeyError) as exc:
                    events.append({"action": "rejected", "reason": str(exc), "group": key})
        return {"rollback": rollback, "updates": events}
