from __future__ import annotations

import copy
from collections import Counter, defaultdict

from ..kb.verifier import KnowledgeVerifier
from ..skill.validator import core_overlap, validate_card
from ..types import SkillCard
from . import prompts

BODY_FIELDS = {"trigger", "reasoning", "syndrome", "principle", "formula", "core_herbs", "core_roles",
               "modifications", "pitfalls", "evidence", "kind", "avoid_herbs", "herb_weights"}


class Evolver:
    def __init__(self, cfg, kb, llm):
        self.cfg, self.kb, self.llm = cfg.evolver, kb, llm
        self.verifier = KnowledgeVerifier(kb)

    def _clean_avoid(self, raw) -> list[str]:
        if not isinstance(raw, list):
            return []
        herbs = [h for h in raw if isinstance(h, str)]
        norm, _ = self.kb.lexicon.normalize_list(herbs)
        return norm[:10]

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
                card = self._card(update.get("card"), evidence, allowed, kind="syndrome")
                downgrade = ""
                if action == "revise" and target in protected:
                    action, downgrade = "create", "parallel_protection"
                elif (action == "revise" and self.cfg.differential_links and target in bad_cards
                      and core_overlap(graph.cards[target], card) < 0.5):
                    action, downgrade = "create", "identity_protection"
                gold_set = set(gold)
                min_gold = min(2, len(card.core_herbs), len(gold_set))
                if action == "revise":
                    old_core = set(graph.cards[target].core_herbs)
                    if not any(set(card.core_herbs) <= (old_core | gold_set | set(by_id[s].herbs))
                               and len(set(card.core_herbs) & (gold_set | set(by_id[s].herbs))) >= min_gold for s in sources):
                        raise ValueError("revised core herbs must come from old skill, gold, or good prescription with current support")
                    card.evidence = sorted(set(graph.cards[target].evidence) | {case.cid})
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
        min_cases = max(3, min(8, n_cases // 80 + 2))
        min_support = max(2, min(5, n_cases // 120 + 2))
        candidates = graph.ledger.symptom_contrast_candidates(
            self.kb, min_cases=min_cases, min_support=min_support, limit=120)
        if not candidates:
            return []
        by_sym = {item["symptom"]: item for item in candidates}
        existing_by_key = {
            "+".join(c.trigger): c for c in graph.cards.values()
            if c.status == "active" and c.kind == "herb_rule" and c.trigger
        }
        # Suspend obsolete overly generic herb_rules (e.g. if a block-wide term exceeds max_cue_rate).
        valid_keys = {"+".join(c["triggers"]) for c in candidates}
        for key, card in list(existing_by_key.items()):
            if key not in valid_keys and len(card.trigger) == 1:
                if n_cases >= 25 and graph.ledger.sym_cases.get(card.trigger[0], 0) / n_cases > 0.35:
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
                filtered = [h for h in norm_core if h in rec_map][:6]
                if len(filtered) < 2:
                    filtered = [r["herb"] for r in cand["recommended"][:5]]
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
                ungrouped.append(row)
        # Cluster ungrouped contrastive cases by shared clinical cues + Good/Gold herb overlap.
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
                if (jacc >= 0.28 or (shared_cue and jacc >= 0.20)) and len(members) < 8:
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

        # Cap and sort candidate clusters (largest multi-case clusters first), then run LLM calls in parallel!
        eligible_groups = []
        for key in sorted(groups):
            rows = groups[key]
            # Deduplicate by cid inside each group
            seen_cids, dedup_rows = set(), []
            for row in rows:
                if row["cid"] not in seen_cids:
                    seen_cids.add(row["cid"])
                    dedup_rows.append(row)
            if len(dedup_rows) >= 2:
                eligible_groups.append((key, dedup_rows[:3]))
        eligible_groups.sort(key=lambda x: (-len(x[1]), x[0]))
        eligible_groups = eligible_groups[:6]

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
            key, rows = item
            used = {sid for row in rows for sid in row["skill_ids"]
                    if sid in graph.cards and graph.cards[sid].kind == "syndrome"}
            payload = {"group": key, "cases": [compact_case(r) for r in rows],
                       "skills": [graph.cards[sid].prompt_view() for sid in sorted(used)[:3]],
                       "protected": sorted(protected)[:6], "max_card_chars": self.cfg.max_card_chars}
            resp = self.llm.chat_json(prompts.messages(prompts.CONSOLIDATE, payload),
                                      sample_key=f"slow:{step}:{key}", task="consolidate")
            return key, rows, used, resp

        responses = self.llm.map(fetch_consolidation, eligible_groups, desc="consolidate") if eligible_groups else []
        for key, rows, used, response in responses:
            ids = {row["cid"] for row in rows}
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
                    card = self._card(update.get("card"), sources, revealed_ids, kind="syndrome")
                    if graph.ledger.n_cases >= 10:
                        card.avoid_herbs = [h for h in card.avoid_herbs
                                            if graph.ledger.gold_counts.get(h, 0) / graph.ledger.n_cases < 0.035]
                    src_rows = [row for row in rows if row["cid"] in sources]
                    counts = Counter(h for row in src_rows
                                     for h in set().union(*(set(p["herbs"]) for p in row["good"])))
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
