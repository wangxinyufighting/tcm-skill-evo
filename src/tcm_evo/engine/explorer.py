from __future__ import annotations

from ..eval.baselines import BaselineMemory, consensus_order, validate_method
from ..skill.validator import contains_case_copy
from ..types import Prescription
from . import prompts


class Explorer:
    def __init__(self, cfg, kb, llm):
        self.cfg, self.kb, self.llm = cfg, kb, llm
        validate_method(cfg.method)

    def _knowledge(self, text: str) -> dict:
        evidence = self.kb.evidence(text)
        return {"symptoms": evidence["symptoms"], "syndromes": self.kb.candidates(text),
                "supported_herbs": sorted({h for herbs in evidence["direct"].values() for h in herbs})}

    def explore(self, case, graph, history, baseline: BaselineMemory | None = None, *, eval_mode: bool = False) -> dict:
        cfg, method = self.cfg.explorer, self.cfg.method
        baseline = baseline or BaselineMemory()
        public = case.public()
        trace = {}
        is_kd = method == "kd_cse"
        knowledge = self._knowledge(case.text) if is_kd else {}
        use_rag = (is_kd and cfg.use_case_rag) or method in {"case_rag", "copy_top3"}
        neighbors = history.retrieve(case, cfg.case_rag_k) if use_rag else []
        if method == "copy_top3":
            candidates = [Prescription("S0", [], ok=False, error="no_revealed_neighbor")]
            if neighbors:
                candidates = [Prescription(f"C{i + 1}", list(row["herbs"]), principle="case_copy")
                              for i, row in enumerate(neighbors[:3])]
            return {"case": public, "plan": {"method": method, "neighbor_ids": [r["cid"] for r in neighbors]},
                    "candidates": [p.to_dict() for p in candidates],
                    "selected": [p.slot_id for p in candidates], "prompts": trace}
        target_paths = cfg.eval_n_paths if (eval_mode and getattr(cfg, "eval_n_paths", 0) > 0) else cfg.n_paths
        n_paths = 1 if method in {"s0", "case_rag", "reflexion", "expel"} else target_paths
        skill_limit = 1 if (eval_mode and n_paths == 1) else min(getattr(cfg, "max_skills", 3), max(0, n_paths - 1))
        skills = graph.retrieve(case.text, self.kb, limit=skill_limit,
                                include_links=self.cfg.evolver.differential_links and skill_limit > 1,
                                exclude_cid=case.cid) if is_kd else []
        if eval_mode and is_kd and n_paths == 1 and skills:
            slots = [{"id": skills[0].sid, "kind": "skill", "skill": skills[0].prompt_view(),
                      "principle": skills[0].principle, "temperature": 0.0}]
            drafts, plan_error = [], ""
        else:
            slots = [{"id": "S0", "kind": "baseline", "temperature": 0.0}]
            drafts, plan_error = [], ""
            if is_kd and cfg.structured and n_paths > 1:
                planning = prompts.messages(prompts.PLAN, {"case": public, "knowledge": knowledge,
                    "skills": [card.prompt_view() for card in skills], "max_drafts": cfg.max_drafts})
                trace["plan"] = planning
                response = self.llm.chat_json(planning, sample_key=f"{case.cid}:plan", task="plan")
                plan_error = response.error
                raw_drafts = response.data.get("drafts", []) if response.ok else []
                if isinstance(raw_drafts, list):
                    axes, routes = set(), set()
                    for draft in raw_drafts:
                        if not isinstance(draft, dict) or contains_case_copy(draft):
                            continue
                        if any(not isinstance(draft.get(key), str) or not draft[key].strip()
                               for key in ("axis", "syndrome", "principle", "reasoning")):
                            continue
                        axis = draft["axis"]
                        route = (draft["syndrome"].strip(), draft["principle"].strip())
                        if axis not in {"寒热", "虚实", "脏腑", "治法"} or axis in axes or route in routes:
                            continue
                        axes.add(axis)
                        routes.add(route)
                        drafts.append({key: draft[key][:240] for key in ("axis", "syndrome", "principle", "reasoning")})
            for card in skills:
                if len(slots) < n_paths:
                    slots.append({"id": card.sid, "kind": "skill", "skill": card.prompt_view(),
                                  "principle": card.principle, "temperature": 0.0})
            for i, draft in enumerate(drafts[:min(cfg.max_drafts, max(0, n_paths - len(slots)))]):
                slots.append({"id": f"D{i + 1}", "kind": "draft", "temperature": 0.0, **draft})
            while len(slots) < n_paths:
                slots.append({"id": f"R{len(slots)}", "kind": "resample", "temperature": cfg.resample_temp})
        rules = baseline.retrieve(case, method)

        def prescribe(slot):
            # S0 in KD-CSE is always the exact zero-memory, zero-KB comparator.
            pure_s0 = slot["id"] == "S0" and method in {"kd_cse", "s0", "resample", "naive_contrastive"}
            payload = {"case": public, "slot": slot, "vocabulary": self.kb.lexicon.labels,
                       "max_herbs": cfg.max_herbs}
            if not pure_s0:
                if knowledge:
                    payload["knowledge"] = knowledge
                if neighbors:
                    payload["cases"] = neighbors
                if rules:
                    payload["rules"] = rules
            request = prompts.messages(prompts.PRESCRIBE, payload)
            response = self.llm.chat_json(request, temperature=slot["temperature"],
                                         sample_key=f"{case.cid}:prescribe:{slot['id']}", task="prescribe")
            candidate = Prescription(slot["id"], skill_id=slot.get("skill", {}).get("sid"),
                                     skill_version=slot.get("skill", {}).get("version"))
            raw = response.data.get("herbs")
            if not response.ok:
                candidate.ok, candidate.error = False, response.error or "invalid_json"
            elif not isinstance(raw, list) or any(not isinstance(h, str) for h in raw):
                candidate.ok, candidate.error = False, "invalid_herb_schema"
            else:
                candidate.herbs, unknown = self.kb.lexicon.normalize_list(raw)
                candidate.oov = unknown
                too_many_oov = bool(unknown) and (getattr(cfg, "strict_vocab", False) or len(unknown) >= len(candidate.herbs))
                if too_many_oov or not candidate.herbs or len(candidate.herbs) > cfg.max_herbs:
                    candidate.ok = False
                    candidate.error = "unknown_herbs" if too_many_oov else "empty_prescription" if not candidate.herbs else "too_many_herbs"
                for field in ("principle", "reasoning"):
                    value = response.data.get(field, "")
                    if not isinstance(value, str):
                        candidate.ok, candidate.error = False, "invalid_text_schema"
                    else:
                        setattr(candidate, field, value[:800])
            return candidate, request

        outputs = self.llm.map(prescribe, slots, desc="exploration")
        candidates = [candidate for candidate, _ in outputs]
        trace.update({candidate.slot_id: request for candidate, request in outputs})
        if method in {"resample", "naive_contrastive"}:
            order = consensus_order(candidates)
        elif len(candidates) == 1:
            order = [candidates[0].slot_id]
        else:
            selection = prompts.messages(prompts.SELECT, {"case": public,
                "candidates": [p.to_dict() for p in candidates], "k_output": cfg.k_output})
            trace["select"] = selection
            response = self.llm.chat_json(selection, sample_key=f"{case.cid}:select", task="select")
            order = response.data.get("slot_ids", []) if response.ok else []
            if not isinstance(order, list):
                order = []
        by_id = {p.slot_id: p for p in candidates}
        selected, seen_sets = [], set()
        for slot_id in order + [p.slot_id for p in candidates]:
            if not isinstance(slot_id, str) or slot_id not in by_id:
                continue
            candidate = by_id[slot_id]
            identity = tuple(sorted(candidate.herbs))
            if not candidate.ok or identity in seen_sets:
                continue
            seen_sets.add(identity)
            selected.append(slot_id)
            if len(selected) >= cfg.k_output:
                break
        if not selected:
            selected = ["S0"]
        return {"case": public, "plan": {"method": method, "slots": slots, "error": plan_error,
                 "neighbor_ids": [r["cid"] for r in neighbors]},
                "candidates": [p.to_dict() for p in candidates], "selected": selected, "prompts": trace}
