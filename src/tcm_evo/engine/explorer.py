from __future__ import annotations

import re
from collections import defaultdict

from ..config import assert_pure_skill_runtime
from ..eval.baselines import BaselineMemory, consensus_order, validate_method
from ..skill.rulebook import synthesize_skill_evidence
from ..skill.validator import contains_case_copy
from ..types import Prescription
from . import prompts


class Explorer:
    def __init__(self, cfg, kb, llm, prior=None, rulebook=None):
        self.cfg, self.kb, self.llm, self.prior, self.rulebook = cfg, kb, llm, prior, rulebook
        self._vocab_text = "、".join(kb.lexicon.labels)
        validate_method(cfg.method)
        assert_pure_skill_runtime(cfg, kb, prior=prior, rulebook=rulebook)

    def _is_ambiguous(self, text: str) -> bool:
        clean = re.sub(r"[\W_]+", "", text)
        if len(clean) <= 26:
            return True
        cues = self.kb.match_cues(text) if hasattr(self.kb, "match_cues") else self.kb.match_symptoms(text)
        return len(cues) < 2

    def _knowledge(self, text: str) -> dict:
        if getattr(self.cfg.explorer, "pure_skill", False):
            # P0-A/P0-B proved raw KG regex metadata (M1_KG_only) hurts -1.0pp while M2_Skill_only
            # (zero inference KG) is stronger. Respect explorer.inject_kg_context (default False in pure_skill.yaml)
            # while always retaining safety contraindication warnings if triggered.
            out: dict = {}
            if getattr(self.cfg.explorer, "inject_kg_context", True):
                if hasattr(self.kb, "clinical_style"):
                    out["style"] = self.kb.clinical_style(text)
                cues = self.kb.match_cues(text) if hasattr(self.kb, "match_cues") else self.kb.match_symptoms(text)
                if cues:
                    out["matched_cues"] = cues[:10]
            if hasattr(self.kb, "kg_context"):
                kg_ctx = self.kb.kg_context(text)
                if kg_ctx.get("cautions"):
                    out["cautions"] = kg_ctx["cautions"]
            return out
        evidence = self.kb.evidence(text)
        mono_scores = evidence.get("mono_scores") or {}
        herb_cov: dict[str, int] = defaultdict(int)
        for sym, herbs in evidence["direct"].items():
            w = 2 if len(sym) >= 2 else 1
            for h in herbs:
                herb_cov[h] += w
        ranked_herbs = sorted(
            herb_cov,
            key=lambda h: (-herb_cov[h], -round(mono_scores.get(h, 0.0), 4), h),
        )[:24]
        out = {"symptoms": evidence["symptoms"],
               "syndromes": self.kb.candidates(text, limit=6),
               "supported_herbs": ranked_herbs,
               "top_monograph_herbs": self.kb.top_monograph_herbs(text, limit=10)}
        if hasattr(self.kb, "kg_context"):
            kg_ctx = self.kb.kg_context(text)
            if kg_ctx.get("kg_syndromes"):
                out["kg_syndromes"] = kg_ctx["kg_syndromes"]
            if kg_ctx.get("kg_supported_herbs"):
                out["kg_supported_herbs"] = kg_ctx["kg_supported_herbs"]
            if kg_ctx.get("cautions"):
                out["cautions"] = kg_ctx["cautions"]
        return out

    def _synthesize_consensus(self, case, candidates: list[Prescription], top_slot: str | None,
                              graph, doctrine_cards, syndrome_scored, herb_rule_cards,
                              *, eval_mode: bool = False,
                              prior_scores: dict[str, float] | None = None,
                              rulebook_scores: dict[str, float] | None = None,
                              rulebook_avoid: list[str] | None = None,
                              traceable_mode: bool = False,
                              ext_top_lex_sim: float = 0.0) -> Prescription | None:
        cfg = self.cfg.explorer
        if getattr(cfg, "pure_skill", False) and traceable_mode:
            raise ValueError("pure_skill forbids traceable_mode fusion")
        valid = [p for p in candidates if p.ok and p.herbs]
        if len(valid) < 2:
            return None
        has_skills = bool(doctrine_cards or syndrome_scored or herb_rule_cards)
        scores: dict[str, float] = defaultdict(float)
        proposed_pool: set[str] = set()
        sum_w = 0.0
        rrf_k = 2.0 if traceable_mode else 2.5
        has_trace_pair = traceable_mode and any(p.slot_id == "S_rule" for p in valid) and any(
            p.slot_id in {"S_archetype", "S_skill"} for p in valid
        )
        style = self.kb.clinical_style(case.text) if hasattr(self.kb, "clinical_style") else "历代古方"
        is_modern = style == "现代药典"
        for p in valid:
            if p.slot_id == "S0":
                base_s0 = float(getattr(cfg, "w_s0", 0.85))
                if has_trace_pair:
                    w = 1.25 if is_modern else 0.20
                elif traceable_mode:
                    w = 0.85 if is_modern else min(base_s0, 0.20)
                elif not has_skills:
                    w = 1.6 if eval_mode else 1.8
                elif eval_mode and not syndrome_scored:
                    # On unseen specialties without a matched syndrome card, keep S0 anchored.
                    w = max(base_s0, 1.0)
                else:
                    w = base_s0
            elif p.slot_id == "S_panel":
                w = float(getattr(cfg, "w_panel", 1.00))
            elif p.slot_id == "S_master":
                w = 1.85
            elif p.slot_id == "S_rule":
                w = 1.45 if has_trace_pair else (2.60 if traceable_mode else 2.45)
            elif p.slot_id == "S_ext_formula":
                if has_trace_pair:
                    w = 1.20 if is_modern else (1.25 if ext_top_lex_sim >= 0.60 else 0.45)
                else:
                    w = 0.95 if is_modern else (0.55 if traceable_mode else 1.90)
            elif p.slot_id in {"S_archetype", "S_skill"}:
                w = 1.05 if has_trace_pair else (2.20 if traceable_mode else 1.95)
            elif p.slot_id == "S_explore":
                w = 1.45
            elif p.slot_id == "S_syndrome":
                w = 1.80
            elif p.slot_id == "S_classic":
                w = 0.35 if has_trace_pair else (0.45 if traceable_mode else 1.45)
            elif p.slot_id == "S_kb":
                w = 1.50
            elif p.slot_id == "C_core":
                w = 1.35
            elif p.skill_id and p.skill_id in graph.cards:
                st = graph.cards[p.skill_id].stats.get(str(p.skill_version), {})
                delta = st.get("mean_delta_top5", 0.0) or st.get("mean_delta_s0", 0.0)
                w = 1.45 + (max(-0.30, min(0.45, 1.5 * delta)) if st.get("uses", 0) >= 2 else 0.0)
            elif "_alt" in p.slot_id:
                # Secondary plausible syndrome branches stay in candidates for multi-syndrome
                # clinical triage (Set-F1@3) without diluting primary Top-5 consensus.
                w = 0.0
            elif p.slot_id == "D1":
                w = 1.30
            elif p.slot_id.startswith("D"):
                # Contrarian exploration axes carry lower consensus weight than primary paths.
                w = 0.60
            else:
                w = 0.85
            if top_slot and p.slot_id == top_slot and not traceable_mode:
                w *= 1.15
            sum_w += w
            seen_h = list(dict.fromkeys(p.herbs))
            proposed_pool.update(seen_h)
            for rank, h in enumerate(seen_h):
                scores[h] += w / (rank + rrf_k)
        if sum_w > 0:
            for h in list(scores):
                scores[h] /= sum_w
        # Normalize LLM multi-expert RRF to [0, 1] so skill tie-breakers never drown out LLM clinical judgment.
        max_rrf = max(scores.values(), default=0.0)
        if max_rrf > 0:
            for h in list(scores):
                scores[h] /= max_rrf

        # Accumulate bounded skill tie-breaks separately so multi-tier cards cannot triple-stack generic herbs.
        skill_bonus: dict[str, float] = defaultdict(float)
        avoid_penalty: dict[str, float] = defaultdict(float)

        # Tier-2 Multi-Case Syndrome Skill Card gentle tie-break (strictly over LLM-proposed or high-confidence cards)
        w_skill = float(getattr(cfg, "w_skill", 0.08))
        w_avoid = float(getattr(cfg, "w_avoid", 0.06))
        case_syms = set(self.kb.match_cues(case.text) if hasattr(self.kb, "match_cues") else self.kb.match_symptoms(case.text))
        for ret_score, card in syndrome_scored:
            if len(card.evidence) < 2 and getattr(cfg, "min_skill_evidence", 1) >= 2:
                continue
            st = card.stats.get(str(card.version), {})
            delta = st.get("mean_delta_top5", 0.0) or st.get("mean_delta_s0", 0.0)
            rel = min(1.0, max(0.1, ret_score)) * (1.0 + max(-0.3, min(0.4, 2.0 * delta)) if st.get("uses", 0) >= 2 else 1.0)
            for rank, h in enumerate(card.core_herbs):
                if h not in proposed_pool and (len(card.evidence) < 3 or ret_score < 0.45):
                    continue
                hw = float(card.herb_weights.get(h, 0.55))
                skill_bonus[h] += w_skill * rel * (0.4 + 0.6 * hw) / (1.0 + 0.25 * rank)
                proposed_pool.add(h)
            for mod in card.modifications:
                cond = mod.get("condition", "")
                if cond and (cond in case.text or any(s in cond for s in case_syms if len(s) >= 2)):
                    for h in mod.get("add", []):
                        if h in proposed_pool or len(card.evidence) >= 2:
                            skill_bonus[h] += w_skill * rel * 0.45
                            proposed_pool.add(h)
                    for h in mod.get("remove", []):
                        if h in scores:
                            avoid_penalty[h] += w_avoid * rel * 0.40
            if len(card.evidence) >= 2:
                for h in card.avoid_herbs:
                    if h in scores:
                        avoid_penalty[h] += w_avoid * rel * 0.45

        # Tier-3 Discriminating Symptom-Herb Micro-Skill gentle tie-break (strictly over proposed_pool!)
        w_rule = float(getattr(cfg, "w_rule", 0.08))
        if herb_rule_cards:
            norm = max(1.0, len(herb_rule_cards) ** 0.5)
            for card in herb_rule_cards:
                combo_mult = 1.35 if len(card.trigger) >= 2 else 1.0
                for rank, h in enumerate(card.core_herbs):
                    if h not in proposed_pool:
                        continue
                    hw = float(card.herb_weights.get(h, 0.40))
                    skill_bonus[h] += (w_rule / norm) * combo_mult * hw / (1.0 + 0.15 * rank)
                for h in card.avoid_herbs:
                    if h in scores:
                        avoid_penalty[h] += (w_avoid / norm) * 0.45

        # Tier-1 Global Doctrine gentle prior (strictly over already-proposed herbs)
        w_doc = float(getattr(cfg, "w_doctrine", 0.03))
        for card in doctrine_cards:
            for h in card.core_herbs:
                if h in proposed_pool:
                    hw = float(card.herb_weights.get(h, 0.25))
                    skill_bonus[h] += w_doc * hw
            for h in card.avoid_herbs:
                if h in scores:
                    avoid_penalty[h] += w_avoid * 0.55

        # Distilled lift-gated classical herb-pair synergy (strictly over proposed_pool)
        w_pair = float(getattr(cfg, "w_pair", 0.06))
        if w_pair > 0.0 and hasattr(graph, "ledger") and graph.ledger.n_cases >= 8 and scores:
            anchors = [h for h, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:4]]
            for h in list(proposed_pool):
                syn = sum(graph.ledger.pair_affinity(a, h) for a in anchors if a != h) / max(1, len(anchors))
                if syn > 0.0:
                    skill_bonus[h] += w_pair * syn

        # Route A (Pure Interpretable TCM Skills): combine normalized multi-path LLM consensus (weight=1.0)
        # with transparent matched TCMRuleBook skill-card evidence (w_rulebook <= 1.0, LLM stays primary!)
        # and explicit evolved SkillGraph cards. Legacy neural prior is only used if explicitly enabled.
        w_rb = float(getattr(cfg, "w_rulebook", 0.0))
        w_prior = float(getattr(cfg, "w_prior", 2.50))
        if rulebook_scores and w_rb > 0.0 and not (prior_scores and w_prior > 0.0):
            if not traceable_mode:
                for h, b in skill_bonus.items():
                    scores[h] += min(0.30, b)
            rb_eff = (0.45 * w_rb) if (traceable_mode and is_modern) else w_rb
            for h, rv in rulebook_scores.items():
                scores[h] += rb_eff * float(rv)
            if not traceable_mode:
                for h in (rulebook_avoid or ()):
                    if h in scores:
                        avoid_penalty[h] += w_avoid * 0.50
                for h, pen in avoid_penalty.items():
                    if h in scores:
                        scores[h] -= min(0.14, pen)
        elif prior_scores and w_prior > 0.0:
            gamma = float(getattr(cfg, "prior_gamma", 0.75))
            c0 = float(getattr(cfg, "prior_gate_c0", 0.25))
            fused: dict[str, float] = {}
            for h in set(scores) | set(prior_scores):
                pv = float(prior_scores.get(h, 0.0))
                lv = float(scores.get(h, 0.0))
                gate = c0 + (1.0 - c0) * (pv ** 0.35 if pv > 0.0 else 0.0)
                fused[h] = w_prior * (pv ** gamma if pv > 0.0 else 0.0) + lv * gate
            scores = defaultdict(float, fused)
            # Keep a gentle avoid-herb guard for verified chronic clichés.
            for h, pen in avoid_penalty.items():
                if h in scores:
                    scores[h] -= min(0.06, 0.5 * pen)
        else:
            for h, b in skill_bonus.items():
                scores[h] += min(0.35, b)
            for h, pen in avoid_penalty.items():
                if h in scores:
                    scores[h] -= min(0.14, pen)

        # Read-only PTM KB verification tie-break (lightweight to avoid monograph noise)
        w_kb = float(getattr(cfg, "w_kb", 0.01))
        if w_kb > 0.0:
            ev = self.kb.evidence(case.text)
            direct_herbs = {h for hs in ev["direct"].values() for h in hs}
            mono_scores = ev.get("mono_scores") or {}
            mono_scale = float(ev.get("mono_scale", 0.0))
            for h in list(scores):
                bonus = 0.0
                if h in direct_herbs:
                    bonus += 0.5
                if mono_scale > 0.0 and h in mono_scores:
                    bonus += 0.5 * min(1.0, mono_scores[h] / mono_scale)
                scores[h] += w_kb * bonus

        ranked = [h for h, s in sorted(scores.items(), key=lambda x: (-x[1], x[0])) if s > 0]
        if not ranked:
            return None
        lengths = sorted(len(set(p.herbs)) for p in valid)
        target_len = min(10, max(6, lengths[len(lengths) // 2]))
        chosen: list[str] = []
        for h in ranked:
            if self.kb.safety.violations(chosen + [h]):
                continue
            chosen.append(h)
            if len(chosen) >= target_len:
                break
        if not chosen:
            return None
        top_cand = next((p for p in valid if p.slot_id == top_slot), valid[0])
        return Prescription(
            slot_id="SYN", herbs=chosen, principle=top_cand.principle or "多路技能合参辨证",
            reasoning="综合多路技能辨证共识、沉淀方证/药症技能权重、对药协同与安全核验排序定方。",
        )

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
        pure_mode = bool(getattr(cfg, "pure_skill", False))
        if pure_mode:
            assert_pure_skill_runtime(self.cfg, self.kb, prior=self.prior, rulebook=self.rulebook)
        use_sg = bool(getattr(cfg, "use_skillgraph", True))
        max_sk = getattr(cfg, "max_skills", 5)
        skill_limit = (
            1 if (eval_mode and n_paths == 1)
            else (max(1, max_sk) if (eval_mode and pure_mode)
                  else (max(max_sk, 5) if eval_mode else min(max_sk, max(1, n_paths - 1))))
        )
        doctrine_cards = graph.retrieve_doctrine(exclude_cid=case.cid) if (is_kd and use_sg) else []
        sem_encoder = None
        if is_kd and use_sg and not pure_mode:
            if eval_mode and self.prior is not None and getattr(self.prior, "fitted", False) and hasattr(self.prior, "encode_texts"):
                sem_encoder = self.prior.encode_texts
            elif getattr(self.kb, "semantic", None) is not None and self.kb.semantic.available:
                sem_encoder = self.kb.semantic.encode_texts_for_graph
        eff_min_score = float(getattr(cfg, "min_skill_score", 0.0))
        if pure_mode and not eval_mode:
            # Allow evolving ev=1/ev>=2 cards to compete during training so credit assignment & revision fire.
            eff_min_score = min(eff_min_score, 0.14)
        syndrome_scored = graph.retrieve_with_scores(
            case.text, self.kb, limit=skill_limit,
            include_links=self.cfg.evolver.differential_links and skill_limit > 1,
            exclude_cid=case.cid,
            min_score=eff_min_score,
            min_evidence=getattr(cfg, "min_skill_evidence", 1) if eval_mode else 1,
            encoder=sem_encoder) if (is_kd and use_sg) else []
        skills = [card for _, card in syndrome_scored]
        herb_rule_cards = graph.retrieve_herb_rules(case.text, self.kb, limit=(2 if pure_mode else 8), exclude_cid=case.cid) if (is_kd and use_sg) else []
        if eval_mode and is_kd and pure_mode:
            drafts, plan_error = [], ""
            all_skill_views = [card.prompt_view() for card in skills[:max(1, max_sk)]]
            slots = [
                {"id": "S0", "kind": "baseline", "temperature": 0.0},
                {
                    "id": "S_classic",
                    "kind": "skill_classic",
                    "temperature": 0.0,
                    "skills": all_skill_views,
                    "principle": "严格按【理—法—方—药】结合已在线演化沉淀的全局古方总纲、方证技能卡与药症微技能独立辨证开方，开具5-8味最精炼核心骨干药（最核心必用5药居前5位），杜绝现代套话杂药",
                },
            ]
        elif eval_mode and is_kd and n_paths == 1 and (skills or doctrine_cards or herb_rule_cards):
            if skills:
                slots = [{"id": skills[0].sid, "kind": "skill", "skill": skills[0].prompt_view(),
                          "principle": skills[0].principle, "temperature": 0.0}]
            else:
                slots = [{"id": "C_core", "kind": "skill_core", "principle": "总纲与药症精要辨证", "temperature": 0.0}]
            drafts, plan_error = [], ""
        elif eval_mode and is_kd and n_paths > 1 and getattr(cfg, "consensus_synthesis", False):
            # Frozen evaluation uses aligned multi-expert pure-skill & read-only external-canon perspectives.
            drafts, plan_error = [], ""
            slots = [{"id": "S0", "kind": "baseline", "temperature": 0.0}]
            all_skill_views = [card.prompt_view() for card in skills[:3]]
            use_legacy_prior = bool(getattr(cfg, "use_corpus_prior", False))
            if not use_legacy_prior:
                slots.append({"id": "S_rule", "kind": "skill_rule", "temperature": 0.0,
                              "principle": "紧扣患者主症、国标GB/T 16751辨证、在线对比演化沉淀的【方证/药症技能卡】与外部权威古今方库汇总的【可溯源临床证据表】，按【症→理→法→方→药】精选5-8味最核心必用骨干药（最核心5药排前5位）"})
                if getattr(self.kb, "external_kb", None) is not None and len(slots) < n_paths:
                    slots.append({"id": "S_ext_formula", "kind": "skill_ext_formula", "temperature": 0.0,
                                  "skills": all_skill_views,
                                  "principle": "严格依据【国标GB/T 16751病证标准】与只读外部权威古今方库（中国药典/方剂学/伤寒论/千金方/TCM-MKG/名医医案）命中的参考方剂、君臣佐使方解及经典对药配伍，结合已演化方证技能卡独立辨证加减，将最核心必用5味君臣药排前5位"})
                elif use_sg and (skills or herb_rule_cards or doctrine_cards) and len(slots) < n_paths:
                    slots.append({"id": "S_skill", "kind": "skill_graph", "temperature": 0.0,
                                  "skills": all_skill_views,
                                  "principle": "严格依据在线流式对比演化沉淀的【理—法—方—药方证技能卡（含鉴别边界与加减法）】、【药症微技能】与【全局总纲】，独立辨证定方，将最核心必用5药排前5位"})
                if len(slots) < n_paths:
                    slots.append({"id": "S_archetype", "kind": "skill_archetype", "temperature": 0.0,
                                  "skills": all_skill_views,
                                  "principle": "严格按【症→理→法→方→药】综合在线演化方证技能卡、药症微技能、只读外部权威参考方与流式经典方骨原型，辨清古方与现代药典文风，锁定最切合代表方骨并随症加减，将最核心必用5药排前5位"})
                if len(slots) < n_paths:
                    slots.append({"id": "S_classic", "kind": "skill_classic", "temperature": 0.0,
                                  "skills": all_skill_views,
                                  "principle": "独立识别历代经典古方原方骨架，结合已演化方证技能与只读TCM-KG开具5-8味最精炼核心骨干药（最核心必用5药居前5位），杜绝现代套话杂药"})
            else:
                slots.append({"id": "S_master", "kind": "skill_master", "temperature": 0.0,
                              "skills": all_skill_views,
                              "principle": "以 corpus_skill_hints 中高置信度古方核心药（尤重 score>=0.45 或 r5_spec 高的专方君臣药）与已沉淀理法方药技能为骨架，按【症→理→法→方→药】辨证留取切合本例病机的 3~5 味核心骨架药并精准增补 1~3 味关键对症正药，仅淘汰明显违背寒热虚实病机的杂药，确保最核心必用 5 药居前 5 位"})
                if len(slots) < n_paths:
                    slots.append({"id": "S_classic", "kind": "skill_classic", "temperature": 0.0,
                                  "skills": all_skill_views,
                                  "principle": "严格按【理—法—方—药】独立识别历代经典古方原方骨架，结合已沉淀方证与药症技能开具5-8味最精炼核心骨干药（最核心必用5药居前5位），杜绝现代套话杂药"})
            if len(slots) < n_paths:
                if skills:
                    slots.append({"id": skills[0].sid, "kind": "skill", "skill": skills[0].prompt_view(),
                                  "principle": skills[0].principle, "temperature": 0.0})
                else:
                    slots.append({"id": "S_kb", "kind": "skill_kb", "temperature": 0.0,
                                  "principle": "紧扣本例专病专证与只读中医知识库药症线索，精准定方5-8味核心骨干药"})
            while len(slots) < n_paths:
                slots.append({"id": f"R{len(slots)}", "kind": "resample", "temperature": cfg.resample_temp})
        else:
            slots = [{"id": "S0", "kind": "baseline", "temperature": 0.0}]
            drafts, plan_error = [], ""
            chosen_skills = skills
            if is_kd and cfg.structured and n_paths > 1:
                planning = prompts.messages(prompts.PLAN, {"case": public, "knowledge": knowledge,
                    "skills": [card.prompt_view() for card in skills],
                    "herb_rules": [card.prompt_view() for card in herb_rule_cards],
                    "max_drafts": cfg.max_drafts})
                trace["plan"] = planning
                response = self.llm.chat_json(planning, sample_key=f"{case.cid}:plan", task="plan")
                plan_error = response.error
                if response.ok and isinstance(response.data.get("skill_ids"), list):
                    keep_ids = {s for s in response.data["skill_ids"] if isinstance(s, str)}
                    if self.cfg.evolver.differential_links:
                        for card in skills:
                            if card.sid in keep_ids:
                                keep_ids.update(e.target for e in card.links if e.kind in {"differential", "parallel"})
                    chosen_skills = [card for card in skills if card.sid in keep_ids]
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
            if is_kd and not cfg.structured and n_paths > 1:
                # Lean 1-round parallel online streaming: S0 + Top-1 SkillGraph card + Knowledge-grounded S_explore
                if chosen_skills and len(slots) < n_paths:
                    c0 = chosen_skills[0]
                    slots.append({"id": c0.sid, "kind": "skill", "skill": c0.prompt_view(),
                                  "principle": c0.principle, "temperature": 0.0})
                elif (doctrine_cards or herb_rule_cards) and len(slots) < n_paths:
                    slots.append({"id": "C_core", "kind": "skill_core", "temperature": 0.0,
                                  "principle": "古方总纲与药症精要（5-7味核心骨架）",
                                  "reasoning": "严格依据全局古方总纲与命中药症技能，聚焦最核心的5-7味古方骨干药。"})
                if len(slots) < n_paths:
                    extra_sk = [c.prompt_view() for c in chosen_skills[1:3]]
                    explore_principle = (
                        (
                            "严格按【理—法—方—药】结合已在线演化沉淀的技能卡独立辨证探索，输出最精准5-8味核心骨干药（前5位居先）"
                            if not getattr(cfg, "inject_kg_context", True) else
                            "严格按【理—法—方—药】结合只读中医知识图谱与已在线演化沉淀的技能卡独立辨证探索，输出最精准5-8味核心骨干药（前5位居先）"
                        )
                        if pure_mode else
                        "结合只读外部权威古今方库、国标GB/T 16751、TCM-KG与已沉淀技能卡独立辨证探索，输出最精准5-8味核心骨干药（前5位居先）"
                    )
                    slots.append({"id": "S_explore", "kind": "skill_explore",
                                  "temperature": (0.5 if pure_mode else 0.0),
                                  **({"skills": extra_sk} if extra_sk else {}),
                                  "principle": explore_principle})
                for card in chosen_skills[1:]:
                    if len(slots) < n_paths:
                        slots.append({"id": card.sid, "kind": "skill", "skill": card.prompt_view(),
                                      "principle": card.principle, "temperature": 0.0})
            else:
                for card in chosen_skills:
                    if len(slots) < n_paths:
                        slots.append({"id": card.sid, "kind": "skill", "skill": card.prompt_view(),
                                      "principle": card.principle, "temperature": 0.0})
                if is_kd and (doctrine_cards or herb_rule_cards) and len(slots) < n_paths:
                    slots.append({"id": "C_core", "kind": "skill_core", "temperature": 0.0,
                                  "principle": "古方总纲与药症精要（5-7味核心骨架）",
                                  "reasoning": "严格依据全局古方总纲与命中药症技能，聚焦最核心的5-7味古方骨干药。"})
                for i, draft in enumerate(drafts[:min(cfg.max_drafts, max(0, n_paths - len(slots)))]):
                    slots.append({"id": f"D{i + 1}", "kind": "draft", "temperature": 0.0, **draft})
            while len(slots) < n_paths:
                slots.append({"id": f"R{len(slots)}", "kind": "resample", "temperature": cfg.resample_temp})
        rules = baseline.retrieve(case, method)
        use_static_vocab = self.cfg.llm.provider != "mock"
        doc_views = [c.prompt_view() for c in doctrine_cards]
        rule_views = [c.prompt_view() for c in herb_rule_cards]
        is_ambig = self._is_ambiguous(case.text)
        ext_ctx = (self.kb.external_context(case.text, prompt_limit=3)
                   if (is_kd and not pure_mode and hasattr(self.kb, "external_context")
                       and getattr(self.kb, "external_kb", None) is not None)
                   else None)
        rb_match = None
        rulebook_rules: list[dict] = []
        rulebook_archetypes: list[dict] = []
        rulebook_pairs: list[str] = []
        if eval_mode and is_kd and not pure_mode and self.rulebook is not None and getattr(self.rulebook, "fitted", False):
            rb_match = self.rulebook.match(case.text, self.kb, max_rules_prompt=10, limit=40, ext_ctx=ext_ctx)
            rulebook_rules = rb_match["readable_rules"]
            rulebook_archetypes = rb_match.get("archetypes", [])
            rulebook_pairs = rb_match["classical_pairs"]
        rulebook_scores: dict[str, float] = {}
        rulebook_traceable: list[dict] = []
        rulebook_avoid: list[str] = []
        if eval_mode and is_kd and not pure_mode and not bool(getattr(cfg, "use_corpus_prior", False)):
            rulebook_scores, rulebook_traceable, rulebook_avoid = synthesize_skill_evidence(
                case.text, self.kb,
                doctrine_cards=doctrine_cards,
                syndrome_scored=syndrome_scored,
                herb_rule_cards=herb_rule_cards,
                ledger=(graph.ledger if use_sg else None),
                ext_ctx=ext_ctx,
                rulebook_match=rb_match,
                limit=35,
            )
        prior_scores: dict[str, float] = {}
        prior_hints: list[dict] = []
        prior_cats: list[str] = []
        if eval_mode and is_kd and self.prior is not None and getattr(self.prior, "fitted", False):
            if hasattr(self.prior, "predict_detail"):
                detail = self.prior.predict_detail(
                    case.text, self.kb, exclude_cid=case.cid, exclude_key=case.text_key, limit=60)
                prior_scores = detail["scores"]
                prior_cats = detail.get("categories", [])
                prior_hints = [
                    {
                        "herb": h,
                        "score": round(s, 3),
                        "p5_prob": detail["p5_probs"].get(h, round(s, 3)),
                        "r5_spec": detail["r5_specs"].get(h, round(s, 3)),
                        "categories": sorted(self.kb.categories.get(h, ()))[:2],
                    }
                    for h, s in list(prior_scores.items())[:12]
                ]
            else:
                prior_scores = self.prior.predict_herbs(
                    case.text, self.kb, exclude_cid=case.cid, exclude_key=case.text_key, limit=60)
                prior_hints = [
                    {"herb": h, "score": round(s, 3), "categories": sorted(self.kb.categories.get(h, ()))[:2]}
                    for h, s in list(prior_scores.items())[:12]
                ]

        def prescribe(slot):
            # S0 in KD-CSE is always the exact zero-memory, zero-KB, zero-prior comparator.
            pure_s0 = slot["id"] == "S0" and method in {"kd_cse", "s0", "resample", "naive_contrastive"}
            prompt_template = prompts.PRESCRIBE_PURE if pure_mode else None
            # Route A+ lean traceable clinical audit slots (~5.8k chars, zero prompt bloat!)
            if (not pure_s0 and not pure_mode and eval_mode and is_kd and rulebook_traceable
                    and slot["id"] in {"S_rule", "S_archetype"}):
                prompt_template = (prompts.TRACE_AUDITOR if slot["id"] == "S_rule" else prompts.TRACE_SPECIALIST)
                style = self.kb.clinical_style(case.text) if hasattr(self.kb, "clinical_style") else "历代古方"
                payload = {
                    "case": public,
                    "slot": {"id": slot["id"], "kind": slot["kind"]},
                    "style": style,
                    "max_herbs": cfg.max_herbs,
                    "traceable_skill_evidence": rulebook_traceable,
                }
                if not use_static_vocab:
                    payload["vocabulary"] = self.kb.lexicon.labels
                if is_ambig:
                    payload["multi_syndrome"] = True
                if ext_ctx is not None:
                    if ext_ctx.get("gb_diagnosis"):
                        payload["gb_diagnosis"] = [
                            {"kind": g["kind"], "name": g["name"]}
                            for g in ext_ctx["gb_diagnosis"][:3]
                        ]
                    if ext_ctx.get("readable_formulas"):
                        payload["external_formulas"] = ext_ctx["readable_formulas"][:2]
                    if ext_ctx.get("external_pairs"):
                        payload["external_pairs"] = ext_ctx["external_pairs"][:3]
                if slot["id"] == "S_rule" and rulebook_rules:
                    payload["symptom_herb_skills"] = rulebook_rules[:5]
                if slot["id"] == "S_archetype" and rulebook_archetypes:
                    payload["formula_archetypes"] = rulebook_archetypes[:3]
                if skills:
                    payload["evolved_skills"] = [
                        {
                            "syndrome": card.syndrome,
                            "principle": card.principle,
                            "formula": card.formula,
                            "core_herbs": card.core_herbs[:6],
                            "modifications": card.modifications[:2],
                            "avoid_herbs": card.avoid_herbs[:4],
                            "pitfalls": card.pitfalls[:2],
                        }
                        for card in skills[:(4 if slot["id"] == "S_archetype" else 3)]
                    ]
                if herb_rule_cards:
                    payload["herb_rules"] = [
                        {
                            "trigger": "+".join(c.trigger),
                            "principle": c.principle,
                            "core_herbs": c.core_herbs[:5],
                            "avoid_herbs": c.avoid_herbs[:3],
                        }
                        for c in herb_rule_cards[:5]
                    ]
                if doc_views and slot["id"] == "S_archetype":
                    payload["doctrine"] = doc_views[:1]
                if rulebook_avoid:
                    payload["avoid_herbs"] = rulebook_avoid[:6]
                if knowledge.get("cautions"):
                    payload["cautions"] = knowledge["cautions"]
            else:
                payload = {"case": public, "slot": slot, "max_herbs": cfg.max_herbs}
                if not use_static_vocab:
                    payload["vocabulary"] = self.kb.lexicon.labels
                if not pure_s0:
                    if eval_mode and is_kd and is_ambig and slot["id"] in {"S_master", "S_rule", "S_ext_formula", "S_archetype", "S_skill", "S_syndrome"}:
                        payload["multi_syndrome"] = True
                    if knowledge:
                        payload["knowledge"] = knowledge
                    if doc_views:
                        payload["doctrine"] = doc_views
                    if rule_views:
                        payload["herb_rules"] = rule_views
                    if ext_ctx is not None:
                        slot_ext = ext_ctx_hyde if (slot["id"] == "S_ext_formula" and ext_ctx_hyde is not None) else ext_ctx
                        if slot["id"] in {"S_ext_formula", "S_explore"}:
                            if slot_ext.get("readable_formulas"):
                                payload["external_formulas"] = slot_ext["readable_formulas"][:3]
                            if slot_ext.get("external_pairs"):
                                payload["external_pairs"] = slot_ext["external_pairs"][:4]
                            if hyde_hint and slot["id"] == "S_ext_formula":
                                payload["initial_li_fa_fang_hypothesis"] = hyde_hint
                        elif slot["id"] == "S_archetype" or (not eval_mode and slot["id"] != "S0"):
                            if slot_ext.get("readable_formulas"):
                                payload["external_formulas"] = slot_ext["readable_formulas"][:2]
                            if slot_ext.get("external_pairs"):
                                payload["external_pairs"] = slot_ext["external_pairs"][:3]
                        elif slot["id"] == "S_rule" and slot_ext.get("external_pairs"):
                            payload["external_pairs"] = slot_ext["external_pairs"][:3]
                    if slot["id"] in {"S_rule", "S_archetype", "S_syndrome"}:
                        if rulebook_rules:
                            payload["symptom_herb_skills"] = rulebook_rules[:10] if slot["id"] == "S_rule" else rulebook_rules[:6]
                        if rulebook_archetypes and slot["id"] == "S_archetype":
                            payload["formula_archetypes"] = rulebook_archetypes[:4]
                        if rulebook_pairs:
                            payload["classical_pairs"] = rulebook_pairs
                        if rulebook_avoid:
                            payload["avoid_herbs"] = rulebook_avoid
                    if prior_hints and slot["id"] != "S_classic":
                        payload["corpus_skill_hints"] = prior_hints
                        if prior_cats:
                            payload["corpus_efficacy_categories"] = prior_cats
                    if neighbors:
                        payload["cases"] = neighbors
                    if rules:
                        payload["rules"] = rules
            request = prompts.prescribe_messages(
                payload, self._vocab_text if use_static_vocab else None, prompt_template=prompt_template,
            )
            response = self.llm.chat_json(request, temperature=slot["temperature"],
                                         sample_key=f"{case.cid}:prescribe:{slot['id']}", task="prescribe")
            candidate = Prescription(slot["id"], skill_id=slot.get("skill", {}).get("sid"),
                                     skill_version=slot.get("skill", {}).get("version"))
            alts: list[Prescription] = []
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
                for field in ("syndrome", "formula"):
                    value = response.data.get(field, "")
                    if isinstance(value, str):
                        setattr(candidate, field, value[:120])
                raw_alts = response.data.get("alt_syndromes") if payload.get("multi_syndrome") else None
                if candidate.ok and isinstance(raw_alts, list):
                    for idx, item in enumerate(raw_alts[:2], 1):
                        if not isinstance(item, dict) or not isinstance(item.get("herbs"), list):
                            continue
                        if any(not isinstance(h, str) for h in item["herbs"]):
                            continue
                        alt_herbs, alt_unk = self.kb.lexicon.normalize_list(item["herbs"])
                        if (not alt_herbs or len(alt_herbs) > cfg.max_herbs or len(alt_unk) >= len(alt_herbs)
                                or self.kb.safety.violations(alt_herbs)):
                            continue
                        if set(alt_herbs) == set(candidate.herbs):
                            continue
                        alt_syn = str(item.get("syndrome", ""))[:120]
                        alt_pri = str(item.get("principle", ""))[:200]
                        alt_for = str(item.get("formula", ""))[:120]
                        alts.append(Prescription(
                            slot_id=f"{slot['id']}_alt{idx}",
                            herbs=alt_herbs,
                            principle=f"[{alt_syn}] {alt_pri}".strip() if alt_syn else alt_pri,
                            reasoning=f"模糊病案备选证候：{alt_syn}；方骨：{alt_for}".strip(),
                            syndrome=alt_syn,
                            formula=alt_for,
                        ))
            return candidate, request, alts

        ext_ctx_hyde = None
        hyde_hint = ""
        use_hyde = bool(
            eval_mode and is_kd and getattr(cfg, "use_hyde", False)
            and ext_ctx is not None
            and any(s["id"] == "S0" for s in slots)
            and any(s["id"] == "S_ext_formula" for s in slots)
        )
        if use_hyde:
            s0_slot = next(s for s in slots if s["id"] == "S0")
            rest_slots = [s for s in slots if s["id"] != "S0"]
            s0_out = prescribe(s0_slot)
            s0_cand = s0_out[0]
            if s0_cand.ok:
                parts = [p.strip() for p in (s0_cand.syndrome, s0_cand.principle, s0_cand.formula) if p and p.strip()]
                if parts:
                    hyde_hint = "；".join(parts)[:180]
                    ext_ctx_hyde = self.kb.external_context(case.text, prompt_limit=3, query_expansion=" ".join(parts))
            rest_outputs = self.llm.map(prescribe, rest_slots, desc="exploration")
            out_by_id = {s0_slot["id"]: s0_out}
            for s, o in zip(rest_slots, rest_outputs):
                out_by_id[s["id"]] = o
            outputs = [out_by_id[s["id"]] for s in slots]
        else:
            outputs = self.llm.map(prescribe, slots, desc="exploration")
        candidates = [candidate for candidate, _, _ in outputs]
        seen_primary = {tuple(sorted(c.herbs)) for c in candidates if c.ok}
        for _, _, alts in outputs:
            for alt in alts:
                ident = tuple(sorted(alt.herbs))
                if ident not in seen_primary:
                    seen_primary.add(ident)
                    candidates.append(alt)
        trace.update({candidate.slot_id: request for candidate, request, _ in outputs})
        if pure_mode and eval_mode and is_kd:
            order = ["S_classic", "S0"]
        elif pure_mode and not eval_mode and is_kd and not cfg.structured:
            order = consensus_order(candidates)
        elif method in {"resample", "naive_contrastive"} or (is_kd and getattr(cfg, "consensus_synthesis", False)):
            order = consensus_order(candidates)
        elif len(candidates) == 1:
            order = [candidates[0].slot_id]
        else:
            cand_views = []
            for p in candidates:
                row = p.to_dict()
                if p.skill_id and p.skill_id in graph.cards:
                    st = graph.cards[p.skill_id].stats.get(str(p.skill_version), {})
                    row["skill_stats"] = {"uses": st.get("uses", 0),
                                          "mean_delta_s0": round(st.get("mean_delta_s0", 0.0), 4),
                                          "mean_delta_top5": round(st.get("mean_delta_top5", 0.0), 4)}
                cand_views.append(row)
            selection = prompts.messages(prompts.SELECT, {"case": public,
                "candidates": cand_views, "k_output": cfg.k_output})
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
        if method == "kd_cse" and len(selected) > 1 and "S0" in selected:
            top = by_id[selected[0]]
            if top.skill_id and top.skill_id in graph.cards:
                st = graph.cards[top.skill_id].stats.get(str(top.skill_version), {})
                if st.get("uses", 0) >= 1 and st.get("mean_delta_s0", 0.0) < -0.02:
                    selected.remove("S0")
                    selected.insert(0, "S0")
        if is_kd and eval_mode and not pure_mode and getattr(cfg, "use_panel", False) and len(candidates) >= 2:
            panel_cand, panel_req = self._run_panel_consult(
                case, candidates, knowledge, rulebook_scores, rulebook_avoid, use_static_vocab,
                rulebook_traceable=rulebook_traceable, ext_ctx=ext_ctx, skills=skills,
            )
            trace["S_panel"] = panel_req
            if panel_cand.ok and panel_cand.herbs:
                candidates.append(panel_cand)
                by_id["S_panel"] = panel_cand
        if is_kd and not (pure_mode and eval_mode) and getattr(cfg, "consensus_synthesis", False):
            traceable_flag = bool(eval_mode and rulebook_traceable)
            if pure_mode and traceable_flag:
                raise ValueError("pure_skill forbids traceable_mode")
            syn = self._synthesize_consensus(
                case, candidates, selected[0] if selected else None,
                graph, doctrine_cards, syndrome_scored, herb_rule_cards,
                eval_mode=eval_mode, prior_scores=prior_scores,
                rulebook_scores=rulebook_scores, rulebook_avoid=rulebook_avoid,
                traceable_mode=traceable_flag,
                ext_top_lex_sim=float((ext_ctx or {}).get("formula_top_lex_sim", 0.0)),
            )
            if syn is not None:
                candidates.append(syn)
                selected = ["SYN"] + [s for s in selected if s != "SYN"]
                selected = selected[:cfg.k_output]
        if pure_mode and eval_mode and is_kd:
            if "S_classic" in by_id and by_id["S_classic"].ok and by_id["S_classic"].herbs:
                selected = ["S_classic"] + [s for s in selected if s != "S_classic"]
                selected = selected[:cfg.k_output]
        if not selected:
            selected = ["S0"]
        return {"case": public, "plan": {"method": method, "slots": slots, "error": plan_error,
                 "neighbor_ids": [r["cid"] for r in neighbors],
                 "doctrine_ids": [c.sid for c in doctrine_cards],
                 "herb_rule_ids": [c.sid for c in herb_rule_cards]},
                "candidates": [p.to_dict() for p in candidates], "selected": selected, "prompts": trace}

    def _run_panel_consult(self, case, candidates: list[Prescription], knowledge: dict,
                           rulebook_scores: dict[str, float], rulebook_avoid: list[str],
                           use_static_vocab: bool, *,
                           rulebook_traceable: list[dict] | None = None,
                           ext_ctx: dict | None = None,
                           skills: list | None = None) -> tuple[Prescription, list[dict]]:
        """Stage-2 Master Physician Clinical Panel Judge (contrastive verification, strictly label-blind)."""
        cfg = self.cfg.explorer
        by_id = {p.slot_id: p for p in candidates if p.ok and p.herbs}
        slot_summaries = []
        herb_votes: dict[str, list[str]] = defaultdict(list)
        for sid in ("S_rule", "S_archetype", "S_ext_formula", "S_syndrome", "S_classic", "S0"):
            p = by_id.get(sid)
            if not p:
                continue
            slot_summaries.append({
                "expert": sid,
                "syndrome": p.syndrome,
                "formula": p.formula,
                "herbs": p.herbs[:9],
            })
            for rk, h in enumerate(p.herbs[:9], 1):
                herb_votes[h].append(f"{sid}#{rk}")
        # Build lookup from traceable_evidence by canonical herb prefix
        trace_by_herb: dict[str, dict] = {}
        for row in (rulebook_traceable or ()):
            h_raw = str(row.get("herb", "")).split("(", 1)[0].strip()
            if h_raw:
                trace_by_herb[h_raw] = row
        # Rank pool by multi-expert consensus + top traceable skill herbs (up to 18 herbs)
        pool_herbs = list(dict.fromkeys(
            list(rulebook_scores.keys())[:12] + list(herb_votes.keys())
        ))[:18]
        tag_fn = getattr(self.kb, "herb_property_tag", lambda h: h)
        kg_direct_set = set(knowledge.get("kg_supported_herbs", ()))
        annotated_pool = []
        for h in pool_herbs:
            trow = trace_by_herb.get(h, {})
            item = {
                "herb": tag_fn(h),
                "votes": herb_votes.get(h, []),
                "skill_score": round(float(rulebook_scores.get(h, 0.0)), 2),
                "kg_direct": h in kg_direct_set,
            }
            if trow.get("role_hint"):
                item["role_hint"] = trow["role_hint"]
            if trow.get("clinical_basis"):
                item["clinical_basis"] = trow["clinical_basis"]
            annotated_pool.append(item)
        style = self.kb.clinical_style(case.text) if hasattr(self.kb, "clinical_style") else "历代古方"
        evolved_pitfalls = []
        for card in (skills or ())[:2]:
            for pf in getattr(card, "pitfalls", ())[:2]:
                evolved_pitfalls.append(f"[{card.syndrome}] {pf[:90]}")
        payload = {
            "case": case.public(),
            "style": style,
            "kg_syndromes": knowledge.get("kg_syndromes", [])[:2],
            "cautions": knowledge.get("cautions", []),
            "experts": slot_summaries,
            "candidate_pool": annotated_pool,
            "avoid_herbs": list(rulebook_avoid)[:6],
        }
        if ext_ctx and ext_ctx.get("gb_diagnosis"):
            payload["gb_diagnosis"] = [
                {"kind": g["kind"], "name": g["name"]} for g in ext_ctx["gb_diagnosis"][:3]
            ]
        if evolved_pitfalls:
            payload["evolved_pitfalls"] = evolved_pitfalls[:4]
        if not use_static_vocab:
            payload["vocabulary"] = self.kb.lexicon.labels
        request = prompts.panel_messages(payload, self._vocab_text if use_static_vocab else None)
        response = self.llm.chat_json(request, temperature=0.0,
                                      sample_key=f"{case.cid}:panel", task="panel")
        cand = Prescription("S_panel")
        raw = response.data.get("herbs") if response.ok and isinstance(response.data, dict) else None
        if not response.ok:
            cand.ok, cand.error = False, response.error or "invalid_json"
        elif not isinstance(raw, list) or any(not isinstance(h, str) for h in raw):
            cand.ok, cand.error = False, "invalid_herb_schema"
        else:
            cand.herbs, unknown = self.kb.lexicon.normalize_list(raw)
            cand.oov = unknown
            too_many_oov = bool(unknown) and (getattr(cfg, "strict_vocab", False) or len(unknown) >= len(cand.herbs))
            if too_many_oov or not cand.herbs or len(cand.herbs) > cfg.max_herbs:
                cand.ok = False
                cand.error = "unknown_herbs" if too_many_oov else "empty_prescription" if not cand.herbs else "too_many_herbs"
            else:
                for field in ("syndrome", "principle", "formula", "reasoning"):
                    val = response.data.get(field, "")
                    if isinstance(val, str):
                        setattr(cand, field, val[:400])
        return cand, request
