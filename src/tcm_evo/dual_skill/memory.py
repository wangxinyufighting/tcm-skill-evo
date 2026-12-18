from __future__ import annotations

import collections
import copy
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from .io_utils import read_json, save_json
from .concepts import extract_clinical_concepts
from .schema import DeliberativeOutput, PlaybookBullet, SkillAuditTrace, SyndromeSkill

ROLE_MAP = {"君": 0, "臣": 1, "佐": 2, "使": 3}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


def _beta_lcb(alpha: float, beta: float, z: float = 1.28) -> float:
    n = alpha + beta
    if n <= 0:
        return 0.0
    mean = alpha / n
    var = (alpha * beta) / (n * n * (n + 1.0))
    return mean - z * math.sqrt(max(0.0, var))


class DualSkillMemory:
    """Co-evolving System-2 Cognitive Skills + System-1 Executable Clinical Skills.

    All updates are strictly causal and train-only (`case.split == "train"`).
    Every executable skill is anchored to a human-readable TCM clinical concept,
    habit substitution, self-calibration slot, or classical herb-pair synergy.
    """

    def __init__(
        self,
        vocab: list[str],
        *,
        min_concept_cases: int = 3,
        max_pos_per_skill: int = 10,
        max_neg_per_skill: int = 8,
        min_skill_weight: float = 0.08,
        max_sub_targets: int = 6,
        lr: float = 0.24,
        l2: float = 0.008,
        recall_alpha: float = 0.25,
        replay_epochs: int = 6,
        include_llm_concepts: bool = True,
        include_conjunctions: bool = True,
        include_substitutions: bool = True,
        include_pairs: bool = True,
        include_self_cal: bool = True,
        episodic_weight: float = 0.35,
        episodic_k: int = 20,
        tail_preserve: float = 0.0,
        seed: int = 42,
    ):
        self.vocab = sorted(set(vocab))
        self.h2i = {h: i for i, h in enumerate(self.vocab)}
        self.H = len(self.vocab)

        # Hyperparameters (all domain-agnostic)
        self.min_concept_cases = int(min_concept_cases)
        self.max_pos_per_skill = int(max_pos_per_skill)
        self.max_neg_per_skill = int(max_neg_per_skill)
        self.min_skill_weight = float(min_skill_weight)
        self.max_sub_targets = int(max_sub_targets)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.recall_alpha = float(recall_alpha)
        self.replay_epochs = int(replay_epochs)
        self.include_llm_concepts = bool(include_llm_concepts)
        self.include_conjunctions = bool(include_conjunctions)
        self.include_substitutions = bool(include_substitutions)
        self.include_pairs = bool(include_pairs)
        self.include_self_cal = bool(include_self_cal)
        self.episodic_weight = float(episodic_weight)
        self.episodic_k = int(episodic_k)
        self.tail_preserve = float(tail_preserve)
        self.seed = int(seed)

        # System-2 Cognitive Skill Library
        self.playbook: dict[str, PlaybookBullet] = {}
        self.syndrome_skills: dict[str, SyndromeSkill] = {}
        self.discovered_cues: dict[str, str] = {}
        self.next_bid: int = 1
        self.next_sid: int = 1

        # System-1 Executable Clinical Skill Memory
        self.n_cases: int = 0
        self.bias: np.ndarray = np.full(self.H, -3.8, dtype=np.float64)
        # Self-calibration: register (2) x rank_tier (5: 1-3, 4-5, 6-8, 9-12, alt)
        self.w_tier: np.ndarray = np.array(
            [[1.4, 1.0, 0.6, 0.3, 0.4], [1.4, 1.0, 0.6, 0.3, 0.4]],
            dtype=np.float64,
        )
        # Role calibration: 君, 臣, 佐, 使
        self.w_role: np.ndarray = np.array([0.25, 0.15, 0.05, 0.0], dtype=np.float64)
        # Per-herb register-conditioned self-calibration residual: (2, H, 3) -> [ancient/modern] x [top5, rank6+, alt]
        self.w_self_herb: np.ndarray = np.zeros((2, self.H, 3), dtype=np.float64)
        # Sparse compositional concept skills: concept -> np.ndarray(H)
        self.w_concept: dict[str, np.ndarray] = {}
        self.concept_counts: dict[str, int] = {}
        # Register-conditioned error-gated habit substitution skills: "reg::from_herb" -> np.ndarray(H)
        self.w_sub: dict[str, np.ndarray] = {}
        self.sub_counts: dict[str, int] = {}
        self.sub_hits: dict[str, int] = {}
        # Classical herb-pair synergy
        self.w_pair: float = 0.0
        self.gold_counts: dict[str, int] = {}
        self.pair_counts: dict[str, int] = {}
        # Agent mistake ledger (for slow LLM Reflector error audit)
        self.fp_counts: dict[str, int] = {}
        self.fn_counts: dict[str, int] = {}
        self.fp_fn_pairs: dict[str, dict[str, int]] = {}  # "reg::fp" -> {fn: count}

        # Causal revealed training episode buffer (train cases ONLY!)
        self.episodes: list[dict] = []
        self._revealed_cids: set[str] = set()
        self._pair_aff_cache: dict[str, dict[str, float]] = {}
        self._pair_aff_dirty: bool = True
        self._ep_inv_idx: dict[str, list[tuple[int, float]]] = {}
        self._ep_feat_df: dict[str, int] = {}
        self._ep_y: np.ndarray | None = None
        self._ep_cids: list[str] = []
        self._ep_index_dirty: bool = True
        self._concept_rationales: dict[str, str] = {}

    @staticmethod
    def _reg_idx(register: str) -> int:
        return 1 if register == "现代药典" else 0

    def _rebuild_pair_affinity(self) -> None:
        """Excess-PMI distinctive-anchor herb-pair affinity (excludes ubiquitous >35% hubs)."""
        aff: dict[str, dict[str, float]] = collections.defaultdict(dict)
        n = max(1, self.n_cases)
        min_co = 3 if n < 150 else 4
        if self.include_pairs and n >= 10:
            for key, cnt in self.pair_counts.items():
                if cnt < min_co:
                    continue
                a, b = key.split("|", 1)
                ca = self.gold_counts.get(a, 0)
                cb = self.gold_counts.get(b, 0)
                if ca < min_co or cb < min_co:
                    continue
                pa, pb = ca / n, cb / n
                lift = (cnt / n) / max(1e-6, pa * pb)
                if lift >= 1.4:
                    lscale = min(2.0, math.log(lift))
                    if pa < 0.35:
                        ex = max(0.0, (cnt / ca) - pb)
                        if ex >= 0.08:
                            aff[a][b] = ex * lscale
                    if pb < 0.35:
                        ex = max(0.0, (cnt / cb) - pa)
                        if ex >= 0.08:
                            aff[b][a] = ex * lscale
        self._pair_aff_cache = dict(aff)
        self._pair_aff_dirty = False

    def _pair_vector(self, anchors: list[str]) -> np.ndarray:
        if self._pair_aff_dirty:
            self._rebuild_pair_affinity()
        syn = np.zeros(self.H, dtype=np.float64)
        if not anchors or not self._pair_aff_cache:
            return syn
        top_a = anchors[:6]
        active = 0
        for a in top_a:
            nb_map = self._pair_aff_cache.get(a)
            if not nb_map:
                continue
            active += 1
            for nb, sc in nb_map.items():
                ni = self.h2i.get(nb)
                if ni is not None:
                    syn[ni] += sc
        if active > 0:
            syn /= math.sqrt(active)
        return syn

    def _sub_is_chronic(self, skey: str) -> bool:
        """Error-gate habit substitutions to truly low-precision (<30%) chronic habits."""
        cnt = self.sub_counts.get(skey, 0)
        if cnt < max(5, self.min_concept_cases):
            return False
        return (self.sub_hits.get(skey, 0) / cnt) < 0.30

    def _rebuild_episodic_index(self) -> None:
        """Build pure clinical-concept + System-2 candidate episodic precedent index (zero raw char n-grams)."""
        n = len(self.episodes)
        if n < 10 or self.episodic_weight <= 0.0:
            self._ep_inv_idx = {}
            self._ep_feat_df = {}
            self._ep_y = None
            self._ep_cids = []
            self._ep_index_dirty = False
            return
        ep_y = np.zeros((n, self.H), dtype=np.float64)
        feat_df: dict[str, int] = {}
        ep_feats: list[set[str]] = []
        cids: list[str] = []
        for i, ep in enumerate(self.episodes):
            cids.append(ep["cid"])
            fs = set(ep["concepts"])
            d = ep.get("delib_obj")
            if d is not None and d.ok:
                for h in d.herbs[:8]:
                    fs.add(f"拟药:{h}")
            ep_feats.append(fs)
            for f in fs:
                feat_df[f] = feat_df.get(f, 0) + 1
            for gi in ep["gold_idx"]:
                ep_y[i, gi] = 1.0
        inv: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        for i, fs in enumerate(ep_feats):
            wmap: dict[str, float] = {}
            nrm = 0.0
            for f in fs:
                df = feat_df.get(f, 0)
                if df < 2:
                    continue
                w = math.log((n + 2.0) / (df + 1.0)) + 0.5
                wmap[f] = w
                nrm += w * w
            if nrm > 0.0:
                inv_nrm = 1.0 / math.sqrt(nrm)
                for f, w in wmap.items():
                    inv[f].append((i, w * inv_nrm))
        self._ep_inv_idx = dict(inv)
        self._ep_feat_df = feat_df
        self._ep_y = ep_y
        self._ep_cids = cids
        self._ep_index_dirty = False

    def _episodic_probs(
        self,
        concepts: list[str],
        delib: DeliberativeOutput | None,
        *,
        exclude_cid: str = "",
    ) -> tuple[np.ndarray, list[tuple[str, float]]]:
        """Hippocampal episodic case-analogy probability over clinical concepts + System-2 draft herbs."""
        if self.episodic_weight <= 0.0 or len(self.episodes) < 15:
            return np.zeros(self.H, dtype=np.float64), []
        if self._ep_index_dirty:
            self._rebuild_episodic_index()
        if self._ep_y is None or not self._ep_inv_idx:
            return np.zeros(self.H, dtype=np.float64), []
        n = len(self._ep_cids)
        qfs = set(concepts)
        if delib is not None and delib.ok:
            for h in delib.herbs[:8]:
                qfs.add(f"拟药:{h}")
        wmap: dict[str, float] = {}
        nrm = 0.0
        for f in qfs:
            df = self._ep_feat_df.get(f, 0)
            if df < 2:
                continue
            w = math.log((n + 2.0) / (df + 1.0)) + 0.5
            wmap[f] = w
            nrm += w * w
        if nrm <= 0.0:
            return np.zeros(self.H, dtype=np.float64), []
        inv_nrm = 1.0 / math.sqrt(nrm)
        sims: dict[int, float] = collections.defaultdict(float)
        for f, qw in wmap.items():
            qwn = qw * inv_nrm
            for ei, ew in self._ep_inv_idx.get(f, ()):
                if exclude_cid and self._ep_cids[ei] == exclude_cid:
                    continue
                sims[ei] += qwn * ew
        if not sims:
            return np.zeros(self.H, dtype=np.float64), []
        top_e = sorted(sims.items(), key=lambda x: (-x[1], self._ep_cids[x[0]]))[: self.episodic_k]
        ws = np.array([max(0.0, s) ** 2 for _, s in top_e], dtype=np.float64)
        sw = float(ws.sum())
        if sw <= 1e-8:
            return np.zeros(self.H, dtype=np.float64), []
        idx_arr = [ei for ei, _ in top_e]
        ep_p = (ws @ self._ep_y[idx_arr]) / (sw + 0.5)
        top_precs = [(self._ep_cids[ei], round(float(s), 3)) for ei, s in top_e[:3]]
        return ep_p, top_precs

    def _proposal_slots(self, delib: DeliberativeOutput | None, style: str) -> tuple[int, list[tuple[int, int, int, int, str]]]:
        """Return (reg_idx, [(herb_idx, tier_5, self_bucket_3, role_idx, herb_name)])."""
        reg_name = delib.register if (delib is not None and delib.ok and delib.register in {"历代古方", "现代药典"}) else style
        reg_i = self._reg_idx(reg_name)
        slots: list[tuple[int, int, int, int, str]] = []
        if delib is None or not delib.ok:
            return reg_i, slots
        seen: set[int] = set()
        for idx, item in enumerate(delib.primary_herbs):
            h = item.get("herb", "") if isinstance(item, dict) else str(item)
            role_s = item.get("role", "") if isinstance(item, dict) else ""
            hi = self.h2i.get(h)
            if hi is None or hi in seen:
                continue
            seen.add(hi)
            tier5 = 0 if idx < 3 else (1 if idx < 5 else (2 if idx < 8 else 3))
            sb3 = 0 if idx < 5 else 1
            ri = ROLE_MAP.get(role_s, -1)
            slots.append((hi, tier5, sb3, ri, h))
        for h in delib.alt_herbs:
            hi = self.h2i.get(h)
            if hi is None or hi in seen:
                continue
            seen.add(hi)
            slots.append((hi, 4, 2, -1, h))
        return reg_i, slots

    def retrieve_cognitive_skills(self, case_text: str, kb, *, max_playbook: int = 8, max_syndrome: int = 2) -> tuple[list[PlaybookBullet], list[SyndromeSkill]]:
        """Retrieve active System-2 cognitive skills (ACE playbook + Bayesian-gated syndrome cards)."""
        active_pb = [b for b in self.playbook.values() if b.status == "active"]
        active_pb.sort(key=lambda b: (-_beta_lcb(b.alpha, b.beta), b.bid))
        pb_out = active_pb[:max_playbook]

        # Retrieve only Bayesian-verified active syndrome skills matching observable triggers / pathogenesis
        cues = set(kb.match_kg_ontology(case_text) if hasattr(kb, "match_kg_ontology") else kb.match_symptoms(case_text))
        scored_syn: list[tuple[float, SyndromeSkill]] = []
        for card in self.syndrome_skills.values():
            if card.status != "active" or not card.triggers:
                continue
            trig_hits = sum(1 for t in card.triggers if t in case_text or t in cues)
            path_hits = sum(1 for p in card.pathogenesis if p and p in case_text)
            if trig_hits < 1 or (trig_hits + path_hits) < min(2, len(card.triggers)):
                continue
            ratio = (trig_hits + 0.5 * path_hits) / max(1, len(card.triggers))
            lcb = _beta_lcb(card.alpha, card.beta, z=1.0)
            scored_syn.append((ratio + 0.5 * lcb, card))
        scored_syn.sort(key=lambda x: (-x[0], x[1].sid))
        syn_out = [c for _, c in scored_syn[:max_syndrome]]
        return pb_out, syn_out

    def _compute_logits(
        self,
        concepts: list[str],
        delib: DeliberativeOutput | None,
        style: str,
        *,
        use_sparse_only: bool = True,
    ) -> tuple[np.ndarray, list[str], float, int, list[tuple[int, int, int, int, str]], list[str]]:
        logits = self.bias.copy()
        reg_i, prop_slots = self._proposal_slots(delib, style)
        reg_label = "现代药典" if reg_i == 1 else "历代古方"

        # 1. Compositional clinical concept skills
        act_c = [
            c for c in concepts
            if c in self.w_concept and (not use_sparse_only or self.concept_counts.get(c, 0) >= self.min_concept_cases)
        ]
        scale = 1.0 / math.sqrt(max(1, len(act_c)))
        for c in act_c:
            logits += scale * self.w_concept[c]

        # 2. Register-Conditioned Metacognitive Self-Calibration + Error-Gated Habit Substitutions
        act_subs: list[str] = []
        if self.include_self_cal and prop_slots:
            for hi, tier5, sb3, ri, hname in prop_slots:
                logits[hi] += self.w_tier[reg_i, tier5] + self.w_self_herb[reg_i, hi, sb3]
                if ri >= 0:
                    logits[hi] += self.w_role[ri]
                if self.tail_preserve > 0.0 and sb3 == 0:
                    # Mild tail-protection bonus for LLM primary core proposals on rare herbs
                    freq = self.gold_counts.get(hname, 0) / max(1, self.n_cases)
                    if self.n_cases >= 20 and freq < 0.08:
                        logits[hi] += self.tail_preserve
                if self.include_substitutions and sb3 == 0:
                    skey = f"{reg_label}::{hname}"
                    if skey in self.w_sub and self._sub_is_chronic(skey):
                        act_subs.append(skey)
            if act_subs:
                sub_sc = 0.25 / math.sqrt(len(act_subs))
                for skey in act_subs:
                    logits += sub_sc * self.w_sub[skey]

        # 3. Classical herb-pair synergy
        if self.include_pairs and abs(self.w_pair) > 1e-6 and prop_slots:
            anchors = [hname for _, _, sb3, _, hname in prop_slots if sb3 <= 1][:6]
            logits += self.w_pair * self._pair_vector(anchors)

        return logits, act_c, scale, reg_i, prop_slots, act_subs

    def predict_with_trace(
        self,
        case_text: str,
        delib: DeliberativeOutput | None,
        kb,
        *,
        top_k: int = 10,
        playbook_ids: list[str] | None = None,
        syndrome_skill_ids: list[str] | None = None,
        exclude_cid: str = "",
    ) -> tuple[list[str], SkillAuditTrace]:
        """Execute System-1 skills on top of System-2 perception with full traceability & 100% safety."""
        style = kb.clinical_style(case_text) if hasattr(kb, "clinical_style") else "历代古方"
        concepts = extract_clinical_concepts(
            case_text,
            delib,
            kb,
            self.discovered_cues,
            include_llm_concepts=self.include_llm_concepts,
            include_conjunctions=self.include_conjunctions,
        )

        # Cold-start (< 10 revealed cases): trust System-2 deliberative order cleanly!
        if self.n_cases < 10:
            raw_herbs = delib.all_candidates if (delib is not None and delib.ok) else []
            chosen: list[str] = []
            blocked: list[str] = []
            for h in raw_herbs:
                if kb.safety.violations(chosen + [h]):
                    blocked.append(h)
                    continue
                chosen.append(h)
                if len(chosen) >= top_k:
                    break
            trace = SkillAuditTrace(
                concepts=concepts[:20],
                playbook_ids=list(playbook_ids or []),
                syndrome_skill_ids=list(syndrome_skill_ids or []),
                top_herb_explanations=[{"herb": h, "source": "system2_cold_start"} for h in chosen[:5]],
                safety_blocked=blocked,
            )
            return chosen, trace

        logits, act_c, scale, reg_i, prop_slots, act_subs = self._compute_logits(
            concepts, delib, style, use_sparse_only=True
        )
        probs = _sigmoid(logits)
        ep_precs: list[tuple[str, float]] = []
        if self.episodic_weight > 0.0:
            n_ep = len(self.episodes)
            # Smooth cold-start ramp + density-aware CLS scaling as episode library grows (0.35@500 -> 0.45@2000+)
            ramp = min(1.0, max(0.0, n_ep - 10) / 100.0)
            density_bonus = 0.05 * math.log2(max(1.0, n_ep / 500.0)) if n_ep > 500 else 0.0
            eff_ep_w = min(0.45, self.episodic_weight + density_bonus) * ramp
        else:
            eff_ep_w = 0.0
        if eff_ep_w > 0.0 and len(self.episodes) >= 15:
            ep_p, ep_precs = self._episodic_probs(concepts, delib, exclude_cid=exclude_cid)
            final_scores = (1.0 - eff_ep_w) * probs + eff_ep_w * ep_p
        else:
            ep_p = None
            final_scores = probs
        order = np.argsort(-final_scores)

        chosen = []
        blocked = []
        for hi in order[: max(top_k * 3, 25)]:
            h = self.vocab[int(hi)]
            if kb.safety.violations(chosen + [h]):
                blocked.append(h)
                continue
            chosen.append(h)
            if len(chosen) >= top_k:
                break

        # Build transparent per-herb explanation for Top-5
        prop_by_h = {hname: (tier5, sb3, ri) for _, tier5, sb3, ri, hname in prop_slots}
        sub_sc = (0.25 / math.sqrt(len(act_subs))) if act_subs else 0.0
        explanations: list[dict] = []
        for h in chosen[:5]:
            hi = self.h2i[h]
            reasons: list[dict] = []
            if h in prop_by_h and self.include_self_cal:
                t5, sb3, ri = prop_by_h[h]
                sc_val = float(self.w_tier[reg_i, t5] + self.w_self_herb[reg_i, hi, sb3] + (self.w_role[ri] if ri >= 0 else 0.0))
                reasons.append({"skill": f"SelfCal(tier={t5})", "weight": round(sc_val, 3)})
            for skey in act_subs:
                v = float(sub_sc * self.w_sub[skey][hi])
                if abs(v) >= 0.05:
                    reasons.append({"skill": f"Sub({skey})", "weight": round(v, 3)})
            c_contribs = []
            for c in act_c:
                v = float(scale * self.w_concept[c][hi])
                if abs(v) >= 0.05:
                    c_contribs.append((abs(v), c, v))
            c_contribs.sort(reverse=True)
            for _, c, v in c_contribs[:4]:
                reasons.append({"skill": f"Concept({c})", "weight": round(v, 3)})
            if ep_p is not None and ep_p[hi] >= 0.15 and ep_precs:
                reasons.append({
                    "skill": f"EpisodicAnalogy({ep_precs[0][0]},sim={ep_precs[0][1]})",
                    "weight": round(float(eff_ep_w * ep_p[hi]), 3),
                })
            explanations.append({
                "herb": h,
                "prob": round(float(final_scores[hi]), 4),
                "logit": round(float(logits[hi]), 3),
                "skills": reasons,
            })

        trace = SkillAuditTrace(
            concepts=concepts[:25],
            playbook_ids=list(playbook_ids or []),
            syndrome_skill_ids=list(syndrome_skill_ids or []),
            top_herb_explanations=explanations,
            safety_blocked=blocked,
        )
        return chosen, trace

    def _sgd_step(self, ep: dict, step_lr: float) -> None:
        concepts = ep["concepts"]
        style = ep["style"]
        delib = ep["delib_obj"]
        gold_idx = ep["gold_idx"]
        gold_len = max(1, len(gold_idx))

        y = np.zeros(self.H, dtype=np.float64)
        if gold_idx:
            y[gold_idx] = 1.0

        # Recall-balanced positive utility weight: boosts concise 3-5 herb formulas without losing Head P@5
        pos_w = 1.0 + self.recall_alpha * min(2.5, 7.5 / max(2, gold_len))
        logits, act_c, scale, reg_i, prop_slots, _ = self._compute_logits(
            concepts, delib, style, use_sparse_only=False
        )
        probs = _sigmoid(logits)
        raw_err = y - probs
        err = np.where(y > 0.5, pos_w * raw_err, raw_err)

        # 1. Global base rate
        self.bias += step_lr * (err - 0.0005 * (self.bias + 3.8))

        # 2. Compositional concept skills (strictly multi-case clinical concepts)
        for c in concepts:
            if self.concept_counts.get(c, 0) < self.min_concept_cases:
                continue
            vec = self.w_concept.get(c)
            if vec is None:
                vec = np.zeros(self.H, dtype=np.float64)
                self.w_concept[c] = vec
            vec += step_lr * (scale * err - self.l2 * vec)

        # 3. Register-Conditioned Self-Calibration + Error-Gated Normalized Habit-Substitution skills
        reg_label = "现代药典" if reg_i == 1 else "历代古方"
        if self.include_self_cal and prop_slots:
            chronic_subs: list[str] = []
            for hi, tier5, sb3, ri, hname in prop_slots:
                self.w_tier[reg_i, tier5] += 0.04 * step_lr * (err[hi] - 0.02 * self.w_tier[reg_i, tier5])
                if ri >= 0:
                    self.w_role[ri] += 0.03 * step_lr * (err[hi] - 0.02 * self.w_role[ri])
                self.w_self_herb[reg_i, hi, sb3] += step_lr * (err[hi] - 0.05 * self.w_self_herb[reg_i, hi, sb3])
                if self.include_substitutions and sb3 == 0:
                    skey = f"{reg_label}::{hname}"
                    if self._sub_is_chronic(skey):
                        chronic_subs.append(skey)
            if chronic_subs:
                sub_sc = 0.25 / math.sqrt(len(chronic_subs))
                for skey in chronic_subs:
                    svec = self.w_sub.get(skey)
                    if svec is None:
                        svec = np.zeros(self.H, dtype=np.float64)
                        self.w_sub[skey] = svec
                    svec += sub_sc * step_lr * (err - 0.06 * svec)

        # 4. Classical herb-pair synergy gate
        if self.include_pairs and prop_slots and self.n_cases >= 12:
            anchors = [hname for _, _, sb3, _, hname in prop_slots if sb3 <= 1][:6]
            syn = self._pair_vector(anchors)
            self.w_pair += 0.08 * step_lr * (float(np.dot(err, syn)) - 0.03 * self.w_pair)
            self.w_pair = float(np.clip(self.w_pair, -1.5, 2.5))

    def update_online(
        self,
        case,
        delib: DeliberativeOutput,
        gold: list[str],
        pred_before_reveal: list[str],
        kb,
        *,
        fired_playbook_ids: list[str] = (),
        fired_syndrome_ids: list[str] = (),
    ) -> dict:
        """Strictly causal post-reveal online learning step (train cases ONLY)."""
        if getattr(case, "split", "train") != "train":
            raise ValueError("DualSkillMemory accepts ONLY revealed train cases")
        if case.cid in self._revealed_cids:
            raise ValueError(f"case {case.cid} already revealed")
        self._revealed_cids.add(case.cid)

        gold_set = set(gold)
        if not gold_set:
            return {"status": "empty_gold"}

        self.n_cases += 1
        style = kb.clinical_style(case.text) if hasattr(kb, "clinical_style") else "历代古方"
        reg_name = delib.register if (delib.ok and delib.register in {"历代古方", "现代药典"}) else style
        concepts = extract_clinical_concepts(
            case.text,
            delib,
            kb,
            self.discovered_cues,
            include_llm_concepts=self.include_llm_concepts,
            include_conjunctions=self.include_conjunctions,
        )

        # Update counts
        for c in concepts:
            self.concept_counts[c] = self.concept_counts.get(c, 0) + 1
        for h in gold_set:
            self.gold_counts[h] = self.gold_counts.get(h, 0) + 1
        for a, b in combinations(sorted(gold_set), 2):
            pkey = f"{a}|{b}"
            self.pair_counts[pkey] = self.pair_counts.get(pkey, 0) + 1
        self._pair_aff_dirty = True

        # Track System-2 empirical precision & mistakes for error-gated substitution + Reflector audit
        raw_top5 = delib.herbs[:5] if delib.ok else []
        for h in raw_top5:
            skey = f"{reg_name}::{h}"
            self.sub_counts[skey] = self.sub_counts.get(skey, 0) + 1
            if h in gold_set:
                self.sub_hits[skey] = self.sub_hits.get(skey, 0) + 1
        fps = [h for h in raw_top5 if h not in gold_set]
        fns = [h for h in gold_set if h not in set(raw_top5)]
        for fp in fps:
            self.fp_counts[fp] = self.fp_counts.get(fp, 0) + 1
            mp = self.fp_fn_pairs.setdefault(f"{reg_name}::{fp}", {})
            for fn in fns:
                mp[fn] = mp.get(fn, 0) + 1
        for fn in fns:
            self.fn_counts[fn] = self.fn_counts.get(fn, 0) + 1

        # Prospective Bayesian reliability update for System-2 Cognitive Skills
        # Track System-2 raw quality (avoid inverted `final - raw` feedback that rewarded raw collapse!)
        raw_p5 = len(set(raw_top5) & gold_set) / 5.0
        final_p5 = len(set(pred_before_reveal[:5]) & gold_set) / 5.0
        for bid in fired_playbook_ids:
            b = self.playbook.get(bid)
            if b is not None and b.status == "active":
                b.uses += 1
                b.alpha += raw_p5
                b.beta += (1.0 - raw_p5)
                b.delta_p5_sum += (raw_p5 - 0.28)
        for sid in fired_syndrome_ids:
            scard = self.syndrome_skills.get(sid)
            if scard is not None:
                scard.uses += 1
                scard.alpha += raw_p5
                scard.beta += (1.0 - raw_p5)
                scard.delta_p5_sum += (raw_p5 - 0.28)

        # Also shadow-evaluate provisional syndrome cards (zero API cost!)
        cues = set(kb.match_kg_ontology(case.text) if hasattr(kb, "match_kg_ontology") else kb.match_symptoms(case.text))
        for scard in self.syndrome_skills.values():
            if scard.status != "provisional" or case.cid in scard.evidence_cids:
                continue
            trig_hits = sum(1 for t in scard.triggers if t in case.text or t in cues)
            path_hits = sum(1 for p in scard.pathogenesis if p and p in case.text)
            if trig_hits >= 1 and (trig_hits + path_hits) >= min(2, len(scard.triggers)):
                card_p5 = len(set(scard.core_herbs[:5]) & gold_set) / 5.0
                scard.uses += 1
                scard.alpha += card_p5
                scard.beta += (1.0 - card_p5)
                scard.delta_p5_sum += (card_p5 - raw_p5)
                if scard.uses >= 3 and (scard.delta_p5_sum / scard.uses) >= 0.02 and (scard.alpha / (scard.alpha + scard.beta)) >= 0.30:
                    scard.status = "active"
                elif scard.uses >= 6 and (scard.delta_p5_sum / scard.uses) < -0.02:
                    scard.status = "pruned"

        # Append compact episode to causal replay buffer
        gold_idx = [self.h2i[h] for h in sorted(gold_set) if h in self.h2i]
        ep = {
            "cid": case.cid,
            "text": case.text[:220],
            "style": style,
            "concepts": concepts,
            "delib": delib.to_dict(),
            "delib_obj": delib,
            "gold": list(gold),
            "gold_idx": gold_idx,
            "raw_p5": raw_p5,
            "final_p5": final_p5,
        }
        self.episodes.append(ep)
        self._ep_index_dirty = True

        # Fast online residual TD update (adaptive step size)
        fast_lr = self.lr / math.sqrt(1.0 + 0.01 * self.n_cases)
        self._sgd_step(ep, fast_lr)

        return {
            "n_cases": self.n_cases,
            "raw_p5": round(raw_p5, 4),
            "final_p5": round(final_p5, 4),
            "n_concepts": len(concepts),
        }

    def consolidate_replay(self, *, epochs: int | None = None, prune_sparse: bool = True) -> dict:
        """Hippocampal-style causal consolidation replay over revealed train episodes ONLY.

        Resolves collinearity across overlapping clinical concepts and prunes every
        executable skill to a compact, human-readable sparse rule set.
        """
        if len(self.episodes) < 10:
            return {"status": "too_few_episodes", "n_episodes": len(self.episodes)}

        n_ep = int(self.replay_epochs if epochs is None else epochs)
        # Re-initialize trainable executable weights cleanly from revealed buffer for exact
        # de-correlated credit assignment (zero stale drift across long streams!)
        self.bias = np.full(self.H, -3.8, dtype=np.float64)
        self.w_tier = np.array(
            [[1.4, 1.0, 0.6, 0.3, 0.4], [1.4, 1.0, 0.6, 0.3, 0.4]],
            dtype=np.float64,
        )
        self.w_role = np.array([0.25, 0.15, 0.05, 0.0], dtype=np.float64)
        self.w_self_herb = np.zeros((2, self.H, 3), dtype=np.float64)
        self.w_concept = {}
        self.w_sub = {}
        self.w_pair = 0.0
        self._rebuild_pair_affinity()

        # Re-extract concepts if new discovered_cues were added during reflection
        rng = np.random.default_rng(self.seed + len(self.episodes))
        # Adaptive Bayesian scaling smoothly with dataset size (50..25,000+):
        # shrinkage decays as 1/sqrt(N) as empirical evidence accumulates!
        base_lr = self.lr / math.sqrt(max(1.0, len(self.episodes) / 500.0))
        eff_l2 = self.l2 * math.sqrt(500.0 / max(50.0, float(len(self.episodes))))
        saved_l2 = self.l2
        self.l2 = eff_l2
        try:
            for ep_idx in range(n_ep):
                step_lr = base_lr / (1.0 + 0.30 * ep_idx)
                order = rng.permutation(len(self.episodes))
                for i in order:
                    self._sgd_step(self.episodes[int(i)], step_lr)
        finally:
            self.l2 = saved_l2

        if prune_sparse:
            self._prune_sparse_skills()

        return {
            "status": "consolidated",
            "n_episodes": len(self.episodes),
            "active_concept_skills": len(self.w_concept),
            "active_sub_skills": len(self.w_sub),
            "w_pair": round(self.w_pair, 4),
        }

    def _prune_sparse_skills(self) -> None:
        """Keep ONLY compact, human-readable top-K positive & negative herbs per skill."""
        pruned_c: dict[str, np.ndarray] = {}
        for c, vec in self.w_concept.items():
            if self.concept_counts.get(c, 0) < self.min_concept_cases:
                continue
            sv = np.zeros(self.H, dtype=np.float64)
            pos_idx = np.argsort(-vec)[: self.max_pos_per_skill]
            neg_idx = np.argsort(vec)[: self.max_neg_per_skill]
            for j in pos_idx:
                if vec[j] >= self.min_skill_weight:
                    sv[j] = vec[j]
            for j in neg_idx:
                if vec[j] <= -self.min_skill_weight:
                    sv[j] = vec[j]
            if np.any(sv != 0.0):
                pruned_c[c] = sv
        self.w_concept = pruned_c

        pruned_s: dict[str, np.ndarray] = {}
        for skey, vec in self.w_sub.items():
            if self.sub_counts.get(skey, 0) < self.min_concept_cases:
                continue
            sv = np.zeros(self.H, dtype=np.float64)
            pos_idx = np.argsort(-vec)[: self.max_sub_targets]
            neg_idx = np.argsort(vec)[: max(2, self.max_sub_targets // 2)]
            for j in pos_idx:
                if vec[j] >= self.min_skill_weight:
                    sv[j] = vec[j]
            for j in neg_idx:
                if vec[j] <= -self.min_skill_weight:
                    sv[j] = vec[j]
            if np.any(sv != 0.0):
                pruned_s[skey] = sv
        self.w_sub = pruned_s

    def refresh_episode_concepts(self, kb) -> None:
        """Re-extract clinical concepts across revealed episodes after Reflector discovers new cues."""
        self.concept_counts = {}
        for ep in self.episodes:
            cs = extract_clinical_concepts(
                ep["text"],
                ep["delib_obj"],
                kb,
                self.discovered_cues,
                include_llm_concepts=self.include_llm_concepts,
                include_conjunctions=self.include_conjunctions,
            )
            ep["concepts"] = cs
            for c in cs:
                self.concept_counts[c] = self.concept_counts.get(c, 0) + 1
        self._ep_index_dirty = True

    def reflection_audit_summary(self, recent_window: int = 100, max_hard: int = 8) -> dict:
        """Build an objective empirical error audit separating chronic FP substitutions from companion pairs."""
        # Compute empirical precision of each (register, draft_herb) in System-2 primary[:5]
        prop_tot: dict[str, int] = {}
        prop_hit: dict[str, int] = {}
        for ep in self.episodes:
            gs = set(ep["gold"])
            d = ep["delib_obj"]
            reg = d.register if (d.ok and d.register in {"历代古方", "现代药典"}) else ep["style"]
            for h in (d.herbs[:5] if d.ok else []):
                k = f"{reg}::{h}"
                prop_tot[k] = prop_tot.get(k, 0) + 1
                if h in gs:
                    prop_hit[k] = prop_hit.get(k, 0) + 1

        # 1. TRUE chronic false-positive habit substitutions (empirical precision < 25%, n >= 6)
        chronic_fps = []
        companions = []
        for skey, vec in self.w_sub.items():
            cnt = prop_tot.get(skey, self.sub_counts.get(skey, 0))
            if cnt < 6:
                continue
            prec = prop_hit.get(skey, 0) / max(1, cnt)
            reg, from_h = skey.split("::", 1)
            top_pos = [
                {"herb": self.vocab[int(i)], "weight": round(float(vec[i]), 2)}
                for i in np.argsort(-vec)[:3]
                if vec[i] >= 0.20 and self.vocab[int(i)] != from_h
            ]
            if not top_pos:
                continue
            if prec < 0.25:
                chronic_fps.append({
                    "register": reg,
                    "low_precision_herb": from_h,
                    "n_seen": cnt,
                    "empirical_precision": round(prec, 3),
                    "better_alternatives": top_pos,
                })
            elif prec >= 0.35 and cnt >= 12:
                companions.append({
                    "register": reg,
                    "anchor_herb": from_h,
                    "n_seen": cnt,
                    "empirical_precision": round(prec, 3),
                    "classical_companions": top_pos,
                })
        chronic_fps.sort(key=lambda x: (x["empirical_precision"], -x["n_seen"]))
        companions.sort(key=lambda x: (-x["classical_companions"][0]["weight"], -x["n_seen"]))

        # 2. High-support POSITIVE recall-expanding clinical concept skills (n_cases >= 10)
        # Note: negative suppressions are handled exclusively by System-1 to prevent LLM negation spillover!
        c_summary = []
        for c, vec in self.w_concept.items():
            cnt = self.concept_counts.get(c, 0)
            if cnt < 10:
                continue
            pos = [(self.vocab[int(i)], round(float(vec[i]), 2)) for i in np.argsort(-vec)[:4] if vec[i] >= 0.25]
            if pos:
                peak = max(w for _, w in pos)
                c_summary.append({"concept": c, "n_cases": cnt, "recall_boost_herbs": pos, "_peak": peak})
        c_summary.sort(key=lambda x: (-x["_peak"], -x["n_cases"]))
        for item in c_summary:
            item.pop("_peak", None)

        # 3. Hardest cases from recent window
        recent = self.episodes[-recent_window:]
        hard = sorted(recent, key=lambda e: (e["raw_p5"], e["final_p5"], e["cid"]))[:max_hard]
        hard_views = []
        for ep in hard:
            d = ep["delib"]
            raw_h = [x["herb"] if isinstance(x, dict) else str(x) for x in d.get("primary_herbs", [])][:8]
            gs = set(ep["gold"])
            hard_views.append({
                "cid": ep["cid"],
                "text": ep["text"][:160],
                "agent_syndrome": d.get("syndrome", ""),
                "agent_formula": d.get("formula", ""),
                "agent_herbs": raw_h,
                "gold": ep["gold"][:10],
                "missed_gold": [h for h in ep["gold"] if h not in set(raw_h[:5])][:6],
                "false_positives": [h for h in raw_h[:5] if h not in gs][:5],
            })

        return {
            "n_revealed_cases": self.n_cases,
            "verified_companion_pairs": companions[:8],
            "missed_recall_patterns": c_summary[:14],
            "hard_cases": hard_views,
            "current_playbook": [b.to_dict() for b in self.playbook.values() if b.status == "active"],
            "current_syndrome_skills": [s.prompt_view() for s in self.syndrome_skills.values() if s.status != "pruned"][:8],
        }

    def apply_reflection_updates(self, data: dict, lexicon, *, step: int, max_playbook: int = 8) -> dict:
        """Apply validated LLM Reflector proposals to System-2 cognitive skills & discovered cues."""
        events: dict[str, list] = {"playbook": [], "syndrome_skills": [], "cues": []}
        allowed_cids = set(self._revealed_cids)

        # 1. ACE Playbook incremental ops
        for op_item in (data.get("playbook_ops") or [])[:6]:
            if not isinstance(op_item, dict):
                continue
            op = str(op_item.get("op", "")).strip().lower()
            if op == "drop":
                bid = str(op_item.get("bid", "")).strip()
                if bid in self.playbook:
                    self.playbook[bid].status = "pruned"
                    events["playbook"].append({"op": "drop", "bid": bid})
            elif op in {"add", "revise"}:
                text = str(op_item.get("text", "")).strip()[:100]
                cat = str(op_item.get("category", "differentiation")).strip()
                if cat not in {"register", "differentiation", "companion", "recall", "substitution", "pitfall"}:
                    cat = "differentiation"
                if len(text) < 8:
                    continue
                # Enforce Cognitive Division-of-Labor: reject global negative herb prohibitions
                # in System-2 Playbook (all conditional inhibition belongs strictly to System-1!)
                if any(ban in text for ban in ("忌", "禁用", "勿用", "不可用", "切勿", "慎用")):
                    continue
                ev = [c for c in (op_item.get("evidence_cids") or []) if isinstance(c, str) and c in allowed_cids][:6]
                if op == "revise" and str(op_item.get("bid", "")) in self.playbook:
                    bid = str(op_item["bid"])
                    self.playbook[bid].text = text
                    self.playbook[bid].category = cat
                    self.playbook[bid].evidence_cids = sorted(set(self.playbook[bid].evidence_cids) | set(ev))
                    events["playbook"].append({"op": "revise", "bid": bid})
                else:
                    # Deduplicate identical text
                    if any(b.status == "active" and b.text == text for b in self.playbook.values()):
                        continue
                    bid = f"B{self.next_bid:03d}"
                    self.next_bid += 1
                    self.playbook[bid] = PlaybookBullet(
                        bid=bid, category=cat, text=text, evidence_cids=ev, status="active", created_step=step
                    )
                    events["playbook"].append({"op": "add", "bid": bid})

        # Enforce playbook cap by keeping highest Bayesian LCB + newest
        active_pb = [b for b in self.playbook.values() if b.status == "active"]
        if len(active_pb) > max_playbook:
            active_pb.sort(key=lambda b: (_beta_lcb(b.alpha, b.beta), b.created_step))
            for b in active_pb[: len(active_pb) - max_playbook]:
                b.status = "pruned"

        # 2. Differential Syndrome Skills (enter as provisional; graduated via prospective shadow gating!)
        for item in (data.get("new_syndrome_skills") or [])[:3]:
            if not isinstance(item, dict):
                continue
            triggers = [str(t).strip() for t in (item.get("triggers") or []) if isinstance(t, str) and 2 <= len(t.strip()) <= 6][:5]
            raw_core = [str(h).strip() for h in (item.get("core_herbs") or []) if isinstance(h, str)]
            norm_core, _ = lexicon.normalize_list(raw_core)
            if len(triggers) < 2 or len(norm_core) < 2:
                continue
            raw_avoid = [str(h).strip() for h in (item.get("avoid_herbs") or []) if isinstance(h, str)]
            norm_avoid, _ = lexicon.normalize_list(raw_avoid)
            ev = [c for c in (item.get("evidence_cids") or []) if isinstance(c, str) and c in allowed_cids][:6]
            sid = f"S{self.next_sid:04d}"
            self.next_sid += 1
            self.syndrome_skills[sid] = SyndromeSkill(
                sid=sid,
                triggers=triggers,
                pathogenesis=[str(p).strip()[:16] for p in (item.get("pathogenesis") or []) if isinstance(p, str)][:4],
                syndrome=str(item.get("syndrome", "")).strip()[:40],
                principle=str(item.get("principle", "")).strip()[:40],
                formula=str(item.get("formula", "")).strip()[:40],
                core_herbs=norm_core[:6],
                differential_note=str(item.get("differential_note", "")).strip()[:160],
                avoid_herbs=norm_avoid[:4],
                evidence_cids=ev,
                status="provisional",
                created_step=step,
            )
            events["syndrome_skills"].append({"op": "add_provisional", "sid": sid})

        # 3. Newly discovered clinical cue phrases
        for item in (data.get("new_cues") or [])[:6]:
            if not isinstance(item, dict):
                continue
            cue = str(item.get("cue", "")).strip()
            rat = str(item.get("rationale", "")).strip()[:60]
            if 2 <= len(cue) <= 5 and cue not in self.discovered_cues:
                self.discovered_cues[cue] = rat
                events["cues"].append({"cue": cue, "rationale": rat})

        return events

    def export_readable_skills(self) -> dict:
        """Export the entire Dual-Skill library in clean, doctor-readable JSON."""
        concept_cards = []
        for c, vec in sorted(self.w_concept.items(), key=lambda kv: -self.concept_counts.get(kv[0], 0)):
            pos = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(-vec)[: self.max_pos_per_skill] if vec[i] >= self.min_skill_weight}
            neg = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(vec)[: self.max_neg_per_skill] if vec[i] <= -self.min_skill_weight}
            if pos or neg:
                concept_cards.append({
                    "concept": c,
                    "n_cases": self.concept_counts.get(c, 0),
                    "positive_herbs": pos,
                    "negative_herbs": neg,
                })
        sub_cards = []
        for skey, vec in sorted(self.w_sub.items()):
            pos = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(-vec)[: self.max_sub_targets] if vec[i] >= self.min_skill_weight}
            neg = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(vec)[:3] if vec[i] <= -self.min_skill_weight}
            if pos or neg:
                sub_cards.append({
                    "key": skey,
                    "n_seen": self.sub_counts.get(skey, 0),
                    "boost_herbs": pos,
                    "suppress_herbs": neg,
                })
        return {
            "n_cases": self.n_cases,
            "system2_playbook": [b.to_dict() for b in self.playbook.values() if b.status == "active"],
            "system2_syndrome_skills": [s.to_dict() for s in self.syndrome_skills.values() if s.status != "pruned"],
            "discovered_cues": dict(self.discovered_cues),
            "system1_self_calibration": {
                "w_tier": [[round(float(x), 3) for x in row] for row in self.w_tier],
                "w_role": [round(float(x), 3) for x in self.w_role],
                "w_pair": round(float(self.w_pair), 4),
            },
            "system1_concept_skills": concept_cards,
            "system1_substitution_skills": sub_cards,
        }

    def to_dict(self) -> dict:
        def _sparse_map(d: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
            out = {}
            for k, vec in d.items():
                nz = np.nonzero(np.abs(vec) >= 1e-4)[0]
                if len(nz):
                    out[k] = {self.vocab[int(i)]: round(float(vec[i]), 5) for i in nz}
            return out

        self_herb_sparse = {}
        for i in range(self.H):
            mat = self.w_self_herb[:, i, :]
            if np.any(np.abs(mat) >= 1e-4):
                self_herb_sparse[self.vocab[i]] = [[round(float(x), 5) for x in mat[0]], [round(float(x), 5) for x in mat[1]]]

        return {
            "vocab": self.vocab,
            "hparams": {
                "min_concept_cases": self.min_concept_cases,
                "max_pos_per_skill": self.max_pos_per_skill,
                "max_neg_per_skill": self.max_neg_per_skill,
                "min_skill_weight": self.min_skill_weight,
                "max_sub_targets": self.max_sub_targets,
                "lr": self.lr,
                "l2": self.l2,
                "recall_alpha": self.recall_alpha,
                "replay_epochs": self.replay_epochs,
                "include_llm_concepts": self.include_llm_concepts,
                "include_conjunctions": self.include_conjunctions,
                "include_substitutions": self.include_substitutions,
                "include_pairs": self.include_pairs,
                "include_self_cal": self.include_self_cal,
                "episodic_weight": self.episodic_weight,
                "episodic_k": self.episodic_k,
                "tail_preserve": self.tail_preserve,
                "seed": self.seed,
            },
            "n_cases": self.n_cases,
            "next_bid": self.next_bid,
            "next_sid": self.next_sid,
            "playbook": {k: v.to_dict() for k, v in self.playbook.items()},
            "syndrome_skills": {k: v.to_dict() for k, v in self.syndrome_skills.items()},
            "discovered_cues": dict(self.discovered_cues),
            "bias": [round(float(x), 5) for x in self.bias],
            "w_tier": [[round(float(x), 5) for x in row] for row in self.w_tier],
            "w_role": [round(float(x), 5) for x in self.w_role],
            "w_self_herb": self_herb_sparse,
            "w_concept": _sparse_map(self.w_concept),
            "concept_counts": dict(self.concept_counts),
            "w_sub": _sparse_map(self.w_sub),
            "sub_counts": dict(self.sub_counts),
            "sub_hits": dict(self.sub_hits),
            "w_pair": round(float(self.w_pair), 5),
            "gold_counts": dict(self.gold_counts),
            "pair_counts": dict(sorted(self.pair_counts.items(), key=lambda x: (-x[1], x[0]))[:4000]),
            "fp_counts": dict(self.fp_counts),
            "fn_counts": dict(self.fn_counts),
            "episodes": [
                {k: v for k, v in ep.items() if k != "delib_obj"}
                for ep in self.episodes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> DualSkillMemory:
        mem = cls(data["vocab"], **data.get("hparams", {}))
        mem.n_cases = int(data.get("n_cases", 0))
        mem.next_bid = int(data.get("next_bid", 1))
        mem.next_sid = int(data.get("next_sid", 1))
        mem.playbook = {k: PlaybookBullet.from_dict(v) for k, v in data.get("playbook", {}).items()}
        mem.syndrome_skills = {k: SyndromeSkill.from_dict(v) for k, v in data.get("syndrome_skills", {}).items()}
        mem.discovered_cues = dict(data.get("discovered_cues", {}))
        if "bias" in data:
            mem.bias = np.array(data["bias"], dtype=np.float64)
        if "w_tier" in data:
            mem.w_tier = np.array(data["w_tier"], dtype=np.float64)
        if "w_role" in data:
            mem.w_role = np.array(data["w_role"], dtype=np.float64)
        for h, row in data.get("w_self_herb", {}).items():
            hi = mem.h2i.get(h)
            if hi is not None:
                arr = np.array(row, dtype=np.float64)
                if arr.ndim == 2 and arr.shape == (2, 3):
                    mem.w_self_herb[:, hi, :] = arr
                elif arr.ndim == 1 and arr.shape == (3,):
                    # Backward compatibility with v1–v3 register-shared checkpoints
                    mem.w_self_herb[0, hi, :] = arr
                    mem.w_self_herb[1, hi, :] = arr
        for c, mp in data.get("w_concept", {}).items():
            vec = np.zeros(mem.H, dtype=np.float64)
            for h, w in mp.items():
                hi = mem.h2i.get(h)
                if hi is not None:
                    vec[hi] = float(w)
            mem.w_concept[c] = vec
        mem.concept_counts = {k: int(v) for k, v in data.get("concept_counts", {}).items()}
        for skey, mp in data.get("w_sub", {}).items():
            vec = np.zeros(mem.H, dtype=np.float64)
            for h, w in mp.items():
                hi = mem.h2i.get(h)
                if hi is not None:
                    vec[hi] = float(w)
            mem.w_sub[skey] = vec
        mem.sub_counts = {k: int(v) for k, v in data.get("sub_counts", {}).items()}
        mem.sub_hits = {k: int(v) for k, v in data.get("sub_hits", {}).items()}
        mem.w_pair = float(data.get("w_pair", 0.0))
        mem.gold_counts = {k: int(v) for k, v in data.get("gold_counts", {}).items()}
        mem.pair_counts = {k: int(v) for k, v in data.get("pair_counts", {}).items()}
        mem.fp_counts = {k: int(v) for k, v in data.get("fp_counts", {}).items()}
        mem.fn_counts = {k: int(v) for k, v in data.get("fn_counts", {}).items()}
        mem.episodes = []
        mem._revealed_cids = set()
        for ep in data.get("episodes", []):
            ep_copy = copy.deepcopy(ep)
            ep_copy["delib_obj"] = DeliberativeOutput.from_dict(ep_copy["delib"])
            mem.episodes.append(ep_copy)
            mem._revealed_cids.add(ep_copy["cid"])
        # Reconstruct sub_hits from episodes if loading a legacy checkpoint without sub_hits
        if not mem.sub_hits and mem.episodes:
            for ep in mem.episodes:
                d = ep["delib_obj"]
                reg = d.register if (d and d.ok and d.register in {"历代古方", "现代药典"}) else ep["style"]
                gs = set(ep["gold"])
                for h in (d.herbs[:5] if (d and d.ok) else []):
                    if h in gs:
                        sk = f"{reg}::{h}"
                        mem.sub_hits[sk] = mem.sub_hits.get(sk, 0) + 1
        mem._pair_aff_dirty = True
        mem._ep_index_dirty = True
        return mem

    def save(self, path: str | Path) -> None:
        save_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> DualSkillMemory:
        return cls.from_dict(read_json(path))
