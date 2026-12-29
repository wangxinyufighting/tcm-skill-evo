from __future__ import annotations

import collections
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tcmskill.evo_v8.e_gate import ProspectiveELONDGate, balanced_binary_gain
from tcmskill.evo_v8.spec import (
    DomainSpec,
    FrozenSkillConfig,
    SkillFault,
    SkillLibrary,
    SkillRule,
    SkillSOP,
)


class GoldLeakageError(RuntimeError):
    """Raised if gold labels are accessed before pre-reveal prediction has completed."""


@dataclass
class StreamCase:
    """Domain-agnostic streaming clinical/legal/financial case with zero-leakage gold guard."""

    case_id: str
    cluster_id: str
    text: str
    gold_output: Any
    gold_atoms: dict[str, int | None]
    metadata: dict[str, Any] = field(default_factory=dict)


class GuardedCaseView:
    """Pre-reveal wrapper exposing ONLY input text & metadata; accessing gold raises GoldLeakageError."""

    def __init__(self, raw: StreamCase):
        self._raw = raw
        self.case_id = raw.case_id
        self.cluster_id = raw.cluster_id
        self.text = raw.text
        self.metadata = dict(raw.metadata)

    @property
    def gold_output(self) -> Any:
        raise GoldLeakageError(f"Attempted pre-reveal access to gold_output on case {self.case_id!r}!")

    @property
    def gold_atoms(self) -> Any:
        raise GoldLeakageError(f"Attempted pre-reveal access to gold_atoms on case {self.case_id!r}!")


class DomainExecutor(Protocol):
    """Thin domain-specific execution interface; evolution & gating logic is 100% shared across domains."""

    def route_skills(self, case: GuardedCaseView, library: SkillLibrary) -> list[str]:
        """Select relevant skill_ids strictly from input text & immutable FrozenRoutingKeys."""
        ...

    def predict_atoms(
        self,
        case: GuardedCaseView,
        library: SkillLibrary,
        routed_skill_ids: list[str],
        *,
        extra_candidate: SkillRule | None = None,
    ) -> dict[str, int]:
        """Run frozen LLM + deterministic guards over routed SkillSOPs to predict atomic skill states."""
        ...

    def compose_output(self, case: GuardedCaseView, pred_atoms: dict[str, int], spec: DomainSpec) -> Any:
        """Apply external DomainSpec combiner to map atomic states -> final domain prediction."""
        ...

    def score_output(self, pred_output: Any, gold_output: Any) -> float:
        """Task-level metric in [0, 1]."""
        ...

    def propose_rule(
        self,
        sop: SkillSOP,
        fail_cases: list[StreamCase],
        contrast_cases: list[StreamCase],
        *,
        step: int,
        proposal_idx: int,
    ) -> SkillRule | None:
        """Contrastive reflection strictly on past cases (<= step) proposing 1 human-readable SkillRule."""
        ...


def _atomic_save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class SkillEvolutionEngine:
    """Domain-agnostic prequential Modular Skill Evolution engine (frozen config across all 4 benchmarks).

    Key Invariants:
    1. Pre-Reveal Zero Gold Leakage: every prediction executes on GuardedCaseView and is recorded BEFORE
       touching case.gold_output / case.gold_atoms.
    2. Strict Temporal Isolation: rule proposals use ONLY t <= t_r; prospective betting e-process tests
       use ONLY t > t_r (verified inside ProspectiveELONDGate.observe).
    3. Deterministic Crash/Resume: full state (step, library, gate, fault buffers, history) serializes
       atomically to JSON after each step.
    """

    def __init__(
        self,
        spec: DomainSpec,
        executor: DomainExecutor,
        cfg: FrozenSkillConfig | None = None,
        *,
        checkpoint_dir: Path | None = None,
    ):
        self.spec = spec
        self.executor = executor
        self.cfg = cfg or FrozenSkillConfig()
        self.library = spec.seed_library.clone()
        self.gate = ProspectiveELONDGate(self.cfg)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        self.step: int = 0
        self.fault_buffer: dict[str, list[StreamCase]] = collections.defaultdict(list)
        self.positive_buffer: dict[str, list[StreamCase]] = collections.defaultdict(list)
        self.past_label_pos: dict[str, int] = collections.defaultdict(int)
        self.past_label_tot: dict[str, int] = collections.defaultdict(int)
        self.proposal_counter: int = 0
        self.records: list[dict[str, Any]] = []

    def _rule_triggers_on_case(self, rule: SkillRule, case: GuardedCaseView, routed: list[str]) -> bool:
        if rule.skill_id not in routed:
            return False
        if not rule.trigger_cue:
            return True
        return rule.trigger_cue.lower() in case.text.lower()

    def _atomic_correct(self, pred_atoms: dict[str, int], gold_atoms: dict[str, int | None], skill_id: str) -> float | None:
        g = gold_atoms.get(skill_id)
        if g is None:
            return None
        return 1.0 if int(pred_atoms.get(skill_id, 0)) == int(g) else 0.0

    def process_one(self, case: StreamCase) -> dict[str, Any]:
        """Execute one strict prequential step: Predict (blind) -> Reveal -> Gate/Prune -> Fault Buffer -> Propose."""
        self.step += 1
        t = self.step

        # 1. PRE-REVEAL PREDICTION (ZERO GOLD ACCESS!)
        guarded = GuardedCaseView(case)
        routed = self.executor.route_skills(guarded, self.library)
        pred_atoms = self.executor.predict_atoms(guarded, self.library, routed)
        pred_output = self.executor.compose_output(guarded, pred_atoms, self.spec)

        # Pre-reveal paired evaluation for all currently testing prospective candidates (strictly t > t_r!)
        candidate_preds: dict[str, dict[str, int]] = {}
        for sid in routed:
            for hyp in self.gate.active_testing_for_skill(sid):
                if t <= hyp.rule.proposed_at_step:
                    continue
                if case.case_id in hyp.rule.proposal_case_ids or case.cluster_id in hyp.rule.proposal_cluster_ids:
                    continue
                if self._rule_triggers_on_case(hyp.rule, guarded, routed):
                    candidate_preds[hyp.rule.rule_id] = self.executor.predict_atoms(
                        guarded, self.library, routed, extra_candidate=hyp.rule
                    )

        # Flush pre-reveal prediction record before inspecting gold if checkpointing
        if self.checkpoint_dir is not None:
            _atomic_save_json(
                self.checkpoint_dir / "pre_reveal" / f"step_{t:05d}_{case.case_id}.json",
                {
                    "step": t,
                    "case_id": case.case_id,
                    "routed_skills": routed,
                    "pred_atoms": pred_atoms,
                    "pred_output": pred_output,
                    "candidate_rule_ids_evaluated": sorted(candidate_preds.keys()),
                },
            )

        # 2. REVEAL GOLD & SCORE
        score = float(self.executor.score_output(pred_output, case.gold_output))
        faults: list[SkillFault] = DomainSpec.localize_binary_faults(case.case_id, pred_atoms, case.gold_atoms)

        # 3. UPDATE PROSPECTIVE e-PROCESS + e-LOND GATE (strictly t > t_r, prevalence-balanced!)
        newly_accepted: list[str] = []
        for rid, cand_atoms in sorted(candidate_preds.items()):
            hyp = self.gate.hypotheses[rid]
            sid = hyp.rule.skill_id
            g = case.gold_atoms.get(sid)
            if g is None:
                continue
            diff_d = balanced_binary_gain(
                int(pred_atoms.get(sid, 0)),
                int(cand_atoms.get(sid, 0)),
                int(g),
                past_pos=self.past_label_pos[sid],
                past_total=self.past_label_tot[sid],
            )
            status = self.gate.observe(
                rid,
                case_step=t,
                case_id=case.case_id,
                cluster_id=case.cluster_id,
                diff_d=diff_d,
            )
            if status == "accepted":
                sop = self.library.skills[sid]
                sop.add_or_consolidate_rule(hyp.rule, max_rules_per_skill=self.cfg.max_rules_per_skill)
                # Clear pre-acceptance faults on this skill so subsequent proposals reflect post-rule residuals
                self.fault_buffer[sid].clear()
                newly_accepted.append(rid)

        # Update F_t empirical prevalence counts strictly AFTER prospective gate observation!
        for sid, g_val in case.gold_atoms.items():
            if g_val is not None:
                self.past_label_tot[sid] += 1
                self.past_label_pos[sid] += 1 if int(g_val) else 0

        # 4. RECORD FAULTS & POSITIVE CONTRASTS (past-only buffer t <= t_r for future proposals)
        faulted_sids = {f.skill_id for f in faults}
        for sid in routed:
            g = case.gold_atoms.get(sid)
            if sid in faulted_sids:
                self.fault_buffer[sid].append(case)
            elif g is not None:
                self.positive_buffer[sid].append(case)
                if len(self.positive_buffer[sid]) > 20:
                    self.positive_buffer[sid] = self.positive_buffer[sid][-20:]

        # 5. PROPOSE NEW CANDIDATE RULES (Fault-priority queue, strictly F_t-measurable!)
        newly_proposed: list[str] = []
        ready_sids = [sid for sid, buf in self.fault_buffer.items() if len(buf) >= self.cfg.proposal_batch_k]
        ready_sids.sort(key=lambda sid: (-len(self.fault_buffer[sid]), sid))
        for sid in ready_sids:
            if not self.gate.can_propose_for_skill(sid):
                continue
            batch = self.fault_buffer[sid][-self.cfg.proposal_batch_k :]
            self.fault_buffer[sid].clear()
            self.proposal_counter += 1
            cand = self.executor.propose_rule(
                self.library.skills[sid],
                batch,
                self.positive_buffer[sid][-self.cfg.proposal_batch_k :],
                step=t,
                proposal_idx=self.proposal_counter,
            )
            if cand is not None:
                cand.proposed_at_step = t
                cand.proposal_case_ids = tuple(sorted({c.case_id for c in batch}))
                cand.proposal_cluster_ids = tuple(sorted({c.cluster_id for c in batch if c.cluster_id}))
                self.gate.register_proposal(cand)
                newly_proposed.append(cand.rule_id)

        rec = {
            "step": t,
            "case_id": case.case_id,
            "score": score,
            "n_faults": len(faults),
            "active_rules": self.library.active_rule_count(),
            "newly_proposed": newly_proposed,
            "newly_accepted": newly_accepted,
        }
        self.records.append(rec)
        if self.checkpoint_dir is not None:
            self.save_checkpoint(self.checkpoint_dir / "state.json")
        return rec

    def run_stream(self, cases: list[StreamCase]) -> list[dict[str, Any]]:
        """Run or resume prequential evolution over `cases`."""
        done_ids = {r["case_id"] for r in self.records}
        out: list[dict[str, Any]] = []
        for c in cases:
            if c.case_id in done_ids:
                continue
            out.append(self.process_one(c))
        return out

    def save_checkpoint(self, path: Path) -> None:
        state = {
            "step": self.step,
            "proposal_counter": self.proposal_counter,
            "cfg": self.cfg.to_dict(),
            "library": self.library.to_dict(),
            "gate": self.gate.to_dict(),
            "records": self.records,
            "fault_buffer_ids": {sid: [c.case_id for c in cs] for sid, cs in self.fault_buffer.items()},
            "past_label_pos": dict(self.past_label_pos),
            "past_label_tot": dict(self.past_label_tot),
        }
        _atomic_save_json(path, state)

    def load_checkpoint(self, path: Path, cases_by_id: dict[str, StreamCase]) -> None:
        state = json.loads(path.read_text(encoding="utf-8"))
        self.step = int(state["step"])
        self.proposal_counter = int(state["proposal_counter"])
        self.library = SkillLibrary.from_dict(state["library"])
        self.gate = ProspectiveELONDGate.from_dict(state["gate"])
        self.records = list(state["records"])
        self.fault_buffer = collections.defaultdict(list)
        for sid, cids in state.get("fault_buffer_ids", {}).items():
            self.fault_buffer[sid] = [cases_by_id[cid] for cid in cids if cid in cases_by_id]
        self.past_label_pos = collections.defaultdict(int, {k: int(v) for k, v in state.get("past_label_pos", {}).items()})
        self.past_label_tot = collections.defaultdict(int, {k: int(v) for k, v in state.get("past_label_tot", {}).items()})


def evaluate_counterfactual_faithfulness(
    cases: list[StreamCase],
    library: SkillLibrary,
    executor: DomainExecutor,
    spec: DomainSpec,
    *,
    skill_id: str,
    rule_id: str,
) -> dict[str, Any]:
    """Counterfactual faithfulness check: ablate or invert rule `rule_id` and measure flip rates."""
    sop = library.skills[skill_id]
    target_rule = next((r for r in sop.active_rules() if r.rule_id == rule_id), None)
    if target_rule is None:
        raise ValueError(f"Active rule {rule_id!r} not found in skill {skill_id!r}")

    lib_abl = library.ablate_rule(skill_id, rule_id)
    lib_inv = library.invert_rule(skill_id, rule_id)

    n_trig = 0
    n_non_trig = 0
    abl_flips_trig = 0
    inv_flips_trig = 0
    abl_flips_non = 0
    inv_flips_non = 0

    for c in cases:
        g = GuardedCaseView(c)
        routed = executor.route_skills(g, library)
        base_out = executor.compose_output(g, executor.predict_atoms(g, library, routed), spec)
        abl_out = executor.compose_output(g, executor.predict_atoms(g, lib_abl, routed), spec)
        inv_out = executor.compose_output(g, executor.predict_atoms(g, lib_inv, routed), spec)

        triggered = (skill_id in routed) and (
            (not target_rule.trigger_cue) or (target_rule.trigger_cue.lower() in g.text.lower())
        )
        if triggered:
            n_trig += 1
            abl_flips_trig += int(abl_out != base_out)
            inv_flips_trig += int(inv_out != base_out)
        else:
            n_non_trig += 1
            abl_flips_non += int(abl_out != base_out)
            inv_flips_non += int(inv_out != base_out)

    return {
        "skill_id": skill_id,
        "rule_id": rule_id,
        "n_triggered": n_trig,
        "n_non_triggered": n_non_trig,
        "ablation_flip_rate_triggered": (abl_flips_trig / n_trig) if n_trig else 0.0,
        "inversion_flip_rate_triggered": (inv_flips_trig / n_trig) if n_trig else 0.0,
        "ablation_bleed_non_triggered": (abl_flips_non / n_non_trig) if n_non_trig else 0.0,
        "inversion_bleed_non_triggered": (inv_flips_non / n_non_trig) if n_non_trig else 0.0,
    }


def evaluate_expert_hot_edit(
    cases: list[StreamCase],
    library: SkillLibrary,
    executor: DomainExecutor,
    spec: DomainSpec,
    *,
    skill_id: str,
    override_statement: str,
    expected_target_atom: int,
    trigger_cue: str = "",
) -> dict[str, Any]:
    """Measure target-slice hot-edit obedience + provable 100% non-routed prompt byte-identity."""
    edited = library.apply_expert_hot_edit(
        skill_id,
        override_statement,
        rule_id=f"expert_hot_{skill_id}",
        trigger_cue=trigger_cue,
    )
    loc = library.verify_non_routed_locality(edited, {skill_id})

    n_target = 0
    n_obeyed = 0
    n_other = 0
    n_other_changed = 0
    n_other_prompt_same = 0

    for c in cases:
        g = GuardedCaseView(c)
        routed_pre = executor.route_skills(g, library)
        routed_post = executor.route_skills(g, edited)
        assert routed_pre == routed_post, "Content hot-edit MUST NOT change routing!"

        atoms_pre = executor.predict_atoms(g, library, routed_pre)
        atoms_post = executor.predict_atoms(g, edited, routed_post)
        is_target = (skill_id in routed_pre) and ((not trigger_cue) or (trigger_cue.lower() in g.text.lower()))
        if is_target:
            n_target += 1
            if int(atoms_post.get(skill_id, 0)) == int(expected_target_atom):
                n_obeyed += 1
        elif skill_id not in routed_pre:
            n_other += 1
            if library.routed_prompt_sha256(routed_pre) == edited.routed_prompt_sha256(routed_post):
                n_other_prompt_same += 1
            if atoms_pre != atoms_post:
                n_other_changed += 1

    return {
        "skill_id": skill_id,
        "skill_level_locality": loc,
        "n_target_cases": n_target,
        "obedience_rate": (n_obeyed / n_target) if n_target else 0.0,
        "n_non_routed_cases": n_other,
        "non_routed_prompt_byte_identity": (n_other_prompt_same / n_other) if n_other else 1.0,
        "non_routed_prediction_bleed": (n_other_changed / n_other) if n_other else 0.0,
    }
