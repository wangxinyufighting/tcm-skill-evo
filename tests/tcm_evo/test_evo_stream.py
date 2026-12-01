from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers import BAD, GOOD, GuardCase, cases, setup  # noqa: E402
from tcm_evo.data.dataset import RevealedHistory  # noqa: E402
from tcm_evo.engine.runner import StreamRunner  # noqa: E402
from tcm_evo.eval.baselines import METHODS  # noqa: E402
from tcm_evo.eval.evaluator import evaluate_frozen, export_blind_review  # noqa: E402
from tcm_evo.eval.paper import export_paper  # noqa: E402
from tcm_evo.io import canonical_json, read_json  # noqa: E402
from tcm_evo.llm.client import LLMTransportError  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402


def test_gold_reveal_guard_and_train_only(tmp_path):
    cfg, kb, llm = setup(["evolver.consolidate_every=2"])
    run = tmp_path / "run"
    guarded = [GuardCase(c, run / "rollouts") for c in cases(4)]
    runner = StreamRunner(cfg, kb, llm, guarded, run)
    result = runner.run()
    assert result["completed"] == 4 and all(case.reads == 1 for case in guarded)
    assert runner.graph.cards
    with pytest.raises(ValueError, match="only train"):
        StreamRunner(cfg, kb, llm, cases(1, "test"), tmp_path / "bad")


def test_counterfactual_saved_rollout_byte_identity(tmp_path):
    cfg, kb, llm = setup()
    original = cases(1)
    changed = copy.deepcopy(original)
    changed[0].herbs = BAD
    StreamRunner(cfg, kb, llm, original, tmp_path / "a").run()
    StreamRunner(cfg, kb, llm, changed, tmp_path / "b").run()
    assert (tmp_path / "a/rollouts/train_0.json").read_bytes() == (tmp_path / "b/rollouts/train_0.json").read_bytes()


@pytest.mark.parametrize("event", ["after_rollout", "after_evolution", "before_commit", "after_commit"])
def test_crash_resume_byte_equivalence(tmp_path, event):
    cfg, kb, llm = setup(["evolver.consolidate_every=2"])
    data = cases(6)
    full, partial = tmp_path / "full", tmp_path / "partial"
    StreamRunner(cfg, kb, llm, data, full).run()

    def interrupt(name, case, runner):
        if name == event and case.cid == "train_2":
            raise KeyboardInterrupt("simulated crash")

    runner = StreamRunner(cfg, kb, llm, data, partial, hook=interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    # Simulate a projection write from the abandoned transaction: state remains authoritative.
    (partial / "library.json").write_text('{"corrupt_projection":true}')
    resumed = StreamRunner(cfg, kb, llm, data, partial)
    resumed.run()
    for name in ("library.json", "state.json", "metrics.json"):
        assert (full / name).read_bytes() == (partial / name).read_bytes(), name


def test_resume_incremental_stop_and_protocol_lock(tmp_path):
    cfg, kb, llm = setup()
    runner = StreamRunner(cfg, kb, llm, cases(4), tmp_path / "run")
    assert runner.run(stop_after=2)["completed"] == 2
    assert runner.run()["completed"] == 4
    cfg.explorer.n_paths = 8
    with pytest.raises(ValueError, match="changed"):
        StreamRunner(cfg, kb, llm, cases(4), tmp_path / "run")


@pytest.mark.parametrize("task", ["prescribe", "evolve", "consolidate"])
def test_transport_failure_never_scored_or_committed(tmp_path, task):
    cfg, kb, llm = setup(["evolver.consolidate_every=2"])
    data = cases(4)
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    StreamRunner(cfg, kb, llm, data, full).run()
    handler = getattr(llm, f"_h_{task}")
    failed = False

    def fail_once(payload, key):
        nonlocal failed
        if not failed:
            failed = True
            raise LLMTransportError("simulated transport outage")
        return handler(payload, key)

    setattr(llm, f"_h_{task}", fail_once)
    runner = StreamRunner(cfg, kb, llm, data, interrupted)
    with pytest.raises(LLMTransportError):
        runner.run()
    assert runner.state["next_index"] == (1 if task == "consolidate" else 0)
    runner.run()
    assert (full / "state.json").read_bytes() == (interrupted / "state.json").read_bytes()


def test_completed_invalid_schema_scores_zero_not_transport_error(tmp_path):
    cfg, kb, llm = setup()
    llm._h_prescribe = lambda payload, key: {"herbs": []}
    runner = StreamRunner(cfg, kb, llm, cases(2), tmp_path)
    result = runner.run()
    assert result["completed"] == 2
    assert result["summary"]["all"]["f1@1"] == 0
    assert result["summary"]["all"]["invalid_rate"] == 1
    assert not runner.graph.cards


def test_frozen_evaluation_immutable_stratified_and_blind_export(tmp_path):
    cfg, kb, llm = setup()
    runner = StreamRunner(cfg, kb, llm, cases(4), tmp_path / "train")
    runner.run()
    evaluation = cases(2, "test")
    for case in evaluation:
        case.text += "未见新病例"
        case.strata = ["test_unseen", "test_rich"]
    evaluation[1].text = evaluation[0].text
    evaluation[1].herbs = BAD
    evaluation[1].strata = ["test_unseen", "test_ambiguous"]
    before = canonical_json({"graph": runner.graph.to_dict(), "history": runner.history.to_list()})
    guarded = [GuardCase(c, tmp_path / "eval/rollouts") for c in evaluation]
    result = evaluate_frozen(cfg, kb, llm, runner.graph, runner.history, guarded, tmp_path / "eval")
    assert result["summary"]["all"]["n"] == 2
    assert result["summary"]["test_ambiguous"]["n"] == 1
    assert all(row["metrics"]["multi_ref_f1"] >= row["metrics"]["f1@1"] for row in result["cases"])
    assert before == canonical_json({"graph": runner.graph.to_dict(), "history": runner.history.to_list()})
    assert all(c.reads == 1 for c in guarded)
    export_blind_review(runner.graph, tmp_path / "blind")
    assert (tmp_path / "blind/private_key.json").exists()
    forms = read_json(tmp_path / "blind/blind_cards.json")
    assert "sid" not in canonical_json(forms) and "stats" not in canonical_json(forms)
    export_paper([str(tmp_path / "eval")], tmp_path / "paper", train_runs=[str(tmp_path / "train")])
    assert (tmp_path / "paper/main_all.tex").exists() and (tmp_path / "paper/diversity.png").exists()
    assert "MOCK" in (tmp_path / "paper/main_all.tex").read_text()


def test_frozen_rejects_training_text_and_transport_has_no_result(tmp_path):
    cfg, kb, llm = setup()
    history = RevealedHistory()
    history.add(cases(1)[0], GOOD, revealed=True)
    with pytest.raises(ValueError, match="leaks"):
        evaluate_frozen(cfg, kb, llm, SkillGraph(), history, cases(1, "test"), tmp_path / "leak")
    case = cases(1, "test")[0]
    case.text = "咳嗽恶寒不同病例"

    def failure(data, key):
        raise LLMTransportError("failure")

    llm._h_prescribe = failure
    with pytest.raises(LLMTransportError):
        evaluate_frozen(cfg, kb, llm, SkillGraph(), history, [case], tmp_path / "failed")
    assert not (tmp_path / "failed/results.json").exists()


def test_periodic_validation_resumes_and_never_updates_stats(tmp_path):
    cfg, kb, llm = setup(["evaluation.val_every=2"])
    val = cases(1, "val")
    val[0].text += "专用验证集"
    runner = StreamRunner(cfg, kb, llm, cases(3), tmp_path, val_cases=val)
    runner.run()
    assert (tmp_path / "validation/step_000000/results.json").exists()
    assert (tmp_path / "validation/step_000002/results.json").exists()
    assert all(row["split"] == "train" for row in runner.history.to_list())
    before = (tmp_path / "state.json").read_bytes()
    runner.run()
    assert (tmp_path / "state.json").read_bytes() == before


def test_runner_owns_immutable_configuration_snapshot(tmp_path):
    cfg, kb, llm = setup()
    runner = StreamRunner(cfg, kb, llm, cases(1), tmp_path)
    cfg.explorer.n_paths = 8
    cfg.llm.model = "mutated-model"
    runner.run()
    assert len(read_json(tmp_path / "rollouts/train_0.json")["candidates"]) == 6
    assert runner.cfg.llm.model != "mutated-model" and llm.cfg.model != "mutated-model"


@pytest.mark.parametrize("method", sorted(METHODS - {"kd_cse"}))
def test_baseline_training_resume_and_no_skill_graph(tmp_path, method):
    cfg, kb, llm = setup([f"method={method}"])
    data = cases(3)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    StreamRunner(cfg, kb, llm, data, full).run()
    runner = StreamRunner(cfg, kb, llm, data, resumed)
    runner.run(stop_after=1)
    runner.run()
    assert not runner.graph.cards
    assert (full / "state.json").read_bytes() == (resumed / "state.json").read_bytes()
    if method in {"reflexion", "expel"}:
        assert runner.baseline.rules
