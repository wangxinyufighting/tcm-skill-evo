from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_evo.config import component_manifest, load_config, protocol_signature  # noqa: E402
from tcm_evo.data.dataset import RevealedHistory, text_key  # noqa: E402
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker  # noqa: E402
from tcm_evo.engine.explorer import Explorer  # noqa: E402
from tcm_evo.eval.evaluator import evaluate_frozen  # noqa: E402
from tcm_evo.kb.store import TCMKnowledgeBase  # noqa: E402
from tcm_evo.llm.mock import MockLLM  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.types import Case, Prescription, SkillCard  # noqa: E402

FORBIDDEN_PROMPT_STRINGS = (
    "traceable_skill_evidence",
    "corpus_skill_hints",
    "经典方骨原型卡",
    "外部权威参考方",
)


def _mini_kb() -> TCMKnowledgeBase:
    vocab = ["麻黄", "石膏", "杏仁", "甘草", "半夏", "陈皮", "茯苓", "桂枝"]
    lex = HerbLexicon(vocab, {})
    return TCMKnowledgeBase(
        lex,
        IncompatibilityChecker({}, lex),
        herb_symptoms={"麻黄": ["喘", "咳嗽"], "石膏": ["发热", "口渴"], "半夏": ["痰多", "咳嗽"]},
    )


def test_pure_skill_yaml_loads_and_manifest_matches() -> None:
    cfg = load_config(ROOT / "configs/pure_skill.yaml")
    manifest = component_manifest(cfg)
    assert manifest["pure_skill"] is True
    assert manifest["use_skillgraph"] is True
    assert manifest["use_rulebook"] is False
    assert manifest["w_rulebook"] == 0.0
    assert manifest["use_frozen_semantic"] is False
    assert manifest["external_kb_path"] is None
    assert manifest["use_corpus_prior"] is False
    assert manifest["use_neural_prior"] is False
    assert manifest["w_prior"] == 0.0
    assert manifest["use_panel"] is False
    assert manifest["use_case_rag"] is False
    assert manifest["use_hyde"] is False
    assert manifest["eval_n_paths"] == 2
    assert manifest["kg_dir"] == "kb/tcm_kg_clean"
    proto = protocol_signature(cfg, {})
    assert proto["component_manifest"] == manifest


@pytest.mark.parametrize(
    "bad_override",
    [
        "explorer.use_rulebook=true",
        "explorer.w_rulebook=0.25",
        "kb.use_frozen_semantic=true",
        "kb.external_kb_path=data/external_kb/clean_ext_kb.json",
        "explorer.use_corpus_prior=true",
        "explorer.use_neural_prior=true",
        "explorer.w_prior=0.5",
        "explorer.use_panel=true",
        "explorer.use_case_rag=true",
        "explorer.use_hyde=true",
        "explorer.use_skillgraph=false",
    ],
)
def test_pure_skill_config_guard_rejects_nonpure_overrides(bad_override: str) -> None:
    """Acceptance check A5: enabling ANY non-pure component alongside pure_skill=true must immediately raise."""
    with pytest.raises(ValueError, match="pure_skill config violation"):
        load_config(ROOT / "configs/pure_skill.yaml", [bad_override])


def test_pure_skill_runtime_object_and_fusion_guards(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs/pure_skill.yaml")
    kb = _mini_kb()
    llm = MockLLM(cfg.llm)

    # Non-None rulebook or prior must raise immediately
    with pytest.raises(ValueError, match="pure_skill runtime violation"):
        Explorer(cfg, kb, llm, rulebook=object())
    with pytest.raises(ValueError, match="pure_skill runtime violation"):
        Explorer(cfg, kb, llm, prior=object())
    with pytest.raises(ValueError, match="pure_skill runtime violation"):
        evaluate_frozen(
            cfg, kb, llm, SkillGraph(), RevealedHistory(),
            [Case("v1", "发热咳喘", ["麻黄", "石膏"], "val", text_key("发热咳喘"))],
            tmp_path / "bad_eval", rulebook=object(),
        )

    # Non-None external_kb or available semantic encoder on kb must raise immediately
    kb_ext = _mini_kb()
    kb_ext.external_kb = object()
    with pytest.raises(ValueError, match="pure_skill runtime violation"):
        Explorer(cfg, kb_ext, llm)

    class _AvailSem:
        available = True

    kb_sem = _mini_kb()
    kb_sem.semantic = _AvailSem()
    with pytest.raises(ValueError, match="pure_skill runtime violation"):
        Explorer(cfg, kb_sem, llm)

    # Traceable fusion path must raise under pure_skill=true
    exp = Explorer(cfg, kb, llm)
    c = Case("v1", "发热咳喘", ["麻黄", "石膏"], "val", text_key("发热咳喘"))
    with pytest.raises(ValueError, match="pure_skill forbids traceable_mode"):
        exp._synthesize_consensus(
            c, [Prescription("S0", ["麻黄"]), Prescription("S_classic", ["石膏"])],
            "S_classic", SkillGraph(), [], [], [], eval_mode=True, traceable_mode=True,
        )


def test_pure_skill_eval_artifacts_slots_prompts_and_blindness(tmp_path: Path) -> None:
    """Covers A1 (no rulebook/npz), A2 (protocol manifest), A3 (clean prompts), A4 (only S0 + S_classic), blindness."""
    cfg = load_config(ROOT / "configs/pure_skill.yaml")
    kb = _mini_kb()
    llm = MockLLM(cfg.llm)
    graph = SkillGraph()
    graph.add(SkillCard(
        sid="", trigger=["发热", "咳喘"], syndrome="邪热壅肺", principle="清肺平喘", formula="麻杏石甘汤",
        reasoning="肺热壅盛则发热咳喘口渴", core_herbs=["麻黄", "石膏", "杏仁", "甘草"],
        core_roles={"麻黄": "宣肺", "石膏": "清热", "杏仁": "降气", "甘草": "调和"},
        modifications=[], pitfalls=["勿用温燥"], evidence=["tr1", "tr2"],
    ))
    c1 = Case("va1", "发热咳喘口渴", ["麻黄", "石膏", "杏仁", "甘草"], "val", text_key("发热咳喘口渴"))
    c2 = Case("va1", "发热咳喘口渴", ["半夏", "陈皮", "茯苓"], "val", text_key("发热咳喘口渴"))

    out1 = tmp_path / "eval_pure"
    res = evaluate_frozen(cfg, kb, llm, graph, RevealedHistory(), [c1], out1)
    assert res["summary"]["all"]["n"] == 1

    # A1: zero rulebook / npz artifacts
    names = [p.name for p in out1.iterdir()]
    assert not any("rulebook" in n or n.endswith(".npz") for n in names)

    # A2: protocol.json component_manifest matches pure_skill
    proto = json.loads((out1 / "protocol.json").read_text(encoding="utf-8"))
    assert proto["config"]["explorer"]["use_rulebook"] is False
    assert proto["component_manifest"]["pure_skill"] is True
    assert proto["component_manifest"]["external_kb_path"] is None

    # A3: no forbidden prompt strings anywhere in rollouts/*.json
    ro_text = (out1 / "rollouts" / "va1.json").read_text(encoding="utf-8")
    for bad in FORBIDDEN_PROMPT_STRINGS:
        assert bad not in ro_text

    # A4: slots are strictly ["S0", "S_classic"], final submission is S_classic, no SYN
    ro = json.loads(ro_text)
    assert [s["id"] for s in ro["plan"]["slots"]] == ["S0", "S_classic"]
    assert ro["selected"][0] == "S_classic"
    assert "SYN" not in {c["slot_id"] for c in ro["candidates"]}

    # Gold-label blindness counterfactual check
    exp = Explorer(cfg, kb, llm)
    r1 = exp.explore(c1, graph, RevealedHistory(), eval_mode=True)
    r2 = exp.explore(c2, graph, RevealedHistory(), eval_mode=True)
    assert r1["prompts"] == r2["prompts"]
    assert r1["candidates"] == r2["candidates"]
