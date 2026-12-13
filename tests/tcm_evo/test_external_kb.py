from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tcm_evo.config import load_config  # noqa: E402
from tcm_evo.data.dataset import RevealedHistory  # noqa: E402
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker  # noqa: E402
from tcm_evo.engine.explorer import Explorer  # noqa: E402
from tcm_evo.kb.external import ExternalTCMKB  # noqa: E402
from tcm_evo.kb.store import TCMKnowledgeBase  # noqa: E402
from tcm_evo.llm.mock import MockLLM  # noqa: E402
from tcm_evo.skill.graph import SkillGraph  # noqa: E402
from tcm_evo.skill.rulebook import TCMRuleBook  # noqa: E402
from tcm_evo.types import Case  # noqa: E402


def _synthetic_ext_data() -> dict:
    return {
        "version": 2,
        "sources": ["textbook_fangjixue", "gb_t_16751_2"],
        "ultra_formulas": [
            {
                "source": "textbook_fangjixue",
                "name": "麻杏石甘汤",
                "indication": "外感风热 邪热壅肺 汗出而喘 口渴 脉数",
                "rationale": "麻黄宣肺平喘，石膏清泻肺热，杏仁降气止咳，甘草和中。",
                "herbs": ["麻黄", "石膏", "杏仁", "甘草"],
                "jun_herbs": ["麻黄", "石膏"],
                "chen_herbs": ["杏仁"],
            },
            {
                "source": "tcm_mkg",
                "name": "二陈丸",
                "indication": "痰湿停滞 咳嗽痰多 胸脘胀闷 恶心呕吐",
                "rationale": "半夏燥湿化痰，陈皮理气燥湿，茯苓健脾渗湿。",
                "herbs": ["半夏", "陈皮", "茯苓", "甘草"],
                "jun_herbs": ["半夏"],
                "chen_herbs": ["陈皮"],
            },
        ],
        "strict_formulas": [
            {
                "source": "textbook_fangjixue",
                "name": "小青龙汤",
                "indication": "外寒里饮 恶寒发热 无汗 咳喘 痰清稀",
                "rationale": "解表散寒，温肺化饮。",
                "herbs": ["麻黄", "桂枝", "干姜", "细辛", "半夏", "五味子", "甘草"],
                "jun_herbs": ["麻黄", "桂枝"],
                "chen_herbs": ["干姜", "细辛"],
            },
        ],
        "herb_monographs": {
            "麻黄": "辛微苦温，发汗解表，宣肺平喘，用于风寒感冒、咳喘气急。",
            "石膏": "辛甘大寒，清热泻火，除烦止渴，用于肺热喘咳、壮热烦渴。",
            "半夏": "辛温，燥湿化痰，降逆止呕，用于湿痰寒痰、咳嗽痰多。",
        },
        "classical_pairs": [
            {"h1": "麻黄", "h2": "石膏", "desc": "辛温配大寒，宣肺平喘兼清肺热。"},
            {"h1": "半夏", "h2": "陈皮", "desc": "燥湿化痰理气，治湿痰咳嗽。"},
        ],
        "gb_diseases": [
            {"name": "哮病", "desc": "因宿痰伏肺，复感外邪所致，临床以发作性喉中哮鸣有声、呼吸困难为特征。"},
            {"name": "咳嗽", "desc": "因外邪犯肺或脏腑功能失调，肺失宣降，临床以咳嗽、咯痰为主要表现。"},
        ],
        "gb_syndromes": [
            {"name": "邪热壅肺证", "desc": "因热邪壅滞于肺，肺失宣降所致，临床以发热、咳喘气急、口渴、黄痰为特征。"},
            {"name": "痰湿蕴肺证", "desc": "因痰湿停聚于肺，临床以咳嗽痰多白黏、胸脘胀闷、苔白腻为特征。"},
        ],
        "tcm_mkg_terms": ["邪热壅肺", "痰湿蕴肺", "宣肺平喘", "燥湿化痰"],
    }


def _make_kb(tmp_path: Path) -> TCMKnowledgeBase:
    ext_path = tmp_path / "ext_kb.json"
    ext_path.write_text(json.dumps(_synthetic_ext_data(), ensure_ascii=False), encoding="utf-8")
    ext_kb = ExternalTCMKB.load(ext_path, clean_mode="ultra")
    vocab = ["麻黄", "石膏", "杏仁", "甘草", "半夏", "陈皮", "茯苓", "桂枝", "干姜", "细辛", "五味子"]
    lex = HerbLexicon(vocab, {})
    safety = IncompatibilityChecker({}, lex)
    return TCMKnowledgeBase(
        lex, safety,
        herb_symptoms={"麻黄": ["喘", "咳嗽"], "石膏": ["发热", "口渴"], "半夏": ["痰多", "咳嗽"]},
        external_kb=ext_kb,
    )


def test_external_kb_disjoint_and_retrieval(tmp_path: Path) -> None:
    kb = _make_kb(tmp_path)
    ext = kb.external_kb
    assert ext is not None
    # Expanded ontology includes GB/T 16751 and TCM-MKG terms
    assert "邪热壅肺" in kb._kg_ont_vocab
    assert "痰湿蕴肺" in kb._kg_ont_vocab

    # GB matching & Jun-Chen formula scoring
    gb = ext.match_gb("发热咳喘气急口渴黄痰", limit=2)
    assert gb and gb[0]["name"] == "邪热壅肺证"
    fm = ext.match_formulas("外感风热 邪热壅肺 汗出而喘 口渴", prompt_limit=2)
    assert fm["readable_formulas"] and fm["readable_formulas"][0]["name"] == "麻杏石甘汤"
    assert "君:麻黄、石膏" in fm["readable_formulas"][0]["jun_chen"]
    # Jun herbs rank at the top
    top_herbs = list(fm["scores"])[:2]
    assert set(top_herbs) == {"麻黄", "石膏"}

    # Classical pairs lookup
    pairs = ext.classical_pairs_for(["麻黄", "石膏", "杏仁"], limit=2)
    assert any("麻黄配石膏" in p for p in pairs)

    # Disjointness guard catches exact text_key match and passes clean cases
    clean_case = Case(cid="va1", split="val", text="风热犯肺 咽痛咳嗽", herbs=["麻黄"])
    ext.assert_disjoint([clean_case])
    leaked_case = Case(cid="va2", split="val", text="外感风热 邪热壅肺 汗出而喘 口渴 脉数", herbs=["麻黄"])
    with pytest.raises(ValueError, match="ExternalTCMKB"):
        ext.assert_disjoint([leaked_case])


def test_rulebook_v5_pure_symbolic_no_ridge_no_npz_and_blindness(tmp_path: Path) -> None:
    import ast
    import inspect
    import tcm_evo.skill.rulebook as rb_mod

    # IRON RULE #2: Zero Ridge, zero kernel matrix, zero .npz binaries in rulebook.py!
    src = inspect.getsource(rb_mod)
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert not (imports & {"sklearn", "scipy", "numpy"})
    assert "savez" not in src and "kernel.npz" not in src

    kb = _make_kb(tmp_path)
    train_cases = []
    for i in range(60):
        train_cases.append(Case(cid=f"tr_a{i}", split="train", text=f"邪热壅肺 发热咳喘气急口渴 第{i}",
                                herbs=["麻黄", "石膏", "杏仁", "甘草"]))
        train_cases.append(Case(cid=f"tr_b{i}", split="train", text=f"痰湿蕴肺 咳嗽痰多胸脘胀闷 第{i}",
                                herbs=["半夏", "陈皮", "茯苓", "甘草"]))
    rb = TCMRuleBook().fit(train_cases, kb)
    assert rb.fitted and rb.rules and rb.n_train == 120
    rb_path = tmp_path / "rulebook.json"
    rb.save(rb_path)
    assert rb_path.exists()
    assert not (tmp_path / "rulebook.kernel.npz").exists()
    rb2 = TCMRuleBook.load(rb_path)
    assert rb2.signature == rb.signature

    m1 = rb.match("发热咳喘气急口渴", kb)
    m2 = rb2.match("发热咳喘气急口渴", kb)
    assert m1["scores"] == m2["scores"]
    assert set(list(m1["scores"])[:3]) <= {"麻黄", "石膏", "杏仁", "甘草"}
    assert m1["readable_rules"] and m1["traceable_evidence"]

    # Explorer uses S_ext_formula + S_rule slots and is strictly gold-label blind
    cfg = load_config(None, [
        "llm.provider=mock", "explorer.eval_n_paths=4", "explorer.consensus_synthesis=true",
        "explorer.use_rulebook=true", "explorer.w_rulebook=0.55",
    ])
    exp = Explorer(cfg, kb, MockLLM(cfg.llm), rulebook=rb2)
    c1 = Case(cid="te1", split="test", text="发热咳喘气急口渴", herbs=["麻黄", "石膏"])
    c2 = Case(cid="te1", split="test", text="发热咳喘气急口渴", herbs=["半夏", "陈皮"])
    r1 = exp.explore(c1, SkillGraph(), RevealedHistory(), eval_mode=True)
    r2 = exp.explore(c2, SkillGraph(), RevealedHistory(), eval_mode=True)
    slot_ids = [cand["slot_id"] for cand in r1["candidates"]]
    assert "S0" in slot_ids and "S_ext_formula" in slot_ids and "S_rule" in slot_ids
    assert r1["prompts"] == r2["prompts"]
    assert r1["candidates"] == r2["candidates"]


class _FakeFrozenEncoder:
    """Deterministic zero-network stub implementing FrozenSemanticEncoder interface for offline tests."""

    available = True

    def signature(self) -> str:
        return "fake_sem_v1"

    @staticmethod
    def _vec(text: str):
        import numpy as np

        v = np.zeros(16, dtype=np.float32)
        for ch in text:
            v[ord(ch) % 16] += 1.0
        nrm = float(np.linalg.norm(v))
        return (v / nrm) if nrm > 0 else v

    def encode_batch(self, texts: list[str], *, which: str = "qwen", cache_tag: str | None = None):
        import numpy as np

        return np.vstack([self._vec(f"{which}:{t}") for t in texts]).astype(np.float32)

    def encode_one(self, text: str, *, which: str = "qwen"):
        return self._vec(f"{which}:{text}")

    def encode_texts_for_graph(self, texts: list[str]):
        return self.encode_batch(texts, which="qwen")


def test_v8_negation_pure_skillgraph_ablation_and_panel_blindness(tmp_path: Path) -> None:
    from tcm_evo.types import SkillCard

    ext_path = tmp_path / "ext_kb.json"
    ext_path.write_text(json.dumps(_synthetic_ext_data(), ensure_ascii=False), encoding="utf-8")
    sem = _FakeFrozenEncoder()
    ext_kb = ExternalTCMKB.load(ext_path, clean_mode="ultra", semantic_encoder=sem)
    vocab = ["麻黄", "石膏", "杏仁", "甘草", "半夏", "陈皮", "茯苓", "桂枝", "干姜", "细辛", "五味子"]
    lex = HerbLexicon(vocab, {})
    kb = TCMKnowledgeBase(
        lex, IncompatibilityChecker({}, lex),
        herb_symptoms={"麻黄": ["喘", "咳嗽"], "石膏": ["发热", "口渴"], "半夏": ["痰多", "咳嗽"]},
        external_kb=ext_kb, semantic_encoder=sem,
    )

    # Negation guard & classical synonym bridge in pure symbolic extract_triggers
    cues, terms, _, _ = TCMRuleBook.extract_triggers("咳逆无汗，口不渴", kb)
    assert "否:无汗" in terms and "元:汗" not in terms
    assert "否:不渴" in terms and "元:渴" not in terms
    assert "咳嗽" in cues

    # Pure SkillGraph ablation (NO ExternalKB, NO RuleBook) synthesizes traceable evidence purely from SkillGraph!
    kb_no_ext = TCMKnowledgeBase(
        lex, IncompatibilityChecker({}, lex),
        herb_symptoms={"麻黄": ["喘", "咳嗽"], "石膏": ["发热", "口渴"], "半夏": ["痰多", "咳嗽"]},
        external_kb=None, semantic_encoder=sem,
    )
    graph = SkillGraph()
    graph.add(SkillCard(
        sid="", trigger=["发热", "咳喘"], syndrome="邪热壅肺", principle="清肺平喘", formula="麻杏石甘汤",
        reasoning="肺热壅盛则发热咳喘口渴", core_herbs=["麻黄", "石膏", "杏仁", "甘草"],
        core_roles={"麻黄": "宣肺", "石膏": "清热", "杏仁": "降气", "甘草": "调和"},
        modifications=[{"condition": "口渴", "add": ["五味子"], "remove": [], "evidence": ["tr1"]}],
        pitfalls=["切忌误用温燥"], evidence=["tr1", "tr2"],
    ))
    cfg_sg = load_config(None, [
        "llm.provider=mock", "explorer.eval_n_paths=4", "explorer.consensus_synthesis=true",
        "explorer.use_skillgraph=true", "explorer.use_rulebook=false", "explorer.w_rulebook=0.55",
    ])
    exp_sg = Explorer(cfg_sg, kb_no_ext, MockLLM(cfg_sg.llm), rulebook=None)
    c1 = Case(cid="te1", split="test", text="发热咳喘气急口渴", herbs=["麻黄", "石膏"])
    c2 = Case(cid="te1", split="test", text="发热咳喘气急口渴", herbs=["半夏", "陈皮"])
    r1 = exp_sg.explore(c1, graph, RevealedHistory(), eval_mode=True)
    r2 = exp_sg.explore(c2, graph, RevealedHistory(), eval_mode=True)
    slot_ids = [cand["slot_id"] for cand in r1["candidates"]]
    assert "S_rule" in slot_ids and "S_skill" in slot_ids and "SYN" in slot_ids
    assert r1["prompts"] == r2["prompts"]
    assert r1["candidates"] == r2["candidates"]

    # Ablation with use_skillgraph=false excludes all SkillGraph cards cleanly
    cfg_nosg = load_config(None, [
        "llm.provider=mock", "explorer.eval_n_paths=4", "explorer.consensus_synthesis=true",
        "explorer.use_skillgraph=false", "explorer.use_rulebook=false", "explorer.use_panel=true",
    ])
    exp_nosg = Explorer(cfg_nosg, kb, MockLLM(cfg_nosg.llm), rulebook=None)
    r3 = exp_nosg.explore(c1, graph, RevealedHistory(), eval_mode=True)
    assert "S_panel" in [cand["slot_id"] for cand in r3["candidates"]]
    assert not r3["plan"]["doctrine_ids"] and not r3["plan"]["herb_rule_ids"]


def test_external_kb_full_upper_bound_mode(tmp_path: Path) -> None:
    data = _synthetic_ext_data()
    data["full_formulas"] = list(data["ultra_formulas"]) + [
        {
            "source": "shanghanlun",
            "name": "麻黄汤",
            "indication": "太阳病头痛发热恶风无汗而喘",
            "rationale": "麻黄为君，桂枝为臣，杏仁为佐，甘草为使",
            "caution": "",
            "herbs": ["麻黄", "桂枝", "杏仁", "甘草"],
            "jun_herbs": ["麻黄"],
            "chen_herbs": ["桂枝"],
        }
    ]
    p = tmp_path / "ext_kb_modes.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    kb_ultra = ExternalTCMKB.load(p, clean_mode="ultra")
    kb_full = ExternalTCMKB.load(p, clean_mode="full")
    assert len(kb_full.formulas) == len(kb_ultra.formulas) + 1
    assert kb_full.signature() != kb_ultra.signature()
    overlap_case = Case(cid="te_ov", split="test", text="太阳病头痛发热恶风无汗而喘", herbs=["麻黄", "桂枝"])
    # Ultra/strict enforce disjointness; full upper-bound intentionally keeps unfiltered classics.
    kb_ultra.assert_disjoint([overlap_case])
    kb_full.assert_disjoint([overlap_case])
    # Verify ultra STILL blocks exact overlap if leaked into ultra_formulas
    data["ultra_formulas"].append(data["full_formulas"][-1])
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    kb_bad_ultra = ExternalTCMKB.load(p, clean_mode="ultra")
    with pytest.raises(ValueError, match="exact indication text_key"):
        kb_bad_ultra.assert_disjoint([overlap_case])
    cfg = load_config(None, ["kb.external_clean_mode=full"])
    assert cfg.kb.external_clean_mode == "full"
