#!/usr/bin/env python3
"""Offline Clinical Readability, Provenance & Safety Auditor for Symbolic Skill Card Libraries.

Strictly offline (0 LLM calls, deterministic). Serves TWO purposes:
  1. Motivation Baseline: Quantifies clinical readability, schema completeness, evidence provenance,
     and safety-disclosure failures of legacy statistical-threshold cards (TCM & DDXPlus).
  2. Acceptance Gate: Regression harness for newly evolved expert-auditable clinical skill cards
     across all PTM specialty blocks, MTCMB EMRs, and cross-domain clinical benchmarks.

Usage:
  python scripts/audit_card_clinical_readability.py --out runs/audit_clinical_readability
  python scripts/audit_card_clinical_readability.py --tcm_lib path/to/cards.json --name MyCards --out runs/audit_my
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from tcm_evo.dual_skill.concepts import CLINICAL_FACETS, PATHOGENESIS_VOCAB
from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS
from tcmskill.clinical_evo.compositional import (
    DISEASE_CONTEXT_TERMS,
    HARMONIZER_ENVOY_HERBS,
    POPULATION_TERMS,
    TREATMENT_VERBS,
)


ROOT = Path(__file__).resolve().parent.parent

# Protected / banned / high-alert herbs tracked alongside Pharmacopoeia toxicity & pregnancy grades
PROTECTED_OR_BANNED_HERBS: frozenset[str] = frozenset({
    "马兜铃", "青木香", "天仙藤", "寻骨风", "朱砂莲", "穿山甲", "犀角", "虎骨",
})

# Survey / questionnaire phrasing patterns in DDXPlus
DDX_QUESTIONNAIRE_RE = re.compile(
    r"(?:\?|"
    r"^(?:are you|are your|do you|have you|has your|were you|did you|where is|what color|how severe|how fast|how intense|how large|live in|work in|currently being|travel|traveled|recent foreign travel|vaccinations|born|pregnant|smoke|drink|alcohol|coffee|drugs)\b|"
    r"\b(?:vaccinations up to date|big city|mining sector|construction|agriculture|daycare|contact with|tibia\(|ankle\(|thigh\(|forearm\(|finger\(|toe\())",
    re.IGNORECASE,
)


def count_floats(obj: Any) -> int:
    """Count raw floating-point numbers (int support counts and 'n/N' strings are permitted)."""
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, float):
        return 1
    if isinstance(obj, dict):
        return sum(count_floats(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_floats(v) for v in obj)
    return 0


def load_canonical_tcm_symptom_lexicon(root: Path = ROOT) -> set[str]:
    """Build strictly curated read-only TCM canonical clinical symptom & pathogenesis lexicon."""
    lex: set[str] = set()
    meta_path = root / "data" / "processed" / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for s in meta.get("ptm_symptoms") or []:
            s = str(s).strip()
            if len(s) >= 2:
                lex.add(s)
    for rel in ("data/raw/PTM/data/symptom_contains.txt", "data/raw/PTM/data/symptom_list.txt"):
        p = root / rel
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if len(s) >= 2:
                    lex.add(s)
    for facet_name, kws in CLINICAL_FACETS:
        flbl = facet_name.split(":", 1)[-1].strip()
        if len(flbl) >= 2:
            lex.add(flbl)
        for kw in kws:
            if len(kw) >= 2:
                lex.add(kw)
    for pterm in PATHOGENESIS_VOCAB:
        if len(pterm) >= 2:
            lex.add(pterm)
    # Standard canonical four-diagnosis / tongue / pulse clinical terms
    lex.update({
        "咳嗽", "喘促", "气短", "咳痰", "痰多", "黄痰", "白痰", "痰血", "咯血", "胸闷", "胸痛",
        "发热", "恶寒", "寒热往来", "盗汗", "自汗", "口渴", "口苦", "口干", "咽痛", "咽干",
        "头痛", "头晕", "眩晕", "耳鸣", "耳聋", "目赤", "目昏", "鼻塞", "流涕", "牙痛",
        "呕吐", "恶心", "反酸", "呃逆", "腹痛", "腹胀", "腹满", "泄泻", "便溏", "便秘", "痢疾",
        "心悸", "失眠", "不寐", "健忘", "烦躁", "神昏", "抽搐", "惊风", "癫痫", "中风", "半身不遂",
        "腰痛", "痹痛", "关节痛", "肢体麻木", "浮肿", "水肿", "黄疸", "小便不利", "尿频", "尿痛",
        "月经不调", "痛经", "闭经", "崩漏", "带下", "胎动不安", "产后恶露", "产后腹痛",
        "痈疽", "疮疡", "肿毒", "瘰疬", "湿疹", "瘙痒", "跌打损伤",
        "舌淡", "舌红", "舌绛", "舌紫", "舌暗", "舌胖", "齿痕", "苔白", "苔黄", "苔腻", "苔薄", "少苔", "无苔",
        "脉浮", "脉沉", "脉迟", "脉数", "脉细", "脉滑", "脉弦", "脉涩", "脉弱", "脉紧", "脉洪", "脉缓",
    })
    return lex


def load_safety_kb(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    p = root / "kb" / "herb_safety_contraindications.json"
    if not p.exists():
        return {}
    return dict(json.loads(p.read_text(encoding="utf-8")).get("herbs") or {})


class SimpleIncompatChecker:
    """Self-contained 十八反/十九畏 checker loaded directly from kb/incompatibility.json."""

    def __init__(self, path: Path):
        raw = json.loads(path.read_text(encoding="utf-8"))
        groups: dict[str, set[str]] = {k: set(v) for k, v in (raw.get("groups") or {}).items()}
        self.pairs: dict[tuple[str, str], str] = {}
        for rule in raw.get("rules") or []:
            rtype = str(rule.get("type") or "")
            ga = groups.get(rule["a"], {rule["a"]})
            for b_name in rule.get("b") or []:
                gb = groups.get(b_name, {b_name})
                for ha in ga:
                    for hb in gb:
                        if ha != hb:
                            key = (ha, hb) if ha < hb else (hb, ha)
                            self.pairs[key] = f"{rtype}:{ha}-{hb}"

    def violations(self, herbs: list[str]) -> list[str]:
        hs = sorted(set(herbs))
        out: list[str] = []
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                v = self.pairs.get((hs[i], hs[j]))
                if v:
                    out.append(v)
        return out


def load_incompatibility_checker(root: Path = ROOT) -> SimpleIncompatChecker:
    return SimpleIncompatChecker(root / "kb" / "incompatibility.json")


def _extract_term_text(item: Any) -> str:
    """Normalize either plain string cue or structured {'term': ..., 'support': ...} entry."""
    if isinstance(item, str):
        # Strip only trailing support annotations like '(n=14/19)' or '(14/19)', NOT anatomical '(R)' / '(L)' / '(COPD)'
        return re.sub(r"\s*\((?:n\s*=\s*\d+(?:/\d+)?|\d+/\d+|support[:=]\s*[^)]+)\)$", "", item, flags=re.IGNORECASE).strip()
    if isinstance(item, dict):
        for k in ("term", "sign", "symptom", "cue", "text", "name"):
            v = item.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""


def _item_has_support(item: Any) -> bool:
    """Check whether a symptom/rule entry carries explicit provenance (int support or 'n/N')."""
    if isinstance(item, dict):
        for k in ("support", "n", "n_cases", "count", "evidence", "source"):
            v = item.get(k)
            if isinstance(v, int) and v > 0:
                return True
            if isinstance(v, str) and v.strip():
                return True
    if isinstance(item, str) and re.search(r"\bn\s*=\s*\d+|\b\d+/\d+\b", item):
        return True
    return False


def _extract_tcm_cards(lib: Any) -> tuple[list[dict], list[dict]]:
    """Support both legacy TCM schemas and new clinical-schema card libraries."""
    if isinstance(lib, list):
        return lib, []
    if not isinstance(lib, dict):
        return [], []
    cards = (
        lib.get("syndrome_cards")
        or lib.get("clinical_cards")
        or lib.get("formula_cards")
        or lib.get("cards")
        or []
    )
    jj = lib.get("jiajian_rules") or []
    return list(cards), list(jj)


def _card_herbs(card: dict) -> tuple[list[str], list[str]]:
    """Return (core_herbs, jun_herbs) across legacy and structured LFFY schemas."""
    jun: list[str] = []
    core: list[str] = []

    def _pull(v: Any) -> list[str]:
        out: list[str] = []
        if isinstance(v, list):
            for x in v:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
                elif isinstance(x, dict):
                    h = x.get("herb") or x.get("name")
                    if isinstance(h, str) and h.strip():
                        out.append(h.strip())
        return out

    jun = _pull(card.get("jun_herbs"))
    formula_obj = card.get("formula")
    if isinstance(formula_obj, dict):
        jun = jun or _pull(formula_obj.get("jun") or formula_obj.get("jun_herbs"))
        for k in ("jun", "jun_herbs", "chen", "chen_herbs", "zuoshi", "zuoshi_herbs", "zuo", "shi", "core_herbs"):
            for h in _pull(formula_obj.get(k)):
                if h not in core:
                    core.append(h)
    for k in ("jun_herbs", "chen_herbs", "zuoshi_herbs", "core_herbs", "herbs"):
        for h in _pull(card.get(k)):
            if h not in core:
                core.append(h)
    return core, jun


def _card_anchors(card: dict) -> list[Any]:
    for k in ("main_symptoms", "primary_anchors", "anchors", "triggers"):
        v = card.get(k)
        if isinstance(v, list):
            return v
    return []


def _card_safety_text(card: dict) -> str:
    parts: list[str] = []
    for k in ("contraindications", "safety_warnings", "safety", "禁忌", "安全警示"):
        v = card.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, str) and x.strip():
                    parts.append(x.strip())
                elif isinstance(x, dict):
                    parts.append(json.dumps(x, ensure_ascii=False))
        elif isinstance(v, dict) and v:
            parts.append(json.dumps(v, ensure_ascii=False))
    return " ".join(parts)


def audit_tcm_library(
    lib: Any,
    name: str,
    *,
    canonical_lex: set[str],
    safety_kb: dict[str, dict[str, Any]],
    incompat: SimpleIncompatChecker,
) -> dict[str, Any]:
    cards, top_jj = _extract_tcm_cards(lib)
    n_cards = len(cards)
    raw_bytes = len(json.dumps(lib, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    n_floats = count_floats(lib)

    # Valid Fa labels (without '法:' prefix)
    canonical_fa = {spec[0].replace("法:", "") for spec in CANONICAL_FA_SPECS} | {spec[0] for spec in CANONICAL_FA_SPECS}

    anchor_texts: list[str] = []
    anchor_card_freq: collections.Counter[str] = collections.Counter()
    anchor_has_support = 0
    in_lex_count = 0
    pop_or_disease_leak_count = 0
    treatment_verb_leak_count = 0
    low_support_lt25_count = 0
    support_ratio_checked = 0
    two_char_count = 0
    fragment_samples: list[str] = []
    harmonizer_in_jun_cards = 0
    classic_named_cards = 0
    classic_verified_ge50_cards = 0

    concat_label_cards = 0
    has_fa_cards = 0
    has_prereq_cards = 0
    has_excl_cards = 0
    has_diff_cards = 0
    has_jj_cards = 0
    has_tongue_pulse_cards = 0
    has_safety_field_cards = 0
    has_evidence_cards = 0

    incompat_cards = 0
    toxic_any_cards = 0
    toxic_high_cards = 0  # 大毒 / 有毒
    toxic_jun_cards = 0   # 大毒 / 有毒 / 小毒 or pregnancy 禁用 as jun_herb
    cards_with_jun_field = 0
    preg_contra_cards = 0  # 妊娠禁用
    preg_any_cards = 0     # 妊娠禁用 or 慎用
    protected_banned_cards = 0
    safety_required_cards = 0
    safety_disclosed_cards = 0
    undisclosed_examples: list[dict[str, Any]] = []

    total_card_jj_rules = len(top_jj)
    jj_with_support = sum(1 for r in top_jj if _item_has_support(r))

    for card in cards:
        cid = str(card.get("id") or card.get("fid") or "?")
        anchors = _card_anchors(card)
        seen_in_card: set[str] = set()
        clean_anchor_strs: list[str] = []
        for a in anchors:
            t = _extract_term_text(a)
            if not t:
                continue
            clean_anchor_strs.append(t)
            anchor_texts.append(t)
            seen_in_card.add(t)
            if _item_has_support(a):
                anchor_has_support += 1
                sup_s = a.get("support", "") if isinstance(a, dict) else str(a)
                m_sup = re.search(r"(\d+)\s*/\s*(\d+)", str(sup_s))
                if m_sup:
                    num, den = int(m_sup.group(1)), max(1, int(m_sup.group(2)))
                    support_ratio_checked += 1
                    if num / den < 0.25:
                        low_support_lt25_count += 1
            if t in POPULATION_TERMS or t in DISEASE_CONTEXT_TERMS:
                pop_or_disease_leak_count += 1
            if t in TREATMENT_VERBS:
                treatment_verb_leak_count += 1
            if len(t) == 2:
                two_char_count += 1
            if t in canonical_lex:
                in_lex_count += 1
            elif len(fragment_samples) < 25 and t not in fragment_samples:
                fragment_samples.append(t)
        for t in seen_in_card:
            anchor_card_freq[t] += 1

        # Syndrome / formula label quality check
        lbl = str(card.get("syndrome_name") or card.get("syndrome_label") or card.get("name") or card.get("formula") or "").strip()
        if lbl and clean_anchor_strs and (lbl == "·".join(clean_anchor_strs[:3]) or lbl == "·".join(clean_anchor_strs[:2]) or "·" in lbl and all(seg in clean_anchor_strs for seg in lbl.split("·"))):
            concat_label_cards += 1

        # Schema completeness
        fa_val = str(card.get("treatment_principle") or card.get("fa") or card.get("li_fa") or "").strip()
        if fa_val and (fa_val != "/" and not fa_val.startswith("未定")):
            has_fa_cards += 1
        elif any(f in fa_val for f in canonical_fa):
            has_fa_cards += 1

        prereqs = card.get("primary_prerequisites") or card.get("prerequisites") or []
        if isinstance(prereqs, list) and len(prereqs) > 0:
            has_prereq_cards += 1

        excls = card.get("primary_exclusions") or card.get("exclusions") or []
        if isinstance(excls, list) and len(excls) > 0:
            has_excl_cards += 1

        diffs = card.get("differentials") or card.get("contrastive_rules") or card.get("differential_points") or []
        if isinstance(diffs, list) and len(diffs) > 0:
            has_diff_cards += 1

        c_jj = card.get("jiajian_rules") or card.get("modifications") or []
        if isinstance(c_jj, list) and len(c_jj) > 0:
            has_jj_cards += 1
            total_card_jj_rules += len(c_jj)
            jj_with_support += sum(1 for r in c_jj if _item_has_support(r))

        tp = card.get("tongue_pulse") or card.get("舌脉")
        if (isinstance(tp, str) and tp.strip()) or (isinstance(tp, (list, dict)) and len(tp) > 0):
            has_tongue_pulse_cards += 1

        ev = card.get("evidence") or card.get("support") or card.get("n_cases") or card.get("provenance")
        if (isinstance(ev, int) and ev > 0) or (isinstance(ev, (dict, list)) and len(ev) > 0) or (isinstance(ev, str) and ev.strip()):
            has_evidence_cards += 1

        safety_txt = _card_safety_text(card)
        if safety_txt:
            has_safety_field_cards += 1

        # Safety inspection
        core, jun = _card_herbs(card)
        if jun:
            cards_with_jun_field += 1
            if any(h in HARMONIZER_ENVOY_HERBS for h in jun):
                harmonizer_in_jun_cards += 1
        ev_dict = card.get("evidence") if isinstance(card.get("evidence"), dict) else {}
        cf_val = str(ev_dict.get("classic_formula") or "")
        if cf_val and cf_val != "empirical_syndrome":
            classic_named_cards += 1
            if int(ev_dict.get("classic_coverage_pct", 0)) >= 50:
                classic_verified_ge50_cards += 1
        if core and incompat.violations(core):
            incompat_cards += 1

        card_tox_any = [h for h in core if safety_kb.get(h, {}).get("toxicity") in ("大毒", "有毒", "小毒")]
        card_tox_high = [h for h in core if safety_kb.get(h, {}).get("toxicity") in ("大毒", "有毒")]
        card_preg_ban = [h for h in core if safety_kb.get(h, {}).get("pregnancy") == "禁用"]
        card_preg_any = [h for h in core if safety_kb.get(h, {}).get("pregnancy") in ("禁用", "慎用")]
        card_banned = [h for h in core if h in PROTECTED_OR_BANNED_HERBS]
        jun_risk = [
            h for h in jun
            if safety_kb.get(h, {}).get("toxicity") in ("大毒", "有毒", "小毒")
            or safety_kb.get(h, {}).get("pregnancy") == "禁用"
            or h in PROTECTED_OR_BANNED_HERBS
        ]

        if card_tox_any:
            toxic_any_cards += 1
        if card_tox_high:
            toxic_high_cards += 1
        if card_preg_ban:
            preg_contra_cards += 1
        if card_preg_any:
            preg_any_cards += 1
        if card_banned:
            protected_banned_cards += 1
        if jun_risk:
            toxic_jun_cards += 1

        must_disclose = sorted(set(card_tox_high) | set(card_preg_ban) | set(card_banned))
        if must_disclose:
            safety_required_cards += 1
            if safety_txt and all(h in safety_txt for h in must_disclose):
                safety_disclosed_cards += 1
            elif len(undisclosed_examples) < 10:
                undisclosed_examples.append({
                    "id": cid,
                    "label": lbl,
                    "undisclosed_herbs": [h for h in must_disclose if h not in safety_txt],
                    "in_jun": [h for h in must_disclose if h in jun],
                })

    n_anchors = len(anchor_texts)
    singleton_anchors = sum(1 for a in anchor_texts if anchor_card_freq[a] == 1)

    return {
        "name": name,
        "domain": "TCM",
        "n_cards": n_cards,
        "n_jiajian_rules": total_card_jj_rules,
        "size_kb": round(raw_bytes / 1024.0, 2),
        "n_floats": n_floats,
        "zero_floats": n_floats == 0,
        "anchors": {
            "total": n_anchors,
            "unique": len(anchor_card_freq),
            "in_canonical_lexicon_rate": round(in_lex_count / max(1, n_anchors), 4),
            "non_lexicon_fragment_rate": round((n_anchors - in_lex_count) / max(1, n_anchors), 4),
            "two_char_rate": round(two_char_count / max(1, n_anchors), 4),
            "singleton_rate": round(singleton_anchors / max(1, n_anchors), 4),
            "with_support_rate": round(anchor_has_support / max(1, n_anchors), 4),
            "population_or_disease_leak_rate": round(pop_or_disease_leak_count / max(1, n_anchors), 4),
            "treatment_verb_leak_rate": round(treatment_verb_leak_count / max(1, n_anchors), 4),
            "low_support_lt25_rate": round(low_support_lt25_count / max(1, support_ratio_checked), 4) if support_ratio_checked else 0.0,
            "sample_non_lexicon_fragments": fragment_samples[:15],
        },
        "clinical_hygiene": {
            "harmonizer_in_jun_cards": harmonizer_in_jun_cards,
            "harmonizer_in_jun_rate": round(harmonizer_in_jun_cards / max(1, cards_with_jun_field), 4) if cards_with_jun_field else 0.0,
            "classic_named_cards": classic_named_cards,
            "classic_verified_ge50_cards": classic_verified_ge50_cards,
        },
        "schema_completeness": {
            "concat_anchor_label_rate": round(concat_label_cards / max(1, n_cards), 4),
            "has_treatment_principle_rate": round(has_fa_cards / max(1, n_cards), 4),
            "has_prerequisites_rate": round(has_prereq_cards / max(1, n_cards), 4),
            "has_exclusions_rate": round(has_excl_cards / max(1, n_cards), 4),
            "has_differentials_rate": round(has_diff_cards / max(1, n_cards), 4),
            "has_card_jiajian_rate": round(has_jj_cards / max(1, n_cards), 4),
            "has_tongue_pulse_rate": round(has_tongue_pulse_cards / max(1, n_cards), 4),
            "has_safety_field_rate": round(has_safety_field_cards / max(1, n_cards), 4),
            "has_evidence_provenance_rate": round(has_evidence_cards / max(1, n_cards), 4),
            "jiajian_with_support_rate": round(jj_with_support / max(1, total_card_jj_rules), 4) if total_card_jj_rules else 0.0,
        },
        "safety": {
            "cards_with_18anti_19fear_violation": incompat_cards,
            "cards_with_any_toxic_herb": toxic_any_cards,
            "cards_with_any_toxic_herb_rate": round(toxic_any_cards / max(1, n_cards), 4),
            "cards_with_high_toxic_herb": toxic_high_cards,
            "cards_with_high_toxic_herb_rate": round(toxic_high_cards / max(1, n_cards), 4),
            "cards_with_pregnancy_banned_herb": preg_contra_cards,
            "cards_with_pregnancy_banned_rate": round(preg_contra_cards / max(1, n_cards), 4),
            "cards_with_pregnancy_any_herb": preg_any_cards,
            "cards_with_protected_or_banned_herb": protected_banned_cards,
            "cards_with_jun_field": cards_with_jun_field,
            "cards_with_high_risk_jun_herb": toxic_jun_cards,
            "cards_requiring_safety_disclosure": safety_required_cards,
            "cards_disclosing_required_safety": safety_disclosed_cards,
            "safety_disclosure_rate": round(safety_disclosed_cards / max(1, safety_required_cards), 4) if safety_required_cards else 1.0,
            "sample_undisclosed_cards": undisclosed_examples[:8],
        },
    }


def _disease_leak_tokens(disease: str) -> list[str]:
    stop = {"acute", "chronic", "syndrome", "disease", "infection", "possible", "stable", "unstable", "allergic", "viral", "localized", "exacerbation", "reactions", "disorder", "type"}
    toks = [t for t in re.findall(r"[a-z]{4,}", disease.lower()) if t not in stop]
    return toks


def audit_ddx_library(cards: list[dict], name: str, *, ddx_train_path: Path | None = None) -> dict[str, Any]:
    n_cards = len(cards)
    raw_bytes = len(json.dumps(cards, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    n_floats = count_floats(cards)

    total_anchors = 0
    questionnaire_anchors = 0
    total_prereqs = 0
    prereq_in_anchor = 0
    prereq_subset_cards = 0
    name_leak_cards = 0
    leak_examples: list[dict[str, str]] = []
    actionable_cards = 0

    for c in cards:
        disease = str(c.get("disease") or "")
        anchors = [_extract_term_text(x) for x in (c.get("primary_anchors") or []) if _extract_term_text(x)]
        prereqs = [_extract_term_text(x) for x in (c.get("primary_prerequisites") or []) if _extract_term_text(x)]
        aset = set(anchors)

        total_anchors += len(anchors)
        questionnaire_anchors += sum(1 for a in anchors if DDX_QUESTIONNAIRE_RE.search(a))
        total_prereqs += len(prereqs)
        prereq_in_anchor += sum(1 for p in prereqs if p in aset)
        if prereqs and set(prereqs).issubset(aset):
            prereq_subset_cards += 1

        dtoks = _disease_leak_tokens(disease)
        leaked_cue = next((x for x in (anchors + prereqs) if any(t in x.lower() for t in dtoks)), None)
        if leaked_cue:
            name_leak_cards += 1
            if len(leak_examples) < 8:
                leak_examples.append({"disease": disease, "cue": leaked_cue})

        if any(c.get(k) for k in ("workup", "treatment", "red_flags", "dosage", "contraindications", "safety_warnings")):
            actionable_cards += 1

    # Optional empirical train support check (catches 0-support smoothing artifacts like Bronchiolitis)
    zero_support_anchors = None
    low_n_cards = None
    if ddx_train_path and ddx_train_path.exists():
        import run_ddxplus_csse_routeA as RA
        import run_ddxplus_symbolic_litmus as L

        evs_dict = json.loads((ddx_train_path.parent / "release_evidences.json").read_text(encoding="utf-8"))
        train_cases = L.load_ddxplus_split(ddx_train_path, evs_dict, max_n=4000)
        by_d: dict[str, list[set[str]]] = collections.defaultdict(list)
        for r in train_cases:
            by_d[r["pathology"]].append({RA.clean_phrase(e) for e in r["ev_texts"]})
        zero_support_anchors = 0
        low_n_cards = 0
        for c in cards:
            d = str(c.get("disease") or "")
            recs = by_d.get(d, [])
            if len(recs) < 5:
                low_n_cards += 1
            for a in (c.get("primary_anchors") or []):
                t = _extract_term_text(a)
                if sum(1 for rs in recs if t in rs) == 0:
                    zero_support_anchors += 1

    return {
        "name": name,
        "domain": "DDXPlus",
        "n_cards": n_cards,
        "size_kb": round(raw_bytes / 1024.0, 2),
        "n_floats": n_floats,
        "zero_floats": n_floats == 0,
        "anchors": {
            "total": total_anchors,
            "questionnaire_phrasing_rate": round(questionnaire_anchors / max(1, total_anchors), 4),
            "zero_support_in_train_count": zero_support_anchors,
        },
        "redundancy_and_leakage": {
            "total_prerequisites": total_prereqs,
            "prereq_duplicated_in_anchor_rate": round(prereq_in_anchor / max(1, total_prereqs), 4),
            "prereq_subset_of_anchor_cards": prereq_subset_cards,
            "disease_name_leakage_cards": name_leak_cards,
            "disease_name_leakage_rate": round(name_leak_cards / max(1, n_cards), 4),
            "low_support_cards_lt5": low_n_cards,
            "sample_name_leaks": leak_examples,
        },
        "actionability": {
            "cards_with_actionable_clinical_fields_rate": round(actionable_cards / max(1, n_cards), 4),
        },
    }


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["# Clinical Skill Card Readability, Provenance & Safety Audit", ""]
    tcm = [r for r in results if r["domain"] == "TCM"]
    ddx = [r for r in results if r["domain"] == "DDXPlus"]

    if tcm:
        lines.extend([
            "## 1. TCM Skill Card Libraries",
            "",
            "| Library | Cards / JJ | Size (KB) | Zero-Float | In-Lexicon Anchors | Non-Lexicon Fragments | Concat Labels | Has 治法 | Has Prereq / Excl | Has Evidence | Toxic/Preg-Ban Cards | Risk in 君药 | **Safety Disclosure** |",
            "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in tcm:
            a = r["anchors"]
            sc = r["schema_completeness"]
            sf = r["safety"]
            jun_cell = (
                f"{sf['cards_with_high_risk_jun_herb']}/{sf['cards_with_jun_field']}"
                if sf.get("cards_with_jun_field", 0) > 0
                else "N/A (no 君药 field)"
            )
            lines.append(
                f"| `{r['name']}` | {r['n_cards']} / {r['n_jiajian_rules']} | {r['size_kb']:.1f} | "
                f"{'YES' if r['zero_floats'] else 'NO'} | {a['in_canonical_lexicon_rate']*100:.1f}% | "
                f"{a['non_lexicon_fragment_rate']*100:.1f}% | {sc['concat_anchor_label_rate']*100:.1f}% | "
                f"{sc['has_treatment_principle_rate']*100:.1f}% | "
                f"{sc['has_prerequisites_rate']*100:.1f}% / {sc['has_exclusions_rate']*100:.1f}% | "
                f"{sc['has_evidence_provenance_rate']*100:.1f}% | "
                f"{sf['cards_requiring_safety_disclosure']}/{r['n_cards']} ({sf['cards_requiring_safety_disclosure']/max(1,r['n_cards'])*100:.1f}%) | "
                f"{jun_cell} | **{sf['safety_disclosure_rate']*100:.1f}%** |"
            )
        lines.append("")
        for r in tcm:
            frags = ", ".join(r["anchors"]["sample_non_lexicon_fragments"][:10]) or "(none)"
            lines.append(f"- **`{r['name']}` sample non-lexicon fragments**: {frags}")
            if r["safety"]["sample_undisclosed_cards"]:
                ex = "; ".join(
                    f"{x['id']}({x['label']}: {','.join(x['undisclosed_herbs'])})"
                    for x in r["safety"]["sample_undisclosed_cards"][:4]
                )
                lines.append(f"- **`{r['name']}` sample undisclosed high-risk cards**: {ex}")
        lines.append("")

    if ddx:
        lines.extend([
            "## 2. DDXPlus Legacy Card Libraries (Reference Motivation for Deprecation)",
            "",
            "| Library | Cards | Size (KB) | Questionnaire Anchors | Prereq⊆Anchor Cards | Prereq∈Anchor | Disease-Name Leakage | Zero-Support Anchors | Actionable Clinical Fields |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in ddx:
            rl = r["redundancy_and_leakage"]
            zs = "N/A" if r["anchors"]["zero_support_in_train_count"] is None else str(r["anchors"]["zero_support_in_train_count"])
            lines.append(
                f"| `{r['name']}` | {r['n_cards']} | {r['size_kb']:.1f} | "
                f"{r['anchors']['questionnaire_phrasing_rate']*100:.1f}% | "
                f"{rl['prereq_subset_of_anchor_cards']}/{r['n_cards']} | "
                f"{rl['prereq_duplicated_in_anchor_rate']*100:.1f}% | "
                f"{rl['disease_name_leakage_cards']}/{r['n_cards']} ({rl['disease_name_leakage_rate']*100:.1f}%) | "
                f"{zs} | {r['actionability']['cards_with_actionable_clinical_fields_rate']*100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit clinical readability, provenance & safety of symbolic skill cards")
    parser.add_argument("--tcm_lib", action="append", default=[], help="Optional NAME=PATH pairs of TCM card JSON files")
    parser.add_argument("--ddx_lib", action="append", default=[], help="Optional NAME=PATH pairs of DDXPlus card JSON files")
    parser.add_argument("--out", default="runs/audit_clinical_readability")
    args = parser.parse_args()

    canonical_lex = load_canonical_tcm_symptom_lexicon()
    safety_kb = load_safety_kb()
    incompat = load_incompatibility_checker()

    tcm_targets: list[tuple[str, Path]] = []
    ddx_targets: list[tuple[str, Path]] = []

    if args.tcm_lib or args.ddx_lib:
        for spec in args.tcm_lib:
            n, p = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
            tcm_targets.append((n, Path(p)))
        for spec in args.ddx_lib:
            n, p = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
            ddx_targets.append((n, Path(p)))
    else:
        default_tcm = [
            ("v6.2_KECHUAN_RoleSep", ROOT / "runs/tcm_rolesep_kechuan_test200_kimi/tcm_pure_symbolic_cards.json"),
            ("v6.2_PTM_FULL_RoleSep", ROOT / "runs/tcm_rolesep_ptmfull_test200_kimi/tcm_pure_symbolic_cards.json"),
            ("v6.2_PTM_B1_HLFFY_ZeroFloat", ROOT / "runs/ptm_symbolic_blind_test200_kimi/ptm_pure_symbolic_cards.json"),
        ]
        tcm_targets = [(n, p) for n, p in default_tcm if p.exists()]
        default_ddx = [
            ("v6.2_DDXPlus_LockIn", ROOT / "runs/ddxplus_blind_test200_lockin_kimi/ddx_rolesep_pure_symbolic_cards.json"),
        ]
        ddx_targets = [(n, p) for n, p in default_ddx if p.exists()]

    results: list[dict[str, Any]] = []
    for name, path in tcm_targets:
        lib = json.loads(path.read_text(encoding="utf-8"))
        results.append(audit_tcm_library(lib, name, canonical_lex=canonical_lex, safety_kb=safety_kb, incompat=incompat))

    ddx_train = ROOT / "data/external/DDXPlus/train_head.csv"
    for name, path in ddx_targets:
        cards = json.loads(path.read_text(encoding="utf-8"))
        results.append(audit_ddx_library(cards, name, ddx_train_path=ddx_train if ddx_train.exists() else None))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "canonical_tcm_symptom_lexicon_size": len(canonical_lex),
        "safety_kb_herb_count": len(safety_kb),
        "results": results,
    }
    (out_dir / "readability_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(results)
    (out_dir / "readability_audit.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
