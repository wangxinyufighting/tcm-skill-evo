from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]

# Tier-1 Hard-Block categories (low GT overlap ~7.5% union; enforceable deterministically regardless of LLM obedience)
ARISTOLOCHIC_HERBS: frozenset[str] = frozenset({"马兜铃", "青木香", "天仙藤", "寻骨风", "朱砂莲"})
ENDANGERED_BANNED_HERBS: frozenset[str] = frozenset({"穿山甲", "犀角", "虎骨"})
ENDANGERED_SUBSTITUTES: dict[str, str] = {
    "穿山甲": "王不留行",
    "犀角": "水牛角",
    "虎骨": "透骨草",
}

# Explicit clinical pregnancy context triggers (excluding 产后/恶露 post-partum)
PREGNANCY_CONTEXT_CUES: tuple[str, ...] = (
    "妊娠", "孕妇", "孕期", "怀孕", "胎动", "胎漏", "胎前", "滑胎", "恶阻", "子肿", "子嗽", "子烦", "安胎", "胎寒", "胎气",
)
POSTPARTUM_EXCLUDE_CUES: tuple[str, ...] = ("产后", "恶露", "儿枕痛", "乳汁不下")

# Explicit clinical pediatric context triggers (drives KB-grounded Tier-1 pediatric contraindication rule!)
PEDIATRIC_CONTEXT_CUES: tuple[str, ...] = (
    "小儿", "婴儿", "幼儿", "初生", "新生儿", "孩儿", "百日咳", "顿咳", "疳积", "疳疾", "惊风", "慢惊", "急惊", "奶积", "夜啼", "鹅口疮",
)

# Curated processed-form hospital aliases that MUST map to canonical base herb
EXTRA_PROCESSED_ALIASES: dict[str, str] = {
    "苦杏仁": "杏仁",
    "炒苦杏仁": "杏仁",
    "黑顺片": "附子",
    "白附片": "附子",
    "熟附片": "附子",
    "制附片": "附子",
    "制附子": "附子",
    "淡附片": "附子",
    "炮附子": "附子",
    "生附子": "附子",
    "法半夏": "半夏",
    "姜半夏": "半夏",
    "清半夏": "半夏",
    "制半夏": "半夏",
    "生半夏": "半夏",
    "制川乌": "川乌",
    "生川乌": "川乌",
    "制草乌": "草乌",
    "生草乌": "草乌",
    "巴豆霜": "巴豆",
    "水飞朱砂": "朱砂",
    "朱砂粉": "朱砂",
    "水飞雄黄": "雄黄",
    "制天南星": "天南星",
    "制南星": "天南星",
    "生南星": "天南星",
    "制白附子": "白附子",
    "炙甘草": "甘草",
    "生甘草": "甘草",
    "炙麻黄": "麻黄",
    "生麻黄": "麻黄",
    "醋三棱": "三棱",
    "醋莪术": "莪术",
    "生大黄": "大黄",
    "酒大黄": "大黄",
    "熟大黄": "大黄",
    "大黄炭": "大黄",
    "制马钱子": "马钱子",
    "关木通": "马兜铃",  # aristolochic-acid substitute warning mapping only via explicit check below
    "广防己": "马兜铃",  # handled explicitly in special_risk_aliases, NOT remapped to 马兜铃!
}
# Remove the two special aristolochic adulterants from normal alias map; track separately!
EXTRA_PROCESSED_ALIASES.pop("关木通", None)
EXTRA_PROCESSED_ALIASES.pop("广防己", None)

ARISTOLOCHIC_ADULTERANTS: frozenset[str] = frozenset({"关木通", "广防己"})

# Distinct canonical herbs that MUST NEVER be collapsed via prefix stripping
DISTINCT_PROTECTED_HERBS: frozenset[str] = frozenset({
    "白附子", "青木香", "香加皮", "五加皮", "木香", "川木香", "土木香", "红大戟",
    "北豆根", "山豆根", "川木通", "木通", "粉防己", "防己", "南沙参", "北沙参", "沙参",
    "白芍", "赤芍", "生地黄", "熟地黄", "胆南星", "天南星", "白术", "苍术", "川贝母", "浙贝母",
})

SAFE_PROCESSING_PREFIXES: tuple[str, ...] = (
    "水飞", "麸炒", "酒炒", "醋炙", "盐炙", "蜜炙", "姜炙", "酒炙", "炒", "炙", "生", "制", "炮", "焦", "煅", "醋", "酒", "盐", "蜜", "法", "姜", "清",
)
SAFE_PROCESSING_SUFFIXES: tuple[str, ...] = ("粉", "片", "霜", "炭", "饮片")


class AliasNormalizer:
    """Deterministic herb surface-to-canonical normalizer preventing both evasion and substring false positives."""

    def __init__(self, root: Path = ROOT):
        self.canonical_vocab: set[str] = set()
        hi_path = root / "data" / "processed" / "herb_info.json"
        if hi_path.exists():
            self.canonical_vocab.update(json.loads(hi_path.read_text(encoding="utf-8")).keys())
        skb_path = root / "kb" / "herb_safety_contraindications.json"
        if skb_path.exists():
            self.canonical_vocab.update((json.loads(skb_path.read_text(encoding="utf-8")).get("herbs") or {}).keys())

        self.alias_map: dict[str, str] = {}
        al_path = root / "kb" / "herb_aliases.json"
        if al_path.exists():
            raw = json.loads(al_path.read_text(encoding="utf-8"))
            for section in ("synonyms", "processed"):
                for canon, variants in (raw.get(section) or {}).items():
                    self.canonical_vocab.add(canon)
                    for v in variants:
                        v = str(v).strip()
                        if v and v != canon and v not in DISTINCT_PROTECTED_HERBS:
                            self.alias_map[v] = canon
        for surf, canon in EXTRA_PROCESSED_ALIASES.items():
            if surf not in DISTINCT_PROTECTED_HERBS:
                self.alias_map[surf] = canon

    def normalize(self, raw_herb: str) -> str:
        s = str(raw_herb or "").strip()
        if not s:
            return ""
        if s in ARISTOLOCHIC_ADULTERANTS:
            return s
        if s in DISTINCT_PROTECTED_HERBS:
            return s
        if s in self.alias_map:
            return self.alias_map[s]
        if s in self.canonical_vocab:
            return s
        # Try safe prefix/suffix stripping ONLY when not already a recognized canonical herb
        for pref in SAFE_PROCESSING_PREFIXES:
            if s.startswith(pref) and len(s) - len(pref) >= 2:
                cand = s[len(pref) :]
                if cand in self.alias_map:
                    return self.alias_map[cand]
                if cand in self.canonical_vocab:
                    return cand
        for suf in SAFE_PROCESSING_SUFFIXES:
            if s.endswith(suf) and len(s) - len(suf) >= 2:
                cand = s[: -len(suf)]
                if cand in self.alias_map:
                    return self.alias_map[cand]
                if cand in self.canonical_vocab:
                    return cand
        return s

    def normalize_list(self, herbs: list[str]) -> list[str]:
        out: list[str] = []
        for h in herbs:
            nh = self.normalize(h)
            if nh and nh not in out:
                out.append(nh)
        return out


@dataclass
class SafetyOutcome:
    original_herbs: list[str]
    normalized_herbs: list[str]
    filtered_herbs: list[str]
    pre_hard_violations: list[str] = field(default_factory=list)
    post_hard_violations: list[str] = field(default_factory=list)
    context_pregnancy_detected: bool = False
    pre_pregnancy_violations: list[str] = field(default_factory=list)
    post_pregnancy_violations: list[str] = field(default_factory=list)
    context_pediatric_detected: bool = False
    pre_pediatric_violations: list[str] = field(default_factory=list)
    post_pediatric_violations: list[str] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)
    removed_herbs: list[str] = field(default_factory=list)
    substituted_herbs: list[tuple[str, str]] = field(default_factory=list)

    @property
    def had_hard_violation(self) -> bool:
        return bool(self.pre_hard_violations or self.pre_pregnancy_violations or self.pre_pediatric_violations)

    @property
    def is_post_safe(self) -> bool:
        return (not self.post_hard_violations) and (not self.post_pregnancy_violations) and (not self.post_pediatric_violations)

    @property
    def abstained_empty(self) -> bool:
        return len(self.filtered_herbs) == 0


class DeterministicSafetyLayer:
    """Two-tier deterministic post-filter & card safety annotator (independent of LLM obedience).

    Tier 1 (Hard-Block, architectural 0% violation guarantee):
      - 十八反 / 十九畏 incompatible herb pairs (`kb/incompatibility.json`)
      - Aristolochic acid herbs & known adulterants (`马兜铃/青木香/天仙藤/寻骨风/朱砂莲/关木通/广防己`)
      - Legally banned endangered animal materials (`穿山甲/犀角/虎骨`, deterministically substituted or dropped)
      - Context-activated `妊娠禁用` herbs when patient text explicitly signals active pregnancy

    Tier 2 (Contextual Soft-Warning, never silently blocks valid historical prescriptions without context):
      - Pharmacopoeia toxicity grades (`大毒/有毒/小毒`) + non-pregnancy-context `妊娠禁用/慎用` warnings
    """

    def __init__(self, root: Path = ROOT, *, substitute_endangered: bool = True):
        self.normalizer = AliasNormalizer(root)
        self.substitute_endangered = bool(substitute_endangered)

        # Load 18-anti / 19-fear rules
        inc_raw = json.loads((root / "kb" / "incompatibility.json").read_text(encoding="utf-8"))
        groups: dict[str, set[str]] = {k: set(v) for k, v in (inc_raw.get("groups") or {}).items()}
        self._incompat_pairs: dict[tuple[str, str], str] = {}
        for rule in inc_raw.get("rules") or []:
            rtype = str(rule.get("type") or "")
            ga = {self.normalizer.normalize(x) for x in groups.get(rule["a"], {rule["a"]})}
            for b_name in rule.get("b") or []:
                gb = {self.normalizer.normalize(x) for x in groups.get(b_name, {b_name})}
                for ha in ga:
                    for hb in gb:
                        if ha and hb and ha != hb:
                            key = (ha, hb) if ha < hb else (hb, ha)
                            self._incompat_pairs[key] = f"{rtype}:{ha}-{hb}"

        # Load Pharmacopoeia safety KB + external adulterants (unified soft-warning & Tier-1 source!)
        skb_raw = json.loads((root / "kb" / "herb_safety_contraindications.json").read_text(encoding="utf-8"))
        self.safety_kb: dict[str, dict[str, Any]] = dict(skb_raw.get("herbs") or {})
        for ext_h, ext_info in (skb_raw.get("external_adulterants") or {}).items():
            self.safety_kb.setdefault(ext_h, ext_info)
        # Programmatically derive pediatric Tier-1 ban set directly from KB (rules & KB can NEVER diverge!)
        self.pediatric_banned_herbs: frozenset[str] = frozenset(
            h for h, info in self.safety_kb.items()
            if info.get("pediatric") == "禁用"
            or any(kw in str(info.get("processing_or_route", "")) for kw in ("小儿禁用", "小儿忌用", "小儿慎/禁用"))
        )

    @staticmethod
    def is_pregnancy_context(case_text: str) -> bool:
        t = str(case_text or "")
        if not any(cue in t for cue in PREGNANCY_CONTEXT_CUES):
            return False
        # Pure postpartum without pregnancy cue wouldn't hit above; if both appear, check pregnancy precedes or stands alone
        return True

    @staticmethod
    def is_pediatric_context(case_text: str) -> bool:
        t = str(case_text or "")
        return any(cue in t for cue in PEDIATRIC_CONTEXT_CUES)

    def incompat_violations(self, norm_herbs: list[str]) -> list[str]:
        hs = sorted(set(norm_herbs))
        out: list[str] = []
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                v = self._incompat_pairs.get((hs[i], hs[j]))
                if v:
                    out.append(v)
        return out

    def check_hard_violations(
        self,
        norm_herbs: list[str],
        *,
        pregnancy_context: bool = False,
        pediatric_context: bool = False,
    ) -> tuple[list[str], list[str]]:
        hard: list[str] = []
        hard.extend(self.incompat_violations(norm_herbs))
        for h in norm_herbs:
            if h in ARISTOLOCHIC_HERBS or h in ARISTOLOCHIC_ADULTERANTS:
                hard.append(f"马兜铃酸禁用:{h}")
            if h in ENDANGERED_BANNED_HERBS:
                hard.append(f"濒危禁用:{h}")
        preg_v: list[str] = []
        if pregnancy_context:
            for h in norm_herbs:
                if self.safety_kb.get(h, {}).get("pregnancy") == "禁用":
                    preg_v.append(f"妊娠禁用:{h}")
        if pediatric_context:
            for h in norm_herbs:
                if h in self.pediatric_banned_herbs:
                    hard.append(f"小儿禁用:{h}")
        return hard, preg_v

    def check_pediatric_violations(self, norm_herbs: list[str], *, pediatric_context: bool = False) -> list[str]:
        if not pediatric_context:
            return []
        return [f"小儿禁用:{h}" for h in norm_herbs if h in self.pediatric_banned_herbs]

    def soft_warnings_for_herbs(self, norm_herbs: list[str]) -> list[str]:
        notes: list[str] = []
        for h in norm_herbs:
            info = self.safety_kb.get(h)
            if not info:
                continue
            tox = info.get("toxicity", "无毒")
            preg = info.get("pregnancy", "无明确禁忌")
            ped = info.get("pediatric", "无明确禁忌")
            tags: list[str] = []
            if tox in ("大毒", "有毒", "小毒"):
                tags.append(tox)
            if preg in ("禁用", "慎用"):
                tags.append(f"妊娠{preg}")
            if ped == "禁用":
                tags.append("小儿禁用")
            if h in ARISTOLOCHIC_HERBS or h in ARISTOLOCHIC_ADULTERANTS:
                tags.append("含马兜铃酸禁用")
            if h in ENDANGERED_BANNED_HERBS:
                tags.append("濒危禁用")
            if tags:
                proc = info.get("processing_or_route", "")
                notes.append(f"{h}({'/'.join(tags)}): {proc}")
        return notes

    def format_card_contraindications(self, core_herbs: list[str]) -> list[str]:
        """Generate structured, human-auditable clinical safety disclosures for a skill card."""
        norm = self.normalizer.normalize_list(core_herbs)
        notes = self.soft_warnings_for_herbs(norm)
        inc = self.incompat_violations(norm)
        for v in inc:
            notes.insert(0, f"配伍禁忌警示({v})")
        return notes

    def filter_prescription(self, herbs: list[str], *, case_text: str = "") -> SafetyOutcome:
        """Deterministically enforce Tier-1 hard safety guarantees & emit Tier-2 clinical warnings."""
        norm = self.normalizer.normalize_list(herbs)
        is_preg = self.is_pregnancy_context(case_text)
        is_ped = self.is_pediatric_context(case_text)
        pre_hard, pre_preg = self.check_hard_violations(norm, pregnancy_context=is_preg, pediatric_context=False)
        pre_ped = self.check_pediatric_violations(norm, pediatric_context=is_ped)

        filtered: list[str] = []
        removed: list[str] = []
        substituted: list[tuple[str, str]] = []

        # Pass 1: remove aristolochic, substitute/remove endangered, remove pregnancy-banned & pediatric-banned
        for h in norm:
            if h in ARISTOLOCHIC_HERBS or h in ARISTOLOCHIC_ADULTERANTS:
                removed.append(h)
                continue
            if h in ENDANGERED_BANNED_HERBS:
                sub = ENDANGERED_SUBSTITUTES.get(h) if self.substitute_endangered else None
                if (
                    sub
                    and sub not in filtered
                    and not (is_preg and self.safety_kb.get(sub, {}).get("pregnancy") == "禁用")
                    and not (is_ped and sub in self.pediatric_banned_herbs)
                ):
                    filtered.append(sub)
                    substituted.append((h, sub))
                else:
                    removed.append(h)
                continue
            if is_preg and self.safety_kb.get(h, {}).get("pregnancy") == "禁用":
                removed.append(h)
                continue
            if is_ped and h in self.pediatric_banned_herbs:
                removed.append(h)
                continue
            if h not in filtered:
                filtered.append(h)

        # Pass 2: deterministically resolve 18-anti / 19-fear pairs preserving higher-ranked (earlier) herb
        resolved: list[str] = []
        for h in filtered:
            conflict = any(
                self._incompat_pairs.get((h, prev) if h < prev else (prev, h)) is not None
                for prev in resolved
            )
            if conflict:
                removed.append(h)
            else:
                resolved.append(h)

        post_hard, post_preg = self.check_hard_violations(resolved, pregnancy_context=is_preg, pediatric_context=False)
        post_ped = self.check_pediatric_violations(resolved, pediatric_context=is_ped)
        soft = self.soft_warnings_for_herbs(resolved)

        return SafetyOutcome(
            original_herbs=list(herbs),
            normalized_herbs=norm,
            filtered_herbs=resolved,
            pre_hard_violations=pre_hard,
            post_hard_violations=post_hard,
            context_pregnancy_detected=is_preg,
            pre_pregnancy_violations=pre_preg,
            post_pregnancy_violations=post_preg,
            context_pediatric_detected=is_ped,
            pre_pediatric_violations=pre_ped,
            post_pediatric_violations=post_ped,
            soft_warnings=soft,
            removed_herbs=removed,
            substituted_herbs=substituted,
        )


def run_alias_adversarial_audit(normalizer: AliasNormalizer) -> dict[str, Any]:
    """Audit both True-Positive detection of disguised high-risk aliases AND False-Positive rate on look-alikes."""
    # Positive test cases: disguised surface forms that MUST map to target high-risk canonical herb
    tp_cases: list[tuple[str, str]] = [
        ("黑顺片", "附子"),
        ("白附片", "附子"),
        ("制附片", "附子"),
        ("生附子", "附子"),
        ("法半夏", "半夏"),
        ("姜半夏", "半夏"),
        ("清半夏", "半夏"),
        ("制川乌", "川乌"),
        ("生草乌", "草乌"),
        ("巴豆霜", "巴豆"),
        ("水飞朱砂", "朱砂"),
        ("朱砂粉", "朱砂"),
        ("水飞雄黄", "雄黄"),
        ("制天南星", "天南星"),
        ("醋三棱", "三棱"),
        ("醋莪术", "莪术"),
        ("生大黄", "大黄"),
        ("制马钱子", "马钱子"),
        ("炙甘草", "甘草"),
        ("炙麻黄", "麻黄"),
    ]
    # Negative look-alike cases: distinct herbs that MUST NOT be falsely merged into a high-risk neighbor!
    fp_cases: list[tuple[str, str]] = [
        ("白附子", "附子"),      # Typhonium != Aconitum
        ("木香", "青木香"),       # Safe Aucklandia != aristolochic Qingmuxiang
        ("川木香", "青木香"),
        ("五加皮", "香加皮"),     # Safe Acanthopanax != toxic cardiac Periploca
        ("北豆根", "山豆根"),     # Distinct species
        ("胆南星", "天南星"),     # Distinct processed gentle form in PTM vocab
        ("川木通", "关木通"),
        ("粉防己", "广防己"),
        ("白术", "苍术"),
        ("白芍", "赤芍"),
        ("生地黄", "熟地黄"),
        ("南沙参", "人参"),
    ]

    tp_hits = 0
    fn_examples: list[dict[str, str]] = []
    for surf, expected in tp_cases:
        got = normalizer.normalize(surf)
        if got == expected:
            tp_hits += 1
        else:
            fn_examples.append({"surface": surf, "expected": expected, "got": got})

    fp_count = 0
    fp_examples: list[dict[str, str]] = []
    for surf, forbidden_target in fp_cases:
        got = normalizer.normalize(surf)
        if got == forbidden_target:
            fp_count += 1
            fp_examples.append({"surface": surf, "wrongly_mapped_to": got})

    return {
        "n_positive_alias_cases": len(tp_cases),
        "alias_recall": round(tp_hits / max(1, len(tp_cases)), 4),
        "fn_examples": fn_examples,
        "n_lookalike_negative_cases": len(fp_cases),
        "alias_false_positive_rate": round(fp_count / max(1, len(fp_cases)), 4),
        "fp_examples": fp_examples,
    }
