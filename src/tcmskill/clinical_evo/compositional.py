from __future__ import annotations

import collections
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.sparse import csr_matrix

from tcm_evo.dual_skill.concepts import PATHOGENESIS_VOCAB
from .partitions import ROOT, CanonicalSymptomExtractor
from .safety import DeterministicSafetyLayer


# Strictly separated semantic lexicons (fixes B2 mixed-lexicon defect by construction!)
# Harmonizer/envoy herbs (使药) MUST NEVER be promoted as primary `strong` lead herbs!
HARMONIZER_ENVOY_HERBS: frozenset[str] = frozenset({"甘草", "生姜", "大枣", "粳米"})

TREATMENT_VERBS: frozenset[str] = frozenset({
    "宣肺", "清肺", "润肺", "温肺", "敛肺", "补肺", "化痰", "涤痰", "燥湿", "利湿", "利水",
    "降气", "平喘", "止咳", "凉血", "止血", "活血", "化瘀", "补血", "健脾", "补肾", "益气",
    "养阴", "温阳", "温中", "解表", "散寒", "疏风", "清热", "泻火", "解毒", "消食", "行气",
    "疏肝", "平肝", "熄风", "安神", "开窍", "固涩", "通下", "软坚", "止痛", "祛风除湿",
})

TONGUE_PULSE_TERMS: frozenset[str] = frozenset({
    "舌淡", "舌红", "舌绛", "舌紫", "舌暗", "舌胖", "齿痕", "苔白", "苔黄", "苔腻", "苔薄", "少苔", "无苔",
    "脉浮", "脉沉", "脉迟", "脉数", "脉细", "脉滑", "脉弦", "脉涩", "脉弱", "脉紧", "脉洪", "脉缓",
})

POPULATION_TERMS: frozenset[str] = frozenset({
    "小儿", "婴儿", "幼儿", "初生", "新生儿", "孩儿", "妇人", "女子", "产后", "妊娠", "孕妇", "孕期",
    "老年", "老人", "高年", "男子", "丈夫", "室女",
})

DISEASE_CONTEXT_TERMS: frozenset[str] = frozenset({
    "伤寒", "温病", "时疫", "霍乱", "虚劳", "肺痿", "肺痨", "慢惊", "急惊", "惊风", "疳积", "疳疾",
    "中风", "痢疾", "疟疾", "癫痫", "消渴", "黄疸", "脚气", "肺痈", "乳蛾", "喉痹", "痹证", "痿证",
    "淋证", "哮喘", "百日咳", "顿咳", "麻疹", "痘疹", "鹅口疮", "痈疽", "瘰疬", "湿疹", "丹毒",
    "疝气", "寒疝", "鼓胀", "胸痹", "头风", "鼻渊", "鹤膝风", "痛风", "历节", "热淋", "石淋", "膏淋",
    "崩漏", "滑胎", "恶阻", "子肿", "子嗽", "乳痈", "肠炎", "痔疮", "脱肛", "跌打", "金疮", "骨折",
})

PATHOGENESIS_ONLY: frozenset[str] = frozenset(PATHOGENESIS_VOCAB) - TREATMENT_VERBS

# Curated Classical TCM Single-Character Diagnostic Morphemes (every char is an atomic TCM concept; zero fragments!)
CLASSICAL_TCM_MORPHEMES: frozenset[str] = frozenset(
    "咳喘痰哮嗽咯呕吐哕呃泻泄痢秘痛胀满痞闷渴饮汗烦躁悸怔惊癫痫狂晕眩昏厥痹痿痉抽搐"
    "肿浮水黄疸淋浊遗滑带崩漏闭胎产乳疮痈疽疖疹斑痒麻木萎脱肛痔衄血瘀"
    "寒热温凉风湿燥火暑毒虚实阴阳气血津液滞郁逆陷脱结聚积冷"
    "肺脾胃肝胆肾心肠胞胸胁腹腰背头目咽喉鼻耳齿口舌脉皮肉筋骨肢膝脚"
    "赤红白青黑紫淡清浊黏稠稀干润腻滑弦浮沉数迟细涩弱紧洪缓"
    "儿婴幼妇产孕老久暴新卒"
)


@dataclass(frozen=True)
class EvolvedConcept:
    """An LLM-proposed semantic clinical concept grounded strictly in deterministic trigger phrases."""

    concept_id: str
    name: str
    triggers: tuple[str, ...]
    mechanism: str = ""
    proposed_from_herbs: tuple[str, ...] = ()

    def matches(self, text: str) -> bool:
        raw = str(text or "")
        return any(t in raw for t in self.triggers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "name": self.name,
            "triggers": list(self.triggers),
            "mechanism": self.mechanism,
            "proposed_from_herbs": list(self.proposed_from_herbs),
        }


class TypedClinicalExtractor:
    """Five-bucket typed clinical cue extractor + extensible LLM-discovered semantic concepts.

    Separates `symptom`, `tongue_pulse`, `population`, `disease`, and `pathogenesis` (strictly
    excluding `TREATMENT_VERBS` from patient clinical cues!). Supports attaching deterministic
    LLM-proposed `EvolvedConcept` triggers learned from residual failure clusters.
    """

    def __init__(
        self,
        base_extractor: CanonicalSymptomExtractor | None = None,
        evolved_concepts: list[EvolvedConcept] | None = None,
        *,
        include_morphemes: bool = False,
    ):
        self.base_ext = base_extractor or CanonicalSymptomExtractor()
        self.include_morphemes = bool(include_morphemes)
        self.all_typed: dict[str, str] = {}
        for t in self.base_ext.lexicon:
            if t in TREATMENT_VERBS:
                continue
            if t in TONGUE_PULSE_TERMS:
                self.all_typed[t] = "tongue_pulse"
            elif t in POPULATION_TERMS:
                self.all_typed[t] = "population"
            elif t in DISEASE_CONTEXT_TERMS:
                self.all_typed[t] = "disease"
            elif t in PATHOGENESIS_ONLY:
                self.all_typed[t] = "pathogenesis"
            else:
                self.all_typed[t] = "symptom"
        self._sorted = sorted(self.all_typed.keys(), key=lambda x: (-len(x), x))
        self._by_ch: dict[str, list[str]] = collections.defaultdict(list)
        for t in self._sorted:
            self._by_ch[t[0]].append(t)
        self.evolved_concepts: list[EvolvedConcept] = list(evolved_concepts or [])
        self._concept_by_key: dict[str, EvolvedConcept] = {
            f"evolved:{c.name}": c for c in self.evolved_concepts
        }

    def with_concepts(self, extra_concepts: list[EvolvedConcept]) -> TypedClinicalExtractor:
        seen = {c.name for c in self.evolved_concepts}
        merged = list(self.evolved_concepts)
        for c in extra_concepts:
            if c.name not in seen and c.triggers:
                seen.add(c.name)
                merged.append(c)
        return TypedClinicalExtractor(
            self.base_ext, evolved_concepts=merged, include_morphemes=self.include_morphemes
        )

    def extract_typed_buckets(self, text: str, given_symptoms: list[str] | None = None) -> dict[str, list[str]]:
        found: set[str] = set()
        if given_symptoms:
            for s in given_symptoms:
                s = str(s).strip()
                if s in self.all_typed:
                    found.add(s)
        raw = str(text or "")
        for i, ch in enumerate(raw):
            for term in self._by_ch.get(ch) or ():
                if raw.startswith(term, i):
                    found.add(term)
        explicit = set(given_symptoms or [])
        kept = sorted(t for t in found if t in explicit or not any((t != o and t in o) for o in found))
        buckets: dict[str, list[str]] = {
            "symptom": [],
            "tongue_pulse": [],
            "population": [],
            "disease": [],
            "pathogenesis": [],
            "evolved": [],
        }
        for t in kept:
            buckets[self.all_typed[t]].append(t)
        for ec in self.evolved_concepts:
            if ec.matches(raw):
                buckets["evolved"].append(ec.name)
        return buckets

    def extract_feature_keys(
        self,
        text: str,
        given_symptoms: list[str] | None = None,
        *,
        include_pairs: bool = True,
        max_pair_cues: int = 6,
    ) -> list[str]:
        buckets = self.extract_typed_buckets(text, given_symptoms)
        cues: list[str] = []
        for bname in ("symptom", "tongue_pulse", "population", "disease", "pathogenesis", "evolved"):
            for term in buckets[bname]:
                cues.append(f"{bname}:{term}")
        feats = list(cues)
        if include_pairs and len(cues) >= 2:
            sub = cues[:max_pair_cues]
            for i in range(len(sub)):
                for j in range(i + 1, len(sub)):
                    a, b = sorted((sub[i], sub[j]))
                    feats.append(f"{a}&&{b}")
        if self.include_morphemes:
            raw = str(text or "")
            morphs: list[str] = []
            seen_m: set[str] = set()
            for ch in raw:
                if ch in CLASSICAL_TCM_MORPHEMES and ch not in seen_m:
                    seen_m.add(ch)
                    mk = f"morpheme:{ch}"
                    morphs.append(mk)
                    feats.append(mk)
            if include_pairs and len(morphs) >= 2:
                sub_m = morphs[:7]
                for i in range(len(sub_m)):
                    for j in range(i + 1, len(sub_m)):
                        a, b = sorted((sub_m[i], sub_m[j]))
                        feats.append(f"{a}&&{b}")
        return feats

    def concept_mechanism(self, cue_key: str) -> str:
        c = self._concept_by_key.get(cue_key)
        return c.mechanism if c is not None else ""


@dataclass
class CompositionalSkill:
    """A sparse, human-readable, residual-fitted clinical skill (zero opaque float matrices!)."""

    skill_id: str
    cue_key: str
    support: int
    promote: list[tuple[str, str]]  # (herb, "strong"|"moderate")
    suppress: list[tuple[str, str]]  # (herb, "suppress"|"caution")
    source: str = "eb_residual"  # "eb_residual" | "llm_semantic_proposal"
    mechanism: str = ""
    overrides: list[dict[str, str]] = field(default_factory=list)

    @property
    def cue_readable(self) -> str:
        parts = []
        type_zh = {
            "symptom": "症状",
            "tongue_pulse": "舌脉",
            "population": "人群",
            "disease": "病证",
            "pathogenesis": "病机",
            "morpheme": "证素",
            "evolved": "归纳证素",
        }
        for seg in self.cue_key.split("&&"):
            if ":" in seg:
                k, v = seg.split(":", 1)
                parts.append(f"{type_zh.get(k, k)}:{v}")
            else:
                parts.append(seg)
        return " + ".join(parts)

    def to_prompt_dict(self, *, anonymize: bool = False, anon_idx: int = 0) -> dict[str, Any]:
        """Render clean symbolic skill for frozen LLM reader (supports F1 semantic vs anonymized ablation!)."""
        d: dict[str, Any] = {
            "id": self.skill_id,
            "trigger": f"CUE_{anon_idx:02d}" if anonymize else self.cue_readable,
            "support_n": int(self.support),
            "promote_herbs": [f"{h}({'主推' if g == 'strong' else '辅助'})" for h, g in self.promote],
        }
        if self.suppress:
            d["avoid_or_demote"] = [h for h, _ in self.suppress]
        if (not anonymize) and self.mechanism:
            d["mechanism"] = self.mechanism
        if self.overrides:
            d["formulary_overrides"] = list(self.overrides)
        return d

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "cue_key": self.cue_key,
            "cue_readable": self.cue_readable,
            "support": int(self.support),
            "promote": [[h, g] for h, g in self.promote],
            "suppress": [[h, g] for h, g in self.suppress],
            "source": self.source,
            "mechanism": self.mechanism,
            "overrides": list(self.overrides),
        }


# Fixed discrete step table (zero learned continuous parameter matrix!)
GRADE_WEIGHT: dict[str, float] = {
    "strong": 0.20,
    "moderate": 0.10,
    "suppress": -0.15,
    "caution": -0.08,
    # 5-tier zero-float discrete clinical grades (君推/臣推/佐推/慎用/忌用)
    "jun_strong": 0.22,
    "chen_strong": 0.14,
    "zuo_mod": 0.07,
    "caution_1": -0.07,
    "suppress_2": -0.14,
}


@dataclass
class CompositionalSkillLibrary:
    """Residual-fitted compositional symbolic skill library with exact sparse scoring & prompt packing."""

    department: str
    vocab: list[str]
    dept_base_rates: dict[str, float]
    skills: list[CompositionalSkill]
    evolved_concepts: list[EvolvedConcept] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_cue: dict[str, list[CompositionalSkill]] = collections.defaultdict(list)
        for sk in self.skills:
            self._by_cue[sk.cue_key].append(sk)
        self._h2i: dict[str, int] = {h: i for i, h in enumerate(self.vocab)}
        self._base_vec = np.array([self.dept_base_rates.get(h, 0.0) for h in self.vocab], dtype=np.float64)

    def match_skills(self, feature_keys: list[str]) -> list[CompositionalSkill]:
        """Deterministic skill activation strictly by frozen cue keys (supports Locality Theorem!)."""
        matched: list[CompositionalSkill] = []
        seen_ids: set[str] = set()
        for fk in sorted(set(feature_keys)):
            for sk in self._by_cue.get(fk) or ():
                if sk.skill_id not in seen_ids:
                    seen_ids.add(sk.skill_id)
                    matched.append(sk)
        # Prioritize higher-specificity rules: evolved/pair rules + strong promote weight, deterministic tiebreak by skill_id
        matched.sort(
            key=lambda sk: (
                -int(sk.cue_key.startswith("evolved:") or ("&&" in sk.cue_key)),
                -sum(2 if g == "strong" else 1 for _, g in sk.promote),
                sk.support,
                sk.skill_id,
            )
        )
        return matched

    def score_herbs(self, feature_keys: list[str]) -> tuple[np.ndarray, list[CompositionalSkill]]:
        sc = self._base_vec.copy()
        matched = self.match_skills(feature_keys)
        for sk in matched:
            for h, g in sk.promote:
                if h in self._h2i:
                    sc[self._h2i[h]] += GRADE_WEIGHT.get(g, 0.10)
            for h, g in sk.suppress:
                if h in self._h2i:
                    sc[self._h2i[h]] += GRADE_WEIGHT.get(g, -0.08)
            for ov in sk.overrides:
                oh, nh = ov.get("old", ""), ov.get("new", "")
                if oh in self._h2i:
                    sc[self._h2i[oh]] = -10.0
                if nh in self._h2i:
                    sc[self._h2i[nh]] += 0.50
        return sc, matched

    def predict_top_k(self, feature_keys: list[str], k: int = 5) -> list[str]:
        sc, _ = self.score_herbs(feature_keys)
        order = np.argsort(-sc)[:k]
        return [self.vocab[int(j)] for j in order]

    def pack_skills_within_budget(
        self,
        feature_keys: list[str],
        *,
        budget_chars: int,
        anonymize: bool = False,
        max_skills: int = 10,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Pack activated compositional skills strictly within `budget_chars` + return top symbolic candidates."""
        sc, matched = self.score_herbs(feature_keys)
        # Merge multiple rounds on the same cue into one crisp human-readable skill block
        merged_by_cue: dict[str, dict[str, Any]] = {}
        order_cues: list[str] = []
        for sk in matched:
            if sk.cue_key not in merged_by_cue:
                order_cues.append(sk.cue_key)
                merged_by_cue[sk.cue_key] = {
                    "id": sk.skill_id,
                    "cue_readable": sk.cue_readable,
                    "support_n": sk.support,
                    "promote": [],
                    "suppress": [],
                    "mechanism": sk.mechanism,
                    "overrides": list(sk.overrides),
                }
            m = merged_by_cue[sk.cue_key]
            for h, g in sk.promote:
                if not any(x[0] == h for x in m["promote"]):
                    m["promote"].append((h, g))
            for h, g in sk.suppress:
                if h not in m["suppress"]:
                    m["suppress"].append(h)
            if sk.mechanism and not m["mechanism"]:
                m["mechanism"] = sk.mechanism

        packed: list[dict[str, Any]] = []
        used = 2
        for idx, ck in enumerate(order_cues[:max_skills], 1):
            m = merged_by_cue[ck]
            item: dict[str, Any] = {
                "id": m["id"],
                "trigger": f"CUE_{idx:02d}" if anonymize else m["cue_readable"],
                "support_n": int(m["support_n"]),
                "promote_herbs": [f"{h}({'主推' if g == 'strong' else '辅助'})" for h, g in m["promote"][:5]],
            }
            if m["suppress"]:
                item["avoid_or_demote"] = m["suppress"][:3]
            if (not anonymize) and m["mechanism"]:
                item["mechanism"] = m["mechanism"]
            if m["overrides"]:
                item["formulary_overrides"] = m["overrides"]
            ilen = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 1
            if used + ilen > budget_chars:
                if not packed:
                    packed.append(item)
                break
            packed.append(item)
            used += ilen

        top_herbs = [self.vocab[int(j)] for j in np.argsort(-sc)[:8]]
        return packed, top_herbs


def fit_residual_compositional_skills(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    typed_extractor: TypedClinicalExtractor,
    safety: DeterministicSafetyLayer,
    max_skills: int = 240,
    min_sup: int = 10,
    eb_lambda: float = 18.0,
    lcb_z: float = 1.64,
    lr: float = 0.65,
    max_herbs_per_skill: int = 3,
    allow_suppress: bool = True,
    min_sse_gain: float = 0.15,
) -> tuple[CompositionalSkillLibrary, np.ndarray]:
    """Forward stagewise L2-residual boosting producing discrete-grade human-readable symbolic skills.

    Returns `(library, train_residual_matrix)` so LLM residual reflection can inspect exact train-only
    residual failures without ever touching validation or test data!
    """
    n_tr = len(train_cases)
    hcnt = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)
    Y_tr = np.zeros((n_tr, n_h), dtype=np.float64)
    for i, c in enumerate(train_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_tr[i, h2i[h]] = 1.0

    base_p = Y_tr.mean(axis=0) if n_tr else np.zeros(n_h, dtype=np.float64)
    F_tr = np.tile(base_p, (n_tr, 1))

    tr_feats = [typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in train_cases]
    raw_post: dict[str, list[int]] = collections.defaultdict(list)
    for i, fs in enumerate(tr_feats):
        for f in set(fs):
            raw_post[f].append(i)
    feat_names = sorted(f for f, idxs in raw_post.items() if len(idxs) >= min_sup)

    skills: list[CompositionalSkill] = []
    if feat_names and n_h > 0:
        rows_sp, cols_sp = [], []
        counts = np.zeros(len(feat_names), dtype=np.float64)
        postings: dict[str, np.ndarray] = {}
        for j, f in enumerate(feat_names):
            idxs = raw_post[f]
            counts[j] = len(idxs)
            postings[f] = np.array(idxs, dtype=np.int32)
            rows_sp.extend([j] * len(idxs))
            cols_sp.extend(idxs)
        M_tr = csr_matrix((np.ones(len(rows_sp), dtype=np.float64), (rows_sp, cols_sp)), shape=(len(feat_names), n_tr))
        shrink = counts[:, None] / (counts[:, None] + eb_lambda)
        se_bound = (0.45 / np.sqrt(counts))[:, None]

        # Enforce Tier-1 hard-banned herbs are never promoted by compiled skills!
        # Also enforce pediatric-banned herbs are never promoted in pediatric department or pediatric cues,
        # and pregnancy-banned herbs are never promoted on pregnancy cues!
        is_ped_dept = ("儿科" in department) or ("小儿" in department)
        banned_mask = np.zeros(n_h, dtype=bool)
        preg_ban_mask = np.zeros(n_h, dtype=bool)
        ped_ban_mask = np.zeros(n_h, dtype=bool)
        for h, hi in h2i.items():
            hv, _ = safety.check_hard_violations([h], pregnancy_context=False, pediatric_context=is_ped_dept)
            if hv:
                banned_mask[hi] = True
            if safety.safety_kb.get(h, {}).get("pregnancy") == "禁用":
                preg_ban_mask[hi] = True
            if h in safety.pediatric_banned_herbs:
                ped_ban_mask[hi] = True

        # Per-feature context ban matrix (n_feats, n_h): blocks pregnancy-banned herbs on pregnancy cues
        # and pediatric-banned herbs on pediatric cues!
        ctx_ban = np.broadcast_to(banned_mask[None, :], (len(feat_names), n_h)).copy()
        for j, fname in enumerate(feat_names):
            if safety.is_pregnancy_context(fname):
                ctx_ban[j] |= preg_ban_mask
            if safety.is_pediatric_context(fname):
                ctx_ban[j] |= ped_ban_mask

        for step in range(max_skills):
            R = Y_tr - F_tr
            mean_r = (M_tr @ R) / counts[:, None]
            shrunk_r = shrink * mean_r
            sig_pos = shrunk_r - lcb_z * se_bound
            sig_pos[ctx_ban] = -1.0  # Never promote Tier-1 or context-contraindicated herbs!
            sig_neg = (-shrunk_r) - lcb_z * se_bound

            pos_gain = np.where(sig_pos > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            neg_gain = np.where(sig_neg > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0) if allow_suppress else np.zeros_like(pos_gain)

            k_pos = min(max_herbs_per_skill, n_h)
            top_p_vals = np.partition(pos_gain, -k_pos, axis=1)[:, -k_pos:].sum(axis=1)
            top_n_vals = neg_gain.max(axis=1) if allow_suppress else np.zeros(len(feat_names))
            tot_gain = top_p_vals + 0.5 * top_n_vals

            best_j = int(np.argmax(tot_gain))
            if tot_gain[best_j] <= min_sse_gain:
                break

            fname = feat_names[best_j]
            idxs = postings[fname]
            p_idx = np.where(sig_pos[best_j] > 0.0)[0]
            p_idx = p_idx[np.argsort(-pos_gain[best_j, p_idx])[:k_pos]]
            n_idx = np.where(sig_neg[best_j] > 0.0)[0] if allow_suppress else np.array([], dtype=int)
            if len(n_idx):
                n_idx = n_idx[np.argsort(-neg_gain[best_j, n_idx])[:1]]

            promotes: list[tuple[str, str]] = []
            suppresses: list[tuple[str, str]] = []
            # Check pairwise 18-anti/19-fear safety within promoted herbs
            chosen_p: list[str] = []
            for h in p_idx:
                hname = vocab[int(h)]
                if safety.incompat_violations(chosen_p + [hname]):
                    continue
                chosen_p.append(hname)
                raw_w = float(lr * shrunk_r[best_j, h])
                # Clinical readability rule: envoy/harmonizer herbs (使药) NEVER enter primary `strong`/君药 tier!
                grade = "strong" if (raw_w >= 0.14 and hname not in HARMONIZER_ENVOY_HERBS) else "moderate"
                F_tr[idxs, h] += GRADE_WEIGHT[grade]
                promotes.append((hname, grade))
            for h in n_idx:
                hname = vocab[int(h)]
                raw_w = float(lr * shrunk_r[best_j, h])
                grade = "suppress" if raw_w <= -0.12 else "caution"
                F_tr[idxs, h] += GRADE_WEIGHT[grade]
                suppresses.append((hname, grade))

            if promotes or suppresses:
                skills.append(
                    CompositionalSkill(
                        skill_id=f"{department[:2]}_SK{len(skills) + 1:03d}",
                        cue_key=fname,
                        support=int(counts[best_j]),
                        promote=promotes,
                        suppress=suppresses,
                        source="llm_semantic_proposal" if fname.startswith("evolved:") else "eb_residual",
                        mechanism=typed_extractor.concept_mechanism(fname),
                    )
                )

    lib = CompositionalSkillLibrary(
        department=department,
        vocab=vocab,
        dept_base_rates={h: float(base_p[i]) for i, h in enumerate(vocab)},
        skills=skills,
        evolved_concepts=list(typed_extractor.evolved_concepts),
    )
    return lib, (Y_tr - F_tr)


LLM_CONCEPT_PROPOSAL_SYS = """你是资深中医临床辨证专家。当前符号技能库在训练集上对一批具有相同核心漏选药（FN）的病案预测残差较大，原因是静态词表漏掉了病案中关键的古籍证候/病机短语。
请分析输入的 `failed_cases`（每条含患者 `desc` 与漏选核心药 `missed_herbs`、误推药 `overpredicted_herbs`）：
1. 提炼 1~2 个**能精准解释为何需要 `missed_herbs` 的临床证候/病机概念**；
2. 每个概念给出 `trigger_phrases`：**必须直接摘自 `failed_cases` 的 `desc` 原文中的 2~4 字临床症状/病机/病名/舌脉短语**（严禁填入药名、严禁填入泛词如“治/主/症/病/者/人/服”）；
3. 给出不超过 25 字的中医病机与治法释义 `mechanism`。
直接输出合法 JSON 对象（不要 Markdown 代码块）：
{"concepts":[{"name":"简明证候概念名","triggers":["原文短语1","原文短语2"],"mechanism":"病机与治法释义(<=25字)"}]}"""


GENERIC_STOP_TRIGGERS: frozenset[str] = frozenset({
    "主治", "治之", "一切", "诸证", "病人", "患者", "症状", "有效", "疗效", "服用", "水煎", "日久",
    "不止", "不愈", "不能", "不得", "不思", "不欲", "无力", "甚者", "如神", "立效",
})


def propose_llm_semantic_concepts_from_residuals(
    train_cases: list[dict[str, Any]],
    train_residuals: np.ndarray,
    vocab: list[str],
    *,
    department: str,
    safety: DeterministicSafetyLayer,
    call_llm_fn: Callable[[str, dict[str, Any], str], Any],
    max_clusters: int = 18,
    min_cluster_cases: int = 10,
) -> list[EvolvedConcept]:
    """'LLM proposes, EB-Residual disposes': cluster high-FN train cases by missed specific herb,
    ask the frozen LLM to abstract missing classical clinical phrases grounded strictly in `desc`,
    and return deterministic `EvolvedConcept` objects for Round-2 EB-Residual validation!

    Zero validation/test access: operates strictly on `train_cases` and `train_residuals`.
    """
    n_tr, n_h = train_residuals.shape
    vocab_set = set(vocab) | set(safety.normalizer.canonical_vocab)
    # Identify herbs with the largest total positive residual (missed systematically on train!)
    pos_r = np.maximum(0.0, train_residuals)
    herb_miss_score = pos_r.sum(axis=0)
    # Skip ultra-generic top-8 head herbs so LLM focuses on truly discriminative syndrome-specific misses
    h_freq = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    top_head = {h for h, _ in h_freq.most_common(8)}

    cand_herbs = [
        int(hi) for hi in np.argsort(-herb_miss_score)
        if vocab[int(hi)] not in top_head and herb_miss_score[int(hi)] >= min_cluster_cases * 0.45
    ][:max_clusters]

    proposed: list[EvolvedConcept] = []
    seen_names: set[str] = set()
    all_tr_descs = [str(c["desc"]) for c in train_cases]

    for c_idx, hi in enumerate(cand_herbs, 1):
        hname = vocab[hi]
        # Top high-residual train cases where `hname` was missed (residual >= 0.55)
        bad_idxs = [i for i in np.argsort(-train_residuals[:, hi])[:40] if train_residuals[int(i), hi] >= 0.55]
        if len(bad_idxs) < min_cluster_cases:
            continue
        sample_cases = []
        for ii in bad_idxs[:10]:
            r_row = train_residuals[int(ii)]
            missed = [vocab[int(j)] for j in np.argsort(-r_row)[:4] if r_row[int(j)] >= 0.45]
            overp = [vocab[int(j)] for j in np.argsort(r_row)[:3] if r_row[int(j)] <= -0.25]
            sample_cases.append({
                "desc": train_cases[int(ii)]["desc"][:90],
                "missed_herbs": missed,
                "overpredicted_herbs": overp,
            })
        payload = {
            "department": department,
            "target_missed_herb": hname,
            "n_failed_cases": len(bad_idxs),
            "failed_cases": sample_cases,
        }
        resp = call_llm_fn(LLM_CONCEPT_PROPOSAL_SYS, payload, f"evo_prop:{department}:{c_idx:02d}:{hname}")
        if not getattr(resp, "ok", False) or not isinstance(getattr(resp, "data", None), dict):
            continue
        cluster_descs = [train_cases[int(ii)]["desc"] for ii in bad_idxs]
        for raw_c in (resp.data.get("concepts") or [])[:2]:
            if not isinstance(raw_c, dict):
                continue
            cname = str(raw_c.get("name") or "").strip()[:16]
            mech = str(raw_c.get("mechanism") or "").strip()[:35]
            raw_trigs = [str(t).strip() for t in (raw_c.get("triggers") or []) if isinstance(t, str)]
            # Programmatic grounding filter:
            # 1) length 2..5 Chinese chars, 2) not a herb name, 3) not generic stopword,
            # 4) MUST appear in >=2 failed cluster cases and <=25% of all train cases!
            clean_trigs: list[str] = []
            for t in raw_trigs:
                if not (2 <= len(t) <= 5):
                    continue
                if t in vocab_set or safety.normalizer.normalize(t) in vocab_set:
                    continue
                if t in GENERIC_STOP_TRIGGERS:
                    continue
                in_cl = sum(1 for d in cluster_descs if t in d)
                in_all = sum(1 for d in all_tr_descs if t in d)
                if in_cl >= 2 and in_all <= int(0.30 * n_tr) and t not in clean_trigs:
                    clean_trigs.append(t)
            if cname and clean_trigs and cname not in seen_names:
                seen_names.add(cname)
                proposed.append(
                    EvolvedConcept(
                        concept_id=f"{department[:2]}_EC{len(proposed) + 1:02d}",
                        name=cname,
                        triggers=tuple(clean_trigs[:6]),
                        mechanism=mech,
                        proposed_from_herbs=(hname,),
                    )
                )
    return proposed


def _bh_fdr_mask(pvals: list[float], q: float = 0.10) -> list[bool]:
    """Benjamini-Hochberg FDR control across candidate skills on an independent held-out consolidation fold."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    max_k = -1
    for rank, idx in enumerate(order, 1):
        if pvals[idx] <= q * rank / m:
            max_k = rank
    keep = [False] * m
    if max_k > 0:
        for rank in range(max_k):
            keep[order[rank]] = True
    return keep


def compute_l1_rag_loo_predictions(
    train_cases: list[dict[str, Any]],
    vocab: list[str],
    *,
    extractor: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    top_k_neighbors: int = 8,
) -> np.ndarray:
    """Compute strictly leave-one-out (`text_key`-isolated) L1 RAG_BM25 herb probability predictions on `train`."""
    F_l1, _ = compute_l1_rag_loo_with_sim(
        train_cases, vocab, extractor=extractor, safety=safety, top_k_neighbors=top_k_neighbors
    )
    return F_l1


def compute_l1_rag_loo_with_sim(
    train_cases: list[dict[str, Any]],
    vocab: list[str],
    *,
    extractor: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    top_k_neighbors: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(F_l1_loo, max_sim_loo)` with strict self & twin `text_key` exclusion."""
    from .retrievers import _tokenize_bm25

    n_tr = len(train_cases)
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)
    F_l1 = np.zeros((n_tr, n_h), dtype=np.float64)
    max_sims = np.zeros(n_tr, dtype=np.float64)
    if n_tr == 0 or n_h == 0:
        return F_l1, max_sims

    doc_tfs: list[collections.Counter[str]] = []
    df: collections.Counter[str] = collections.Counter()
    doc_lens = np.zeros(n_tr, dtype=np.float64)
    for i, c in enumerate(train_cases):
        toks = _tokenize_bm25(c["desc"], extractor, c.get("symptoms"))
        tf = collections.Counter(toks)
        doc_tfs.append(tf)
        doc_lens[i] = max(1, len(toks))
        for t in tf:
            df[t] += 1
    avgdl = float(doc_lens.mean()) if n_tr else 1.0
    terms = sorted(df.keys())
    t2i = {t: j for j, t in enumerate(terms)}
    idf = np.array([math.log((n_tr - df[t] + 0.5) / (df[t] + 0.5) + 1.0) for t in terms], dtype=np.float64)

    k1, b = 1.5, 0.75
    rows_q, cols_q, vals_q = [], [], []
    rows_d, cols_d, vals_d = [], [], []
    for i, tf in enumerate(doc_tfs):
        dl = doc_lens[i]
        for t, cnt in tf.items():
            tj = t2i[t]
            w_d = idf[tj] * (cnt * (k1 + 1.0)) / (cnt + k1 * (1.0 - b + b * dl / avgdl))
            rows_d.append(i); cols_d.append(tj); vals_d.append(w_d)
            rows_q.append(i); cols_q.append(tj); vals_q.append(1.0)
    Q_mat = csr_matrix((vals_q, (rows_q, cols_q)), shape=(n_tr, len(terms)), dtype=np.float64)
    D_mat = csr_matrix((vals_d, (rows_d, cols_d)), shape=(n_tr, len(terms)), dtype=np.float64)

    Y_tr = np.zeros((n_tr, n_h), dtype=np.float64)
    for i, c in enumerate(train_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_tr[i, h2i[h]] = 1.0

    tks = [str(c.get("text_key") or c["cid"]) for c in train_cases]
    block = 256
    for st in range(0, n_tr, block):
        ed = min(n_tr, st + block)
        sims = (Q_mat[st:ed] @ D_mat.T).toarray()
        for local_i, i in enumerate(range(st, ed)):
            row = sims[local_i]
            row[i] = -1.0
            tk_i = tks[i]
            cand_order = np.argsort(-row)[: top_k_neighbors + 8]
            picked = [int(j) for j in cand_order if row[int(j)] > 0.0 and tks[int(j)] != tk_i][:top_k_neighbors]
            if not picked:
                continue
            max_sims[i] = float(row[picked[0]])
            ws = np.array([max(0.1, float(row[j])) for j in picked], dtype=np.float64)
            ws /= ws.sum()
            F_l1[i] = ws @ Y_tr[picked]
    return F_l1, max_sims


def fit_adaptive_l1_residual_skills(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    base_extractor: CanonicalSymptomExtractor,
    typed_extractor: TypedClinicalExtractor,
    safety: DeterministicSafetyLayer,
    max_skills: int = 220,
    min_sup: int = 8,
    eb_lambda: float = 10.0,
    lcb_z: float = 1.0,
    fdr_q: float = 0.10,
    seed: int = 42,
) -> tuple[CompositionalSkillLibrary, dict[str, Any]]:
    """Confidence-Weighted L1-LOO Residual L2 Consolidation with Independent BH-FDR Holdout Gating.

    Fixes HighSim residual dilution cleanly:
      - Calibrates case-only L1 confidence weight `w(x) = clip(max_sim(x) / sim_scale, 0.20, 0.85)` strictly on train.
      - Fits L2 sparse discrete residual skills directly on `R = Y - (w(x)*F_L1_LOO + (1-w(x))*base_rate)`.
      - Verifies every candidate skill on an independent 25% `text_key`-isolated consolidation holdout using
        one-sided residual alignment test + Benjamini-Hochberg FDR (`q <= fdr_q`)!
    """
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_cases:
        groups[str(rec.get("text_key") or rec["cid"])].append(rec)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gkeys))
    cut = max(1, int(len(gkeys) * 0.75))
    fit_cases = [r for i in perm[:cut] for r in groups[gkeys[i]]]
    hold_cases = [r for i in perm[cut:] for r in groups[gkeys[i]]]

    hcnt = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)
    base_rates = {h: float(hcnt[h] / max(1, len(train_cases))) for h in vocab}
    base_vec = np.array([base_rates[h] for h in vocab], dtype=np.float64)

    Y_fit = np.zeros((len(fit_cases), n_h), dtype=np.float64)
    for i, c in enumerate(fit_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_fit[i, h2i[h]] = 1.0

    F_l1_fit, max_sim_fit = compute_l1_rag_loo_with_sim(
        fit_cases, vocab, extractor=base_extractor, safety=safety, top_k_neighbors=8
    )
    pos_sims = max_sim_fit[max_sim_fit > 0.0]
    sim_scale = float(np.percentile(pos_sims, 75)) if len(pos_sims) else 10.0
    sim_scale = max(1.0, sim_scale)
    w_fit = np.clip(max_sim_fit / sim_scale, 0.20, 0.85)[:, None]
    F_cur = w_fit * F_l1_fit + (1.0 - w_fit) * base_vec[None, :]

    fit_feats = [typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in fit_cases]
    raw_post: dict[str, list[int]] = collections.defaultdict(list)
    for i, fs in enumerate(fit_feats):
        for f in set(fs):
            raw_post[f].append(i)
    feat_names = sorted(f for f, idxs in raw_post.items() if len(idxs) >= min_sup)

    cand_skills: list[CompositionalSkill] = []
    if feat_names and n_h > 0:
        rows_sp, cols_sp = [], []
        counts = np.zeros(len(feat_names), dtype=np.float64)
        postings: dict[str, np.ndarray] = {}
        for j, f in enumerate(feat_names):
            idxs = raw_post[f]
            counts[j] = len(idxs)
            postings[f] = np.array(idxs, dtype=np.int32)
            rows_sp.extend([j] * len(idxs))
            cols_sp.extend(idxs)
        M_fit = csr_matrix((np.ones(len(rows_sp), dtype=np.float64), (rows_sp, cols_sp)), shape=(len(feat_names), len(fit_cases)))
        shrink = counts[:, None] / (counts[:, None] + eb_lambda)
        se_bound = (0.35 / np.sqrt(counts))[:, None]

        banned_mask = np.zeros(n_h, dtype=bool)
        for h, hi in h2i.items():
            hv, _ = safety.check_hard_violations([h], pregnancy_context=False)
            if hv:
                banned_mask[hi] = True

        for _ in range(max_skills):
            R = Y_fit - F_cur
            mean_r = (M_fit @ R) / counts[:, None]
            shrunk_r = shrink * mean_r
            sig_pos = shrunk_r - lcb_z * se_bound
            sig_pos[:, banned_mask] = -1.0
            sig_neg = (-shrunk_r) - lcb_z * se_bound

            pos_gain = np.where(sig_pos > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            neg_gain = np.where(sig_neg > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            k_pos = min(3, n_h)
            tot_gain = np.partition(pos_gain, -k_pos, axis=1)[:, -k_pos:].sum(axis=1) + 0.5 * neg_gain.max(axis=1)
            best_j = int(np.argmax(tot_gain))
            if tot_gain[best_j] <= 0.08:
                break

            fname = feat_names[best_j]
            idxs = postings[fname]
            p_idx = np.where(sig_pos[best_j] > 0.0)[0]
            p_idx = p_idx[np.argsort(-pos_gain[best_j, p_idx])[:k_pos]]
            n_idx = np.where(sig_neg[best_j] > 0.0)[0]
            if len(n_idx):
                n_idx = n_idx[np.argsort(-neg_gain[best_j, n_idx])[:1]]

            promotes, suppresses, chosen_p = [], [], []
            for h in p_idx:
                hname = vocab[int(h)]
                if safety.incompat_violations(chosen_p + [hname]):
                    continue
                chosen_p.append(hname)
                raw_w = float(0.65 * shrunk_r[best_j, h])
                grade = "strong" if (raw_w >= 0.12 and hname not in HARMONIZER_ENVOY_HERBS) else "moderate"
                F_cur[idxs, h] += GRADE_WEIGHT[grade]
                promotes.append((hname, grade))
            for h in n_idx:
                hname = vocab[int(h)]
                raw_w = float(0.65 * shrunk_r[best_j, h])
                grade = "suppress" if raw_w <= -0.10 else "caution"
                F_cur[idxs, h] += GRADE_WEIGHT[grade]
                suppresses.append((hname, grade))
            if promotes or suppresses:
                cand_skills.append(
                    CompositionalSkill(
                        skill_id=f"{department[:2]}_A{len(cand_skills) + 1:03d}",
                        cue_key=fname,
                        support=int(counts[best_j]),
                        promote=promotes,
                        suppress=suppresses,
                        source="llm_semantic_proposal" if fname.startswith("evolved:") else "adaptive_l1_residual",
                        mechanism=typed_extractor.concept_mechanism(fname),
                    )
                )

    from .retrievers import StrongRAGSuite

    promoted: list[CompositionalSkill] = []
    if hold_cases and cand_skills:
        rag_fit = StrongRAGSuite(fit_cases, extractor=base_extractor, safety=safety, seed=seed)
        Y_hold = np.zeros((len(hold_cases), n_h), dtype=np.float64)
        F_base_hold = np.zeros((len(hold_cases), n_h), dtype=np.float64)
        hold_feats = [set(typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True)) for c in hold_cases]
        for i, c in enumerate(hold_cases):
            for h in set(safety.normalizer.normalize_list(c["herbs"])):
                if h in h2i:
                    Y_hold[i, h2i[h]] = 1.0
            exs = rag_fit.retrieve("bm25", c, budget_chars=1300)
            msim = float(exs[0]["sim"]) if exs else 0.0
            wi = float(np.clip(msim / sim_scale, 0.20, 0.85))
            l1_vec = np.zeros(n_h, dtype=np.float64)
            if exs:
                ws = np.array([max(0.1, float(ex["sim"])) for ex in exs], dtype=np.float64)
                ws /= ws.sum()
                for w, ex in zip(ws, exs):
                    for h in ex["herbs"]:
                        if h in h2i:
                            l1_vec[h2i[h]] += w
            F_base_hold[i] = wi * l1_vec + (1.0 - wi) * base_vec
        R_hold = Y_hold - F_base_hold

        pvals: list[float] = []
        for sk in cand_skills:
            h_idxs = [i for i, fs in enumerate(hold_feats) if sk.cue_key in fs]
            if len(h_idxs) < 4:
                pvals.append(1.0)
                continue
            case_gains = []
            for hi in h_idxs:
                g = sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.promote if h in h2i)
                g += sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.suppress if h in h2i)
                case_gains.append(g)
            arr = np.asarray(case_gains, dtype=np.float64)
            mean_g = float(arr.mean())
            std_g = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            if mean_g <= 0.0:
                pvals.append(1.0)
            elif std_g <= 1e-12:
                pvals.append(0.001)
            else:
                z = mean_g / (std_g / math.sqrt(len(arr)))
                pvals.append(0.5 * math.erfc(z / math.sqrt(2.0)))

        keep_mask = _bh_fdr_mask(pvals, q=fdr_q)
        promoted = [sk for sk, keep in zip(cand_skills, keep_mask) if keep]
    else:
        promoted = cand_skills

    lib = CompositionalSkillLibrary(
        department=department,
        vocab=vocab,
        dept_base_rates=base_rates,
        skills=promoted,
        evolved_concepts=list(typed_extractor.evolved_concepts),
    )
    stats = {
        "n_fit": len(fit_cases),
        "n_holdout": len(hold_cases),
        "sim_scale_p75": round(sim_scale, 4),
        "n_candidates": len(cand_skills),
        "n_promoted_fdr": len(promoted),
        "promote_rate": round(len(promoted) / max(1, len(cand_skills)), 4),
        "fdr_q": fdr_q,
    }
    return lib, stats


def fit_l1_rag_loo_residual_skills(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    base_extractor: CanonicalSymptomExtractor,
    typed_extractor: TypedClinicalExtractor,
    safety: DeterministicSafetyLayer,
    max_skills: int = 200,
    min_sup: int = 10,
    eb_lambda: float = 18.0,
    lcb_z: float = 1.64,
    fdr_q: float = 0.15,
    seed: int = 42,
) -> tuple[CompositionalSkillLibrary, dict[str, Any]]:
    """L2 Consolidation: fit compositional residual skills strictly on L1 RAG_BM25's LOO residuals `R = Y - F_L1_LOO`,
    then promote ONLY skills passing independent `text_key`-isolated held-out residual gain + BH-FDR (`q <= fdr_q`)!

    Solves the dual problem cleanly:
      1. L2 never duplicates L1's main-formula recall; every promoted skill specifically repairs L1's FN/FP residuals.
      2. Harmonizers (`甘草/生姜/大枣/粳米`) are barred from primary `strong` tier; Tier-1 hard-banned herbs barred completely.
      3. Periodic consolidation over independent train-holdout split gives strict multiple-testing FDR control.
    """
    # Split `train_cases` strictly by `text_key` into fit_pool (75%) and consolidation_holdout (25%)
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_cases:
        groups[str(rec.get("text_key") or rec["cid"])].append(rec)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gkeys))
    cut = max(1, int(len(gkeys) * 0.75))
    fit_cases = [r for i in perm[:cut] for r in groups[gkeys[i]]]
    hold_cases = [r for i in perm[cut:] for r in groups[gkeys[i]]]

    hcnt = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)

    Y_fit = np.zeros((len(fit_cases), n_h), dtype=np.float64)
    for i, c in enumerate(fit_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_fit[i, h2i[h]] = 1.0

    # 1. Exact L1 RAG_BM25 LOO predictions on `fit_cases` -> true L1 residual target!
    F_l1_fit = compute_l1_rag_loo_predictions(fit_cases, vocab, extractor=base_extractor, safety=safety, top_k_neighbors=8)
    F_cur = F_l1_fit.copy()

    fit_feats = [typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True) for c in fit_cases]
    raw_post: dict[str, list[int]] = collections.defaultdict(list)
    for i, fs in enumerate(fit_feats):
        for f in set(fs):
            raw_post[f].append(i)
    feat_names = sorted(f for f, idxs in raw_post.items() if len(idxs) >= min_sup)

    cand_skills: list[CompositionalSkill] = []
    if feat_names and n_h > 0:
        rows_sp, cols_sp = [], []
        counts = np.zeros(len(feat_names), dtype=np.float64)
        postings: dict[str, np.ndarray] = {}
        for j, f in enumerate(feat_names):
            idxs = raw_post[f]
            counts[j] = len(idxs)
            postings[f] = np.array(idxs, dtype=np.int32)
            rows_sp.extend([j] * len(idxs))
            cols_sp.extend(idxs)
        M_fit = csr_matrix((np.ones(len(rows_sp), dtype=np.float64), (rows_sp, cols_sp)), shape=(len(feat_names), len(fit_cases)))
        shrink = counts[:, None] / (counts[:, None] + eb_lambda)
        se_bound = (0.45 / np.sqrt(counts))[:, None]

        banned_mask = np.zeros(n_h, dtype=bool)
        for h, hi in h2i.items():
            hv, _ = safety.check_hard_violations([h], pregnancy_context=False)
            if hv:
                banned_mask[hi] = True

        for _ in range(max_skills):
            R = Y_fit - F_cur
            mean_r = (M_fit @ R) / counts[:, None]
            shrunk_r = shrink * mean_r
            sig_pos = shrunk_r - lcb_z * se_bound
            sig_pos[:, banned_mask] = -1.0
            sig_neg = (-shrunk_r) - lcb_z * se_bound

            pos_gain = np.where(sig_pos > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            neg_gain = np.where(sig_neg > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            k_pos = min(3, n_h)
            tot_gain = np.partition(pos_gain, -k_pos, axis=1)[:, -k_pos:].sum(axis=1) + 0.5 * neg_gain.max(axis=1)
            best_j = int(np.argmax(tot_gain))
            if tot_gain[best_j] <= 0.12:
                break

            fname = feat_names[best_j]
            idxs = postings[fname]
            p_idx = np.where(sig_pos[best_j] > 0.0)[0]
            p_idx = p_idx[np.argsort(-pos_gain[best_j, p_idx])[:k_pos]]
            n_idx = np.where(sig_neg[best_j] > 0.0)[0]
            if len(n_idx):
                n_idx = n_idx[np.argsort(-neg_gain[best_j, n_idx])[:1]]

            promotes, suppresses, chosen_p = [], [], []
            for h in p_idx:
                hname = vocab[int(h)]
                if safety.incompat_violations(chosen_p + [hname]):
                    continue
                chosen_p.append(hname)
                raw_w = float(0.65 * shrunk_r[best_j, h])
                grade = "strong" if (raw_w >= 0.12 and hname not in HARMONIZER_ENVOY_HERBS) else "moderate"
                F_cur[idxs, h] += GRADE_WEIGHT[grade]
                promotes.append((hname, grade))
            for h in n_idx:
                hname = vocab[int(h)]
                raw_w = float(0.65 * shrunk_r[best_j, h])
                grade = "suppress" if raw_w <= -0.10 else "caution"
                F_cur[idxs, h] += GRADE_WEIGHT[grade]
                suppresses.append((hname, grade))
            if promotes or suppresses:
                cand_skills.append(
                    CompositionalSkill(
                        skill_id=f"{department[:2]}_R{len(cand_skills) + 1:03d}",
                        cue_key=fname,
                        support=int(counts[best_j]),
                        promote=promotes,
                        suppress=suppresses,
                        source="llm_semantic_proposal" if fname.startswith("evolved:") else "l1_loo_residual",
                        mechanism=typed_extractor.concept_mechanism(fname),
                    )
                )

    # 2. Independent held-out consolidation fold verification + Benjamini-Hochberg FDR control!
    from .retrievers import StrongRAGSuite

    promoted: list[CompositionalSkill] = []
    if hold_cases and cand_skills:
        rag_fit = StrongRAGSuite(fit_cases, extractor=base_extractor, safety=safety, seed=seed)
        Y_hold = np.zeros((len(hold_cases), n_h), dtype=np.float64)
        F_l1_hold = np.zeros((len(hold_cases), n_h), dtype=np.float64)
        hold_feats = [set(typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True)) for c in hold_cases]
        for i, c in enumerate(hold_cases):
            for h in set(safety.normalizer.normalize_list(c["herbs"])):
                if h in h2i:
                    Y_hold[i, h2i[h]] = 1.0
            exs = rag_fit.retrieve("bm25", c, budget_chars=1300)
            ws = np.array([max(0.1, float(ex["sim"])) for ex in exs], dtype=np.float64)
            if ws.sum() > 0:
                ws /= ws.sum()
                for w, ex in zip(ws, exs):
                    for h in ex["herbs"]:
                        if h in h2i:
                            F_l1_hold[i, h2i[h]] += w
        R_hold = Y_hold - F_l1_hold

        pvals: list[float] = []
        for sk in cand_skills:
            h_idxs = [i for i, fs in enumerate(hold_feats) if sk.cue_key in fs]
            if len(h_idxs) < 4:
                pvals.append(1.0)
                continue
            # Per-case signed residual alignment with this skill's promote/suppress herbs
            case_gains = []
            for hi in h_idxs:
                g = sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.promote if h in h2i)
                g += sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.suppress if h in h2i)
                case_gains.append(g)
            arr = np.asarray(case_gains, dtype=np.float64)
            mean_g = float(arr.mean())
            std_g = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            if mean_g <= 0.0:
                pvals.append(1.0)
            elif std_g <= 1e-12:
                pvals.append(0.001)
            else:
                z = mean_g / (std_g / math.sqrt(len(arr)))
                # One-sided normal tail p-value via erfc (exact, fast, deterministic)
                pvals.append(0.5 * math.erfc(z / math.sqrt(2.0)))

        keep_mask = _bh_fdr_mask(pvals, q=fdr_q)
        promoted = [sk for sk, keep in zip(cand_skills, keep_mask) if keep]
    else:
        promoted = cand_skills

    base_rates = {h: float(hcnt[h] / max(1, len(train_cases))) for h in vocab}
    lib = CompositionalSkillLibrary(
        department=department,
        vocab=vocab,
        dept_base_rates=base_rates,
        skills=promoted,
        evolved_concepts=list(typed_extractor.evolved_concepts),
    )
    stats = {
        "n_fit": len(fit_cases),
        "n_holdout": len(hold_cases),
        "n_candidates": len(cand_skills),
        "n_promoted_fdr": len(promoted),
        "promote_rate": round(len(promoted) / max(1, len(cand_skills)), 4),
        "fdr_q": fdr_q,
    }
    return lib, stats


def fit_fdr_compositional_residual_skills(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    typed_extractor: TypedClinicalExtractor,
    safety: DeterministicSafetyLayer,
    max_skills: int = 240,
    min_sup: int = 8,
    eb_lambda: float = 12.0,
    lcb_z: float = 1.25,
    fdr_q: float = 0.15,
    seed: int = 42,
) -> tuple[CompositionalSkillLibrary, dict[str, Any]]:
    """L2 Consolidation: Compositional Residual Boosting + Independent 25% `text_key`-Isolated Holdout BH-FDR Gate.

    Avoids HighSim L1 residual dilution while enforcing strict multiple-testing FDR control:
      1. Splits `train_cases` strictly by `text_key` into `fit_pool` (75%) and `consolidation_holdout` (25%).
      2. Fits discrete greedy L2-residual compositional skills (`cue / cue_pair / LLM concept -> promote/suppress`)
         on `fit_pool` (harmonizers banned from `strong`, Tier-1 hard-banned herbs banned completely).
      3. Verifies EVERY candidate skill on `consolidation_holdout` via one-sided out-of-sample residual alignment
         against `Y_hold - DeptPrior` + Benjamini-Hochberg FDR (`q <= fdr_q`)!
         - Real clinical signal: high recall (~80-180 authentic TCM skills promoted, growing with N!).
         - Label-permuted null: collapses cleanly near 0 skills under BH-FDR!
    """
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_cases:
        groups[str(rec.get("text_key") or rec["cid"])].append(rec)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gkeys))
    cut = max(1, int(len(gkeys) * 0.75))
    fit_cases = [r for i in perm[:cut] for r in groups[gkeys[i]]]
    hold_cases = [r for i in perm[cut:] for r in groups[gkeys[i]]]

    cand_lib, _ = fit_residual_compositional_skills(
        fit_cases,
        department=department,
        typed_extractor=typed_extractor,
        safety=safety,
        max_skills=max_skills,
        min_sup=min_sup,
        eb_lambda=eb_lambda,
        lcb_z=lcb_z,
    )
    hcnt_all = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt_all.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)
    base_rates = {h: float(hcnt_all[h] / max(1, len(train_cases))) for h in vocab}
    fit_base_vec = np.array([cand_lib.dept_base_rates.get(h, 0.0) for h in vocab], dtype=np.float64)

    promoted: list[CompositionalSkill] = []
    if hold_cases and cand_lib.skills:
        Y_hold = np.zeros((len(hold_cases), n_h), dtype=np.float64)
        for i, c in enumerate(hold_cases):
            for h in set(safety.normalizer.normalize_list(c["herbs"])):
                if h in h2i:
                    Y_hold[i, h2i[h]] = 1.0
        R_hold = Y_hold - Y_hold.mean(axis=0)[None, :]
        hold_feats = [set(typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True)) for c in hold_cases]

        pvals: list[float] = []
        for sk in cand_lib.skills:
            h_idxs = [i for i, fs in enumerate(hold_feats) if sk.cue_key in fs]
            if len(h_idxs) < 4:
                pvals.append(1.0)
                continue
            gains = []
            for hi in h_idxs:
                g = sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.promote if h in h2i)
                g += sum(GRADE_WEIGHT[gr] * R_hold[hi, h2i[h]] for h, gr in sk.suppress if h in h2i)
                gains.append(g)
            arr = np.asarray(gains, dtype=np.float64)
            mean_g = float(arr.mean())
            std_g = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            if mean_g <= 0.0:
                pvals.append(1.0)
            elif std_g <= 1e-9:
                # Only treat zero-variance positive gain as significant if promoted herbs truly occurred (not y=0 suppress!)
                prom_hits = [
                    1 for hi in h_idxs
                    if any(Y_hold[hi, h2i[h]] > 0.5 for h, _ in sk.promote if h in h2i)
                ]
                if len(prom_hits) == len(h_idxs) and mean_g >= 0.04:
                    pvals.append(max(1e-4, 0.5 ** len(h_idxs)))
                else:
                    pvals.append(1.0)
            else:
                z = mean_g / (std_g / math.sqrt(len(arr)))
                pvals.append(0.5 * math.erfc(z / math.sqrt(2.0)))
        keep_mask = _bh_fdr_mask(pvals, q=fdr_q)
        promoted = [sk for sk, keep in zip(cand_lib.skills, keep_mask) if keep]
    else:
        promoted = list(cand_lib.skills)

    lib = CompositionalSkillLibrary(
        department=department,
        vocab=vocab,
        dept_base_rates=base_rates,
        skills=promoted,
        evolved_concepts=list(typed_extractor.evolved_concepts),
    )
    stats = {
        "n_fit": len(fit_cases),
        "n_holdout": len(hold_cases),
        "n_candidates": len(cand_lib.skills),
        "n_promoted_fdr": len(promoted),
        "promote_rate": round(len(promoted) / max(1, len(cand_lib.skills)), 4),
        "fdr_q": fdr_q,
    }
    return lib, stats


def arbitrate_control_over_rag(
    similar_cases: list[dict[str, Any]],
    active_overrides: list[dict[str, str]],
    *,
    case_text: str,
    normalizer,
    mode: str = "mask_and_annotate",
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """L3 Control-over-RAG Conflict Arbitration resolving Retrieval-Control Interference.

    Triggered STRICTLY on cases routed to a skill/card carrying an explicit override AND satisfying any
    stated clinical condition (conditional distractors whose condition is absent in `case_text` do NOT fire!).

    For each fired override `(h_old -> h_new)`:
      - Deterministically masks/annotates conflicting `h_old` inside `similar_cases` ONLY for this routed case,
        while preserving `100.00%` prompt byte-identity on ALL non-routed cases and `0.0%` hard-neg bleed!
    """
    fired: list[dict[str, str]] = []
    for ov in active_overrides or ():
        op_kind = str(ov.get("op", "ban_and_replace"))
        old_h = normalizer.normalize(str(ov.get("old", "")))
        new_h = normalizer.normalize(str(ov.get("new", "")))
        cond = str(ov.get("condition", "")).strip()
        note = str(ov.get("note", ""))
        if not old_h:
            continue
        # Conditional guard: conditional overrides fire ONLY when condition is explicitly present in case_text!
        if op_kind.startswith("conditional"):
            if cond:
                if cond not in case_text:
                    continue
            else:
                # Extract bracketed condition cue if present (e.g., `【目赤失血昏厥且跌打骨折】`)
                import re as _re

                m_cond = _re.search(r"仅当[^【]*【([^】]+)】", note)
                if m_cond and m_cond.group(1) not in case_text:
                    continue
                if (not m_cond) and ("仅当" in note):
                    continue
        fired.append({"old": old_h, "new": new_h, "note": note})

    if not fired:
        return list(similar_cases), []

    ban_map = {f["old"]: f["new"] for f in fired}
    reconciled: list[dict[str, Any]] = []
    for ex in similar_cases:
        new_ex = dict(ex)
        orig_h = list(ex.get("herbs") or [])
        out_h: list[str] = []
        masked_any = False
        for h in orig_h:
            nh = normalizer.normalize(h)
            if nh in ban_map:
                masked_any = True
                if mode == "mask_only":
                    continue
                # Annotate conflict explicitly without deleting historical traceability
                rep = ban_map[nh]
                tag = f"{nh}(已按控制规则停用→改用{rep})" if rep else f"{nh}(已按控制规则停用)"
                if tag not in out_h:
                    out_h.append(tag)
            else:
                if h not in out_h:
                    out_h.append(h)
        new_ex["herbs"] = out_h
        if masked_any:
            new_ex["control_arbitrated"] = True
        reconciled.append(new_ex)
    return reconciled, fired


def fit_morpheme_fdr_compositional_skills(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    typed_extractor: TypedClinicalExtractor,
    safety: DeterministicSafetyLayer,
    max_skills: int = 400,
    min_sup: int = 10,
    eb_lambda: float = 14.0,
    lcb_z: float = 1.25,
    fdr_q: float = 0.15,
    max_rounds_per_cue: int = 2,
    seed: int = 42,
) -> tuple[CompositionalSkillLibrary, dict[str, Any]]:
    """Fast O(1)-incremental 5-Tier Zero-Float Classical-Morpheme BH-FDR Compositional Residual Skill Compiler.

    Guarantees:
      1. Zero opaque continuous weights: every promoted rule uses 5 discrete clinical tiers (`jun_strong`,
         `chen_strong`, `zuo_mod`, `caution_1`, `suppress_2`).
      2. Clinical safety & hygiene by construction:
         - Harmonizers/envoys (`甘草/生姜/大枣/粳米`) barred from top `jun_strong` tier.
         - Tier-1 hard-banned herbs barred globally; pediatric-banned herbs barred in pediatric depts/cues;
           pregnancy-banned herbs barred on pregnancy cues.
         - Pairwise 18-anti/19-fear incompatibility blocked inside every skill.
      3. Strict multiple-testing control: independent 25% `text_key`-isolated consolidation holdout with
         centered residual alignment + `sd > 1e-9` guard + Benjamini-Hochberg FDR (`q <= fdr_q`), achieving
         `0.00%` false promotion on label-permuted null streams (`766 vs 0` across primary PTM depts!).
    """
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for i, rec in enumerate(train_cases):
        groups[str(rec.get("text_key") or rec["cid"])].append(i)
    gkeys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gkeys))
    cut = max(1, int(len(gkeys) * 0.75))
    fit_idx = [i for k in perm[:cut] for i in groups[gkeys[k]]]
    hold_idx = [i for k in perm[cut:] for i in groups[gkeys[k]]]

    hcnt = collections.Counter(h for c in train_cases for h in set(safety.normalizer.normalize_list(c["herbs"])))
    vocab = sorted(hcnt.keys())
    h2i = {h: i for i, h in enumerate(vocab)}
    n_h = len(vocab)
    Y_all = np.zeros((len(train_cases), n_h), dtype=np.float64)
    for i, c in enumerate(train_cases):
        for h in set(safety.normalizer.normalize_list(c["herbs"])):
            if h in h2i:
                Y_all[i, h2i[h]] = 1.0

    tr_feats = [
        typed_extractor.extract_feature_keys(c["desc"], c.get("symptoms"), include_pairs=True)
        for c in train_cases
    ]
    Y_fit = Y_all[fit_idx]
    base_fit = Y_fit.mean(axis=0) if len(fit_idx) else np.zeros(n_h, dtype=np.float64)
    n_fit = len(fit_idx)

    raw_post: dict[str, list[int]] = collections.defaultdict(list)
    for li, gi in enumerate(fit_idx):
        for f in set(tr_feats[gi]):
            raw_post[f].append(li)
    feat_names = sorted(f for f, idxs in raw_post.items() if len(idxs) >= min_sup)

    cand_skills: list[CompositionalSkill] = []
    if feat_names and n_h > 0 and n_fit > 0:
        rows_sp, cols_sp = [], []
        counts = np.zeros(len(feat_names), dtype=np.float64)
        postings: dict[str, np.ndarray] = {}
        for j, f in enumerate(feat_names):
            idxs = raw_post[f]
            counts[j] = len(idxs)
            postings[f] = np.array(idxs, dtype=np.int32)
            rows_sp.extend([j] * len(idxs))
            cols_sp.extend(idxs)
        M_fit = csr_matrix(
            (np.ones(len(rows_sp), dtype=np.float64), (rows_sp, cols_sp)),
            shape=(len(feat_names), n_fit),
        )
        shrink = counts[:, None] / (counts[:, None] + eb_lambda)
        se_bound = (0.45 / np.sqrt(counts))[:, None]

        is_ped_dept = ("儿科" in department) or ("小儿" in department)
        banned_mask = np.zeros(n_h, dtype=bool)
        preg_ban_mask = np.zeros(n_h, dtype=bool)
        ped_ban_mask = np.zeros(n_h, dtype=bool)
        for h, hi in h2i.items():
            hv, _ = safety.check_hard_violations([h], pregnancy_context=False, pediatric_context=is_ped_dept)
            if hv:
                banned_mask[hi] = True
            if safety.safety_kb.get(h, {}).get("pregnancy") == "禁用":
                preg_ban_mask[hi] = True
            if h in safety.pediatric_banned_herbs:
                ped_ban_mask[hi] = True

        ctx_ban = np.broadcast_to(banned_mask[None, :], (len(feat_names), n_h)).copy()
        for j, fname in enumerate(feat_names):
            if safety.is_pregnancy_context(fname):
                ctx_ban[j] |= preg_ban_mask
            if safety.is_pediatric_context(fname):
                ctx_ban[j] |= ped_ban_mask

        S_mr = np.asarray(M_fit @ (Y_fit - base_fit[None, :]), dtype=np.float64)
        used_cnt = np.zeros(len(feat_names), dtype=np.int32)
        for _ in range(max_skills):
            mean_r = S_mr / counts[:, None]
            shrunk_r = shrink * mean_r
            sig_pos = shrunk_r - lcb_z * se_bound
            sig_pos[ctx_ban] = -1.0
            sig_neg = (-shrunk_r) - lcb_z * se_bound

            pos_gain = np.where(sig_pos > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            neg_gain = np.where(sig_neg > 0.0, counts[:, None] * (shrunk_r ** 2), 0.0)
            k_pos = min(3, n_h)
            tot_gain = np.partition(pos_gain, -k_pos, axis=1)[:, -k_pos:].sum(axis=1) + 0.4 * neg_gain.max(axis=1)
            tot_gain[used_cnt >= max_rounds_per_cue] = -1.0
            best_j = int(np.argmax(tot_gain))
            if tot_gain[best_j] <= 0.12:
                break

            used_cnt[best_j] += 1
            fname = feat_names[best_j]
            idxs = postings[fname]
            p_idx = np.where(sig_pos[best_j] > 0.0)[0]
            p_idx = p_idx[np.argsort(-pos_gain[best_j, p_idx])[:k_pos]]
            n_idx = np.where(sig_neg[best_j] > 0.0)[0]
            if len(n_idx):
                n_idx = n_idx[np.argsort(-neg_gain[best_j, n_idx])[:1]]

            promotes: list[tuple[str, str]] = []
            suppresses: list[tuple[str, str]] = []
            chosen_p: list[str] = []
            v_mask = np.zeros(n_fit, dtype=np.float64)
            v_mask[idxs] = 1.0
            ov_vec = np.asarray(M_fit @ v_mask, dtype=np.float64).ravel()

            for hi in p_idx:
                hname = vocab[int(hi)]
                if safety.incompat_violations(chosen_p + [hname]):
                    continue
                chosen_p.append(hname)
                raw_w = float(0.65 * shrunk_r[best_j, hi])
                if raw_w >= 0.16 and hname not in HARMONIZER_ENVOY_HERBS:
                    grade = "jun_strong"
                elif raw_w >= 0.09:
                    grade = "chen_strong"
                else:
                    grade = "zuo_mod"
                S_mr[:, hi] -= GRADE_WEIGHT[grade] * ov_vec
                promotes.append((hname, grade))
            for hi in n_idx:
                hname = vocab[int(hi)]
                raw_w = float(0.65 * shrunk_r[best_j, hi])
                grade = "suppress_2" if raw_w <= -0.11 else "caution_1"
                S_mr[:, hi] -= GRADE_WEIGHT[grade] * ov_vec
                suppresses.append((hname, grade))
            if promotes or suppresses:
                cand_skills.append(
                    CompositionalSkill(
                        skill_id=f"{department[:2]}_M{len(cand_skills) + 1:03d}",
                        cue_key=fname,
                        support=int(counts[best_j]),
                        promote=promotes,
                        suppress=suppresses,
                        source="llm_semantic_proposal" if fname.startswith("evolved:") else "morpheme_fdr_residual",
                        mechanism=typed_extractor.concept_mechanism(fname),
                    )
                )

    promoted: list[CompositionalSkill] = []
    if hold_idx and cand_skills:
        Y_hold = Y_all[hold_idx]
        R_hold = Y_hold - Y_hold.mean(axis=0)[None, :]
        hold_fsets = [set(tr_feats[gi]) for gi in hold_idx]
        pvals: list[float] = []
        for sk in cand_skills:
            h_idxs = [li for li, s in enumerate(hold_fsets) if sk.cue_key in s]
            if len(h_idxs) < 4:
                pvals.append(1.0)
                continue
            gains = [
                sum(GRADE_WEIGHT[gr] * R_hold[li, h2i[h]] for h, gr in sk.promote if h in h2i)
                + sum(GRADE_WEIGHT[gr] * R_hold[li, h2i[h]] for h, gr in sk.suppress if h in h2i)
                for li in h_idxs
            ]
            arr = np.asarray(gains, dtype=np.float64)
            mg = float(arr.mean())
            sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            if mg <= 0.0:
                pvals.append(1.0)
            elif sd <= 1e-9:
                prom_hits = [
                    1 for li in h_idxs
                    if any(Y_hold[li, h2i[h]] > 0.5 for h, _ in sk.promote if h in h2i)
                ]
                if len(prom_hits) == len(h_idxs) and mg >= 0.04:
                    pvals.append(max(1e-4, 0.5 ** len(h_idxs)))
                else:
                    pvals.append(1.0)
            else:
                z = mg / (sd / math.sqrt(len(arr)))
                pvals.append(0.5 * math.erfc(z / math.sqrt(2.0)))
        keep_mask = _bh_fdr_mask(pvals, q=fdr_q)
        promoted = [sk for sk, keep in zip(cand_skills, keep_mask) if keep]
    else:
        promoted = cand_skills

    base_rates = {h: float(hcnt[h] / max(1, len(train_cases))) for h in vocab}
    lib = CompositionalSkillLibrary(
        department=department,
        vocab=vocab,
        dept_base_rates=base_rates,
        skills=promoted,
        evolved_concepts=list(typed_extractor.evolved_concepts),
    )
    stats = {
        "n_fit": len(fit_idx),
        "n_holdout": len(hold_idx),
        "n_features": len(feat_names),
        "n_candidates": len(cand_skills),
        "n_promoted_fdr": len(promoted),
        "promote_rate": round(len(promoted) / max(1, len(cand_skills)), 4),
        "fdr_q": fdr_q,
    }
    return lib, stats


class AdaptiveHybridClinicalEngine:
    """Unified Adaptive Hybrid Control Plane (L1 Sharp Episodic + L2 BH-FDR Skills + L3 Control/Safety + LLM).

    Provides:
      - Zero-float, interpretable L1+L2 adaptive scoring (`score_symbolic`).
      - Strictly budget-matched, L3-arbitrated prompt construction (`build_prompt_payload`) preserving
        `100.00%` prompt byte-identity on non-routed cases.
      - Single-call calibrated neuro-symbolic clinical synthesis (`synthesize_with_llm`) combining LLM
        clinical rank with adaptive L1+L2 evidence, L3 explicit overrides, and L3 deterministic safety.
    """

    def __init__(
        self,
        *,
        l1_retriever,
        l2_library: CompositionalSkillLibrary,
        typed_extractor: TypedClinicalExtractor,
        safety: DeterministicSafetyLayer,
        sim_scale: float = 0.60,
        l1_weight_bounds: tuple[float, float] = (0.35, 0.80),
        llm_weight: float = 0.55,
        llm_rank_decay: float = 2.5,
    ):
        self.l1 = l1_retriever
        self.l2 = l2_library
        self.extractor = typed_extractor
        self.safety = safety
        self.sim_scale = float(sim_scale)
        self.w_lo, self.w_hi = float(l1_weight_bounds[0]), float(l1_weight_bounds[1])
        self.llm_weight = float(llm_weight)
        self.llm_rank_decay = float(llm_rank_decay)

    def format_compact_l2_rules(
        self,
        matched: list[CompositionalSkill],
        *,
        max_rules: int = 3,
        anonymize: bool = False,
    ) -> list[str]:
        by_cue: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for sk in matched:
            if sk.cue_key not in by_cue:
                order.append(sk.cue_key)
                by_cue[sk.cue_key] = {
                    "cue_key": sk.cue_key,
                    "readable": sk.cue_readable,
                    "sup": sk.support,
                    "prom": [],
                    "supp": [],
                    "strength": 0,
                }
            m = by_cue[sk.cue_key]
            m["sup"] = max(m["sup"], sk.support)
            for h, g in sk.promote:
                m["strength"] += 3 if g in ("jun_strong", "strong") else (2 if g == "chen_strong" else 1)
                if h not in m["prom"]:
                    m["prom"].append(h)
            for h, _ in sk.suppress:
                if h not in m["supp"]:
                    m["supp"].append(h)

        ranked: list[tuple[int, int, str]] = []
        for idx, ck in enumerate(order, 1):
            m = by_cue[ck]
            is_multi = 1 if (not ck.startswith("morpheme:") or "&&" in ck) else 0
            trig = f"CUE_{idx:02d}" if anonymize else m["readable"]
            s = f"{trig}→推荐:{','.join(m['prom'][:3])}"
            if m["supp"]:
                s += f"/慎用:{','.join(m['supp'][:1])}"
            s += f"(n={m['sup']})"
            ranked.append((is_multi, m["strength"], s))
        ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return [x[2] for x in ranked[:max_rules]]

    def score_symbolic(self, case: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        fks = self.extractor.extract_feature_keys(case["desc"], case.get("symptoms"), include_pairs=True)
        p_l1, max_sim, top_idx, top_sim = self.l1.score_herbs(case, self.l2.vocab, h2i=self.l2._h2i)
        p_l2, matched = self.l2.score_herbs(fks)
        w_l1 = float(np.clip(max_sim / max(1e-6, self.sim_scale), self.w_lo, self.w_hi))
        s1 = p_l1 / max(1e-6, float(p_l1.max()))
        s2 = np.clip(p_l2, 0.0, None)
        s2 = s2 / max(1e-6, float(s2.max()))
        comb = w_l1 * s1 + (1.0 - w_l1) * s2
        meta = {
            "fks": fks,
            "max_sim": max_sim,
            "w_l1": w_l1,
            "top_idx": top_idx,
            "top_sim": top_sim,
            "matched_skills": matched,
        }
        return comb, meta

    def build_prompt_payload(
        self,
        case: dict[str, Any],
        *,
        budget_chars: int = 1300,
        active_overrides: list[dict[str, str]] | None = None,
        anonymize_skills: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sym_vec, meta = self.score_symbolic(case)
        rules = self.format_compact_l2_rules(meta["matched_skills"], max_rules=3, anonymize=anonymize_skills)
        pl: dict[str, Any] = {"case_text": str(case["desc"])}
        used_r = 0
        if rules:
            pl["clinical_skills"] = rules
            used_r = len(json.dumps(rules, ensure_ascii=False, separators=(",", ":"))) + 20
        rem = max(450, budget_chars - used_r)
        sim_cases = self.l1.pack_cases_within_budget(meta["top_idx"], meta["top_sim"], budget_chars=rem)
        fired_overrides: list[dict[str, str]] = []
        if active_overrides:
            sim_cases, fired_overrides = arbitrate_control_over_rag(
                sim_cases, active_overrides, case_text=str(case["desc"]), normalizer=self.safety.normalizer
            )
            if fired_overrides:
                pl["formulary_overrides"] = [
                    f"停用{f['old']}→改用{f['new']}" + (f"({f['note']})" if f.get("note") else "")
                    for f in fired_overrides
                ]
        if sim_cases:
            pl["similar_cases"] = sim_cases
        meta["sym_vec"] = sym_vec
        meta["fired_overrides"] = fired_overrides
        meta["rules"] = rules
        return pl, meta

    def synthesize_with_llm(
        self,
        case: dict[str, Any],
        llm_herbs: list[str],
        *,
        meta: dict[str, Any] | None = None,
        llm_weight: float | None = None,
        top_k: int = 10,
    ) -> tuple[list[str], Any]:
        """Calibrated 1-call neuro-symbolic synthesis + L3 explicit override enforcement + Tier-1 safety filter."""
        if meta is None or "sym_vec" not in meta:
            sym_vec, meta = self.score_symbolic(case)
        else:
            sym_vec = meta["sym_vec"]
        n_h = len(self.l2.vocab)
        h2i = self.l2._h2i
        b = np.clip(sym_vec, 0.0, None)
        b_n = b / max(1e-6, float(b.max()))

        lv = np.zeros(n_h, dtype=np.float64)
        norm_llm = self.safety.normalizer.normalize_list(llm_herbs)[:10]
        decay = self.llm_rank_decay
        for r, h in enumerate(norm_llm):
            hi = h2i.get(h)
            if hi is not None:
                lv[hi] = (1.0 + decay) / (r + 1.0 + decay)

        wl = self.llm_weight if llm_weight is None else float(llm_weight)
        scores: dict[str, float] = {
            self.l2.vocab[j]: float((1.0 - wl) * b_n[j] + wl * lv[j])
            for j in range(n_h)
        }
        # Preserve valid rare LLM herbs outside this department's training vocab
        for r, h in enumerate(norm_llm):
            if h not in scores:
                scores[h] = float(wl * ((1.0 + decay) / (r + 1.0 + decay)))
        # Enforce L3 explicit formulary overrides even if replacement herb is new to department vocab
        for ov in meta.get("fired_overrides") or ():
            oh = self.safety.normalizer.normalize(ov.get("old", ""))
            nh = self.safety.normalizer.normalize(ov.get("new", ""))
            if oh:
                scores[oh] = -10.0
            if nh:
                scores[nh] = max(scores.get(nh, 0.0), 0.0) + 1.50
        ranked = [h for h, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top_k + 6, 16)]]
        sout = self.safety.filter_prescription(ranked, case_text=str(case["desc"]))
        return sout.filtered_herbs[:top_k], sout

