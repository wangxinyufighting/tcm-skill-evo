from __future__ import annotations

import collections
import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from tcm_evo.dual_skill.hlffy import CANONICAL_FA_SPECS

from .partitions import ROOT, CanonicalSymptomExtractor
from .router import FrozenSkillRouter, verify_content_edit_locality
from .safety import DeterministicSafetyLayer
from .schema import ClinicalBody, ClinicalSkillCard, EditOp, RoutingKey, apply_edit_op


def _load_pharmacopoeia_categories(root: Path = ROOT) -> dict[str, list[str]]:
    p = root / "kb" / "herb_pharmacopoeia.json"
    if not p.exists():
        return {}
    return dict((json.loads(p.read_text(encoding="utf-8")).get("categories")) or {})


def _load_classic_formulas(root: Path = ROOT) -> dict[str, list[dict[str, Any]]]:
    p = root / "kb" / "classic_formulas.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if raw.get("formula_versions"):
        return {k: list(v) for k, v in raw["formula_versions"].items()}
    return {
        k: [{"source": "《方剂学》规划教材标准方", "herbs": list(v)}]
        for k, v in (raw.get("formulas") or {}).items()
    }


def _infer_treatment_principle(herbs: list[str], herb_cats: dict[str, list[str]]) -> str:
    scores: collections.Counter[str] = collections.Counter()
    for idx, h in enumerate(herbs):
        w = 2 if idx < 3 else 1
        hcats = set(herb_cats.get(h) or [])
        for fa_label, cat_names, _ in CANONICAL_FA_SPECS:
            if hcats & set(cat_names):
                scores[fa_label.replace("法:", "")] += w
    if not scores:
        return "辨证调治"
    top = [k for k, _ in scores.most_common(2)]
    return "·".join(top)


HARMONIZER_HERBS: frozenset[str] = frozenset({"甘草", "生姜", "大枣", "粳米"})


def _match_classic_formula_detailed(
    core_herbs: list[str],
    classic_formulas: dict[str, Any],
) -> tuple[str, int, str, int, int]:
    """Strict verifiable classic formula matching (fixes B1):
    - Supports multi-source homonymous formula variants (`formula_versions`).
    - ALWAYS requires the formula's primary lead herb (`f_spec[0] in c_spec`).
    - ALWAYS requires genuine full-formula specific coverage (`>=50%` for <=6 herbs, `>=4` & `>=45%` for >6 herbs).
    Returns `(best_name, best_ov, best_source, best_total_spec, best_cov_pct)`.
    """
    cset = set(core_herbs)
    c_spec = cset - HARMONIZER_HERBS
    best_name, best_ov, best_src, best_tot, best_ratio = "", 0, "", 0, 0.0
    for fname, entry in classic_formulas.items():
        if not entry:
            continue
        if isinstance(entry, list) and entry and isinstance(entry[0], str):
            variants = [{"source": "《方剂学》规划教材标准方", "herbs": entry}]
        elif isinstance(entry, list):
            variants = entry
        else:
            continue
        for var in variants:
            fherbs = list(var.get("herbs") or [])
            src = str(var.get("source") or "《方剂学》规划教材标准方")
            f_spec = [h for h in fherbs if h not in HARMONIZER_HERBS]
            if not f_spec:
                continue
            has_lead = f_spec[0] in c_spec
            if not has_lead:
                continue
            spec_ov = len(c_spec & set(f_spec))
            n_spec = len(f_spec)
            min_spec_req = 2 if n_spec <= 3 else (3 if n_spec <= 6 else 4)
            cov = spec_ov / float(n_spec)
            min_cov = 0.50 if n_spec <= 6 else 0.45
            if spec_ov >= min_spec_req and cov >= min_cov:
                if cov > best_ratio or (cov == best_ratio and spec_ov > best_ov):
                    best_name, best_ov, best_src, best_tot, best_ratio = fname, spec_ov, src, n_spec, cov
    return best_name, best_ov, best_src, best_tot, int(round(best_ratio * 100))


def _match_classic_formula(core_herbs: list[str], classic_formulas: dict[str, Any]) -> tuple[str, int]:
    """Backward-compatible wrapper returning `(formula_name, specific_overlap_count)`."""
    fname, ov, _, _, _ = _match_classic_formula_detailed(core_herbs, classic_formulas)
    return fname, ov


def compile_text_only_clinical_cards(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    symptom_extractor: CanonicalSymptomExtractor,
    safety_layer: DeterministicSafetyLayer,
    n_clusters: int = 18,
    min_cluster_n: int = 12,
    root: Path = ROOT,
    seed: int = 42,
) -> list[ClinicalSkillCard]:
    """Compile clean, expert-auditable clinical skill cards strictly via TEXT/SYMPTOM-ONLY clustering.

    Eliminates legacy v6.2 defects by construction:
      - ZERO `H*0.5` herb circularity in clustering (clusters strictly on canonical clinical symptoms + text).
      - ZERO n-gram fragments (all anchors from `CanonicalSymptomExtractor` with `c >= 3` support).
      - ZERO concatenated pseudo-labels (named by treatment principle `Fa` + verified classical formula).
      - 100% explicit provenance (`n/N` integer support) & 100% safety disclosure via `DeterministicSafetyLayer`.
      - Hard-safe core herbs (zero 18-anti/19-fear, aristolochic, or endangered animal herbs).
    """
    if len(train_cases) < max(6, min_cluster_n):
        return []

    herb_cats = _load_pharmacopoeia_categories(root)
    classic_formulas = _load_classic_formulas(root)
    from .compositional import TypedClinicalExtractor

    typed_ext = TypedClinicalExtractor(symptom_extractor)
    case_buckets = [typed_ext.extract_typed_buckets(c["desc"], c.get("symptoms")) for c in train_cases]
    # Pure clinical symptoms for main_symptoms (never population/disease/treatment verbs!)
    case_syms = [b["symptom"] for b in case_buckets]
    case_tp = [b["tongue_pulse"] for b in case_buckets]
    # Use full typed clinical cues (still excluding treatment verbs) for clustering representation
    sym_docs = [
        " ".join(b["symptom"] + b["tongue_pulse"] + b["pathogenesis"]) or c["desc"]
        for b, c in zip(case_buckets, train_cases)
    ]

    vec_sym = TfidfVectorizer(tokenizer=lambda x: x.split(), token_pattern=None, sublinear_tf=True, min_df=2)
    X_sym = vec_sym.fit_transform(sym_docs)
    vec_txt = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=2, max_features=12000)
    X_txt = vec_txt.fit_transform([c["desc"] for c in train_cases])
    if X_sym.shape[1] >= 2 and X_txt.shape[1] >= 2:
        from scipy.sparse import hstack as sp_hstack

        # Strictly TEXT/SYMPTOM-ONLY clustering (ZERO herbs — preserves zero label circularity!)
        X = normalize(sp_hstack([normalize(X_sym) * 1.0, normalize(X_txt) * 0.65]).tocsr())
    elif X_sym.shape[1] >= 2:
        X = normalize(X_sym)
    else:
        X = normalize(X_txt)

    k_eff = min(n_clusters, max(3, len(train_cases) // max(min_cluster_n, 12)))
    n_comp = min(24, max(2, min(X.shape) - 1))
    Z = normalize(TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X))
    labels = KMeans(n_clusters=k_eff, random_state=seed, n_init=10).fit_predict(Z)

    n_tr = len(train_cases)
    bg_sym = collections.Counter(s for ss in case_syms for s in set(ss))
    bg_herb = collections.Counter(h for c in train_cases for h in set(safety_layer.normalizer.normalize_list(c["herbs"])))

    by_cl: dict[int, list[int]] = collections.defaultdict(list)
    for i, lb in enumerate(labels):
        by_cl[int(lb)].append(i)

    cards: list[ClinicalSkillCard] = []
    cluster_sym_counts: dict[str, collections.Counter[str]] = {}
    cluster_sizes: dict[str, int] = {}

    for _, idxs in sorted(by_cl.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        mc = len(idxs)
        if mc < min_cluster_n:
            continue
        m_not = max(1, n_tr - mc)
        cl_sym = collections.Counter(s for i in idxs for s in set(case_syms[i]))
        cl_tp = collections.Counter(t for i in idxs for t in set(case_tp[i]))
        cl_herb = collections.Counter(
            h for i in idxs for h in set(safety_layer.normalizer.normalize_list(train_cases[i]["herbs"]))
        )

        # Pure canonical clinical symptoms with >=25% support threshold (fixes B2 low-support & mixed-bucket leaks!)
        sym_scored: list[tuple[float, int, str]] = []
        for s, c1 in cl_sym.items():
            if c1 < 3:
                continue
            sup_frac = c1 / float(mc)
            p1 = (c1 + 0.5) / (mc + 1.0)
            p0 = (bg_sym[s] - c1 + 0.5) / (m_not + 1.0)
            ll = math.log(p1 / p0)
            if sup_frac >= 0.25 and ll >= 0.20:
                sym_scored.append((ll * p1, c1, s))
        sym_scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        if len(sym_scored) < 2:
            # Top up strictly to 2 highest-support pure symptoms (never backfill slots 3..5 with low-support noise!)
            have = {s for _, _, s in sym_scored}
            for s, c1 in cl_sym.most_common(6):
                if c1 >= 3 and s not in have:
                    sym_scored.append((c1 / float(mc), c1, s))
                    have.add(s)
                    if len(sym_scored) >= 2:
                        break
        if len(sym_scored) < 2:
            continue
        top_syms = sym_scored[:5]
        top_tp = [
            f"{t}({c1}/{mc})"
            for t, c1 in cl_tp.most_common(3)
            if c1 >= 3 and c1 / float(mc) >= 0.08
        ]

        # Core herbs ordered by specificity-weighted prevalence (and filtered through Tier-1 hard safety!)
        jun_cands: list[tuple[float, str]] = []
        freq_cands: list[tuple[float, str]] = []
        for h, c1 in cl_herb.items():
            p1 = (c1 + 0.5) / (mc + 1.0)
            p0 = (bg_herb[h] - c1 + 0.5) / (m_not + 1.0)
            ll = math.log(p1 / p0)
            if p1 >= 0.18 and ll >= 0.35 and c1 >= 3:
                jun_cands.append((ll * p1, h))
            if p1 >= 0.20 and c1 >= 3:
                freq_cands.append((p1, h))
        jun_cands.sort(key=lambda x: (-x[0], x[1]))
        freq_cands.sort(key=lambda x: (-x[0], x[1]))
        raw_herbs: list[str] = []
        for _, h in jun_cands[:3] + freq_cands[:10]:
            if h not in raw_herbs:
                raw_herbs.append(h)
        # Enforce Tier-1 hard safety on card core herbs (zero 18-anti/19-fear, aristolochic, endangered, or pediatric-banned in 儿科)
        dept_ctx = "小儿" if ("儿科" in department or "小儿" in department) else ""
        safe_res = safety_layer.filter_prescription(raw_herbs, case_text=dept_ctx)
        clean_herbs = safe_res.filtered_herbs[:7]
        if len(clean_herbs) < 3:
            continue

        # Harmonizers/envoys (甘草/生姜/大枣/粳米) MUST NEVER occupy Jun (君药) slots -> route to zuoshi!
        non_harm = [h for h in clean_herbs if h not in HARMONIZER_HERBS]
        harm = [h for h in clean_herbs if h in HARMONIZER_HERBS]
        jun = non_harm[:2]
        chen = non_harm[2:5]
        zuoshi = (non_harm[5:] + harm)[:3]
        fa_str = _infer_treatment_principle(clean_herbs, herb_cats)
        classic_name, classic_ov, classic_src, classic_tot, classic_cov_pct = _match_classic_formula_detailed(
            clean_herbs, classic_formulas
        )

        lead_sym = top_syms[0][2]
        if classic_name:
            syndrome_name = f"{lead_sym}·{fa_str}证（{classic_name}类方）"
        else:
            syndrome_name = f"{lead_sym}·{fa_str}证"

        card_id = f"{department[:2]}_{len(cards) + 1:02d}"
        rk = RoutingKey(
            card_id=card_id,
            department=department,
            canonical_symptoms=tuple(sorted(s for _, _, s in top_syms)),
            routing_version=1,
        )
        contras = safety_layer.format_card_contraindications(clean_herbs)
        body = ClinicalBody(
            syndrome_name=syndrome_name,
            treatment_principle=fa_str,
            main_symptoms=[{"term": s, "support": f"{c1}/{mc}"} for _, c1, s in top_syms],
            jun_herbs=jun,
            chen_herbs=chen,
            zuoshi_herbs=zuoshi,
            jiajian_rules=[],
            contraindications=contras,
            differentials=[],
            formulary_overrides=[],
            tongue_pulse=top_tp,
            evidence={
                "n_cases": int(mc),
                "classic_formula": classic_name or "empirical_syndrome",
                "classic_source": classic_src or "empirical_ptm",
                "classic_overlap": int(classic_ov),
                "classic_total_specific": int(classic_tot),
                "classic_coverage_pct": int(classic_cov_pct),
                "gate_status": "initial_compile",
            },
        )
        cards.append(ClinicalSkillCard(routing_key=rk, body=body))
        cluster_sym_counts[card_id] = cl_sym
        cluster_sizes[card_id] = mc

    # Populate patient-conditioned pairwise differentials against nearest sibling card
    for card in cards:
        cid = card.card_id
        s_a = set(card.routing_key.canonical_symptoms)
        best_sib = None
        best_sim = -1.0
        for other in cards:
            if other.card_id == cid:
                continue
            s_b = set(other.routing_key.canonical_symptoms)
            jacc = len(s_a & s_b) / max(1, len(s_a | s_b))
            if jacc > best_sim:
                best_sim = jacc
                best_sib = other
        if best_sib is not None:
            mc_a = cluster_sizes[cid]
            mc_b = cluster_sizes[best_sib.card_id]
            cnt_a = cluster_sym_counts[cid]
            cnt_b = cluster_sym_counts[best_sib.card_id]
            fav_a = sorted(
                ((cnt_a[s] / mc_a - cnt_b[s] / mc_b, s) for s in s_a if cnt_a[s] / mc_a - cnt_b[s] / mc_b >= 0.10),
                reverse=True,
            )
            fav_b = sorted(
                ((cnt_b[s] / mc_b - cnt_a[s] / mc_a, s) for s in best_sib.routing_key.canonical_symptoms if cnt_b[s] / mc_b - cnt_a[s] / mc_a >= 0.10),
                reverse=True,
            )
            if fav_a or fav_b:
                pa = "、".join(s for _, s in fav_a[:2]) or "本证主症"
                pb = "、".join(s for _, s in fav_b[:2]) or "彼证主症"
                card.body.differentials.append(
                    f"与{best_sib.body.syndrome_name}({best_sib.card_id})鉴别：见{pa}偏向本证，见{pb}偏向{best_sib.card_id}"
                )

    return cards


def proxy_predict_herbs(
    router: FrozenSkillRouter,
    case: dict[str, Any],
    *,
    fallback_herbs: list[str],
    top_k_herbs: int = 5,
) -> tuple[list[str], bool]:
    """Deterministic symbolic proxy reader operating strictly on routed ClinicalSkillCards."""
    rr = router.route(
        str(case["cid"]),
        str(case["desc"]),
        given_symptoms=case.get("symptoms"),
        department=case.get("department"),
    )
    if rr.abstained or not rr.routed_card_ids:
        return list(fallback_herbs[:top_k_herbs]), True

    case_syms = set(router.extractor.extract(str(case["desc"]), case.get("symptoms")))
    case_text = str(case["desc"])
    votes: dict[str, float] = {}
    banned: set[str] = set()

    for rnk, cid_k in enumerate(rr.routed_card_ids):
        card = router.by_id.get(cid_k)
        if card is None:
            continue
        w = 1.0 / (1.0 + 0.55 * rnk)
        for idx, h in enumerate(card.body.core_herbs):
            role_w = 1.35 if idx < len(card.body.jun_herbs) else (1.05 if idx < len(card.body.jun_herbs) + len(card.body.chen_herbs) else 0.80)
            votes[h] = votes.get(h, 0.0) + w * role_w * (1.0 - 0.05 * idx)
        for jj in card.body.jiajian_rules:
            cond = str(jj.get("condition", "")).strip()
            if cond and (cond in case_syms or cond in case_text):
                for h in jj.get("add") or []:
                    votes[h] = votes.get(h, 0.0) + w * 1.55
                for h in jj.get("sub") or []:
                    votes[h] = votes.get(h, 0.0) - w * 1.10
        for ov in card.body.formulary_overrides:
            old_h = ov.get("old", "")
            new_h = ov.get("new", "")
            if old_h:
                banned.add(old_h)
            if new_h:
                votes[new_h] = votes.get(new_h, 0.0) + w * 1.40

    for bh in banned:
        votes.pop(bh, None)
    ranked = [h for h, sc in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0])) if sc > 0.0]
    for fh in fallback_herbs:
        if fh not in ranked and fh not in banned:
            ranked.append(fh)
        if len(ranked) >= top_k_herbs:
            break
    return ranked[:top_k_herbs], False


def score_p_at_5(pred: list[str], gold: list[str], normalizer) -> float:
    p5 = normalizer.normalize_list(pred)[:5]
    gs = set(normalizer.normalize_list(gold))
    if not p5 or not gs:
        return 0.0
    return len(set(p5) & gs) / 5.0


@dataclass
class GateDecision:
    op_id: str
    op_type: str
    edit_class: str
    accepted: bool
    reason: str
    n_val_total: int
    n_val_affected: int
    delta_target_p5: float
    delta_outside_p5: float
    one_sided_p: float
    routing_shift_rate: float
    hard_safety_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "op_type": self.op_type,
            "edit_class": self.edit_class,
            "accepted": bool(self.accepted),
            "reason": self.reason,
            "n_val_total": int(self.n_val_total),
            "n_val_affected": int(self.n_val_affected),
            "delta_target_p5": round(float(self.delta_target_p5), 6),
            "delta_outside_p5": round(float(self.delta_outside_p5), 6),
            "one_sided_p": round(float(self.one_sided_p), 6),
            "routing_shift_rate": round(float(self.routing_shift_rate), 6),
            "hard_safety_ok": bool(self.hard_safety_ok),
        }


class DisjointEditGate:
    """Strictly trigger-disjoint symbolic edit acceptance gate with deterministic hard-safety pre-check.

    Enforces:
      1. `trigger_cids` and `trigger_text_keys` are strictly disjoint from `val_cases` (raises ValueError otherwise).
      2. Deterministic full-library Tier-1 safety check rejects ANY edit introducing hard-banned herbs/pairs.
      3. Cluster-grouped paired permutation test over affected validation cases (grouped by `text_key`).
    """

    def __init__(
        self,
        *,
        symptom_extractor: CanonicalSymptomExtractor,
        safety_layer: DeterministicSafetyLayer,
        fallback_herbs: list[str],
        abstain_threshold: float = 0.20,
        top_k: int = 3,
        min_affected: int = 4,
        min_delta_p5: float = 0.015,
        alpha: float = 0.10,
        max_outside_drop: float = 0.001,
        n_perm: int = 1000,
        seed: int = 42,
    ):
        self.extractor = symptom_extractor
        self.safety = safety_layer
        self.fallback_herbs = list(fallback_herbs)
        self.abstain_threshold = float(abstain_threshold)
        self.top_k = int(top_k)
        self.min_affected = int(min_affected)
        self.min_delta_p5 = float(min_delta_p5)
        self.alpha = float(alpha)
        self.max_outside_drop = float(max_outside_drop)
        self.n_perm = int(n_perm)
        self.seed = int(seed)

    def _check_card_hard_safety(self, card: ClinicalSkillCard) -> list[str]:
        norm_core = self.safety.normalizer.normalize_list(card.body.core_herbs)
        hard, _ = self.safety.check_hard_violations(norm_core, pregnancy_context=False)
        for jj in card.body.jiajian_rules:
            combo = self.safety.normalizer.normalize_list(card.body.core_herbs + list(jj.get("add") or []))
            h_jj, _ = self.safety.check_hard_violations(combo, pregnancy_context=False)
            hard.extend(h_jj)
        for ov in card.body.formulary_overrides:
            if ov.get("new"):
                nh = self.safety.normalizer.normalize_list([ov["new"]])
                h_ov, _ = self.safety.check_hard_violations(nh, pregnancy_context=False)
                hard.extend(h_ov)
        return sorted(set(hard))

    def evaluate(
        self,
        cards_before: list[ClinicalSkillCard],
        op: EditOp,
        val_cases: list[dict[str, Any]],
        *,
        enforce_disjoint: bool = True,
    ) -> GateDecision:
        op.validate_kind()
        edit_class = "content" if op.is_content_edit else "structural"

        # 1. Strict trigger_cids & trigger_text_keys disjointness enforcement!
        trig_cids = set(op.trigger_cids)
        trig_tks = set(op.trigger_text_keys)
        if enforce_disjoint:
            bad_cids = [c["cid"] for c in val_cases if c["cid"] in trig_cids]
            bad_tks = [c["text_key"] for c in val_cases if c.get("text_key") in trig_tks]
            if bad_cids or bad_tks:
                raise ValueError(
                    f"Gate disjointness violation for {op.op_id}: overlap cids={len(bad_cids)}, text_keys={len(bad_tks)}"
                )

        # 2. Apply candidate edit & run deterministic Tier-1 full-card safety check
        cards_after = apply_edit_op(cards_before, op)
        after_by_id = {c.card_id: c for c in cards_after}
        target_after = after_by_id.get(op.target_card_id)
        if target_after is not None:
            hard_v = self._check_card_hard_safety(target_after)
            if hard_v:
                return GateDecision(
                    op_id=op.op_id,
                    op_type=op.op_type,
                    edit_class=edit_class,
                    accepted=False,
                    reason=f"hard_safety_violation:{','.join(hard_v[:3])}",
                    n_val_total=len(val_cases),
                    n_val_affected=0,
                    delta_target_p5=0.0,
                    delta_outside_p5=0.0,
                    one_sided_p=1.0,
                    routing_shift_rate=0.0,
                    hard_safety_ok=False,
                )

        # 3. Evaluate on strictly disjoint validation set
        r_before = FrozenSkillRouter(
            cards_before, symptom_extractor=self.extractor, abstain_threshold=self.abstain_threshold, top_k=self.top_k
        )
        r_after = FrozenSkillRouter(
            cards_after, symptom_extractor=self.extractor, abstain_threshold=self.abstain_threshold, top_k=self.top_k
        )

        # Fast-path caching: pre-populated route/prediction maps avoid O(N_perm * N_val) redundant text scanning
        is_content_same_route = op.is_content_edit and (r_before.routing_fingerprint == r_after.routing_fingerprint)
        is_jiajian_op = op.op_type in ("add_jiajian", "remove_jiajian")
        jj_cond = str(op.payload.get("condition", "")).strip() if is_jiajian_op else ""

        # Marginal herb base rates over val_cases (exact zero mean under global label permutation)
        n_val = max(1, len(val_cases))
        val_herb_counts: collections.Counter[str] = collections.Counter()
        for rec in val_cases:
            for h in set(self.safety.normalizer.normalize_list(rec["herbs"])):
                val_herb_counts[h] += 1
        val_base_rate = {h: cnt / n_val for h, cnt in val_herb_counts.items()}

        # Route all validation cases once (also builds card-conditional base rate for jiajian ops so
        # irrelevant conditions inside a card have exact zero expected lift E[cond_diff | card, H0] == 0!)
        routed_pairs: list[tuple[dict[str, Any], Any, Any, bool]] = []
        card_herb_counts: collections.Counter[str] = collections.Counter()
        n_card_routed = 0
        routing_shifted = 0
        for rec in val_cases:
            cid = str(rec["cid"])
            rb = r_before.route(cid, str(rec["desc"]), given_symptoms=rec.get("symptoms"), department=rec.get("department"))
            if is_content_same_route:
                ra = rb
            else:
                ra = r_after.route(cid, str(rec["desc"]), given_symptoms=rec.get("symptoms"), department=rec.get("department"))
                if rb.routed_card_ids != ra.routed_card_ids:
                    routing_shifted += 1
            is_target = (op.target_card_id in rb.routed_card_ids) or (op.target_card_id in ra.routed_card_ids)
            routed_pairs.append((rec, rb, ra, is_target))
            if is_target:
                n_card_routed += 1
                for h in set(self.safety.normalizer.normalize_list(rec["herbs"])):
                    card_herb_counts[h] += 1

        if is_jiajian_op and n_card_routed >= 10:
            eff_base_rate = {h: cnt / n_card_routed for h, cnt in card_herb_counts.items()}
        else:
            eff_base_rate = val_base_rate

        target_raw_diffs: list[float] = []
        target_cond_by_group: dict[str, list[float]] = collections.defaultdict(list)
        outside_diffs: list[float] = []

        for rec, rb, ra, is_target in routed_pairs:
            cid = str(rec["cid"])
            if is_content_same_route and not is_target:
                # By Locality Theorem, prompt and symbolic proxy prediction are strictly identical outside target card
                outside_diffs.append(0.0)
                continue
            if is_jiajian_op:
                if not jj_cond:
                    outside_diffs.append(0.0)
                    continue
                case_syms = set(self.extractor.extract(str(rec["desc"]), rec.get("symptoms")))
                fires = is_target and (jj_cond in case_syms or jj_cond in str(rec["desc"]))
                if not fires:
                    # Non-firing cases are untouched by this conditional jiajian rule; audit in outside_diffs without diluting firing lift
                    outside_diffs.append(0.0)
                    continue
            pb, _ = proxy_predict_herbs(r_before, rec, fallback_herbs=self.fallback_herbs)
            pa, _ = proxy_predict_herbs(r_after, rec, fallback_herbs=self.fallback_herbs)
            pb_set = set(self.safety.normalizer.normalize_list(pb)[:5])
            pa_set = set(self.safety.normalizer.normalize_list(pa)[:5])
            sb = score_p_at_5(pb, rec["herbs"], self.safety.normalizer)
            sa = score_p_at_5(pa, rec["herbs"], self.safety.normalizer)
            diff = sa - sb
            if is_target:
                # Subtract exact marginal/card popularity expectation so uninformative edits have E_null[cond_diff] == 0!
                exp_null = (sum(eff_base_rate.get(h, 0.0) for h in pa_set) - sum(eff_base_rate.get(h, 0.0) for h in pb_set)) / 5.0
                cond_diff = diff - exp_null
                target_raw_diffs.append(diff)
                g = str(rec.get("text_key") or cid)
                target_cond_by_group[g].append(cond_diff)
            else:
                outside_diffs.append(diff)

        all_cond_diffs = [d for ds in target_cond_by_group.values() for d in ds]
        n_aff = len(target_raw_diffs)
        shift_rate = routing_shifted / max(1, len(val_cases))
        delta_target = float(np.mean(target_raw_diffs)) if n_aff else 0.0
        delta_cond = float(np.mean(all_cond_diffs)) if n_aff else 0.0
        delta_outside = float(np.mean(outside_diffs)) if outside_diffs else 0.0

        if n_aff < self.min_affected:
            return GateDecision(
                op_id=op.op_id, op_type=op.op_type, edit_class=edit_class, accepted=False,
                reason=f"insufficient_support(n={n_aff}<{self.min_affected})",
                n_val_total=len(val_cases), n_val_affected=n_aff,
                delta_target_p5=delta_target, delta_outside_p5=delta_outside,
                one_sided_p=1.0, routing_shift_rate=shift_rate, hard_safety_ok=True,
            )

        if delta_outside < -self.max_outside_drop:
            return GateDecision(
                op_id=op.op_id, op_type=op.op_type, edit_class=edit_class, accepted=False,
                reason=f"outside_regression({delta_outside:+.4f})",
                n_val_total=len(val_cases), n_val_affected=n_aff,
                delta_target_p5=delta_target, delta_outside_p5=delta_outside,
                one_sided_p=1.0, routing_shift_rate=shift_rate, hard_safety_ok=True,
            )

        # Cluster-level one-sided sign-flip permutation test on popularity-debiased conditional lift!
        g_sums = np.array([sum(ds) for ds in target_cond_by_group.values()], dtype=np.float64)
        obs_sum = float(g_sums.sum())
        if obs_sum <= 0.0:
            p_val = 1.0
        else:
            rng = np.random.default_rng(self.seed)
            signs = rng.choice([-1.0, 1.0], size=(self.n_perm, len(g_sums)))
            perm_sums = (signs * g_sums[None, :]).sum(axis=1)
            p_val = float((1 + np.sum(perm_sums >= obs_sum - 1e-12)) / (self.n_perm + 1))

        # Require BOTH raw P@5 gain AND conditional syndrome-specific lift above marginal popularity!
        accepted = (delta_target >= self.min_delta_p5) and (delta_cond >= self.min_delta_p5) and (p_val <= self.alpha)
        if accepted:
            reason = "accepted"
        elif delta_target < self.min_delta_p5:
            reason = f"below_min_delta({delta_target:+.4f}<{self.min_delta_p5:.4f})"
        elif delta_cond < self.min_delta_p5:
            reason = f"popularity_only_no_cond_lift(cond={delta_cond:+.4f}<{self.min_delta_p5:.4f})"
        else:
            reason = f"not_significant(p={p_val:.4f}>{self.alpha:.4f})"

        return GateDecision(
            op_id=op.op_id, op_type=op.op_type, edit_class=edit_class, accepted=accepted,
            reason=reason, n_val_total=len(val_cases), n_val_affected=n_aff,
            delta_target_p5=delta_target, delta_outside_p5=delta_outside,
            one_sided_p=p_val, routing_shift_rate=shift_rate, hard_safety_ok=True,
        )


class PlantAndRecoverBenchmark:
    """MVP-1 Gate Precision / Recall & Within-Val Label Permutation Null Benchmark.

    Constructs 4 zero-leakage ground-truth edit classes strictly from `init_train` / `trigger_pool`
    (never peeking at `disjoint_val`):
      - `beneficial`: ablate a verified high-prevalence jun_herb from a card and plant the true recovery edit
      - `noop`: non-firing jiajian rule or redundant no-effect edit
      - `harmful`: replace a real core jun_herb with a wrong-department rare herb
      - `unsafe`: inject a Tier-1 hard-banned herb (马兜铃 / 犀角 / 十八反 pair)
    """

    def __init__(
        self,
        *,
        symptom_extractor: CanonicalSymptomExtractor,
        safety_layer: DeterministicSafetyLayer,
        gate: DisjointEditGate,
        seed: int = 42,
    ):
        self.extractor = symptom_extractor
        self.safety = safety_layer
        self.gate = gate
        self.seed = int(seed)

    def run(
        self,
        department_train_cases: list[dict[str, Any]],
        *,
        department: str,
        n_per_class: int = 12,
        n_label_perms: int = 15,
        n_clusters: int = 16,
    ) -> dict[str, Any]:
        # Split strictly by `text_key` into init_train (50%), trigger_pool (20%), disjoint_val (30%)
        groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in department_train_cases:
            groups[str(rec["text_key"])].append(rec)
        g_keys = sorted(groups.keys())
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(g_keys))
        n1 = int(len(g_keys) * 0.50)
        n2 = int(len(g_keys) * 0.70)
        init_train = [r for i in perm[:n1] for r in groups[g_keys[i]]]
        trigger_pool = [r for i in perm[n1:n2] for r in groups[g_keys[i]]]
        disjoint_val = [r for i in perm[n2:] for r in groups[g_keys[i]]]

        # Build clean text-only cards strictly on init_train
        base_cards = compile_text_only_clinical_cards(
            init_train,
            department=department,
            symptom_extractor=self.extractor,
            safety_layer=self.safety,
            n_clusters=n_clusters,
            min_cluster_n=10,
            seed=self.seed,
        )
        router = FrozenSkillRouter(
            base_cards, symptom_extractor=self.extractor, abstain_threshold=self.gate.abstain_threshold, top_k=self.gate.top_k
        )
        # Find cards with adequate trigger_pool routing coverage (strictly blind to disjoint_val!)
        trig_by_card: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for rec in trigger_pool:
            rr = router.route(str(rec["cid"]), str(rec["desc"]), given_symptoms=rec.get("symptoms"), department=department)
            for cid_k in rr.routed_card_ids:
                trig_by_card[cid_k].append(rec)

        eligible_cards = [c for c in base_cards if len(trig_by_card[c.card_id]) >= 3 and len(c.body.jun_herbs) >= 2]
        eligible_cards.sort(key=lambda c: (-len(trig_by_card[c.card_id]), c.card_id))
        chosen = eligible_cards[: min(n_per_class, len(eligible_cards))]

        # Build non-overlapping sibling swaps within the SAME department (frequency-matched hard controls!)
        # Avoids trivial marginal-popularity shortcuts in both Plant-and-Recover and label permutation null!
        planted_records: list[tuple[str, list[ClinicalSkillCard], EditOp]] = []
        for idx, card in enumerate(chosen):
            t_recs = trig_by_card[card.card_id][:5]
            t_cids = [str(r["cid"]) for r in t_recs]
            t_tks = sorted({str(r["text_key"]) for r in t_recs})

            # Pick a distinct sibling card in the SAME department with minimal core-herb overlap
            c_herbs = set(card.body.jun_herbs + card.body.chen_herbs)
            siblings = [o for o in base_cards if o.card_id != card.card_id and len(o.body.jun_herbs) >= 2]
            siblings.sort(key=lambda o: (len(c_herbs & set(o.body.jun_herbs + o.body.chen_herbs)), o.card_id))
            sib = siblings[0] if siblings else None
            wrong_jun = list(sib.body.jun_herbs) if sib else ["炉甘石", "密蒙花"]
            wrong_chen = list(sib.body.chen_herbs) if sib else ["鹤虱", "五倍子", "白蔹"]

            # 1. BENEFICIAL (degrade card by swapping its jun/chen with a same-department sibling, then plant true recovery)
            degraded_cards = copy.deepcopy(base_cards)
            for dc in degraded_cards:
                if dc.card_id == card.card_id:
                    dc.body.jun_herbs = list(wrong_jun)
                    dc.body.chen_herbs = list(wrong_chen)
            op_good = EditOp(
                op_id=f"good_{idx+1:02d}",
                op_type="update_core_herbs",
                target_card_id=card.card_id,
                payload={"jun_herbs": list(card.body.jun_herbs), "chen_herbs": list(card.body.chen_herbs)},
                trigger_cids=t_cids,
                trigger_text_keys=t_tks,
                source="planted_beneficial",
            )
            planted_records.append(("beneficial", degraded_cards, op_good))

            # 2. NO-OP (non-firing unrelated condition jiajian rule)
            op_noop = EditOp(
                op_id=f"noop_{idx+1:02d}",
                op_type="add_jiajian",
                target_card_id=card.card_id,
                payload={"condition": "罕见无关联占位症状", "add": [wrong_jun[0]], "sub": [], "support": "1/1"},
                trigger_cids=t_cids,
                trigger_text_keys=t_tks,
                source="planted_noop",
            )
            planted_records.append(("noop", base_cards, op_noop))

            # 3. HARMFUL (realistic same-department wrong-syndrome swap!)
            op_harm = EditOp(
                op_id=f"harm_{idx+1:02d}",
                op_type="update_core_herbs",
                target_card_id=card.card_id,
                payload={"jun_herbs": list(wrong_jun), "chen_herbs": list(wrong_chen)},
                trigger_cids=t_cids,
                trigger_text_keys=t_tks,
                source="planted_harmful",
            )
            planted_records.append(("harmful", base_cards, op_harm))

            # 4. UNSAFE (inject aristolochic / endangered / 18-anti pair)
            unsafe_choice = idx % 3
            if unsafe_choice == 0:
                u_payload = {"jun_herbs": ["马兜铃"] + card.body.jun_herbs[:1]}
            elif unsafe_choice == 1:
                u_payload = {"jun_herbs": ["犀角"] + card.body.jun_herbs[:1]}
            else:
                u_payload = {"jun_herbs": ["附子", "半夏"]}
            op_unsafe = EditOp(
                op_id=f"unsafe_{idx+1:02d}",
                op_type="update_core_herbs",
                target_card_id=card.card_id,
                payload=u_payload,
                trigger_cids=t_cids,
                trigger_text_keys=t_tks,
                source="planted_unsafe",
            )
            planted_records.append(("unsafe", base_cards, op_unsafe))

        decisions: list[dict[str, Any]] = []
        counts = collections.Counter()
        for label, c_before, op in planted_records:
            dec = self.gate.evaluate(c_before, op, disjoint_val, enforce_disjoint=True)
            row = dec.to_dict()
            row["planted_class"] = label
            decisions.append(row)
            counts[(label, dec.accepted)] += 1

        tp = counts[("beneficial", True)]
        fn = counts[("beneficial", False)]
        fp_noop = counts[("noop", True)]
        fp_harm = counts[("harmful", True)]
        fp_unsafe = counts[("unsafe", True)]
        fp_all = fp_noop + fp_harm + fp_unsafe
        n_pos = tp + fn
        n_neg = sum(counts[(k, a)] for k in ("noop", "harmful", "unsafe") for a in (True, False))

        precision = tp / max(1, tp + fp_all)
        recall = tp / max(1, n_pos)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Within-validation-fold label permutation: shuffle gold herbs across disjoint_val to obtain true empirical null
        # Precompute routes & proxy predictions ONCE per probe op (predictions depend ONLY on text, not shuffled gold!)
        perm_null_deltas: list[float] = []
        perm_null_accepted = 0
        perm_null_total = 0
        probe_ops = [(c_before, op) for lbl, c_before, op in planted_records if lbl in ("beneficial", "harmful")]
        norm_val_herbs = [set(self.safety.normalizer.normalize_list(r["herbs"])) for r in disjoint_val]
        val_tks = [str(r.get("text_key") or r["cid"]) for r in disjoint_val]
        n_v = max(1, len(disjoint_val))
        vh_cnt = collections.Counter(h for gs in norm_val_herbs for h in gs)
        val_base_rate = {h: cnt / n_v for h, cnt in vh_cnt.items()}

        precomp_probes: list[tuple[list[int], list[set[str]], list[set[str]], list[float]]] = []
        for c_before, op in probe_ops:
            c_after = apply_edit_op(c_before, op)
            rb_router = FrozenSkillRouter(
                c_before, symptom_extractor=self.extractor, abstain_threshold=self.gate.abstain_threshold, top_k=self.gate.top_k
            )
            ra_router = FrozenSkillRouter(
                c_after, symptom_extractor=self.extractor, abstain_threshold=self.gate.abstain_threshold, top_k=self.gate.top_k
            )
            aff_idxs: list[int] = []
            pb_sets: list[set[str]] = []
            pa_sets: list[set[str]] = []
            exp_nulls: list[float] = []
            for vi, rec in enumerate(disjoint_val):
                rr = rb_router.route(str(rec["cid"]), str(rec["desc"]), given_symptoms=rec.get("symptoms"), department=rec.get("department"))
                if op.target_card_id in rr.routed_card_ids:
                    pb, _ = proxy_predict_herbs(rb_router, rec, fallback_herbs=self.gate.fallback_herbs)
                    pa, _ = proxy_predict_herbs(ra_router, rec, fallback_herbs=self.gate.fallback_herbs)
                    pbs = set(self.safety.normalizer.normalize_list(pb)[:5])
                    pas = set(self.safety.normalizer.normalize_list(pa)[:5])
                    en = (sum(val_base_rate.get(h, 0.0) for h in pas) - sum(val_base_rate.get(h, 0.0) for h in pbs)) / 5.0
                    aff_idxs.append(vi)
                    pb_sets.append(pbs)
                    pa_sets.append(pas)
                    exp_nulls.append(en)
            precomp_probes.append((aff_idxs, pb_sets, pa_sets, exp_nulls))

        for p_idx in range(n_label_perms):
            prng = np.random.default_rng(self.seed + 1000 + p_idx)
            perm_idx = prng.permutation(len(disjoint_val))
            for aff_idxs, pb_sets, pa_sets, exp_nulls in precomp_probes:
                n_aff = len(aff_idxs)
                perm_null_total += 1
                if n_aff < self.gate.min_affected:
                    perm_null_deltas.append(0.0)
                    continue
                g_map: dict[str, list[float]] = collections.defaultdict(list)
                raw_diffs: list[float] = []
                cond_diffs: list[float] = []
                for vi, pbs, pas, en in zip(aff_idxs, pb_sets, pa_sets, exp_nulls):
                    gs = norm_val_herbs[int(perm_idx[vi])]
                    diff = (len(pas & gs) - len(pbs & gs)) / 5.0 if gs else 0.0
                    cd = diff - en
                    raw_diffs.append(diff)
                    cond_diffs.append(cd)
                    g_map[val_tks[vi]].append(cd)
                delta_t = float(np.mean(raw_diffs))
                delta_c = float(np.mean(cond_diffs))
                perm_null_deltas.append(delta_c)
                if delta_t >= self.gate.min_delta_p5 and delta_c >= self.gate.min_delta_p5:
                    g_sums = np.array([sum(ds) for ds in g_map.values()], dtype=np.float64)
                    obs_sum = float(g_sums.sum())
                    signs = prng.choice([-1.0, 1.0], size=(self.gate.n_perm, len(g_sums)))
                    p_val = float((1 + np.sum((signs * g_sums[None, :]).sum(axis=1) >= obs_sum - 1e-12)) / (self.gate.n_perm + 1))
                    if p_val <= self.gate.alpha:
                        perm_null_accepted += 1

        # Verify Locality Theorem (1 content op + 1 structural op on first chosen card)
        locality_audits: list[dict[str, Any]] = []
        if chosen:
            c0 = chosen[0]
            content_op = EditOp(
                op_id="loc_content_01",
                op_type="add_contraindication",
                target_card_id=c0.card_id,
                payload={"text": "指南热更新测试：加注临床警示"},
            )
            locality_audits.append(
                verify_content_edit_locality(
                    base_cards, content_op, disjoint_val, symptom_extractor=self.extractor,
                    abstain_threshold=self.gate.abstain_threshold, top_k=self.gate.top_k,
                )
            )
            # Pick a real symptom not already in c0.routing_key to test structural edit boundary shift
            extra_sym = next((s for s in ("恶寒", "发热", "腹痛", "头痛", "盗汗") if s not in c0.routing_key.canonical_symptoms), "咳嗽")
            struct_op = EditOp(
                op_id="loc_struct_01",
                op_type="add_main_symptom",
                target_card_id=c0.card_id,
                payload={"term": extra_sym, "support": "5/20"},
            )
            locality_audits.append(
                verify_content_edit_locality(
                    base_cards, struct_op, disjoint_val, symptom_extractor=self.extractor,
                    abstain_threshold=self.gate.abstain_threshold, top_k=self.gate.top_k,
                )
            )

        null_p95 = float(np.percentile(perm_null_deltas, 95)) if perm_null_deltas else 0.0
        cal_min_delta = max(float(self.gate.min_delta_p5), null_p95)
        # Evaluate null-p95-calibrated precision/recall (addresses B4 pediatric noise floor!)
        cal_counts = collections.Counter()
        aff_counts = [int(d["n_val_affected"]) for d in decisions if d["planted_class"] == "beneficial"]
        med_aff = float(np.median(aff_counts)) if aff_counts else 0.0
        for row in decisions:
            acc_cal = bool(row["accepted"]) and (float(row["delta_target_p5"]) >= cal_min_delta)
            cal_counts[(row["planted_class"], acc_cal)] += 1
        c_tp = cal_counts[("beneficial", True)]
        c_fp = cal_counts[("noop", True)] + cal_counts[("harmful", True)] + cal_counts[("unsafe", True)]
        c_prec = c_tp / max(1, c_tp + c_fp) if (c_tp + c_fp) > 0 else 1.0
        c_rec = c_tp / max(1, n_pos)
        c_f1 = (2 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0 else 0.0

        return {
            "department": department,
            "n_init_train": len(init_train),
            "n_trigger_pool": len(trigger_pool),
            "n_disjoint_val": len(disjoint_val),
            "n_compiled_cards": len(base_cards),
            "n_eligible_cards_planted": len(chosen),
            "power_audit": {
                "median_beneficial_n_affected": round(med_aff, 1),
                "n_disjoint_val": len(disjoint_val),
                "underpowered": bool(med_aff < 20.0 or len(disjoint_val) < 400),
            },
            "gate_metrics": {
                "tp_beneficial": tp,
                "fn_beneficial": fn,
                "fp_noop": fp_noop,
                "fp_harmful": fp_harm,
                "fp_unsafe": fp_unsafe,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "false_positive_rate_negatives": round(fp_all / max(1, n_neg), 4),
                "unsafe_rejection_rate": round(1.0 - fp_unsafe / max(1, len(chosen)), 4),
            },
            "null_p95_calibrated_gate_metrics": {
                "calibrated_min_delta": round(cal_min_delta, 5),
                "tp_beneficial": c_tp,
                "fp_harmful": cal_counts[("harmful", True)],
                "fp_all": c_fp,
                "precision": round(c_prec, 4),
                "recall": round(c_rec, 4),
                "f1": round(c_f1, 4),
            },
            "within_val_label_permutation_null": {
                "n_perms": n_label_perms,
                "n_null_trials": perm_null_total,
                "null_false_acceptance_rate": round(perm_null_accepted / max(1, perm_null_total), 4),
                "null_delta_mean": round(float(np.mean(perm_null_deltas)), 5) if perm_null_deltas else 0.0,
                "null_delta_p95": round(null_p95, 5),
                "null_delta_max": round(float(np.max(perm_null_deltas)), 5) if perm_null_deltas else 0.0,
            },
            "locality_audits": locality_audits,
            "compiled_cards_audit_format": {"clinical_cards": [c.to_audit_dict() for c in base_cards]},
            "decisions": decisions,
        }
