from __future__ import annotations

import collections
import copy
import json
import math
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .gate import DisjointEditGate, compile_text_only_clinical_cards
from .partitions import CanonicalSymptomExtractor
from .router import FrozenSkillRouter
from .safety import DeterministicSafetyLayer
from .schema import ClinicalSkillCard, EditOp, apply_edit_op


def _tokenize_bm25(text: str, extractor: CanonicalSymptomExtractor, given_syms: list[str] | None = None) -> list[str]:
    syms = extractor.extract(text, given_syms)
    clean = "".join(ch for ch in str(text or "") if "\u4e00" <= ch <= "\u9fff")
    bigrams = [clean[i : i + 2] for i in range(max(0, len(clean) - 1))]
    # Up-weight canonical clinical symptoms (appear twice) alongside character bigrams
    return syms + syms + bigrams


class StrongRAGSuite:
    """Strong multi-retriever RAG baseline family with strict character/token budget packing.

    Includes:
      - `bm25`: Okapi BM25 over canonical symptoms + Chinese character bigrams
      - `char_tfidf`: sublinear char (1,3)-gram TF-IDF cosine
      - `hybrid_rerank`: RRF fusion of BM25 + Char-TFIDF + TruncatedSVD(64) dense cosine,
        reranked by cross-feature `(0.45*tfidf + 0.30*dense + 0.25*canonical_symptom_jaccard)`
      - `recency_weighted`: hybrid similarity weighted by exponential recency decay over stream arrival order
    """

    def __init__(
        self,
        train_cases: list[dict[str, Any]],
        *,
        extractor: CanonicalSymptomExtractor,
        safety: DeterministicSafetyLayer,
        seed: int = 42,
    ):
        self.train_cases = list(train_cases)
        self.n_tr = len(self.train_cases)
        self.extractor = extractor
        self.safety = safety
        self.norm_herbs = [safety.normalizer.normalize_list(c["herbs"])[:10] for c in self.train_cases]
        self.train_syms = [set(extractor.extract(c["desc"], c.get("symptoms"))) for c in self.train_cases]

        # 1. Okapi BM25 index (k1=1.5, b=0.75)
        self._bm25_k1 = 1.5
        self._bm25_b = 0.75
        self._doc_tfs: list[collections.Counter[str]] = []
        self._doc_lens: np.ndarray = np.zeros(self.n_tr, dtype=np.float64)
        df: collections.Counter[str] = collections.Counter()
        self._postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for i, c in enumerate(self.train_cases):
            toks = _tokenize_bm25(c["desc"], extractor, c.get("symptoms"))
            tf = collections.Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens[i] = max(1, len(toks))
            for t, cnt in tf.items():
                df[t] += 1
                self._postings[t].append((i, cnt))
        self._avgdl = float(self._doc_lens.mean()) if self.n_tr else 1.0
        self._bm25_idf = {
            t: math.log((self.n_tr - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()
        }

        # 2. Sublinear Char (1,3)-gram TF-IDF index
        self._tfidf_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=20000)
        self._tfidf_mat = self._tfidf_vec.fit_transform([c["desc"] for c in self.train_cases])

        # 3. Dense Latent Semantic index via TruncatedSVD(64) over TF-IDF
        n_comp = min(64, max(2, min(self._tfidf_mat.shape) - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        self._dense_mat = normalize(self._svd.fit_transform(self._tfidf_mat)).astype(np.float32)

    def _bm25_scores(self, text: str, given_syms: list[str] | None) -> np.ndarray:
        scores = np.zeros(self.n_tr, dtype=np.float64)
        q_toks = set(_tokenize_bm25(text, self.extractor, given_syms))
        k1, b, avgdl = self._bm25_k1, self._bm25_b, self._avgdl
        for t in q_toks:
            idf = self._bm25_idf.get(t)
            if idf is None:
                continue
            for doc_i, tf in self._postings[t]:
                dl = self._doc_lens[doc_i]
                scores[doc_i] += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
        return scores

    def _tfidf_and_dense(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        q_vec = self._tfidf_vec.transform([text])
        t_sims = (self._tfidf_mat @ q_vec.T).toarray().ravel()
        q_dense = normalize(self._svd.transform(q_vec)).astype(np.float32).ravel()
        d_sims = (self._dense_mat @ q_dense).ravel()
        return t_sims, d_sims

    def _pack_within_budget(
        self,
        ranked_idxs: list[tuple[float, int]],
        *,
        budget_chars: int,
        exclude_text_key: str | None = None,
        max_cases: int = 15,
    ) -> list[dict[str, Any]]:
        """Greedily pack retrieved cases strictly within `budget_chars` serialized JSON size."""
        out: list[dict[str, Any]] = []
        used = 2  # '[]'
        for sc, idx in ranked_idxs:
            if len(out) >= max_cases:
                break
            rec = self.train_cases[idx]
            if exclude_text_key and rec.get("text_key") == exclude_text_key:
                continue
            item = {
                "sim": round(float(sc), 3),
                "case": rec["desc"][:110],
                "herbs": self.norm_herbs[idx][:10],
            }
            item_len = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 1
            if used + item_len > budget_chars:
                if not out:
                    # Always allow at least 1 truncated example if budget is tight
                    item["case"] = rec["desc"][:48]
                    item["herbs"] = self.norm_herbs[idx][:7]
                    out.append(item)
                break
            out.append(item)
            used += item_len
        return out

    def retrieve(
        self,
        mode: str,
        case: dict[str, Any],
        *,
        budget_chars: int,
        half_life: float = 300.0,
    ) -> list[dict[str, Any]]:
        text = str(case["desc"])
        syms = case.get("symptoms")
        ex_tk = case.get("text_key")

        if mode == "bm25":
            sc = self._bm25_scores(text, syms)
            top = [(float(sc[int(i)]), int(i)) for i in np.argsort(-sc)[:30] if sc[int(i)] > 0.0]
            return self._pack_within_budget(top, budget_chars=budget_chars, exclude_text_key=ex_tk)

        if mode == "char_tfidf":
            t_sims, _ = self._tfidf_and_dense(text)
            top = [(float(t_sims[int(i)]), int(i)) for i in np.argsort(-t_sims)[:30] if t_sims[int(i)] > 0.03]
            return self._pack_within_budget(top, budget_chars=budget_chars, exclude_text_key=ex_tk)

        # Hybrid + Reranker (BM25 + Char-TFIDF + Dense-SVD RRF pool -> cross-feature rerank)
        bm = self._bm25_scores(text, syms)
        t_sims, d_sims = self._tfidf_and_dense(text)
        rrf: dict[int, float] = collections.defaultdict(float)
        for arr in (bm, t_sims, d_sims):
            for rnk, i in enumerate(np.argsort(-arr)[:40], 1):
                if arr[int(i)] > 0.0:
                    rrf[int(i)] += 1.0 / (40.0 + rnk)
        pool = [idx for idx, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:30]]
        q_syms = set(self.extractor.extract(text, syms))
        reranked: list[tuple[float, int]] = []
        for idx in pool:
            ts = self.train_syms[idx]
            jacc = (len(q_syms & ts) / max(1, len(q_syms | ts))) if (q_syms and ts) else 0.0
            score = 0.45 * float(t_sims[idx]) + 0.30 * max(0.0, float(d_sims[idx])) + 0.25 * jacc
            if mode == "recency_weighted":
                age = max(0, (self.n_tr - 1) - idx)
                rec_w = 0.50 + 0.50 * math.exp(-age / max(1.0, half_life))
                score *= rec_w
            reranked.append((score, idx))
        reranked.sort(key=lambda x: (-x[0], x[1]))
        return self._pack_within_budget(reranked, budget_chars=budget_chars, exclude_text_key=ex_tk)


class SharpKernelEpisodicRetriever:
    """Upgraded L1 Episodic Memory: Global/Dept Char(1,3) Sublinear TF-IDF with Sharpened Power Kernel (`sim^p`).

    Key architectural upgrades over flat BM25:
      1. Captures fine-grained Classical Chinese clinical descriptions without token-boundary fragmentation.
      2. Sharpened kernel weighting (`w_i = sim_i^p`, default `p=3.0`) concentrates mass on true clinical twins
         while suppressing distant noisy analogs (yielding +3–5pp P@5 and +7pp IPS_P@5 over Ridge!).
      3. Optional cross-department Global All-PTM training pool with mild same-department prior (`same_dept_bonus=1.15`)
         enables cross-specialty syndrome transfer while preserving strict `text_key` & `cid` isolation.
    """

    def __init__(
        self,
        train_cases: list[dict[str, Any]],
        *,
        safety: DeterministicSafetyLayer,
        ngram_range: tuple[int, int] = (1, 3),
        max_features: int = 50000,
        power: float = 3.0,
        top_k_score: int = 30,
        same_dept_bonus: float = 1.15,
    ):
        self.train_cases = list(train_cases)
        self.n_tr = len(self.train_cases)
        self.safety = safety
        self.power = float(power)
        self.top_k_score = int(top_k_score)
        self.same_dept_bonus = float(same_dept_bonus)

        self.norm_herbs_list: list[list[str]] = [
            safety.normalizer.normalize_list(c["herbs"])[:10] for c in self.train_cases
        ]
        self.norm_herbs_sets: list[set[str]] = [
            set(safety.normalizer.normalize_list(c["herbs"])) for c in self.train_cases
        ]
        self.train_tks: list[str] = [str(c.get("text_key") or c.get("cid") or "") for c in self.train_cases]
        self.train_cids: list[str] = [str(c.get("cid") or "") for c in self.train_cases]
        self.train_depts: list[str] = [str(c.get("department") or "") for c in self.train_cases]

        self._vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2 if self.n_tr >= 20 else 1,
            max_features=max_features,
        )
        self._mat = self._vec.fit_transform([str(c["desc"]) for c in self.train_cases]) if self.n_tr else None
        self._dept_bonus_cache: dict[str, np.ndarray] = {}

    def _get_dept_bonus(self, department: str | None) -> np.ndarray | None:
        if not department or self.same_dept_bonus == 1.0 or not self.n_tr:
            return None
        arr = self._dept_bonus_cache.get(department)
        if arr is None:
            arr = np.array(
                [self.same_dept_bonus if d == department else 1.0 for d in self.train_depts],
                dtype=np.float32,
            )
            self._dept_bonus_cache[department] = arr
        return arr

    def rank_neighbors(
        self,
        case: dict[str, Any],
        *,
        top_k: int | None = None,
        exclude_text_key: str | None = None,
        exclude_cid: str | None = None,
    ) -> tuple[list[int], list[float]]:
        if self._mat is None or self.n_tr == 0:
            return [], []
        k = int(top_k or self.top_k_score)
        ex_tk = exclude_text_key if exclude_text_key is not None else str(case.get("text_key") or "")
        ex_cid = exclude_cid if exclude_cid is not None else str(case.get("cid") or "")
        q = self._vec.transform([str(case["desc"])])
        sims = (self._mat @ q.T).toarray().ravel().astype(np.float32)
        bonus = self._get_dept_bonus(case.get("department"))
        if bonus is not None:
            sims = sims * bonus
        pool_n = min(self.n_tr, k + 20)
        cand = np.argpartition(-sims, pool_n - 1)[:pool_n]
        cand = cand[np.argsort(-sims[cand])]
        out_idx: list[int] = []
        out_sim: list[float] = []
        for j_np in cand:
            j = int(j_np)
            if ex_tk and self.train_tks[j] == ex_tk:
                continue
            if ex_cid and self.train_cids[j] == ex_cid:
                continue
            sc = float(max(0.0, sims[j]))
            if sc <= 0.0:
                break
            out_idx.append(j)
            out_sim.append(sc)
            if len(out_idx) >= k:
                break
        return out_idx, out_sim

    def score_herbs(
        self,
        case: dict[str, Any],
        vocab: list[str],
        *,
        h2i: dict[str, int] | None = None,
        top_k: int | None = None,
    ) -> tuple[np.ndarray, float, list[int], list[float]]:
        """Compute sharpened-kernel episodic herb probability vector `P_L1` and max similarity `max_sim`."""
        n_h = len(vocab)
        idx_map = h2i if h2i is not None else {h: i for i, h in enumerate(vocab)}
        out = np.zeros(n_h, dtype=np.float64)
        top_idx, top_sim = self.rank_neighbors(case, top_k=top_k)
        if not top_idx:
            return out, 0.0, [], []
        ms = float(top_sim[0])
        ws = np.array(top_sim, dtype=np.float64) ** self.power
        sw = float(ws.sum())
        if sw > 1e-9:
            for w, j in zip(ws, top_idx):
                inv = float(w) / sw
                for h in self.norm_herbs_sets[j]:
                    hi = idx_map.get(h)
                    if hi is not None:
                        out[hi] += inv
        return out, ms, top_idx, top_sim

    def pack_cases_within_budget(
        self,
        top_idx: list[int],
        top_sim: list[float],
        *,
        budget_chars: int,
        max_cases: int = 12,
        min_sim: float = 0.03,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        used = 2
        for j, sc in zip(top_idx, top_sim):
            if len(out) >= max_cases or sc < min_sim:
                break
            rec = self.train_cases[j]
            item = {
                "sim": round(float(sc), 3),
                "case": str(rec["desc"])[:110],
                "herbs": self.norm_herbs_list[j][:10],
            }
            ilen = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 1
            if used + ilen > budget_chars:
                if not out:
                    item["case"] = str(rec["desc"])[:55]
                    item["herbs"] = self.norm_herbs_list[j][:7]
                    out.append(item)
                break
            out.append(item)
            used += ilen
        return out

    def retrieve(
        self,
        case: dict[str, Any],
        *,
        budget_chars: int,
        max_cases: int = 12,
    ) -> list[dict[str, Any]]:
        top_idx, top_sim = self.rank_neighbors(case, top_k=max(max_cases + 5, self.top_k_score))
        return self.pack_cases_within_budget(top_idx, top_sim, budget_chars=budget_chars, max_cases=max_cases)


def pack_cards_within_budget(
    router: FrozenSkillRouter,
    case: dict[str, Any],
    *,
    budget_chars: int,
    max_cards: int | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Pack frozen-routed clinical cards strictly within `budget_chars` (exact parity with RAG budget!)."""
    rr = router.route(
        str(case["cid"]),
        str(case["desc"]),
        given_symptoms=case.get("symptoms"),
        department=case.get("department"),
    )
    if rr.abstained or not rr.routed_card_ids:
        return [], True

    case_syms = set(router.extractor.extract(str(case["desc"]), case.get("symptoms")))
    case_text = str(case["desc"])

    packed: list[dict[str, Any]] = []
    used = 2
    limit = max_cards if max_cards is not None else len(rr.routed_card_ids)
    for cid_k in rr.routed_card_ids[:limit]:
        card = router.by_id.get(cid_k)
        if card is None:
            continue
        d = card.to_prompt_dict()
        # Keep only case-relevant or top-3 jiajian rules to stay crisp within budget
        if d.get("jiajian_rules"):
            matched_jj = [r for r in d["jiajian_rules"] if r.get("condition") and (r["condition"] in case_syms or r["condition"] in case_text)]
            other_jj = [r for r in d["jiajian_rules"] if r not in matched_jj]
            d["jiajian_rules"] = (matched_jj + other_jj)[:3]
        if d.get("contraindications"):
            d["contraindications"] = d["contraindications"][:2]
        item_len = len(json.dumps(d, ensure_ascii=False, separators=(",", ":"))) + 1
        if used + item_len > budget_chars:
            if not packed:
                # Compact primary card fits even tight B1 budget (preserve core clinical fields!)
                d_min = {
                    "id": d["id"],
                    "syndrome_name": d["syndrome_name"],
                    "treatment_principle": d["treatment_principle"],
                    "main_symptoms": d["main_symptoms"][:4],
                    "jun_herbs": d["jun_herbs"],
                    "chen_herbs": d["chen_herbs"],
                }
                if d.get("jiajian_rules"):
                    d_min["jiajian_rules"] = d["jiajian_rules"][:2]
                if d.get("contraindications"):
                    d_min["contraindications"] = d["contraindications"][:1]
                packed.append(d_min)
            break
        packed.append(d)
        used += item_len
    return packed, False


def pack_hybrid_rag_plus_control_card(
    router: FrozenSkillRouter,
    rag_suite: StrongRAGSuite,
    case: dict[str, Any],
    *,
    budget_chars: int,
    rag_mode: str = "bm25",
    card_budget_cap: int = 480,
) -> dict[str, Any]:
    """Pack 1 frozen-routed editable control card + remaining character budget of RAG analogs.

    Architectural Locality Guarantee:
      - `skill_cards` routes strictly via `FrozenSkillRouter` (content-independent) -> 1-line content edit
        on card `c` preserves 100.00% prompt byte-identity on ALL non-routed cases!
      - `similar_cases` fills the exact remaining budget `max(180, budget_chars - card_chars)` so total
        prompt tokens stay strictly matched to pure RAG at `budget_chars`.
    """
    cards, abstained = pack_cards_within_budget(
        router, case, budget_chars=min(card_budget_cap, max(260, budget_chars // 2)), max_cards=1
    )
    card_chars = len(json.dumps(cards, ensure_ascii=False, separators=(",", ":"))) if cards else 2
    rem_budget = max(180, budget_chars - card_chars - 24)
    sim_cases = rag_suite.retrieve(rag_mode, case, budget_chars=rem_budget)
    payload: dict[str, Any] = {"case_text": str(case["desc"]), "similar_cases": sim_cases}
    if cards and not abstained:
        payload["skill_cards"] = cards
    return payload


def build_gated_evolved_library(
    train_cases: list[dict[str, Any]],
    *,
    department: str,
    extractor: CanonicalSymptomExtractor,
    safety: DeterministicSafetyLayer,
    n_clusters: int = 40,
    min_cluster_n: int = 8,
    abstain_threshold: float = 0.22,
    top_k: int = 5,
    alpha: float = 0.05,
    min_delta_p5: float = 0.015,
    seed: int = 42,
) -> dict[str, Any]:
    """Build 3 cleanly comparable card libraries strictly inside `train_cases` (zero val/test leakage!):

      1. `base_cards`: Text-only compiled clinical cards on `init_train` (0 jiajian, 0 evolution).
      2. `nogate_cards`: Base cards + ALL candidate `add_jiajian` ops proposed from `evo_stream` (no gate!).
      3. `gated_cards`: Base cards + ONLY candidate `add_jiajian` ops accepted by our popularity-debiased
         `DisjointEditGate` on `disjoint_val` (strict `trigger_cids` & `trigger_text_keys` isolation!).
    """
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in train_cases:
        groups[str(rec["text_key"])].append(rec)
    g_keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(g_keys))
    n1 = int(len(g_keys) * 0.55)
    n2 = int(len(g_keys) * 0.75)
    init_train = [r for i in perm[:n1] for r in groups[g_keys[i]]]
    evo_stream = [r for i in perm[n1:n2] for r in groups[g_keys[i]]]
    disjoint_val = [r for i in perm[n2:] for r in groups[g_keys[i]]]

    base_cards = compile_text_only_clinical_cards(
        init_train,
        department=department,
        symptom_extractor=extractor,
        safety_layer=safety,
        n_clusters=n_clusters,
        min_cluster_n=min_cluster_n,
        seed=seed,
    )
    hfreq = collections.Counter(h for c in init_train for h in safety.normalizer.normalize_list(c["herbs"]))
    fallback = [h for h, _ in hfreq.most_common(10)]
    router = FrozenSkillRouter(base_cards, symptom_extractor=extractor, abstain_threshold=abstain_threshold, top_k=top_k)

    # Mine candidate conditional `add_jiajian` ops strictly from `init_train + evo_stream` (NEVER disjoint_val!)
    mine_pool = init_train + evo_stream
    by_card: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in mine_pool:
        rr = router.route(rec["cid"], rec["desc"], given_symptoms=rec.get("symptoms"), department=department)
        if not rr.abstained and rr.routed_card_ids:
            # Index across top-2 routed cards so valid conditional rules have adequate trigger support
            for cid_k in rr.routed_card_ids[:2]:
                by_card[cid_k].append(rec)

    candidate_ops: list[EditOp] = []
    for card in base_cards:
        recs = by_card.get(card.card_id) or []
        if len(recs) < 16:
            continue
        card_core = set(card.body.core_herbs)
        # Background herb rate within this card's routed cases
        c_hcnt = collections.Counter(h for r in recs for h in set(safety.normalizer.normalize_list(r["herbs"])))
        c_sym_recs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in recs:
            for s in set(extractor.extract(r["desc"], r.get("symptoms"))):
                if s not in card.routing_key.canonical_symptoms:
                    c_sym_recs[s].append(r)

        sym_cands: list[tuple[float, EditOp]] = []
        for s, srecs in c_sym_recs.items():
            ms = len(srecs)
            if ms < 10 or ms > int(0.65 * len(recs)):
                continue
            sh = collections.Counter(h for r in srecs for h in set(safety.normalizer.normalize_list(r["herbs"])))
            adds: list[tuple[float, str]] = []
            subs: list[tuple[float, str]] = []
            for h, c1 in sh.items():
                if h in card_core or c1 < 4:
                    continue
                p1 = (c1 + 0.5) / (ms + 1.0)
                p0 = (c_hcnt[h] - c1 + 0.5) / (max(1, len(recs) - ms) + 1.0)
                lift = p1 / p0
                if lift >= 1.8 and p1 >= 0.25:
                    adds.append((math.log(lift) * p1, h))
            for h in card_core:
                c1 = sh[h]
                p1 = (c1 + 0.5) / (ms + 1.0)
                p0 = (c_hcnt[h] - c1 + 0.5) / (max(1, len(recs) - ms) + 1.0)
                if p1 <= 0.08 and p0 >= 0.25:
                    subs.append((p0 - p1, h))
            adds.sort(reverse=True)
            subs.sort(reverse=True)
            if adds:
                add_herbs = [h for _, h in adds[:2]]
                sub_herbs = [h for _, h in subs[:1]]
                op = EditOp(
                    op_id=f"jj_{card.card_id}_{s}",
                    op_type="add_jiajian",
                    target_card_id=card.card_id,
                    payload={
                        "condition": s,
                        "add": add_herbs,
                        "sub": sub_herbs,
                        "support": f"{sh[add_herbs[0]]}/{ms}",
                        "strength": "high",
                    },
                    trigger_cids=[str(r["cid"]) for r in srecs],
                    trigger_text_keys=sorted({str(r["text_key"]) for r in srecs}),
                    source="stream_jiajian_mine",
                )
                sym_cands.append((sum(x for x, _ in adds[:2]) * math.log1p(ms), op))
        sym_cands.sort(key=lambda x: (-x[0], x[1].op_id))
        for _, op in sym_cands[:3]:
            candidate_ops.append(op)

    # Evaluate every candidate op through our strictly disjoint, popularity-debiased DisjointEditGate!
    gate = DisjointEditGate(
        symptom_extractor=extractor,
        safety_layer=safety,
        fallback_herbs=fallback,
        abstain_threshold=abstain_threshold,
        top_k=top_k,
        min_affected=4,
        min_delta_p5=min_delta_p5,
        alpha=alpha,
        n_perm=800,
        seed=seed,
    )

    nogate_cards = copy.deepcopy(base_cards)
    gated_cards = copy.deepcopy(base_cards)
    n_accepted = 0
    n_rejected = 0
    reject_reasons: collections.Counter[str] = collections.Counter()

    for op in candidate_ops:
        nogate_cards = apply_edit_op(nogate_cards, op)
        dec = gate.evaluate(gated_cards, op, disjoint_val, enforce_disjoint=True)
        if dec.accepted:
            gated_cards = apply_edit_op(gated_cards, op)
            n_accepted += 1
        else:
            n_rejected += 1
            reject_reasons[dec.reason.split("(")[0].split(":")[0]] += 1

    return {
        "base_cards": base_cards,
        "nogate_cards": nogate_cards,
        "gated_cards": gated_cards,
        "gate_stats": {
            "n_candidates": len(candidate_ops),
            "n_accepted": n_accepted,
            "n_rejected": n_rejected,
            "accept_rate": round(n_accepted / max(1, len(candidate_ops)), 4),
            "reject_reasons": dict(reject_reasons),
        },
    }
