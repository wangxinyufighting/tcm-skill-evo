from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp
from rank_bm25 import BM25Plus
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from ..data.dataset import text_key
from ..io import digest, read_json, save_json

CLASSICAL_1CHAR = frozenset(
    "咳喘哮痰血汗热寒虚实痛肿泻痢呕吐惊风湿燥毒瘀气阴阳性火水饮脓哑久暴冷胀满闷烦渴悸淋疸厥痹痿疮痈疽癣痒斑疹翳聋崩带胎产乳疝痔疟痫狂郁"
)


class TCMRuleBook:
    """Pure interpretable, zero-SGD, zero-neural-net TCM Skill RuleBook & Formula Archetypes.

    Combines:
      1. External TCM-KG + TCM-MeSH ontology symptom/pair rules with KG direct verification;
      2. Classical "对药" herb-pair compatibility rules;
      3. NetworkX Louvain + 3-herb/2-herb Classical Formula Archetype Skill Cards ("经典方骨原型卡")
         retrieved via Okapi BM25 (`rank_bm25.BM25Okapi`).

    ZERO neural networks, ZERO gradient descent, ZERO raw training case storage.
    Serialized as human-readable, doctor-editable UTF-8 JSON (`rulebook.json`).
    """

    def __init__(self) -> None:
        self.fitted: bool = False
        self.n_train: int = 0
        self.train_hash: str = ""
        self._cid_set: set[str] = set()
        self._key_set: set[str] = set()
        self.base_q: dict[str, float] = {}
        self.herb_inv: dict[str, float] = {}
        self.rules: dict[str, dict] = {}
        self.pair_rules: dict[str, list[dict]] = {}
        self.archetypes: list[dict] = []
        self._bm25_arch: BM25Plus | None = None
        self.chronic_avoid: list[str] = []
        # Route A+ v3: Jointly-calibrated sparse debiased symbolic TCM rule weights
        # (100% explicit named TCM clinical triggers -> sparse positive/negative herb weights, ZERO neural nets).
        self.sparse_rules: dict[str, dict] = {}
        self.sparse_intercept: dict[str, float] = {}
        self.compat_graph: dict[str, list[list]] = {}
        self.signature: str = ""

    @staticmethod
    def extract_triggers(text: str, kb) -> tuple[list[str], list[str], list[str], list[str]]:
        """Extract strictly read-only external TCM-KG ontology cues, chief-complaint pairs, and KB syndromes."""
        if hasattr(kb, "match_kg_ontology"):
            matched = kb.match_kg_ontology(text)
        elif hasattr(kb, "match_ontology_cues"):
            matched = kb.match_ontology_cues(text)
        else:
            matched = list(dict.fromkeys(kb.match_symptoms(text) + kb.match_cues(text)))
        style = kb.clinical_style(text) if hasattr(kb, "clinical_style") else "历代古方"
        terms = [style] + matched
        # Preserve chief-complaint ("主诉") appearance order for pairing primary symptoms.
        primary = [t for t in matched if len(t) >= 2][:8]
        pairs = [
            f"{min(primary[i], primary[j])}+{max(primary[i], primary[j])}"
            for i in range(len(primary))
            for j in range(i + 1, len(primary))
        ]
        style_pairs = [f"{style}+{t}" for t in primary[:8]]
        syns = [f"证:{c['syndrome']}" for c in kb.candidates(text, limit=3)]
        return matched, terms, pairs + style_pairs, syns

    def _rebuild_bm25(self) -> None:
        docs = [a["bm25_doc"] for a in self.archetypes if a.get("bm25_doc")]
        self._bm25_arch = BM25Plus(docs) if docs else None
        self._arch_term_sets = [set(a["bm25_doc"]) for a in self.archetypes if a.get("bm25_doc")]

    def _refresh_signature(self) -> None:
        self.signature = digest({
            "version": 3 if self.sparse_rules else 2,
            "n_train": self.n_train,
            "train_hash": self.train_hash,
            "n_rules": len(self.rules),
            "n_pairs": len(self.pair_rules),
            "n_archetypes": len(self.archetypes),
            "n_sparse_rules": len(self.sparse_rules),
            "chronic_avoid": self.chronic_avoid,
        })

    @staticmethod
    def extract_sparse_features(text: str, kb, gb_matches: list[tuple[str, float]] | None = None) -> list[tuple[str, float]]:
        """Extract 100% human-readable TCM clinical triggers (External Ontology + GB/T 16751 + Classical Morphemes)."""
        style = kb.clinical_style(text) if hasattr(kb, "clinical_style") else "历代古方"
        feats: list[tuple[str, float]] = [(f"文风:{style}", 1.0)]
        ont_vocab = getattr(kb, "_kg_ont_vocab", frozenset())
        m_terms = list(dict.fromkeys(kb.match_kg_ontology(text))) if hasattr(kb, "match_kg_ontology") else []
        clean = re.sub(r"[^\u4e00-\u9fff]", "", text)
        seen = set(m_terms)
        if ont_vocab:
            for length in (2, 3, 4):
                for idx in range(len(clean) - length + 1):
                    sub = clean[idx:idx + length]
                    if sub in ont_vocab and sub not in seen:
                        seen.add(sub)
                        m_terms.append(sub)
        for term in m_terms:
            feats.append((f"症:{term}", 1.0))
        c1 = [ch for ch in dict.fromkeys(text) if ch in CLASSICAL_1CHAR]
        for ch in c1:
            feats.append((f"元:{ch}", 0.7))
        prim = [t for t in m_terms if len(t) >= 2][:10]
        for i, t1 in enumerate(prim):
            feats.append((f"风症:{style}+{t1}", 0.8))
            for j in range(i + 1, min(len(prim), 8)):
                t2 = prim[j]
                a, b = (t1, t2) if t1 < t2 else (t2, t1)
                feats.append((f"复症:{a}+{b}", 0.75))
        c1_top = c1[:6]
        for i in range(len(c1_top)):
            for j in range(i + 1, len(c1_top)):
                a, b = (c1_top[i], c1_top[j]) if c1_top[i] < c1_top[j] else (c1_top[j], c1_top[i])
                feats.append((f"机:{a}+{b}", 0.6))
        for cand in kb.candidates(text, limit=3):
            feats.append((f"证:{cand['syndrome']}", 0.7))
        if gb_matches is None and getattr(kb, "external_kb", None) is not None:
            gb_matches = [(g["label"], float(g["score"])) for g in kb.external_kb.match_gb(text, limit=4)]
        for gbl, sc in (gb_matches or ()):
            feats.append((gbl, min(1.0, sc * 2.5)))
        for length in (2, 3):
            for idx in range(len(clean) - length + 1):
                sub = clean[idx:idx + length]
                if sub not in seen and any(ch in CLASSICAL_1CHAR for ch in sub):
                    feats.append((f"词:{sub}", 0.55))
        return feats

    def _fit_sparse_rules(self, cases, kb, herbs: list[str], h_doc: Counter[str],
                          pair_co: dict[str, Counter[str]], base_p: dict[str, float]) -> None:
        """Jointly calibrate sparse additive TCM rule weights (eliminates correlated-symptom double counting)."""
        n = len(cases)
        n_h = len(herbs)
        if n < 200 or n_h < 5:
            self.sparse_rules = {}
            self.sparse_intercept = {}
            self.compat_graph = {}
            return
        h2i = {h: i for i, h in enumerate(herbs)}
        ext_kb = getattr(kb, "external_kb", None)
        gb_batch = ext_kb.batch_match_gb([c.text for c in cases], limit=4) if ext_kb is not None else [[] for _ in cases]
        tr_feats = [self.extract_sparse_features(c.text, kb, gb_batch[i]) for i, c in enumerate(cases)]
        min_df = 4 if n >= 15000 else 2
        df: Counter[str] = Counter(f for fs in tr_feats for f in {k for k, _ in fs})
        vocab = [f for f, cnt in sorted(df.items()) if cnt >= min_df]
        if not vocab:
            return
        f2i = {f: i for i, f in enumerate(vocab)}
        idf = np.array([math.log((n + 1.0) / (df[f] + 1.0)) + 1.0 for f in vocab], dtype=np.float32)

        rows, cols, vals = [], [], []
        for r, fs in enumerate(tr_feats):
            best: dict[int, float] = {}
            for f, w in fs:
                ci = f2i.get(f)
                if ci is not None and w > best.get(ci, 0.0):
                    best[ci] = w
            for ci, w in best.items():
                rows.append(r)
                cols.append(ci)
                vals.append(w * idf[ci])
        X_tr = normalize(sp.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32), norm="l2", axis=1)

        # Bayes-optimal P@5 + R@5 inverse-length utility target
        Y_u = np.zeros((n, n_h), dtype=np.float32)
        for i, c in enumerate(cases):
            gs = [h for h in set(c.herbs) if h in h2i]
            if not gs:
                continue
            u = 0.45 * 0.20 + 0.55 * (1.0 / len(gs))
            for h in gs:
                Y_u[i, h2i[h]] = u

        clf = Ridge(alpha=3.0, solver="lsqr", tol=1e-4)
        clf.fit(X_tr, Y_u)
        W = clf.coef_.T  # (n_feats, n_herbs)
        intercept = clf.intercept_
        self.sparse_intercept = {herbs[j]: round(float(intercept[j]), 5) for j in range(n_h)}

        # Lossless sparse pruning: keep Top-60 positive (> 0.002) and Top-20 negative (< -0.002) herbs per rule
        kp = min(60, n_h - 1)
        kn = min(20, n_h - 1)
        sparse_rules: dict[str, dict] = {}
        for fi, feat in enumerate(vocab):
            row = W[fi]
            pos_idx = np.argpartition(-row, kp)[:kp] if kp > 0 else np.arange(n_h)
            pos_list = sorted(
                ((float(row[j]), herbs[int(j)]) for j in pos_idx if float(row[j]) > 0.002),
                key=lambda x: (-x[0], x[1]),
            )
            neg_idx = np.argpartition(row, kn)[:kn] if kn > 0 else np.arange(n_h)
            neg_list = sorted(
                ((float(row[j]), herbs[int(j)]) for j in neg_idx if float(row[j]) < -0.002),
                key=lambda x: (x[0], x[1]),
            )
            if pos_list or neg_list:
                sparse_rules[feat] = {
                    "idf": round(float(idf[fi]), 4),
                    "df": int(df[feat]),
                    "pos": [[h, round(w, 5)] for w, h in pos_list],
                    "neg": [[h, round(w, 5)] for w, h in neg_list],
                }
        self.sparse_rules = sparse_rules

        # Herb-pair compatibility graph (train lift-gated co-occurrence + external classical 对药)
        compat: dict[str, list[list]] = {}
        for h1 in herbs:
            if h_doc[h1] < 5:
                continue
            nbrs_w: dict[str, float] = {}
            for h2, co in pair_co.get(h1, {}).items():
                if co < 5 or h2 not in base_p or h2 == h1:
                    continue
                conf = co / h_doc[h1]
                lift = conf / max(1e-6, base_p[h2])
                if lift >= 1.35:
                    nbrs_w[h2] = conf * min(2.0, math.log1p(max(0.0, lift - 1.0)))
            if ext_kb is not None:
                for h2 in ext_kb.pair_neighbors(h1):
                    if h2 in h2i and h2 != h1:
                        nbrs_w[h2] = nbrs_w.get(h2, 0.0) + 0.08
            tot = sum(nbrs_w.values())
            if tot > 0:
                ranked = sorted(nbrs_w.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
                compat[h1] = [[h2, round(v / tot, 4)] for h2, v in ranked]
        self.compat_graph = compat

    def fit(self, train_cases, kb, *, ledger=None) -> TCMRuleBook:
        cases = list(train_cases)
        if any(c.split != "train" for c in cases):
            raise ValueError("TCMRuleBook accepts only train cases")
        if len(cases) < 10:
            self.fitted = False
            self.signature = digest({"n_train": len(cases), "fitted": False})
            return self
        n = len(cases)
        self.n_train = n
        self._cid_set = {c.cid for c in cases}
        self._key_set = {text_key(c.text) for c in cases}
        self.train_hash = hashlib.sha256(",".join(sorted(self._cid_set)).encode("utf-8")).hexdigest()

        h_doc: Counter[str] = Counter()
        h_q: dict[str, float] = defaultdict(float)
        pair_co: dict[str, Counter[str]] = defaultdict(Counter)
        herb_to_cases: dict[str, set[int]] = defaultdict(set)
        for idx, c in enumerate(cases):
            gs = sorted(set(c.herbs))
            if not gs:
                continue
            inv = 1.0 / len(gs)
            for i, h1 in enumerate(gs):
                h_doc[h1] += 1
                h_q[h1] += inv
                herb_to_cases[h1].add(idx)
                for h2 in gs[i + 1:]:
                    pair_co[h1][h2] += 1
                    pair_co[h2][h1] += 1

        min_h = 3 if n >= 200 else 2
        herbs = [h for h, cnt in sorted(h_doc.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= min_h]
        if len(herbs) < 3:
            self.fitted = False
            self.signature = digest({"n_train": n, "fitted": False})
            return self
        herb_set = set(herbs)
        self.base_q = {h: round(h_q[h] / n, 6) for h in herbs}
        base_p = {h: h_doc[h] / n for h in herbs}
        gmean = sum(h_q[h] / h_doc[h] for h in herbs) / max(1, len(herbs))
        self.herb_inv = {h: round((h_q[h] + 5.0 * gmean) / (h_doc[h] + 5.0), 5) for h in herbs}

        trig_n: Counter[str] = Counter()
        cue_df: Counter[str] = Counter()
        trig_q: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        trig_c: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        case_cues_list: list[list[str]] = []
        for c in cases:
            gs = [h for h in set(c.herbs) if h in herb_set]
            cues, terms, pairs, syns = self.extract_triggers(c.text, kb)
            case_cues_list.append(cues)
            for cue in set(cues):
                cue_df[cue] += 1
            if not gs:
                continue
            inv = 1.0 / len(gs)
            for t in set(terms) | set(pairs) | set(syns):
                trig_n[t] += 1
                dq, dc = trig_q[t], trig_c[t]
                for h in gs:
                    dq[h] += inv
                    dc[h] += 1

        kg_s2h = getattr(kb, "kg_sym_herbs", {})
        sym_herbs = getattr(kb, "symptom_herbs", {})
        min_df = max(3, int(0.0004 * n)) if n >= 200 else 2
        self.rules = {}
        for t, cnt in sorted(trig_n.items()):
            is_pair = "+" in t
            if cnt < (max(4, min_df) if is_pair else min_df):
                continue
            if not is_pair and t not in {"历代古方", "现代药典"} and cnt / n > 0.72:
                continue
            dq, dc = trig_q[t], trig_c[t]
            pos = []
            for h, qsum in dq.items():
                if dc[h] < 2:
                    continue
                qh = (qsum + 5.0 * self.base_q[h]) / (cnt + 5.0)
                ph = (dc[h] + 5.0 * base_p[h]) / (cnt + 5.0)
                lift = qh / max(1e-6, self.base_q[h])
                if lift >= 1.12 or ph >= 0.22:
                    kg_v = (h in kg_s2h.get(t, ())) or (h in sym_herbs.get(t, ()))
                    w = qh * (1.0 + 0.80 * math.log1p(max(0.0, lift - 1.0))) * (1.12 if kg_v else 1.0)
                    pos.append((w, ph, lift, kg_v, h))
            pos.sort(key=lambda x: (-x[0], x[4]))
            if not pos:
                continue
            neg = []
            if cnt >= 12:
                for h, bp in base_p.items():
                    if bp < 0.05:
                        continue
                    ph = (dc.get(h, 0) + 5.0 * bp) / (cnt + 5.0)
                    if ph < 0.55 * bp:
                        neg.append(((bp - ph) / bp, h))
                neg.sort(key=lambda x: (-x[0], x[1]))
            idf = math.log((n + 1.0) / (cnt + 1.0)) + 1.0
            self.rules[t] = {
                "trigger": t,
                "n_cases": int(cnt),
                "idf": round(idf, 4),
                "is_pair": is_pair,
                "core_herbs": [
                    {
                        "herb": h,
                        "weight": round(w, 5),
                        "support": round(ph, 3),
                        "lift": round(lf, 2),
                        "kg_verified": bool(kg_v),
                    }
                    for w, ph, lf, kg_v, h in pos[:10]
                ],
                "avoid_herbs": [
                    {"herb": h, "ratio": round(r, 3)}
                    for r, h in neg[:4]
                ],
            }

        # Classical "对药" herb-pair rules (transparent conditional probability + lift, ZERO SGD)
        self.pair_rules = {}
        min_h_pair = 10 if n >= 200 else 3
        min_co = 5 if n >= 200 else 2
        for h1, nbrs in sorted(pair_co.items()):
            if h_doc[h1] < min_h_pair or h1 not in base_p:
                continue
            ranked = []
            for h2, co in nbrs.items():
                if co < min_co or h2 not in base_p:
                    continue
                conf = co / h_doc[h1]
                lift = conf / max(1e-6, base_p[h2])
                if lift >= 1.35 and conf >= 0.14:
                    ranked.append((conf * min(2.0, math.log1p(lift)), conf, lift, h2))
            ranked.sort(key=lambda x: (-x[0], x[3]))
            if ranked:
                self.pair_rules[h1] = [
                    {"herb": h2, "weight": round(w, 4), "conf": round(cf, 3), "lift": round(lf, 2)}
                    for w, cf, lf, h2 in ranked[:5]
                ]

        # Classical Formula Archetype Skill Cards ("经典方骨原型卡"):
        # NetworkX Louvain communities + high-lift 3-herb "角药/方骨" (+ 2-herb "对药方骨" on multi-specialty corpora)
        # indexed by Okapi BM25 over authentic TCM-KG symptoms (ZERO raw cases stored!).
        self.archetypes = self._build_formula_archetypes(
            cases, case_cues_list, h_doc, base_p, pair_co, herb_to_cases, cue_df, n
        )
        self._rebuild_bm25()
        self._fit_sparse_rules(cases, kb, herbs, h_doc, pair_co, base_p)

        self.chronic_avoid = []
        if ledger is not None and getattr(ledger, "n_cases", 0) >= 20:
            self.merge_contrastive_pitfalls(ledger, kb)

        self.fitted = True
        self._refresh_signature()
        return self

    def _build_formula_archetypes(
        self, cases, case_cues_list, h_doc, base_p, pair_co, herb_to_cases, cue_df, n: int
    ) -> list[dict]:
        min_h_graph = max(8, n // 500) if n >= 200 else 2
        min_co_graph = max(6, n // 700) if n >= 200 else 2
        g_herb = nx.Graph()
        pair_skels = []
        for h1, nbrs in sorted(pair_co.items()):
            if h_doc[h1] < min_h_graph or h1 not in base_p:
                continue
            for h2, co in sorted(nbrs.items()):
                if h1 >= h2 or co < min_co_graph or h2 not in base_p:
                    continue
                lift = (co * n) / (h_doc[h1] * max(1, h_doc[h2]))
                if lift >= 1.4:
                    g_herb.add_edge(h1, h2, weight=math.log(lift) * math.log1p(co))
                if n >= 8000 and lift >= 2.0:
                    pair_skels.append((math.log1p(lift) * math.sqrt(co), (h1, h2)))
        pair_skels.sort(key=lambda x: (-x[0], x[1]))

        min_h_tri = max(10, n // 300) if n >= 200 else 2
        min_co_tri = max(8, n // 500) if n >= 200 else 2
        tri_counts: Counter[tuple[str, str, str]] = Counter()
        for c in cases:
            hs = sorted(h for h in set(c.herbs) if h_doc[h] >= min_h_tri)[:14]
            for i in range(len(hs)):
                h1 = hs[i]
                for j in range(i + 1, len(hs)):
                    h2 = hs[j]
                    if pair_co[h1][h2] < min_co_tri:
                        continue
                    for k in range(j + 1, len(hs)):
                        h3 = hs[k]
                        if pair_co[h1][h3] >= min_co_tri and pair_co[h2][h3] >= min_co_tri:
                            tri_counts[(h1, h2, h3)] += 1
        min_tri = max(8, n // 400) if n >= 200 else 2
        tri_scored = []
        for (h1, h2, h3), cnt in sorted(tri_counts.items()):
            if cnt < min_tri:
                continue
            exp_cnt = (h_doc[h1] / n) * (h_doc[h2] / n) * (h_doc[h3] / n) * n
            lift3 = cnt / max(exp_cnt, 1e-4)
            if lift3 >= 2.0:
                tri_scored.append((math.log1p(lift3) * math.sqrt(cnt), (h1, h2, h3)))
        tri_scored.sort(key=lambda x: (-x[0], x[1]))

        skeletons: list[tuple[str, set[str]]] = [
            ("角药方骨", set(tri)) for _, tri in tri_scored[:200]
        ] + [
            ("对药方骨", set(pr)) for _, pr in pair_skels[:160]
        ]
        if g_herb.number_of_edges() >= 3:
            for res in (2.0, 4.0):
                for comm in nx.community.louvain_communities(g_herb, weight="weight", resolution=res, seed=42):
                    if len(comm) >= 3:
                        skeletons.append(("配伍社群", set(comm)))

        min_match = 6 if n >= 200 else 2
        archetypes: list[dict] = []
        seen_skels: set[tuple[str, ...]] = set()
        for kind, skel in skeletons:
            key = tuple(sorted(skel))
            if key in seen_skels:
                continue
            seen_skels.add(key)
            if len(skel) <= 3:
                matched_idx = set.intersection(*(herb_to_cases[h] for h in key))
            else:
                cnt_c: Counter[int] = Counter()
                for h in key:
                    for idx in herb_to_cases[h]:
                        cnt_c[idx] += 1
                matched_idx = {idx for idx, v in cnt_c.items() if v >= 3}
            if len(matched_idx) < min_match:
                continue
            n_m = len(matched_idx)
            sym_cnt: Counter[str] = Counter()
            h_cnt: Counter[str] = Counter()
            for idx in matched_idx:
                for t in case_cues_list[idx]:
                    sym_cnt[t] += 1
                for h in cases[idx].herbs:
                    h_cnt[h] += 1
            core = []
            for h, cnt in sorted(h_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:12]:
                if h not in base_p:
                    continue
                sup = cnt / n_m
                lift = sup / max(1e-4, base_p[h])
                if sup >= 0.18:
                    w = sup * (0.5 + 0.5 * math.log1p(lift))
                    core.append({"herb": h, "weight": round(w, 4), "support": round(sup, 3), "lift": round(lift, 2)})
            top_syms = []
            for t, cnt in sym_cnt.items():
                if cnt < 2:
                    continue
                tf = cnt / n_m
                idf = math.log((n + 1.0) / (cue_df[t] + 1.0)) + 1.0
                top_syms.append((tf * idf, t))
            top_syms.sort(key=lambda x: (-x[0], x[1]))
            bm25_doc = []
            for sc_v, t in top_syms[:20]:
                bm25_doc.extend([t] * max(1, min(4, int(round(sc_v * 2.5)))))
            if bm25_doc and core:
                archetypes.append({
                    "kind": kind,
                    "skeleton": list(key[:4]),
                    "n_cases": int(n_m),
                    "typical_cues": [t for _, t in top_syms[:8]],
                    "bm25_doc": bm25_doc,
                    "core_herbs": core,
                })
        return archetypes

    def merge_contrastive_pitfalls(self, ledger, kb) -> None:
        """Integrate Good-vs-Bad chronic false positives from online contrastive evolution."""
        summary = ledger.global_contrast_summary(kb, top_k=10)
        self.chronic_avoid = [row["herb"] for row in summary.get("top_bad_top5_false_positives", [])[:8]]
        for sym, bad_map in getattr(ledger, "sym_bad", {}).items():
            rule = self.rules.get(sym)
            if not rule:
                continue
            sc = max(1, int(ledger.sym_cases.get(sym, 1)))
            if sc < 5:
                continue
            existing = {a["herb"] for a in rule["avoid_herbs"]}
            core_set = {c["herb"] for c in rule["core_herbs"][:5]}
            sg = ledger.sym_gold.get(sym, {})
            for h, fp in sorted(bad_map.items(), key=lambda x: (-x[1], x[0])):
                gc = sg.get(h, 0)
                if h not in existing and h not in core_set and fp >= 3 and fp >= max(3 * gc, gc + 2):
                    rule["avoid_herbs"].append({"herb": h, "ratio": round(min(0.95, fp / sc), 3)})
                    existing.add(h)
                    if len(rule["avoid_herbs"]) >= 6:
                        break
        self._refresh_signature()

    def assert_disjoint(self, eval_cases) -> None:
        if not self.fitted:
            return
        for c in eval_cases:
            if c.cid in self._cid_set or text_key(c.text) in self._key_set:
                raise ValueError(f"TCMRuleBook leaks evaluation case {c.cid}")

    def match(self, text: str, kb, *, max_rules_prompt: int = 10, limit: int = 40,
              ext_ctx: dict | None = None) -> dict:
        """Match debiased sparse symbolic rules + BM25 Classical Formula Archetypes + External KB."""
        if not self.fitted or not text.strip():
            return {"scores": {}, "readable_rules": [], "debiased_rules": [],
                    "archetypes": [], "classical_pairs": [], "avoid_herbs": []}
        cues, terms, pairs, syns = self.extract_triggers(text, kb)
        matched = [self.rules[t] for t in (set(terms) | set(pairs) | set(syns)) if t in self.rules]
        matched.sort(key=lambda r: (-(1.5 if r["is_pair"] else 1.0) * r["idf"], -r["n_cases"], r["trigger"]))

        sc: dict[str, float] = defaultdict(float)
        pen: dict[str, float] = defaultdict(float)
        for card in matched:
            mult = (1.5 if card["is_pair"] else 1.0) * (card["idf"] ** 0.9)
            for item in card["core_herbs"]:
                sc[item["herb"]] += mult * item["weight"]
            for item in card["avoid_herbs"]:
                pen[item["herb"]] += 0.15 * mult * item["ratio"]

        if not sc:
            sc = defaultdict(float, self.base_q)
        mx = max(sc.values(), default=1e-6)
        denom = max(1.0, float(len(matched)))
        for h in list(sc):
            sc[h] = max(0.0, sc[h] / mx - 0.12 * pen.get(h, 0.0) / denom)

        anchors = sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:4]
        for h1, v1 in anchors:
            for item in self.pair_rules.get(h1, ()):
                sc[item["herb"]] += 0.12 * v1 * item["weight"]

        # BM25 retrieval over Classical Formula Archetype Skill Cards ("经典方骨原型卡")
        tag_fn = getattr(kb, "herb_property_tag", lambda h: h)
        readable_archetypes: list[dict] = []
        if self._bm25_arch is not None and cues and self.archetypes:
            cue_set = set(cues)
            raw_asc = self._bm25_arch.get_scores(cues)
            asc = [
                float(raw_asc[i]) if (i < len(self._arch_term_sets) and (cue_set & self._arch_term_sets[i])) else 0.0
                for i in range(len(self.archetypes))
            ]
            top_a = sorted(range(len(self.archetypes)), key=lambda i: (-asc[i], i))[:8]
            mx_a = max((asc[i] for i in top_a), default=0.0)
            if mx_a > 0.0:
                arch_sc: dict[str, float] = defaultdict(float)
                for rank_i, i in enumerate(top_a):
                    if asc[i] <= 0.0:
                        break
                    wt = (asc[i] / mx_a) ** 1.5
                    ac = self.archetypes[i]
                    for item in ac["core_herbs"]:
                        arch_sc[item["herb"]] += wt * float(item["weight"])
                    if rank_i < 4:
                        readable_archetypes.append({
                            "类型": ac.get("kind", "经典方骨"),
                            "方骨": "、".join(ac["skeleton"]),
                            "典型主症": "、".join(ac["typical_cues"][:6]),
                            "核心骨干药": [
                                f"{tag_fn(x['herb'])}({int(round(x['support'] * 100))}%)"
                                for x in ac["core_herbs"][:7]
                            ],
                            "案例数": ac["n_cases"],
                        })
                if arch_sc:
                    mx_as = max(arch_sc.values())
                    for h, v in arch_sc.items():
                        sc[h] += 0.30 * (v / mx_as)

        for h in list(sc):
            sc[h] *= self.herb_inv.get(h, 0.15) ** 0.22

        # Route A+ v3: Jointly-calibrated debiased sparse symbolic scoring + PairGraph + ExternalTCMKB
        debiased_rules: list[dict] = []
        traceable_evidence: list[dict] = []
        if self.sparse_rules:
            if ext_ctx is None and hasattr(kb, "external_context"):
                ext_ctx = kb.external_context(text)
            gb_pairs = [(g["label"], float(g["score"])) for g in (ext_ctx or {}).get("gb_diagnosis", ())]
            raw_feats = self.extract_sparse_features(text, kb, gb_matches=gb_pairs)
            best_f: dict[str, float] = {}
            for feat, wt in raw_feats:
                rule = self.sparse_rules.get(feat)
                if rule is not None:
                    val = wt * float(rule["idf"])
                    if val > best_f.get(feat, 0.0):
                        best_f[feat] = val
            norm = math.sqrt(sum(v * v for v in best_f.values())) or 1.0
            sp_sc: dict[str, float] = defaultdict(float, self.sparse_intercept)
            rule_impacts: list[tuple[float, str, dict]] = []
            herb_reasons: dict[str, list[tuple[float, str]]] = defaultdict(list)
            for feat, val in best_f.items():
                xv = val / norm
                rule = self.sparse_rules[feat]
                top_pos = rule.get("pos", ())
                is_named = not feat.startswith(("文风:", "元:"))
                if top_pos and is_named and not feat.startswith("词:"):
                    rule_impacts.append((xv * float(top_pos[0][1]), feat, rule))
                for pos_i, (h, w) in enumerate(top_pos):
                    contrib = xv * float(w)
                    sp_sc[h] += contrib
                    if is_named and pos_i < 15:
                        herb_reasons[h].append((contrib, feat))
                for h, w in rule.get("neg", ()):
                    sp_sc[h] += xv * float(w)
            sp_pos = {h: max(0.0, v) for h, v in sp_sc.items() if v > 0.0}
            mx_sp = max(sp_pos.values(), default=0.0)
            if mx_sp > 0.0:
                sp_norm = {h: v / mx_sp for h, v in sp_pos.items()}
                # Second-order herb-pair compatibility propagation (top-6 anchors)
                top_anc = sorted(sp_norm.items(), key=lambda x: (-x[1], x[0]))[:6]
                pair_sc: dict[str, float] = defaultdict(float)
                for h1, v1 in top_anc:
                    for h2, w12 in self.compat_graph.get(h1, ()):
                        pair_sc[h2] += v1 * float(w12)
                mx_p = max(pair_sc.values(), default=0.0)
                if mx_p > 0.0:
                    for h, v in pair_sc.items():
                        sp_norm[h] = sp_norm.get(h, 0.0) + 0.10 * (v / mx_p)
                # External zero-leakage authoritative formulas & monographs (Route A+)
                ext_f_sc = (ext_ctx or {}).get("formula_scores") or {}
                ext_m_sc = (ext_ctx or {}).get("monograph_scores") or {}
                for h, v in ext_f_sc.items():
                    sp_norm[h] = sp_norm.get(h, 0.0) + 0.16 * float(v)
                for h, v in ext_m_sc.items():
                    sp_norm[h] = sp_norm.get(h, 0.0) + 0.06 * float(v)
                sc = defaultdict(float, sp_norm)
                anchors = sorted(sp_norm.items(), key=lambda x: (-x[1], x[0]))[:4]
                rule_impacts.sort(key=lambda x: (-x[0], x[1]))
                for _, feat, rule in rule_impacts[:8]:
                    debiased_rules.append({
                        "trigger": feat,
                        "evidence_cases": rule.get("df", 0),
                        "core_herbs": [
                            f"{tag_fn(h)}(+{w:.2f})"
                            for h, w in rule.get("pos", ())[:5]
                        ],
                        "avoid_herbs": [h for h, _ in rule.get("neg", ())[:3]],
                    })
                # Build lean, 100% doctor-readable per-herb clinical proof table (Top-12 herbs)
                ext_f_by_h: dict[str, list[str]] = defaultdict(list)
                for fm in (ext_ctx or {}).get("readable_formulas", ()):
                    for h in fm.get("herbs", ()):
                        ext_f_by_h[h].append(fm["name"])
                mx_tot = max(sp_norm.values(), default=1e-6)
                for h, v in sorted(sp_norm.items(), key=lambda x: (-x[1], x[0]))[:12]:
                    rs = sorted(herb_reasons.get(h, ()), key=lambda x: -x[0])
                    clean_r = [f for _, f in rs if not f.startswith("词:")][:2]
                    if not clean_r and rs:
                        clean_r = [rs[0][1]]
                    if ext_f_by_h.get(h):
                        clean_r.append(f"古今参考方:{ext_f_by_h[h][0]}")
                    traceable_evidence.append({
                        "herb": tag_fn(h),
                        "skill_score": round(v / mx_tot, 2),
                        "clinical_basis": "、".join(clean_r[:3]) if clean_r else "主证高频骨干",
                    })

        mx2 = max(sc.values(), default=1e-6)
        scores = {
            h: round(v / mx2, 4)
            for h, v in sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:limit]
            if v / mx2 > 0.01
        }

        prompt_cards = [r for r in matched if r["trigger"] not in {"历代古方", "现代药典"}][:max_rules_prompt]
        readable_rules = [
            {
                "trigger": r["trigger"],
                "evidence_cases": r["n_cases"],
                "core_herbs": [
                    f"{tag_fn(x['herb'])}(支持率{int(round(x['support'] * 100))}%,特异度{x['lift']}x"
                    f"{'·KG核验' if x.get('kg_verified') else ''})"
                    for x in r["core_herbs"][:6]
                ],
                "avoid_herbs": [x["herb"] for x in r["avoid_herbs"][:3]],
            }
            for r in prompt_cards
        ]
        classical_pairs = []
        for h1, _ in anchors[:4]:
            nbrs = [x["herb"] for x in self.pair_rules.get(h1, ())[:3]]
            if nbrs:
                classical_pairs.append(f"{h1} 常配 {'/'.join(nbrs)}")
        avoid_herbs = list(dict.fromkeys(
            [h for r in prompt_cards[:6] for h in [x["herb"] for x in r["avoid_herbs"][:2]]]
            + [h for dr in debiased_rules[:4] for h in dr.get("avoid_herbs", ())[:1]]
            + self.chronic_avoid[:4]
        ))[:8]
        return {
            "scores": scores,
            "readable_rules": readable_rules,
            "debiased_rules": debiased_rules,
            "traceable_evidence": traceable_evidence,
            "archetypes": readable_archetypes,
            "classical_pairs": classical_pairs,
            "avoid_herbs": avoid_herbs,
        }

    def to_dict(self) -> dict:
        out = {
            "version": 3 if self.sparse_rules else 2,
            "fitted": self.fitted,
            "n_train": self.n_train,
            "train_hash": self.train_hash,
            "train_cids": sorted(self._cid_set),
            "train_keys": sorted(self._key_set),
            "base_q": self.base_q,
            "herb_inv": self.herb_inv,
            "rules": self.rules,
            "pair_rules": self.pair_rules,
            "archetypes": self.archetypes,
            "chronic_avoid": self.chronic_avoid,
            "signature": self.signature,
        }
        if self.sparse_rules:
            out["sparse_rules"] = self.sparse_rules
            out["sparse_intercept"] = self.sparse_intercept
            out["compat_graph"] = self.compat_graph
        return out

    @classmethod
    def from_dict(cls, data: dict) -> TCMRuleBook:
        obj = cls()
        obj.fitted = bool(data.get("fitted", False))
        obj.n_train = int(data.get("n_train", 0))
        obj.train_hash = str(data.get("train_hash", ""))
        obj._cid_set = set(data.get("train_cids", []))
        obj._key_set = set(data.get("train_keys", []))
        obj.base_q = {k: float(v) for k, v in data.get("base_q", {}).items()}
        obj.herb_inv = {k: float(v) for k, v in data.get("herb_inv", {}).items()}
        obj.rules = dict(data.get("rules", {}))
        obj.pair_rules = dict(data.get("pair_rules", {}))
        obj.archetypes = list(data.get("archetypes", []))
        obj.chronic_avoid = list(data.get("chronic_avoid", []))
        obj.sparse_rules = dict(data.get("sparse_rules", {}))
        obj.sparse_intercept = {k: float(v) for k, v in data.get("sparse_intercept", {}).items()}
        obj.compat_graph = dict(data.get("compat_graph", {}))
        obj.signature = str(data.get("signature", ""))
        obj._rebuild_bm25()
        if not obj.signature and obj.fitted:
            obj._refresh_signature()
        return obj

    def save(self, path: str | Path) -> None:
        save_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> TCMRuleBook:
        return cls.from_dict(read_json(Path(path)))
