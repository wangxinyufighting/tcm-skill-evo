"""Domain-agnostic ArchSkill v4 (RSME) engine for cross-domain generalization.

Applies the EXACT same Residual Skill-Manifold Evolution (RSME) algorithm
(`LOO-OSL v2A` online lossless discovery + prefix-causal 2-player counterfactual
`SkillGrowthLedger` + `CDM-SP` centered dual-manifold projection + `OSP`
orthogonal residual pursuit + exact 2-card NNLS composition + Grounded Tiered
Markdown Skill-Card Synthesis) to arbitrary text-to-label-set or high-cardinality
classification benchmarks without any domain-specific heuristics.

Supported task regimes:
- Multi-label structured set prediction (e.g., LexGLUE EUR-LEX, 100 EuroVoc concepts)
- High-cardinality fine-grained classification (e.g., FiNER-139 US-GAAP XBRL tags)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter_ns
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import sparse

_METHODS_DIR = str(Path(__file__).resolve().parents[1] / "methods")
if _METHODS_DIR not in sys.path:
    sys.path.insert(0, _METHODS_DIR)

from archskill_scaling import SEED, csr, kmeans, rank, unit
from archskill_scaling_v2 import PolicyV2, _jaccard, _mean_pair_cos
from archskill_v3 import (
    PairInteractionStats,
    SkillGrowthLedger,
    V3Config,
    exact_two_player_shapley,
)
from archskill_v4 import (
    V4Config,
    _exact_two_card_nnls,
    _solve_centered_projection,
)

_EN_WORD_RE = re.compile(r"[a-z][a-z0-9_]{1,30}|[0-9]+(?:\.[0-9]+)?")
_SPAN_RE = re.compile(r"\[([^\[\]]{1,48})\]")
_STOPWORDS = frozenset({
    "the", "of", "and", "to", "in", "a", "for", "on", "with", "by", "as", "at",
    "from", "that", "this", "is", "are", "was", "were", "be", "been", "being",
    "or", "an", "it", "its", "which", "shall", "have", "has", "had", "not",
    "having", "regard", "article", "paragraph",
})


@dataclass(frozen=True)
class GeneralCase:
    """Domain-agnostic benchmark instance."""

    cid: str
    text: str
    labels: tuple[str, ...]
    split: str


def tokenize_english(
    text: str,
    *,
    max_chars: int = 3500,
    max_tokens: int = 400,
    span_window: int = 8,
) -> tuple[str, ...]:
    """Standard English word unigram + bigram tokenizer with generic [span] context.

    Purely lexical (zero domain rules): if the input explicitly brackets a target
    span `[...]` (as in entity/span tagging benchmarks like FiNER-139), emits
    standard local window tokens `SPAN:<tok>` around the bracketed target so
    identical sentences querying different spans remain distinguishable for ALL
    retrieval baselines equally.
    """
    if type(text) is not str:
        raise TypeError("only plain strings are accepted")
    clipped = text[:max_chars]
    low = clipped.lower()
    raw_words = _EN_WORD_RE.findall(low)
    words = [w for w in raw_words if w not in _STOPWORDS and not (w.isdigit() and len(w) == 4 and (w.startswith("19") or w.startswith("20")))]
    if not words:
        words = raw_words[:16] or ["empty"]
    words = words[:max_tokens]

    feats: list[str] = []
    feats.extend(words)
    for i in range(len(words) - 1):
        feats.append(f"{words[i]}_{words[i + 1]}")

    # Generic marked-span local window (active only when `[span]` appears in text)
    m = _SPAN_RE.search(clipped)
    if m is not None:
        left_w = _EN_WORD_RE.findall(clipped[: m.start()].lower())[-span_window:]
        right_w = _EN_WORD_RE.findall(clipped[m.end() :].lower())[:span_window]
        span_w = _EN_WORD_RE.findall(m.group(1).lower())[:4]
        for dist, w in enumerate(reversed(left_w), 1):
            feats.append(f"L{min(dist, 4)}:{w}")
            feats.append(f"SPAN:{w}")
        for dist, w in enumerate(right_w, 1):
            feats.append(f"R{min(dist, 4)}:{w}")
            feats.append(f"SPAN:{w}")
        for i in range(len(left_w) - 1):
            feats.append(f"SPAN:{left_w[i]}_{left_w[i + 1]}")
        for i in range(len(right_w) - 1):
            feats.append(f"SPAN:{right_w[i]}_{right_w[i + 1]}")
        if left_w and right_w:
            feats.append(f"SPAN_PAIR:{left_w[-1]}_{right_w[0]}")
        for w in span_w:
            if w.replace(".", "", 1).isdigit():
                feats.append("SPAN_NUM_FLOAT" if "." in w else "SPAN_NUM_INT")
            else:
                feats.append(f"SPAN_IN:{w}")

    return tuple(dict.fromkeys(feats)) or ("empty",)


class GeneralCard:
    """Online skill prototype card (identical semantics to CardV2)."""

    def __init__(self, uid: int, policy: PolicyV2):
        self.uid = int(uid)
        self.ids: list[int] = []
        self.x: Counter[int] = Counter()
        self.y: Counter[str] = Counter()
        self.refreshed_top: list[str] = []
        self.refreshed: int = 0
        self.next_split: int = int(policy.split_min_card)

    def add_case(self, stream: "GeneralIncrementalV2", i: int) -> None:
        self.ids.append(i)
        self.x.update(stream.features[i])
        self.y.update(stream.labels[i])

    def refresh(self, backbone: int = 8) -> None:
        self.refreshed_top = sorted(self.y, key=lambda h: (-self.y[h], h))[:backbone]
        self.refreshed = len(self.ids)


class GeneralIncrementalV2:
    """Domain-agnostic LOO-OSL v2A lossless online skill discovery engine."""

    def __init__(
        self,
        *,
        n0: int = 500,
        k: int = 30,
        policy: PolicyV2 = PolicyV2(),
        tokenizer: Callable[[str], tuple[str, ...]] = tokenize_english,
    ) -> None:
        self.n0 = int(n0)
        self.k = int(k)
        self.p = policy
        self.tokenizer = tokenizer

        self.lex: dict[str, int] = {}
        self.lmap: dict[str, int] = {}
        self.lvocab: list[str] = []
        self.features: list[tuple[int, ...]] = []
        self.labels: list[tuple[str, ...]] = []
        self.label_codes: list[tuple[int, ...]] = []
        self.texts: list[str] = []

        self.df: list[int] = []
        self.cards: list[GeneralCard] = []
        self.pool: list[int] = []
        self.events: list[dict[str, Any]] = []
        self.tau_assign: float | None = None
        self.uid: int = 0
        self.initializations: int = 0
        self.pool_since_check: int = 0
        self.last_counts: Counter[str] = Counter()
        self._vcap: int = 256
        self._card_y: np.ndarray = np.zeros((0, self._vcap), dtype=np.float32)

    def _ensure_vcap(self, v: int) -> None:
        if v <= self._vcap:
            return
        new_cap = self._vcap
        while new_cap < v:
            new_cap *= 2
        if self._card_y.shape[0] > 0:
            exp = np.zeros((self._card_y.shape[0], new_cap), dtype=np.float32)
            exp[:, : self._vcap] = self._card_y
            self._card_y = exp
        else:
            self._card_y = np.zeros((0, new_cap), dtype=np.float32)
        self._vcap = new_cap

    def _idf_vec(self) -> np.ndarray:
        n = max(1, len(self.labels))
        v = len(self.lvocab)
        if v == 0:
            return np.zeros(0, dtype=np.float32)
        df = np.asarray(self.df[:v], dtype=np.float32)
        return (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)

    def _y_unit_matrix(self, indices: Sequence[int]) -> np.ndarray:
        v = len(self.lvocab)
        idf = self._idf_vec()
        mat = np.zeros((len(indices), v), dtype=np.float32)
        for r, idx in enumerate(indices):
            for c in self.label_codes[idx]:
                mat[r, c] = idf[c]
        return unit(mat)

    def _sync_card_y(self) -> None:
        v = len(self.lvocab)
        self._ensure_vcap(max(1, v))
        mat = np.zeros((len(self.cards), self._vcap), dtype=np.float32)
        for ci, card in enumerate(self.cards):
            for lab, cnt in card.y.items():
                mat[ci, self.lmap[lab]] = float(cnt)
        self._card_y = mat

    def _best_card_cos(self, codes: tuple[int, ...]) -> tuple[int, float]:
        if not self.cards or not codes:
            return -1, 0.0
        v = len(self.lvocab)
        idf = self._idf_vec()
        z = np.zeros(v, dtype=np.float32)
        for c in codes:
            z[c] = idf[c]
        zn = float(np.linalg.norm(z))
        if zn <= 1e-8:
            return -1, 0.0
        z /= zn
        w = self._card_y[:, :v] * idf[None, :]
        norms = np.maximum(np.linalg.norm(w, axis=1), 1e-8)
        sims = (w @ z) / norms
        best = int(np.argmax(sims))
        return best, float(sims[best])

    def _bootstrap(self) -> None:
        n = len(self.labels)
        z = self._y_unit_matrix(range(n))
        k = min(self.k, max(1, n))
        labs, _ = kmeans(z, k, seed=self.p.seed)
        self.cards = []
        for ci in range(k):
            members = [i for i, l in enumerate(labs) if int(l) == ci]
            if not members:
                continue
            card = GeneralCard(self.uid, self.p)
            self.uid += 1
            for i in members:
                card.add_case(self, i)
            card.refresh()
            self.cards.append(card)
        self._sync_card_y()
        self.initializations += 1

        # Leave-one-out cosine calibration (exact LOO-OSL equation)
        loo_sims: list[float] = []
        for card in self.cards:
            if len(card.ids) < 2:
                continue
            sub = z[card.ids]
            total = sub.sum(axis=0)
            for row in sub:
                other = total - row
                on = float(np.linalg.norm(other))
                if on > 1e-8:
                    loo_sims.append(float(np.dot(row, other) / on))
        q = float(np.quantile(loo_sims, self.p.tau_quantile)) if loo_sims else self.p.tau_floor
        self.tau_assign = max(self.p.tau_floor, q)
        self.events.append({"n": n, "op": "init", "cards": len(self.cards), "tau_assign": round(self.tau_assign, 4)})

    def _absorb_pool(self) -> None:
        if not self.pool or not self.cards or self.tau_assign is None:
            return
        keep: list[int] = []
        for idx in self.pool:
            ci, sim = self._best_card_cos(self.label_codes[idx])
            if ci >= 0 and sim >= self.tau_assign:
                self.cards[ci].add_case(self, idx)
                for c in self.label_codes[idx]:
                    self._card_y[ci, c] += 1.0
            else:
                keep.append(idx)
        self.pool = keep

    def _maybe_split(self, ci: int) -> bool:
        card = self.cards[ci]
        if len(card.ids) < card.next_split:
            return False
        card.next_split = len(card.ids) + self.p.split_every
        if len(card.ids) < 2 * self.p.split_min_child:
            return False
        z = self._y_unit_matrix(card.ids)
        base_coh = _mean_pair_cos(z)
        labs, _ = kmeans(z, 2, seed=self.p.seed + card.uid)
        g0 = [card.ids[j] for j in range(len(card.ids)) if int(labs[j]) == 0]
        g1 = [card.ids[j] for j in range(len(card.ids)) if int(labs[j]) == 1]
        if min(len(g0), len(g1)) < self.p.split_min_child:
            return False
        z0 = z[labs == 0]
        z1 = z[labs == 1]
        c0 = unit(z0.mean(axis=0, keepdims=True))[0]
        c1 = unit(z1.mean(axis=0, keepdims=True))[0]
        child_cos = float(np.dot(c0, c1))
        if child_cos >= self.p.split_child_y_cos:
            return False
        new_coh = (len(g0) * _mean_pair_cos(z0) + len(g1) * _mean_pair_cos(z1)) / float(len(card.ids))
        if new_coh - base_coh < self.p.split_gain:
            return False

        parent_uid = card.uid
        children: list[GeneralCard] = []
        for grp in (g0, g1):
            ch = GeneralCard(self.uid, self.p)
            self.uid += 1
            for idx in grp:
                ch.add_case(self, idx)
            ch.refresh()
            children.append(ch)
        self.cards[ci : ci + 1] = children
        self._sync_card_y()
        self.events.append({
            "n": len(self.labels),
            "op": "split",
            "parent": parent_uid,
            "children": [c.uid for c in children],
            "gain": round(new_coh - base_coh, 4),
        })
        self._absorb_pool()
        return True

    def _maybe_refine(self, ci: int) -> bool:
        card = self.cards[ci]
        need = max(card.refreshed + self.p.refine_wait, math.ceil(card.refreshed * self.p.refine_growth))
        if len(card.ids) < need:
            return False
        now_top = sorted(card.y, key=lambda h: (-card.y[h], h))[:8]
        drift = 1.0 - _jaccard(card.refreshed_top, now_top)
        if drift > self.p.refine_drift:
            card.refresh()
            self.events.append({"n": len(self.labels), "op": "refine", "uid": card.uid, "drift": round(drift, 4)})
            return True
        return False

    def flush_pool(self) -> int:
        added = 0
        while len(self.pool) >= self.p.pool_min:
            z = self._y_unit_matrix(self.pool)
            sim = z @ z.T
            best_group: list[int] | None = None
            best_score = -1.0
            for j in range(len(self.pool)):
                nbrs = np.flatnonzero(sim[j] >= self.p.pool_cohesion)
                if len(nbrs) < self.p.pool_min:
                    continue
                sub = z[nbrs]
                coh = _mean_pair_cos(sub)
                if coh < self.p.pool_cohesion:
                    continue
                score = float(len(nbrs)) * coh
                if score > best_score:
                    best_score = score
                    best_group = [int(k) for k in nbrs]
            if best_group is None:
                break
            gset = set(best_group)
            members = [self.pool[k] for k in best_group]
            self.pool = [idx for k, idx in enumerate(self.pool) if k not in gset]
            card = GeneralCard(self.uid, self.p)
            self.uid += 1
            for idx in members:
                card.add_case(self, idx)
            card.refresh()
            self.cards.append(card)
            added += 1
            self.events.append({"n": len(self.labels), "op": "add", "uid": card.uid, "size": len(members)})
        if added > 0:
            self._sync_card_y()
            self._absorb_pool()
        return added

    def observe(self, text: str, labels: Sequence[str], split: str) -> None:
        if split != "train":
            raise ValueError(f"GeneralIncrementalV2 accepts train split only, got {split!r}")
        idx = len(self.labels)
        toks = self.tokenizer(text)
        fids = tuple(self.lex.setdefault(t, len(self.lex)) for t in toks)
        labs = tuple(dict.fromkeys(str(x).strip() for x in labels if str(x).strip()))
        lcodes: list[int] = []
        for lab in labs:
            code = self.lmap.get(lab)
            if code is None:
                code = len(self.lvocab)
                self.lmap[lab] = code
                self.lvocab.append(lab)
                self.df.append(0)
            self.df[code] += 1
            lcodes.append(code)
        self._ensure_vcap(len(self.lvocab))

        self.texts.append(text)
        self.features.append(fids)
        self.labels.append(labs)
        self.label_codes.append(tuple(lcodes))

        if not self.cards:
            if len(self.labels) >= self.n0:
                self._bootstrap()
            return

        ci, sim = self._best_card_cos(tuple(lcodes))
        if ci >= 0 and self.tau_assign is not None and sim >= self.tau_assign:
            self.cards[ci].add_case(self, idx)
            for c in lcodes:
                self._card_y[ci, c] += 1.0
            if not self._maybe_split(ci):
                self._maybe_refine(ci)
        else:
            self.pool.append(idx)
            self.pool_since_check += 1
            if self.pool_since_check >= self.p.pool_batch:
                self.pool_since_check = 0
                self.flush_pool()

    def audit(self) -> dict[str, Any]:
        counts = Counter(e["op"] for e in self.events)
        in_cards = sum(len(c.ids) for c in self.cards)
        total = len(self.labels)
        return {
            "n_seen": total,
            "cards": len(self.cards),
            "in_cards": in_cards,
            "in_pool": len(self.pool),
            "conserved": (in_cards + len(self.pool) == total) if self.cards else True,
            "ops": dict(counts),
            "tau_assign": round(float(self.tau_assign or 0.0), 4),
            "compression_ratio": round(total / max(1, len(self.cards)), 2),
        }


@dataclass
class GeneralNode:
    """Prefix-only TF-IDF feature & label matrices for routing & baselines."""

    n: int
    train: sparse.csr_matrix
    q: sparse.csr_matrix
    y: sparse.csr_matrix
    z: sparse.csr_matrix
    vocab: list[str]
    code: dict[str, int]
    words: list[str]


def build_general_node(
    stream: GeneralIncrementalV2,
    query_texts: Sequence[str],
    *,
    min_df: int = 2,
) -> GeneralNode:
    """Build prefix-only TF-IDF node from revealed training stream and query texts."""
    n = len(stream.labels)
    d = len(stream.lex)
    words = [""] * d
    for tok, col in stream.lex.items():
        words[col] = tok

    x_raw = csr(stream.features, d)
    df_x = np.asarray((x_raw > 0).sum(axis=0)).ravel().astype(np.float32)

    q_rows = [
        tuple(stream.lex[t] for t in stream.tokenizer(txt) if t in stream.lex)
        for txt in query_texts
    ]
    q_raw = csr(q_rows, d)

    # Standard min_df filtering on large streams removes hapax legomena for 10x faster CG & kMeans
    if n >= 200 and min_df > 1:
        keep = np.flatnonzero(df_x >= float(min_df))
        if len(keep) >= 64:
            x_raw = x_raw[:, keep].tocsr()
            q_raw = q_raw[:, keep].tocsr()
            df_x = df_x[keep]
            words = [words[int(i)] for i in keep]

    idf_x = (np.log((1.0 + n) / (1.0 + df_x)) + 1.0).astype(np.float32)
    x_tr = unit(x_raw.multiply(idf_x))
    q_mat = unit(q_raw.multiply(idf_x))

    v = len(stream.lvocab)
    y_mat = csr(stream.label_codes, v)
    df_y = np.asarray(stream.df[:v], dtype=np.float32)
    idf_y = (np.log((1.0 + n) / (1.0 + df_y)) + 1.0).astype(np.float32)
    z_mat = unit(y_mat.multiply(idf_y))

    return GeneralNode(
        n=n,
        train=x_tr,
        q=q_mat,
        y=y_mat,
        z=z_mat,
        vocab=list(stream.lvocab),
        code=dict(stream.lmap),
        words=words,
    )


@dataclass
class GeneralV4Router:
    """Case-free compiled RSME router (exact CDM-SP + OSP + NNLS)."""

    proj_p: np.ndarray        # (D, r) float32
    card_m: np.ndarray        # (C, r) float64
    card_probs: np.ndarray    # (C, V_Y) float32
    uids: list[int]
    sizes: np.ndarray
    vocab: list[str]
    words: list[str]
    subspace_rank: int
    n_train: int
    cfg: V4Config

    def route(
        self,
        q_sparse: sparse.csr_matrix,
        *,
        top_k_labels: int = 5,
        measure_timing: bool = False,
    ) -> dict[str, Any]:
        n_q = q_sparse.shape[0]
        c = len(self.uids)
        if c == 0 or n_q == 0:
            return {
                "indices": np.zeros((n_q, 2), dtype=np.int32),
                "weights": np.zeros((n_q, 2), dtype=np.float32),
                "norm_weights": np.zeros((n_q, 2), dtype=np.float32),
                "modes": [],
                "pred_labels": [],
                "pred_probs": np.zeros((n_q, len(self.vocab)), dtype=np.float32),
                "scores": np.zeros((n_q, c), dtype=np.float64),
                "timing": {"samples": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
            }

        def _select(q_sub: sparse.csr_matrix):
            z_hat = np.asarray(q_sub @ self.proj_p, dtype=np.float64)
            scores = z_hat @ self.card_m.T
            m_q = z_hat.shape[0]
            ids = np.zeros((m_q, 2), dtype=np.int32)
            wts = np.zeros((m_q, 2), dtype=np.float32)
            nw = np.zeros((m_q, 2), dtype=np.float32)
            modes: list[str] = []

            if c == 1:
                ids[:, 0] = 0
                ids[:, 1] = 0
                wts[:, 0] = np.maximum(scores[:, 0], 1e-4)
                nw[:, 0] = 1.0
                return ids, wts, nw, ["dominant_primary"] * m_q, scores

            if not self.cfg.use_osp:
                top2 = rank(scores, 2)
                vals = np.maximum(np.take_along_axis(scores, top2, axis=1), 1e-4)
                sums = np.maximum(vals.sum(axis=1, keepdims=True), 1e-8)
                normed = vals / sums
                modes = [
                    "dominant_primary" if float(normed[i, 0]) >= self.cfg.dominant_ratio else "complementary_dual"
                    for i in range(m_q)
                ]
                return top2.astype(np.int32), vals.astype(np.float32), normed.astype(np.float32), modes, scores

            alpha = float(self.cfg.osp_alpha)
            for i in range(m_q):
                z_i = z_hat[i]
                c1 = int(np.argmax(scores[i]))
                s1 = max(0.0, float(scores[i, c1]))
                r_i = z_i - alpha * s1 * self.card_m[c1]
                sec = self.card_m @ r_i
                sec[c1] = -1e18
                c2 = int(np.argmax(sec))

                g12 = float(np.dot(self.card_m[c1], self.card_m[c2]))
                b1 = float(scores[i, c1])
                b2 = float(scores[i, c2])
                u1, u2 = _exact_two_card_nnls(b1, b2, g12)
                tot = max(1e-8, u1 + u2)
                p1, p2 = u1 / tot, u2 / tot
                ids[i] = [c1, c2]
                wts[i] = [u1, u2]
                nw[i] = [p1, p2]
                modes.append("dominant_primary" if p1 >= self.cfg.dominant_ratio else "complementary_dual")
            return ids, wts, nw, modes, scores

        ids, wts, nw, modes, scores = _select(q_sparse)
        agg = np.zeros((n_q, self.card_probs.shape[1]), dtype=np.float32)
        for i in range(n_q):
            w1, w2 = float(nw[i, 0]), float(nw[i, 1])
            agg[i] = w1 * self.card_probs[ids[i, 0]] + w2 * self.card_probs[ids[i, 1]]

        k_eff = min(int(top_k_labels), max(1, len(self.vocab)))
        top_cols = rank(agg, k_eff)
        pred_labels = [[self.vocab[int(col)] for col in row if agg[i, int(col)] > 0.0] for i, row in enumerate(top_cols)]

        timing = {"samples": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        if measure_timing and n_q > 1:
            samples = []
            for i in range(min(65, n_q)):
                t0 = perf_counter_ns()
                _select(q_sparse[i])
                dt_ms = (perf_counter_ns() - t0) / 1e6
                if i > 0:
                    samples.append(dt_ms)
            if samples:
                timing = {
                    "samples": len(samples),
                    "mean_ms": round(float(np.mean(samples)), 4),
                    "p50_ms": round(float(np.median(samples)), 4),
                    "p95_ms": round(float(np.percentile(samples, 95)), 4),
                }

        return {
            "indices": ids,
            "weights": wts,
            "norm_weights": nw,
            "modes": modes,
            "pred_labels": pred_labels,
            "pred_probs": agg,
            "scores": scores,
            "timing": timing,
        }

    def card_discriminative_cues(self, card_idx: int, *, top_n: int = 10) -> dict[str, list[dict[str, Any]]]:
        w_c = (self.proj_p @ self.card_m[card_idx].astype(np.float32)).astype(np.float64)
        pos_idx = np.argsort(-w_c, kind="stable")[:top_n]
        neg_idx = np.argsort(w_c, kind="stable")[:top_n]

        def _fmt(indices, positive: bool) -> list[dict[str, Any]]:
            out = []
            for idx in indices:
                val = float(w_c[int(idx)])
                if (positive and val <= 0.0) or ((not positive) and val >= 0.0):
                    continue
                tok = self.words[int(idx)] if int(idx) < len(self.words) else ""
                if len(tok) < 2:
                    continue
                out.append({"cue": tok, "weight": round(val, 5)})
            return out

        return {"inclusion_cues": _fmt(pos_idx, True), "exclusion_cues": _fmt(neg_idx, False)}


def compile_general_v4_router(
    node: GeneralNode,
    cards: Sequence[GeneralCard],
    cfg: V4Config = V4Config(),
) -> GeneralV4Router:
    """Compile prefix state + active skill cards into case-free GeneralV4Router."""
    c = len(cards)
    v_y = len(node.vocab)
    z_raw = node.z.toarray().astype(np.float32)
    z_mean = z_raw.mean(axis=0, keepdims=True)
    z_cent = z_raw - z_mean

    cy_raw = np.zeros((c, v_y), dtype=np.float32)
    sizes = np.zeros(c, dtype=np.float32)
    m_rows = []
    for idx, card in enumerate(cards):
        sizes[idx] = max(1, len(card.ids))
        m_rows.append(z_cent[card.ids].mean(axis=0))
        for lab, cnt in card.y.items():
            col = node.code.get(lab)
            if col is not None:
                cy_raw[idx, col] = float(cnt)
    m_cent_full = unit(np.vstack(m_rows).astype(np.float64)) if c else np.zeros((0, v_y), dtype=np.float64)
    probs = cy_raw / np.maximum(sizes[:, None], 1.0)

    use_svd = (
        c > 0
        and node.n > cfg.dual_threshold
        and cfg.svd_rank > 0
        and cfg.svd_rank < min(c, v_y)
    )
    if use_svd:
        _, _, vt = np.linalg.svd(m_cent_full, full_matrices=False)
        r = int(min(cfg.svd_rank, vt.shape[0]))
        vr = vt[:r]
        z_target = (z_cent @ vr.T.astype(np.float32)).astype(np.float32)
        m_sub = unit(m_cent_full @ vr.T)
    else:
        r = int(v_y)
        z_target = z_cent
        m_sub = m_cent_full

    proj_p = _solve_centered_projection(
        node.train,
        z_target,
        lam=cfg.lam,
        dual_threshold=cfg.dual_threshold,
        cg_max_iter=cfg.cg_max_iter,
        cg_tol=cfg.cg_tol,
    )
    return GeneralV4Router(
        proj_p=proj_p,
        card_m=m_sub.astype(np.float64, copy=False),
        card_probs=probs.astype(np.float32, copy=False),
        uids=[int(card.uid) for card in cards],
        sizes=sizes,
        vocab=list(node.vocab),
        words=list(node.words),
        subspace_rank=r,
        n_train=int(node.n),
        cfg=cfg,
    )


def route_v2_eb_damr(
    node: GeneralNode,
    cards: Sequence[GeneralCard],
    *,
    top_k_labels: int = 5,
    subprotos: int = 4,
) -> dict[str, Any]:
    """Apples-to-apples ArchSkill v2 (EB-DAMR-4) router on identical cards."""
    c = len(cards)
    n_q = node.q.shape[0]
    v_y = len(node.vocab)
    if c == 0 or n_q == 0:
        return {"indices": np.zeros((n_q, 2), dtype=np.int32), "norm_weights": np.zeros((n_q, 2), dtype=np.float32), "pred_labels": []}

    # Sparse sub-prototype matching in text space + card probability ballot (memory-light)
    proto_rows = []
    proto_card = []
    card_probs = np.zeros((c, v_y), dtype=np.float32)
    for ci, card in enumerate(cards):
        sz = max(1, len(card.ids))
        for lab, cnt in card.y.items():
            col = node.code.get(lab)
            if col is not None:
                card_probs[ci, col] = float(cnt) / float(sz)
        sub_x = node.train[card.ids]
        k_sub = min(subprotos, max(1, len(card.ids) // 4))
        if k_sub <= 1:
            cent = sparse.csr_matrix(sub_x.mean(axis=0), dtype=np.float32)
            proto_rows.append(cent)
            proto_card.append(ci)
        else:
            # Restrict kMeans to active columns of this card for O(nnz) speed and minimal RAM
            _, active_cols = sub_x.nonzero()
            uniq_cols = np.unique(active_cols)
            if len(uniq_cols) == 0:
                proto_rows.append(sparse.csr_matrix((1, node.train.shape[1]), dtype=np.float32))
                proto_card.append(ci)
                continue
            sub_small = sub_x[:, uniq_cols].toarray().astype(np.float32, copy=False)
            labs, cents_small = kmeans(sub_small, k_sub, seed=SEED + card.uid, rounds=8)
            for j in range(k_sub):
                row_nz = np.flatnonzero(cents_small[j])
                cols_g = uniq_cols[row_nz].astype(np.int32)
                vals_g = cents_small[j, row_nz].astype(np.float32)
                proto_rows.append(
                    sparse.csr_matrix(
                        (vals_g, (np.zeros(len(cols_g), dtype=np.int32), cols_g)),
                        shape=(1, node.train.shape[1]),
                    )
                )
                proto_card.append(ci)

    proto_mat = unit(sparse.vstack(proto_rows, format="csr"))
    q_proto = (node.q @ proto_mat.T)
    if sparse.issparse(q_proto):
        q_proto = q_proto.toarray()
    q_proto = np.asarray(q_proto, dtype=np.float64)

    card_scores = np.full((n_q, c), -1e9, dtype=np.float64)
    for pi, ci in enumerate(proto_card):
        card_scores[:, ci] = np.maximum(card_scores[:, ci], q_proto[:, pi])

    top2 = rank(card_scores, min(2, c))
    if top2.shape[1] == 1:
        top2 = np.hstack([top2, top2])
    vals = np.maximum(np.take_along_axis(card_scores, top2, axis=1), 1e-4)
    nw = vals / np.maximum(vals.sum(axis=1, keepdims=True), 1e-8)

    agg = np.zeros((n_q, v_y), dtype=np.float32)
    for i in range(n_q):
        agg[i] = float(nw[i, 0]) * card_probs[top2[i, 0]] + float(nw[i, 1]) * card_probs[top2[i, 1]]
    k_eff = min(int(top_k_labels), max(1, v_y))
    top_cols = rank(agg, k_eff)
    pred_labels = [[node.vocab[int(col)] for col in row if agg[i, int(col)] > 0.0] for i, row in enumerate(top_cols)]
    return {
        "indices": top2.astype(np.int32),
        "norm_weights": nw.astype(np.float32),
        "pred_labels": pred_labels,
        "pred_probs": agg,
        "scores": card_scores,
    }


def route_knn_vote(
    node: GeneralNode,
    *,
    k: int = 5,
    top_k_labels: int = 5,
) -> dict[str, Any]:
    """Full-memory raw-case kNN baseline (stores ALL N raw training cases)."""
    sim = (node.q @ node.train.T)
    if sparse.issparse(sim):
        sim = sim.toarray()
    sim = np.asarray(sim, dtype=np.float32)
    k_eff = min(int(k), max(1, node.n))
    top_idx = rank(sim, k_eff)
    top_w = np.maximum(np.take_along_axis(sim, top_idx, axis=1), 1e-4)

    n_q = node.q.shape[0]
    v_y = len(node.vocab)
    y_dense = node.y.toarray().astype(np.float32)
    agg = np.zeros((n_q, v_y), dtype=np.float32)
    for i in range(n_q):
        agg[i] = (top_w[i, :, None] * y_dense[top_idx[i]]).sum(axis=0)
    top_cols = rank(agg, min(int(top_k_labels), max(1, v_y)))
    pred_labels = [[node.vocab[int(col)] for col in row if agg[i, int(col)] > 0.0] for i, row in enumerate(top_cols)]
    return {"neighbor_indices": top_idx.astype(np.int32), "pred_labels": pred_labels, "pred_probs": agg}


# ---------------------------------------------------------------------------
# General Metrics (Multi-Label + Single-Label High-Cardinality)
# ---------------------------------------------------------------------------

def score_multilabel(
    preds: Sequence[Sequence[str]],
    golds: Sequence[Sequence[str]],
    *,
    core_labels: set[str] | frozenset[str] = frozenset(),
    eval_k: int = 5,
) -> dict[str, Any]:
    """Compute Sample-F1, Micro-F1, Tail/Non-Core-F1, and P@k (0-100 scale)."""
    n = len(golds)
    if n == 0:
        return {"n": 0, "sample_f1": 0.0, "micro_f1": 0.0, "tail_f1": 0.0, "p@k": 0.0, "per_case": []}
    per_case: list[dict[str, float]] = []
    tp_tot = fp_tot = fn_tot = 0
    for p_raw, g_raw in zip(preds, golds):
        p_list = list(dict.fromkeys(p_raw))
        p_set = set(p_list)
        g_set = set(g_raw)
        tp = len(p_set & g_set)
        fp = len(p_set - g_set)
        fn = len(g_set - p_set)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        sf1 = (2.0 * tp / (len(p_set) + len(g_set))) if (p_set or g_set) else 1.0

        p_nc = p_set - core_labels
        g_nc = g_set - core_labels
        if not g_nc:
            tf1 = 1.0 if not p_nc else 0.0
        else:
            tp_nc = len(p_nc & g_nc)
            tf1 = (2.0 * tp_nc / (len(p_nc) + len(g_nc))) if (p_nc or g_nc) else 0.0

        top_p = p_list[:eval_k]
        pk = len(set(top_p) & g_set) / float(max(1, min(eval_k, len(g_set) if eval_k > 3 else eval_k)))
        p_at_k = len(set(top_p) & g_set) / float(eval_k)
        per_case.append({
            "sample_f1": 100.0 * sf1,
            "tail_f1": 100.0 * tf1,
            "p@k": 100.0 * p_at_k,
            "p@min": 100.0 * pk,
        })
    micro_f1 = 100.0 * (2.0 * tp_tot / max(1, 2 * tp_tot + fp_tot + fn_tot))
    return {
        "n": n,
        "sample_f1": round(float(np.mean([r["sample_f1"] for r in per_case])), 4),
        "micro_f1": round(float(micro_f1), 4),
        "tail_f1": round(float(np.mean([r["tail_f1"] for r in per_case])), 4),
        "p@k": round(float(np.mean([r["p@k"] for r in per_case])), 4),
        "per_case": per_case,
    }


def score_singlelabel(
    preds: Sequence[Sequence[str]],
    golds: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute Pass@1 Exact Accuracy (ACE metric), Macro-F1, and Top-2 Recall (0-100 scale)."""
    n = len(golds)
    if n == 0:
        return {"n": 0, "acc@1": 0.0, "macro_f1": 0.0, "recall@2": 0.0, "per_case": []}
    per_case: list[dict[str, float]] = []
    tp_by: Counter[str] = Counter()
    fp_by: Counter[str] = Counter()
    fn_by: Counter[str] = Counter()
    all_gold: set[str] = set()
    for p_raw, g_raw in zip(preds, golds):
        g = g_raw[0] if g_raw else ""
        all_gold.add(g)
        p_list = list(dict.fromkeys(p_raw))
        p1 = p_list[0] if p_list else ""
        hit1 = 1.0 if (p1 == g and g != "") else 0.0
        hit2 = 1.0 if (g in p_list[:2] and g != "") else 0.0
        if p1 == g and g:
            tp_by[g] += 1
        else:
            if p1:
                fp_by[p1] += 1
            if g:
                fn_by[g] += 1
        per_case.append({"acc@1": 100.0 * hit1, "recall@2": 100.0 * hit2})
    f1s = []
    for lab in sorted(all_gold):
        tp, fp, fn = tp_by[lab], fp_by[lab], fn_by[lab]
        f1s.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
    return {
        "n": n,
        "acc@1": round(float(np.mean([r["acc@1"] for r in per_case])), 4),
        "macro_f1": round(100.0 * float(np.mean(f1s)) if f1s else 0.0, 4),
        "recall@2": round(float(np.mean([r["recall@2"] for r in per_case])), 4),
        "per_case": per_case,
    }


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired bootstrap mean delta (a - b), 95% CI, and two-sided sign-flip p-value."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Exact two-sided Monte Carlo paired sign-flip p-value
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm = np.abs((signs * diff[None, :]).mean(axis=1))
    pval = (float(np.sum(perm >= abs(obs) - 1e-12)) + 1.0) / float(n_boot + 1)
    return {
        "delta": round(obs, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_value": round(pval, 6),
    }


# ---------------------------------------------------------------------------
# Domain-Agnostic Contrastive Markdown Skill Card Induction & Grounded Reader
# ---------------------------------------------------------------------------

def build_general_card_induction_prompt(
    *,
    card: GeneralCard,
    card_idx: int,
    stream: GeneralIncrementalV2,
    router: GeneralV4Router,
    domain_name: str,
    task_type: str,
    max_examples: int = 3,
) -> str:
    """Build hard-negative contrastive skill-card induction prompt (zero val/test leakage)."""
    n_c = max(1, len(card.ids))
    ordered = sorted(card.y.items(), key=lambda kv: (-kv[1], kv[0]))
    core = [{"label": k, "p": round(v / n_c, 3)} for k, v in ordered if v / n_c >= 0.40][:8]
    adjuncts = [{"label": k, "p": round(v / n_c, 3)} for k, v in ordered if 0.12 <= v / n_c < 0.40][:10]
    if not core and ordered:
        core = [{"label": k, "p": round(v / n_c, 3)} for k, v in ordered[:5]]

    # Find top-2 hardest rival cards by excess-manifold cosine similarity
    rivals: list[dict[str, Any]] = []
    if len(router.uids) > 1:
        sims = router.card_m @ router.card_m[card_idx]
        sims[card_idx] = -1e9
        for r_idx in np.argsort(-sims, kind="stable")[:2]:
            r_card = stream.cards[int(r_idx)]
            r_top = [k for k, _ in sorted(r_card.y.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]
            rivals.append({
                "rival_id": f"S{r_card.uid:04d}",
                "rival_top_labels": r_top,
                "similarity": round(float(sims[int(r_idx)]), 3),
            })

    cues = router.card_discriminative_cues(card_idx, top_n=10)
    # Sample representative de-identified training snippets from this card only
    step = max(1, len(card.ids) // max_examples)
    ex_ids = card.ids[::step][:max_examples]
    snippets = [
        {"snippet": stream.texts[i][:420].replace("\n", " "), "labels": list(stream.labels[i][:8])}
        for i in ex_ids
    ]

    payload = {
        "skill_id": f"S{card.uid:04d}",
        "domain": domain_name,
        "task_type": task_type,
        "cluster_size": n_c,
        "core_labels": core,
        "frequent_adjuncts": adjuncts,
        "discriminative_inclusion_cues": [c["cue"] for c in cues["inclusion_cues"][:8]],
        "discriminative_exclusion_cues": [c["cue"] for c in cues["exclusion_cues"][:6]],
        "confusable_rivals": rivals,
        "training_examples": snippets,
    }
    schema = {
        "title": "Concise human-readable skill title (<=10 words)",
        "routing_summary": "Observable textual cues that trigger this skill (NO label names)",
        "indications": ["2-4 concrete observable patterns or criteria"],
        "differential_boundaries": ["2-3 rules distinguishing this skill from confusable rivals"],
        "decision_rationale": "1-2 sentences explaining the underlying domain principle",
        "conditional_rules": [{"trigger": "observable textual cue", "action": "ADD or AVOID", "labels": ["exact label"], "reason": "brief reason"}],
        "common_pitfalls": [{"label": "confusable wrong label", "reason": "when NOT to apply it"}],
    }
    return (
        f"You are inducing a concise, human-interpretable {domain_name} Skill Card from aggregated "
        "training cluster statistics and representative training examples.\n"
        "Strict rules:\n"
        "1. `routing_summary` must describe observable text patterns/context ONLY (never copy exact label names).\n"
        "2. `differential_boundaries` must clearly contrast when to pick this skill vs the confusable rivals.\n"
        "3. Every label mentioned in `conditional_rules` must come directly from `core_labels` or `frequent_adjuncts`.\n"
        "4. Output ONLY a single valid JSON object matching the schema (no markdown fences).\n"
        f"Schema: {json.dumps(schema, ensure_ascii=False, separators=(',', ':'))}\n"
        f"Evidence: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_deterministic_fallback_card(
    card: GeneralCard,
    card_idx: int,
    router: GeneralV4Router,
) -> dict[str, Any]:
    """Zero-LLM grounded fallback if a card induction call returns malformed JSON."""
    n_c = max(1, len(card.ids))
    ordered = sorted(card.y.items(), key=lambda kv: (-kv[1], kv[0]))
    cues = router.card_discriminative_cues(card_idx, top_n=8)
    inc = [c["cue"] for c in cues["inclusion_cues"][:6]]
    exc = [c["cue"] for c in cues["exclusion_cues"][:4]]
    top_name = ordered[0][0] if ordered else f"Skill S{card.uid:04d}"
    return {
        "skill_id": f"S{card.uid:04d}",
        "uid": int(card.uid),
        "n": n_c,
        "title": f"{top_name} Archetype",
        "routing_summary": f"Triggered by cues: {', '.join(inc[:5])}." if inc else "Domain cluster archetype.",
        "indications": [f"Frequent cue: {c}" for c in inc[:3]],
        "differential_boundaries": [f"Avoid when exclusion cues dominate: {', '.join(exc[:3])}"] if exc else [],
        "decision_rationale": "Empirically co-occurring domain labels grounded in training cluster statistics.",
        "label_stats": [{"label": k, "p": round(v / n_c, 4)} for k, v in ordered[:18]],
        "conditional_rules": [],
        "common_pitfalls": [],
    }


def render_general_card_markdown(
    card_doc: Mapping[str, Any],
    *,
    role_label: str = "",
    weight_pct: float | None = None,
    tiered: bool = True,
) -> str:
    """Render one human-readable English Markdown Skill Card."""
    sid = str(card_doc.get("skill_id", "S0000"))
    title = str(card_doc.get("title", sid))
    suffix = f" ({role_label}, weight {weight_pct:.0%})" if (role_label and weight_pct is not None) else (f" ({role_label})" if role_label else "")
    lines = [f"### [{sid}] {title}{suffix}"]

    if card_doc.get("routing_summary"):
        lines.append(f"- **Trigger Cues**: {card_doc['routing_summary']}")
    if card_doc.get("indications"):
        lines.append("- **Indications**: " + "; ".join(str(x) for x in card_doc["indications"][:4]))
    if card_doc.get("differential_boundaries"):
        lines.append("- **Differential Boundaries**: " + "; ".join(str(x) for x in card_doc["differential_boundaries"][:3]))
    if card_doc.get("decision_rationale"):
        lines.append(f"- **Domain Principle**: {card_doc['decision_rationale']}")

    stats = sorted(card_doc.get("label_stats", []), key=lambda x: (-float(x["p"]), str(x["label"])))
    if tiered:
        t1 = [f"`{x['label']}` ({x['p']:.0%})" for x in stats if float(x["p"]) >= 0.70]
        t2 = [f"`{x['label']}` ({x['p']:.0%})" for x in stats if 0.35 <= float(x["p"]) < 0.70]
        t3 = [f"`{x['label']}` ({x['p']:.0%})" for x in stats if 0.12 <= float(x["p"]) < 0.35][:8]
        if t1:
            lines.append("- **High-Confidence Core (>=70%, prioritize top slots)**: " + ", ".join(t1))
        if t2:
            lines.append("- **Frequent Adjuncts (35%-69%, select by text & card weights)**: " + ", ".join(t2))
        if t3:
            lines.append("- **Conditional Tail Labels (12%-34%, add only if cue matches)**: " + ", ".join(t3))
    else:
        flat = [f"`{x['label']}` ({x['p']:.0%})" for x in stats[:14]]
        if flat:
            lines.append("- **Associated Labels**: " + ", ".join(flat))

    for rule in card_doc.get("conditional_rules", [])[:4]:
        if isinstance(rule, Mapping) and rule.get("trigger") and rule.get("labels"):
            labs = ", ".join(str(x) for x in rule["labels"])
            lines.append(f"- **Rule**: When {rule['trigger']} -> {rule.get('action', 'ADD')} [{labs}] ({rule.get('reason', '')})")

    pitfalls = [
        f"`{p['label']}` ({p['reason']})"
        for p in card_doc.get("common_pitfalls", [])[:3]
        if isinstance(p, Mapping) and p.get("label") and p.get("reason")
    ]
    if pitfalls:
        lines.append("- **Common Pitfalls to Avoid**: " + "; ".join(pitfalls))

    return "\n".join(lines)


def build_general_v4_reader_prompt(
    *,
    query_text: str,
    selected_cards: Sequence[Mapping[str, Any]],
    norm_weights: Sequence[float],
    mode: str,
    domain_name: str,
    task_type: str,
    target_k: int,
    valid_vocab: Sequence[str] = (),
    tiered: bool = True,
) -> str:
    """Build single-call grounded frozen-LLM synthesis prompt for ArchSkill v4/v2."""
    w0 = float(norm_weights[0]) if len(norm_weights) >= 1 else 1.0
    w1 = float(norm_weights[1]) if len(norm_weights) >= 2 else 0.0
    if tiered:
        if mode == "dominant_primary":
            guidance = (
                f"DOMINANT PRIMARY MODE (Primary {w0:.0%}, Secondary {w1:.0%}): "
                "Check whether the Primary Skill Card's Trigger Cues and Differential Boundaries truly match the query. "
                "If matched, anchor your decision on the Primary Card (using the Secondary Card only for distinct cues); "
                "if BOTH cards clearly violate Differential Boundaries or match Common Pitfalls, fall back to the Valid Label Catalog."
            )
        else:
            guidance = (
                f"COMPLEMENTARY DUAL MODE (Primary {w0:.0%}, Secondary {w1:.0%}): "
                "Carefully compare the Differential Boundaries and Indications of both Skill Cards against the query; "
                "synthesize or adjudicate according to their relative weights, and only fall back to the Valid Label Catalog "
                "if neither card truly fits the query."
            )
    else:
        guidance = "Review both retrieved skill cards and select the labels best supported by the input text (or from the Valid Label Catalog if neither card fits)."

    roles = ("Primary Skill Card", "Complementary Secondary Skill Card")
    wts = (w0, w1)
    md = "\n\n".join(
        render_general_card_markdown(
            c,
            role_label=roles[i] if i < len(roles) else f"Skill Card {i+1}",
            weight_pct=wts[i] if (tiered and i < len(wts)) else None,
            tiered=tiered,
        )
        for i, c in enumerate(selected_cards)
    )

    if task_type == "single_label":
        task_inst = (
            f"You are an expert {domain_name} analyst. Determine the single most accurate exact canonical label "
            "for the marked target span `[...]` in the query below.\n"
            "Instructions:\n"
            "1. First audit the target span `[...]` and surrounding context against the Indications, Differential Boundaries, and Common Pitfalls of the two Retrieved Skill Cards.\n"
            "2. If one of the Retrieved Skill Cards clearly matches, output its exact canonical label FIRST (strong prior evidence from historical cases); "
            "if BOTH cards clearly fail their Differential Boundaries (e.g., wrong financial concept or pitfall), choose the exact best label from the Valid Label Catalog instead.\n"
            "3. Output `labels` as a ranked array of 1 to 2 exact canonical labels (most confident FIRST; index 0 is your final answer).\n"
            'Output ONLY a single valid JSON object: {"labels": ["ExactTop1Label", "OptionalRunnerUp"], "reasoning": "1-sentence justification"}.'
        )
    else:
        min_k = 1 if target_k <= 2 else 3
        task_inst = (
            f"You are an expert {domain_name} analyst. Assign the exact set of applicable canonical labels "
            f"(ranked from highest to lowest confidence, typically {min_k} to {target_k + 2} labels; place highest-confidence core labels first).\n"
            "Instructions:\n"
            "1. Verify each card's Trigger Cues, Differential Boundaries, and Pitfalls against the input text.\n"
            "2. Anchor confirmed High-Confidence Core labels (>=70%) into the top slots, then add supported Adjunct/Conditional labels matching the text; "
            "you may also add any clearly applicable label from the Valid Label Catalog missed by both cards.\n"
            "3. Use exact canonical label names from the Valid Label Catalog (no duplicates).\n"
            'Output ONLY a single valid JSON object: {"labels": ["label_1", "label_2", ...], "reasoning": "1-sentence justification"}.'
        )

    parts = [task_inst]
    if valid_vocab:
        parts.append(f"=== Valid Label Catalog ({len(valid_vocab)} labels) ===\n" + ", ".join(valid_vocab))
    parts.append(f"Composition Guidance: {guidance}")
    parts.append(f"=== Retrieved Skill Cards ===\n{md}")
    parts.append(f"=== Input Query ===\n{query_text[:2800]}")
    return "\n\n".join(parts)


def canonicalize_predicted_labels(
    raw_labels: Any,
    valid_vocab: Sequence[str],
    *,
    max_labels: int = 12,
) -> list[str]:
    """Deterministically normalize predicted label strings against the official benchmark vocabulary."""
    if isinstance(raw_labels, str):
        raw_labels = [raw_labels]
    if not isinstance(raw_labels, list):
        return []
    exact_map = {v.lower().strip(): v for v in valid_vocab}
    alnum_map = {re.sub(r"[^a-z0-9]+", "", v.lower()): v for v in valid_vocab}
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_labels:
        s = str(item or "").strip().strip("`\"'")
        if not s:
            continue
        low = s.lower()
        cand = exact_map.get(low)
        if cand is None:
            cand = alnum_map.get(re.sub(r"[^a-z0-9]+", "", low))
        if cand is None:
            # Strip B-/I- prefix if LLM echoed IOB tag on FiNER
            if low.startswith("b-") or low.startswith("i-"):
                cand = exact_map.get(low[2:]) or alnum_map.get(re.sub(r"[^a-z0-9]+", "", low[2:]))
        if cand is not None and cand not in seen:
            seen.add(cand)
            out.append(cand)
        if len(out) >= max_labels:
            break
    return out
