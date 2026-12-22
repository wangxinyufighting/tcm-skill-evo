"""Offline prototype-card and residual-rule experiment primitives.

This module deliberately has no LLM, API, Judge, network, or GPU integration.
The command-line experiment runner is the only place that reads the approved
case cache and the explicitly named P1 prediction files.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from ..baselines import estimate_tokens
from .diffskill import TriggerSynonymTable


DOCTORS = ("108635", "124126", "182")
N_GRID = (100, 250, 500)
C_GRID = (10, 20, 30)
ROUTES = ("router_centroid", "router_medoid", "router_linear")
TOP_K = (1, 2, 3)
FUSIONS = ("card_only", "card_plus_d0")
BUDGETS = (3000, 5000, 8000)
SEED = 42

# Keep the original fixed card summaries and medoid descriptions unchanged.
# L2 induction and application use the separate strict_clauses matcher below.
SAFE_CUES: tuple[tuple[str, ...], ...] = (
    ("咳嗽", "咳"), ("咳痰", "痰多"), ("胸闷", "胸中满闷"), ("气短", "短气"),
    ("鼻塞", "鼻窍不通"), ("流涕", "鼻流清涕"), ("咽痛", "咽喉疼痛"),
    ("口干", "口燥"), ("口苦",), ("纳差", "食欲不振"), ("乏力", "倦怠"),
    ("便溏", "大便溏薄"), ("便秘", "大便干结"), ("失眠", "不寐"),
    ("头晕", "眩晕"), ("腹胀", "脘腹胀满"), ("腹痛", "腹部疼痛"),
    ("腰酸", "腰膝酸软"), ("盗汗", "夜间汗出"), ("恶寒", "畏寒"),
    ("发热", "身热"), ("小便黄", "尿黄"), ("肢冷", "四肢不温"),
)
_CUE_CANON = {surface: group[0] for group in SAFE_CUES for surface in group}
_SEG_SPLIT = re.compile(r"""[，。！？；,.!?;：:、（）()\[\]{}“”"'…\r\n]+""")
_SPACE = re.compile(r"\s+")


def _static_surfaces() -> dict[str, str]:
    """Only the v4 built-in groups and deterministic word-order variants, no files."""
    table = TriggerSynonymTable()
    aliases = {}
    for group in table.groups:
        canonical = next(item for item in group if len(item) >= 2)
        for item in group:
            for variant in sorted(table.variants(item)):
                if 2 <= len(variant) <= 12:
                    aliases.setdefault(variant, canonical)
    return aliases


_STATIC = _static_surfaces()
# Only a finite, predefined complete term can occur within a longer clause.
# Prefer a longer alias over a nested prefix. One-character fragments are ineligible.
_STATIC_PATTERN = re.compile("|".join(map(re.escape, sorted(_STATIC, key=lambda x: (-len(x), x)))))


def strict_clauses(text: str) -> list[str]:
    """Match a whole short segment by equality, plus complete v4 dictionary terms."""
    out: dict[str, None] = {}
    for part in _SEG_SPLIT.split(text):
        part = _SPACE.sub("", part)
        if 2 <= len(part) <= 12:
            out[_STATIC.get(part, part)] = None
        for match in _STATIC_PATTERN.finditer(part):
            out[_STATIC[match.group()]] = None
    return list(out)


def trigger_type(cue: str) -> str:
    return "static" if cue in _STATIC else "clause"


def cue_reference(cue: str) -> str:
    """Never write an unvetted case fragment into an artifact or the report."""
    if trigger_type(cue) == "static":
        return cue
    return "短句#" + hashlib.sha256(cue.encode("utf-8")).hexdigest()[:16]



def cue_hits(text: str) -> tuple[str, ...]:
    """Match only complete static terms/aliases in source text."""
    compact = re.sub(r"\s+", "", str(text or ""))
    return tuple(dict.fromkeys(canonical for surface, canonical in _CUE_CANON.items() if surface in compact))


def text_folds(text_keys: Sequence[str], n_folds: int = 5, seed: int = SEED) -> list[list[int]]:
    """Deterministic grouped folds. A text_key is assigned to exactly one fold."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    by_key: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(text_keys):
        by_key[str(key)].append(i)
    keys = sorted(by_key)
    if len(keys) < n_folds:
        raise ValueError("not enough text_key groups for requested folds")
    order = np.random.default_rng(seed).permutation(len(keys))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for pos, key_ix in enumerate(order):
        folds[pos % n_folds].extend(by_key[keys[int(key_ix)]])
    return [sorted(fold) for fold in folds]


def merge_small_clusters(labels: Sequence[int], centers: np.ndarray, min_size: int = 3) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Merge every cluster smaller than min_size into its nearest valid center."""
    lab = np.asarray(labels, dtype=np.int32).copy()
    centers = np.asarray(centers, dtype=np.float64).copy()
    if lab.ndim != 1 or len(lab) == 0 or centers.ndim != 2:
        raise ValueError("labels must be a non-empty vector")
    original = len(set(lab.tolist()))
    counts = {int(cid): int(np.count_nonzero(lab == cid)) for cid in np.unique(lab)}
    while True:
        ids, counts = np.unique(lab, return_counts=True)
        small = [(int(n), int(cid)) for cid, n in zip(ids, counts) if n < min_size]
        if not small or len(ids) <= 1:
            break
        _, source = min(small)
        members = np.flatnonzero(lab == source)
        current_ids = [int(x) for x in ids if int(x) != source]
        source_center = centers[source]
        source_norm = float(np.linalg.norm(source_center))
        best: tuple[float, int] | None = None
        for target in current_ids:
            target_center = centers[target]
            denom = source_norm * float(np.linalg.norm(target_center))
            sim = float(np.dot(source_center, target_center) / denom) if denom else -1.0
            candidate = (sim, -target)
            if best is None or candidate > best:
                best = candidate
                destination = target
        source_count = int(np.count_nonzero(lab == source))
        target_count = int(np.count_nonzero(lab == destination))
        centers[destination] = (centers[destination] * target_count + centers[source] * source_count) / (target_count + source_count)
        lab[members] = destination
    ids = sorted(set(int(x) for x in lab))
    remap = {old: new for new, old in enumerate(ids)}
    lab = np.asarray([remap[int(x)] for x in lab], dtype=np.int32)
    return lab, centers[np.asarray(ids, dtype=int)].copy(), {
        "requested_cluster_count": int(original), "actual_cluster_count": len(ids),
        "merged_small_cluster_count": int(original - len(ids)), "min_cluster_size": int(np.bincount(lab).min()),
    }


def _merge_labels(labels: np.ndarray, centers: np.ndarray, data: np.ndarray | sparse.spmatrix,
                  min_size: int = 3) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Small-cluster merge with centers recomputed from original feature rows."""
    lab = np.asarray(labels, dtype=np.int32).copy()
    original = len(set(lab.tolist()))
    while True:
        ids, counts = np.unique(lab, return_counts=True)
        small = [(int(n), int(cid)) for cid, n in zip(ids, counts) if n < min_size]
        if not small or len(ids) <= 1:
            break
        _, source = min(small)
        source_center = np.asarray(data[lab == source].mean(axis=0)).ravel()
        source_norm = np.linalg.norm(source_center)
        choices = []
        for target in ids:
            if int(target) == source:
                continue
            target_center = np.asarray(data[lab == int(target)].mean(axis=0)).ravel()
            denom = source_norm * np.linalg.norm(target_center)
            sim = float(source_center @ target_center / denom) if denom else -1.0
            choices.append((sim, -int(target), int(target)))
        destination = max(choices)[2]
        lab[lab == source] = destination
    ids = sorted(set(int(x) for x in lab))
    remap = {old: new for new, old in enumerate(ids)}
    lab = np.asarray([remap[int(x)] for x in lab], dtype=np.int32)
    centers_new = np.vstack([np.asarray(data[lab == cid].mean(axis=0)).ravel() for cid in range(len(ids))])
    return lab, centers_new, {
        "requested_cluster_count": original, "actual_cluster_count": len(ids),
        "merged_small_cluster_count": original - len(ids), "min_cluster_size": int(np.bincount(lab).min()),
    }


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    aa, bb = set(a), set(b)
    union = aa | bb
    return len(aa & bb) / len(union) if union else 1.0


def within_cluster_jaccard(labels: Sequence[int], prescriptions: Sequence[Sequence[str]]) -> dict[str, Any]:
    by: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        by[int(label)].append(i)
    total = 0.0
    pairs = 0
    per_cluster = []
    for cid, indexes in sorted(by.items()):
        vals = [_jaccard(prescriptions[i], prescriptions[j]) for at, i in enumerate(indexes) for j in indexes[at + 1:]]
        if vals:
            total += sum(vals)
            pairs += len(vals)
        per_cluster.append({"cluster": cid, "n": len(indexes), "pairs": len(vals), "mean_jaccard": float(np.mean(vals)) if vals else None})
    return {"pair_weighted_mean_jaccard": total / pairs if pairs else 0.0,
            "pair_count": pairs, "clusters": per_cluster, "aggregation": "all within-cluster case pairs, pair-weighted"}


def _vectorize_herbs(herbs: Sequence[Sequence[str]]) -> tuple[np.ndarray, list[str], np.ndarray]:
    vocab = sorted({h for row in herbs for h in row if h})
    index = {h: i for i, h in enumerate(vocab)}
    n = len(herbs)
    if not vocab:
        return np.zeros((n, 1), dtype=np.float64), [""], np.ones(1)
    df = np.zeros(len(vocab), dtype=np.float64)
    binary = np.zeros((n, len(vocab)), dtype=np.float64)
    for i, row in enumerate(herbs):
        for herb in set(row):
            if herb in index:
                binary[i, index[herb]] = 1.0
                df[index[herb]] += 1
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    weighted = normalize(binary * idf, norm="l2")
    return weighted, vocab, idf


@dataclass
class PrototypeModel:
    vectorizer: TfidfVectorizer
    x_train: sparse.csr_matrix
    train_texts: tuple[str, ...]
    train_herbs: tuple[tuple[str, ...], ...]
    train_d0: tuple[tuple[str, ...], ...]
    y_labels: np.ndarray
    y_centers: np.ndarray
    cards: list[dict[str, Any]]
    vocab: list[str]
    y_idf: np.ndarray
    x_centers: np.ndarray
    medoid_rows: list[list[int]]
    linear: LogisticRegression | None
    cluster_audit: dict[str, Any]
    cluster_count: int

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(list(texts)).tocsr()

    def route_probabilities(self, x: sparse.csr_matrix, route: str) -> np.ndarray:
        if route == "router_centroid":
            sims = np.asarray(x @ self.x_centers.T)
            sims = np.maximum(sims, 0.0)
            sums = sims.sum(axis=1, keepdims=True)
            return np.divide(sims, sums, out=np.full_like(sims, 1.0 / self.cluster_count), where=sums > 0)
        if route == "router_medoid":
            scores = np.zeros((x.shape[0], self.cluster_count), dtype=np.float64)
            for cid, rows in enumerate(self.medoid_rows):
                if rows:
                    similarities = (x @ self.x_train[rows].T).toarray()
                    scores[:, cid] = similarities.max(axis=1)
            scores = np.maximum(scores, 0.0)
            sums = scores.sum(axis=1, keepdims=True)
            return np.divide(scores, sums, out=np.full_like(scores, 1.0 / self.cluster_count), where=sums > 0)
        if route == "router_linear":
            if self.linear is None:
                if self.cluster_count == 1:
                    return np.ones((x.shape[0], 1))
                raise RuntimeError("linear router is not fitted")
            raw = self.linear.predict_proba(x)
            out = np.zeros((x.shape[0], self.cluster_count), dtype=np.float64)
            out[:, self.linear.classes_.astype(int)] = raw
            return out
        raise ValueError(f"unknown route: {route}")

    def route_rank(self, x: sparse.csr_matrix, route: str) -> tuple[np.ndarray, np.ndarray]:
        probs = self.route_probabilities(x, route)
        order = np.argsort(-probs, axis=1, kind="stable")
        return order, probs


def fit_text_space(texts: Sequence[str]) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                          min_df=2 if len(texts) >= 20 else 1, max_features=80000, dtype=np.float64)
    return vec, vec.fit_transform(list(texts)).tocsr()


@dataclass
class FoldSpace:
    """Shared training features for the three C choices during nested calibration."""

    vectorizer: TfidfVectorizer
    x: sparse.csr_matrix
    coordinates: np.ndarray
    projection: np.ndarray

    @classmethod
    def fit(cls, texts: Sequence[str]) -> FoldSpace:
        vec, x = fit_text_space(texts)
        # Orthonormal coordinates of X in its row span. The ridge penalty and
        # all training inner products are unchanged. No query enters this fit.
        eig, u = np.linalg.eigh((x @ x.T).toarray())
        keep = eig > 1e-12
        s = np.sqrt(eig[keep])
        return cls(vec, x, u[:, keep] * s, u[:, keep] / s)


def fit_prototype_model(texts: Sequence[str], herbs: Sequence[Sequence[str]], d0: Sequence[Sequence[str]],
                        requested_c: int, *, seed: int = SEED,
                        fold_space: FoldSpace | None = None) -> PrototypeModel:
    """Fit x/y clusters, cards, centroids, medoids, and x-only C-way router."""
    if not (len(texts) == len(herbs) == len(d0)) or len(texts) < 3:
        raise ValueError("training arrays must align and contain at least 3 cases")
    vec, x = fit_text_space(texts) if fold_space is None else (fold_space.vectorizer, fold_space.x)
    y, vocab, y_idf = _vectorize_herbs(herbs)
    effective = min(int(requested_c), max(1, len(texts) // 3), len({tuple(row) for row in herbs}))
    effective = max(1, effective)
    ykm = KMeans(n_clusters=effective, random_state=seed, n_init=10, algorithm="lloyd")
    y_labels_raw = ykm.fit_predict(y)
    y_labels, y_centers, y_merge = _merge_labels(y_labels_raw, ykm.cluster_centers_, y, 3)
    n_clusters = len(y_centers)
    # x KMeans is a matched diagnostic only; the prediction routers below target y clusters.
    if fold_space is None:
        xkm = KMeans(n_clusters=effective, random_state=seed, n_init=10, algorithm="lloyd")
        x_raw = xkm.fit_predict(x)
        x_labels, _, x_merge = _merge_labels(x_raw, xkm.cluster_centers_, x, 3)
    cards: list[dict[str, Any]] = []
    x_centers_final: list[np.ndarray] = []
    medoid_rows: list[list[int]] = []
    d0_all = Counter(h for row in d0 for h in set(row))
    d0_fp = Counter(h for pred, gold in zip(d0, herbs) for h in set(pred) - set(gold))
    n = len(texts)
    global_fp_prior = sum(d0_fp.values()) / max(1, sum(d0_all.values()))
    for cid in range(n_clusters):
        members = np.flatnonzero(y_labels == cid)
        counts = Counter(h for i in members for h in set(herbs[int(i)]))
        probs = {h: counts[h] / max(1, len(members)) for h in vocab if counts[h]}
        ordered = sorted(probs, key=lambda h: (-probs[h], h))
        above = [h for h in ordered if probs[h] >= 0.25]
        base = above[:18]
        if len(base) < 12:
            base = above  # deliberately do not pad below the declared probability threshold
        d0_counts = Counter(h for i in members for h in set(d0[int(i)]))
        false = Counter(h for i in members for h in (set(d0[int(i)]) - set(herbs[int(i)])))
        suppress = []
        for h, fp in false.items():
            denom = d0_counts[h]
            posterior = (fp + 20.0 * global_fp_prior) / (denom + 20.0)
            if denom >= 3 and posterior >= 0.80:
                suppress.append((h, posterior, denom))
        suppress.sort(key=lambda x: (-x[1], -x[2], x[0]))
        x_cluster_center = normalize(np.asarray(x[members].mean(axis=0)), norm="l2")
        x_centers_final.append(np.asarray(x_cluster_center).ravel())
        distances = np.asarray(x[members] @ x_cluster_center.T).ravel()
        medoid_order = np.argsort(-distances, kind="stable")
        medoids = [int(members[j]) for j in medoid_order[:min(2, len(members))]]
        medoid_rows.append(medoids)
        anchors = [{"label": f"训练锚点{rank + 1}", "cue_summary": list(cue_hits(texts[row_ix]))}
                   for rank, row_ix in enumerate(medoids)]
        cue_counts = Counter(cue for i in members for cue in cue_hits(texts[int(i)]))
        cues = [cue for cue, _ in sorted(cue_counts.items(), key=lambda x: (-x[1], x[0]))[:8]]
        cards.append({
            "cluster": cid,
            "n": int(len(members)),
            "base_formula_herbs": [{"herb": h, "p": round(float(probs[h]), 6)} for h in base],
            "full_formula_scores": {h: float(probs[h]) for h in probs},
            "suppress_herbs": [{"herb": h, "posterior_fp": round(float(p), 6), "d0_n": int(nn)} for h, p, nn in suppress],
            "anchor_rows": medoids,
            "anchors": anchors,
            "cue_counts": dict(cue_counts),
            "high_frequency_cues": cues,
            "members": members.tolist(),
        })
    linear = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300,
                                random_state=seed) if n_clusters >= 2 else None
    if linear is not None and fold_space is not None:
        linear.fit(fold_space.coordinates, y_labels)
        linear.coef_ = (linear.coef_ @ fold_space.projection.T) @ x
        linear.n_features_in_ = x.shape[1]
    elif linear is not None:
        linear.fit(x, y_labels)
    audit = {} if fold_space is not None else {
        "requested_C": int(requested_c), "effective_C_before_merge": int(effective),
        "actual_C": int(n_clusters), "y_cluster_merge": y_merge, "x_cluster_merge": x_merge,
        "y_within_cluster_jaccard": within_cluster_jaccard(y_labels, herbs),
        "x_within_cluster_jaccard": within_cluster_jaccard(x_labels, herbs),
        "small_formula_policy": "retain all P>=0.25 herbs if fewer than 12; never fill with below-threshold herbs",
        "fp_eb_prior": float(global_fp_prior), "fp_eb_strength": 20,
        "medoid_count_per_cluster": "up to 2, closest x rows to cluster x centroid",
        "x_labels": x_labels.tolist(),
    }
    return PrototypeModel(vec, x, tuple(texts), tuple(tuple(x) for x in herbs), tuple(tuple(x) for x in d0),
                          y_labels, y_centers, cards, vocab, y_idf, np.vstack(x_centers_final), medoid_rows, linear,
                          audit, n_clusters)


def card_score_map(model: PrototypeModel, order: Sequence[int], weights: Sequence[float], *, use_suppress: bool = True) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for cid, weight in zip(order, weights):
        card = model.cards[int(cid)]
        suppressed = {x["herb"] for x in card["suppress_herbs"]} if use_suppress else set()
        for herb, p in card["full_formula_scores"].items():
            if herb not in suppressed:
                scores[herb] += float(weight) * float(p)
    return dict(scores)


def card_suppress_union(model: PrototypeModel, order: Sequence[int], weights: Sequence[float]) -> set[str]:
    return {item["herb"] for cid, weight in zip(order, weights) if float(weight) > 0
            for item in model.cards[int(cid)]["suppress_herbs"]}


def d0_score_map(d0: Sequence[str], suppressed: set[str] | None = None) -> dict[str, float]:
    suppressed = suppressed or set()
    return {h: 1.0 / math.log2(rank + 2) for rank, h in enumerate(d0) if h not in suppressed}


def ranked_prediction(scores: Mapping[str, float], limit: int = 30) -> list[str]:
    return [h for h, score in sorted(scores.items(), key=lambda x: (-float(x[1]), x[0])) if float(score) > 0][:limit]


def blend_scores(card: Mapping[str, float], d0: Sequence[str], weight: float) -> dict[str, float]:
    if not 0 <= weight <= 1:
        raise ValueError("d0 weight must be in [0, 1]")
    out = {h: (1.0 - weight) * float(v) for h, v in card.items()}
    if weight == 0:
        return out
    for herb, score in d0_score_map(d0).items():
        out[herb] = out.get(herb, 0.0) + weight * score
    return out


def metrics(pred: Sequence[str], gold: Sequence[str], core: set[str]) -> dict[str, float]:
    top5 = list(dict.fromkeys(pred))[:5]
    top15 = list(dict.fromkeys(pred))[:15]
    gold_set = set(gold)
    tp5 = len(set(top5) & gold_set)
    tp15 = len(set(top15) & gold_set)
    p5 = tp5 / 5.0
    p15, r15 = tp15 / 15.0, tp15 / len(gold_set) if gold_set else 0.0
    f1 = 2 * p15 * r15 / (p15 + r15) if p15 + r15 else 0.0
    pred_nc, gold_nc = set(top15) - core, gold_set - core
    if not pred_nc and not gold_nc:
        ncp = ncr = ncf = 1.0
    elif not pred_nc or not gold_nc:
        ncp = ncr = ncf = 0.0
    else:
        tp = len(pred_nc & gold_nc)
        ncp, ncr = tp / len(pred_nc), tp / len(gold_nc)
        ncf = 2 * ncp * ncr / (ncp + ncr) if ncp + ncr else 0.0
    return {"p@5": p5, "hit_recall@5": tp5 / len(gold_set) if gold_set else 0.0,
            "f1@15": f1, "nc_p@15": ncp, "nc_r@15": ncr, "nc_f1@15": ncf}


def objective_value(preds: Sequence[Sequence[str]], gold: Sequence[Sequence[str]], core: set[str]) -> float:
    if not preds:
        return 0.0
    if isinstance(core, set):
        cores = [core] * len(preds)
    else:
        cores = list(core)  # type: ignore[arg-type]
    values = [metrics(p, g, c) for p, g, c in zip(preds, gold, cores)]
    return 0.5 * float(np.mean([x["f1@15"] for x in values])) + 0.5 * float(np.mean([x["nc_f1@15"] for x in values]))


def serialize_card(card: Mapping[str, Any], title: str | None = None, *, include_tail: bool = True,
                   anchors: bool = True) -> str:
    formula = list(card.get("base_formula_herbs", []))
    suppress = list(card.get("suppress_herbs", []))
    cues = list(card.get("high_frequency_cues", []))
    card_title = title or "原型卡" + str(int(card.get("cluster", 0)) + 1)
    full = card.get("full_formula_scores", {})
    n = card.get("n")
    lines = [f"【{card_title}】", "主方（簇内频率）"]
    if full and n:
        lines.append("、".join(f"{x['herb']} {round(n * full[x['herb']])}/{n}" for x in formula) or "无")
        if include_tail:
            base = {item["herb"] for item in formula}
            tail = sorted(set(full) - base, key=lambda h: (-full[h], h))
            lines.append(f"其他药（出现例数，分母{n}）")
            lines.append(" ".join(f"{h}{round(full[h] * n)}" for h in tail) or "无")
    else:
        lines.extend(f"{x['herb']} {float(x['p']):.3f}" for x in formula)
    lines.append("抑制候选" if suppress else "抑制候选　无")
    lines.extend(f"{x['herb']} FP后验={float(x['posterior_fp']):.2f}" for x in suppress)
    lines.append("高频线索（静态完整词）")
    lines.append("、".join(cues) if cues else "无")
    if not anchors:
        return "\n".join(lines)
    lines.append("训练 medoid 锚点（静态线索摘要）")
    if card.get("anchors"):
        for anchor in card["anchors"][:2]:
            summary = "、".join(anchor.get("cue_summary", [])) or "未命中安全静态词表"
            lines.append(f"{anchor.get('label', '锚点')}　{summary}")
    else:
        lines.append("锚点线索摘要缺失")
    return "\n".join(lines)


def rule_key(rule: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Canonical condition and operation. Origin never changes the action."""
    op = rule["op"]
    cue = str(rule["cue"])
    return (_STATIC.get(cue, cue), op["kind"], op.get("old", ""), op.get("new", op.get("herb", "")))


def unique_rules(rules: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    unique = {}
    for r in rules:
        key = rule_key(r)
        unique.setdefault(key, {**r, "cue": key[0]})
    return list(unique.values())


def serialize_rule(rule: Mapping[str, Any]) -> str:
    op = rule["op"]
    if op["kind"] == "REPLACE":
        action = f"以{op['new']}替换{op['old']}"
    elif op["kind"] == "ADD":
        action = f"加{op['herb']}"
    else:
        action = f"抑制{op['herb']}"
    ev = rule.get("evidence", {})
    source = "、".join(f"B{i}×{n}" for i, n in rule.get("support_by_batch", {}).items())
    source = source or str(ev.get("source_support", 0))
    tag = "规范词" if rule.get("trigger_type", trigger_type(rule["cue"])) == "static" else "整句"
    return (f"若{tag}“{rule['cue']}”命中则{action}。来源{source}，"
            f"互补支持{ev.get('validation_support', 0)}，收缩净增益{ev.get('eb_delta', 0.0):+.5f}。")


def render_context(cards: Sequence[Mapping[str, Any]], rules: Sequence[Mapping[str, Any]]) -> str:
    parts = [serialize_card(card) for card in cards]
    parts.extend(serialize_rule(rule) for rule in unique_rules(rules))
    return "ArchSkill 原型库\n---\n" + "".join(part + "\n---\n" for part in parts)


def clip_context(cards: Sequence[Mapping[str, Any]], rules: Sequence[Mapping[str, Any]],
                 budget: int | None) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the routed base intact, then fit a prefix of training-ranked unique rules."""
    read_cards = [dict(card) for card in cards]
    chosen = unique_rules(rules)
    text = render_context(read_cards, chosen)
    if budget is None or estimate_tokens(text) <= budget:
        return text, read_cards, chosen
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    # For arbitrary tiny limits omit complete cards. Experimental budgets assert
    # that the routed base fits and never silently reuse scores of dropped cards.
    while read_cards and estimate_tokens(render_context(read_cards, [])) > budget:
        read_cards.pop()
    lo, hi = 0, len(chosen)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(render_context(read_cards, chosen[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    text = render_context(read_cards, chosen[:lo])
    if estimate_tokens(text) > budget:
        return "", [], []
    return text, read_cards, chosen[:lo]


def _operate(scores: dict[str, float], op: Mapping[str, str], delta: float = 0.35) -> None:
    if op["kind"] in ("SUPPRESS", "REPLACE"):
        h = op.get("old") or op["herb"]
        scores[h] = max(0.0, scores.get(h, 0.0) - delta)
    if op["kind"] in ("ADD", "REPLACE"):
        h = op.get("new") or op["herb"]
        scores[h] = scores.get(h, 0.0) + delta


def apply_rule_scores(scores: Mapping[str, float], rules: Sequence[Mapping[str, Any]], text: str,
                      *, delta: float = 0.35) -> dict[str, float]:
    out = dict(scores)
    cues = set(strict_clauses(text))
    for rule in unique_rules(rules):
        if rule["cue"] in cues:
            _operate(out, rule["op"], delta)
    return out


def build_rule_candidates(texts: Sequence[str], gold: Sequence[Sequence[str]],
                          base_scores: Sequence[Mapping[str, float]], batch_ids: Sequence[int]) -> list[dict[str, Any]]:
    """Generate independently by source, then union sources BEFORE any gain is scored."""
    if not (len(texts) == len(gold) == len(base_scores) == len(batch_ids)):
        raise ValueError("rule inputs must align")
    grouped = defaultdict(lambda: defaultdict(set))
    for i, (text, target, scores) in enumerate(zip(texts, gold, base_scores)):
        pred = set(ranked_prediction(scores, 15))
        missing = sorted(set(target) - pred, key=lambda h: (-scores.get(h, 0), h))[:2]
        extra = sorted(pred - set(target), key=lambda h: (scores.get(h, 0), h))[:2]
        proposals = [("ADD", "", h) for h in missing] + [("SUPPRESS", "", h) for h in extra]
        if extra and missing:
            proposals.append(("REPLACE", extra[0], missing[0]))
        for cue in strict_clauses(text):
            for op in proposals:
                grouped[(cue, *op)][int(batch_ids[i])].add(i)
    out = []
    for (cue, kind, old, herb), hits in sorted(grouped.items()):
        sources = {b: sorted(i) for b, i in sorted(hits.items()) if len(i) >= 2}
        if not sources:
            continue
        op = {"kind": kind, "herb": herb} if not old else {"kind": kind, "old": old, "new": herb}
        indexes = sorted(i for group in sources.values() for i in group)
        out.append({"cue": cue, "op": op, "trigger_type": trigger_type(cue),
                    "source_batches": list(sources), "source_indexes": indexes,
                    "support_by_batch": {str(b): len(ix) for b, ix in sources.items()},
                    "evidence": {"source_support": len(indexes)}})
    return out


def _joint(scores, target, core):
    m = metrics(ranked_prediction(scores, 15), target, core)
    return (m["f1@15"] + m["nc_f1@15"]) / 2


class _RulePool:
    """Index each matched row once. Score only outside every proposing batch."""

    def __init__(self, texts, gold, scores, batches, cores):
        self.hits = defaultdict(list)
        for i, text in enumerate(texts):
            for cue in strict_clauses(text):
                self.hits[cue].append(i)
        self.gold = gold
        self.batches = batches
        self.cores = [cores] * len(texts) if isinstance(cores, set) else cores
        if not len(texts) == len(scores) == len(gold) == len(batches) == len(self.cores):
            raise ValueError("OOS arrays must be paired")
        self.current = [dict(m) for m in scores]
        self.before = [_joint(s, g, c) for s, g, c in zip(scores, gold, self.cores)]
        self.refresh(range(len(texts)))

    def refresh(self, indexes):
        if not hasattr(self, "short"):
            self.short = [{} for _ in self.current]
        for i in indexes:
            # One operation can demote at most one old herb. Top-16 plus
            # the action targets suffices for the exact Top-15 change.
            s = self.current[i]
            self.short[i] = {h: s[h] for h in ranked_prediction(s, 16)}

    def eligible(self, rule):
        excluded = set(rule["source_batches"])
        return [i for i in self.hits[rule["cue"]] if self.batches[i] not in excluded]

    def changes(self, rule, indexes):
        op = rule["op"]
        affected = [h for key, h in op.items() if key != "kind"]
        for i in indexes:
            trial = self.short[i].copy()
            for h in affected:
                trial[h] = self.current[i].get(h, 0)
            _operate(trial, op)
            yield _joint(trial, self.gold[i], self.cores[i]) - self.before[i]

    def score(self, rule):
        eligible = self.eligible(rule)
        by_batch = Counter(self.batches[i] for i in eligible)
        assert not (set(by_batch) & set(rule["source_batches"]))
        n = len(eligible)
        total = math.fsum(self.changes(rule, eligible))
        ev = {**rule["evidence"], "validation_support": n, "validation_by_batch": dict(sorted(by_batch.items())),
              "raw_joint_delta": total / n if n else 0, "eb_delta": total / (n + 10),
              "source_batch_excluded": True, "eb_strength": 10}
        return {**rule, "evidence": ev}


def score_rule_candidate(rule, texts, gold, base_scores, batch_ids, core):
    return _RulePool(texts, gold, base_scores, batch_ids, core).score(rule)


def select_rules(candidates, texts, gold, base_scores, batch_ids, core, max_rules):
    """Screen one-operation EB gain, then require positive *incremental* joint gain."""
    if len(unique_rules(candidates)) != len(candidates):
        raise ValueError("merge all sources before screening")
    pool = _RulePool(texts, gold, base_scores, batch_ids, core)
    scored = [pool.score(r) for r in candidates]
    scored.sort(key=lambda r: (-r["evidence"]["eb_delta"] * r["evidence"]["validation_support"],
                               -r["evidence"]["validation_support"], rule_key(r)))
    selected = []
    audit = []
    for candidate in scored:
        ev = candidate["evidence"]
        entry = {**candidate, "cue": cue_reference(candidate["cue"]), "selected": False}
        audit.append(entry)
        if ev["validation_support"] == 0:
            entry["reason"] = "no_complement_hits"
        elif ev["eb_delta"] <= 1e-12:
            entry["reason"] = "nonpositive_eb"
        elif len(selected) >= max_rules:
            entry["reason"] = "K_limit"
        else:
            indexes = pool.eligible(candidate)
            changes = list(pool.changes(candidate, indexes))
            gain = math.fsum(changes) / len(texts)
            entry["marginal_joint_gain"] = gain
            if gain <= 1e-12:
                entry["reason"] = "nonpositive_increment"
                continue
            for i, change in zip(indexes, changes):
                _operate(pool.current[i], candidate["op"])
                pool.before[i] += change
            pool.refresh(indexes)
            entry.update(selected=True, rank=len(selected)+1, reason="positive_increment")
            selected.append({**candidate, "marginal_joint_gain": gain, "rank": len(selected)+1})
    return selected, audit


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
