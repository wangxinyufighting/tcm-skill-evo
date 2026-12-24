"""ArchSkill v4: Residual Skill-Manifold Evolution (RSME).

Unifies online skill discovery, routing, composition, and counterfactual
self-diagnosis around a single mathematical principle: decoupling the shared
clinical prior (z_bar) from the differential skill manifold (Delta Z).

Core components (minimal, zero domain regex, zero raw cases at inference):
1. Online Lossless Skill Discovery (`LOO-OSL v2A`, `PolicyV2`) with strictly
   prefix-causal 2-player counterfactual Shapley attribution (`SkillGrowthLedger`)
   for human-readable skill growth records and lineage tracking.
2. Centered Dual-Manifold Skill Projection (`CDM-SP`):
   Solves prefix Ridge regression from clinical text features X to the centered
   prescription manifold Delta Z = Z - z_bar, then projects onto each card's
   normalized excess signature Delta m_{Y,c} = unit(mean_{i in C_c} Delta z_i).
   Compiled purely into O(D*r + C*r) card-level operators (<0.1 ms/query,
   0 raw training cases retained at inference).
3. Orthogonal Residual Skill Pursuit (`OSP`) + Exact 2-Card NNLS Composition:
   Selects primary skill c1 = argmax <z_hat(q), Delta m_{Y,c}>, forms the
   orthogonal clinical residual r_perp = z_hat(q) - alpha * s1 * Delta m_{Y,c1},
   selects complementary secondary skill c2 = argmax_{c != c1} <r_perp, Delta m_{Y,c}>,
   and computes exact non-negative least-squares weights (u1*, u2*) on
   span(Delta m_{Y,c1}, Delta m_{Y,c2}) to calibrate Dominant vs Complementary
   synthesis without [0.51, 0.49] weight collapse.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import math
from time import perf_counter_ns
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

from archskill_scaling import Node, SEED, list15, rank, unit
from archskill_scaling_v2 import IncrementalV2, PolicyV2
from archskill_v3 import (
    IncrementalPrefixNodeCache,
    PairInteractionStats,
    SkillGrowthLedger,
    V3Config,
    _score_herbs_fast,
    exact_two_player_shapley,
)


@dataclass(frozen=True)
class V4Config:
    """Minimal hyperparameter specification for ArchSkill v4 (RSME)."""

    lam: float = 1.0              # Ridge regularization for CDM-SP
    osp_alpha: float = 0.8        # Orthogonal residual pursuit projection factor (0.0 -> plain Top-2)
    use_osp: bool = True          # Toggle OSP + NNLS composition vs plain Top-2
    svd_rank: int = 256           # Subspace rank when N > dual_threshold (0 -> exact full V_Y)
    dual_threshold: int = 2500    # Use exact N x N dual solve up to this prefix size
    cg_max_iter: int = 35         # Block-CG iterations for large prefixes
    cg_tol: float = 1e-3          # Relative residual stopping tolerance
    replay_block: int = 64        # Block cadence for strictly prefix-causal counterfactual ledger
    deadband_eps: float = 0.01    # +/- 1pp deadband for positive/negative/neutral classification
    dominant_ratio: float = 0.72  # Threshold on u1 / (u1 + u2) for dominant primary mode


def _solve_centered_projection(
    x_tr: sparse.csr_matrix,
    y_target: np.ndarray,
    *,
    lam: float = 1.0,
    dual_threshold: int = 2500,
    cg_max_iter: int = 35,
    cg_tol: float = 1e-3,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Solve (X^T X + lam I) P = X^T Y strictly on training prefix (returns shape D x K)."""
    n, d = x_tr.shape
    if n == 0 or d == 0 or y_target.shape[1] == 0:
        return np.zeros((d, y_target.shape[1]), dtype=np.float32)

    if n <= dual_threshold:
        gram = (x_tr @ x_tr.T).toarray().astype(np.float64)
        gram[np.diag_indices_from(gram)] += float(lam)
        alpha = np.linalg.solve(gram, np.asarray(y_target, dtype=np.float64))
        return (x_tr.T @ alpha).astype(np.float32)

    xt = x_tr.T.tocsr()
    y32 = np.asarray(y_target, dtype=np.float32)
    rhs = np.asarray(xt @ y32, dtype=np.float32)
    if x0 is not None and x0.shape == rhs.shape:
        w = np.asarray(x0, dtype=np.float32).copy()
        r = rhs - ((xt @ (x_tr @ w)) + np.float32(lam) * w)
    else:
        w = np.zeros_like(rhs)
        r = rhs.copy()
    p = r.copy()
    rs_old = np.sum(r.astype(np.float64) ** 2, axis=0)
    b_norm = np.maximum(np.sum(rhs.astype(np.float64) ** 2, axis=0), 1e-12)
    tol_sq = float(cg_tol) * float(cg_tol)
    lam32 = np.float32(lam)

    for _ in range(int(cg_max_iter)):
        active = rs_old > tol_sq * b_norm
        if not np.any(active):
            break
        ap = (xt @ (x_tr @ p)) + lam32 * p
        p_ap = np.maximum(np.sum(p.astype(np.float64) * ap.astype(np.float64), axis=0), 1e-18)
        step = np.where(active, rs_old / p_ap, 0.0).astype(np.float32)
        w += p * step[None, :]
        r -= ap * step[None, :]
        rs_new = np.sum(r.astype(np.float64) ** 2, axis=0)
        beta = np.where(active, rs_new / np.maximum(rs_old, 1e-18), 0.0).astype(np.float32)
        p = r + p * beta[None, :]
        rs_old = rs_new
    return w


def _exact_two_card_nnls(b1: float, b2: float, g12: float) -> tuple[float, float]:
    """Closed-form 2-variable NNLS: min_{u1,u2>=0} ||z - u1 m1 - u2 m2||^2 for unit m1, m2."""
    det = max(1e-6, 1.0 - g12 * g12)
    u1 = (b1 - g12 * b2) / det
    u2 = (b2 - g12 * b1) / det
    if u1 >= 0.0 and u2 >= 0.0:
        if u1 + u2 <= 1e-8:
            return max(1e-4, b1), 0.0
        return float(u1), float(u2)
    if u2 < 0.0 and b1 >= 0.0:
        return max(1e-4, float(b1)), 0.0
    if u1 < 0.0 and b2 >= 0.0:
        return 0.0, max(1e-4, float(b2))
    return max(1e-4, float(b1)), 0.0


@dataclass
class CompiledV4Router:
    """Case-free compiled inference operator for ArchSkill v4 (zero raw cases stored).

    Inference cost per sparse query q is O(nnz(q) * r + C * r), typically <0.1 ms.
    """

    proj_p: np.ndarray        # (D, r) float32: maps clinical TF-IDF vector to r-dim excess skill subspace
    card_m: np.ndarray        # (C, r) float64: unit excess skill prototypes in subspace
    top30: np.ndarray         # (C, V_Y) float32: card herb probability ballots
    card_top15: list[list[int]]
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
        measure_timing: bool = False,
    ) -> dict[str, Any]:
        """Label-blind routing and composition on query matrix q_sparse."""
        n_q = q_sparse.shape[0]
        c = len(self.uids)
        if c == 0 or n_q == 0:
            return {
                "indices": np.zeros((n_q, 2), dtype=np.int32),
                "weights": np.zeros((n_q, 2), dtype=np.float32),
                "norm_weights": np.zeros((n_q, 2), dtype=np.float32),
                "modes": [],
                "pred": [],
                "scores": np.zeros((n_q, c), dtype=np.float64),
                "timing": {"samples": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0},
            }

        def _select(q_sub: sparse.csr_matrix):
            z_hat = np.asarray(q_sub @ self.proj_p, dtype=np.float64)
            scores = z_hat @ self.card_m.T
            m_q = z_hat.shape[0]
            ids = np.zeros((m_q, 2), dtype=np.int32)
            wts = np.zeros((m_q, 2), dtype=np.float32)
            norm_wts = np.zeros((m_q, 2), dtype=np.float32)
            modes: list[str] = []

            if c == 1:
                ids[:, 0] = 0
                ids[:, 1] = 0
                wts[:, 0] = np.maximum(scores[:, 0], 1e-4)
                norm_wts[:, 0] = 1.0
                return ids, wts, norm_wts, ["dominant_primary"] * m_q, scores

            if not self.cfg.use_osp:
                top2 = rank(scores, 2)
                vals = np.maximum(np.take_along_axis(scores, top2, axis=1), 1e-4)
                sums = np.maximum(vals.sum(axis=1, keepdims=True), 1e-8)
                nw = vals / sums
                modes = [
                    "dominant_primary" if float(nw[i, 0]) >= self.cfg.dominant_ratio else "complementary_dual"
                    for i in range(m_q)
                ]
                return top2.astype(np.int32), vals.astype(np.float32), nw.astype(np.float32), modes, scores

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
                # Ensure non-zero display ordering while keeping primary first
                tot = max(1e-8, u1 + u2)
                p1, p2 = u1 / tot, u2 / tot
                ids[i] = [c1, c2]
                wts[i] = [u1, u2]
                norm_wts[i] = [p1, p2]
                modes.append("dominant_primary" if p1 >= self.cfg.dominant_ratio else "complementary_dual")
            return ids, wts, norm_wts, modes, scores

        ids, wts, norm_wts, modes, scores = _select(q_sparse)
        agg = np.zeros((n_q, self.top30.shape[1]), dtype=np.float32)
        for i in range(n_q):
            w1, w2 = float(wts[i, 0]), float(wts[i, 1])
            agg[i] = w1 * self.top30[ids[i, 0]]
            if w2 > 0.0:
                agg[i] += w2 * self.top30[ids[i, 1]]
        preds = list15(agg)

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
            "norm_weights": norm_wts,
            "modes": modes,
            "pred": preds,
            "scores": scores,
            "timing": timing,
        }

    def card_discriminative_cues(
        self,
        card_idx: int,
        *,
        top_n: int = 8,
        deidentify: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Extract human-interpretable inclusion (+) and exclusion (-) cues from w_c = P m_c."""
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
                if deidentify:
                    key = "f_" + hashlib.sha256(tok.encode("utf-8")).hexdigest()[:12]
                    out.append({"feature_id": key, "weight": round(val, 6)})
                else:
                    out.append({"cue": tok, "weight": round(val, 6)})
            return out

        return {
            "inclusion_cues": _fmt(pos_idx, True),
            "exclusion_cues": _fmt(neg_idx, False),
        }


def compile_v4_router(
    node: Node,
    cards: Sequence[Any],
    cfg: V4Config,
) -> CompiledV4Router:
    """Compile prefix training state + active skill cards into a case-free v4 router."""
    c = len(cards)
    z_raw = node.z.toarray().astype(np.float32)
    z_mean = z_raw.mean(axis=0, keepdims=True)
    z_cent = z_raw - z_mean

    v_y = len(node.vocab)
    cy_raw = np.zeros((c, v_y), dtype=np.float32)
    sizes = np.zeros(c, dtype=np.float32)
    m_cent_rows = []
    for idx, card in enumerate(cards):
        sizes[idx] = max(1, len(card.ids))
        m_cent_rows.append(z_cent[card.ids].mean(axis=0))
        for h, cnt in card.y.items():
            col = node.code.get(h)
            if col is not None:
                cy_raw[idx, col] = float(cnt)
    m_cent_full = unit(np.vstack(m_cent_rows).astype(np.float64)) if c else np.zeros((0, v_y), dtype=np.float64)

    probs = cy_raw / np.maximum(sizes[:, None], 1.0)
    cand = rank(probs, min(30, max(1, v_y))) if c and v_y else np.zeros((c, 0), dtype=np.int32)
    top30 = np.zeros_like(probs)
    if c and v_y:
        np.put_along_axis(top30, cand, np.take_along_axis(probs, cand, axis=1), axis=1)
    card_top15 = [list(rank(top30[i : i + 1], min(15, max(1, v_y)))[0]) for i in range(c)]

    # Optional economy SVD projection into the principal skill-manifold subspace for large N.
    # For N <= dual_threshold or svd_rank <= 0, solve in the exact full V_Y space.
    use_svd = (
        c > 0
        and node.n > cfg.dual_threshold
        and cfg.svd_rank > 0
        and cfg.svd_rank < min(c, v_y)
    )
    if use_svd:
        _, _, vt = np.linalg.svd(m_cent_full, full_matrices=False)
        r = int(min(cfg.svd_rank, vt.shape[0]))
        vr = vt[:r]  # (r, V_Y)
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

    return CompiledV4Router(
        proj_p=proj_p,
        card_m=m_sub.astype(np.float64, copy=False),
        top30=top30,
        card_top15=card_top15,
        uids=[int(card.uid) for card in cards],
        sizes=sizes,
        vocab=list(node.vocab),
        words=list(node.words),
        subspace_rank=r,
        n_train=int(node.n),
        cfg=cfg,
    )


class ArchSkillV4Stream:
    """Strictly prefix-causal online ArchSkill v4 (RSME) stream with readable growth ledger."""

    def __init__(
        self,
        *,
        n0: int,
        policy: PolicyV2 = PolicyV2(),
        cfg: V4Config = V4Config(),
    ) -> None:
        self.n0 = int(n0)
        self.policy = policy
        self.cfg = cfg
        self.state = IncrementalV2(n0=n0, arm="v2A", k=30, policy=policy)
        self.node_cache = IncrementalPrefixNodeCache(self.state)
        self.ledger = SkillGrowthLedger(V3Config(deadband_eps=cfg.deadband_eps))
        self._synced_events = 0
        self.prequential_sums = {"n": 0.0, "nc_f1": 0.0, "f1": 0.0, "p5": 0.0}
        self._last_router: CompiledV4Router | None = None

    def _sync_lineage(self) -> None:
        events = self.state.events
        while self._synced_events < len(events):
            ev = events[self._synced_events]
            self._synced_events += 1
            op = ev.get("op")
            n_at = int(ev.get("n", len(self.state.herbs)))
            if op == "add":
                rec = self.ledger.get(int(ev["uid"]))
                rec.origin = "add"
                rec.created_at = n_at
            elif op == "split":
                parent_uid = int(ev["parent"])
                p_rec = self.ledger.get(parent_uid)
                p_rec.status = "retired"
                for ch_uid in ev.get("children", []):
                    c_rec = self.ledger.get(int(ch_uid))
                    c_rec.origin = "split"
                    c_rec.parent_uid = parent_uid
                    c_rec.created_at = n_at
            elif op == "refine":
                rec = self.ledger.get(int(ev["uid"]))
                rec.version += 1

    def _replay_unseen_block(self, block_rows: Sequence[Mapping[str, Any]]) -> None:
        if not block_rows or not self.state.cards:
            return
        texts = [str(r["text"]) for r in block_rows]
        node = self.node_cache.build(texts)
        router = compile_v4_router(node, self.state.cards, self.cfg)
        self._last_router = router
        out = router.route(node.q)

        # Prefix-only 40% resident core mask and empty-skill baseline (strictly prefix-causal)
        n_pref = max(1, len(self.state.herbs))
        core_codes = {
            node.code[h]
            for h, code in self.state.hmap.items()
            if self.state.df[code] / float(n_pref) >= 0.40 and h in node.code
        }
        empty_top15 = list(rank(np.asarray(node.y.sum(axis=0)).reshape(1, -1), min(15, max(1, len(node.vocab))))[0])

        for i, row in enumerate(block_rows):
            gold_herbs = set(row["herbs"])
            gold = {node.code[h] for h in gold_herbs if h in node.code}
            unseen_off = len(node.vocab) + 1
            for j, h in enumerate(sorted(gold_herbs)):
                if h not in node.code:
                    gold.add(unseen_off + j)

            pred = out["pred"][i]
            nc_ab, f1_ab = _score_herbs_fast(pred, gold, core_codes)
            p5_ab = len(set(pred[:5]) & gold) / 5.0
            self.prequential_sums["n"] += 1.0
            self.prequential_sums["nc_f1"] += nc_ab
            self.prequential_sums["f1"] += f1_ab
            self.prequential_sums["p5"] += p5_ab

            c1, c2 = int(out["indices"][i, 0]), int(out["indices"][i, 1])
            u_e = _score_herbs_fast(empty_top15, gold, core_codes)[0]
            u_a = _score_herbs_fast(router.card_top15[c1], gold, core_codes)[0]
            u_b = _score_herbs_fast(router.card_top15[c2], gold, core_codes)[0]
            sh = exact_two_player_shapley(u_e, u_a, u_b, nc_ab)

            q_tokens = tuple(int(c) for c in node.q[i].indices)
            u1, u2 = router.uids[c1], router.uids[c2]
            for uid, phi, is_sec, card_pred in (
                (u1, sh["phi_a"], False, router.card_top15[c1]),
                (u2, sh["phi_b"], True, router.card_top15[c2]),
            ):
                rec = self.ledger.get(uid)
                rec.usage_count += 1
                rec.shapley_sum += phi
                rec.shapley_f1_sum += (f1_ab - _score_herbs_fast(empty_top15, gold, core_codes)[1]) * 0.5
                if is_sec:
                    rec.secondary_count += 1
                    rec.secondary_delta_sum += sh["delta_b_given_a"]
                else:
                    rec.primary_count += 1
                if phi > self.cfg.deadband_eps:
                    rec.positive_contribution += 1
                    rec.pos_sym_cases += 1
                    rec.pos_sym_counts.update(q_tokens)
                elif phi < -self.cfg.deadband_eps:
                    rec.negative_contribution += 1
                    rec.neg_sym_cases += 1
                    rec.neg_sym_counts.update(q_tokens)
                else:
                    rec.neutral_contribution += 1

                # Out-of-sample herb FP/FN telemetry (for readable growth ledger)
                pred_set = {self.state.hmap[node.vocab[k]] for k in card_pred if k < len(node.vocab) and node.vocab[k] in self.state.hmap}
                gold_stream = {self.state.hmap[h] for h in gold_herbs if h in self.state.hmap}
                rec.oos_eval_cases += 1
                for code in pred_set & gold_stream:
                    rec.oos_herb_tp[code] += 1
                for code in pred_set - gold_stream:
                    rec.oos_herb_fp[code] += 1
                for code in gold_stream - pred_set:
                    rec.oos_herb_fn[code] += 1

            # Pairwise directional synergy / conflict ledger
            if u1 != u2:
                ps = self.ledger.pair_stats.get((u1, u2))
                if ps is None and len(self.ledger.pair_stats) < self.ledger.max_pair_records:
                    ps = PairInteractionStats()
                    self.ledger.pair_stats[(u1, u2)] = ps
                if ps is not None:
                    ps.count += 1
                    ps.delta_sum += sh["delta_b_given_a"]
                    ps.interaction_sum += sh["interaction"]
                    if sh["delta_b_given_a"] > self.cfg.deadband_eps:
                        ps.pos_count += 1
                        self.ledger.total_synergies_logged += 1
                    elif sh["delta_b_given_a"] < -self.cfg.deadband_eps:
                        ps.neg_count += 1
                        self.ledger.total_conflicts_logged += 1
            self.ledger.total_replayed += 1

    def advance_to(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        target_n: int,
        *,
        replay_counterfactual: bool = True,
        flush: bool = True,
    ) -> dict[str, Any]:
        """Advance prefix strictly through train_rows[:target_n] with optional counterfactual replay."""
        cur = len(self.state.herbs)
        if target_n < cur:
            raise ValueError(f"cannot rewind stream from {cur} to {target_n}")
        if any(r.get("split") != "train" for r in train_rows[cur:target_n]):
            raise ValueError("ArchSkillV4Stream accepts train split only")

        # Cold-start bootstrap up to n0
        if cur < self.n0 and target_n > cur:
            init_end = min(target_n, self.n0)
            for r in train_rows[cur:init_end]:
                self.state.observe(str(r["text"]), tuple(r["herbs"]), "train")
            self.state.flush_pool()
            self._sync_lineage()
            for c in self.state.cards:
                rec = self.ledger.get(int(c.uid))
                if rec.created_at is None:
                    rec.origin = "initial"
                    rec.created_at = len(self.state.herbs)
            cur = init_end

        block = max(1, int(self.cfg.replay_block))
        while cur < target_n:
            end = min(target_n, cur + block)
            batch = train_rows[cur:end]
            if replay_counterfactual and self.state.cards:
                self._replay_unseen_block(batch)
            for r in batch:
                self.state.observe(str(r["text"]), tuple(r["herbs"]), "train")
            self._sync_lineage()
            cur = end

        if flush:
            self.state.flush_pool()
            self._sync_lineage()
        return self.state.audit()

    def compile_for_queries(self, query_texts: Sequence[str]) -> tuple[Node, CompiledV4Router]:
        """Compile current prefix library to a case-free router and project queries."""
        node = self.node_cache.build(list(query_texts))
        router = compile_v4_router(node, self.state.cards, self.cfg)
        self._last_router = router
        return node, router

    def prequential_metrics(self) -> dict[str, float]:
        n = self.prequential_sums["n"]
        if n <= 0:
            return {"n_oos": 0, "nc_f1@15": 0.0, "f1@15": 0.0, "p@5": 0.0}
        return {
            "n_oos": int(n),
            "nc_f1@15": round(100.0 * self.prequential_sums["nc_f1"] / n, 4),
            "f1@15": round(100.0 * self.prequential_sums["f1"] / n, 4),
            "p@5": round(100.0 * self.prequential_sums["p5"] / n, 4),
        }

    def export_readable_growth_ledgers(
        self,
        *,
        limit: int = 12,
        deidentify: bool = False,
    ) -> list[dict[str, Any]]:
        """Export human-readable per-skill growth records combined with dual-manifold cues."""
        inv_lex = {idx: tok for tok, idx in self.state.lex.items()}
        active_uids = [int(c.uid) for c in self.state.cards]
        uid_to_pos = {u: i for i, u in enumerate(active_uids)}
        records = self.ledger.synthesize_rule_reflections(
            active_uids,
            inv_lex=inv_lex,
            hvocab=self.state.hvocab,
        )
        records.sort(key=lambda r: (-int(r.get("usage_count", 0)), int(r.get("uid", 0))))
        records = records[: int(limit)]
        router = self._last_router
        if router is not None and router.uids == active_uids:
            for item in records:
                pos = uid_to_pos.get(int(item["uid"]))
                if pos is not None:
                    cues = router.card_discriminative_cues(pos, top_n=8, deidentify=deidentify)
                    item["dual_manifold_inclusion_cues"] = cues["inclusion_cues"]
                    item["dual_manifold_exclusion_cues"] = cues["exclusion_cues"]
        return records

    def to_config_dict(self) -> dict[str, Any]:
        return {"v4_cfg": asdict(self.cfg), "policy": asdict(self.policy), "n0": self.n0}
