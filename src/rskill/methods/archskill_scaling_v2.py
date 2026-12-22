"""S1.5 / S1.6 zero-API incremental skill-card evolution and dual-space routing.

Strictly isolated from S1 (`archskill_scaling.py`). All state updates accept
training cases only, conserve training-prefix membership with zero permanent
discard middle-band, and expose the exact `Online` snapshot attributes so S1's
`Node` evaluator produces bit-for-bit comparable metrics.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import math
from time import perf_counter_ns

import numpy as np
from scipy import sparse

from archskill_scaling import SEED, csr, kmeans, list15, rank, terms, unit, weighted_votes


@dataclass(frozen=True)
class PolicyV2:
    pool_batch: int = 24
    pool_min: int = 5
    pool_cohesion: float = 0.31
    split_min_card: int = 24
    split_every: int = 12
    split_min_child: int = 8
    split_gain: float = 0.025
    split_child_y_cos: float = 0.85
    sublinear_ratio: float = 0.75
    refine_drift: float = 0.35
    refine_wait: int = 8
    refine_growth: float = 1.35
    tau_floor: float = 0.18
    tau_quantile: float = 0.20
    seed: int = SEED


def _top_herbs(counts: Counter[str], n: int = 15) -> list[str]:
    return sorted(counts, key=lambda h: (-counts[h], h))[:n]


def _jaccard(a, b) -> float:
    aa, bb = set(a), set(b)
    return len(aa & bb) / max(1, len(aa | bb))


def _mean_pair_cos(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 1.0
    # Average off-diagonal cosine of unit rows = (||sum(x)||^2 - n) / (n*(n-1)).
    s = x.sum(axis=0)
    return float((float(np.dot(s, s)) - n) / (n * (n - 1)))


def _hashed_symptoms(text: str, dim: int = 256) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float32)
    for token in terms(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        ix = int.from_bytes(digest, "little") % dim
        out[ix] += 1.0
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 0 else out


class CardV2:
    """Card compatible with S1 `Node` (`ids`, `x`, `y`, `uid`)."""

    def __init__(self, uid: int, policy: PolicyV2):
        self.uid = uid
        self.ids: list[int] = []
        self.x: Counter[int] = Counter()
        self.y: Counter[str] = Counter()
        self.refreshed_top: list[str] = []
        self.refreshed: int = 0
        self.next_split: int = policy.split_min_card
        # Lightweight online stats for residual-gated (S1.6) mode.
        self.sym_sum: np.ndarray = np.zeros(256, dtype=np.float32)
        self.res_sum: float = 0.0
        self.res_count: int = 0
        self.route_miss: int = 0

    def add_case(self, stream: "IncrementalV2", i: int) -> None:
        self.ids.append(i)
        self.x.update(stream.features[i])
        self.y.update(stream.herbs[i])
        if stream.track_online_routing:
            self.sym_sum += stream.sym_vecs[i]

    def refresh(self, backbone: int = 8) -> None:
        self.refreshed_top = _top_herbs(self.y, backbone)
        self.refreshed = len(self.ids)


class IncrementalV2:
    """Prefix-only incremental prototype library with zero discard black hole.

    Variants:
    - `v2A`: Pure Y-IDF assignment, cohesive seed-ball pool Add, and Y-IDF Split.
    - `v2B`: Same Y-IDF assignment & Add; Split uses joint [Y-IDF, hashed symptoms].
    - `resgate`: Closed-loop residual-gated Add/Split (S1.6): tracks label-blind
      online symptom-routing residual and gates Split/Add on inference error.
    """

    def __init__(
        self,
        n0: int,
        arm: str = "v2A",
        k: int = 30,
        policy: PolicyV2 = PolicyV2(),
    ):
        if arm not in ("v2A", "v2B", "resgate_A", "resgate_B"):
            raise ValueError(f"unsupported arm: {arm}")
        self.n0 = int(n0)
        self.arm = arm
        self.k = int(k)
        self.p = policy
        self.track_online_routing = arm.startswith("resgate")
        self.use_text_split = arm in ("v2B", "resgate_B")

        # S1 `Node`-compatible fields:
        self.lex: dict[str, int] = {}
        self.hmap: dict[str, int] = {}
        self.hvocab: list[str] = []
        self.features: list[tuple[int, ...]] = []
        self.herbs: list[tuple[str, ...]] = []
        self.herb_codes: list[tuple[int, ...]] = []
        self.texts: list[str] = []
        self.sym_vecs: list[np.ndarray] = []

        self.df: list[int] = []
        self.cards: list[CardV2] = []
        self.pool: list[int] = []
        self.events: list[dict] = []
        self.tau_assign: float | None = None
        self.tau_residual: float | None = None
        self.uid: int = 0
        self.initializations: int = 0
        self.pool_since_check: int = 0
        self.last_counts: Counter[str] = Counter()

        # Dense per-card raw herb count matrix `(C, V_Y_cap)` for fast O(C*V) Y-IDF scoring.
        self._vcap: int = 256
        self._card_y: np.ndarray = np.zeros((0, self._vcap), dtype=np.float32)

    def _ensure_vcap(self, v: int) -> None:
        if v <= self._vcap:
            return
        new_cap = self._vcap
        while new_cap < v:
            new_cap *= 2
        if self._card_y.shape[0] > 0:
            expanded = np.zeros((self._card_y.shape[0], new_cap), dtype=np.float32)
            expanded[:, :self._vcap] = self._card_y
            self._card_y = expanded
        else:
            self._card_y = np.zeros((0, new_cap), dtype=np.float32)
        self._vcap = new_cap

    def _idf_vec(self) -> np.ndarray:
        n = max(1, len(self.herbs))
        df_arr = np.asarray(self.df, dtype=np.float32)
        return np.log((n + 1.0) / (1.0 + df_arr)) + 1.0

    def _card_row_vec(self, card: CardV2) -> np.ndarray:
        row = np.zeros(self._vcap, dtype=np.float32)
        for h, cnt in card.y.items():
            row[self.hmap[h]] = float(cnt)
        return row

    def _rebuild_card_matrix(self) -> None:
        v = len(self.df)
        self._ensure_vcap(v)
        if not self.cards:
            self._card_y = np.zeros((0, self._vcap), dtype=np.float32)
            return
        mat = np.zeros((len(self.cards), self._vcap), dtype=np.float32)
        for row_idx, c in enumerate(self.cards):
            for h, cnt in c.y.items():
                mat[row_idx, self.hmap[h]] = float(cnt)
        self._card_y = mat

    def _new_card(self, ids: list[int]) -> CardV2:
        card = CardV2(self.uid, self.p)
        self.uid += 1
        for i in ids:
            card.add_case(self, i)
        card.refresh(8)
        card.next_split = max(self.p.split_min_card, len(ids) + self.p.split_every)
        if len(ids) >= self.p.split_min_card:
            # Allow checking split after split_every new arrivals if born already large.
            card.next_split = len(ids) + self.p.split_every
        return card

    def _rows_y_idf(self, ids: list[int], idf: np.ndarray) -> np.ndarray:
        v = len(idf)
        mat = np.zeros((len(ids), v), dtype=np.float32)
        for a, i in enumerate(ids):
            for code in self.herb_codes[i]:
                mat[a, code] = idf[code]
        return unit(mat)

    def _case_to_card_sims(self, i: int, idf: np.ndarray) -> np.ndarray:
        if not self.cards:
            return np.zeros(0, dtype=np.float32)
        v = len(idf)
        codes = self.herb_codes[i]
        if not codes:
            return np.zeros(len(self.cards), dtype=np.float32)
        q_w = idf[list(codes)]
        q_norm = float(np.linalg.norm(q_w))
        if q_norm <= 0:
            return np.zeros(len(self.cards), dtype=np.float32)
        weighted = self._card_y[:, :v] * idf[None, :]
        c_norms = np.maximum(np.linalg.norm(weighted, axis=1), 1e-8)
        dots = (weighted[:, list(codes)] @ q_w)
        return (dots / (c_norms * q_norm)).astype(np.float32, copy=False)

    def _online_route_residual(self, i: int) -> tuple[float, list[int]]:
        """Label-blind online Top-2 symptom routing and prefix-core NC-F1 residual."""
        if not self.cards:
            return 1.0, []
        sv = self.sym_vecs[i]
        centers = np.vstack([c.sym_sum for c in self.cards])
        cn = np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
        sims = (centers / cn) @ sv
        top2 = np.argsort(-sims, kind="stable")[:2].tolist()
        votes: Counter[str] = Counter()
        for idx in top2:
            w = max(0.0001, float(sims[idx]))
            c = self.cards[idx]
            sz = max(1, len(c.ids))
            for h, cnt in c.y.items():
                votes[h] += w * (cnt / sz)
        pred = set(_top_herbs(votes, 15))
        # Prefix-only resident core herbs up to i-1 (40% rule, zero future leakage).
        n_prev = max(1, i)
        core_thr = 0.4 * n_prev
        gold = set(self.herbs[i])
        p_nc = {h for h in pred if (self.df[self.hmap[h]] if h in self.hmap else 0) < core_thr}
        g_nc = {h for h in gold if (self.df[self.hmap[h]] if h in self.hmap else 0) < core_thr}
        den = len(p_nc) + len(g_nc)
        nc_f1 = (2.0 * len(p_nc & g_nc) / den) if den else 1.0
        return 1.0 - nc_f1, top2

    def _pool_rematch(self, new_card_positions: list[int]) -> int:
        if not self.pool or not new_card_positions or self.tau_assign is None:
            return 0
        idf = self._idf_vec()
        v = len(idf)
        sub_mat = self._card_y[new_card_positions, :v] * idf[None, :]
        sub_centers = unit(sub_mat)
        z_pool = self._rows_y_idf(self.pool, idf)
        sims = z_pool @ sub_centers.T
        best_local = sims.argmax(axis=1)
        best_val = sims[np.arange(len(self.pool)), best_local]
        tau = float(self.tau_assign)

        rematched = 0
        still: list[int] = []
        for idx_in_pool, case_idx in enumerate(self.pool):
            if float(best_val[idx_in_pool]) >= tau:
                card_pos = new_card_positions[int(best_local[idx_in_pool])]
                card = self.cards[card_pos]
                card.add_case(self, case_idx)
                for code in self.herb_codes[case_idx]:
                    self._card_y[card_pos, code] += 1.0
                rematched += 1
            else:
                still.append(case_idx)
        self.pool = still
        if rematched:
            self.events.append({"n": len(self.herbs), "op": "rematch", "count": rematched})
        return rematched

    def _maybe_split(self, pos: int) -> list[int] | None:
        p = self.p
        card = self.cards[pos]
        # Sublinear scale-aware minimum split size: grows gently with mean card load N/C
        # so single-doctor streams reach ~60-75 cards while 18k streams stay sublinear (~250-350).
        mean_load = len(self.herbs) / max(1, len(self.cards))
        eff_min_card = max(p.split_min_card, int(p.sublinear_ratio * mean_load))
        if len(card.ids) < max(eff_min_card, card.next_split):
            return None
        card.next_split = len(card.ids) + max(p.split_every, int(0.25 * eff_min_card))

        # Residual-gated S1.6: skip splitting already well-predicted cards.
        if self.track_online_routing and card.res_count >= 4 and self.tau_residual is not None:
            mean_res = card.res_sum / card.res_count
            if mean_res < float(self.tau_residual):
                return None

        members = list(card.ids)
        if len(members) < 2 * p.split_min_child:
            return None
        idf = self._idf_vec()
        z_mem = self._rows_y_idf(members, idf)
        if self.use_text_split:
            sym = np.vstack([self.sym_vecs[i] if self.sym_vecs else _hashed_symptoms(self.texts[i])
                             for i in members])
            feat = unit(np.concatenate([z_mem, sym], axis=1))
        else:
            feat = z_mem

        labels, _ = kmeans(feat, 2, seed=p.seed + card.uid + len(self.herbs), rounds=10)
        sizes = np.bincount(labels, minlength=2)
        if int(sizes.min()) < p.split_min_child:
            return None

        parent_coh = _mean_pair_cos(z_mem)
        idx0 = np.flatnonzero(labels == 0)
        idx1 = np.flatnonzero(labels == 1)
        child_coh = (len(idx0) * _mean_pair_cos(z_mem[idx0]) + len(idx1) * _mean_pair_cos(z_mem[idx1])) / len(members)
        gain = child_coh - parent_coh
        if gain <= p.split_gain:
            return None

        mem0 = [members[int(j)] for j in idx0]
        mem1 = [members[int(j)] for j in idx1]
        p0 = z_mem[idx0].sum(axis=0)
        p1 = z_mem[idx1].sum(axis=0)
        n0_p = float(np.linalg.norm(p0))
        n1_p = float(np.linalg.norm(p1))
        child_y_cos = float(np.dot(p0, p1) / max(1e-8, n0_p * n1_p))
        if child_y_cos >= p.split_child_y_cos:
            return None

        c0 = self._new_card(mem0)
        c1 = self._new_card(mem1)
        self.cards[pos:pos + 1] = [c0, c1]
        # Update card matrix cleanly (replace 1 row with 2 rows).
        row0 = self._card_row_vec(c0)[None, :]
        row1 = self._card_row_vec(c1)[None, :]
        self._card_y = np.vstack([self._card_y[:pos], row0, row1, self._card_y[pos + 1:]])
        self.events.append({
            "n": len(self.herbs),
            "op": "split",
            "parent": card.uid,
            "children": [c0.uid, c1.uid],
            "members": [mem0, mem1],
            "sizes": [len(mem0), len(mem1)],
            "parent_cohesion": round(parent_coh, 4),
            "child_cohesion": round(child_coh, 4),
            "gain": round(gain, 4),
            "child_y_cos": round(child_y_cos, 4),
        })
        return [pos, pos + 1]

    def _cluster_pool(self) -> list[int]:
        """Deterministic cohesive seed-ball discovery inside the novelty pool."""
        p = self.p
        self.pool_since_check = 0
        if len(self.pool) < p.pool_min or self.tau_assign is None:
            return []
        idf = self._idf_vec()
        z_pool = self._rows_y_idf(self.pool, idf)
        tau_ball = max(float(self.tau_assign), p.pool_cohesion)

        m = len(self.pool)
        active = np.ones(m, dtype=bool)
        # Bound pairwise work cleanly for huge pools while always covering recent arrivals.
        if m <= 1200:
            seed_indices = np.arange(m, dtype=np.int32)
        else:
            stride = max(1, (m - 512) // 512)
            seed_indices = np.unique(np.concatenate([
                np.arange(0, m - 512, stride, dtype=np.int32),
                np.arange(m - 512, m, dtype=np.int32),
            ]))
        sims = z_pool[seed_indices] @ z_pool.T  # shape: (n_seeds, m)

        promoted_positions: list[int] = []
        new_rows: list[np.ndarray] = []
        while True:
            # Find active seed with largest active cohesive ball.
            mask_mat = (sims >= tau_ball) & active[None, :]
            active_seeds = active[seed_indices]
            deg = np.where(active_seeds, mask_mat.sum(axis=1), 0)
            best_s = int(np.argmax(deg))
            if int(deg[best_s]) < p.pool_min:
                break
            local_idx = np.flatnonzero(mask_mat[best_s])
            coh = _mean_pair_cos(z_pool[local_idx])
            if coh < p.pool_cohesion:
                # Trim to tightest top-m_min core around seed and re-check once.
                seed_sims = sims[best_s, local_idx]
                top_k = local_idx[np.argsort(-seed_sims, kind="stable")[:p.pool_min]]
                coh = _mean_pair_cos(z_pool[top_k])
                if coh < p.pool_cohesion:
                    # Exclude this seed from retrying in this pass.
                    sims[best_s, :] = -1.0
                    continue
                local_idx = top_k

            ids = [self.pool[int(j)] for j in local_idx]
            card = self._new_card(ids)
            pos = len(self.cards)
            self.cards.append(card)
            promoted_positions.append(pos)
            new_rows.append(self._card_row_vec(card))
            active[local_idx] = False
            self.events.append({
                "n": len(self.herbs),
                "op": "add",
                "uid": card.uid,
                "members": ids,
                "size": len(ids),
                "cohesion": round(coh, 4),
            })

        if promoted_positions:
            self.pool = [self.pool[j] for j in range(m) if active[j]]
            self._card_y = np.vstack([self._card_y, np.vstack(new_rows)])
            self._pool_rematch(promoted_positions)
        return promoted_positions

    def flush_pool(self) -> None:
        """Check pool for promotable cohesive clusters before a checkpoint."""
        if len(self.pool) >= self.p.pool_min and self.tau_assign is not None:
            self._cluster_pool()

    def observe(self, text: str, herbs, split: str = "train") -> None:
        if split != "train":
            raise ValueError("IncrementalV2 accepts training cases only")
        if type(text) is not str:
            raise TypeError("clinical text must be a plain string")

        i = len(self.herbs)
        hs = tuple(sorted(set(herbs)))
        self.texts.append(text)
        self.herbs.append(hs)
        self.features.append(tuple(self.lex.setdefault(t, len(self.lex)) for t in terms(text)))
        if self.track_online_routing or self.use_text_split:
            self.sym_vecs.append(_hashed_symptoms(text))

        # Evaluate label-blind online residual BEFORE updating prefix df/cards (zero leakage).
        residual = 1.0
        routed_top2: list[int] = []
        if self.track_online_routing and self.initializations > 0:
            residual, routed_top2 = self._online_route_residual(i)

        codes = []
        for h in hs:
            code = self.hmap.get(h)
            if code is None:
                code = len(self.hvocab)
                self.hmap[h] = code
                self.hvocab.append(h)
                self.df.append(0)
            self.df[code] += 1
            codes.append(code)
        self.herb_codes.append(tuple(codes))
        self._ensure_vcap(len(self.df))

        n = len(self.herbs)
        if n < self.n0:
            return
        if n == self.n0:
            idf = self._idf_vec()
            z = self._rows_y_idf(list(range(n)), idf)
            labels, centers = kmeans(z, self.k, seed=self.p.seed, rounds=12)
            self.cards = [self._new_card(np.flatnonzero(labels == j).tolist()) for j in range(self.k)]
            self._rebuild_card_matrix()
            # Unbiased Leave-One-Out (LOO) within-card cosine at N0 so small initial
            # clusters (e.g., N0=100, k=30 -> ~3 cases/card) do not suffer self-inclusion inflation.
            loo_sims: list[float] = []
            for c in self.cards:
                if len(c.ids) < 2:
                    continue
                zc = z[c.ids]
                tot = zc.sum(axis=0)
                for row_v in zc:
                    other = tot - row_v
                    onorm = float(np.linalg.norm(other))
                    if onorm > 1e-8:
                        loo_sims.append(float(np.dot(row_v, other) / onorm))
            if loo_sims:
                self.tau_assign = max(self.p.tau_floor, float(np.quantile(loo_sims, self.p.tau_quantile)))
            else:
                self.tau_assign = self.p.tau_floor
            if self.track_online_routing:
                # Calibrate residual gate from N0 training prefix using leave-one-card-center proxy.
                n_core = 0.4 * n
                init_res = []
                all_c = np.vstack([c.sym_sum for c in self.cards])
                all_cn = np.maximum(np.linalg.norm(all_c, axis=1, keepdims=True), 1e-8)
                norm_c = all_c / all_cn
                for idx in range(n):
                    s = norm_c @ self.sym_vecs[idx]
                    t2 = np.argsort(-s, kind="stable")[:2]
                    votes: Counter[str] = Counter()
                    for cidx in t2:
                        w = max(0.0001, float(s[cidx]))
                        cc = self.cards[int(cidx)]
                        sz = max(1, len(cc.ids))
                        for hh, cnt in cc.y.items():
                            votes[hh] += w * (cnt / sz)
                    pred = set(_top_herbs(votes, 15))
                    gold = set(self.herbs[idx])
                    p_nc = {h for h in pred if self.df[self.hmap[h]] < n_core}
                    g_nc = {h for h in gold if self.df[self.hmap[h]] < n_core}
                    den = len(p_nc) + len(g_nc)
                    init_res.append(1.0 - (2.0 * len(p_nc & g_nc) / den if den else 1.0))
                self.tau_residual = float(np.quantile(init_res, 0.50))
            self.initializations = 1
            self.events.append({
                "n": self.n0,
                "op": "init",
                "cards": self.k,
                "tau_assign": round(float(self.tau_assign), 4),
                "tau_residual": round(float(self.tau_residual), 4) if self.tau_residual is not None else None,
            })
            return

        idf = self._idf_vec()
        sims = self._case_to_card_sims(i, idf)
        best_pos = int(np.argmax(sims)) if len(sims) else -1
        best_sim = float(sims[best_pos]) if best_pos >= 0 else 0.0

        # Residual-gated S1.6: if routed prediction already succeeds strongly,
        # avoid sending a borderline case to the novelty pool.
        assign_hit = best_pos >= 0 and best_sim >= float(self.tau_assign)
        if (not assign_hit) and self.track_online_routing and routed_top2 and self.tau_residual is not None:
            if residual <= 0.6 * float(self.tau_residual):
                best_pos = routed_top2[0]
                assign_hit = True

        if assign_hit:
            card = self.cards[best_pos]
            card.add_case(self, i)
            for code in self.herb_codes[i]:
                self._card_y[best_pos, code] += 1.0
            if self.track_online_routing:
                card.res_sum += residual
                card.res_count += 1
                if best_pos not in routed_top2:
                    card.route_miss += 1
            children_pos = self._maybe_split(best_pos)
            if children_pos is not None:
                self._pool_rematch(children_pos)
            else:
                cur_top = _top_herbs(card.y, 8)
                drift = 1.0 - _jaccard(card.refreshed_top, cur_top)
                min_n_for_refine = max(card.refreshed + self.p.refine_wait, int(math.ceil(card.refreshed * self.p.refine_growth)))
                if drift > self.p.refine_drift and len(card.ids) >= min_n_for_refine:
                    card.refresh(8)
                    self.events.append({
                        "n": n,
                        "op": "refine",
                        "uid": card.uid,
                        "backbone_drift": round(drift, 4),
                    })
        else:
            self.pool.append(i)
            self.pool_since_check += 1
            if self.pool_since_check >= self.p.pool_batch:
                self._cluster_pool()

    def audit(self) -> dict:
        n = len(self.herbs)
        covered = [j for c in self.cards for j in c.ids]
        if len(covered) != len(set(covered)) or (set(covered) & set(self.pool)) or (set(covered) | set(self.pool) != set(range(n))):
            raise ValueError("membership conservation violated")
        counts = Counter(e["op"] for e in self.events)
        adds = counts["add"]
        splits = counts["split"]
        refines = counts["refine"]
        if self.initializations != 1 or len(self.cards) != self.k + adds + splits:
            raise ValueError("card/induction accounting mismatch")
        now = Counter(
            add_llm_trigger=adds,
            split_events=splits,
            split_llm_trigger=splits * 2,
            refine_refresh=refines,
            refine_llm_trigger=refines,
        )
        now["updates"] = now["add_llm_trigger"] + now["split_llm_trigger"] + now["refine_refresh"]
        stage = {k: v - self.last_counts[k] for k, v in now.items()}
        self.last_counts = now
        return {
            "arm": self.arm,
            "init": self.k,
            "cumulative": dict(now),
            "stage": stage,
            "including_init": self.k + now["updates"],
            "n_cards": len(self.cards),
            "pool": len(self.pool),
            "middle": 0,
            "unassigned": len(self.pool),
            "unassigned_fraction": len(self.pool) / max(1, n),
            "tau_assign": self.tau_assign,
            "tau_residual": self.tau_residual,
            "per_case_reference": n,
            "membership_conserved": True,
        }


# ---------------------------------------------------------------------------
# S1.6 Dual Contrastive Boundary Routers (O(C) card-only memory, zero raw cases)
# ---------------------------------------------------------------------------

def _card_x_y_matrices(node, cards):
    """Build card-level normalized symptom matrix M_X (sparse) and Y-IDF matrix M_Y (dense)."""
    cx = csr([c.x for c in cards], len(node.words))
    cy_raw = csr([Counter({node.code[h]: v for h, v in c.y.items()}) for c in cards], len(node.vocab)).toarray()
    sizes = np.array([len(c.ids) for c in cards], dtype=np.float32)

    # Standard case-level TF-IDF centroids (same as S1 router_centroid)
    m_x = unit(cx.multiply(node.idf))

    # Card-level Y-IDF prototypes M_Y (unit-normalized)
    df_y = np.asarray(node.y.sum(axis=0)).ravel().astype(np.float32)
    idf_y = np.log((1.0 + node.n) / (1.0 + df_y)) + 1.0
    m_y = unit(cy_raw * idf_y[None, :])

    # Card-level top-30 displayed herb probability matrix (exact same S1 budget!)
    probs = cy_raw / np.maximum(sizes[:, None], 1.0)
    cand = rank(probs, 30)
    top30 = np.zeros_like(probs)
    np.put_along_axis(top30, cand, np.take_along_axis(probs, cand, 1), 1)
    return cx, cy_raw, sizes, m_x, m_y, top30


def _card_x_y_from_labels(node, labels: np.ndarray, k: int):
    """Same card-level M_X, M_Y, top30 for batch KMeans partition."""
    from archskill_scaling import combine
    agg = combine(labels, k)
    cx = (agg @ node.x).tocsr()
    cy_raw = (agg @ node.y).toarray()
    sizes = np.bincount(labels, minlength=k).astype(np.float32)

    m_x = unit(cx.multiply(node.idf))
    df_y = np.asarray(node.y.sum(axis=0)).ravel().astype(np.float32)
    idf_y = np.log((1.0 + node.n) / (1.0 + df_y)) + 1.0
    m_y = unit(cy_raw * idf_y[None, :])

    probs = cy_raw / np.maximum(sizes[:, None], 1.0)
    cand = rank(probs, 30)
    top30 = np.zeros_like(probs)
    np.put_along_axis(top30, cand, np.take_along_axis(probs, cand, 1), 1)
    return cx, cy_raw, sizes, m_x, m_y, top30


def dual_route_eval(
    q_sparse,
    m_x,
    m_y,
    top30,
    mode: str,
    *,
    gamma: float = 0.5,
    lam: float = 0.5,
    neg_k: int = 5,
    cx_sparse=None,
    q_raw_sparse=None,
    sizes: np.ndarray | None = None,
    sub_m_x=None,
    sub_owner: np.ndarray | None = None,
):
    """Evaluate label-blind Top-2 routing using O(C) card-only geometry.

    Modes:
    - `centroid`: baseline s(q) = M_X q
    - `centered_centroid`: boilerplate-centered centroids H M_X q
    - `contrastive_margin`: local top-K X-close/Y-far hard-negative subtraction
    - `gram_whiten`: s(q) = norm((G_X + gamma I)^{-1}) (M_X q)
    - `dual_kernel`: s(q) = S_Y (G_X + gamma I)^{-1} (M_X q)
    - `dual_kernel_cos`: cosine-normalized dual_kernel
    - `dual_sharp`: sharpened manifold kernel S_Y^2 (G_X + gamma I)^{-1} (M_X q)
    - `dual_eb`: empirical-Bayes support-weighted S_Y^2 (G_X + gamma * diag(w_bar/w))^{-1} (M_X q)
    - `card_idf_dual`: card-level inter-card IDF + dual_kernel_cos
    - `subproto_dual`: Many-to-One (K_X<=2 sub-centroids per card) + dual_kernel/dual_sharp
    """
    c = m_x.shape[0]
    use_sub = mode in ("subproto_centroid", "subproto_dual", "subproto_sharp", "eb_damr_4", "eb_damr_4_raw")
    if use_sub:
        if sub_m_x is None or sub_owner is None:
            raise ValueError(f"{mode} requires sub_m_x and sub_owner")
        m_x_eff = sub_m_x
        q_eff = q_sparse
        m_y_eff = m_y[sub_owner]
    elif mode == "card_idf_dual":
        if cx_sparse is None or q_raw_sparse is None:
            raise ValueError("card_idf_dual requires cx_sparse and q_raw_sparse")
        card_df = np.asarray((cx_sparse > 0).sum(axis=0)).ravel().astype(np.float32)
        card_idf = np.log((c + 1.0) / (1.0 + card_df)) + 1.0
        m_x_eff = unit(cx_sparse.multiply(card_idf))
        q_eff = unit(q_raw_sparse.multiply(card_idf))
        m_y_eff = m_y
    else:
        m_x_eff = m_x
        q_eff = q_sparse
        m_y_eff = m_y

    m_dim = m_x_eff.shape[0]
    m_x_t = m_x_eff.T.tocsr()
    g_x = (m_x_eff @ m_x_t).toarray().astype(np.float64)
    s_y = (m_y_eff @ m_y_eff.T).astype(np.float64)

    if mode in ("centroid", "subproto_centroid"):
        op = None
    elif mode == "centered_centroid":
        h_mat = np.eye(m_dim, dtype=np.float64) - np.full((m_dim, m_dim), 1.0 / max(1, m_dim), dtype=np.float64)
        norms = np.sqrt(np.maximum(np.sum((h_mat @ g_x) * h_mat, axis=1), 1e-12))
        op = (h_mat / norms[:, None]).astype(np.float64)
    elif mode == "gram_whiten":
        inv = np.linalg.solve(g_x + gamma * np.eye(m_dim, dtype=np.float64), np.eye(m_dim, dtype=np.float64))
        row_norms = np.sqrt(np.maximum(np.sum((inv @ g_x) * inv, axis=1), 1e-12))
        op = (inv / row_norms[:, None]).astype(np.float64)
    elif mode in ("dual_kernel", "subproto_dual"):
        op = np.linalg.solve(g_x + gamma * np.eye(m_dim, dtype=np.float64), s_y.T).T.astype(np.float64)
    elif mode in ("dual_sharp", "subproto_sharp"):
        s_y2 = np.square(np.maximum(0.0, s_y))
        op = np.linalg.solve(g_x + gamma * np.eye(m_dim, dtype=np.float64), s_y2.T).T.astype(np.float64)
    elif mode in ("eb_damr_1", "eb_damr_4", "eb_damr_4_raw"):
        # Empirical-Bayes Dual Action-Manifold RKHS Routing (EB-DAMR):
        # Zero-parameter Excess-Affinity Kernel S_Y_tilde = clip((S_Y - s_bar)/(1 - s_bar), 0, 1)
        # + Empirical-Bayes support shrinkage Gamma = gamma * diag(w_bar / sqrt(n_m)).
        if mode == "eb_damr_4_raw":
            s_y_eff = np.maximum(0.0, s_y)
        else:
            card_sy = (m_y @ m_y.T).astype(np.float64)
            off_mask = ~np.eye(c, dtype=bool)
            s_bar = float(card_sy[off_mask].mean()) if c > 1 else 0.0
            s_y_eff = np.clip((s_y - s_bar) / max(1e-6, 1.0 - s_bar), 0.0, 1.0)
        if sizes is not None and len(sizes) == m_dim:
            w = np.sqrt(np.maximum(sizes.astype(np.float64), 1.0))
            reg = gamma * (float(np.mean(w)) / w)
        else:
            reg = np.full(m_dim, gamma, dtype=np.float64)
        op = np.linalg.solve(g_x + np.diag(reg), s_y_eff.T).T.astype(np.float64)
    elif mode == "dual_eb":
        s_y2 = np.square(np.maximum(0.0, s_y))
        if sizes is not None and len(sizes) == m_dim:
            w = np.sqrt(np.maximum(sizes.astype(np.float64), 1.0))
            reg = gamma * (float(np.mean(w)) / w)
        else:
            reg = np.full(m_dim, gamma, dtype=np.float64)
        op = np.linalg.solve(g_x + np.diag(reg), s_y2.T).T.astype(np.float64)
    elif mode in ("dual_kernel_cos", "card_idf_dual"):
        t_mat = np.linalg.solve(g_x + gamma * np.eye(m_dim, dtype=np.float64), s_y.T).T
        row_norms = np.sqrt(np.maximum(np.sum((t_mat @ g_x) * t_mat, axis=1), 1e-12))
        op = (t_mat / row_norms[:, None]).astype(np.float64)
    elif mode == "contrastive_margin":
        conflict = np.maximum(0.0, g_x) * np.maximum(0.0, 1.0 - s_y)
        np.fill_diagonal(conflict, 0.0)
        k_eff = min(neg_k, max(0, m_dim - 1))
        w_neg = np.zeros((m_dim, m_dim), dtype=np.float64)
        if k_eff > 0:
            nbrs = np.argsort(-conflict, axis=1, kind="stable")[:, :k_eff]
            vals = np.take_along_axis(conflict, nbrs, axis=1)
            row_sum = np.maximum(vals.sum(axis=1, keepdims=True), 1e-12)
            weights = np.where(vals > 0, vals / row_sum, 0.0)
            np.put_along_axis(w_neg, nbrs, weights, axis=1)
        a_mat = np.eye(m_dim, dtype=np.float64) - lam * w_neg
        norms = np.sqrt(np.maximum(np.sum((a_mat @ g_x) * a_mat, axis=1), 1e-12))
        op = (a_mat / norms[:, None]).astype(np.float64)
    else:
        raise ValueError(f"unknown router mode: {mode}")

    def score_batch(q_sub):
        base = (q_sub @ m_x_t).toarray().astype(np.float64, copy=False)
        raw_scores = base if op is None else (base @ op.T)
        if use_sub:
            # Pool sub-prototype scores back to parent skill cards via max per card.
            card_scores = np.full((raw_scores.shape[0], c), -1e9, dtype=np.float64)
            for s_idx, owner in enumerate(sub_owner):
                card_scores[:, int(owner)] = np.maximum(card_scores[:, int(owner)], raw_scores[:, s_idx])
            scores = card_scores
        else:
            scores = raw_scores
        ids = rank(scores, 2)
        vals = np.take_along_axis(scores, ids, axis=1).astype(np.float32)
        return ids, vals

    ids, vals = score_batch(q_eff)
    samples = []
    for i in range(min(65, q_eff.shape[0])):
        t0 = perf_counter_ns()
        found, fvals = score_batch(q_eff[i])
        dt_ms = (perf_counter_ns() - t0) / 1e6
        if not np.array_equal(found[0], ids[i]):
            if abs(float(fvals[0, 0]) - float(vals[i, 0])) > 1e-6 and abs(float(fvals[0, 1]) - float(vals[i, 1])) > 1e-6:
                raise ValueError("batch vs singleton routing mismatch")
        if i:
            samples.append(dt_ms)
    timing = {
        "samples": len(samples),
        "mean_ms": float(np.mean(samples)) if samples else 0.0,
        "p50_ms": float(np.median(samples)) if samples else 0.0,
        "p95_ms": float(np.percentile(samples, 95)) if samples else 0.0,
    }
    return {
        "indices": ids.tolist(),
        "pred": weighted_votes(ids, vals, top30),
        "timing": timing,
        "c": c,
        "proto": list15(top30),
    }


def build_subprototypes(
    node,
    member_lists: list[list[int]],
    *,
    max_k: int = 4,
    min_sub_size: int = 8,
):
    """Build up to `max_k` symptom sub-centroids per card (Many-to-One '异病同治' router index).

    Zero extra LLM skill cards; only stores <= max_k sparse symptom vectors per card
    and their sub-cluster sizes for Empirical-Bayes shrinkage.
    """
    rows_x = []
    owners = []
    sub_sizes = []
    for cid, mems in enumerate(member_lists):
        k_sub = min(max_k, max(1, len(mems) // (min_sub_size * 2)))
        if k_sub <= 1:
            rows_x.append(sparse.csr_matrix(node.train[mems].sum(axis=0)))
            owners.append(cid)
            sub_sizes.append(len(mems))
            continue
        sub_x = node.train[mems]
        labs, _ = kmeans(sub_x, k_sub, seed=SEED + cid, rounds=8)
        counts = np.bincount(labs, minlength=k_sub)
        if int(counts.min()) < min_sub_size:
            rows_x.append(sparse.csr_matrix(sub_x.sum(axis=0)))
            owners.append(cid)
            sub_sizes.append(len(mems))
        else:
            for g in range(k_sub):
                g_idx = np.flatnonzero(labs == g)
                rows_x.append(sparse.csr_matrix(sub_x[g_idx].sum(axis=0)))
                owners.append(cid)
                sub_sizes.append(len(g_idx))
    sub_m_x = unit(sparse.vstack(rows_x, format="csr"))
    return sub_m_x, np.asarray(owners, dtype=np.int32), np.asarray(sub_sizes, dtype=np.float64)
