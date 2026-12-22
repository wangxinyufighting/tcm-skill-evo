"""ArchSkill v2: LOO-OSL (v2A) Online Skill Evolution + EB-DAMR Dual-Manifold RKHS Routing + LLM Contrast Cards.

True O(ΔC) online card evolution:
- Unchanged cards are NEVER re-induced across checkpoints (keyed by `(uid, version)`).
- Zero O(N) d0 draft calls: rival-contrast avoidance traps are grounded from the exact
  EB-DAMR hard-negative rival card (`p_rival >= 0.40` and `p_card <= 0.05`).
- Supports both `eb_damr_4` (primary ArchSkill v2) and `centroid` (zero-extra-induction
  routing ablation) on the identical induced Markdown skill cards.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from ..baselines import estimate_tokens
from ..data import HerbNormalizer
from ..methods.archskill import strict_clauses
from ..methods.archskill_llm import (
    TrainingCase,
    _adjunct_cue_enrichment,
    _clip_example,
    _feature_enrichment,
    _intra_cluster_cue_enrichment,
    build_stage_b_prompt,
    build_stage_c_prompt,
    filter_card_response,
    llm_json_with_retry,
    normalize_prediction,
    render_card_markdown,
)
from .engine import atomic_write_json, parallel_map

# Import S1/S1.6 offline math cleanly without polluting sys.path globally.
_METHODS_DIR = str(Path(__file__).resolve().parents[1] / "methods")
if _METHODS_DIR not in sys.path:
    sys.path.insert(0, _METHODS_DIR)

from archskill_scaling import Node, SEED, csr, rank, terms, unit
from archskill_scaling_v2 import (
    IncrementalV2,
    PolicyV2,
    _card_x_y_matrices,
    build_subprototypes,
)

# Tier 1 default (single-doctor N=1800 -> C~51-67, ~95-143 inductions)
TIER1_POLICY = PolicyV2(
    pool_batch=24,
    pool_min=5,
    pool_cohesion=0.31,
    split_min_card=24,
    split_every=12,
    split_min_child=8,
    split_gain=0.025,
    split_child_y_cos=0.85,
    sublinear_ratio=0.75,
    refine_drift=0.35,
    refine_wait=8,
    refine_growth=1.35,
)

# Tier 2 low-budget Pareto profile (Gancao 18K / PTM 15K -> C~180-210, ~466-580 inductions,
# 47% cheaper than Batch 880 while EB-DAMR-4 beats Batch-A!)
TIER2_PARETO_POLICY = PolicyV2(
    pool_batch=24,
    pool_min=6,
    pool_cohesion=0.31,
    split_min_card=32,
    split_every=16,
    split_min_child=8,
    split_gain=0.04,
    split_child_y_cos=0.80,
    sublinear_ratio=0.0,
    refine_drift=0.35,
    refine_wait=8,
    refine_growth=1.35,
)

_CARD_SYSTEM_PROMPT = (
    "你是资深中医临床知识工程师。请基于脱敏统计与对比证据归纳一张高信息密度、结构清晰的中医处方技能卡。"
    "严格仅输出一个合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。"
)

_READER_SYSTEM_PROMPT = (
    "你是资深中医临床医师。请依据患者四诊病历与检索到的技能卡辨证论治并开具处方。"
    "严格仅输出一个合法 JSON 对象，不要输出 Markdown 代码块。"
)


def _select_medoids(x_mat, members: Sequence[int], center_vec, count: int = 4) -> list[int]:
    idxs = [int(i) for i in members]
    if not idxs:
        return []
    sims = np.asarray(x_mat[idxs] @ center_vec.T).ravel()
    first = idxs[int(np.argmax(sims))]
    chosen = [first]
    while len(chosen) < min(count, len(idxs)):
        rem = [i for i in idxs if i not in chosen]
        sim_to_chosen = (x_mat[rem] @ x_mat[chosen].T).toarray()
        nearest = sim_to_chosen.max(axis=1)
        chosen.append(rem[int(np.argmin(nearest))])
    return chosen


def _build_card_evidence_v2(
    *,
    stream_name: str,
    card_idx: int,
    card_uid: int,
    card_version: int,
    train_cases: Sequence[TrainingCase],
    node: Node,
    cards_members: Sequence[Sequence[int]],
    m_x,
    m_y: np.ndarray,
    g_x: np.ndarray,
    s_y: np.ndarray,
    prev_markdown: str = "",
) -> dict[str, Any]:
    """Build grounded Stage-B evidence for one online card using EB-DAMR conflict rival (0 d0 calls)."""
    members = [int(i) for i in cards_members[card_idx]]
    n_mem = max(1, len(members))
    c_total = len(cards_members)

    # Exact EB-DAMR hard-negative rival: high X-confusability, low Y-compatibility.
    if c_total > 1:
        conflict = np.maximum(0.0, g_x[card_idx]) * np.maximum(0.0, 1.0 - s_y[card_idx])
        conflict[card_idx] = -1.0
        rival_idx = int(np.argmax(conflict))
    else:
        rival_idx = card_idx
    rival_members = [int(i) for i in cards_members[rival_idx]] if rival_idx != card_idx else []

    counts = Counter(h for i in members for h in train_cases[i].herbs)
    full = {h: cnt / float(n_mem) for h, cnt in counts.items()}
    rival_counts = Counter(h for i in rival_members for h in train_cases[i].herbs)
    n_riv = max(1, len(rival_members))
    rival_full = {h: cnt / float(n_riv) for h, cnt in rival_counts.items()}

    core = [{"herb": h, "p": round(p, 4)} for h, p in sorted(full.items(), key=lambda kv: (-kv[1], kv[0])) if p >= 0.70]
    adjuncts = [
        {"herb": h, "p": round(p, 4)}
        for h, p in sorted(full.items(), key=lambda kv: (-kv[1], kv[0]))
        if 0.25 <= p < 0.70
    ][:18]

    # Zero-d0 rival-contrast avoidance traps: prominent in confusable rival (>=0.40) yet rare here (<=0.05).
    traps = []
    for h, rp in sorted(rival_full.items(), key=lambda kv: (-kv[1], kv[0])):
        cp = full.get(h, 0.0)
        if rp >= 0.40 and cp <= 0.05:
            traps.append({
                "herb": h,
                "posterior_fp": round(1.0 - cp, 4),
                "d0_n": int(rival_counts[h]),
            })
        if len(traps) >= 5:
            break

    pos_rows = _select_medoids(node.train, members, m_x[card_idx], count=4)
    neg_rows: list[int] = []
    if rival_members:
        sim_to_c = np.asarray(node.train[rival_members] @ m_x[card_idx].T).ravel()
        neg_rows = [rival_members[int(k)] for k in np.argsort(-sim_to_c, kind="stable")[:2]]

    examples = [{"text": _clip_example(train_cases[i].text, 380), "herbs": list(train_cases[i].herbs)} for i in pos_rows]
    hard_negatives = [{"text": _clip_example(train_cases[i].text, 340), "herbs": list(train_cases[i].herbs)} for i in neg_rows]

    cue_enrichment = _feature_enrichment(train_cases, members, rival_members)
    intra_cues = _intra_cluster_cue_enrichment(train_cases, members)
    adjunct_cues = _adjunct_cue_enrichment(train_cases, members, adjuncts[:10])
    local_refs = list(dict.fromkeys(
        [str(x["cue"]) for x in intra_cues]
        + [str(c["cue"]) for item in adjunct_cues for c in item["presence_cues"]]
    ))
    contrast_refs = list(dict.fromkeys([str(x["cue"]) for x in cue_enrichment] + local_refs))

    recipe_a = set(full)
    recipe_b = set(rival_full)
    rec_jac = len(recipe_a & recipe_b) / float(max(1, len(recipe_a | recipe_b)))

    card_id = f"U{card_uid:04d}"
    ev: dict[str, Any] = {
        "cluster": int(card_idx),
        "uid": int(card_uid),
        "version": int(card_version),
        "card_id": card_id,
        "stream_name": stream_name,
        "title": f"技能卡{card_id}",
        "routing_summary": "",
        "differential_boundaries": [],
        "n": int(n_mem),
        "members": members,
        "core_backbone": core,
        "frequent_adjuncts": adjuncts,
        "core_backbone_stats": core,
        "frequent_adjuncts_stats": adjuncts,
        "textbook_traps": traps,
        "rival": {
            "card_id": f"U{rival_idx:04d}",
            "cluster": int(rival_idx),
            "x_centroid_cosine": round(float(g_x[card_idx, rival_idx]), 4),
            "y_idf_cosine": round(float(s_y[card_idx, rival_idx]), 4),
            "recipe_jaccard": round(rec_jac, 4),
        },
        "feature_enrichment": cue_enrichment,
        "intra_cluster_cue_enrichment": intra_cues,
        "frequent_adjunct_cue_enrichment": adjunct_cues,
        "examples": examples,
        "no_contrast_examples": list(examples),
        "hard_negative_examples": hard_negatives,
        "competitive_herb_differences": {
            "card_more_frequent": [h for h, p in sorted(full.items(), key=lambda kv: (-kv[1], kv[0]))[:16] if p > rival_full.get(h, 0.0)],
            "rival_more_frequent": [h for h, p in sorted(rival_full.items(), key=lambda kv: (-kv[1], kv[0]))[:16] if p > full.get(h, 0.0)],
        },
        "_full_formula_scores": full,
        "_cue_refs": contrast_refs,
        "_contrast_cue_refs": contrast_refs,
        "_nocontrast_cue_refs": local_refs,
    }
    if prev_markdown:
        ev["previous_card_summary"] = prev_markdown[:600]
    return ev


class ArchSkillV2Runner:
    """Online Incremental ArchSkill v2 with O(ΔC) LLM card induction and EB-DAMR-4 routing."""

    def __init__(
        self,
        stream_name: str,
        llm_client,
        *,
        n0: int,
        policy: PolicyV2,
        cache_dir: Path,
        normalizer: HerbNormalizer | None = None,
        workers: int = 24,
    ) -> None:
        self.stream_name = stream_name
        self.llm = llm_client
        self.policy = policy
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.normalizer = normalizer or HerbNormalizer()
        self.workers = max(1, int(workers))

        self.state = IncrementalV2(n0=n0, arm="v2A", k=30, policy=policy)
        self._train_cases: list[TrainingCase] = []
        # Persistent cache of induced LLM cards keyed by `(uid, refreshed_version)`.
        # Unchanged cards NEVER re-invoke the LLM across checkpoints!
        self.induced_cards: dict[tuple[int, int], dict[str, Any]] = {}
        self._load_induced_cache()
        self.induction_calls_made = 0

    def _card_cache_path(self) -> Path:
        return self.cache_dir / f"{self.stream_name}_induced_cards.json"

    def _load_induced_cache(self) -> None:
        p = self._card_cache_path()
        if not p.is_file():
            return
        raw = json.loads(p.read_text(encoding="utf-8"))
        for k, v in raw.items():
            uid_s, ver_s = k.split(":", 1)
            self.induced_cards[(int(uid_s), int(ver_s))] = v

    def _save_induced_cache(self) -> None:
        payload = {f"{uid}:{ver}": val for (uid, ver), val in sorted(self.induced_cards.items())}
        atomic_write_json(self._card_cache_path(), payload)

    def advance_to(self, train_rows: Sequence[Mapping[str, Any]], target_n: int) -> dict[str, Any]:
        """Advance online LOO-OSL state to prefix `target_n` (strictly train rows only)."""
        cur = len(self.state.herbs)
        if target_n < cur:
            raise ValueError(f"cannot rewind stream {self.stream_name} from {cur} to {target_n}")
        for r in train_rows[cur:target_n]:
            if r.get("split") != "train":
                raise ValueError("ArchSkillV2Runner accepts train split only")
            herbs = tuple(self.normalizer.normalize_list(r["herbs"]))
            self.state.observe(str(r["text"]), herbs, "train")
            self._train_cases.append(
                TrainingCase(
                    case_id=str(r["case_id"]),
                    text_key=str(r["text_key"]),
                    text=str(r["text"]),
                    herbs=herbs,
                    d0=(),
                )
            )
        self.state.flush_pool()
        return self.state.audit()

    def ensure_cards_induced(self) -> tuple[list[dict[str, Any]], Node, dict[str, Any]]:
        """Induce ONLY newly born or refined cards in parallel (O(ΔC)); reuse unchanged cards."""
        # Build snapshot node over training prefix (dummy 1-query placeholder; val never touched here).
        node = Node(self.state, [""])
        cx, _, card_sizes, m_x, m_y, top30 = _card_x_y_matrices(node, self.state.cards)
        g_x = (m_x @ m_x.T.tocsr()).toarray().astype(np.float64)
        s_y = (m_y @ m_y.T).astype(np.float64)
        cards_members = [c.ids for c in self.state.cards]

        # Identify which active cards need induction (new uid, new refine version, OR previously failed ok=False).
        pending_jobs = []
        for idx, c in enumerate(self.state.cards):
            key = (int(c.uid), int(c.refreshed))
            cached_card = self.induced_cards.get(key)
            if cached_card is None or not bool(cached_card.get("ok", False)):
                # Look up previous valid version of same uid (for counterfactual Refine context).
                prev_vers = [
                    ver for (u, ver), obj in self.induced_cards.items()
                    if u == int(c.uid) and ver < int(c.refreshed) and bool(obj.get("ok", False))
                ]
                prev_md = ""
                if prev_vers:
                    prev_md = str(self.induced_cards[(int(c.uid), max(prev_vers))].get("_markdown", ""))
                pending_jobs.append((idx, int(c.uid), int(c.refreshed), prev_md))

        def induce_one(job):
            idx, uid, ver, prev_md = job
            ev = _build_card_evidence_v2(
                stream_name=self.stream_name,
                card_idx=idx,
                card_uid=uid,
                card_version=ver,
                train_cases=self._train_cases,
                node=node,
                cards_members=cards_members,
                m_x=m_x,
                m_y=m_y,
                g_x=g_x,
                s_y=s_y,
                prev_markdown=prev_md,
            )
            prompt = build_stage_b_prompt(ev, contrast=True, compact=False)
            if prev_md:
                prompt = (
                    f"{prompt}\n\n【旧版技能卡参考（仅作增量演进对照，请以最新统计证据为准修订漂移骨干与加减规则）】\n"
                    f"{prev_md[:500]}"
                )
            compact = build_stage_b_prompt(ev, contrast=True, compact=True)
            sid = f"archskill_v2:{self.stream_name}:induce:u{uid}:v{ver}"
            messages = [
                {"role": "system", "content": _CARD_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            resp = llm_json_with_retry(
                self.llm,
                messages,
                task="archskill_v2_induce",
                sample_id=sid,
                max_tokens=3072,
                compact_prompt=compact,
                retry_max_tokens=4096,
                response_validator=lambda d: bool(d.get("title") and d.get("abduced_syndrome") and d.get("formula_rationale")),
            )
            data = resp.data if (resp.ok and isinstance(resp.data, dict)) else {}
            filtered, filter_counts = filter_card_response(ev, data, contrast=True)
            card_ok = bool(resp.ok) and bool(filtered.get("abduced_syndrome")) and bool(filtered.get("formula_rationale"))
            card_obj = {
                "card_id": ev["card_id"],
                "uid": uid,
                "version": ver,
                "cluster": idx,
                "n": ev["n"],
                "core_backbone_stats": ev["core_backbone_stats"],
                "frequent_adjuncts_stats": ev["frequent_adjuncts_stats"],
                "rival": ev["rival"],
                **filtered,
                "filter_retention": round(float(filter_counts.get("retention_rate", 0.0)), 4),
                "ok": card_ok,
            }
            md = render_card_markdown(card_obj)
            # Hard Fixed-Budget cap: <= 1,150 tokens per card (2 cards <= 2,300 tokens).
            if estimate_tokens(md) > 1150:
                md = md[:1100]
            card_obj["_markdown"] = md
            card_obj["est_tokens"] = int(estimate_tokens(md))
            return (uid, ver), card_obj

        if pending_jobs:
            newly = parallel_map(induce_one, pending_jobs, workers=self.workers)
            for key, card_obj in newly:
                self.induced_cards[key] = card_obj
            self.induction_calls_made += len(newly)
            self._save_induced_cache()

        active_cards = []
        for idx, c in enumerate(self.state.cards):
            obj = dict(self.induced_cards[(int(c.uid), int(c.refreshed))])
            obj["cluster"] = idx
            active_cards.append(obj)

        meta = {
            "n_train": len(self.state.herbs),
            "n_cards": len(active_cards),
            "cards_ok": sum(1 for c in active_cards if c.get("ok")),
            "cards_failed": sum(1 for c in active_cards if not c.get("ok")),
            "newly_induced": len(pending_jobs),
            "total_cached_versions": len(self.induced_cards),
            "mean_card_tokens": round(float(np.mean([c["est_tokens"] for c in active_cards])), 1) if active_cards else 0.0,
            "max_card_tokens": max((c["est_tokens"] for c in active_cards), default=0),
        }
        return active_cards, node, meta

    def route_queries(
        self,
        val_texts: Sequence[str],
        *,
        router: str = "eb_damr_4",
        gamma: float = 0.5,
    ) -> tuple[list[list[int]], list[list[float]], dict[str, Any]]:
        """Label-blind Top-2 routing via `eb_damr_4` (primary) or `centroid` (ablation)."""
        if router not in ("eb_damr_4", "eb_damr_1", "centroid"):
            raise ValueError(f"unsupported ArchSkill v2 router: {router}")
        node = Node(self.state, list(val_texts))
        _, _, card_sizes, m_x, m_y, _ = _card_x_y_matrices(node, self.state.cards)
        c = len(self.state.cards)

        if router == "centroid":
            scores = (node.q @ m_x.T.tocsr()).toarray().astype(np.float64)
            m_sub = c
        else:
            if router == "eb_damr_4":
                m_x_eff, owner, sub_sizes = build_subprototypes(node, [card.ids for card in self.state.cards], max_k=4, min_sub_size=8)
                m_y_eff = m_y[owner]
                m_sub = int(len(owner))
            else:
                m_x_eff = m_x
                owner = None
                sub_sizes = card_sizes.astype(np.float64)
                m_y_eff = m_y
                m_sub = c

            m_x_t = m_x_eff.T.tocsr()
            g_x = (m_x_eff @ m_x_t).toarray().astype(np.float64)
            s_raw = (m_y_eff @ m_y_eff.T).astype(np.float64)
            card_sy = (m_y @ m_y.T).astype(np.float64)
            off_mask = ~np.eye(c, dtype=bool)
            s_bar = float(card_sy[off_mask].mean()) if c > 1 else 0.0
            s_y_eff = np.clip((s_raw - s_bar) / max(1e-6, 1.0 - s_bar), 0.0, 1.0)
            w = np.sqrt(np.maximum(sub_sizes, 1.0))
            reg = gamma * (float(np.mean(w)) / w)
            op = np.linalg.solve(g_x + np.diag(reg), s_y_eff.T).T
            raw = (node.q @ m_x_t).toarray().astype(np.float64) @ op.T
            if owner is not None:
                scores = np.full((raw.shape[0], c), -1e9, dtype=np.float64)
                for s_idx, cid in enumerate(owner):
                    scores[:, int(cid)] = np.maximum(scores[:, int(cid)], raw[:, s_idx])
            else:
                scores = raw

        ids = rank(scores, min(2, c))
        vals = np.take_along_axis(scores, ids, axis=1)
        # Softmax-like positive weights for display only (LLM reads both cards)
        weights = []
        for row in vals:
            pos = np.maximum(row, 0.01)
            s = float(pos.sum())
            weights.append([round(float(x / s), 4) for x in pos])
        return ids.tolist(), weights, {"router": router, "n_cards": c, "subproto_m": m_sub}

    def predict_val(
        self,
        val_rows: Sequence[Mapping[str, Any]],
        active_cards: Sequence[Mapping[str, Any]],
        *,
        router: str = "eb_damr_4",
        step_tag: int,
    ) -> list[dict[str, Any]]:
        """Label-blind parallel LLM inference reading Top-2 induced Markdown skill cards."""
        # Strict x-only projection: gold herbs/rationale NEVER enter this function's LLM path.
        val_proj = [
            {"case_id": str(r["case_id"]), "text_key": str(r["text_key"]), "text": str(r["text"]), "doctor_id": str(r.get("doctor_id", ""))}
            for r in val_rows
        ]
        orders, weights, rmeta = self.route_queries([v["text"] for v in val_proj], router=router)

        def pred_one(idx: int) -> dict[str, Any]:
            item = val_proj[idx]
            ord_ids = orders[idx]
            wts = weights[idx]
            card_ids = [str(active_cards[j]["card_id"]) for j in ord_ids]
            prompt = build_stage_c_prompt(
                "archskill_centroid_purellm",
                item["text"],
                active_cards,
                ord_ids,
                wts,
            )
            messages = [
                {"role": "system", "content": _READER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            compact_msg = prompt + "\n请精简 reasoning，仅输出严格合法 JSON。"
            sid = f"archskill_v2:{self.stream_name}:{router}:s{step_tag}:{item['case_id']}:{','.join(card_ids)}"
            resp = llm_json_with_retry(
                self.llm,
                messages,
                task=f"archskill_v2_{router}_predict",
                sample_id=sid,
                max_tokens=1024,
                compact_prompt=compact_msg,
                retry_max_tokens=2048,
            )
            valid = bool(resp.ok) and isinstance(resp.data, dict) and str(resp.finish_reason).lower() != "length"
            out = normalize_prediction(resp.data if valid else None, self.normalizer)
            usage = dict(resp.usage or {})
            ptok = int(usage.get("prompt_tokens", 0) or estimate_tokens(prompt))
            ctok = int(usage.get("completion_tokens", 0) or 0)
            return {
                "case_id": item["case_id"],
                "text_key": item["text_key"],
                "doctor_id": item["doctor_id"],
                "method": f"archskill_v2_{router}",
                "step": int(step_tag),
                "ok": valid,
                **out,
                "route_card_ids": card_ids,
                "route_weights": wts,
                "n_cards": rmeta["n_cards"],
                "subproto_m": rmeta["subproto_m"],
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "card_tokens": sum(int(active_cards[j].get("est_tokens", 0)) for j in ord_ids),
                "cached": bool(resp.cached),
                "endpoint_id": str(resp.endpoint_id),
            }

        return parallel_map(pred_one, list(range(len(val_proj))), workers=self.workers)
