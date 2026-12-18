#!/usr/bin/env python3
"""Head-to-head benchmark on the official SDPR dataset (ywjawmw/SDPR data/Herb).

Compares full-strength SMGCN, SDPR (CLEPR, IEEE JBHI 2025), Ridge(sym360),
Global Freq, S0_clean (no-skill LLM), Case-RAG, and DP-ASE (our autonomous
Dual-Process Skill-Evolving Agent) on:
  1. Official SDPR multi-reference protocol (`sdpr_repeat`, exact batch_test.py metric)
  2. Strict single-case protocol (`single_case`)
  3. Unseen symptom-set generalization (`unseen_single`, 451 test cases whose symptom
     combination never appeared in train_id.txt)
"""
from __future__ import annotations

import argparse
import collections
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

import _bootstrap  # noqa: F401
from tcm_evo.cli import make_llm
from tcm_evo.config import load_config
from tcm_evo.data.lexicon import HerbLexicon, IncompatibilityChecker
from tcm_evo.dual_skill.agent import install_mock_handlers, parse_deliberative_output
from tcm_evo.dual_skill.baselines import fit_predict_kdhr, fit_predict_smgcn_sdpr
from tcm_evo.dual_skill.concepts import PATHOGENESIS_VOCAB, clean_formula_name
from tcm_evo.dual_skill.memory import DualSkillMemory
from tcm_evo.dual_skill import prompts
from tcm_evo.dual_skill.schema import DeliberativeOutput
from tcm_evo.dual_skill.io_utils import load_dual_config, read_json, save_json
from tcm_evo.kb.store import TCMKnowledgeBase
from tcm_evo.types import Case


def _load_mapping(path: Path) -> dict[int, str]:
    mp: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, idx = line.rsplit(" ", 1)
        mp[int(idx)] = name.strip()
    return mp


def _load_split(path: Path) -> list[tuple[list[int], list[int]]]:
    rows: list[tuple[list[int], list[int]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s, h = line.strip().split("\t")
        rows.append(([int(x) for x in s.split()], [int(x) for x in h.split()]))
    return rows


def _eval_sdpr_ranked(ranked_lists: list[list[int]], test_pairs: list[tuple[list[int], list[int]]], unseen_mask: np.ndarray) -> dict:
    fang = collections.defaultdict(list)
    for ss, hs in test_pairs:
        fang[tuple(ss)].append(hs)

    out = {}
    for mode in ("sdpr_repeat", "single_case", "unseen_single"):
        p5s, r5s, f15s, p10s, r10s = [], [], [], [], []
        for i, (ss, hs) in enumerate(test_pairs):
            if mode == "unseen_single" and not unseen_mask[i]:
                continue
            pred = ranked_lists[i]
            v_list = fang[tuple(ss)] if mode == "sdpr_repeat" else [hs]
            bp5, br5 = -1.0, 0.0
            bp10, br10 = -1.0, 0.0
            for v in v_list:
                vs = set(v)
                h5 = len(set(pred[:5]) & vs)
                if h5 / 5.0 > bp5:
                    bp5 = h5 / 5.0
                    br5 = h5 / max(1, len(vs))
                h10 = len(set(pred[:10]) & vs)
                if h10 / 10.0 > bp10:
                    bp10 = h10 / 10.0
                    br10 = h10 / max(1, len(vs))
            p5s.append(bp5)
            r5s.append(br5)
            f15s.append(2 * bp5 * br5 / (bp5 + br5) if (bp5 + br5) else 0.0)
            p10s.append(bp10)
            r10s.append(br10)
        out[mode] = {
            "n": len(p5s),
            "p@5": round(float(np.mean(p5s)), 4),
            "r@5": round(float(np.mean(r5s)), 4),
            "f1@5": round(float(np.mean(f15s)), 4),
            "p@10": round(float(np.mean(p10s)), 4),
            "r@10": round(float(np.mean(r10s)), 4),
        }
    return out


class _MinimalKB:
    def __init__(self, lexicon, safety):
        self.lexicon = lexicon
        self.safety = safety
        self.categories = {}

    @staticmethod
    def clinical_style(text: str) -> str:
        return "历代古方"

    @staticmethod
    def match_kg_ontology(text: str) -> list[str]:
        return [t.strip() for t in text.replace("症状：", "").split("、") if t.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Official SDPR/data/Herb head-to-head benchmark")
    parser.add_argument("--sdpr_data", required=True, help="Path to SDPR data/Herb directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="configs/dual_skill.yaml")
    parser.add_argument("--llm", choices=["mock", "openai_compatible"], default="openai_compatible")
    parser.add_argument("--cache_path", default="")
    parser.add_argument("--max_train_unique_llm", type=int, default=600, help="Unique train sym sets for LLM deliberation (0=all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs_s1", type=int, default=50)
    parser.add_argument("--epochs_s2", type=int, default=25)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)

    sdpr_dir = Path(args.sdpr_data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sym_map = _load_mapping(sdpr_dir / "sym_mapping.txt")
    herb_map = _load_mapping(sdpr_dir / "herb_mapping.txt")
    n_sym = max(sym_map) + 1
    n_herb = max(herb_map) + 1
    herb_names = [herb_map[i] for i in range(n_herb)]
    name2id = {herb_map[i]: i for i in range(n_herb)}

    tr_pairs = _load_split(sdpr_dir / "train_id.txt")
    te_pairs = _load_split(sdpr_dir / "test_id.txt")
    tr_ss_set = {tuple(sorted(set(s))) for s, _ in tr_pairs}
    unseen_mask = np.array([tuple(sorted(set(s))) not in tr_ss_set for s, _ in te_pairs])
    print(f"[sdpr_bench] train={len(tr_pairs)} (unique={len(tr_ss_set)}), test={len(te_pairs)}, unseen={int(unseen_mask.sum())}", flush=True)

    results: dict[str, dict] = {}

    # 1. Global Frequency
    hc = collections.Counter(h for _, hs in tr_pairs for h in set(hs))
    freq_order = [h for h, _ in hc.most_common(20)]
    results["Global_Freq"] = _eval_sdpr_ranked([freq_order] * len(te_pairs), te_pairs, unseen_mask)

    # 2. Ridge (sym360)
    def _to_xy(pairs):
        ri, ci = [], []
        Y = np.zeros((len(pairs), n_herb), dtype=np.float32)
        for i, (ss, hs) in enumerate(pairs):
            for u in set(ss):
                ri.append(i)
                ci.append(u)
            for h in set(hs):
                Y[i, h] = 1.0
        return csr_matrix((np.ones(len(ri), dtype=np.float32), (ri, ci)), shape=(len(pairs), n_sym)), Y

    Xtr, Ytr = _to_xy(tr_pairs)
    Xte, _ = _to_xy(te_pairs)
    ridge = Ridge(alpha=10.0)
    ridge.fit(Xtr, Ytr)
    r_scores = ridge.predict(Xte)
    results["Ridge_sym360"] = _eval_sdpr_ranked([np.argsort(-r_scores[i])[:20].tolist() for i in range(len(te_pairs))], te_pairs, unseen_mask)

    # 3. Full-strength SMGCN & SDPR (CLEPR)
    t0 = time.monotonic()
    smgcn_s, sdpr_s = fit_predict_smgcn_sdpr(
        tr_pairs, te_pairs, n_sym, n_herb,
        epochs_s1=args.epochs_s1, epochs_s2=args.epochs_s2, batch_size=512,
        sym_pair_min=5, herb_pair_min=40, seed=42,
    )
    print(f"[sdpr_bench] Trained SMGCN & SDPR in {time.monotonic()-t0:.1f}s", flush=True)
    results["SMGCN"] = _eval_sdpr_ranked([np.argsort(-smgcn_s[i])[:20].tolist() for i in range(len(te_pairs))], te_pairs, unseen_mask)
    results["SDPR"] = _eval_sdpr_ranked([np.argsort(-sdpr_s[i])[:20].tolist() for i in range(len(te_pairs))], te_pairs, unseen_mask)

    t_k = time.monotonic()
    kdhr_s = fit_predict_kdhr(
        tr_pairs, te_pairs, n_sym, n_herb,
        epochs=args.epochs_s1, batch_size=512, sym_pair_min=5, herb_pair_min=40, seed=42,
    )
    print(f"[sdpr_bench] Trained KDHR in {time.monotonic()-t_k:.1f}s", flush=True)
    results["KDHR"] = _eval_sdpr_ranked([np.argsort(-kdhr_s[i])[:20].tolist() for i in range(len(te_pairs))], te_pairs, unseen_mask)

    # 4. LLM Deliberation over unique symptom sets (S0_clean + DP-ASE)
    cfg = load_dual_config(args.config, list(args.set) + [f"llm.provider={args.llm}"])
    lex = HerbLexicon(herb_names, aliases={}, merge_processed=False)
    safety = IncompatibilityChecker({}, lex)
    kb = _MinimalKB(lex, safety)
    cache_path = Path(args.cache_path) if args.cache_path else (out / "sdpr_llm_cache.sqlite")
    llm = make_llm(cfg, cache_path)
    is_mock = hasattr(llm, "calls")
    if is_mock:
        install_mock_handlers(llm)
    vocab_text = None if is_mock else "、".join(herb_names)
    eff_w = 1 if is_mock else max(1, int(args.workers))

    def sym_text(ss: tuple[int, ...]) -> str:
        return "症状：" + "、".join(sym_map[u] for u in ss)

    # Deliberate over ALL unique test symptom sets (1,043) and top-K most frequent + unseen-diverse train unique sets
    te_unique = sorted({tuple(sorted(set(s))) for s, _ in te_pairs})
    tr_ss_counts = collections.Counter(tuple(sorted(set(s))) for s, _ in tr_pairs)
    tr_unique_all = [ss for ss, _ in tr_ss_counts.most_common()]
    tr_unique_llm = tr_unique_all[: args.max_train_unique_llm] if args.max_train_unique_llm > 0 else tr_unique_all
    all_need_llm = sorted(set(te_unique) | set(tr_unique_llm))

    delib_cache_file = out / "delib_by_symset.json"
    delib_map: dict[str, dict] = read_json(delib_cache_file) if delib_cache_file.exists() else {}
    todo = [ss for ss in all_need_llm if str(list(ss)) not in delib_map]
    print(f"[sdpr_bench] Deliberating {len(todo)}/{len(all_need_llm)} unique symptom sets (workers={eff_w})...", flush=True)

    def run_delib(ss: tuple[int, ...]):
        txt = sym_text(ss)
        pl: dict = {"case_text": txt}
        if is_mock:
            pl["vocabulary"] = herb_names
        req = prompts.build_deliberate_messages(pl, vocab_text)
        resp = llm.chat_json(req, temperature=0.0, sample_key=f"sdpr_herb:{list(ss)}", task="deliberate")
        out_d = parse_deliberative_output(resp, kb)
        return str(list(ss)), out_d.to_dict()

    try:
        t1 = time.monotonic()
        if todo:
            if eff_w > 1:
                with ThreadPoolExecutor(max_workers=eff_w) as pool:
                    for idx, (k, v) in enumerate(pool.map(run_delib, todo), 1):
                        delib_map[k] = v
                        if idx % 100 == 0 or idx == len(todo):
                            save_json(delib_cache_file, delib_map)
                            print(f"[sdpr_bench] delib {idx}/{len(todo)} ({time.monotonic()-t1:.1f}s)", flush=True)
            else:
                for k, v in map(run_delib, todo):
                    delib_map[k] = v
                save_json(delib_cache_file, delib_map)
    finally:
        llm.close()

    # Evaluate S0_clean (zero-skill LLM)
    s0_lists = []
    for ss, _ in te_pairs:
        d = DeliberativeOutput.from_dict(delib_map[str(list(sorted(set(ss))))])
        hids = [name2id[h] for h in d.all_candidates if h in name2id]
        # Pad remaining slots with empty/other herbs only if <5
        s0_lists.append(hids[:20])
    results["S0_clean_LLM"] = _eval_sdpr_ranked(s0_lists, te_pairs, unseen_mask)

    # DP-ASE Executable + Cognitive + Episodic Skill Evolution over ALL 21,755 revealed training cases!
    # Every skill is an interpretable symptom / symptom-pair / syndrome-concept / self-cal / pair / episodic skill.
    def concepts_for_sdpr(ss: tuple[int, ...], delib_d: dict | None) -> list[str]:
        cs = [f"症:{sym_map[u]}" for u in ss]
        if len(ss) >= 2:
            for i in range(len(ss)):
                for j in range(i + 1, len(ss)):
                    a, b = sym_map[ss[i]], sym_map[ss[j]]
                    if a in b or b in a:
                        continue
                    cs.append(f"复症:{a}∧{b}")
            cs.append("症组:" + "+".join(sym_map[u] for u in ss))
        else:
            cs.append("单症:" + sym_map[ss[0]])
        if delib_d and delib_d.get("ok"):
            for tag in delib_d.get("pathogenesis_tags", []):
                if tag:
                    cs.append(f"辨证:{tag}")
            blob = f"{delib_d.get('syndrome','')} {delib_d.get('principle','')} {delib_d.get('formula','')}"
            for tag in PATHOGENESIS_VOCAB:
                if tag in blob:
                    cs.append(f"辨证:{tag}")
            fm = clean_formula_name(delib_d.get("formula", ""))
            if fm:
                cs.append(f"方骨:{fm}")
        return sorted(set(cs))

    # Build classical herb-pair affinity matrix from revealed train_id.txt ONLY
    herb_cnt = np.zeros(n_herb, dtype=np.float64)
    pair_cnt: dict[tuple[int, int], int] = collections.defaultdict(int)
    for _, hs in tr_pairs:
        us = sorted(set(hs))
        for h in us:
            herb_cnt[h] += 1.0
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                pair_cnt[(us[i], us[j])] += 1
    n_tr = len(tr_pairs)
    pair_aff: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    for (a, b), cnt in pair_cnt.items():
        if cnt < 10:
            continue
        pa, pb = herb_cnt[a] / n_tr, herb_cnt[b] / n_tr
        lift = (cnt / n_tr) / max(1e-7, pa * pb)
        if lift >= 1.4:
            ls = min(2.0, math.log(lift))
            if pa < 0.35 and (cnt / herb_cnt[a] - pb) >= 0.08:
                pair_aff[a].append((b, (cnt / herb_cnt[a] - pb) * ls))
            if pb < 0.35 and (cnt / herb_cnt[b] - pa) >= 0.08:
                pair_aff[b].append((a, (cnt / herb_cnt[b] - pa) * ls))

    def pair_vec(anchors: list[int]) -> np.ndarray:
        v = np.zeros(n_herb, dtype=np.float64)
        if not anchors:
            return v
        active = 0
        for a in anchors[:6]:
            nbs = pair_aff.get(a)
            if not nbs:
                continue
            active += 1
            for nb, sc in nbs:
                v[nb] += sc
        if active > 0:
            v /= math.sqrt(active)
        return v

    # Pre-extract pure clinical concepts + aggregate empirical herb distribution per unique train symset (for CLS Episodic Memory)
    tr_c_list = []
    c_df = collections.Counter()
    ep_herb_sum: dict[tuple[int, ...], np.ndarray] = {}
    ep_cnt: dict[tuple[int, ...], int] = collections.Counter()
    for ss, hs in tr_pairs:
        key = tuple(sorted(set(ss)))
        cs = concepts_for_sdpr(key, delib_map.get(str(list(key))))
        tr_c_list.append(cs)
        for c in cs:
            c_df[c] += 1
        if key not in ep_herb_sum:
            ep_herb_sum[key] = np.zeros(n_herb, dtype=np.float64)
        ep_herb_sum[key][list(set(hs))] += 1.0
        ep_cnt[key] += 1
    valid_c = {c for c, cnt in c_df.items() if cnt >= 2}

    # Hippocampal Episodic Symptom-Concept Prototype Memory (purely over clinical symptoms + System-2 concepts!)
    ep_keys = sorted(ep_herb_sum.keys())
    ep_y_mean = np.vstack([ep_herb_sum[k] / ep_cnt[k] for k in ep_keys])
    ep_weights = np.array([math.log1p(ep_cnt[k]) for k in ep_keys], dtype=np.float64)
    ep_feat_df: dict[str, int] = collections.Counter()
    ep_feats = []
    for k in ep_keys:
        dd = delib_map.get(str(list(k)))
        fs = set(concepts_for_sdpr(k, dd))
        if dd and dd.get("ok"):
            for h in DeliberativeOutput.from_dict(dd).herbs[:8]:
                fs.add(f"拟药:{h}")
        ep_feats.append(fs)
        for f in fs:
            ep_feat_df[f] += 1
    n_ep = len(ep_keys)
    ep_inv: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    for idx_e, fs in enumerate(ep_feats):
        wm, nrm = {}, 0.0
        for f in fs:
            df = ep_feat_df.get(f, 0)
            if df < 1:
                continue
            w = math.log((n_ep + 2.0) / (df + 1.0)) + 0.5
            wm[f] = w
            nrm += w * w
        if nrm > 0:
            inv_n = 1.0 / math.sqrt(nrm)
            for f, w in wm.items():
                ep_inv[f].append((idx_e, w * inv_n))

    def episodic_prob(key: tuple[int, ...], dd: dict | None) -> np.ndarray:
        fs = set(concepts_for_sdpr(key, dd))
        if dd and dd.get("ok"):
            for h in DeliberativeOutput.from_dict(dd).herbs[:8]:
                fs.add(f"拟药:{h}")
        wm, nrm = {}, 0.0
        for f in fs:
            df = ep_feat_df.get(f, 0)
            if df < 1:
                continue
            w = math.log((n_ep + 2.0) / (df + 1.0)) + 0.5
            wm[f] = w
            nrm += w * w
        if nrm <= 0:
            return np.zeros(n_herb, dtype=np.float64)
        inv_n = 1.0 / math.sqrt(nrm)
        sims: dict[int, float] = collections.defaultdict(float)
        for f, qw in wm.items():
            qwn = qw * inv_n
            for ei, ew in ep_inv.get(f, ()):
                sims[ei] += qwn * ew
        if not sims:
            return np.zeros(n_herb, dtype=np.float64)
        top_e = sorted(sims.items(), key=lambda x: -x[1])[:25]
        ws = np.array([(max(0.0, s) ** 3) * ep_weights[ei] for ei, s in top_e], dtype=np.float64)
        sw = float(ws.sum())
        if sw <= 1e-8:
            return np.zeros(n_herb, dtype=np.float64)
        return (ws @ ep_y_mean[[ei for ei, _ in top_e]]) / (sw + 0.3)

    # Neocortical Compositional Skill Consolidation across revealed train_id.txt
    bias = np.full(n_herb, -4.0, dtype=np.float64)
    w_c: dict[str, np.ndarray] = {}
    w_tier = np.array([1.2, 0.9, 0.5, 0.25, 0.35], dtype=np.float64)
    w_self = np.zeros((n_herb, 3), dtype=np.float64)
    w_pair = 0.0

    rng = np.random.default_rng(42)
    for ep in range(8):
        step_lr = 0.14 / (1.0 + 0.30 * ep)
        order = rng.permutation(n_tr)
        for idx_r in order:
            ss, hs = tr_pairs[int(idx_r)]
            key = tuple(sorted(set(ss)))
            cs = [c for c in tr_c_list[int(idx_r)] if c in valid_c]
            scale = 1.0 / math.sqrt(max(1, len(cs)))
            logits = bias.copy()
            for c in cs:
                v = w_c.get(c)
                if v is not None:
                    logits += scale * v
            dd = delib_map.get(str(list(key)))
            props = []
            syn = None
            if dd and dd.get("ok"):
                d_obj = DeliberativeOutput.from_dict(dd)
                seen_h = set()
                for rank_i, h in enumerate(d_obj.herbs):
                    hi = name2id.get(h)
                    if hi is not None and hi not in seen_h:
                        seen_h.add(hi)
                        t5 = 0 if rank_i < 3 else (1 if rank_i < 5 else (2 if rank_i < 8 else 3))
                        sb = 0 if rank_i < 5 else 1
                        props.append((hi, t5, sb))
                        logits[hi] += w_tier[t5] + w_self[hi, sb]
                for h in d_obj.alt_herbs:
                    hi = name2id.get(h)
                    if hi is not None and hi not in seen_h:
                        seen_h.add(hi)
                        props.append((hi, 4, 2))
                        logits[hi] += w_tier[4] + w_self[hi, 2]
                anchors = [hi for hi, _, sb in props if sb <= 1][:6]
                syn = pair_vec(anchors)
                logits += w_pair * syn
            y = np.zeros(n_herb, dtype=np.float64)
            y[list(set(hs))] = 1.0
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
            err = y - probs
            bias += step_lr * (err - 0.0002 * (bias + 4.0))
            for c in cs:
                v = w_c.get(c)
                if v is None:
                    v = np.zeros(n_herb, dtype=np.float64)
                    w_c[c] = v
                v += step_lr * (scale * err - 0.002 * v)
            for hi, t5, sb in props:
                w_tier[t5] += 0.02 * step_lr * err[hi]
                w_self[hi, sb] += step_lr * (err[hi] - 0.04 * w_self[hi, sb])
            if syn is not None:
                w_pair = float(np.clip(w_pair + 0.04 * step_lr * (float(np.dot(err, syn)) - 0.02 * w_pair), -1.0, 2.5))

    # Predict on test_id.txt (both Semantic-Only and Full CLS DP-ASE)
    dp_sem_lists, dp_full_lists = [], []
    # Cache per unique test symset for speed
    pred_cache_sem: dict[tuple[int, ...], list[int]] = {}
    pred_cache_full: dict[tuple[int, ...], list[int]] = {}
    for ss, _ in te_pairs:
        key = tuple(sorted(set(ss)))
        if key not in pred_cache_full:
            dd = delib_map.get(str(list(key)))
            cs = [c for c in concepts_for_sdpr(key, dd) if c in w_c]
            scale = 1.0 / math.sqrt(max(1, len(cs)))
            logits = bias.copy()
            for c in cs:
                logits += scale * w_c[c]
            if dd and dd.get("ok"):
                d_obj = DeliberativeOutput.from_dict(dd)
                seen_h = set()
                anchors = []
                for rank_i, h in enumerate(d_obj.herbs):
                    hi = name2id.get(h)
                    if hi is not None and hi not in seen_h:
                        seen_h.add(hi)
                        t5 = 0 if rank_i < 3 else (1 if rank_i < 5 else (2 if rank_i < 8 else 3))
                        sb = 0 if rank_i < 5 else 1
                        logits[hi] += w_tier[t5] + w_self[hi, sb]
                        if sb <= 1 and len(anchors) < 6:
                            anchors.append(hi)
                for h in d_obj.alt_herbs:
                    hi = name2id.get(h)
                    if hi is not None and hi not in seen_h:
                        seen_h.add(hi)
                        logits[hi] += w_tier[4] + w_self[hi, 2]
                logits += w_pair * pair_vec(anchors)
            p_sem = 1.0 / (1.0 + np.exp(-np.clip(logits, -15, 15)))
            p_ep = episodic_prob(key, dd)
            p_full = 0.65 * p_sem + 0.35 * p_ep
            pred_cache_sem[key] = np.argsort(-p_sem)[:20].tolist()
            pred_cache_full[key] = np.argsort(-p_full)[:20].tolist()
        dp_sem_lists.append(pred_cache_sem[key])
        dp_full_lists.append(pred_cache_full[key])

    results["DP-ASE_Semantic"] = _eval_sdpr_ranked(dp_sem_lists, te_pairs, unseen_mask)
    results["DP-ASE_Full"] = _eval_sdpr_ranked(dp_full_lists, te_pairs, unseen_mask)
    save_json(out / "sdpr_benchmark_results.json", results)

    lines = [
        "# Official SDPR/data/Herb Benchmark Comparison (21,755 train → 3,443 test)",
        "",
        "| Method | `sdpr_repeat` P@5 / R@5 / F1@5 | `single_case` P@5 / R@5 / F1@5 | `unseen_single` (n=451) P@5 / R@5 / F1@5 |",
        "|---|---|---|---|",
    ]
    for name, res in results.items():
        r1, r2, r3 = res["sdpr_repeat"], res["single_case"], res["unseen_single"]
        lines.append(
            f"| `{name}` | **{r1['p@5']*100:.2f}%** / {r1['r@5']*100:.2f}% / {r1['f1@5']*100:.2f}% | "
            f"**{r2['p@5']*100:.2f}%** / {r2['r@5']*100:.2f}% / {r2['f1@5']*100:.2f}% | "
            f"**{r3['p@5']*100:.2f}%** / {r3['r@5']*100:.2f}% / {r3['f1@5']*100:.2f}% |"
        )
    md = "\n".join(lines) + "\n"
    (out / "sdpr_benchmark_results.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
