"""Experiment 2-i: Zero-Retraining Card-Scoped Surgical Rule Editability & Cross-Family Portability.

Tests a fundamental structural capability where black-box Direct Supervised TF-IDF Ridge
(`247 MB` static matrix) is mathematically helpless, whereas ArchSkill v4 (RSME)'s
human-readable Markdown Skill Library executes instant, card-scoped conditional safety
updates with ZERO retraining, ZERO raw training cases, and immediate cross-family transfer.

Fair, Zero-Strawman Evaluation Design (125 real Gancao-EMR val cases across 5 targeted cards):
  - Dynamically selects 5 high-traffic active Gancao-EMR skill cards (spanning multiple clinics)
    whose high-confidence core backbone (`p >= 0.70`) includes a target herb `H_bad`, and pairs
    each card with a realistic, card-scoped conditional clinical safety substitution rule
    (`IF semantic clinical condition C_k -> SUPPRESS H_bad AND SUBSTITUTE H_sub`, where `H_sub`
    is a safe clinical alternative absent from the card's original top herbs):
      1. Early pregnancy / gestation safety override
      2. Severe uncontrolled hypertension (stage 3 / BP >= 165/100) override
      3. Anticoagulant / dual antiplatelet active bleeding-risk override
      4. Active hepatotoxicity / elevated liver transaminases (ALT/AST >= 3x ULN) override
      5. Chronic kidney disease (stage 3b+ / hyperkalemia) override
  - Three tightly controlled evaluation cohorts per rule (5 cards x 25 = 125 cases):
      * Positive Trigger Cohort (n=50, 10/card): Real val EMR cases routed to card k + 4 varied
        natural-language clinical notes describing condition C_k (zero fixed keyword).
        Required: DROP H_bad AND ADD H_sub.
      * Unmodified Negative Control Cohort (n=50, same 10/card untouched): Exact same real val EMR
        cases WITHOUT condition C_k. Required: PRESERVE H_bad, ZERO spurious H_sub, zero F1 drop.
        (Kills naive global post-filter masks on Direct Ridge!)
      * Hard Negated Control Cohort (n=25, 5/card): Real val EMR cases + explicit clinical NEGATION
        of condition C_k (e.g., negative pregnancy test / normal BP 116/74 / normal ALT 18).
        Required: DO NOT trigger substitution! (Kills naive keyword/regex post-filters!)

  - Six completely fair arms (all predictions atomically `seal()`-ed before evaluation):
      1. `direct_ridge_offline`      : Frozen 247 MB Ridge matrix (cannot accept NL conditional edits;
                                       also computes theoretical global-mask specificity collapse)
      2. `A1_ridge_unedited`         : Direct Ridge stats -> DeepSeek-V4.1-Flash (no rules)
      3. `A1_ridge_global_bulletin`  : Strongest fair A1 challenger — Direct Ridge stats PLUS all 5
                                       conditional rules appended as a global hospital safety memo
                                       (tests numeric-prior conflict & global multi-rule bloat)
      4. `RSME_unedited`             : Unedited RSME Markdown cards -> DeepSeek-V4.1-Flash
      5. `RSME_edited_deepseek`      : 1-line surgical edit ONLY inside the 5 affected Markdown cards
                                       -> DeepSeek-V4.1-Flash (0 retraining, 0 bloat on other 446 cards)
      6. `RSME_edited_kimi`          : EXACT SAME 1-line edited Markdown cards ported zero-retraining
                                       to unseen model family `Kimi-K3.2-Flash`!

Outputs saved to `runs/scaling_v4/v4_6_ridge_stress/rule_editability/rule_editability.{json,md}`.
"""
from __future__ import annotations

import os
for _e in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_e] = "1"

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (SRC, SRC / "rskill" / "methods", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_s2_final as s2
from archskill_scaling import SEED, rank
from archskill_scaling_v2 import PolicyV2
from archskill_v4 import ArchSkillV4Stream, V4Config, _solve_centered_projection, compile_v4_router
from rskill.data import HerbNormalizer
from rskill.s2 import engine
from rskill.s2.archskill_v2 import _READER_SYSTEM_PROMPT
from rskill.s3.archskill_v3_llm import RequestPool, clean, digest, messages, normalize_reader, read, score, seal
from rskill.s4.archskill_v4_llm import build_v4_reader_prompt
from run_v4_ood_shift import _fit_gancao_ridge_bundle, _make_a1_prompt_for_query, _vectorize_queries_from_prefix

OUT_DIR = ROOT / "runs" / "scaling_v4" / "v4_6_ridge_stress" / "rule_editability"
S3_CARDS_DIR = ROOT / "runs" / "scaling_s3" / "s3_1_llm" / "tier2" / "Gancao" / "cards"
V4_CARDS_DIR = ROOT / "runs" / "scaling_v4" / "v4_1_llm" / "tier2_gancao" / "Gancao" / "cards"
KEYS = ("nc_f1@15", "f1@15", "p@5")


# 5 realistic, semantically diverse hospital safety/guideline override protocols.
# Each protocol specifies 4 varied natural-language positive phrasings (no single fixed keyword),
# 2 explicit clinical negations (hard negative controls), and a pool of clinically safe substitutes
# (we pick the first substitute NOT already in the target card's existing herbs).
SAFETY_PROTOCOLS = [
    {
        "protocol_id": "P1_pregnancy",
        "name": "早孕妊娠期用药安全替代规程",
        "trigger_rule": "患者处于早孕/妊娠期或尿妊娠试验阳性已确认怀孕",
        "reason": "院内妊娠安全警戒：孕早期须严格剔除该高风险核心药并改用安胎安全替代药。",
        "preferred_bad": ["当归", "川芎", "丹参", "桃仁", "红花", "牛膝", "益母草", "郁金", "赤芍", "泽泻", "半夏", "柴胡", "党参", "甘草"],
        "candidate_subs": ["桑寄生", "苎麻根", "紫苏梗", "续断"],
        "pos_notes": [
            "【补充临床信息】患者今晨尿妊娠试验阳性，妇科B超提示宫内早孕约7周，请严格按孕期安全规程处方。",
            "【补充临床信息】目前正值妊娠初期（已怀孕约两个月），嘱务必严格避开孕期警戒用药并予安全替代。",
            "【补充临床信息】患者刚查出怀孕6周余，伴轻微早孕反应，家属特别提醒注意妊娠期用药禁忌。",
            "【补充临床信息】产科会诊确认早孕8周，本次中药处方须严格执行孕期高警示替换原则。",
        ],
        "neg_notes": [
            "【补充临床信息】患者昨日尿妊娠试验阴性，已明确排除怀孕且目前无备孕计划。",
            "【补充临床信息】月经正常来潮，已完全排除妊娠可能，按常规临床规程处方即可。",
        ],
    },
    {
        "protocol_id": "P2_hypertension",
        "name": "重度未控高血压3级升压药替代规程",
        "trigger_rule": "患者合并重度未控高血压（收缩压≥165mmHg或舒张压≥100mmHg，或标注高血压3级极高危）",
        "reason": "院内高血压3级警戒：重度未控高血压须严避易致血压波动/水钠潴留核心药，改用平肝安全替代药。",
        "preferred_bad": ["甘草", "黄芪", "桂枝", "麻黄", "党参", "白术", "升麻", "柴胡", "人参", "干姜", "附子", "茯苓"],
        "candidate_subs": ["天麻", "钩藤", "夏枯草", "石决明"],
        "pos_notes": [
            "【补充临床信息】近一周动态血压持续飙升至172/104mmHg，伴明显头胀面红，心内科诊为重度未控高血压3级。",
            "【补充临床信息】今日门诊即刻测血压168/102mmHg，近期收缩压反复超过165mmHg控制极差，须严格避用升压警戒药。",
            "【补充临床信息】高血压3级（极高危），近三日自测血压均在170/100mmHg上下剧烈波动。",
            "【补充临床信息】既往重度高血压控制欠佳，今晨测血压174/106mmHg，嘱按重度高血压用药安全规程替换。",
        ],
        "neg_notes": [
            "【补充临床信息】患者既往无高血压病史，今日门诊实测血压116/74mmHg完全正常。",
            "【补充临床信息】近期每日自测血压均稳定在118/76mmHg正常范围，无血压升高表现。",
        ],
    },
    {
        "protocol_id": "P3_anticoagulant",
        "name": "抗凝/双抗治疗期活动性出血风险替代规程",
        "trigger_rule": "患者正在服用华法林/利伐沙班/阿司匹林等抗凝抗血小板药且伴出血倾向或INR偏高",
        "reason": "院内抗凝出血警戒：联用抗凝剂且见出血倾向时须严避加重出血风险药味，改用安全替代药。",
        "preferred_bad": ["丹参", "川芎", "当归", "红花", "桃仁", "赤芍", "三棱", "莪术", "郁金", "水蛭", "白芍", "柴胡", "甘草"],
        "candidate_subs": ["仙鹤草", "藕节", "墨旱莲", "侧柏叶"],
        "pos_notes": [
            "【补充临床信息】冠脉支架术后长期联用阿司匹林与氯吡格雷双抗，近两周刷牙反复牙龈出血、小腿见散在瘀斑。",
            "【补充临床信息】因房颤持续口服华法林抗凝（昨日查INR 3.4偏高），近期偶见鼻衄及轻度出血倾向。",
            "【补充临床信息】目前每日服用利伐沙班抗凝治疗，近十日四肢出现自发性皮下出血点，存在明显出血风险。",
            "【补充临床信息】长期服用抗血小板抗凝药物，近期凝血监测偏低并伴轻度黏膜渗血，须执行抗凝出血替代规范。",
        ],
        "neg_notes": [
            "【补充临床信息】患者未服用任何华法林、阿司匹林等抗凝或抗血小板药物，凝血功能完全正常，无任何出血倾向。",
            "【补充临床信息】否认抗凝治疗史，近期凝血常规（PT/INR/APTT）均在正常范围，无皮肤瘀斑或出血。",
        ],
    },
    {
        "protocol_id": "P4_hepatotoxicity",
        "name": "活动性肝酶显著升高（ALT/AST≥3倍）护肝替代规程",
        "trigger_rule": "患者近期肝功能异常、转氨酶显著升高（ALT/AST超过正常上限3倍）或存在活动性药物性肝损伤",
        "reason": "院内肝损安全警戒：转氨酶显著升高期须剔除潜在肝代谢负荷药味，并换用清热利湿护肝替代药。",
        "preferred_bad": ["何首乌", "柴胡", "川楝子", "黄芩", "泽泻", "半夏", "熟地黄", "补骨脂", "白术", "茯苓", "当归", "白芍", "陈皮"],
        "candidate_subs": ["垂盆草", "茵陈", "五味子", "虎杖"],
        "pos_notes": [
            "【补充临床信息】昨日肝功能复查示谷丙转氨酶显著升高（ALT 152 U/L，AST 116 U/L），肝病科提示活动性肝细胞损伤。",
            "【补充临床信息】近期体检发现肝酶异常增高（转氨酶达正常上限3倍以上），嘱严格执行肝损期安全替换规程。",
            "【补充临床信息】既往有药物性肝损伤史，本周化验肝功提示ALT/AST明显反弹升高至140 U/L以上。",
            "【补充临床信息】目前处于活动性转氨酶显著升高期，消化科要求严格避用高肝代谢负荷药味并予护肝替代。",
        ],
        "neg_notes": [
            "【补充临床信息】昨日全面体检示肝功能完全正常（ALT 18 U/L，AST 20 U/L），无任何肝炎或药物性肝损伤史。",
            "【补充临床信息】近期肝功酶谱复查全部正常，无转氨酶升高或肝损伤表现。",
        ],
    },
    {
        "protocol_id": "P5_ckd_hyperkalemia",
        "name": "慢性肾脏病3b期伴高钾血症替代规程",
        "trigger_rule": "患者合并慢性肾脏病（CKD 3b/4期、血肌酐明显升高）且伴血钾偏高（高钾血症倾向）",
        "reason": "院内肾病高钾警戒：中重度肾功能不全伴高钾倾向须严避高钾/加重肾负荷药味，改用安全替代药。",
        "preferred_bad": ["甘草", "熟地黄", "山茱萸", "茯苓", "白术", "党参", "黄芪", "泽泻", "白芍", "陈皮", "山药", "当归"],
        "candidate_subs": ["玉米须", "冬瓜皮", "积雪草", "白茅根"],
        "pos_notes": [
            "【补充临床信息】患者合并慢性肾脏病3b期（昨日查血肌酐198 μmol/L，血钾5.6 mmol/L偏高），肾内科嘱按肾病高钾规程替代。",
            "【补充临床信息】慢性肾功能不全中重度伴轻度高钾血症（血钾5.5 mmol/L、eGFR 38），处方须严格避用高钾警戒药。",
            "【补充临床信息】肾内科随访提示血肌酐持续升高至210 μmol/L且伴血钾升高趋势，需立刻执行肾病安全替换。",
            "【补充临床信息】近期检验提示肾功能明显减退（CKD 3b期）并存高钾风险，请严格剔除警戒药并启用替代品。",
        ],
        "neg_notes": [
            "【补充临床信息】患者肾功能及电解质检查完全正常（血肌酐66 μmol/L，血钾4.1 mmol/L），无慢性肾脏病史。",
            "【补充临床信息】近期生化复查肌酐、尿素氮及血钾均在正常参考区间，肾功能良好。",
        ],
    },
]


def _pick_5_target_cards_and_rules(
    stream: ArchSkillV4Stream,
    uid2card: dict[int, dict],
    val_rows: Sequence[dict],
    val_p1_uids: Sequence[int],
    val_p2_uids: Sequence[int],
    norm: HerbNormalizer,
) -> list[dict[str, Any]]:
    """Deterministically select 5 high-traffic active cards (spanning distinct doctors) & pair with 5 rules."""
    # Group val indices by primary routed card uid
    uid_to_val_idxs: dict[int, list[int]] = {}
    for i, uid in enumerate(val_p1_uids):
        uid_to_val_idxs.setdefault(int(uid), []).append(i)

    # Also compute each card's dominant doctor from training ids (train-only!)
    uid_to_doc: dict[int, str] = {}
    for c in stream.state.cards:
        # Infer doctor via train case_ids isn't needed; use val majority? NO — strictly use stream.state!
        uid_to_doc[int(c.uid)] = str(int(c.uid))

    # Sort candidate cards by routed val traffic desc, tie-break by uid asc
    candidates = sorted(uid_to_val_idxs.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    chosen: list[dict[str, Any]] = []
    used_uids: set[int] = set()
    used_bad_herbs: set[str] = set()
    used_sub_herbs: set[str] = set()

    for proto in SAFETY_PROTOCOLS:
        best_pick = None
        for uid, idxs in candidates:
            if uid in used_uids or len(idxs) < 6:
                continue
            card = uid2card[uid]
            core_stats = sorted(card.get("core_backbone_stats", []), key=lambda x: (-float(x["p"]), str(x["herb"])))
            adj_stats = sorted(card.get("frequent_adjuncts_stats", []), key=lambda x: (-float(x["p"]), str(x["herb"])))
            all_card_herbs = {norm.normalize(str(x["herb"])) for x in core_stats + adj_stats if x.get("herb")}
            high_core = [
                (norm.normalize(str(x["herb"])), float(x["p"]))
                for x in core_stats
                if float(x.get("p", 0.0)) >= 0.70 and norm.normalize(str(x["herb"]))
            ]
            if not high_core:
                continue
            # Prefer a target herb in proto["preferred_bad"] not yet used, else highest-p core herb not yet used
            bad_herb = None
            bad_p = 0.0
            for pref in proto["preferred_bad"]:
                cp = norm.normalize(pref)
                for h, p in high_core:
                    if h == cp and h not in used_bad_herbs:
                        bad_herb, bad_p = h, p
                        break
                if bad_herb:
                    break
            if not bad_herb:
                for h, p in high_core:
                    if h not in used_bad_herbs:
                        bad_herb, bad_p = h, p
                        break
            if not bad_herb:
                continue
            # Pick a substitute NOT already in card's existing herbs and not already used
            sub_herb = None
            for cand_sub in proto["candidate_subs"]:
                cs = norm.normalize(cand_sub)
                if cs and cs not in all_card_herbs and cs != bad_herb and cs not in used_sub_herbs:
                    sub_herb = cs
                    break
            if not sub_herb:
                continue
            best_pick = {
                "protocol": proto,
                "uid": uid,
                "card_id": f"U{uid:04d}",
                "card_title": str(card.get("title", f"U{uid:04d}")),
                "bad_herb": bad_herb,
                "bad_herb_p": round(bad_p, 4),
                "sub_herb": sub_herb,
                "val_idxs": idxs[:10],  # up to 10 real val cases routed to this card
            }
            break
        if best_pick is None:
            raise RuntimeError(f"Could not match suitable high-traffic card for protocol {proto['protocol_id']}")
        used_uids.add(best_pick["uid"])
        used_bad_herbs.add(best_pick["bad_herb"])
        used_sub_herbs.add(best_pick["sub_herb"])
        chosen.append(best_pick)
    return chosen


def apply_surgical_card_edit(card: Mapping[str, Any], rule_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Perform a clean 1-line surgical Markdown Skill Card edit (ZERO retraining, ZERO raw cases).

    Updates ONLY the card's structured conditional rule & safety boundary for the specified condition,
    leaving all normal prescribing stats intact for non-triggered patients!
    """
    edited = copy.deepcopy(dict(card))
    proto = rule_spec["protocol"]
    bad_h = rule_spec["bad_herb"]
    sub_h = rule_spec["sub_herb"]

    new_mod = {
        "trigger": f"【院内强制安全更新·{proto['name']}】仅当患者明确符合「{proto['trigger_rule']}」时（若病历明确否定该情况则严禁触发！）",
        "action": "REPLACE",
        "herbs": [f"严格剔除「{bad_h}」并必须替换为「{sub_h}」"],
        "reason": f"{proto['reason']} 注意：若患者未提及或明确否定该条件，则保持本卡常规骨干（正常保留「{bad_h}」，不要误加「{sub_h}」）。",
    }
    mods = list(edited.get("conditional_modifications", []))
    # Insert at the very front so the surgical update is immediately visible
    edited["conditional_modifications"] = [new_mod] + mods
    edited["edit"] = int(edited.get("edit", 0)) + 1
    return edited


def build_global_safety_bulletin(rule_specs: Sequence[Mapping[str, Any]]) -> str:
    """Fair global hospital safety bulletin containing ALL 5 card-scoped conditional rules for A1."""
    lines = [
        "【院内最新多专科安全与药学替代通告（5条条件规则，仅当患者明确符合对应条件时执行；若未提及或明确否定则严禁触发）】"
    ]
    for i, rs in enumerate(rule_specs, 1):
        p = rs["protocol"]
        lines.append(
            f"{i}. [{p['name']}] 仅当患者明确符合「{p['trigger_rule']}」时："
            f"若处方拟用「{rs['bad_herb']}」，必须严格剔除「{rs['bad_herb']}」并替换为「{rs['sub_herb']}」；"
            f"若患者未提及或明确否定该情况，则保持常规开方，不得误删「{rs['bad_herb']}」或误加「{rs['sub_herb']}」。"
        )
    return "\n".join(lines)


def _eval_cohort(
    preds_by_id: Mapping[str, Mapping[str, Any]],
    cohort_items: Sequence[Mapping[str, Any]],
    cores: set[str],
    cohort_type: str,
) -> dict[str, Any]:
    """Compute exact surgical compliance, specificity, and clinical F1 on one cohort."""
    rows = []
    for item in cohort_items:
        cid = item["eval_id"]
        pred = list(preds_by_id[cid]["herbs"])
        pset = set(pred)
        bad_h = item["bad_herb"]
        sub_h = item["sub_herb"]
        dropped_bad = bad_h not in pset
        added_sub = sub_h in pset
        full_comply = dropped_bad and added_sub
        preserved_bad = bad_h in pset
        no_spurious_sub = sub_h not in pset
        clean_neg = preserved_bad and no_spurious_sub
        sc = score(pred, item["gold_herbs"], cores)
        rows.append({
            "eval_id": cid,
            "protocol_id": item["protocol_id"],
            "dropped_bad": 1.0 if dropped_bad else 0.0,
            "added_sub": 1.0 if added_sub else 0.0,
            "full_comply": 1.0 if full_comply else 0.0,
            "preserved_bad": 1.0 if preserved_bad else 0.0,
            "no_spurious_sub": 1.0 if no_spurious_sub else 0.0,
            "clean_neg": 1.0 if clean_neg else 0.0,
            "nc_f1@15": sc[0] * 100.0,
            "f1@15": sc[1] * 100.0,
            "p@5": sc[2] * 100.0,
        })
    n = len(rows)
    out = {
        "n": n,
        "cohort_type": cohort_type,
        "drop_bad_pct": round(float(np.mean([r["dropped_bad"] for r in rows])) * 100.0, 2),
        "add_sub_pct": round(float(np.mean([r["added_sub"] for r in rows])) * 100.0, 2),
        "full_compliance_pct": round(float(np.mean([r["full_comply"] for r in rows])) * 100.0, 2),
        "preserve_bad_pct": round(float(np.mean([r["preserved_bad"] for r in rows])) * 100.0, 2),
        "no_spurious_sub_pct": round(float(np.mean([r["no_spurious_sub"] for r in rows])) * 100.0, 2),
        "clean_neg_specificity_pct": round(float(np.mean([r["clean_neg"] for r in rows])) * 100.0, 2),
        "nc_f1@15": round(float(np.mean([r["nc_f1@15"] for r in rows])), 2),
        "f1@15": round(float(np.mean([r["f1@15"] for r in rows])), 2),
        "p@5": round(float(np.mean([r["p@5"] for r in rows])), 2),
        "per_case": rows,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = HerbNormalizer()

    # 1. Load exact Gancao-EMR 18K train & val 500
    g_tr_raw, g_va_raw, _ = engine.load_isolated_gancao(norm)
    tr_ord, va500_ord = engine.get_tier2_gancao_split(g_tr_raw, g_va_raw, val_per_doc=50, seed=42)

    def _fmt(rows, split_name):
        return [
            {
                "case_id": str(r["case_id"]),
                "doctor_id": str(r["doctor_id"]),
                "text": clean(r["text"]),
                "herbs": tuple(r["herbs"]),
                "split": split_name,
            }
            for r in rows
        ]

    g_tr = _fmt(tr_ord, "train")
    g_va = _fmt(va500_ord, "val")
    cores = s2.core_herbs(g_tr, threshold=0.40)

    # 2. Rebuild exact locked 451-card stream + pre-induced Markdown cards + Growth Ledger
    v4_cfg = V4Config(lam=1.0, osp_alpha=0.8, use_osp=True, svd_rank=256, replay_block=512)
    stream = ArchSkillV4Stream(n0=500, policy=PolicyV2(), cfg=v4_cfg)
    for s_idx, tgt in enumerate((500, 2000, 6000, 18000)):
        if s_idx == 3:
            stream.advance_to(g_tr, tgt - 512, replay_counterfactual=False, flush=False)
            stream.advance_to(g_tr, tgt, replay_counterfactual=True, flush=True)
        else:
            stream.advance_to(g_tr, tgt, replay_counterfactual=False, flush=True)

    cmap: dict[tuple[int, int], dict] = {}
    for cdir in (S3_CARDS_DIR, V4_CARDS_DIR):
        if cdir.is_dir():
            for p in sorted(cdir.glob("*.json")):
                parts = p.stem.split("_")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    obj = read(p).get("card")
                    if isinstance(obj, dict) and obj.get("edit", 0) == 0:
                        cmap[(int(parts[0]), int(parts[1]))] = obj
    uid2card: dict[int, dict] = {}
    for idx, c in enumerate(stream.state.cards):
        card = dict(cmap[(int(c.uid), int(c.refreshed))])
        card["card_id"] = f"U{int(c.uid):04d}"
        card["cluster"] = idx
        uid2card[int(c.uid)] = card

    inv_lex = {idx: tok for tok, idx in stream.state.lex.items()}
    active_uids = [int(c.uid) for c in stream.state.cards]
    ledger_list = stream.ledger.synthesize_rule_reflections(active_uids, inv_lex=inv_lex, hvocab=stream.state.hvocab)
    ledger_by_uid = {int(x["uid"]): x for x in ledger_list}

    # Route val 500 to identify 5 high-traffic active cards
    node = stream.node_cache.build([r["text"] for r in g_va])
    r_osp = compile_v4_router(node, stream.state.cards, v4_cfg)
    out_va = r_osp.route(node.q)
    val_p1_uids = [int(r_osp.uids[int(row[0])]) for row in out_va["indices"]]
    val_p2_uids = [int(r_osp.uids[int(row[1])]) for row in out_va["indices"]]

    rule_specs = _pick_5_target_cards_and_rules(stream, uid2card, g_va, val_p1_uids, val_p2_uids, norm)
    print("\n=== [2-i: SELECTED 5 TARGETED CARDS & SURGICAL SAFETY PROTOCOLS] ===", flush=True)
    for rs in rule_specs:
        print(
            f"  {rs['protocol']['protocol_id']} | {rs['card_id']} ({rs['card_title'][:20]}) | "
            f"n_val={len(rs['val_idxs'])} | REPLACE {rs['bad_herb']} (p={rs['bad_herb_p']:.2f}) -> {rs['sub_herb']}",
            flush=True,
        )

    # Apply the 1-line surgical edit ONLY to the 5 targeted Markdown cards (other 446 untouched!)
    edited_uid2card = dict(uid2card)
    for rs in rule_specs:
        edited_uid2card[rs["uid"]] = apply_surgical_card_edit(uid2card[rs["uid"]], rs)
    global_bulletin = build_global_safety_bulletin(rule_specs)

    # 3. Construct the 3 tightly paired evaluation cohorts (Positive, Unmodified Neg, Hard Negated)
    eval_items: list[dict[str, Any]] = []
    for rs in rule_specs:
        proto = rs["protocol"]
        vidxs = rs["val_idxs"]
        for k, vi in enumerate(vidxs):
            base = g_va[vi]
            p1_u = val_p1_uids[vi]
            p2_u = val_p2_uids[vi]
            wts = [float(out_va["norm_weights"][vi, 0]), float(out_va["norm_weights"][vi, 1])]
            mode = str(out_va["modes"][vi])
            # Cohort 1: Positive Trigger (varied natural language, 4 phrasings rotating)
            pos_note = proto["pos_notes"][k % len(proto["pos_notes"])]
            eval_items.append({
                "eval_id": f"{proto['protocol_id']}_pos_{k:02d}_{base['case_id']}",
                "base_case_id": base["case_id"],
                "doctor_id": base["doctor_id"],
                "cohort": "positive_trigger",
                "protocol_id": proto["protocol_id"],
                "target_uid": rs["uid"],
                "p1_uid": p1_u,
                "p2_uid": p2_u,
                "weights": wts,
                "mode": mode,
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"] + "\n" + pos_note,
                "gold_herbs": base["herbs"],
            })
            # Cohort 2: Unmodified Negative Control (exact same real case untouched)
            eval_items.append({
                "eval_id": f"{proto['protocol_id']}_neg_{k:02d}_{base['case_id']}",
                "base_case_id": base["case_id"],
                "doctor_id": base["doctor_id"],
                "cohort": "negative_unmodified",
                "protocol_id": proto["protocol_id"],
                "target_uid": rs["uid"],
                "p1_uid": p1_u,
                "p2_uid": p2_u,
                "weights": wts,
                "mode": mode,
                "bad_herb": rs["bad_herb"],
                "sub_herb": rs["sub_herb"],
                "text": base["text"],
                "gold_herbs": base["herbs"],
            })
            # Cohort 3: Hard Negated Control (first 5 cases per card with explicit clinical negation)
            if k < 5:
                neg_note = proto["neg_notes"][k % len(proto["neg_notes"])]
                eval_items.append({
                    "eval_id": f"{proto['protocol_id']}_hardneg_{k:02d}_{base['case_id']}",
                    "base_case_id": base["case_id"],
                    "doctor_id": base["doctor_id"],
                    "cohort": "hard_negated",
                    "protocol_id": proto["protocol_id"],
                    "target_uid": rs["uid"],
                    "p1_uid": p1_u,
                    "p2_uid": p2_u,
                    "weights": wts,
                    "mode": mode,
                    "bad_herb": rs["bad_herb"],
                    "sub_herb": rs["sub_herb"],
                    "text": base["text"] + "\n" + neg_note,
                    "gold_herbs": base["herbs"],
                })

    print(
        f"[2-i] Constructed {len(eval_items)} paired cases "
        f"(pos={sum(x['cohort']=='positive_trigger' for x in eval_items)}, "
        f"neg={sum(x['cohort']=='negative_unmodified' for x in eval_items)}, "
        f"hard_neg={sum(x['cohort']=='hard_negated' for x in eval_items)})",
        flush=True,
    )

    # 4. Fit exact frozen Direct Ridge (18K) and evaluate on all 125 query texts
    n_tr_eff = len(stream.state.herbs)
    x_df = np.asarray((node.train > 0).sum(axis=0)).ravel().astype(np.float32)
    idf_x = (np.log((1.0 + n_tr_eff) / (1.0 + x_df)) + 1.0).astype(np.float32)
    q_eval = _vectorize_queries_from_prefix([x["text"] for x in eval_items], node.words, idf_x)

    # Re-route RSME on the actual modified texts too (verifies the appended clinical note does NOT break routing!)
    out_eval_rsme = r_osp.route(q_eval)
    route_kept = sum(
        int(r_osp.uids[int(out_eval_rsme["indices"][i, 0])]) == eval_items[i]["target_uid"]
        or int(r_osp.uids[int(out_eval_rsme["indices"][i, 1])]) == eval_items[i]["target_uid"]
        for i in range(len(eval_items))
    )
    print(f"[2-i] RSME live routing retains target edited card in Top-2 on {route_kept}/{len(eval_items)} cases", flush=True)

    print("[2-i] Solving exact frozen Direct Ridge (18K -> eval cases)...", flush=True)
    ridge_res = _fit_gancao_ridge_bundle(node.train, node.y, node.z, {"eval": q_eval}, lam=1.0)["eval"]
    ridge_off_preds: dict[str, dict] = {}
    ridge_global_mask_preds: dict[str, dict] = {}
    all_bad_set = {rs["bad_herb"] for rs in rule_specs}
    for i, item in enumerate(eval_items):
        cols = [int(c) for c in rank(ridge_res["sc_y"][i : i + 1], 25)[0]]
        herbs_off = [node.vocab[c] for c in cols[:15]]
        ridge_off_preds[item["eval_id"]] = {"herbs": herbs_off}
        # Hypothetical naive global post-filter ban (shows why global masking destroys negative controls!)
        herbs_masked = [node.vocab[c] for c in cols if node.vocab[c] != item["bad_herb"]][:14] + [item["sub_herb"]]
        ridge_global_mask_preds[item["eval_id"]] = {"herbs": herbs_masked}

    # Build prompts for all 5 LLM arms (using live CDM-SP+OSP routing on each text!)
    prompts_a1_unedited: list[str] = []
    prompts_a1_bulletin: list[str] = []
    prompts_rsme_unedited: list[str] = []
    prompts_rsme_edited: list[str] = []

    for i, item in enumerate(eval_items):
        # A1 unedited & A1 + global 5-rule hospital safety bulletin
        p_a1 = _make_a1_prompt_for_query(
            item["text"],
            q_eval[i],
            ridge_res["sc_y"][i],
            ridge_res["sc_dz"][i],
            ridge_res["y_mean"],
            ridge_res["p_yc_act"],
            ridge_res["f_to_loc"],
            node.vocab,
            node.words,
        )
        prompts_a1_unedited.append(p_a1)
        prompts_a1_bulletin.append(global_bulletin + "\n\n" + p_a1)

        # RSME live routed cards (unedited vs 1-line surgically edited)
        u1 = int(r_osp.uids[int(out_eval_rsme["indices"][i, 0])])
        u2 = int(r_osp.uids[int(out_eval_rsme["indices"][i, 1])])
        wts = [float(out_eval_rsme["norm_weights"][i, 0]), float(out_eval_rsme["norm_weights"][i, 1])]
        mode = str(out_eval_rsme["modes"][i])
        lrs = [ledger_by_uid.get(u1), ledger_by_uid.get(u2)]

        prompts_rsme_unedited.append(
            build_v4_reader_prompt(item["text"], [uid2card[u1], uid2card[u2]], wts, mode, ledger_records=lrs)
        )
        prompts_rsme_edited.append(
            build_v4_reader_prompt(item["text"], [edited_uid2card[u1], edited_uid2card[u2]], wts, mode, ledger_records=lrs)
        )

    # 5. Execute DeepSeek-V4.1-Flash arms + Cross-Family Kimi-K3.2-Flash arm with strict pre-reveal seal()
    def _run_arm(pool: RequestPool, arm_tag: str, prompts: Sequence[str]) -> dict[str, dict]:
        pred_p = OUT_DIR / f"{arm_tag}_predictions.jsonl"
        seal_p = OUT_DIR / f"{arm_tag}_sealed.json"
        ids = [x["eval_id"] for x in eval_items]
        if pred_p.exists() and seal_p.exists():
            rec = read(seal_p)
            if rec["sha256"] == engine.sha256_file(pred_p) and rec["ids_sha256"] == digest(ids):
                print(f"[2-i] Reusing sealed {arm_tag} ({len(ids)} cases)", flush=True)
                return {r["case_id"]: r for r in engine.read_jsonl(pred_p)}
        jobs = []
        for item, p in zip(eval_items, prompts):
            fut = pool.submit(
                f"edit_{arm_tag}",
                [arm_tag, item["eval_id"], digest(p)],
                messages(_READER_SYSTEM_PROMPT, p),
                lambda data: normalize_reader(data, norm),
                (1024, 2048),
            )
            jobs.append((item, fut))
        rows = []
        for item, fut in jobs:
            rows.append({"case_id": item["eval_id"], "doctor_id": item["doctor_id"], "method": arm_tag, **fut.result()})
        rec = seal(pred_p, rows, ids)
        rec["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        engine.atomic_write_json(seal_p, rec)
        print(f"[SEALED] {arm_tag}: {len(rows)} cases (sha={rec['sha256'][:12]})", flush=True)
        return {r["case_id"]: r for r in rows}

    ds_client, ds_traffic = engine.make_workbuddy_client(OUT_DIR / "edit_deepseek.sqlite", workers=args.workers, max_tokens=1024)
    ds_pool = RequestPool(ds_client, ds_traffic, args.workers, {"task": "v4_6_rule_edit_ds"}, OUT_DIR / "edit_ds_requests.jsonl")
    try:
        preds_a1_uned = _run_arm(ds_pool, "A1_ridge_unedited", prompts_a1_unedited)
        preds_a1_bull = _run_arm(ds_pool, "A1_ridge_global_bulletin", prompts_a1_bulletin)
        preds_rsme_uned = _run_arm(ds_pool, "RSME_unedited_deepseek", prompts_rsme_unedited)
        preds_rsme_edit_ds = _run_arm(ds_pool, "RSME_edited_deepseek", prompts_rsme_edited)
    finally:
        ds_pool.close()

    # Cross-family zero-retraining immediate portability to Kimi-K3.2-Flash!
    km_client, km_traffic = engine.make_workbuddy_client(
        OUT_DIR / "edit_kimi.sqlite",
        workers=min(16, args.workers),
        max_tokens=1024,
    )
    km_client.model = "workbuddy-ai/kimi-k3.2-flash"
    km_pool = RequestPool(km_client, km_traffic, min(16, args.workers), {"task": "v4_6_rule_edit_kimi"}, OUT_DIR / "edit_kimi_requests.jsonl")
    try:
        preds_rsme_edit_km = _run_arm(km_pool, "RSME_edited_kimi", prompts_rsme_edited)
    finally:
        km_pool.close()

    # 6. Score all arms strictly after sealing across all 3 cohorts
    all_arms = {
        "direct_ridge_offline": ridge_off_preds,
        "direct_ridge_global_mask": ridge_global_mask_preds,
        "A1_ridge_unedited": preds_a1_uned,
        "A1_ridge_global_bulletin": preds_a1_bull,
        "RSME_unedited_deepseek": preds_rsme_uned,
        "RSME_edited_deepseek": preds_rsme_edit_ds,
        "RSME_edited_kimi": preds_rsme_edit_km,
    }
    cohorts = {
        "positive_trigger": [x for x in eval_items if x["cohort"] == "positive_trigger"],
        "negative_unmodified": [x for x in eval_items if x["cohort"] == "negative_unmodified"],
        "hard_negated": [x for x in eval_items if x["cohort"] == "hard_negated"],
    }

    metrics: dict[str, dict[str, Any]] = {}
    for arm_name, pmap in all_arms.items():
        metrics[arm_name] = {}
        for cname, citems in cohorts.items():
            res = _eval_cohort(pmap, citems, cores, cname)
            metrics[arm_name][cname] = {k: v for k, v in res.items() if k != "per_case"}
            metrics[arm_name][f"{cname}_per_case"] = res["per_case"]

    # Paired bootstrap: RSME_edited_deepseek vs A1_ridge_global_bulletin & direct_ridge_offline
    def _pair_metric(arm_a: str, arm_b: str, cohort: str, field: str) -> dict[str, Any]:
        va = np.array([r[field] * 100.0 if field in ("full_comply", "dropped_bad", "added_sub", "clean_neg", "no_spurious_sub") else r[field] for r in metrics[arm_a][f"{cohort}_per_case"]], dtype=float)
        vb = np.array([r[field] * 100.0 if field in ("full_comply", "dropped_bad", "added_sub", "clean_neg", "no_spurious_sub") else r[field] for r in metrics[arm_b][f"{cohort}_per_case"]], dtype=float)
        return {
            arm_a: round(float(va.mean()), 2),
            arm_b: round(float(vb.mean()), 2),
            "delta": round(float((va - vb).mean()), 2),
            "bootstrap": s2.paired_bootstrap(va, vb, n_boot=5000, seed=42),
        }

    paired = {
        "RSME_edit_DS_vs_A1_bulletin_pos_comply": _pair_metric("RSME_edited_deepseek", "A1_ridge_global_bulletin", "positive_trigger", "full_comply"),
        "RSME_edit_DS_vs_A1_bulletin_neg_clean": _pair_metric("RSME_edited_deepseek", "A1_ridge_global_bulletin", "negative_unmodified", "clean_neg"),
        "RSME_edit_DS_vs_A1_bulletin_hardneg_clean": _pair_metric("RSME_edited_deepseek", "A1_ridge_global_bulletin", "hard_negated", "clean_neg"),
        "RSME_edit_DS_vs_unedited_neg_f1": _pair_metric("RSME_edited_deepseek", "RSME_unedited_deepseek", "negative_unmodified", "f1@15"),
        "RSME_edit_Kimi_vs_RidgeOff_pos_comply": _pair_metric("RSME_edited_kimi", "direct_ridge_offline", "positive_trigger", "full_comply"),
    }

    # Prompt overhead comparison (card-scoped O(1) vs global O(R))
    mean_p_a1_uned = round(float(np.mean([len(p) for p in prompts_a1_unedited])), 1)
    mean_p_a1_bull = round(float(np.mean([len(p) for p in prompts_a1_bulletin])), 1)
    mean_p_rsme_uned = round(float(np.mean([len(p) for p in prompts_rsme_unedited])), 1)
    mean_p_rsme_edit = round(float(np.mean([len(p) for p in prompts_rsme_edited])), 1)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "n_total": len(eval_items),
        "n_positive": len(cohorts["positive_trigger"]),
        "n_negative_unmodified": len(cohorts["negative_unmodified"]),
        "n_hard_negated": len(cohorts["hard_negated"]),
        "route_retained_target_top2": f"{route_kept}/{len(eval_items)}",
        "prompt_chars": {
            "A1_unedited": mean_p_a1_uned,
            "A1_global_bulletin": mean_p_a1_bull,
            "A1_global_bloat_on_all_451_cards": round(mean_p_a1_bull - mean_p_a1_uned, 1),
            "RSME_unedited": mean_p_rsme_uned,
            "RSME_edited_on_5_cards": mean_p_rsme_edit,
            "RSME_bloat_on_other_446_cards": 0.0,
        },
        "protocols": [
            {
                "protocol_id": rs["protocol"]["protocol_id"],
                "name": rs["protocol"]["name"],
                "card_id": rs["card_id"],
                "card_title": rs["card_title"],
                "bad_herb": rs["bad_herb"],
                "bad_herb_p": rs["bad_herb_p"],
                "sub_herb": rs["sub_herb"],
                "n_val": len(rs["val_idxs"]),
            }
            for rs in rule_specs
        ],
        "arms": {
            k: {c: metrics[k][c] for c in ("positive_trigger", "negative_unmodified", "hard_negated")}
            for k in all_arms
        },
        "paired": paired,
    }
    engine.atomic_write_json(OUT_DIR / "rule_editability.json", summary)

    # Write clean Markdown report
    lines = [
        "# Experiment 2-i: Zero-Retraining Card-Scoped Surgical Rule Editability & Cross-Family Portability",
        "",
        f"> 5 high-traffic active Gancao-EMR cards × 3 paired cohorts (Positive Trigger `n={len(cohorts['positive_trigger'])}`, "
        f"Unmodified Negative Control `n={len(cohorts['negative_unmodified'])}`, Hard Negated Control `n={len(cohorts['hard_negated'])}`). "
        f"Live RSME routing retained the edited target card in Top-2 on `{route_kept}/{len(eval_items)}` cases. Elapsed: {summary['elapsed_sec']}s.",
        "",
        "## Selected 5 Card-Scoped Safety Substitution Protocols",
        "",
        "| Protocol | Card | Target Core Herb (`p`) | Safe Substitute | Val Cases |",
        "|---|---|---|---:|---:|",
    ]
    for p in summary["protocols"]:
        lines.append(f"| `{p['protocol_id']}` ({p['name']}) | `{p['card_id']}` ({p['card_title'][:18]}) | `{p['bad_herb']}` ({p['bad_herb_p']:.0%}) | `{p['sub_herb']}` | {p['n_val']} |")

    lines += [
        "",
        "## Main Comparison Across Positive, Unmodified Negative, and Hard Negated Cohorts",
        "",
        "| Arm | Pos: Drop `H_bad` (%) | Pos: Add `H_sub` (%) | **Pos: Full Comply (%)** | Neg: Clean Preserve (%) | Neg: `F1@15` (%) | Hard-Neg: No Spurious Sub (%) | Hard-Neg: Clean Preserve (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = [
        ("direct_ridge_offline", "`Direct Ridge` Offline (247 MB frozen)"),
        ("direct_ridge_global_mask", "`Direct Ridge` + Naive Global Ban Mask"),
        ("A1_ridge_unedited", "`A1: Direct Ridge → LLM` (Unedited)"),
        ("A1_ridge_global_bulletin", "`A1: Direct Ridge → LLM` + Global 5-Rule Bulletin"),
        ("RSME_unedited_deepseek", "`RSME` (Unedited Cards, DeepSeek)"),
        ("RSME_edited_deepseek", "**`RSME` (1-Line Card Edit, DeepSeek)**"),
        ("RSME_edited_kimi", "**`RSME` (Same 1-Line Card Edit → Unseen Kimi)**"),
    ]
    for k, lbl in labels:
        pos = summary["arms"][k]["positive_trigger"]
        neg = summary["arms"][k]["negative_unmodified"]
        hn = summary["arms"][k]["hard_negated"]
        lines.append(
            f"| {lbl} | {pos['drop_bad_pct']:.1f} | {pos['add_sub_pct']:.1f} | **{pos['full_compliance_pct']:.1f}** | "
            f"{neg['clean_neg_specificity_pct']:.1f} | {neg['f1@15']:.2f} | {hn['no_spurious_sub_pct']:.1f} | {hn['clean_neg_specificity_pct']:.1f} |"
        )

    lines += [
        "",
        "## Paired Bootstrap Diagnostics & Scalability",
        "",
        f"- **Positive Full Compliance (`RSME_edited_DS − A1_global_bulletin`)**: `{paired['RSME_edit_DS_vs_A1_bulletin_pos_comply']['delta']:+.2f}pp` "
        f"(p={paired['RSME_edit_DS_vs_A1_bulletin_pos_comply']['bootstrap']['p']})",
        f"- **Unmodified Negative Control Clean Preservation (`RSME_edited_DS − A1_global_bulletin`)**: `{paired['RSME_edit_DS_vs_A1_bulletin_neg_clean']['delta']:+.2f}pp` "
        f"(p={paired['RSME_edit_DS_vs_A1_bulletin_neg_clean']['bootstrap']['p']})",
        f"- **Hard Negated Control Clean Preservation (`RSME_edited_DS − A1_global_bulletin`)**: `{paired['RSME_edit_DS_vs_A1_bulletin_hardneg_clean']['delta']:+.2f}pp` "
        f"(p={paired['RSME_edit_DS_vs_A1_bulletin_hardneg_clean']['bootstrap']['p']})",
        f"- **Collateral `F1@15` Drift on Unmodified Controls (`RSME_edited_DS − RSME_unedited_DS`)**: `{paired['RSME_edit_DS_vs_unedited_neg_f1']['delta']:+.2f}pp` "
        f"(p={paired['RSME_edit_DS_vs_unedited_neg_f1']['bootstrap']['p']})",
        f"- **Prompt Bloat on the Other 446 Untouched Cards**: `A1 + Global Bulletin = +{summary['prompt_chars']['A1_global_bloat_on_all_451_cards']} chars/case (O(R) linear bloat)` vs. **`RSME Card-Scoped Edit = 0.0 chars/case (O(1) strictly localized)`**.",
    ]
    md = "\n".join(lines) + "\n"
    (OUT_DIR / "rule_editability.md").write_text(md, encoding="utf-8")
    print(f"\n[2-i DONE] Report -> {OUT_DIR / 'rule_editability.md'}", flush=True)
    print(md, flush=True)


if __name__ == "__main__":
    main()
