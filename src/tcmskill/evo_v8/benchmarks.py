from __future__ import annotations

import ast
import collections
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from tcmskill.evo_v8.spec import DomainSpec, FrozenRoutingKey, SkillLibrary, SkillSOP

# =============================================================================
# 1. TCM-SD (Modern Inpatient TCM EMRs — Set Composition over 37 GB/T / Zhu Wenfeng Factors)
# =============================================================================

ZHU_WENFENG_LOC_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("心", ("心",)),
    ("肺", ("肺",)),
    ("脾", ("脾", "中气")),
    ("肝", ("肝",)),
    ("肾", ("肾", "髓海")),
    ("胃", ("胃", "中阻")),
    ("胆", ("胆",)),
    ("大肠", ("大肠", "肠")),
    ("胞宫", ("胞宫",)),
    ("表", ("袭表", "外袭", "肺卫")),
    ("肌肤", ("蕴肤", "肌肤")),
    ("经络", ("络", "痹阻", "湿痹")),
    ("清窍", ("蒙窍", "清窍", "神窍", "上蒙", "闭窍", "上扰")),
    ("脉", ("心脉",)),
    ("下焦", ("下注",)),
)

ZHU_WENFENG_NAT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("气虚", ("气虚", "气血两虚", "气血亏虚", "气血不足", "气阴两虚", "气阴亏虚", "中气不足", "中气下陷", "气不摄血", "脾胃虚弱", "肺卫不固")),
    ("血虚", ("血虚", "气血两虚", "气血亏虚", "气血不足")),
    ("阴虚", ("阴虚", "气阴两虚", "气阴亏虚", "肝阴不足", "髓海不足")),
    ("阳虚", ("阳虚", "虚寒", "心阳不振")),
    ("正虚", ("正虚", "两虚", "亏虚", "亏损", "虚弱", "肾虚", "心虚胆怯", "肾不纳气")),
    ("津亏", ("津亏", "津伤", "燥")),
    ("气滞", ("气滞", "气郁", "肝郁", "不和", "肝气犯胃", "痰气交阻", "气血失调")),
    ("气陷", ("下陷",)),
    ("不摄", ("不摄", "血溢")),
    ("血瘀", ("血瘀", "瘀血", "瘀阻", "瘀结", "瘀滞", "痰瘀", "毒瘀", "心脉痹阻")),
    ("血热", ("血热",)),
    ("痰", ("痰",)),
    ("湿", ("湿",)),
    ("水泛", ("水泛",)),
    ("寒", ("寒",)),
    ("热", ("热", "火")),
    ("风", ("风",)),
    ("毒", ("毒",)),
    ("食积", ("饮食积滞",)),
    ("阳亢", ("阳亢", "上亢", "肝亢")),
    ("外伤", ("外伤",)),
    ("心肾不交", ("心肾不交",)),
)

# Concise authoritative seed definitions for the 37 GB/T 16751.2 / Zhu Wenfeng syndrome elements
TCM_FACTOR_SEED_DEFS: dict[str, str] = {
    "心": "病位在心：常见心悸、胸闷、心胸痛、失眠多梦、神志不安、心衰或心脉病变。",
    "肺": "病位在肺：常见咳嗽、咯痰、喘息、气短、胸闷、鼻塞咽喉或呼吸系统病变。",
    "脾": "病位在脾：常见纳呆、腹胀、便溏、肢倦乏力、浮肿或运化失职表现。",
    "肝": "病位在肝：常见胁痛、情志抑郁或急躁易怒、眩晕、目涩、抽搐、筋脉拘急或经血不调。",
    "肾": "病位在肾：常见腰膝酸软、耳鸣健忘、夜尿频或尿闭、水肿、发脱齿摇、生殖衰退或久病及肾。",
    "胃": "病位在胃：常见胃脘胀痛、嗳气泛酸、恶心呕吐、嘈杂、纳差或中焦受纳失常。",
    "胆": "病位在胆：常见口苦、胁痛、黄疸、胆怯易惊或胆腑湿热郁滞表现。",
    "大肠": "病位在大肠：常见便秘、腹痛泄泻、里急后重、脓血便或肛肠传导失常。",
    "胞宫": "病位在胞宫：常见经行腹痛、崩漏带下、癥瘕积聚或产后胞宫瘀滞病变。",
    "表": "病位在肌表卫分：新感外邪，常见恶寒发热、头身痛、无汗或汗出恶风、脉浮。",
    "肌肤": "病位在肌肤皮毛：常见皮疹、红斑、瘙痒、疮疡肿痛、糜烂渗液等皮肤局部病变。",
    "经络": "病位在经络肢节：常见肢体麻木、关节痹痛屈伸不利、半身不遂、口眼歪斜。",
    "清窍": "病位在头目清窍/神窍：常见头晕目眩、头重如蒙、神识昏蒙、嗜睡、言语謇涩或突然昏仆。",
    "脉": "病位在心脉血脉：常见胸痛彻背、心痛阵作、脉涩结代或血脉痹阻。",
    "下焦": "病位在下焦（二阴/膀胱/肛肠）：常见尿频急涩痛、会阴/肛周红肿坠痛、带下黄臭或下肢沉重。",
    "气虚": "病性气虚：元气/脏气不足，常见神疲乏力、少气懒言、动则气喘、自汗、舌淡、脉虚弱。",
    "血虚": "病性血虚：营血亏虚失养，常见面色淡白或萎黄、唇甲淡白、头晕眼花、心悸失眠、脉细。",
    "阴虚": "病性阴虚：阴液亏少失润，常见口咽干燥、五心烦热、潮热盗汗、舌红少苔或无苔、脉细数。",
    "阳虚": "病性阳虚：阳气虚衰失温，常见畏寒肢冷、面色苍白、喜暖蜷卧、小便清长、舌淡胖、脉沉迟无力。",
    "正虚": "病性正气亏虚（精血阴阳俱虚或久病体虚）：常见神疲消瘦、久病劳损、抗邪无力、脉弱。",
    "津亏": "病性津液亏耗/燥：常见口渴咽干、皮肤干燥、大便干结、舌干少津。",
    "气滞": "病性气机郁滞：常见胸胁胃脘胀闷窜痛、善太息、嗳气则舒、情志不畅、脉弦。",
    "气陷": "病性中气下陷：气虚升举无力，常见脘腹坠胀、内脏下垂、久泻脱肛、气短乏力。",
    "不摄": "病性气虚不摄/失固：常见各种慢性出血（便血、尿血、崩漏、紫癜）、滑泄或汗漏不止。",
    "血瘀": "病性瘀血阻滞：常见固定刺痛、痛处拒按、肿块/肿瘤、肌肤甲错、面色晦暗、舌紫暗或有瘀斑、脉涩。",
    "血热": "病性血分有热：常见身热夜甚、迫血妄行（出血色鲜红）、斑疹紫红、心烦、舌红绛、脉数。",
    "痰": "病性痰浊内停：常见咳嗽咯痰、胸脘痞闷、头重昏蒙、喉中痰鸣、肢麻、苔腻、脉滑。",
    "湿": "病性湿邪困阻：常见身重困倦、头重如裹、纳呆脘痞、大便黏腻或溏泄、浮肿、苔腻、脉濡滑。",
    "水泛": "病性水饮停聚泛滥：常见全身或下肢明显水肿、胸腹水、尿少、喘息不得平卧、舌淡胖苔白滑。",
    "寒": "病性寒邪凝滞：常见恶寒畏冷、痛处冷痛得温则减、分泌物清稀色白、舌淡苔白、脉紧或迟。",
    "热": "病性火热炽盛：常见发热烦渴、面红目赤、尿短赤、便秘、疮肿热痛、舌红苔黄、脉数。",
    "风": "病性风邪袭扰或内风动越：常见起病急骤、游走疼痛、瘙痒、眩晕震颤、抽搐、口眼歪斜、半身不遂。",
    "毒": "病性邪毒蕴结（热毒/湿毒/癌毒）：常见恶性肿瘤、疮疡化脓溃烂、高热剧痛、病情凶险缠绵。",
    "食积": "病性饮食积滞：常见脘腹胀满拒按、嗳腐吞酸、厌食呕吐、大便酸臭、苔厚腻、脉滑。",
    "阳亢": "病性肝阳上亢：阴虚于下、阳亢于上，常见眩晕耳鸣、头目胀痛、面红目赤、急躁易怒、血压升高、脉弦有力。",
    "外伤": "病性外伤损络：明确跌打损伤、骨折、手术外伤史所致的局部肿痛瘀血。",
    "心肾不交": "复合非加和病机：心火上炎与肾阴亏虚互不相济，常见顽固失眠、心烦心悸、腰膝酸软、潮热盗汗、舌红少苔。",
}


def decompose_tcm_syndrome(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Map an official TCM-SD syndrome name onto GB/T 16751.2 / Zhu Wenfeng (Location, Nature) elements."""
    locs = sorted({k for k, pats in ZHU_WENFENG_LOC_RULES if any(p in name for p in pats)})
    nats = sorted({k for k, pats in ZHU_WENFENG_NAT_RULES if any(p in name for p in pats)})
    if any(x in nats for x in ("气虚", "血虚", "阴虚", "阳虚")) and "正虚" in nats:
        nats.remove("正虚")
    return tuple(locs), tuple(nats)


def tcm_factor_skill_id(factor: str) -> str:
    loc_names = {k for k, _ in ZHU_WENFENG_LOC_RULES}
    grp = "loc" if factor in loc_names else "nat"
    return f"tcm_{grp}_{factor}"


def format_tcmsd_emr_untruncated(rec: dict[str, Any], *, mask_disease_shortcut: bool = False) -> str:
    """ZERO-TRUNCATION TCM-SD inpatient EMR formatter (max len ~3,722 chars)."""
    parts: list[str] = []
    if (not mask_disease_shortcut) and rec.get("lcd_name"):
        parts.append(f"病名：{str(rec['lcd_name']).strip()}")
    if rec.get("chief_complaint"):
        parts.append(f"主诉：{str(rec['chief_complaint']).strip()}")
    if rec.get("description"):
        parts.append(f"现病史：{str(rec['description']).strip()}")
    if rec.get("detection"):
        parts.append(f"四诊：{str(rec['detection']).strip()}")
    return "\n".join(parts)


def decode_tcmsd_factors(
    pred_factors: set[str],
    syn_to_factors: dict[str, set[str]],
    *,
    extra_penalty: float = 0.35,
    miss_penalty: float = 0.65,
    seen_bias_penalty: float = 0.0,
    seen_syndromes: set[str] | None = None,
) -> list[tuple[str, float]]:
    """Symbolic penalized set-match GZSL decoder over all 148 official TCM-SD syndromes.

    All tie-breaks are deterministic by syndrome name (zero unseen label leakage).
    """
    scored: list[tuple[str, float]] = []
    seen_set = seen_syndromes or set()
    for syn, gf in syn_to_factors.items():
        if not gf:
            continue
        inter = len(pred_factors & gf)
        miss = len(gf - pred_factors)
        extra = len(pred_factors - gf)
        # Penalized F1-like similarity with asymmetric miss/extra penalties
        denom = inter + miss_penalty * miss + extra_penalty * extra
        score = (inter / denom) if denom > 0 else 0.0
        if seen_bias_penalty and syn in seen_set:
            score -= seen_bias_penalty
        scored.append((syn, score))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    return scored


def _load_json_lines(path: Path) -> list[dict[str, Any]]:
    txt = path.read_text(encoding="utf-8").strip()
    if txt.startswith("["):
        return json.loads(txt)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


def load_tcmsd_benchmark(
    data_dir: Path | str = Path("data/external/TCM-SD"),
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Load TCM-SD train + dev ONLY (test.json strictly SEALED!) with ZERO truncation and disjoint GZSL splits."""
    d = Path(data_dir)
    vocab = [l.strip() for l in (d / "syndrome_vocab.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    kb_list = _load_json_lines(d / "syndrome_knowledge.json")
    kb_by_name = {str(x["Name"]).strip(): x for x in kb_list if x.get("Name")}
    tr = _load_json_lines(d / "train.json")
    dv = _load_json_lines(d / "dev.json")

    syn_sig = {s: decompose_tcm_syndrome(s) for s in vocab}
    syn_factors = {s: set(sig[0]) | set(sig[1]) for s, sig in syn_sig.items()}
    all_factors = sorted({f for fs in syn_factors.values() for f in fs})

    # Build DomainSpec seed library (37 atomic Zhu Wenfeng / GB/T 16751.2 skills)
    loc_set = {k for k, _ in ZHU_WENFENG_LOC_RULES}
    seed_lib = SkillLibrary(domain="tcm_sd")
    for f in all_factors:
        sid = tcm_factor_skill_id(f)
        grp = "location" if f in loc_set else "nature"
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="tcm_sd", canonical_name=f, group=grp),
                seed_definition=TCM_FACTOR_SEED_DEFS.get(f, f"中医证素：{f}"),
                seed_source="GB/T 16751.2 & Zhu Wenfeng Syndrome Elements",
            )
        )

    spec = DomainSpec(
        domain="tcm_sd",
        spec_source="TCM-SD syndrome_knowledge.json (148/148) + GB/T 16751.2 / Zhu Wenfeng 37 elements",
        composition_type="set",
        invertibility="exact",
        custom_adapter_note="Regex parser mapping 148 official names -> 37 GB/T elements (23 synonym groups disclosed).",
        seed_library=seed_lib,
    )

    # Disjoint GZSL partition: train_seen (98) / dev_unseen (25) / test_unseen (25, reserved sealed)
    # Require >=4 dev examples and 100% atomic factor coverage in train_seen
    dv_cnt = collections.Counter(x["norm_syndrome"] for x in dv)
    elig = sorted(s for s in vocab if dv_cnt[s] >= 4)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(elig))
    picked_unseen: list[str] = []
    for idx in perm:
        cand = elig[int(idx)]
        rem = [s for s in vocab if s not in picked_unseen and s != cand]
        rem_f = set().union(*(syn_factors[s] for s in rem))
        if syn_factors[cand] <= rem_f:
            picked_unseen.append(cand)
        if len(picked_unseen) == 50:
            break

    dev_unseen_syns = sorted(picked_unseen[:25])
    test_unseen_syns = sorted(picked_unseen[25:50])
    train_seen_syns = sorted(set(vocab) - set(dev_unseen_syns) - set(test_unseen_syns))
    assert not (set(dev_unseen_syns) & set(test_unseen_syns)), "dev_unseen and test_unseen MUST be strictly disjoint!"

    # Verify 100% unseen factor coverage in train_seen
    seen_f = set().union(*(syn_factors[s] for s in train_seen_syns))
    assert all(syn_factors[s] <= seen_f for s in dev_unseen_syns), "dev_unseen has uncovered factors!"
    assert all(syn_factors[s] <= seen_f for s in test_unseen_syns), "test_unseen has uncovered factors!"

    # Cross-Disease OOD split (hold out 25% of diseases, 100% seen syndromes)
    all_lcds = sorted({x["lcd_name"] for x in tr})
    rng_cd = np.random.default_rng(seed)
    held_lcds = set(rng_cd.choice(all_lcds, size=int(len(all_lcds) * 0.25), replace=False).tolist())

    return {
        "spec": spec,
        "vocab": vocab,
        "kb_by_name": kb_by_name,
        "syn_sig": syn_sig,
        "syn_factors": syn_factors,
        "train_all": tr,
        "dev_all": dv,
        "train_seen_syns": train_seen_syns,
        "dev_unseen_syns": dev_unseen_syns,
        "test_unseen_syns_reserved": test_unseen_syns,
        "cross_disease_held_lcds": sorted(held_lcds),
    }


# =============================================================================
# 2. MedCalc-Bench-v1.2 (Western Clinical Calculators — Functional Composition over 38 Shared Variables)
# =============================================================================

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")[:48]


def load_medcalc_benchmark(
    train_csv: Path | str = Path("data/external/MedCalc-Bench-v1.2/train_data_11_18_final.csv"),
    *,
    seed: int = 42,
    n_held_out_calcs: int = 20,
) -> dict[str, Any]:
    """Load MedCalc-Bench-v1.2 train ONLY (test_data_11_18_final.csv strictly SEALED!), ZERO note truncation."""
    p = Path(train_csv)
    rows: list[dict[str, Any]] = []
    var_calcs: dict[str, set[str]] = collections.defaultdict(set)
    calc_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    with p.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row = dict(r)
            # Parse exact variable-level gold from Relevant Entities (ZERO hand-guessing!)
            try:
                ent = ast.literal_eval(row["Relevant Entities"])
                ent_norm = {str(k).strip().lower(): v for k, v in ent.items()} if isinstance(ent, dict) else {}
            except (ValueError, SyntaxError):
                ent_norm = {}
            row["parsed_entities"] = ent_norm
            rows.append(row)
            cn = row["Calculator Name"]
            calc_rows[cn].append(row)
            for k in ent_norm:
                var_calcs[k].add(cn)

    shared_vars = sorted([v for v, cs in var_calcs.items() if len(cs) >= 2])
    seed_lib = SkillLibrary(domain="medcalc")
    for v in shared_vars:
        sid = f"mc_var_{_slug(v)}"
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="medcalc", canonical_name=v, group="shared_variable"),
                seed_definition=(
                    f"Extract clinical variable '{v}' from the full patient note with exact numeric value, "
                    f"unit normalization per official MDCalc formula, and strict negation/temporal verification."
                ),
                seed_source="MedCalc-Bench-v1.2 Relevant Entities & MDCalc Official Specs",
            )
        )

    spec = DomainSpec(
        domain="medcalc",
        spec_source="MDCalc official formulas + MedCalc-Bench-v1.2 Relevant Entities (38 shared variables across 50/55 calcs)",
        composition_type="functional",
        invertibility="exact",
        custom_adapter_note="Exact variable-level gold parsed verbatim from Relevant Entities; verbatim formula LCP from disjoint train.",
        seed_library=seed_lib,
    )

    # Disjoint Cross-Calculator Split: Set A (35 calcs) -> Held-Out Set B (20 calcs), Note-ID isolated
    all_calcs = sorted(calc_rows.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_calcs))
    calc_set_b = sorted(all_calcs[int(i)] for i in perm[:n_held_out_calcs])
    calc_set_a = sorted(set(all_calcs) - set(calc_set_b))

    return {
        "spec": spec,
        "rows": rows,
        "shared_vars": shared_vars,
        "var_calcs": {k: sorted(v) for k, v in var_calcs.items()},
        "calc_set_a": calc_set_a,
        "calc_set_b": calc_set_b,
        "max_note_chars": max(len(str(r["Patient Note"])) for r in rows),
    }


# =============================================================================
# 3. LEDGAR (SEC Corporate Contract Law — Identity Composition Control + M=100 Scale + Leakage Audit)
# =============================================================================

_LEDGAR_STOP = {"other", "general", "rights", "terms", "provisions", "agreements", "contracts"}


def audit_ledgar_lexical_cue(clause_text: str, label_name: str) -> dict[str, bool]:
    """Classify whether a LEDGAR clause leaks its label phrase or a 5-char label stem."""
    tl = clause_text.lower()
    ll = label_name.lower()
    has_exact = ll in tl
    toks = [w for w in re.findall(r"[a-z]+", ll) if len(w) >= 5 and w not in _LEDGAR_STOP]
    has_stem = has_exact or any(w[:5] in tl for w in toks)
    return {
        "has_exact_label": has_exact,
        "has_stem_label": has_stem,
        "is_hard_no_label_cue": not has_stem,
    }


def load_ledgar_benchmark(
    data_dir: Path | str = Path("data/external/LexGLUE/ledgar"),
) -> dict[str, Any]:
    """Load LEDGAR train + val ONLY (test.parquet strictly SEALED!), ZERO truncation, with leakage stratification."""
    import pyarrow.parquet as pq

    d = Path(data_dir)
    t_tr = pq.read_table(d / "train.parquet")
    t_va = pq.read_table(d / "val.parquet")
    meta = json.loads(t_tr.schema.metadata[b"huggingface"].decode("utf-8"))
    label_names: list[str] = list(meta["info"]["features"]["label"]["names"])

    seed_lib = SkillLibrary(domain="ledgar")
    for idx, name in enumerate(label_names):
        sid = f"ledgar_{idx:03d}_{_slug(name)}"
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="ledgar", canonical_name=name, group="sec_clause"),
                seed_definition=(
                    f"SEC material contract provision category '{name}': classify a contract clause into '{name}' "
                    f"when its primary operative legal function governs {name.lower()} obligations or terms."
                ),
                seed_source="LexGLUE LEDGAR Official SEC EDGAR 100-Class Taxonomy",
            )
        )

    spec = DomainSpec(
        domain="ledgar",
        spec_source="LexGLUE LEDGAR (Tuggener et al., 2020) — 100 SEC Material Contract Provision Categories",
        composition_type="identity",
        invertibility="identity_trivial",
        custom_adapter_note="Standardized 1-sentence legal seed definitions per SEC category; Hard No-Label-Cue subset audited.",
        seed_library=seed_lib,
    )

    tr_rows = t_tr.to_pylist()
    va_rows = t_va.to_pylist()
    hard_val_indices: list[int] = []
    for i, r in enumerate(va_rows):
        flags = audit_ledgar_lexical_cue(r["text"], label_names[int(r["label"])])
        r.update(flags)
        r["label_name"] = label_names[int(r["label"])]
        if flags["is_hard_no_label_cue"]:
            hard_val_indices.append(i)

    return {
        "spec": spec,
        "label_names": label_names,
        "train_rows": tr_rows,
        "val_rows": va_rows,
        "hard_val_indices": hard_val_indices,
        "max_val_chars": max(len(str(r["text"])) for r in va_rows),
    }


# =============================================================================
# 4. TREC Clinical Trials 2021 (Western Clinical Trial Eligibility — Boolean Composition over 12 Clinical Skills)
#    Note: 2022_processed.parquet remains STRICTLY SEALED as blind test set!
# =============================================================================

TREC_CT_CRITERION_SKILLS: tuple[tuple[str, str, str], ...] = (
    (
        "trec_crit_diagnosis_match",
        "Primary Diagnosis & Histology Match",
        "Verify whether the patient's confirmed primary disease/histology/pathology matches the trial's target condition (not merely a related organ or secondary symptom).",
    ),
    (
        "trec_crit_stage_severity",
        "Disease Stage, Severity & Subtype",
        "Check disease stage, grade, recurrence/refractory status, and clinical severity thresholds required by inclusion criteria.",
    ),
    (
        "trec_crit_demographics",
        "Age & Sex Demographics",
        "Verify exact numeric age bounds (years/months) and biological sex eligibility constraints against the patient vignette.",
    ),
    (
        "trec_crit_prior_therapy",
        "Prior Therapy, Lines & Washout",
        "Evaluate prior medications, surgeries, chemotherapy/radiation lines, and prohibited or required washout intervals.",
    ),
    (
        "trec_crit_labs_organ",
        "Organ Function & Laboratory Thresholds",
        "Compare reported lab values (renal, hepatic, hematologic, glycemic, cardiac EF) against explicit numeric cutoffs.",
    ),
    (
        "trec_crit_comorbidity_excl",
        "Comorbidity & Contraindication Exclusions",
        "Check whether the patient's concurrent medical conditions, infections, CNS involvement, or allergies trigger an explicit exclusion criterion.",
    ),
    (
        "trec_crit_performance_status",
        "Functional & Performance Status (ECOG/KPS)",
        "Assess patient mobility, daily functioning, and ECOG/Karnofsky performance implications from the clinical vignette.",
    ),
    (
        "trec_crit_biomarker_imaging",
        "Biomarker, Genetic & Imaging Criteria",
        "Verify required or excluded molecular biomarkers, mutations, receptor status, or specific imaging findings.",
    ),
    (
        "trec_crit_acute_timing",
        "Temporal Window & Acuity (Acute vs Chronic)",
        "Distinguish acute/recent onset windows vs chronic/stable disease duration requirements stated in the trial protocol.",
    ),
    (
        "trec_crit_reproductive_preg",
        "Pregnancy & Reproductive Exclusions",
        "Check pregnancy, lactation, childbearing potential, and contraception criteria when applicable to the patient.",
    ),
    (
        "trec_crit_intervention_fit",
        "Intervention & Trial Setting Compatibility",
        "Check whether the trial's intervention modality (preventive/screening vs diagnostic vs therapeutic, inpatient vs outpatient) fits the patient's current clinical situation.",
    ),
    (
        "trec_crit_missing_info",
        "Missing Information & Partial-Match Boundary",
        "Distinguish 'definitely relevant' (all major criteria satisfied, zero clear exclusions), 'possibly relevant' (primary disease fits but key criteria are unmentioned or borderline/excluded), and 'not relevant' (disease mismatch or clear disqualifying exclusion).",
    ),
)

TREC_CT_LABELS: tuple[str, ...] = ("not relevant", "possibly relevant", "definitely relevant")


def format_trec_ct_pair_untruncated(rec: dict[str, Any]) -> str:
    """ZERO-TRUNCATION TREC Clinical Trials (Patient, Trial) formatter."""
    parts = [
        f"PATIENT VIGNETTE:\n{str(rec.get('Patient') or '').strip()}",
        f"TRIAL TITLE ({rec.get('doc_id', '')}):\n{str(rec.get('Title') or rec.get('title') or '').strip()}",
    ]
    if rec.get("Summary"):
        parts.append(f"TRIAL SUMMARY:\n{str(rec['Summary']).strip()}")
    if rec.get("Eligibility"):
        parts.append(f"ELIGIBILITY CRITERIA:\n{str(rec['Eligibility']).strip()}")
    return "\n\n".join(parts)


def load_trec_ct_benchmark(
    data_path: Path | str = Path("data/external/TREC_CT/2021_processed.parquet"),
    *,
    seed: int = 42,
    n_dev_patients: int = 25,
) -> dict[str, Any]:
    """Load TREC Clinical Trials 2021 ONLY (2022_processed.parquet strictly SEALED!), ZERO truncation.

    Enforces strict patient-ID (`query_id`) AND trial-ID (`doc_id`) disjoint split between
    train patients (50) and held-out dev patients (25).
    """
    import pyarrow.parquet as pq

    t = pq.read_table(Path(data_path))
    rows = t.to_pylist()
    qids = sorted({str(r["query_id"]) for r in rows})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(qids))
    dev_qids = {qids[int(i)] for i in perm[:n_dev_patients]}
    train_qids = set(qids) - dev_qids

    train_rows = [r for r in rows if str(r["query_id"]) in train_qids]
    train_doc_ids = {str(r["doc_id"]) for r in train_rows}
    # Strictly disjoint trials AND patients on dev so Case-RAG has ZERO same-patient and ZERO same-trial hits!
    dev_rows_disjoint_trial = [
        r for r in rows if str(r["query_id"]) in dev_qids and str(r["doc_id"]) not in train_doc_ids
    ]

    seed_lib = SkillLibrary(domain="trec_ct")
    for sid, cname, sdef in TREC_CT_CRITERION_SKILLS:
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="trec_ct", canonical_name=cname, group="eligibility_criterion"),
                seed_definition=sdef,
                seed_source="ClinicalTrials.gov Eligibility Criteria & TREC Clinical Trials Guidelines",
            )
        )

    spec = DomainSpec(
        domain="trec_ct",
        spec_source="TREC Clinical Trials 2021 (ClinicalTrials.gov official Eligibility Criteria + 12 shared criterion skills)",
        composition_type="boolean",
        invertibility="partial",
        custom_adapter_note="12 shared clinical eligibility competency skills; patient- and trial-disjoint 50/25 split (2022 sealed).",
        seed_library=seed_lib,
    )

    return {
        "spec": spec,
        "labels": list(TREC_CT_LABELS),
        "train_rows": train_rows,
        "dev_rows": dev_rows_disjoint_trial,
        "train_qids": sorted(train_qids),
        "dev_qids": sorted(dev_qids),
        "max_patient_chars": max(len(str(r.get("Patient") or "")) for r in rows),
        "max_elig_chars": max(len(str(r.get("Eligibility") or "")) for r in rows),
    }


# =============================================================================
# 5. FiNER-139 (ACE Home Turf — US-GAAP XBRL 139 Accounting Tags)
#    Note: test.jsonl remains STRICTLY SEALED!
# =============================================================================

def _split_camel_case(tag: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tag).strip()


def _extract_finer_spans_from_jsonl(path: Path, max_spans: int) -> list[dict[str, Any]]:
    """Stream numeric entity spans from FiNER-139 JSONL with ZERO sentence truncation."""
    spans: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if len(spans) >= max_spans:
                break
            r = json.loads(line)
            toks: list[str] = r["tokens"]
            nt: list[str] = r["ner_tags"]
            sent_id = str(r["id"])
            j = 0
            span_ord = 0
            while j < len(nt):
                tname = str(nt[j])
                if tname.startswith("B-"):
                    tag = tname[2:]
                    k = j + 1
                    while k < len(nt) and str(nt[k]) == f"I-{tag}":
                        k += 1
                    span_txt = " ".join(toks[j:k])
                    marked_sent = " ".join(toks[:j]) + " [[ " + span_txt + " ]] " + " ".join(toks[k:])
                    spans.append(
                        {
                            "span_id": f"{sent_id}_{span_ord}",
                            "sent_id": sent_id,
                            "tag": tag,
                            "span_text": span_txt,
                            "marked_sentence": marked_sent.strip(),
                        }
                    )
                    span_ord += 1
                    j = k
                    if len(spans) >= max_spans:
                        break
                else:
                    j += 1
    return spans


def load_finer139_benchmark(
    data_dir: Path | str = Path("data/external/FiNER-139"),
    *,
    max_train_spans: int = 8000,
    max_val_spans: int = 3000,
) -> dict[str, Any]:
    """Load FiNER-139 train + validation ONLY (test.jsonl strictly SEALED!), ZERO sentence truncation."""
    d = Path(data_dir)
    bio_names: list[str] = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
    tags = sorted({t[2:] for t in bio_names if t != "O" and t.startswith(("B-", "I-"))})

    seed_lib = SkillLibrary(domain="finer_139")
    for idx, tag in enumerate(tags):
        sid = f"finer_{idx:03d}_{_slug(tag)}"
        readable = _split_camel_case(tag)
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(skill_id=sid, domain="finer_139", canonical_name=tag, group="us_gaap_xbrl"),
                seed_definition=(
                    f"US-GAAP XBRL tag '{tag}' ({readable}): assign this tag when the bracketed [[ numeric span ]] "
                    f"precisely represents '{readable.lower()}' under US-GAAP financial reporting definitions."
                ),
                seed_source="US-GAAP XBRL Taxonomy (FiNER-139 / Loukas et al., ACL 2022)",
            )
        )

    spec = DomainSpec(
        domain="finer_139",
        spec_source="FiNER-139 US-GAAP XBRL Taxonomy (139 official accounting tags; ACE ICLR'26 home benchmark)",
        composition_type="identity",
        invertibility="exact",
        custom_adapter_note="Official 139 US-GAAP XBRL tags with CamelCase readable seed definitions; sentence-ID isolated.",
        seed_library=seed_lib,
    )

    tr_spans = _extract_finer_spans_from_jsonl(d / "train.jsonl", max_train_spans)
    va_spans = _extract_finer_spans_from_jsonl(d / "validation.jsonl", max_val_spans)

    return {
        "spec": spec,
        "tags": tags,
        "train_spans": tr_spans,
        "val_spans": va_spans,
    }


# =============================================================================
# 6. ContractNLI (Stanford EMNLP 2021 — 17 Fixed Authoritative NDA Legal Hypotheses)
#    Note: test.json (123 NDAs) remains STRICTLY SEALED!
# =============================================================================

CONTRACTNLI_LABELS: tuple[str, ...] = ("Entailment", "Contradiction", "NotMentioned")


def load_contractnli_benchmark(
    data_dir: Path | str = Path("data/external/ContractNLI"),
) -> dict[str, Any]:
    """Load ContractNLI train (423 NDAs) + dev (61 strictly unseen NDAs); test.json strictly SEALED!

    Each of the 17 authoritative Stanford NDA legal hypotheses maps 1-to-1 to a Modular Skill SOP
    (`contractnli_nda_<k>`) with strict contract-level `cluster_id = doc_<id>` isolation and ZERO truncation.
    """
    d = Path(data_dir)
    tr_obj = json.loads((d / "train.json").read_text(encoding="utf-8"))
    dv_obj = json.loads((d / "dev.json").read_text(encoding="utf-8"))
    labels_meta: dict[str, dict[str, str]] = tr_obj["labels"]

    seed_lib = SkillLibrary(domain="contractnli")
    hyp_to_sid: dict[str, str] = {}
    for hk in sorted(labels_meta.keys()):
        meta = labels_meta[hk]
        sid = f"cnli_{_slug(hk)}"
        hyp_to_sid[hk] = sid
        seed_lib.add_skill(
            SkillSOP(
                routing_key=FrozenRoutingKey(
                    skill_id=sid,
                    domain="contractnli",
                    canonical_name=f"{hk}: {meta['short_description']}",
                    group="nda_compliance_hypothesis",
                ),
                seed_definition=(
                    f"NDA Legal Compliance Hypothesis ({hk} — {meta['short_description']}): "
                    f"\"{meta['hypothesis']}\". Classify a full NDA contract as 'Entailment' if the contract "
                    f"affirms/implies this hypothesis, 'Contradiction' if it explicitly negates/conflicts with it, "
                    f"or 'NotMentioned' if the contract is silent on this legal obligation."
                ),
                seed_source="ContractNLI (Koreeda & Manning, Stanford NLP, EMNLP 2021)",
            )
        )

    def _flatten(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for doc in docs:
            doc_id = str(doc["id"])
            text = str(doc["text"])
            anns = doc["annotation_sets"][0]["annotations"]
            for hk in sorted(anns.keys()):
                choice = str(anns[hk]["choice"])
                if choice not in CONTRACTNLI_LABELS:
                    continue
                out.append(
                    {
                        "pair_id": f"doc{doc_id}_{hk}",
                        "doc_id": f"doc_{doc_id}",
                        "hyp_key": hk,
                        "skill_id": hyp_to_sid[hk],
                        "short_desc": labels_meta[hk]["short_description"],
                        "hypothesis": labels_meta[hk]["hypothesis"],
                        "contract_text": text,
                        "label": choice,
                    }
                )
        return out

    train_pairs = _flatten(tr_obj["documents"])
    dev_pairs = _flatten(dv_obj["documents"])
    tr_docs = {r["doc_id"] for r in train_pairs}
    dv_docs = {r["doc_id"] for r in dev_pairs}
    assert len(tr_docs & dv_docs) == 0, "ContractNLI train/dev document leakage detected!"

    spec = DomainSpec(
        domain="contractnli",
        spec_source="ContractNLI Official 17 NDA Legal Hypotheses (Stanford NLP, EMNLP 2021)",
        composition_type="identity",
        invertibility="exact",
        custom_adapter_note="1-to-1 mapping of all 17 official NDA hypotheses to modular legal Skill SOPs; strictly contract-disjoint train/dev (test.json sealed).",
        seed_library=seed_lib,
    )
    return {
        "spec": spec,
        "labels": list(CONTRACTNLI_LABELS),
        "hypotheses": labels_meta,
        "hyp_to_sid": hyp_to_sid,
        "train_pairs": train_pairs,
        "dev_pairs": dev_pairs,
    }

