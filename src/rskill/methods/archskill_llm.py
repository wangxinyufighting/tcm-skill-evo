"""Leak-separated LLM induction and evaluation utilities for ArchSkill v6.

This module accepts only explicit, allow-listed case fields. It never opens data
files itself; the experiment runner is responsible for loading the approved paths.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..baselines import estimate_tokens
from ..data import HerbNormalizer
from .archskill import PrototypeModel, card_score_map, fit_prototype_model, ranked_prediction, strict_clauses


ARM_NAMES = (
    "archskill_puretext_llmrouter",
    "archskill_nocontrast_puretext",
    "archskill_centroid_purellm",
    "archskill_anchored_llm",
    "archskill_cardrag_llm",
)
CARD_PUBLIC_FIELDS = (
    "card_id",
    "title",
    "routing_summary",
    "core_backbone_stats",
    "frequent_adjuncts_stats",
    "rival_card_id",
    "rival_cluster",
    "rival_cosine",
    "rival_jaccard",
    "rival_recipe_jaccard",
    "competitive_herb_differences",
    "indications",
    "differential_boundaries",
    "abduced_syndrome",
    "abduced_treatment",
    "formula_rationale",
    "core_herbs_with_roles",
    "conditional_modifications",
    "textbook_traps",
)
ROUTER_FIELDS = ("card_id", "title", "routing_summary", "differential_boundaries")
_BAD_OBJECT_STRING = re.compile(r"^\s*[\{\[]\s*['\"]?\w+['\"]?\s*:")
_SPLIT_ITEMS = re.compile(r"[,，、;；\n]+")
_DIRECT_ID_PATTERNS = (
    (re.compile(r"(?i)(姓名|患者姓名|病人姓名|聯絡人|联系人)\s*[:：]?\s*[\u4e00-\u9fff]{2,4}"), r"\1[已脱敏]"),
    (re.compile(r"(?i)(患者|病人)\s*[\u4e00-\u9fff]{2,4}(?=[，。；,;：:\s])"), r"\1[已脱敏]"),
    (re.compile(r"(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dXx])(?!\d)"), "[号码已脱敏]"),
    (re.compile(r"(?<!\d)(?:19|20)\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}日?(?!\d)"), "[日期已脱敏]"),
    (re.compile(r"(?i)(住址|地址|電話|电话|身份证号|身份證號)\s*[:：]?\s*[^，。；,;\n]{2,40}"), r"\1[已脱敏]"),
)


def deidentify_text(text: str) -> str:
    """Remove direct personal identifiers before text can enter an API prompt."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    for pattern, replacement in _DIRECT_ID_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


@dataclass(frozen=True)
class TrainingCase:
    case_id: str
    text_key: str
    text: str
    herbs: tuple[str, ...]
    d0: tuple[str, ...]


@dataclass(frozen=True)
class ValidationInput:
    case_id: str
    text_key: str
    text: str


def extract_strings(value: Any) -> list[str]:
    """Extract only strings or named string values; never stringify arbitrary objects."""
    def scalar(item: Any) -> str:
        if isinstance(item, str):
            text = item.strip()
            return "" if _BAD_OBJECT_STRING.match(text) else text
        if isinstance(item, Mapping):
            for key in ("name", "herb", "item", "title"):
                candidate = item.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
        return ""

    if isinstance(value, str):
        text = value.strip()
        if not text or _BAD_OBJECT_STRING.match(text):
            return []
        return [part.strip() for part in _SPLIT_ITEMS.split(text) if part.strip()]
    if isinstance(value, Mapping):
        result = scalar(value)
        return [result] if result else []
    if not isinstance(value, (list, tuple)):
        return []
    return [result for item in value if (result := scalar(item))]


def extract_prose(value: Any, max_chars: int | None = None) -> str | list[str]:
    """Extract prose scalars without splitting sentences or stringifying objects.

    Lists stay lists; a scalar string or a mapping with an approved prose key
    returns one string. Herb and other name-list fields should use
    :func:`extract_strings` instead.
    """
    if isinstance(value, str):
        items = [value.strip()] if value.strip() and not _BAD_OBJECT_STRING.match(value.strip()) else []
        scalar_input = True
    elif isinstance(value, Mapping):
        items = []
        for key in ("text", "content", "reason", "explanation"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip() and not _BAD_OBJECT_STRING.match(candidate.strip()):
                items = [candidate.strip()]
                break
        scalar_input = True
    elif isinstance(value, (list, tuple)):
        items = []
        for item in value:
            if isinstance(item, str):
                candidate = item.strip()
            elif isinstance(item, Mapping):
                candidate = extract_prose(item)
                candidate = candidate if isinstance(candidate, str) else ""
            else:
                candidate = ""
            if candidate and not _BAD_OBJECT_STRING.match(candidate):
                items.append(candidate)
        scalar_input = False
    else:
        return "" if max_chars is None else ""
    if max_chars is not None:
        items = [item[:max(0, int(max_chars))] for item in items]
    if scalar_input:
        return items[0] if items else ""
    return items


def _prose_items(value: Any, *, max_chars: int | None = None) -> list[str]:
    result = extract_prose(value, max_chars=max_chars)
    return [result] if isinstance(result, str) and result else list(result) if isinstance(result, list) else []


def _prose_text(value: Any, *, max_chars: int | None = None) -> str:
    items = _prose_items(value, max_chars=max_chars)
    return items[0] if items else ""


def _normal_list(value: Any, normalizer: HerbNormalizer | None = None) -> list[str]:
    values = extract_strings(value)
    if normalizer is None:
        return list(dict.fromkeys(values))
    return normalizer.normalize_list(values)


def project_training_cases(
    p1_rows: Sequence[Mapping[str, Any]],
    d0_rows: Sequence[Mapping[str, Any]],
    *,
    normalizer: HerbNormalizer | None = None,
) -> list[TrainingCase]:
    """Project aligned rows into `{case_id,text_key,text,herbs,d0}` before statistics."""
    norm = normalizer or HerbNormalizer()
    d0_by_id: dict[str, tuple[str, ...]] = {}
    for row in d0_rows:
        cid = str(row.get("case_id", ""))
        if not cid or cid in d0_by_id:
            raise ValueError("d0 records must have unique non-empty case IDs")
        d0_by_id[cid] = tuple(norm.normalize_list(extract_strings(row.get("herbs"))))

    out: list[TrainingCase] = []
    seen: set[str] = set()
    for row in p1_rows:
        cid = str(row.get("case_id", ""))
        if not cid or cid in seen:
            raise ValueError("training records must have unique non-empty case IDs")
        seen.add(cid)
        if cid not in d0_by_id:
            raise ValueError(f"missing d0 record for training case {cid}")
        text = deidentify_text(str(row.get("text", "")))
        key = str(row.get("text_key", ""))
        herbs = tuple(norm.normalize_list(extract_strings(row.get("gold_herbs"))))
        if not text or not key or not herbs:
            raise ValueError("training projection requires text, text_key, and herbs")
        out.append(TrainingCase(cid, key, text, herbs, d0_by_id[cid]))
    if set(d0_by_id) != seen:
        raise ValueError("d0 record IDs do not exactly match training records")
    return out


def project_validation_inputs(rows: Sequence[Mapping[str, Any]]) -> list[ValidationInput]:
    """Return the only validation fields allowed before every Stage C file is durable."""
    out: list[ValidationInput] = []
    seen: set[str] = set()
    for row in rows:
        cid, key, text = str(row.get("case_id", "")), str(row.get("text_key", "")), deidentify_text(str(row.get("text", "")))
        if not cid or cid in seen or not key or not text:
            raise ValueError("validation input requires unique case_id, text_key, and text")
        seen.add(cid)
        out.append(ValidationInput(cid, key, text))
    return out


def _log_odds(a: int, n_a: int, b: int, n_b: int) -> float:
    # Jeffreys smoothing gives finite values for absent and ubiquitous features.
    return math.log((a + 0.5) / (n_a - a + 0.5)) - math.log((b + 0.5) / (n_b - b + 0.5))


def _clip_example(text: str, limit: int = 450) -> str:
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(compact) <= limit:
        return compact
    head = compact[:limit]
    cuts = [head.rfind(mark) for mark in ("。", "；", "，", ";", ",", " ")]
    cut = max(cuts)
    if cut >= max(80, limit - 80):
        head = head[:cut]
    return head.rstrip() + "…"


def _medoid_representatives(model: PrototypeModel, members: Sequence[int], count: int = 4) -> list[int]:
    indexes = [int(i) for i in members]
    if not indexes:
        return []
    center = model.x_centers[int(model.y_labels[indexes[0]])]
    similarities = np.asarray(model.x_train[indexes] @ center.reshape(-1, 1)).ravel()
    first = indexes[int(np.argmax(similarities))]
    chosen = [first]
    while len(chosen) < min(count, len(indexes)):
        remaining = [i for i in indexes if i not in chosen]
        sims_to_chosen = (model.x_train[remaining] @ model.x_train[chosen].T).toarray()
        nearest = sims_to_chosen.max(axis=1)
        pick = int(np.argmin(nearest))
        chosen.append(remaining[pick])
    return chosen


def _feature_enrichment(
    cases: Sequence[TrainingCase],
    members: Sequence[int],
    rival_members: Sequence[int],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    all_cues = [set(strict_clauses(case.text)) for case in cases]
    a_rows, b_rows = list(members), list(rival_members)
    ca = Counter(cue for i in a_rows for cue in all_cues[i])
    cb = Counter(cue for i in b_rows for cue in all_cues[i])
    ranked = sorted(
        set(ca) | set(cb),
        key=lambda cue: (-_log_odds(ca[cue], len(a_rows), cb[cue], len(b_rows)), cue),
    )
    out = []
    for cue in ranked[:limit]:
        delta = _log_odds(ca[cue], len(a_rows), cb[cue], len(b_rows))
        out.append({"cue": cue, "card_n": int(ca[cue]), "rival_n": int(cb[cue]), "log_odds": round(delta, 5)})
    return out


def _adjunct_cue_enrichment(cases: Sequence[TrainingCase], members: Sequence[int], adjuncts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not members or len(members) < 2:
        return []
    cue_rows = {int(i): set(strict_clauses(cases[int(i)].text)) for i in members}
    result: list[dict[str, Any]] = []
    for item in adjuncts:
        herb = str(item["herb"])
        yes = [int(i) for i in members if herb in cases[int(i)].herbs]
        no = [int(i) for i in members if herb not in cases[int(i)].herbs]
        if not yes or not no:
            continue
        yes_count = Counter(cue for i in yes for cue in cue_rows[i])
        no_count = Counter(cue for i in no for cue in cue_rows[i])
        cues = sorted(
            set(yes_count) | set(no_count),
            key=lambda cue: (-abs(_log_odds(yes_count[cue], len(yes), no_count[cue], len(no))), cue),
        )[:6]
        result.append({
            "herb": herb,
            "present_n": len(yes),
            "absent_n": len(no),
            "presence_cues": [
                {"cue": cue, "present_n": int(yes_count[cue]), "absent_n": int(no_count[cue]),
                 "log_odds": round(_log_odds(yes_count[cue], len(yes), no_count[cue], len(no)), 5)}
                for cue in cues
            ],
        })
    return result


def _intra_cluster_cue_enrichment(cases: Sequence[TrainingCase], members: Sequence[int], *, limit: int = 12) -> list[dict[str, Any]]:
    counts = Counter(cue for i in members for cue in set(strict_clauses(cases[int(i)].text)))
    return [{"cue": cue, "card_n": int(count)}
            for cue, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]]


def build_card_evidence(
    cases: Sequence[TrainingCase],
    *,
    requested_c: int = 30,
    seed: int = 42,
) -> tuple[PrototypeModel, list[dict[str, Any]]]:
    """Fit the training-only prototype model and construct grounded Stage A evidence."""
    model = fit_prototype_model(
        [case.text for case in cases],
        [case.herbs for case in cases],
        [case.d0 for case in cases],
        requested_c,
        seed=seed,
    )
    raw_cards = model.cards
    membership = [list(map(int, card["members"])) for card in raw_cards]
    recipe_sets = [set(card["full_formula_scores"]) for card in raw_cards]
    out: list[dict[str, Any]] = []
    for cid, raw in enumerate(raw_cards):
        members = membership[cid]
        sims = np.asarray(model.x_centers @ model.x_centers[cid]).ravel()
        rival_order = [j for j in np.argsort(-sims, kind="stable") if int(j) != cid]
        compatible = [int(j) for j in rival_order if len(recipe_sets[cid] | recipe_sets[int(j)]) and
                      len(recipe_sets[cid] & recipe_sets[int(j)]) / len(recipe_sets[cid] | recipe_sets[int(j)]) < 0.70]
        rival = compatible[0] if compatible else (int(rival_order[0]) if rival_order else cid)
        full = raw["full_formula_scores"]
        core = [{"herb": h, "p": float(full[h])} for h in sorted(full, key=lambda h: (-full[h], h)) if float(full[h]) >= 0.70]
        adjuncts = [{"herb": h, "p": float(full[h])} for h in sorted(full, key=lambda h: (-full[h], h))
                    if 0.25 <= float(full[h]) < 0.70]
        traps = [
            {"herb": str(item["herb"]), "posterior_fp": float(item["posterior_fp"]), "d0_n": int(item["d0_n"])}
            for item in raw["suppress_herbs"] if int(item["d0_n"]) >= 3 and float(item["posterior_fp"]) >= 0.80
        ]
        positive_rows = _medoid_representatives(model, members, 4)
        rival_members = membership[rival] if rival != cid else []
        negative_rows = []
        if rival_members:
            sims_to_center = np.asarray(model.x_train[rival_members] @ model.x_centers[cid].reshape(-1, 1)).ravel()
            negative_rows = [rival_members[int(i)] for i in np.argsort(-sims_to_center, kind="stable")[:2]]
        examples = [
            {"text": _clip_example(cases[i].text), "herbs": list(cases[i].herbs)}
            for i in positive_rows
        ]
        hard_negatives = [
            {"text": _clip_example(cases[i].text), "herbs": list(cases[i].herbs)}
            for i in negative_rows
        ]
        cue_enrichment = _feature_enrichment(cases, members, rival_members)
        intra_cluster_cues = _intra_cluster_cue_enrichment(cases, members)
        adjunct_cue_enrichment = _adjunct_cue_enrichment(cases, members, adjuncts)
        local_cue_refs = list(dict.fromkeys(
            [str(item["cue"]) for item in intra_cluster_cues]
            + [str(cue["cue"]) for item in adjunct_cue_enrichment for cue in item["presence_cues"]]
        ))
        contrast_cue_refs = list(dict.fromkeys([str(item["cue"]) for item in cue_enrichment] + local_cue_refs))
        card = {
            "cluster": int(cid),
            "card_id": f"C{cid + 1:02d}",
            "title": f"待生成技能卡{cid + 1:02d}",
            "routing_summary": "",
            "differential_boundaries": [],
            "n": int(len(members)),
            "members": members,
            "anchor_rows": list(map(int, raw["anchor_rows"])),
            "core_backbone": core,
            "frequent_adjuncts": adjuncts,
            "core_backbone_stats": core,
            "frequent_adjuncts_stats": adjuncts,
            "textbook_traps": traps,
            "rival": {"card_id": f"C{rival + 1:02d}", "cluster": int(rival), "x_centroid_cosine": float(sims[rival]),
                      "recipe_jaccard": float(len(recipe_sets[cid] & recipe_sets[rival]) / len(recipe_sets[cid] | recipe_sets[rival]))
                      if recipe_sets[cid] | recipe_sets[rival] else 1.0,
                      "fallback_nearest_other_cluster": not bool(compatible)},
            "feature_enrichment": cue_enrichment,
            "intra_cluster_cue_enrichment": intra_cluster_cues,
            "frequent_adjunct_cue_enrichment": adjunct_cue_enrichment,
            "examples": examples,
            "no_contrast_examples": list(examples),
            "hard_negative_examples": hard_negatives,
            "competitive_herb_differences": {
                "card_more_frequent": [h for h in sorted(full, key=lambda h: (-full[h], h))[:18]
                                        if full[h] > float(raw_cards[rival]["full_formula_scores"].get(h, 0.0))],
                "rival_more_frequent": [h for h in sorted(raw_cards[rival]["full_formula_scores"],
                                        key=lambda h: (-raw_cards[rival]["full_formula_scores"][h], h))[:18]
                                        if raw_cards[rival]["full_formula_scores"][h] > float(full.get(h, 0.0))],
            },
            "_full_formula_scores": {str(h): float(p) for h, p in full.items()},
            "_cue_refs": contrast_cue_refs,
            "_contrast_cue_refs": contrast_cue_refs,
            "_nocontrast_cue_refs": local_cue_refs,
        }
        out.append(card)
    return model, out


def build_stage_b_prompt(card: Mapping[str, Any], *, contrast: bool, compact: bool = False) -> str:
    """Render contrast and NoContrast prompts from the same positive evidence."""
    payload: dict[str, Any] = {
        "card_id": card["card_id"],
        "cluster_size": card["n"],
        "core_backbone": card["core_backbone"],
        "frequent_adjuncts": card["frequent_adjuncts"],
        "grounded_add_candidates": [
            {"herb": herb, "p": float(probability)}
            for herb, probability in sorted(card.get("_full_formula_scores", {}).items())
            if 0.20 <= float(probability) < 0.85
        ],
        "textbook_traps_supported_by_d0_statistics": card["textbook_traps"],
        "feature_enrichment": card["feature_enrichment"] if contrast else card["intra_cluster_cue_enrichment"],
        "frequent_adjunct_cue_enrichment": card["frequent_adjunct_cue_enrichment"],
        "positive_examples": card["examples"],
    }
    if contrast:
        payload.update({
            "rival": card["rival"],
            "hard_negative_examples": card["hard_negative_examples"],
            "competitive_herb_differences": card["competitive_herb_differences"],
            "contrastive_feature_enrichment": card["feature_enrichment"],
        })
    if compact:
        payload["positive_examples"] = [
            {"text": _clip_example(str(item.get("text", "")), 260), "herbs": list(item.get("herbs", []))}
            for item in payload["positive_examples"][:2]
        ]
        if contrast:
            payload["hard_negative_examples"] = [
                {"text": _clip_example(str(item.get("text", "")), 220), "herbs": list(item.get("herbs", []))}
                for item in payload["hard_negative_examples"][:1]
            ]
    schema = {
        "card_id": "string",
        "title": "6-20 Chinese characters",
        "routing_summary": "35–70 Chinese characters, only observable symptoms, tongue/pulse and differentiating findings; no herb names",
        "indications": "3-5 strings",
        "differential_boundaries": "2-3 strings: which observable findings select this card over a competing card; no herb-frequency comparisons",
        "abduced_syndrome": "1-3 strings",
        "abduced_treatment": "2-4 strings",
        "formula_rationale": "at most 220 Chinese characters; preserve the full rationale",
        "core_herbs_with_roles": "array of {name, role, function}; only observed herbs with P>=0.25 and retain full role/function prose",
        "conditional_modifications": "2-4 grounded {trigger, action: ADD|SUPPRESS|REPLACE, herbs, reason}; ADD only from candidates with 0.20<=P<0.85, P>=0.90 is required and excluded, 0.85<=P<0.90 is an explicit gray zone and excluded; SUPPRESS only from trap/low-frequency misuse evidence; REPLACE target requires P>=0.20; triggers use complete clinical phrases or clauses and every reason is nonempty",
        "textbook_traps": "array of exactly {herb, reason}; only statistically supported avoidance herbs and a nonempty explanation",
    }
    return (
        "根据脱敏训练统计和训练例归纳一张中医处方技能卡。训练例只用于本次抽象，不得复述长段，不得写入病例编号。"
        "routing_summary 只写可观察临床症状、舌脉、体征和区分点，不得含药名。differential_boundaries 要写选本卡而非竞争卡的临床表现，不得比较药频。"
        "textbook_traps 的每项必须严格含 herb 与 reason 键。所有药物、频率和条件操作必须由训练证据支持；信息不足时少写，不得编造。\n"
        f"严格 JSON 输出结构：{json.dumps(schema, ensure_ascii=False, separators=(',', ':'))}\n"
        f"证据：{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )


def _valid_string_list(value: Any, lo: int, hi: int, *, max_chars: int | None = None) -> list[str]:
    items = _prose_items(value)
    if max_chars is not None:
        items = [x[:max_chars] for x in items]
    return items[:hi] if len(items) >= lo else []


def _compact_cue(value: str) -> str:
    return re.sub(r"[\s，。；、：:,.!?！？;（）()\[\]{}]+", "", str(value)).casefold()


def _cue_matches(trigger: str, cue_refs: Sequence[str]) -> bool:
    """Match a phrase or a multi-symptom clause against complete trained cues."""
    cleaned = _compact_cue(trigger)
    if len(cleaned) < 2:
        return False
    refs = [_compact_cue(cue) for cue in cue_refs if len(_compact_cue(cue)) >= 2]
    if any(cue in cleaned or cleaned in cue for cue in refs):
        return True
    parts = [part for part in re.split(r"(?:并且|同时|兼有|以及|并|且|伴|和|与|及|[，、；。])", trigger) if part.strip()]
    if len(parts) < 2:
        return False
    normalized_parts = [_compact_cue(part) for part in parts]
    return all(len(part) >= 2 and any(part in cue or cue in part for cue in refs)
               for part in normalized_parts)


def filter_card_response(card: Mapping[str, Any], response: Mapping[str, Any], *,
                         contrast: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind generated claims to measured herbs and training-derived clinical cues."""
    out: dict[str, Any] = {"card_id": str(card["card_id"]), "cluster": int(card["cluster"])}
    counts: dict[str, Any] = {
        "input_items": 0, "kept_items": 0, "filtered_items": 0,
        "conditional_input": 0, "conditional_kept": 0, "conditional_reason_nonempty": 0,
        "rejections": [],
    }

    def reject(section: str, reason: str, *, action: str = "", herbs: Sequence[str] = ()) -> None:
        counts["filtered_items"] += 1
        counts["rejections"].append({"section": section, "action": action,
                                     "herbs": list(herbs), "reason": reason})

    supported = {str(x["herb"]): float(x["p"]) for x in [*card["core_backbone"], *card["frequent_adjuncts"]]}
    full_scores = {str(h): float(p) for h, p in dict(card.get("_full_formula_scores", {})).items()}
    if not full_scores:
        full_scores = dict(supported)
    all_herbs = set(full_scores) | {str(x["herb"]) for x in card.get("textbook_traps", [])}

    def observable(text: str) -> bool:
        return not any(herb and herb in text for herb in all_herbs) and \
            (contrast or not re.search(r"\bC\d{2}\b", text)) and not bool(
            re.search(r"(?:频率|出现率|药频|P\s*[=<>])", text)
        )

    title_text = _prose_text(response.get("title"))
    if not 6 <= len(title_text) <= 20 or not observable(title_text):
        title_text = f"医案归纳卡{int(card['cluster']) + 1:02d}"
    out["title"] = title_text
    summary = _prose_text(response.get("routing_summary"), max_chars=120)
    out["routing_summary"] = summary if observable(summary) else ""
    out["indications"] = [item for item in _prose_items(response.get("indications")) if observable(item)][:5]
    if len(out["indications"]) < 3:
        out["indications"] = []
    out["differential_boundaries"] = [item for item in _prose_items(response.get("differential_boundaries")) if observable(item)][:3]
    if len(out["differential_boundaries"]) < 2:
        out["differential_boundaries"] = []
    out["abduced_syndrome"] = _valid_string_list(response.get("abduced_syndrome"), 1, 3)
    out["abduced_treatment"] = _valid_string_list(response.get("abduced_treatment"), 2, 4)
    out["formula_rationale"] = _prose_text(response.get("formula_rationale"), max_chars=220)

    roles = response.get("core_herbs_with_roles")
    role_items = roles if isinstance(roles, list) else []
    kept_roles = []
    for item in role_items:
        counts["input_items"] += 1
        if not isinstance(item, Mapping):
            reject("core_herbs_with_roles", "item_not_object")
            continue
        name = extract_strings(item.get("name") or item.get("herb"))
        if not name or supported.get(name[0], 0.0) < 0.25:
            reject("core_herbs_with_roles", "herb_not_supported", herbs=name)
            continue
        kept_roles.append({"name": name[0], "role": _prose_text(item.get("role")),
                           "function": _prose_text(item.get("function")),
                           "observed_p": supported[name[0]]})
        counts["kept_items"] += 1
    out["core_herbs_with_roles"] = kept_roles

    cue_key = "_contrast_cue_refs" if contrast else "_nocontrast_cue_refs"
    trained_cues = list(dict.fromkeys(map(str, card.get(cue_key, card.get("_cue_refs", [])))))
    cue_refs = list(trained_cues)
    cue_refs.extend(item for item in out["indications"] if _cue_matches(item, trained_cues))
    allowed_ops = {"ADD", "SUPPRESS", "REPLACE"}
    mods = response.get("conditional_modifications")
    mod_items = mods if isinstance(mods, list) else []
    kept_mods = []
    for item in mod_items:
        counts["input_items"] += 1
        counts["conditional_input"] += 1
        if not isinstance(item, Mapping):
            reject("conditional_modifications", "item_not_object")
            continue
        trigger = _prose_text(item.get("trigger"))
        action = _prose_text(item.get("action")).upper()
        herbs = _normal_list(item.get("herbs"))
        reason = _prose_text(item.get("reason"))
        if not _cue_matches(trigger, cue_refs):
            reject("conditional_modifications", "trigger_not_grounded", action=action, herbs=herbs)
            continue
        if action not in allowed_ops:
            reject("conditional_modifications", "unsupported_action", action=action, herbs=herbs)
            continue
        if not herbs:
            reject("conditional_modifications", "empty_herb", action=action)
            continue
        if not reason:
            reject("conditional_modifications", "empty_reason", action=action, herbs=herbs)
            continue
        if action == "SUPPRESS" and any(h not in {str(x["herb"]) for x in card["textbook_traps"]} for h in herbs):
            reject("conditional_modifications", "no_misuse_statistics", action=action, herbs=herbs)
            continue
        if action == "ADD":
            rejected = ""
            for herb in herbs:
                probability = float(full_scores.get(herb, 0.0))
                if probability >= 0.90:
                    rejected = "required_herb"
                    break
                if 0.85 <= probability < 0.90:
                    rejected = "frequency_gray_zone"
                    break
                if not 0.20 <= probability < 0.85:
                    rejected = "add_below_support"
                    break
            if rejected:
                reject("conditional_modifications", rejected, action=action, herbs=herbs)
                continue
        if action == "REPLACE" and any(float(full_scores.get(h, 0.0)) < 0.20 for h in herbs):
            reject("conditional_modifications", "replacement_target_below_support", action=action, herbs=herbs)
            continue
        kept_mods.append({"trigger": trigger, "action": action, "herbs": herbs,
                          "reason": reason})
        counts["kept_items"] += 1
        counts["conditional_kept"] += 1
        counts["conditional_reason_nonempty"] += bool(reason)
    out["conditional_modifications"] = kept_mods

    traps_in = response.get("textbook_traps")
    trap_items = traps_in if isinstance(traps_in, list) else []
    allowed_traps = {str(x["herb"]): x for x in card["textbook_traps"]}
    traps_out = []
    for item in trap_items:
        counts["input_items"] += 1
        if not isinstance(item, Mapping):
            reject("textbook_traps", "item_not_object")
            continue
        name = extract_strings(item.get("name") or item.get("herb"))
        if not name or name[0] not in allowed_traps:
            reject("textbook_traps", "no_misuse_statistics", herbs=name)
            continue
        reason = _prose_text(item.get("reason") or item.get("explanation"))
        if not reason:
            reject("textbook_traps", "empty_reason", herbs=name)
            continue
        traps_out.append({"herb": name[0], "posterior_fp": allowed_traps[name[0]]["posterior_fp"],
                          "d0_n": allowed_traps[name[0]]["d0_n"],
                          "reason": reason})
        counts["kept_items"] += 1
    out["textbook_traps"] = traps_out
    counts["reason_nonempty_rate"] = (counts["conditional_reason_nonempty"] / counts["conditional_kept"]
                                       if counts["conditional_kept"] else 0.0)
    counts["retention_rate"] = counts["kept_items"] / counts["input_items"] if counts["input_items"] else 0.0
    return out, counts


def _as_messages(messages: Sequence[Mapping[str, str]] | str) -> list[dict[str, str]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]


def _compact_messages(messages: list[dict[str, str]], compact_prompt: str | Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if not isinstance(compact_prompt, str):
        return _as_messages(compact_prompt)
    out = [dict(x) for x in messages]
    for pos in range(len(out) - 1, -1, -1):
        if out[pos]["role"] == "user":
            out[pos]["content"] = compact_prompt
            return out
    return out + [{"role": "user", "content": compact_prompt}]


def llm_json_with_retry(
    llm: Any,
    messages: Sequence[Mapping[str, str]] | str,
    *,
    task: str,
    sample_id: str,
    max_tokens: int,
    compact_prompt: str | Sequence[Mapping[str, str]],
    retry_max_tokens: int | None = None,
    response_validator: Any | None = None,
) -> Any:
    """Issue one request and one compact retry for truncation/schema or JSON failure."""
    original = _as_messages(messages)
    response = llm.chat_json(original, task=task, sample_id=sample_id, temperature=0.0, max_tokens=max_tokens)
    if (bool(getattr(response, "ok", False)) and isinstance(getattr(response, "data", None), dict) and
            str(getattr(response, "finish_reason", "")).lower() != "length" and
            (response_validator is None or bool(response_validator(response.data)))):
        return response
    retry = _compact_messages(original, compact_prompt)
    final = llm.chat_json(retry, task=task, sample_id=f"{sample_id}:retry1", temperature=0.0,
                          max_tokens=int(retry_max_tokens or max_tokens))
    if (str(getattr(final, "finish_reason", "")).lower() == "length" or
            not bool(getattr(final, "ok", False)) or not isinstance(getattr(final, "data", None), dict) or
            (response_validator is not None and not bool(response_validator(final.data)))):
        try:
            final.ok = False
            if not getattr(final, "error", ""):
                if str(getattr(final, "finish_reason", "")).lower() == "length":
                    final.error = "truncated_after_retry"
                elif response_validator is not None and isinstance(getattr(final, "data", None), dict) and not response_validator(final.data):
                    final.error = "invalid_schema_after_retry"
                else:
                    final.error = "invalid_json_after_retry"
        except (AttributeError, TypeError):
            pass
    return final


def _pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return ""


def render_card_markdown(card: Mapping[str, Any]) -> str:
    """Render one complete, compact, patient-readable card view for inference."""
    card_id = str(card.get("card_id", ""))
    title = _prose_text(card.get("title")) or f"医案归纳卡{card_id}"
    lines = [f"### [{card_id}] {title}"]
    summary = _prose_text(card.get("routing_summary"))
    if summary:
        lines.append(f"辨识要点：{summary}")
    for heading, key in (("适用表现", "indications"), ("鉴别边界", "differential_boundaries"),
                         ("反推证候", "abduced_syndrome"), ("治法", "abduced_treatment")):
        items = _prose_items(card.get(key))
        if items:
            lines.append(f"{heading}：" + "；".join(items))
    rationale = _prose_text(card.get("formula_rationale"))
    if rationale:
        lines.append(f"方义配伍：{rationale}")

    stats = {str(item.get("herb", "")): float(item.get("p", 0.0))
             for item in card.get("core_backbone_stats", []) if isinstance(item, Mapping)}
    stats.update({str(item.get("herb", "")): float(item.get("p", 0.0))
                  for item in card.get("frequent_adjuncts_stats", []) if isinstance(item, Mapping)})
    roles = card.get("core_herbs_with_roles", [])
    role_lines = []
    if isinstance(roles, list):
        for item in roles:
            if not isinstance(item, Mapping):
                continue
            name = _prose_text(item.get("name") or item.get("herb"))
            role = _prose_text(item.get("role"))
            function = _prose_text(item.get("function"))
            if name:
                role_lines.append(f"{role}{name}（{function}；簇内{_pct(item.get('observed_p', stats.get(name, 0.0)))}）")
    if not role_lines:
        role_lines = [f"主方骨干：{item['herb']}（簇内{_pct(item['p'])}）"
                      for item in card.get("core_backbone_stats", []) if isinstance(item, Mapping)]
    if role_lines:
        lines.append("主方骨干：" + "；".join(role_lines))
    adjuncts = [f"{item['herb']}{_pct(item['p'])}" for item in card.get("frequent_adjuncts_stats", [])
                if isinstance(item, Mapping)]
    if adjuncts:
        lines.append("常用佐药：" + "、".join(adjuncts))
    mods = card.get("conditional_modifications", [])
    if isinstance(mods, list):
        for item in mods:
            if not isinstance(item, Mapping):
                continue
            trigger = _prose_text(item.get("trigger"))
            action = _prose_text(item.get("action"))
            herbs = _normal_list(item.get("herbs"))
            reason = _prose_text(item.get("reason"))
            if trigger and herbs and reason:
                operation = {"ADD": "加", "SUPPRESS": "避", "REPLACE": "替换"}.get(action, action)
                lines.append(f"随症加减：{trigger}时{operation}{'、'.join(herbs)}；{reason}")
    traps = card.get("textbook_traps", [])
    trap_lines = [f"{_prose_text(item.get('herb'))}：{_prose_text(item.get('reason'))}"
                  for item in traps if isinstance(item, Mapping) and _prose_text(item.get("herb")) and
                  _prose_text(item.get("reason"))]
    if trap_lines:
        lines.append("避药及理由：" + "；".join(trap_lines))
    return "\n".join(lines)


def render_catalog_markdown(cards: Sequence[Mapping[str, Any]]) -> str:
    """Render the observable-only directory shared by both pure-text routers."""
    lines = ["## 卡片目录"]
    for card in cards:
        card_id = str(card.get("card_id", ""))
        title = _prose_text(card.get("title")) or f"医案归纳卡{card_id}"
        summary = _prose_text(card.get("routing_summary"))
        boundaries = _prose_items(card.get("differential_boundaries"))
        herb_names = {str(item.get("herb", "")) for item in
                      [*card.get("core_backbone_stats", []), *card.get("frequent_adjuncts_stats", [])]
                      if isinstance(item, Mapping) and item.get("herb")}
        herb_names.update(_normal_list([item.get("name", "") for item in card.get("core_herbs_with_roles", [])
                                        if isinstance(item, Mapping)]))
        herb_names.update(str(item.get("herb", "")) for item in card.get("textbook_traps", [])
                          if isinstance(item, Mapping) and item.get("herb"))
        observable = lambda text: not any(name and name in text for name in herb_names) and not bool(
            re.search(r"(?:频率|出现率|药频|P\s*[=<>])", text)
        )
        if not observable(title):
            title = f"医案归纳卡{card_id}"
        if not observable(summary):
            summary = ""
        boundaries = [item for item in boundaries if observable(item)]
        indications = [item for item in _prose_items(card.get("indications")) if observable(item)]
        # The directory is an index, not a second copy of every full card field.
        # Choose complete observed phrases so its size stays usable without slicing prose.
        symptom = min(indications, key=len) if indications else summary
        differential = min(boundaries, key=len) if boundaries else ""
        lines.append(f"- [{card_id}] {title}｜主症：{symptom}｜鉴别：{differential}")
    return "\n".join(lines)


def render_skillbook_markdown(cards: Sequence[Mapping[str, Any]]) -> str:
    """Render a full human-readable skillbook with directory and every card."""
    card_views = [_prose_text(card.get("_markdown")) or render_card_markdown(card) for card in cards]
    return render_catalog_markdown(cards) + "\n\n" + "\n\n".join(card_views) + "\n"


def _public_card(card: Mapping[str, Any], *, router_only: bool = False) -> dict[str, Any]:
    if router_only:
        return {"card_id": str(card.get("card_id", "")), "title": _prose_text(card.get("title")),
                "routing_summary": _prose_text(card.get("routing_summary")),
                "differential_boundaries": _prose_items(card.get("differential_boundaries"))}
    return {"card_id": str(card.get("card_id", "")),
            "markdown": _prose_text(card.get("_markdown")) or render_card_markdown(card)}


def stage_c_material(
    arm: str,
    patient_text: str,
    catalog: Sequence[Mapping[str, Any]],
    selected_cards: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    neighbors: Sequence[Mapping[str, Any]],
    d_skill: Sequence[str],
) -> dict[str, Any]:
    """Build an explicit arm-specific whitelist; unsupported arm materials are absent."""
    if arm not in ARM_NAMES:
        raise ValueError(f"unknown Stage C arm: {arm}")
    material: dict[str, Any] = {"patient_text": str(patient_text)}
    material["selected_cards_markdown"] = "\n\n".join(render_card_markdown(card) for card in selected_cards)
    if arm not in {"archskill_puretext_llmrouter", "archskill_nocontrast_puretext"}:
        material["weights"] = [float(w) for w in weights[:len(selected_cards)]]
    if arm == "archskill_anchored_llm":
        material["d_skill"] = list(d_skill[:15])
    if arm == "archskill_cardrag_llm":
        material["neighbors"] = [
            {"text": _clip_example(str(item.get("text", "")), 320), "herbs": _normal_list(item.get("herbs"))}
            for item in neighbors[:3]
        ]
    return material


def build_stage_c_prompt(
    arm: str,
    patient_text: str,
    cards: Sequence[Mapping[str, Any]],
    order: Sequence[int],
    weights: Sequence[float],
    *,
    catalog: Sequence[Mapping[str, Any]] | None = None,
    neighbors: Sequence[Mapping[str, Any]] = (),
    d_skill: Sequence[str] = (),
) -> str:
    selected = [cards[int(i)] for i in order]
    material = stage_c_material(arm, patient_text, catalog or cards, selected, weights, neighbors, d_skill)
    output_schema = {"syndrome": ["证候"], "treatment": ["治法"], "formula": "方名或方义", "herbs": ["规范中药名"], "reasoning": "简短理由"}
    return (
        "请结合患者完整四诊文本与所选技能卡，判断采用主卡或主副卡合方。以主方骨架和方义为基础，结合随症加减与避药规则，独立输出证候、治法、方名、方义及按主次排序的12–18味规范中药。"
        "输出必须是严格 JSON，字段为 syndrome、treatment、formula、herbs、reasoning；herbs 必须是纯字符串数组。只输出 JSON，不输出 Markdown。\n"
        f"输出字段：{json.dumps(output_schema, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def build_router_prompt(patient_text: str, catalog: Sequence[Mapping[str, Any]]) -> str:
    return (
        "只按病例文本和卡片目录选择最适用的两个不同卡片编号；不要补造编号，不得使用向量、训练原例或 d0。"
        "严格 JSON 输出 selected_cards 和简短 reason。\n"
        f"病例文本：{patient_text}\n{render_catalog_markdown(catalog)}"
    )


def build_router_retry_prompt(patient_text: str, catalog: Sequence[Mapping[str, Any]]) -> str:
    """Concise UTF-8 retry prompt that retains the exact pure-text routing allowlist."""
    return (
        "\u53ea\u6309\u75c5\u4f8b\u6587\u672c\u548c\u5361\u7247\u76ee\u5f55\u9009\u62e9\u4e24\u4e2a\u4e0d\u540c\u5361\u7247\u3002"
        "\u4e25\u683c JSON \u8f93\u51fa selected_cards \u548c reason\uff1b\u4e0d\u5f97\u4f7f\u7528\u5411\u91cf\u3001\u8bad\u7ec3\u4f8b\u5b50\u6216 d0\u3002\n"
        f"病例文本：{patient_text}\n{render_catalog_markdown(catalog)}"
    )


def build_stage_c_retry_prompt(
    arm: str,
    patient_text: str,
    cards: Sequence[Mapping[str, Any]],
    order: Sequence[int],
    weights: Sequence[float],
    *,
    catalog: Sequence[Mapping[str, Any]] | None = None,
    neighbors: Sequence[Mapping[str, Any]] = (),
    d_skill: Sequence[str] = (),
) -> str:
    """Concise UTF-8 synthesis retry prompt with the same arm-specific material as the first call."""
    material = stage_c_material(arm, patient_text, catalog or cards,
                                [cards[int(i)] for i in order], weights, neighbors, d_skill)
    return (
        "\u53ea\u8f93\u51fa JSON\uff0c\u5b57\u6bb5\u4e3a syndrome\u3001treatment\u3001formula\u3001herbs\u3001reasoning\u3002"
        "\u4e0d\u8981\u8f93\u51fa Markdown\uff0c\u836f\u7269\u7531\u6a21\u578b\u72ec\u7acb\u9009\u62e9\u3002\n"
        f"{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )


def parse_router_selection(data: Any, valid_ids: set[str]) -> tuple[list[str], str]:
    if not isinstance(data, Mapping):
        return [], "invalid_router_json"
    selected = extract_strings(data.get("selected_cards"))
    selected = [cid for cid in selected if cid in valid_ids]
    selected = list(dict.fromkeys(selected))[:2]
    if len(selected) != 2:
        return [], "pure_text_router_failed"
    return selected, _prose_text(data.get("reason"))


def normalize_prediction(data: Any, normalizer: HerbNormalizer | None = None) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        return {"syndrome": [], "treatment": [], "formula": "", "herbs": [], "reasoning": "", "ok": False,
                "error": "invalid_json"}
    norm = normalizer or HerbNormalizer()
    syn = [deidentify_text(x) for x in extract_strings(data.get("syndrome"))]
    trt = [deidentify_text(x) for x in extract_strings(data.get("treatment"))]
    frm = deidentify_text(_prose_text(data.get("formula")))
    herbs = norm.normalize_list(extract_strings(data.get("herbs")))[:15]
    reasoning = deidentify_text(_prose_text(data.get("reasoning")))
    return {"syndrome": syn[:5], "treatment": trt[:5], "formula": frm,
            "herbs": herbs, "reasoning": reasoning, "ok": bool(herbs),
            "error": "" if herbs else "empty_prescription"}


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _fsync_dir(path.parent)
    finally:
        if temp.exists():
            temp.unlink()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_prediction_barrier(
    out_dir: str | Path,
    predictions_by_doctor: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    expected_per_arm: int = 100,
    expected_doctors: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write every doctor/arm JSONL, fsync and hash all files, then persist the barrier manifest."""
    root = Path(out_dir)
    if expected_doctors is not None and set(predictions_by_doctor) != set(map(str, expected_doctors)):
        raise ValueError("prediction barrier doctor set is incomplete or unexpected")
    pred_dir = root / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"protocol": "archskill-v6-prediction-barrier-v1", "expected_per_arm": int(expected_per_arm),
                                "files": {}, "barrier_complete": False}
    for doctor in sorted(predictions_by_doctor):
        arm_map = predictions_by_doctor[doctor]
        if set(arm_map) != set(ARM_NAMES):
            raise ValueError(f"prediction arms are incomplete for doctor {doctor}")
        doctor_ids: set[str] | None = None
        doctor_keys: set[str] | None = None
        for arm in ARM_NAMES:
            rows = list(arm_map[arm])
            ids = [str(row.get("case_id", "")) for row in rows]
            keys = [str(row.get("text_key", "")) for row in rows]
            if len(rows) != expected_per_arm or len(set(ids)) != expected_per_arm or len(set(keys)) != expected_per_arm:
                raise ValueError(f"prediction count or uniqueness failure for {doctor}/{arm}")
            if doctor_ids is None:
                doctor_ids, doctor_keys = set(ids), set(keys)
            elif set(ids) != doctor_ids or set(keys) != doctor_keys:
                raise ValueError(f"prediction identity set differs across arms for {doctor}/{arm}")
            path = pred_dir / f"{doctor}_{arm}.jsonl"
            content = "".join(json.dumps(dict(row), ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
            _atomic_write(path, content)
            id_digest = hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
            key_digest = hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()
            manifest["files"][path.name] = {
                "doctor": doctor, "arm": arm, "n": len(rows), "sha256": _sha256(path),
                "case_ids_sha256": id_digest, "text_keys_sha256": key_digest,
                "ok_count": sum(bool(row.get("ok")) for row in rows),
                "failed_count": sum(not bool(row.get("ok")) for row in rows),
            }
    manifest["barrier_complete"] = True
    manifest_path = root / "prediction_barrier.json"
    _atomic_write(manifest_path, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def verify_prediction_barrier(out_dir: str | Path, *, expected_per_arm: int = 100) -> dict[str, Any]:
    root = Path(out_dir)
    manifest_path = root / "prediction_barrier.json"
    if not manifest_path.is_file():
        raise ValueError("prediction barrier manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("barrier_complete") or int(manifest.get("expected_per_arm", -1)) != expected_per_arm:
        raise ValueError("prediction barrier is incomplete or has a wrong expected count")
    entries = manifest.get("files", {})
    if not isinstance(entries, Mapping):
        raise ValueError("prediction barrier manifest has invalid file entries")
    identities: dict[str, tuple[set[str], set[str]]] = {}
    doctor_arms: dict[str, set[str]] = defaultdict(set)
    for name, entry in entries.items():
        path = root / "preds" / name
        if not path.is_file() or _sha256(path) != entry.get("sha256"):
            raise ValueError(f"prediction file hash mismatch: {name}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ids = [str(row.get("case_id", "")) for row in rows]
        keys = [str(row.get("text_key", "")) for row in rows]
        if len(rows) != expected_per_arm or len(set(ids)) != expected_per_arm or len(set(keys)) != expected_per_arm:
            raise ValueError(f"prediction file validation failed: {name}")
        if hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest() != entry.get("case_ids_sha256") or \
                hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest() != entry.get("text_keys_sha256"):
            raise ValueError(f"prediction identity manifest mismatch: {name}")
        doctor = str(entry.get("doctor", ""))
        arm = str(entry.get("arm", ""))
        if arm not in ARM_NAMES or name != f"{doctor}_{arm}.jsonl" or arm in doctor_arms[doctor]:
            raise ValueError(f"prediction barrier has an invalid doctor/arm mapping: {name}")
        doctor_arms[doctor].add(arm)
        current = (set(ids), set(keys))
        if doctor in identities and identities[doctor] != current:
            raise ValueError(f"prediction identity set differs across arms for {doctor}")
        identities[doctor] = current
    if not entries or any(arms != set(ARM_NAMES) for arms in doctor_arms.values()):
        raise ValueError("prediction barrier does not contain all five arms for every doctor")
        if sum(bool(row.get("ok")) for row in rows) != int(entry.get("ok_count", -1)) or \
                sum(not bool(row.get("ok")) for row in rows) != int(entry.get("failed_count", -1)):
            raise ValueError(f"prediction status manifest mismatch: {name}")
    return manifest


def run_mock_pipeline(
    p1_train_rows: Sequence[Mapping[str, Any]],
    d0_rows: Sequence[Mapping[str, Any]],
    p1_val_rows: Sequence[Mapping[str, Any]],
    *,
    llm: Any,
    out_dir: str | Path,
    requested_c: int = 30,
) -> dict[str, Any]:
    """Offline A-D integration path over caller-supplied rows; never reads local datasets."""
    root = Path(out_dir)
    train = project_training_cases(p1_train_rows, d0_rows)
    validation = project_validation_inputs(p1_val_rows)
    model, evidence = build_card_evidence(train, requested_c=requested_c)
    root.mkdir(parents=True, exist_ok=True)

    books: dict[str, list[dict[str, Any]]] = {"contrast": [], "nocontrast": []}
    b_audit = []
    for contrast, name in ((True, "contrast"), (False, "nocontrast")):
        for card in evidence:
            prompt = build_stage_b_prompt(card, contrast=contrast)
            compact = build_stage_b_prompt(card, contrast=contrast, compact=True)
            res = llm_json_with_retry(llm, prompt, task=f"archskill_v6_1_stage_b_{name}",
                                      sample_id=f"mock:{name}:{card['card_id']}", max_tokens=2048,
                                      compact_prompt=compact, retry_max_tokens=3072)
            generated = getattr(res, "data", None)
            if not isinstance(generated, Mapping):
                generated = {}
            filtered, counts = filter_card_response(card, generated, contrast=contrast)
            books[name].append(filtered)
            b_audit.append({"card_id": card["card_id"], "mode": name, **counts})
    book_dir = root / "skillbooks"
    for name, content in books.items():
        _atomic_write(book_dir / f"mock_{name}.json", (json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        _atomic_write(book_dir / f"mock_{name}.md", (render_skillbook_markdown(content)).encode("utf-8"))

    catalog_by_mode = {name: [{k: c.get(k, "") for k in ROUTER_FIELDS} for c in values] for name, values in books.items()}
    predictions: dict[str, dict[str, list[dict[str, Any]]]] = {"mock": {arm: [] for arm in ARM_NAMES}}
    normalizer = HerbNormalizer()
    for arm in ARM_NAMES:
        mode = "nocontrast" if arm == "archskill_nocontrast_puretext" else "contrast"
        cards = books[mode]
        catalog = catalog_by_mode[mode]
        for val in validation:
            query = None
            top: list[int] = []
            weights: list[float] = []
            selected_ids: list[str] = []
            route_reason = ""
            if arm in {"archskill_puretext_llmrouter", "archskill_nocontrast_puretext"}:
                route_prompt = build_router_prompt(val.text, catalog)
                route_res = llm_json_with_retry(llm, route_prompt, task=f"{arm}_router",
                                                sample_id=f"mock:{arm}:{val.case_id}:route", max_tokens=512,
                                                compact_prompt=build_router_retry_prompt(val.text, catalog),
                                                retry_max_tokens=1536)
                chosen, route_reason = parse_router_selection(getattr(route_res, "data", None), {c["card_id"] for c in cards})
                if chosen:
                    top = [next(i for i, c in enumerate(cards) if c["card_id"] == cid) for cid in chosen]
                    weights = [0.5, 0.5]
                    selected_ids = chosen
            else:
                query = model.transform([val.text])
                order, probs = model.route_rank(query, "router_centroid")
                top = order[0, :2].astype(int).tolist()
                weights = (probs[0, top] / probs[0, top].sum()).tolist()
                selected_ids = [str(cards[i]["card_id"]) for i in top]
                route_reason = "centroid"
            if top:
                chosen_cards = [cards[i] for i in top]
                d_skill = ranked_prediction(card_score_map(model, top, weights), limit=15)
            else:
                chosen_cards, d_skill = [], []
            neighbors: list[dict[str, Any]] = []
            if arm == "archskill_cardrag_llm":
                assert query is not None
                scores = np.asarray(model.x_train @ query.T).ravel()
                nearest = np.argsort(-scores, kind="stable")
                chosen_train = []
                for i in nearest:
                    row = train[int(i)]
                    if row.text_key == val.text_key:
                        continue
                    chosen_train.append({"text": row.text, "herbs": list(row.herbs)})
                    if len(chosen_train) == 3:
                        break
                neighbors = chosen_train
            prompt = build_stage_c_prompt(arm, val.text, cards, top, weights, catalog=catalog,
                                          neighbors=neighbors, d_skill=d_skill)
            res = llm_json_with_retry(llm, prompt, task=arm, sample_id=f"mock:{arm}:{val.case_id}",
                                      max_tokens=1024, compact_prompt=build_stage_c_retry_prompt(
                                          arm, val.text, cards, top, weights, catalog=catalog,
                                          neighbors=neighbors, d_skill=d_skill), retry_max_tokens=1536)
            payload = normalize_prediction(getattr(res, "data", None), normalizer)
            predictions["mock"][arm].append({
                "case_id": val.case_id,
                "text_key": val.text_key,
                **payload,
                "selected_card_ids": selected_ids,
                "router_reason": route_reason,
                "endpoint_id": str(getattr(res, "endpoint_id", "mock")),
                "cached": bool(getattr(res, "cached", False)),
            })

    barrier = write_prediction_barrier(root, predictions, expected_per_arm=len(validation))
    verify_prediction_barrier(root, expected_per_arm=len(validation))
    audit_dir = root / "audit"
    _atomic_write(audit_dir / "stage_d_started.json", b'{"after_prediction_barrier":true}\n')
    # Only after the durable barrier do we inspect gold and launch rationale checks.
    val_gold = {str(row["case_id"]): row for row in p1_val_rows}
    score_count = 0
    judge_count = 0
    for arm in ARM_NAMES:
        for pred in predictions["mock"][arm]:
            gold = val_gold[pred["case_id"]]
            score_count += 1
            for field in ("syndrome", "treatment"):
                terms = extract_strings(gold.get(field))
                if not terms:
                    continue
                judge = llm_json_with_retry(
                    llm,
                    f"字段：{field}\n预测：{json.dumps(pred[field], ensure_ascii=False)}\n标注：{json.dumps(terms, ensure_ascii=False)}",
                    task=f"archskill_v6_1_mock_judge_{field}",
                    sample_id=f"mock:judge:{arm}:{pred['case_id']}:{field}",
                    max_tokens=256,
                    compact_prompt=f"字段：{field}\n预测和标注语义是否等价？仅 JSON。",
                )
                judge_count += 1
    return {"stages": ["A", "B", "C", "D"], "prediction_barrier": barrier,
            "scored_cases": score_count, "judge_requests": judge_count, "stage_b_audit": b_audit,
            "cluster_count": model.cluster_count}

