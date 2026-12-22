"""Offline compact views and card-only routing diagnostics for ArchSkill v6.1.

The renderers operate only on already-generated training-card JSON.  The TF-IDF
router fits one document per rendered card and exposes the fitted vocabulary
hash so a caller can audit that no case text entered the fit.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..baselines import estimate_tokens


_CARD_ID = re.compile(r"\bC\d{2}\b")
_FREQ = re.compile(r"(?:频率|出现率|药频|P\s*[=<>])", re.I)
_CLAUSE_SPLIT = re.compile(r"[，、；。！？]+")


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (tuple, list)):
        result: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                result.append(item.strip())
            elif isinstance(item, Mapping):
                for key in ("text", "content", "reason", "explanation", "name", "herb"):
                    if isinstance(item.get(key), str) and item[key].strip():
                        result.append(item[key].strip())
                        break
        return result
    if isinstance(value, Mapping):
        for key in ("text", "content", "reason", "explanation", "name", "herb"):
            if isinstance(value.get(key), str) and value[key].strip():
                return [value[key].strip()]
    return []


def _atoms(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        for part in _CLAUSE_SPLIT.split(value):
            item = part.strip(" \t\r\n，、；。！？:：")
            if not item or item in seen:
                continue
            seen.add(item)
            out.append(item)
    return out


def _unique_units(values: Sequence[str], covered_by: Sequence[str] = ()) -> list[str]:
    covered = [x for x in covered_by if x]
    result: list[str] = []
    for item in _atoms(values):
        if any(item in parent for parent in covered if len(parent) >= len(item)):
            continue
        if any(item in parent for parent in result if len(parent) >= len(item)):
            continue
        result.append(item)
    return result


def _observable_text(text: str, herb_names: set[str]) -> bool:
    return (not any(name and name in text for name in herb_names)
            and not _FREQ.search(text)
            and not re.search(r"\bC\d{2}\b", text))


def _herb_names(card: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for key in ("core_backbone_stats", "frequent_adjuncts_stats", "textbook_traps"):
        for row in card.get(key, []) if isinstance(card.get(key), list) else []:
            if isinstance(row, Mapping) and isinstance(row.get("herb"), str):
                names.add(row["herb"])
    for row in card.get("core_herbs_with_roles", []) if isinstance(card.get("core_herbs_with_roles"), list) else []:
        if isinstance(row, Mapping):
            name = row.get("name") or row.get("herb")
            if isinstance(name, str):
                names.add(name)
    # Include short aliases present in the card's own frequency lists.  These
    # suffixes remove forms such as ``燀苦杏仁`` when prose uses ``杏仁``.
    for name in tuple(names):
        for start in range(len(name)):
            for end in range(start + 2, len(name) + 1):
                names.add(name[start:end])
    return names


def _summary(card: Mapping[str, Any], herb_names: set[str]) -> tuple[str, str]:
    summary = " ".join(_strings(card.get("routing_summary"))).strip()
    if summary and _observable_text(summary, herb_names):
        return summary, "routing_summary"
    indications = [x for x in _strings(card.get("indications")) if _observable_text(x, herb_names)]
    if indications:
        return min(indications, key=lambda x: (len(x), x)), "indications_fallback"
    return "", "unavailable"


def render_compact_catalog(cards: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Render a short observable TOC with the card's main and rival cues."""
    lines = ["## \u5361\u7247\u76ee\u5f55"]
    counts = {"routing_summary": 0, "indications_fallback": 0, "unavailable": 0}
    examples: dict[str, list[dict[str, str]]] = defaultdict(list)
    for card in cards:
        cid = str(card.get("card_id", ""))
        title = " ".join(_strings(card.get("title"))).strip() or f"\u533b\u6848\u5f52\u7eb3\u5361{cid}"
        names = _herb_names(card)
        if not _observable_text(title, names):
            title = f"\u533b\u6848\u5f52\u7eb3\u5361{cid}"
        summary, source = _summary(card, names)
        counts[source] += 1
        if len(examples[source]) < 3:
            examples[source].append({"card_id": cid, "source": source, "text": summary})
        units = _atoms([summary])
        main = units[0] if units else ""
        diagnostic = next((unit for unit in units[1:] if "\u820c" in unit or "\u8109" in unit), "")
        if not diagnostic and len(units) > 1:
            diagnostic = units[-1]
        differential = _differential_units(card, [main, diagnostic])
        rival = next((item.removeprefix("\u7ade\u4e89\uff1a") for item in differential
                      if item.startswith("\u7ade\u4e89\uff1a")), "")
        used = {main, diagnostic, rival}
        supporting = [unit for unit in units if unit and unit not in used][:3]
        supporting_text = "\u3001".join(supporting)
        details = [part for part in (f"\u4e3b\u75c7\uff1a{main}" if main else "",
                                     f"\u820c\u8109\uff1a{diagnostic}" if diagnostic and diagnostic != main else "",
                                     f"\u4f34\u89c1\uff1a{supporting_text}" if supporting else "",
                                     f"\u9274\u522b\uff1a{rival}" if rival else "") if part]
        if not details and summary:
            details.append(summary)
        lines.append(f"- [{cid}] {title}" + ("\uff5c" + "\uff1b".join(details) if details else ""))
    rendered = "\n".join(lines)
    return rendered, {"counts": counts, "examples": dict(examples), "tokens": estimate_tokens(rendered),
                      "render_policy": "main symptom + tongue/pulse unit + competing boundary when available"}


def _freq_pct(value: Any) -> int:
    try:
        return int(round(float(value) * 100))
    except (TypeError, ValueError):
        return 0


def _core_lines(card: Mapping[str, Any]) -> list[str]:
    roles = card.get("core_herbs_with_roles", [])
    stats = {str(x.get("herb", "")): x.get("p", 0.0)
             for x in card.get("core_backbone_stats", []) if isinstance(x, Mapping)}
    groups: dict[int, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for row in roles if isinstance(roles, list) else []:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or row.get("herb") or "").strip()
        role = str(row.get("role") or "").strip()
        fn = str(row.get("function") or "").strip()
        if not name:
            continue
        seen.add(name)
        primary_fn = next((part.strip() for part in _CLAUSE_SPLIT.split(fn) if part.strip()), "")
        pct = _freq_pct(row.get("observed_p", stats.get(name, 0.0)))
        groups[pct].append(f"{role}{name}" + (f"({primary_fn})" if primary_fn else ""))
    # The ranked first 15 are the principal formula skeleton; the remaining
    # training frequency entries are not promoted into the core list.
    for row in (card.get("core_backbone_stats", [])[:15]
                if isinstance(card.get("core_backbone_stats"), list) else []):
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("herb", "")).strip()
        if name and name not in seen:
            groups[_freq_pct(row.get("p", 0.0))].append(name)
    return [f"{pct}%：{'、'.join(groups[pct])}" for pct in sorted(groups, reverse=True)]


def _adjunct_lines(card: Mapping[str, Any]) -> list[str]:
    bands: dict[str, list[str]] = {"≥50%": [], "30–49%": [], "20–29%": [], "<20%": []}
    for row in card.get("frequent_adjuncts_stats", []) if isinstance(card.get("frequent_adjuncts_stats"), list) else []:
        if not isinstance(row, Mapping) or not row.get("herb"):
            continue
        pct = _freq_pct(row.get("p", 0.0))
        band = "≥50%" if pct >= 50 else "30–49%" if pct >= 30 else "20–29%" if pct >= 20 else "<20%"
        bands[band].append(str(row["herb"]))
    return [f"{band}：{'、'.join(names)}" for band, names in bands.items() if names]


def _mod_lines(card: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    actions = {"ADD": "加", "SUPPRESS": "避", "REPLACE": "换"}
    for row in card.get("conditional_modifications", []) if isinstance(card.get("conditional_modifications"), list) else []:
        if not isinstance(row, Mapping):
            continue
        trigger_units = _atoms(_strings(row.get("trigger")))
        # Keep complete symptom clauses rather than cutting prose at a token
        # boundary; the full trigger remains available in the source JSON.
        trigger = "、".join(trigger_units[:2])
        raw_reason = " ".join(_strings(row.get("reason"))).strip()
        reason = _compact_mod_reason(raw_reason, card)
        herbs = "、".join(_strings(row.get("herbs")))
        action = actions.get(str(row.get("action", "")).upper(), str(row.get("action", "")))
        if trigger and herbs and reason:
            out.append(f"{trigger}→{action}{herbs}（{reason}）")
    return out


def _differential_units(card: Mapping[str, Any], covered: Sequence[str]) -> list[str]:
    """Keep complete distinguishing clauses from two boundaries, without boilerplate."""
    boundaries = _strings(card.get("differential_boundaries"))
    candidates: list[tuple[str, str]] = []
    for boundary in boundaries:
        sides = re.split(r"[；。]|，?\s*(?:若|如果)", boundary, maxsplit=1)
        positive = _atoms([sides[0]])
        negative = _atoms([sides[1]]) if len(sides) > 1 else []
        for label, side in (("本卡", positive), ("竞争", negative)):
            units = [unit for unit in side
                     if not re.fullmatch(r"(?:选本卡|则归竞争卡|则选本卡|选竞争卡|选该卡)", unit)
                     and not any(unit in parent for parent in covered if len(parent) >= len(unit))]
            if units:
                # Whole comma-delimited clinical units are retained; the selector
                # boilerplate is supplied by the label, not copied from each clause.
                chosen = units[0]
                chosen = re.sub(r"^(?:若|如|见|则)", "", chosen)
                candidates.append((label, chosen))
    out: list[str] = []
    seen: set[tuple[str, str]] = set()
    for item in candidates:
        if item not in seen:
            seen.add(item)
            out.append(f"{item[0]}：{item[1]}")
    # Two full comparisons give both the positive and competing side while
    # avoiding repeated restatements across all 2–3 source boundaries.
    return out[:4]


def _trap_lines(card: Mapping[str, Any]) -> list[str]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in card.get("textbook_traps", []) if isinstance(card.get("textbook_traps"), list) else []:
        if not isinstance(row, Mapping):
            continue
        herb = str(row.get("herb") or "").strip()
        reason = _remove_herb_mentions(
            " ".join(_strings(row.get("reason") or row.get("explanation"))), card
        )
        if herb and reason:
            if re.search(r"无证据支持.*(?:常规加入|替代)|未依赖", reason):
                category = "高误用风险；本卡无常规加入或替代依据"
            else:
                parts = _atoms([reason])
                category = parts[0] if parts else "训练统计不支持常规加入"
            grouped[category].append(herb)
    return [f"{'、'.join(herbs)}：{reason}" for reason, herbs in grouped.items()]


def _remove_herb_mentions(text: str, card: Mapping[str, Any]) -> str:
    """Remove ingredients from prose already listed in the structured card."""
    result = text
    for herb in sorted(_herb_names(card), key=len, reverse=True):
        if herb:
            result = result.replace(herb, "")
    result = re.sub(r"[、，、]+", "、", result)
    result = re.sub(r"、+(；|。)", r"\1", result)
    result = re.sub(r"；{2,}", "；", result)
    result = re.sub(r"。{2,}", "。", result)
    result = re.sub(r"^[、；：]+|[、；：]+$", "", result)
    return result.strip()


def _formula_rationale(card: Mapping[str, Any]) -> str:
    """Keep formula-group actions and whole-formula strategy without ingredient repeats."""
    raw = " ".join(_strings(card.get("formula_rationale"))).strip()
    core_functions = [
        unit for row in card.get("core_herbs_with_roles", []) if isinstance(row, Mapping)
        for unit in _atoms(_strings(row.get("function")))
    ]
    treatments = _unique_units(_strings(card.get("abduced_treatment")))
    effect_terms = (
        "\u5f15\u706b\u5f52\u5143", "\u6e29\u517b", "\u6e29\u52a9", "\u6e29\u8865", "\u52a9\u6c14\u5316",
        "\u6c14\u5316", "\u6ecb\u9634", "\u6ecb\u80be", "\u6ecb\u809d", "\u6f5c\u9633", "\u5e73\u809d",
        "\u606f\u98ce", "\u5b81\u5fc3", "\u5b89\u795e", "\u89e3\u90c1", "\u6e05\u5fc3", "\u6e05\u70ed",
        "\u6e05\u90c1\u70ed", "\u6d3b\u8840", "\u901a\u7edc", "\u5065\u813e", "\u8c03\u4e2d", "\u8c03\u548c",
        "\u6da6\u80a0", "\u901a\u4fbf", "\u884c\u6c14", "\u7406\u6c14", "\u964d\u6c14", "\u5316\u75f0",
        "\u6b62\u54b3", "\u901a\u7a8d", "\u5ba3\u80ba", "\u6563\u5bd2", "\u5bbd\u80f8", "\u901a\u8151",
        "\u6e05\u80ba", "\u6cfb\u70ed", "\u5316\u6e7f", "\u6e17\u6e7f", "\u5229\u6c34", "\u6b62\u75db",
        "\u6d88\u80c0", "\u8865\u4e2d", "\u76ca\u6c14", "\u548c\u80c3", "\u4e0b\u6c14", "\u795b\u98ce",
        "\u71e5\u6e7f", "\u5229\u54bd", "\u6d88\u98df", "\u5bfc\u6ede", "\u6563\u7ed3", "\u6e05\u89e3\u90c1\u70ed",
    )
    covered_text = "\u3001".join([*core_functions, *treatments])
    covered_effects = {term for term in effect_terms if term in covered_text}
    clauses = re.split(r"[\uFF1B;\u3002]+", raw)
    actions: list[str] = []
    for clause in clauses:
        prose = _remove_herb_mentions(clause, card)
        for marker in ("\u4f46\u8bc1\u636e\u6709\u9650", "\u4ec5\u4f5c\u6761\u4ef6\u53c2\u8003"):
            if marker in prose:
                prose = prose.split(marker, 1)[0]
        for marker in ("\u9488\u5bf9", "\u5207\u5408", "\u5951\u5408"):
            if marker in prose:
                before, after = prose.split(marker, 1)
                anchors = ("\u589e\u5f3a", "\u7b49", "\u4f50", "\u52a9", "\u53ef\u589e")
                positions = [(after.rfind(anchor), anchor) for anchor in anchors]
                position, anchor = max(positions, default=(-1, ""))
                if position >= 0:
                    prose = after[position + len(anchor):]
                elif any(strategy in after for strategy in (
                    "\u6807\u672c", "\u6563\u7ed3", "\u4e0d\u4f24\u6b63", "\u517c\u987e",
                )):
                    boundary = re.search(r"[\uff0c\u3001\uff1b]", after)
                    prose = after[boundary.end():] if boundary else after
                else:
                    prose = before
        for marker in ("\u4f50", "\u7b49\u3001"):
            if marker in prose:
                tail = prose.rsplit(marker, 1)[-1]
                if len(tail.strip(" \u3001\uff0c\uff1b\uff1a\u3002")) >= 2:
                    prose = tail
        prose = re.sub(r"^(?:\u5168\u65b9|\u6574\u65b9|\u65b9\u4ee5|\u914d\u4f0d|\u914d|\u7b49|\u517c)", "", prose)
        prose = re.sub(r"\u914d\u4f0d|\u4ec5\u4f5c\u6761\u4ef6\u53c2\u8003|\u4f46\u8bc1\u636e\u6709\u9650", "", prose)
        prose = prose.strip(" \u3001\uff0c\uff1b\uff1a\u3002")
        if len(prose) < 2:
            continue
        # These functions remain visible in the structured core-herb section.
        if any(prose in function or function in prose for function in core_functions if function):
            continue
        effects = {term for term in effect_terms if term in prose}
        preserves_strategy = any(
            marker in prose for marker in ("\u5e76\u884c", "\u517c\u987e", "\u6807\u672c", "\u4e0d\u8151", "\u4e0d\u4f10", "\u4e0d\u4f24\u6b63")
        )
        if effects and effects <= covered_effects and not preserves_strategy:
            continue
        # Collapse nested duplicate fragments while retaining the longer meaning.
        duplicate = next((i for i, old in enumerate(actions) if prose in old or old in prose), None)
        if duplicate is None:
            actions.append(prose)
        elif len(prose) > len(actions[duplicate]):
            actions[duplicate] = prose
    if actions:
        return "\uff1b".join(actions)
    return treatments[0] if treatments else ""


def _compact_mod_reason(raw: str, card: Mapping[str, Any]) -> str:
    reason = _remove_herb_mentions(raw, card)
    reason = re.sub(r"\u3001?\u4e0e[^\uff1b\u3002]*?(?:\u76f8\u5173|\u76f8\u5408|\u540c\u6b65\u51fa\u73b0)", "", reason)
    reason = re.sub(r"(?:\u60a3\u513f|\u60a3\u8005)\s*\d{1,2}\u5c81?", "", reason)
    reason = re.sub(r"\u75c5\u4f8b\u7279\u5f81", "", reason)
    # Keep the therapeutic rationale and discard case-like evidence clauses.
    markers = ("\u53d6\u5176", "\u53ef", "\u5b9c")
    hits = [(reason.rfind(marker), marker) for marker in markers]
    position, marker = max(hits, default=(-1, ""))
    if position >= 0:
        reason = reason[position + len(marker):]
    elif any(flag in reason for flag in ("\u63d0\u793a", "\u65f6\u52a0", "\u51fa\u73b0", "\u5185\u505c")):
        units = _atoms([reason])
        reason = units[-1] if units else reason
    elif any(flag in reason for flag in ("\u8bad\u7ec3\u4f8b", "\u8bad\u7ec3\u8bc1\u636e", "\u9891\u6b21", "\u540e\u9a8c", "\u7edf\u8ba1")):
        parts = re.split(r"[\uff0c\uff1b\u3002]", reason)
        reason = parts[-1] if parts else reason
    return reason.strip(" \u3001\uff0c\uff1b\uff1a\u3002")


def render_compact_card(card: Mapping[str, Any]) -> str:
    """Create a semantic-unit-deduplicated Markdown view without editing JSON."""
    cid = str(card.get("card_id", ""))
    title = " ".join(_strings(card.get("title"))).strip() or f"医案归纳卡{cid}"
    summary = " ".join(_strings(card.get("routing_summary"))).strip()
    indications = _unique_units(_strings(card.get("indications")), [summary])
    boundaries = _differential_units(card, [summary, *indications])
    syndrome = _unique_units(_strings(card.get("abduced_syndrome")))[:1]
    treatment = _unique_units(_strings(card.get("abduced_treatment")))[:1]
    rationale = _formula_rationale(card)
    core = _core_lines(card)
    adjuncts = _adjunct_lines(card)
    mods = _mod_lines(card)
    traps = _trap_lines(card)

    lines = [f"### [{cid}] {title}"]
    if summary:
        lines.append(f"辨證要點：{summary}")
    if indications:
        lines.append("补充指征：" + "；".join(indications))
    if boundaries:
        lines.append("鉴别：" + "；".join(boundaries))
    if syndrome:
        lines.append("证候：" + "、".join(syndrome))
    if treatment:
        lines.append("治法：" + "、".join(treatment))
    if rationale:
        lines.append("方义：" + rationale)
    if core:
        lines.append("骨干药：" + "；".join(core))
    if adjuncts:
        lines.append("常用佐药：" + "；".join(adjuncts))
    if mods:
        lines.append("加减：" + "；".join(mods))
    lines.append("避药：" + ("；".join(traps) if traps else "未见训练避药证据"))
    if not bool(card.get("generation_ok", True)):
        # Keep malformed or failed Stage B rows visible and auditable; never emit
        # the raw model response into a compact inference view.
        error = str(card.get("generation_error") or "结构校验失败")
        lines.append(f"生成审计：无效卡（{error}）")
    return "\n".join(lines)


def render_compact_skillbook(cards: Sequence[Mapping[str, Any]]) -> tuple[str, dict[str, Any]]:
    catalog, catalog_audit = render_compact_catalog(cards)
    views = [render_compact_card(card) for card in cards]
    book = catalog + "\n\n" + "\n\n".join(views) + "\n"
    per_card = [estimate_tokens(view) for view in views]
    pair_max = max((per_card[i] + per_card[j] for i in range(len(per_card))
                    for j in range(i + 1, len(per_card))), default=0)
    book_tokens = estimate_tokens(book)
    catalog_tokens = estimate_tokens(catalog)
    violations = []
    if any(value > 450 for value in per_card):
        violations.append("card > 450 tokens")
    if pair_max > 1000:
        violations.append("card pair > 1000 tokens")
    if not 1600 <= catalog_tokens <= 2400:
        violations.append("catalog outside 1600–2400 tokens")
    if book_tokens > 13000:
        violations.append("skillbook > 13000 tokens")
    if violations:
        raise ValueError("compact skillbook budget failed: " + "; ".join(violations))
    report = {
        "card_count": len(cards),
        "catalog_tokens": catalog_tokens,
        "card_tokens": per_card,
        "card_mean_tokens": float(np.mean(per_card)) if per_card else 0.0,
        "card_min_tokens": min(per_card, default=0),
        "card_max_tokens": max(per_card, default=0),
        "card_pair_max_tokens": pair_max,
        "book_tokens": book_tokens,
        "catalog_source_audit": catalog_audit,
        "card_limit_over_450": 0,
        "book_limit_over_13000": 0,
    }
    return book, report


def card_body_from_skillbook(markdown: str) -> dict[str, str]:
    """Extract card bodies only; omit the TOC and the leading routing IDs."""
    matches = list(re.finditer(r"(?m)^###\s+\[(C\d{2})\]\s+(?P<title>[^\n]*)\n", markdown))
    bodies: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = match.group("title").strip() + "\n" + markdown[match.end():end].strip()
        body = _CARD_ID.sub("", body)
        if not body:
            body = " "
        bodies[match.group(1)] = body
    return bodies


def fit_card_text_tfidf(card_markdown: str, *, source_name: str) -> tuple[TfidfVectorizer, dict[str, Any]]:
    """Fit char 2–4gram L2 TF-IDF on card Markdown bodies only."""
    bodies = card_body_from_skillbook(card_markdown)
    if not bodies:
        raise ValueError("no card bodies found for TF-IDF fit")
    ids = sorted(bodies)
    docs = [bodies[cid] for cid in ids]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), norm="l2", lowercase=False,
                                 use_idf=True, smooth_idf=True, sublinear_tf=False, dtype=np.float64)
    matrix = vectorizer.fit_transform(docs)
    vectorizer._archskill_card_matrix = matrix
    vocab_payload = "\n".join(vectorizer.get_feature_names_out().tolist()).encode("utf-8")
    body_payload = "\n\0\n".join(docs).encode("utf-8")
    audit = {
        "fit_source": source_name,
        "fit_document_ids": ids,
        "fit_document_count": len(docs),
        "fit_body_sha256": hashlib.sha256(body_payload).hexdigest(),
        "vocabulary_sha256": hashlib.sha256(vocab_payload).hexdigest(),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "analyzer": "char",
        "ngram_range": [2, 4],
        "norm": "l2",
        "fit_inputs": "card Markdown bodies only; directory and card IDs removed",
    }
    return vectorizer, audit


def route_tfidf(vectorizer: TfidfVectorizer, card_ids: Sequence[str], query_texts: Sequence[str]) -> list[dict[str, Any]]:
    """Transform x only and return stable score-ranked Top2 card routes."""
    if len(set(card_ids)) != len(card_ids):
        raise ValueError("card IDs must be unique")
    matrix = vectorizer.transform(list(query_texts))
    out: list[dict[str, Any]] = []
    for row in range(matrix.shape[0]):
        # Fit-time row order is sorted C01...C30, so stable argsort is the tie rule.
        # Use the card matrix attached by caller through vectorizer's private audit
        # attribute to keep transform-only query behavior explicit.
        card_matrix = getattr(vectorizer, "_archskill_card_matrix", None)
        if card_matrix is None:
            raise ValueError("fitted vectorizer is missing its card-only matrix")
        sims = np.asarray(matrix[row].dot(card_matrix.T).toarray()).ravel()
        order = np.argsort(-sims, kind="stable")[:2]
        out.append({"selected_card_ids": [str(card_ids[int(i)]) for i in order],
                    "scores": [float(sims[int(i)]) for i in order]})
    return out


def top2_route_weights(scores: Sequence[float], *, similarity_weighted: bool) -> list[float]:
    """Return an explicit two-card mixture, with a stable all-zero fallback."""
    if len(scores) != 2:
        raise ValueError("a card route must contain exactly two scores")
    if not similarity_weighted:
        return [0.5, 0.5]
    values = [max(0.0, float(value)) for value in scores]
    total = sum(values)
    if total <= 0.0:
        return [0.5, 0.5]
    return [value / total for value in values]


def card_only_score_map(
    cards: Sequence[Mapping[str, Any]], selected_card_ids: Sequence[str], weights: Sequence[float],
) -> dict[str, float]:
    """Mix frozen Stage A card formula scores using the card_only program rule."""
    if len(selected_card_ids) != 2 or len(weights) != 2:
        raise ValueError("card_only scoring requires a valid Top2 route and two weights")
    weight_values = [float(value) for value in weights]
    if any(not np.isfinite(value) or value < 0 for value in weight_values) or sum(weight_values) <= 0:
        raise ValueError("card_only weights must be finite, nonnegative, and have positive sum")
    weight_total = sum(weight_values)
    weight_values = [value / weight_total for value in weight_values]
    by_id = {str(card.get("card_id", "")): card for card in cards}
    if len(by_id) != len(cards) or any(card_id not in by_id for card_id in selected_card_ids):
        raise ValueError("card_only route references missing or duplicate card IDs")
    scores: dict[str, float] = defaultdict(float)
    for card_id, weight in zip(selected_card_ids, weight_values, strict=True):
        card = by_id[card_id]
        suppressed = {
            str(item.get("herb", "")) for item in card.get("suppress_herbs", [])
            if isinstance(item, Mapping) and item.get("herb")
        }
        formula = card.get("full_formula_scores", {})
        if not isinstance(formula, Mapping):
            raise ValueError(f"card {card_id} has no formula score map")
        for herb, probability in formula.items():
            name, value = str(herb), float(probability)
            if name and name not in suppressed and value > 0 and np.isfinite(value):
                scores[name] += weight * value
    return dict(scores)


def rank_card_only_scores(scores: Mapping[str, float], *, limit: int = 30) -> list[str]:
    """Match the ArchSkill program's score-descending, herb-name tie rule."""
    return [name for name, value in sorted(scores.items(), key=lambda item: (-float(item[1]), item[0]))
            if float(value) > 0][:int(limit)]


def _core_band_lines(card: Mapping[str, Any]) -> list[str]:
    role_map: dict[str, tuple[str, str, int]] = {}
    stats = {str(x.get("herb", "")): x.get("p", 0.0)
             for x in card.get("core_backbone_stats", []) if isinstance(x, Mapping)}
    roles = card.get("core_herbs_with_roles", [])
    for row in roles if isinstance(roles, list) else []:
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("name") or row.get("herb") or "").strip()
        if not name:
            continue
        raw_function = str(row.get("function") or "").strip()
        function = next((part.strip() for part in _CLAUSE_SPLIT.split(raw_function) if part.strip()), "")
        role = {"??": "?", "??": "?", "??": "?", "??": "?"}.get(
            str(row.get("role") or "").strip(), ""
        )
        role_map[name] = (role, function, _freq_pct(row.get("observed_p", stats.get(name, 0.0))))
    bands: dict[str, dict[tuple[str, str], list[str]]] = {
        "\u226590%": defaultdict(list), "70\u201389%": defaultdict(list),
        "50\u201369%": defaultdict(list), "20\u201349%": defaultdict(list),
        "<20%": defaultdict(list),
    }
    for row in (card.get("core_backbone_stats", [])[:15]
                if isinstance(card.get("core_backbone_stats"), list) else []):
        if not isinstance(row, Mapping):
            continue
        name = str(row.get("herb", "")).strip()
        if not name:
            continue
        role, function, pct = role_map.get(name, ("", "", _freq_pct(row.get("p", 0.0))))
        band = "\u226590%" if pct >= 90 else "70\u201389%" if pct >= 70 else "50\u201369%" if pct >= 50 else "20\u201349%" if pct >= 20 else "<20%"
        bands[band][(role, function)].append(name)
    out: list[str] = []
    for band, groups in bands.items():
        if not groups:
            continue
        parts = []
        for (role, function), names in groups.items():
            listed = "\u3001".join(names)
            parts.append((role + listed if role else listed) + (f"({function})" if function else ""))
        out.append(f"{band}:" + "\u3001".join(parts))
    return out


def _compact_card_view(card: Mapping[str, Any]) -> str:
    cid = str(card.get("card_id", ""))
    title = " ".join(_strings(card.get("title"))).strip() or f"医案归纳卡{cid}"
    summary = " ".join(_strings(card.get("routing_summary"))).strip()
    summary_parts = _atoms([summary])
    if estimate_tokens(summary) > 60 and len(summary_parts) > 2:
        # Preserve the presenting clue and the tongue/pulse discriminator.
        # The complete source summary remains in JSON and original Markdown.
        diagnostic = next((part for part in summary_parts[1:]
                           if "舌" in part or "脉" in part), "")
        summary = "、".join(x for x in (summary_parts[0], diagnostic or summary_parts[-1]) if x)
    indications = _unique_units(_strings(card.get("indications")), [summary])
    differentials = _differential_units(card, [summary, *indications])
    positive = next((x for x in differentials if x.startswith("本卡：")), "")
    competing = next((x for x in differentials if x.startswith("竞争：")), "")
    syndrome = _unique_units(_strings(card.get("abduced_syndrome")))[:1]
    treatment = _unique_units(_strings(card.get("abduced_treatment")))[:1]
    rationale = _formula_rationale(card)
    adjuncts = _adjunct_lines(card)
    mods = _compact_mod_lines(card)
    traps = _compact_trap_lines(card)

    lines = [f"### [{cid}] {title}"]
    if summary:
        lines.append(f"指征/辨证：{summary}")
    distinguishing = competing or positive
    if distinguishing:
        lines.append("鉴别：" + distinguishing)
    if syndrome:
        lines.append("证候：" + "、".join(syndrome))
    if treatment:
        lines.append("治法：" + "、".join(treatment))
    if rationale:
        lines.append("方义：" + rationale)
    core = _core_band_lines(card)
    if core:
        lines.append("骨干药：" + "；".join(core))
    if adjuncts:
        lines.append("佐药：" + "；".join(adjuncts))
    if mods:
        lines.append("加减：" + "；".join(mods))
    lines.append("避药：" + ("；".join(traps) if traps else "未见训练避药证据"))
    if not bool(card.get("generation_ok", True)):
        lines.append("生成审计：无效卡（结构校验失败）")
    return "\n".join(lines)


# The compact exporter uses this stricter renderer; the earlier definition is
# retained above only to keep the source history easy to compare during review.
render_compact_card = _compact_card_view


def _compact_mod_lines(card: Mapping[str, Any]) -> list[str]:
    actions = {"ADD": "+", "SUPPRESS": "避", "REPLACE": "换"}
    out: list[str] = []
    for row in card.get("conditional_modifications", []) if isinstance(card.get("conditional_modifications"), list) else []:
        if not isinstance(row, Mapping):
            continue
        trigger_units = _atoms(_strings(row.get("trigger")))
        trigger = "、".join(trigger_units[:1])
        raw_reason = " ".join(_strings(row.get("reason"))).strip()
        reason = _compact_mod_reason(raw_reason, card)
        herbs = "、".join(_strings(row.get("herbs")))
        action = actions.get(str(row.get("action", "")).upper(), str(row.get("action", "")))
        if trigger and herbs and reason:
            out.append(f"{trigger}→{action}{herbs}（{reason}）")
    return out


def _compact_trap_lines(card: Mapping[str, Any]) -> list[str]:
    traps = [row for row in card.get("textbook_traps", []) if isinstance(row, Mapping)] \
        if isinstance(card.get("textbook_traps"), list) else []
    stats: dict[str, list[str]] = defaultdict(list)
    other: dict[str, list[str]] = defaultdict(list)
    for row in traps:
        herb = str(row.get("herb") or "").strip()
        reason = _remove_herb_mentions(
            " ".join(_strings(row.get("reason") or row.get("explanation"))), card
        )
        if not herb or not reason:
            continue
        try:
            posterior = float(row.get("posterior_fp"))
        except (TypeError, ValueError):
            posterior = None
        if posterior is not None and re.search(r"统计|后验|误用|常规加入|替代", reason):
            band = "≥90%" if posterior >= 0.9 else "80–89%" if posterior >= 0.8 else "70–79%" if posterior >= 0.7 else "<70%"
            stats[band].append(herb)
        else:
            parts = _atoms([reason])
            detail = min(parts, key=len) if parts else "理由见结构化原卡"
            other[detail].append(herb)
    out = [f"误用率{band}：{'、'.join(names)}（不支持常规加入）" for band, names in stats.items()]
    out.extend(f"{'、'.join(names)}：{reason}" for reason, names in other.items())
    return out
