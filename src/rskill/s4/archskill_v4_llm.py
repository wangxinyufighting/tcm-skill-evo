"""ArchSkill v4 (RSME): Grounded Tiered Skill-Card Rendering & Synthesis.

Pure frozen-LLM single-call reader protocol paired with CDM-SP + OSP routing:
- Renders each skill card with explicit clinical priority tiers (high-confidence
  backbone >=70%, secondary core adjuncts 40-69%, conditional adjuncts 25-39%),
  preserving all narrative rationale fields and attaching concise human-readable
  Skill Growth Ledger telemetry when available.
- Communicates exact OSP-NNLS composition ratios and mode (`dominant_primary` vs
  `complementary_dual`), guiding the frozen LLM to anchor retained high-confidence
  primary backbone herbs into top slots while preserving symptom-driven
  personalization (`NC-F1@15`) and unseen Syndrome/Treatment alignment.
- Zero raw training cases at inference, zero post-hoc numerical herb reranking.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from ..methods.archskill_llm import _normal_list, _pct, _prose_items, _prose_text


def render_card_markdown_v4(
    card: Mapping[str, Any],
    *,
    role_label: str = "",
    weight_pct: float | None = None,
    ledger_record: Mapping[str, Any] | None = None,
) -> str:
    """Render one human-readable, priority-tiered Markdown skill card for v4 synthesis."""
    card_id = str(card.get("card_id") or f"U{int(card.get('uid', 0)):04d}")
    title = _prose_text(card.get("title")) or f"医案归纳卡{card_id}"
    header_suffix = ""
    if role_label and weight_pct is not None:
        header_suffix = f"（{role_label}，组合权重 {weight_pct:.0%}）"
    elif role_label:
        header_suffix = f"（{role_label}）"
    lines = [f"### [{card_id}] {title}{header_suffix}"]

    summary = _prose_text(card.get("routing_summary"))
    if summary:
        lines.append(f"辨识要点：{summary}")
    for heading, key in (
        ("适用表现", "indications"),
        ("鉴别边界", "differential_boundaries"),
        ("反推证候", "abduced_syndrome"),
        ("治法", "abduced_treatment"),
    ):
        items = _prose_items(card.get(key))
        if items:
            lines.append(f"{heading}：" + "；".join(items))
    rationale = _prose_text(card.get("formula_rationale"))
    if rationale:
        lines.append(f"方义配伍：{rationale}")

    # Collect herb stats & role annotations cleanly without dropping any supported core herb
    stats: dict[str, float] = {}
    for key in ("core_backbone_stats", "frequent_adjuncts_stats"):
        for item in card.get(key, []):
            if isinstance(item, Mapping) and item.get("herb"):
                h = str(item["herb"])
                stats[h] = max(stats.get(h, 0.0), float(item.get("p", 0.0)))

    role_map: dict[str, tuple[str, str]] = {}
    for item in card.get("core_herbs_with_roles", []):
        if isinstance(item, Mapping):
            name = _prose_text(item.get("name") or item.get("herb"))
            if name:
                role_map[name] = (_prose_text(item.get("role")), _prose_text(item.get("function")))
                if name not in stats and item.get("observed_p") is not None:
                    stats[name] = float(item["observed_p"])

    ordered = sorted(stats.items(), key=lambda kv: (-kv[1], kv[0]))
    tier1 = [(h, p) for h, p in ordered if p >= 0.70]
    tier2 = [(h, p) for h, p in ordered if 0.40 <= p < 0.70]
    tier3 = [(h, p) for h, p in ordered if p < 0.40]

    def _fmt_core(h: str, p: float) -> str:
        role, func = role_map.get(h, ("", ""))
        if func:
            return f"{role}{h}（{_pct(p)}；{func}）"
        return f"{role}{h}（{_pct(p)}）"

    if tier1:
        lines.append("高置信核心骨干（≥70%，契合主证优先排入前5位）：" + "；".join(_fmt_core(h, p) for h, p in tier1))
    if tier2:
        lines.append("次高频常配佐药（40%–69%，按主副权重与兼证配伍）：" + "、".join(f"{h}{_pct(p)}" for h, p in tier2))
    if tier3:
        lines.append("低频随症候选（<40%，见对应兼证时加用）：" + "、".join(f"{h}{_pct(p)}" for h, p in tier3))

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
    trap_lines = [
        f"{_prose_text(item.get('herb'))}：{_prose_text(item.get('reason'))}"
        for item in traps
        if isinstance(item, Mapping) and _prose_text(item.get("herb")) and _prose_text(item.get("reason"))
    ]
    if trap_lines:
        lines.append("避药及理由：" + "；".join(trap_lines))

    # Optional concise human-readable Skill Growth Ledger highlights (strictly prefix-causal)
    if ledger_record and int(ledger_record.get("usage_count", 0)) >= 5:
        u = int(ledger_record["usage_count"])
        pos = int(ledger_record.get("positive_contribution", 0))
        neg = int(ledger_record.get("negative_contribution", 0))
        eb = float(ledger_record.get("eb_shapley_pp", 0.0))
        parts = [f"历史前序调用{u}次（正向{pos}/负向{neg}，EB贡献{eb:+.1f}pp）"]
        fail_cues = [str(x["cue"]) for x in ledger_record.get("failure_symptom_cues", [])[:4] if x.get("cue")]
        if fail_cues:
            parts.append(f"历史失配警戒特征：{'、'.join(fail_cues)}（见此表现须谨慎核对鉴别边界）")
        lines.append("技能成长档案：" + "；".join(parts))

    return "\n".join(lines)


def build_v4_reader_prompt(
    patient_text: str,
    selected_cards: Sequence[Mapping[str, Any]],
    norm_weights: Sequence[float],
    mode: str,
    *,
    ledger_records: Sequence[Mapping[str, Any] | None] = (),
) -> str:
    """Build single-call grounded synthesis prompt with OSP-NNLS composition guidance."""
    w0 = float(norm_weights[0]) if len(norm_weights) >= 1 else 1.0
    w1 = float(norm_weights[1]) if len(norm_weights) >= 2 else 0.0
    if mode == "dominant_primary":
        mode_desc = (
            f"主卡主导模式（主卡权重 {w0:.0%}，副卡权重 {w1:.0%}）：以主卡为核心底方确定主证与主方骨干，"
            "副卡仅在患者出现其独有兼证时酌情补充 1–3 味对症药。"
        )
    else:
        mode_desc = (
            f"主副互补合方模式（主卡权重 {w0:.0%}，互补副卡权重 {w1:.0%}）：主卡定主证底方，"
            "互补副卡用于补足主卡未覆盖的兼证加减，按主副权重综合取舍骨干与佐药。"
        )

    roles = ("主技能卡", "互补副技能卡")
    wts = (w0, w1)
    rendered = []
    for idx, card in enumerate(selected_cards):
        lr = ledger_records[idx] if idx < len(ledger_records) else None
        rendered.append(
            render_card_markdown_v4(
                card,
                role_label=roles[idx] if idx < len(roles) else f"技能卡{idx+1}",
                weight_pct=wts[idx] if idx < len(wts) else None,
                ledger_record=lr,
            )
        )

    material = {
        "patient_text": str(patient_text),
        "composition_guidance": mode_desc,
        "selected_cards_markdown": "\n\n".join(rendered),
    }
    output_schema = {
        "syndrome": ["证候"],
        "treatment": ["治法"],
        "formula": "方名或方义",
        "herbs": ["规范中药名"],
        "reasoning": "简短理由",
    }
    return (
        "请结合患者完整四诊病历与检索到的技能卡进行辨证论治并开具处方，严格遵守以下三点：\n"
        "1. 辨证定方：先核对主卡及互补副卡的辨识要点、鉴别边界与技能成长警戒，独立概括证候（syndrome）、治法（treatment）和方名/方义（formula）。\n"
        "2. 排序锚定：herbs 输出按临床主次与确信度由高到低严格排序的 15 味规范中药（纯字符串数组，无重复）；"
        "将确认保留的高置信核心骨干药（主卡≥70%及高权重双卡共有高频核心药）优先排入前 5 位，再结合主副权重与患者兼证，从次高频常配佐药和命中的随症加减规则补齐其余药位，并避开避药条目。\n"
        "3. 忠实边界：以两张技能卡的用药体系为主，仅当患者存在两张卡均未覆盖的突出症状时，方可酌情补充不超过 1–2 味卡外对症规范药。\n"
        "只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。\n"
        f"输出字段：{json.dumps(output_schema, ensure_ascii=False, separators=(',', ':'))}\n"
        f"材料：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}"
    )
