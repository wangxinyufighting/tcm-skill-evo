"""全部提示词（v9 第 3 版第 17 节）。所有调用只输出 JSON，字段名用中文。"""
from __future__ import annotations

import json
import re

from .. import prompts as P
from ..foundation.policy import FOUNDATION_RX_SYSTEM
from ..foundation.policy import build_user as foundation_user
from ..utils import truncate

COMMON = """你是研究用中医开方智能体，本任务仅用于学术研究。
规则：不得补造病例没有描述的表现、舌脉或剂量；药名用通用名，只用【药名词表】中的名称，不写剂量、炮制或括号说明。
只输出一个 JSON 对象，不要输出其他文字。"""

RX_FORMAT = '{"想法":"几句话","证":"…","治法":"…","药物":["按君臣佐使排序的药名"]}'

WRITING_RULES = """三条写作要求：
1. 写思路，不抄方。回答"为什么是这个治法、这组药"。
2. 分清三层。可迁移的（病机、治法、核心药组）进正文；本例特有的进"变化"；解释不了的进"说不清的"。
3. 有据可查。"何时想到它"必须引用病例原文；治法要能从原方各药的功效对上。"""

DISTINCT_RULE = """两张卡何时算不同的思路：由你综合判断，维度包括辨证、治法、选方（基础方）、药组、加减。治法只是其中一个维度：
治法相同而选方或药组不同的，是两张卡，并在"相近思路"里写清各自适用的情形。"""

CARD_FORMAT = ('{"标题":"一句话：什么表现，从什么角度论治","何时想到它":"…（用引号引用病例原文里的词）","我怎么想的":"…","立法":"…",'
               '"组方":[{"药":["…"],"作用":"…"}],"变化":[{"情形":"…","加减":"…","药":["…"],"来源":"病例编号"}],'
               '"容易错在哪":"…","说不清的":["药名"],"关键表现":["…"],"证":"…","治法":"…","模糊":false}')

REVIEW_FORMAT = ('{"原方思路":{"证":"…","治法":"…","描述依据":["原文片段"],"说明":"…"},'
                 '"得失":[{"方案":3,"评价":"…"}],'
                 '"入库":{"操作":"新增|并入|修订|建立鉴别","目标技能":"S12 或 null","理由":"…"},'
                 f'"技能卡":{CARD_FORMAT},'
                 '"鉴别":[{"技能":"S7","关系":"鉴别|并列","区分办法":"…"}]}')

PLAN_FORMAT = ('{"关键表现":["原文片段"],"图谱症状":["…"],'
               '"技能判断":[{"技能":"S12","适用":true,"理由":"…"}],'
               '"临时思路":[{"编号":"D1","辨证":"…","治法":"…","选方用药":"…","与已有思路的不同":"…"}],'
               '"排序":["S12","S0","D1","S1"],"输出张数":2,"理由":"…"}')


def system(labels) -> str:
    return COMMON + P.vocab_block(labels)


def render_cases(rows, attached: dict | None = None) -> str:
    out = []
    for i, r in enumerate(rows, 1):
        extra = ""
        if attached and attached.get(r["cid"]):
            extra = "所挂技能：" + "、".join(attached[r["cid"]])
        out.append(P.render_candidate(i, r["text"], r["herbs"], r.get("sim"), extra))
    return "\n".join(out) or "（无）"


def render_precedents(prec) -> str:
    """同文先例：描述与本例完全相同的更早病例及其原方。"""
    if not prec:
        return ""
    rows = [f"- {p['cid']}：{'、'.join(p['herbs'])}" for p in prec]
    return "【同文先例】（描述与本例完全相同的更早病例的原方）\n" + "\n".join(rows)


def render_draft(d: dict) -> str:
    return (f"### {d['编号']}（临时思路）\n辨证：{d.get('辨证') or '—'}\n治法：{d.get('治法') or '—'}\n"
            f"选方用药：{d.get('选方用药') or '—'}\n与已有思路的不同：{d.get('与已有思路的不同') or '—'}")


def _msgs(sys_text, user):
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------- 读题排序
def plan(labels, text, cases, attached, precedents, seed_lines, cand_lines, kg_text, k_output, allow_drafts=True):
    drafts = ("3. 临时思路：只写你认为确实合理、而候选技能没有覆盖的其他开方思路；不同之处可以在辨证、治法、选方、药组任何一层，"
              "不要求治法不同。可以为空，不要为凑数而编。编号用 D1、D2……"
              if allow_drafts else "3. 本次不允许提出临时思路，「临时思路」输出空列表。")
    parts = [f"【病例原文】\n{text}",
             "【相似医案】（按描述字面相似度检索，字面相似不等于同证）\n" + render_cases(cases, attached)]
    if precedents:
        parts.append(render_precedents(precedents))
    parts += ["【可用的种子卡】\n" + "\n".join(seed_lines),
              "【候选技能卡】（id、标题、何时想到它、立法、核心药组）\n" + ("\n".join(cand_lines) or "（无）"),
              "【图谱候选证】（症→证→治法、表现；只是候选，由你取舍）\n" + kg_text,
              f"""任务：读题并排序，不开方。
1. 关键表现：从病例原文中摘出，必须是原文片段；并给出对应的图谱症状名（可为空）。
2. 技能判断：对每张候选技能卡给出适用或不适用，附一句理由。
{drafts}
4. 排序：把可用的种子卡、你判为适用的技能卡和临时思路放在一起，按"最可能对"从前到后排；排序只能包含这三类，用 id 表示。
5. 输出张数（1–{k_output}）：如果现在就要交卷，交排在前面的几张。描述足以定下思路时为 1。
{DISTINCT_RULE}
输出格式：{PLAN_FORMAT}"""]
    return _msgs(system(labels), "\n\n".join(parts))


# ---------------------------------------------------------------------- 按思路开方
def path_base(labels, text, cases):
    """S0 通用开方：沿用底座 cases 组的提示词（只凭自身知识与相似医案）。"""
    rows = [{"text": r["text"], "herbs": r["herbs"], "sim": r["sim"]} for r in cases]
    return _msgs(FOUNDATION_RX_SYSTEM + P.vocab_block(labels), foundation_user(text, None, rows))


def path(labels, text, cases, precedents, idea_text):
    parts = [f"【病例原文】\n{text}", "【相似医案】\n" + render_cases(cases)]
    if precedents:
        parts.append(render_precedents(precedents))
    parts += ["【指定的思路】\n" + idea_text,
              "任务：按这条思路开方。即使你认为它不适用，也仍按它开，并在「想法」里说明疑点。",
              f"输出格式：{RX_FORMAT}"]
    return _msgs(system(labels), "\n\n".join(parts))


# ---------------------------------------------------------------------- 复盘
REVIEW_SYSTEM = f"""你是研究用中医开方复盘者，本任务仅用于学术研究。你刚看完一个病例按若干条思路开出的方案和原方。
请按顺序完成三步：先还原原方思路（以方测证：从原方各药的功效推出治法，再回到描述，找出哪些表现指向它）；
再对比各方案得失（较好的对在哪，较差的错在哪；辨证、治法、选方、药组各层都比）；最后写一张技能卡并决定入库方式。

{WRITING_RULES}

{DISTINCT_RULE}

另外必须遵守：
- 禁止把整张原方当作技能内容；「组方」按药组写，每组说明作用。「组方」和「变化」里的药必须出自原方；原方里无法从描述解释的药，放进「说不清的」，不编理由。
- 同一条思路几次采样之间的出入属于波动；只是一两味药的出入不单独当作经验写进卡里。
- 得分最好的方案来自临时思路时，新卡以它和原方思路的还原为基础来写。
- 描述不足以区分几条思路时，「模糊」置为 true，并在「鉴别」里用"并列"。
- 入库操作四选一：新增（库里没有这条思路）、并入（已有同一思路，把本例的不同之处补进「变化」）、
  修订（已有技能在本例上用错了，收窄「何时想到它」或改写推理）、建立鉴别（表现相近而思路不同，新增一张卡并写明区分办法）。
  并入或修订时给出目标技能 id，「技能卡」给改写后的整卡（保留原卡仍然成立的内容）。种子卡（S0、S1、S2）不能作为目标。
- 不得补造病例没有描述的表现、舌脉或剂量；药名用通用名。只输出一个 JSON 对象。"""


def review(text, cid, gold_rows_text, solutions, kg_text, near_cards, errors=None, previous=None):
    parts = [f"【病例 {cid} 原文】\n{text}", "【原方及各药功效】\n" + gold_rows_text]
    if solutions is not None:
        parts.append("【各方案】（按得分从高到低；得分是药物 F1；方案编号即位置编号）\n" + solutions)
    parts.append("【图谱候选证】\n" + kg_text)
    parts.append("【与本例最相近的技能卡】\n" + (near_cards or "（库中暂无学到的技能）"))
    parts.append(f"输出格式：{REVIEW_FORMAT}")
    msgs = _msgs(REVIEW_SYSTEM, "\n\n".join(parts))
    if errors:
        msgs += [{"role": "assistant", "content": json.dumps(previous, ensure_ascii=False)},
                 {"role": "user", "content": "上面的输出没有通过程序校验：\n- " + "\n- ".join(errors) +
                  "\n请修正后重新输出完整 JSON。"}]
    return msgs


EFFICACY_RE = re.compile(r"具有(.{2,60}?)(?:的|之)?(?:功效|作用|功能)")


def efficacy(desc: str) -> str:
    """功效简述：优先取「具有……的功效」一段，否则取描述前 60 字。"""
    m = EFFICACY_RE.search(desc or "")
    return f"功效：{m.group(1)}" if m else truncate(desc or "", 60)


def gold_rows(herbs, res, kg=None, use_herb_info=True) -> str:
    rows = []
    for h in herbs:
        if not use_herb_info:
            rows.append(f"- {h}")
            continue
        cats = "、".join(sorted(res.herb_info.categories(h))) or "未分类"
        desc = efficacy(res.herb_info.describe(h, 400))
        extra = ""
        if kg is not None:
            d = kg.herb_desc(h)
            if d:
                extra = "；图谱：" + "；".join(f"{k} {'、'.join(v)}" for k, v in d.items())
        rows.append(f"- {h}（{cats}）{desc}{extra}")
    return "\n".join(rows)


def render_solutions(sols) -> str:
    """sols：已按得分排序的方案，每个带 位置、思路、标签、想法、证、治法、药物、f1、samples（同一思路各次得分）。"""
    half = (len(sols) + 1) // 2
    lines = []
    for name, grp in (("较好的方案", sols[:half]), ("较差的方案", sols[half:])):
        if not grp:
            continue
        lines.append(f"〔{name}〕")
        for s in grp:
            rep = f"；重复采样第 {s['sample']} 次" if s["sample"] else ""
            spread = ""
            if len(s.get("samples") or []) > 1:
                spread = "；这条思路各次得分 " + "、".join(f"{x:.2f}" for x in s["samples"])
            lines.append(f"方案 {s['位置']}（{s['label']}{rep}）F1 {s['f1']:.2f}{spread}｜证：{s['证'] or '—'}｜治法：{s['治法'] or '—'}\n"
                         f"  想法：{truncate(s['想法'], 160) or '—'}\n  药物：{'、'.join(s['药物']) or '（无效）'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- 定期复习
ORGANIZE_SYSTEM = f"""你是研究用中医开方技能库的整理者，本任务仅用于学术研究。
{WRITING_RULES}
{DISTINCT_RULE}
不得补造病例没有描述的表现、舌脉或剂量；药名用通用名。写明理由。只输出一个 JSON 对象。"""


def organize_fix(card_text, record_text, failures, errors=None, previous=None):
    user = "\n\n".join([
        "【技能卡全文】\n" + card_text, "【战绩】\n" + record_text,
        "【它表现不好的病例】（描述、原方、它当时开的方）\n" + failures,
        f"""任务：这张技能卡用过多次，平均不如 S0（通用开方）。重读它和失败的病例，三选一：
- 改写：给出改写后的整卡（可收窄「何时想到它」、改写推理或组方；组方和变化里的药必须出自来源病例的原方）；
- 存疑：标为存疑（检索时降权，不删除）；
- 保持：不改。
输出格式：{{"决定":"改写|存疑|保持","理由":"…","技能卡":{CARD_FORMAT}}}（不改写时「技能卡」为 null）"""])
    msgs = _msgs(ORGANIZE_SYSTEM, user)
    if errors:
        msgs += [{"role": "assistant", "content": json.dumps(previous, ensure_ascii=False)},
                 {"role": "user", "content": "改写的卡没有通过程序校验：\n- " + "\n- ".join(errors) + "\n请修正后重新输出完整 JSON。"}]
    return msgs


def organize_merge(cards_text, errors=None, previous=None):
    user = "\n\n".join([
        "【文本相近的一组技能卡】（只是文本相近，不一定是同一思路）\n" + cards_text,
        f"""任务：判断是否归纳出一张总纲卡，二选一：
- 归纳：总纲写这组卡共同的病机与治法主线；「我怎么想的」里说明各分支如何区分；「组方」只写各分支共有的核心药组
  （药必须出自各卡来源病例的原方）。原卡作为分支保留。
- 不归纳：这组卡不是同一主线下的分支，写明理由。
输出格式：{{"决定":"归纳|不归纳","理由":"…","技能卡":{CARD_FORMAT},"分支":[{{"技能":"S3","区分办法":"…"}}]}}（不归纳时「技能卡」为 null）"""])
    msgs = _msgs(ORGANIZE_SYSTEM, user)
    if errors:
        msgs += [{"role": "assistant", "content": json.dumps(previous, ensure_ascii=False)},
                 {"role": "user", "content": "总纲卡没有通过程序校验：\n- " + "\n- ".join(errors) + "\n请修正后重新输出完整 JSON。"}]
    return msgs
