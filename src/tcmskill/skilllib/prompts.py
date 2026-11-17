"""全部提示词（指南第 16 节）。所有调用只输出 JSON，字段名用中文。"""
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

PATH_FORMAT = '{"想法":"几句话","证":"…","治法":"…","药物":["按君臣佐使排序的药名"]}'
DEPLOY_FORMAT = ('{"把握":"高|中|低","方案":[{"对应情形":"…","跟随技能":["技能 id"],"想法":"…","证":"…","治法":"…",'
                 '"药物":["…"]}]}')

WRITING_RULES = """三条写作要求：
1. 写思路，不抄方。回答"为什么是这个治法、这组药"。
2. 分清三层。可迁移的（病机、治法、核心药组）进正文；本例特有的进"变化"；解释不了的进"说不清的"。
3. 有据可查。"何时想到它"必须引用病例原文；治法要能从原方各药的功效对上。"""

CARD_FORMAT = ('{"标题":"一句话：什么表现，从什么角度论治","何时想到它":"…（用引号引用病例原文里的词）","我怎么想的":"…","立法":"…",'
               '"组方":[{"药":["…"],"作用":"…"}],"变化":[{"情形":"…","加减":"…","来源":"病例编号"}],'
               '"容易错在哪":"…","说不清的":["药名"],"关键表现":["…"],"证":"…","治法":"…","模糊":false}')

REVIEW_FORMAT = ('{"原方思路":{"证":"…","治法":"…","描述依据":["原文片段"],"说明":"…"},'
                 '"得失":[{"路":3,"评价":"…"}],'
                 '"入库":{"操作":"新增|并入|修订|建立鉴别","目标技能":"S12 或 null","理由":"…"},'
                 f'"技能卡":{CARD_FORMAT},'
                 '"鉴别":[{"技能":"S7","关系":"鉴别|并列","区分办法":"…"}]}')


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


def _msgs(sys_text, user):
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------- 读题分路
def plan(labels, text, cases, attached, summaries, kg_text, n_hyp):
    user = "\n\n".join([
        f"【病例原文】\n{text}",
        "【相似医案】（按描述字面相似度检索，字面相似不等于同证）\n" + render_cases(cases, attached),
        "【检索到的技能】（标题与摘要）\n" + ("\n".join(summaries) or "（无）"),
        "【图谱候选证】（症→证→治法、表现；只是候选，由你取舍）\n" + kg_text,
        f"""任务：读题分路，不开方。
1. 关键表现：从病例原文中摘出，必须是原文片段。
2. 图谱症状：与关键表现对应的图谱症状名（可为空）。
3. 证与治法假设：给出至少 {n_hyp} 个互不相同的证与治法假设，每个附一句依据；假设之间治法必须不同，
   且尽量与上面检索到的技能的治法不同。
4. 判断描述是否足以定下治法。
输出格式：{{"关键表现":["原文片段"],"图谱症状":["…"],"假设":[{{"证":"…","治法":"…","依据":"…"}}],"足以定治法":true}}"""])
    return _msgs(system(labels), user)


# ---------------------------------------------------------------------- 各路
def self_path(labels, text, cases):
    """自主路：沿用底座 cases 组的提示词（只凭自身知识与相似医案）。"""
    rows = [{"text": r["text"], "herbs": r["herbs"], "sim": r["sim"]} for r in cases]
    return _msgs(FOUNDATION_RX_SYSTEM + P.vocab_block(labels), foundation_user(text, None, rows))


def case_path(labels, text, case):
    user = "\n\n".join([
        f"【病例原文】\n{text}",
        "【最相似的医案】\n" + P.render_candidate(1, case["text"], case["herbs"], case.get("sim")),
        "任务：以这个医案的原方为底，对照两例描述的差异加减。在「想法」里说明哪些药保留、哪些加减及原因。",
        f"输出格式：{PATH_FORMAT}"])
    return _msgs(system(labels), user)


def skill_path(labels, text, cases, card_text):
    user = "\n\n".join([
        f"【病例原文】\n{text}",
        "【相似医案】\n" + render_cases(cases),
        "【指定的技能卡】\n" + card_text,
        "任务：按这张技能卡的思路开方。即使你认为它不适用，也仍按它开，并在「想法」里说明疑点。",
        f"输出格式：{PATH_FORMAT}"])
    return _msgs(system(labels), user)


def hyp_path(labels, text, cases, hyp: dict):
    if hyp.get("另一种"):
        task = ("任务：已有各路的治法是：" + "；".join(hyp["已有治法"]) +
                "。请换一种与它们都不同、但对本例同样合理的思路，先定证与治法，再开方。")
    else:
        task = f"任务：按这个证与治法假设开方。\n证：{hyp.get('证', '')}\n治法：{hyp.get('治法', '')}\n依据：{hyp.get('依据', '')}"
    user = "\n\n".join([f"【病例原文】\n{text}", "【相似医案】\n" + render_cases(cases), task, f"输出格式：{PATH_FORMAT}"])
    return _msgs(system(labels), user)


def deploy(labels, text, cases, attached, cards_text, k_output, cards_title="【技能卡】（检索到的前几条及其相近思路）"):
    user = "\n\n".join([
        f"【病例原文】\n{text}",
        "【相似医案】（按描述字面相似度检索）\n" + render_cases(cases, attached),
        cards_title + "\n" + (cards_text or "（无）"),
        f"""任务：自己决定跟随哪条技能，或都不跟随。
- 一条技能明显适用：跟随它，出一张方。
- 几条「并列」或互为鉴别的技能都适用而描述区分不了：每条出一张，最多 {k_output} 张，并在「对应情形」里说明各自对应的情形。
- 没有适用的技能：自主开方。
第一张是主方。在「跟随技能」里注明所跟随技能的 id，不跟随则为空列表。
输出格式：{DEPLOY_FORMAT}"""])
    return _msgs(system(labels), user)


# ---------------------------------------------------------------------- 复盘
REVIEW_SYSTEM = """你是研究用中医开方复盘者，本任务仅用于学术研究。你刚看完一个病例的多种开方尝试和原方。
请按顺序完成三步：先还原原方思路（以方测证：从原方各药的功效推出治法，再回到描述，找出哪些表现指向它）；
再对比各路得失（较好的几路对在哪，较差的错在哪）；最后写一张技能卡并决定入库方式。

""" + WRITING_RULES + """

另外必须遵守：
- 禁止把整张原方当作技能内容；「组方」按药组写，每组说明作用。「组方」里的药必须出自原方；原方里无法从描述解释的药，放进「说不清的」，不编理由。
- 只比较治法层面的差别。几个方案只差一两味药时，写"各路相近"，技能卡主要依据原方思路的还原来写。
- 描述不足以区分几种治法时，「模糊」置为 true，并在「鉴别」里用"并列"。
- 入库操作四选一：新增（库里没有这条思路）、并入（已有同一思路，把本例的不同之处补进「变化」）、
  修订（已有技能在本例上用错了，收窄「何时想到它」或改写推理）、建立鉴别（表现相近而治法不同，新增一张卡并写明区分办法）。
  并入或修订时给出目标技能 id，「技能卡」给改写后的整卡（保留原卡仍然成立的内容）。
- 不得补造病例没有描述的表现、舌脉或剂量；药名用通用名。只输出一个 JSON 对象。"""


def review(text, cid, gold_rows, solutions, kg_text, near_cards, errors=None, previous=None):
    parts = [f"【病例 {cid} 原文】\n{text}", "【原方及各药功效】\n" + gold_rows]
    if solutions is not None:
        parts.append("【各路尝试】（按得分从高到低；得分是药物 F1）\n" + solutions)
    parts.append("【图谱候选证】\n" + kg_text)
    parts.append("【库中与本例最相近的技能卡】\n" + (near_cards or "（库中暂无技能）"))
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
    """sols: [{"路","来源","想法","证","治法","药物","f1"}]，已按得分排序；分较好、较差两组。"""
    half = (len(sols) + 1) // 2
    lines = []
    for name, grp in (("较好的几路", sols[:half]), ("较差的几路", sols[half:])):
        if not grp:
            continue
        lines.append(f"〔{name}〕")
        for s in grp:
            lines.append(f"路 {s['路']}（{s['来源']}）F1 {s['f1']:.2f}｜证：{s['证'] or '—'}｜治法：{s['治法'] or '—'}\n"
                         f"  想法：{truncate(s['想法'], 160) or '—'}\n  药物：{'、'.join(s['药物']) or '（无效）'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- 定期复习
ORGANIZE_SYSTEM = """你是研究用中医开方技能库的整理者，本任务仅用于学术研究。
""" + WRITING_RULES + """
不得补造病例没有描述的表现、舌脉或剂量；药名用通用名。写明理由。只输出一个 JSON 对象。"""


def organize_fix(card_text, record_text, failures, errors=None, previous=None):
    user = "\n\n".join([
        "【技能卡全文】\n" + card_text, "【战绩】\n" + record_text,
        "【它表现不好的病例】（描述、原方、它当时开的方）\n" + failures,
        f"""任务：这张技能卡用过多次，平均不如自主路。重读它和失败的病例，三选一：
- 改写：给出改写后的整卡（可收窄「何时想到它」、改写推理或组方；组方里的药必须出自来源病例的原方）；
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
        "【思路相近的一组技能卡】\n" + cards_text,
        f"""任务：归纳出一张总纲卡。总纲写这组卡共同的病机与治法主线；「我怎么想的」里说明各分支如何区分；
「组方」只写各分支共有的核心药组（药必须出自各卡来源病例的原方）。原卡作为分支保留。
输出格式：{{"技能卡":{CARD_FORMAT},"分支":[{{"技能":"S3","区分办法":"…"}}],"理由":"…"}}"""])
    msgs = _msgs(ORGANIZE_SYSTEM, user)
    if errors:
        msgs += [{"role": "assistant", "content": json.dumps(previous, ensure_ascii=False)},
                 {"role": "user", "content": "总纲卡没有通过程序校验：\n- " + "\n- ".join(errors) + "\n请修正后重新输出完整 JSON。"}]
    return msgs
