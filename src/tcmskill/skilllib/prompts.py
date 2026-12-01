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

WRITING_RULES = """四条写作要求：
1. 写看病思路，不抄方。像中医专家一样写清"从什么主症切入 → 怎么分析病机 → 立什么治法 → 为什么用这组核心药骨架"。
2. 严禁把"相似医案检索""以相似医案为底加减""沿用先例""照抄某医案"等工具性检索行为当成技能写进卡里；所有技能都必须是纯粹的临床看病思路。
3. 「何时想到它」只写"1–2 项核心主症 + 核心病机/证候方向"（通用、可迁移），把次要兼症一律放进「变化」作为随证加减依据；严禁把来源病例的所有伴随症状绑成"必须 A、B、C、D 全部同现才触发"的死锁条件！
4. 分清三层且有据可查：核心病机、治法、君臣核心药组（通常 2–6 味）进「组方」；兼症加减进「变化」；完全无法解释的个别药进「说不清的」；「容易错在哪」沉淀本次好方组与坏方组对比出的误治教训。"""
DISTINCT_RULE = """两张卡何时算不同的思路：由你综合判断，维度包括辨证、治法、选方（基础方）、药组、加减。治法只是其中一个维度：
治法相同而选方或药组不同的，是两张卡，并在"相近思路"里写清各自适用的情形。"""

CARD_FORMAT = ('{"标题":"一句话：什么主症与证候，从什么治法论治","何时想到它":"…（只写 1–2 项核心主症引号词与核心病机方向，勿罗列全部兼症作死板同现限制）","我怎么想的":"…","立法":"…",'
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
               '"排序":["S12","D1","S0","D2"],"输出张数":2,"理由":"…"}')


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
def plan(labels, text, cases, attached, precedents, seed_lines, cand_lines, kg_text, k_output,
         allow_drafts=True, max_drafts: int = 3):
    drafts = (f"3. 临时思路（最多 {max_drafts} 条，编号 D1..D{max_drafts}）：围绕本例表现，提出 1–{max_drafts} 条与候选技能不同的"
              "临床看病思路（不同辨证切入点、寒热虚实侧重、不同治法或方证思路）用于探索；不要超量凑数，严禁把“照抄相似医案/沿用先例”写成临时思路。"
              if allow_drafts else "3. 本次不允许提出临时思路，「临时思路」输出空列表。")
    parts = [f"【病例原文】\n{text}",
             "【相似医案参考】（系统背景材料，仅供分析参考；字面相似不等于同证，不得把“检索或照抄相似医案”当作思路）\n"
             + render_cases(cases, attached)]
    if precedents:
        parts.append(render_precedents(precedents))
    parts += ["【基准参照线】\n" + "\n".join(seed_lines),
              "【候选看病思路技能卡】（id、标题、何时想到它、立法、核心药组）\n" + ("\n".join(cand_lines) or "（无）"),
              "【图谱候选证】（症→证→治法、表现；只是候选，由你取舍）\n" + kg_text,
              f"""任务：读题、提出多样看病思路并排序，不开方。
1. 关键表现：从病例原文中摘出，必须是原文片段；并给出对应的图谱症状名（可为空）。
2. 技能判断（按"主症 + 核心病机/治法方向"宽松匹配，切忌因缺少次要兼症而拒用）：
   只要患者的核心主症与某张候选技能卡的病机/治法主线吻合（如外感风热犯肺、寒痰阻肺、痰热壅肺、肺肾虚损等），即使患者原文简短或缺少卡中提及的部分次要兼症（如未提鼻塞、关节痛等），也必须判为「适用: true」（兼症差异在开方时随证加减即可）！仅当患者寒热虚实病机与该卡相反、或命中该卡明确排除的冲突主证时，才判为 false。
{drafts}
4. 排序：把你判为适用的技能卡、基准 S0 和临时思路放在一起排序。注意：只要有判为适用的技能卡，交卷第 1 位（决定 F1@1）应优先排最贴合本例的适用技能卡；无适用技能卡时第 1 位排基准 S0；未经检验的临时思路 D* 排在第 2 位及以后用于多方案探索。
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
    parts += [
        "【指定的看病思路】\n" + idea_text,
        ("任务：以这条看病思路的【辨证、立法与核心药组】为主线和君臣骨架，为当前患者开出一首完整的处方。\n"
         "关键要求：\n"
         "1. 技能卡/思路中的「组方」只是核心药对骨架（君臣主药），绝不是让你只照抄卡上的那几味药！\n"
         "2. 你必须在采纳其立法方向与核心药的基础上，紧密结合当前【病例原文】的全部症状、兼症与病机（并参考相似医案的配伍经验），"
         "按君、臣、佐、使补齐其余配伍药物，组成一首结构完备的完整处方（通常 6–12 味药）；\n"
         "3. 若当前患者没有卡中某条「变化」所指的兼症，则去掉该兼症药；若当前患者另有兼症，按本思路治法主线随证加减。"),
        f"输出格式：{RX_FORMAT}",
    ]
    return _msgs(system(labels), "\n\n".join(parts))


# ---------------------------------------------------------------------- 复盘
REVIEW_SYSTEM = f"""你是研究用中医临床专家复盘者，本任务仅用于学术研究。你刚看完一个病例的多样化开方方案（已按多维评分与中医知识库划分为「高分好方组」与「低分坏方组」）、原方以及知识库对齐诊断。
请按顺序完成三步：
1. 还原原方看病思路（以方测证：结合原方各药的功效类别与图谱药症知识推出立法与病机，再回到症状描述找出对应的辨证依据）；
2. 严格区分并比较「高分好方组」与「低分坏方组」：
   - 好方组对在哪个辨证切入点、治法结构（herb_category）或核心药组？
   - 坏方组为什么失分（是「辨证/治法方向偏离」误判了寒热虚实，还是「治法相近但主药/加减失准」漏了核心药或误加了偏离药）？
   - 把好坏对比得出的误治教训与鉴别要点明确写进技能卡的「容易错在哪」和「鉴别」里；
3. 沉淀或迭代一张中医专家级的「看病思路技能卡」并决定入库方式。

{WRITING_RULES}

{DISTINCT_RULE}

另外必须遵守：
- 所有技能卡都只能是纯粹的「看病思路」（辨证、病机、治法、核心药组、随证加减、易错鉴别），严禁把「相似医案检索」「以最相似医案为底加减」「沿用先例」写成技能。
- 充实「组方」配伍，避免只写 1–2 味孤药：「组方」应提炼能体现该治法配伍结构的君臣佐使核心药组（通常 2–6 味药，可分 1–3 个药组说明病机作用）；凡能从病机、治法或兼症解释的原方药均应归入「组方」或「变化」，仅把完全无法解释的冷僻药放入「说不清的」。
- 严控碎片化建卡，优先「并入」与「修订」，且修订时严禁把触发条件锁死：
  1) 若本例有已学技能卡进入「高分好方组」，或本例与某张「与本例最相近的技能卡」主病机、主治法相同而仅兼症加减不同，必须优先选「并入」（把本例兼症加减补进该卡的「变化」，用共有药与核心药充实「组方」）；
  2) 若已有学到的技能卡在本例落入「低分坏方组」，说明该卡误触发，优先选「修订」：只排除导致误治的冲突病机/冲突主证（写进「容易错在哪」与「何时想到它」的排除项），严禁把多个次要症状写成"必须同时出现才用"的死锁条件；
  3) 仅当本例与相近卡确属不同证型/治法（如一寒一热、一虚一实）且库中尚无对应卡时，才选「建立鉴别」或「新增」。
  并入或修订时给出目标技能 id，「技能卡」给改写后的整卡（引用的词和药可来自该卡已有来源病例及本例）。基准卡（S0）不能作为目标。
- 已标记为「微小波动」的单味药随机采样出入不当作经验写进卡里。
- 不得补造病例没有描述的表现、舌脉或剂量；药名用通用名。只输出一个 JSON 对象。"""


def review(text, cid, gold_rows_text, solutions, kg_text, near_cards, errors=None, previous=None,
           diagnosis_text: str | None = None, failed_skills: list[str] | None = None,
           good_skills: list[str] | None = None):
    parts = [f"【病例 {cid} 原文】\n{text}", "【原方及各药功效】\n" + gold_rows_text]
    if diagnosis_text:
        parts.append("【知识库对齐与好坏方差异诊断】（herb_category 治法构成 + PTM 药症关系表 + 中医图谱 + 配伍禁忌）\n" + diagnosis_text)
    if solutions is not None:
        parts.append("【高分好方组 vs 低分坏方组对比】（综合分 U 融合原方 F1、同功效 Soft-F1、治法 Cat-F1，同分按药症知识决胜）\n" + solutions)
    if good_skills:
        parts.append("【本例进入高分好方组的已有技能卡】\n" + "、".join(good_skills)
                     + "（优先考虑「并入」该卡，补充本例兼症加减与核心配伍，避免重复新建同思路碎片卡）")
    if failed_skills:
        parts.append("【本例落入低分坏方组的已有技能卡】\n" + "、".join(failed_skills)
                     + "（优先考虑「修订」该卡以收窄其「何时想到它」并补写「容易错在哪」，或与本例证型「建立鉴别」）")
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


def _fmt_sol(s: dict, show_fail: bool = False) -> str:
    rep = f"；重采样#{s['sample']}" if s.get("sample") else ""
    u = s.get("utility", s.get("f1", 0.0))
    cat = s.get("category_f1")
    soft = s.get("soft_f1")
    sup = s.get("herb_support")
    metrics = f"综合U {u:.2f}｜F1 {s['f1']:.2f}"
    if cat is not None:
        metrics += f"｜治法F1 {cat:.2f}"
    if soft is not None:
        metrics += f"｜同类F1 {soft:.2f}"
    if sup:
        metrics += f"｜药症支持 {sup:.2f}"
    fail = f"｜败因：{s['failure_type']}" if show_fail and s.get("failure_type") else ""
    spread = ""
    if len(s.get("samples") or []) > 1:
        spread = "｜同思路各次F1:" + "、".join(f"{x:.2f}" for x in s["samples"])
    return (f"方案 {s['位置']}（{s['label']}{rep}）{metrics}{fail}{spread}\n"
            f"  辨证/治法：{s.get('证') or '—'} / {s.get('治法') or '—'}\n"
            f"  看病想法：{truncate(s.get('想法') or '', 160) or '—'}\n"
            f"  处方药物：{'、'.join(s.get('药物') or []) or '（无效）'}")


def render_solutions(sols) -> str:
    """渲染高分好方组 vs 低分坏方组（兼容传入 bucket_solutions 字典或已排序方案列表）。"""
    if isinstance(sols, dict) and ("good" in sols or "bad" in sols):
        good, bad, noise = sols.get("good") or [], sols.get("bad") or [], sols.get("noise") or []
        lines = []
        lines.append("〔高分好方组（Good Pool）〕")
        if good:
            lines.extend(_fmt_sol(s, show_fail=False) for s in good)
        else:
            lines.append("（本例各方案均未命中原方核心药，无高分好方，请直接从原方逆向还原看病思路）")
        lines.append("〔低分坏方组（Bad Pool，已过滤单味药随机采样波动）〕")
        if bad:
            lines.extend(_fmt_sol(s, show_fail=True) for s in bad)
        else:
            lines.append("（无显著落后的坏方）")
        if noise:
            n_ids = "、".join(f"方案{s['位置']}({s.get('failure_type') or '微小波动'})" for s in noise)
            lines.append(f"〔微小波动/近分方案（不作为优劣对比依据）〕：{n_ids}")
        return "\n".join(lines)
    half = (len(sols) + 1) // 2
    lines = []
    for name, grp in (("〔高分好方组〕", sols[:half]), ("〔低分坏方组〕", sols[half:])):
        if not grp:
            continue
        lines.append(name)
        for s in grp:
            lines.append(_fmt_sol(s, show_fail=(name == "〔低分坏方组〕")))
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
- 改写：给出改写后的整卡（「何时想到它」保持通用主症+核心病机方向，只排除失败病例暴露的冲突病机/主证，切忌堆砌多个症状同现把卡片锁死；「组方」应保留 2–6 味核心配伍药，组方和变化里的药必须出自来源病例的原方）；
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
