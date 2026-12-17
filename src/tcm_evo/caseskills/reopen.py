"""Let the agent write evidence combinations and challenge the fixed 48-label shortlist."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io import atomic_text, digest, directory_lock, read_json
from . import compositions, slot_edits
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .recipes import number
from .transfer import plan, verify_split

WIDTH, ADD = 48, 16
MODES = ("shown", "hidden")
FIELDS = ("main_near", "main_long", "near", "long", "fourth", "background", "discount", "direct")
BOUNDS = ((0., 1.5),)*4 + ((0., 1.), (-.5, 2.), (0., 1.), (-1.5, 1.))
PROMPT = """你是从已揭晓的方书训练病例中自主编写标签复原技能的冻结智能体。只研究数据，不提供诊疗建议。任务是逐行命中，优先前五，兼顾前二十。你原有的技能已能排好48个候选，本轮可让另外16个原先漏掉的候选参与竞争。你要从前面每次实际换入和挤出的得失归纳可迁移的排序程序。禁止记住特定药名和病例。
每个程序由八个系数w及一个开放成本cost构成。起点分是现有主任务排序分加1.5倍辅助证据（连续片段、近距字对和半篇读法均值D加0.2倍辅助背景）。补充历史是在症状词表之外的另一批训练病例。池外16项起始主分只有初读证据，没有原48项的高阶主证据。每次提交完整新版本，以下八项改动相对于起点。
w[0:4]依次为主历史近距、主历史远距、补充历史近距、补充历史远距字对的增量系数，每项0到1.5。近为间隔1到3，远为4到13。每种读法统计表述与历史多处共同匹配时的标签频率增量，减去背景并平滑。池外两项主历史增量为零。w[4]为四次方的占比，0到1，剩余按三次方，越大越重视高度相似的表述。w[5]乘以两批历史的平均标签频率加回去，可为-0.5到2。w[6]为两边重复支持的扣除强度，0到1，扣掉此系数乘以主分正部与2倍D正部的几何平均。w[7]额外增减D，-1.5到1。cost为null时禁止池外进入，否则只从池外分减去cost，范围-0.15到0.5。分越高越优先。
静态试验给出从起点改动后的[累计前五净增,累计前二十净增,每窗前五净增]。每种程序的池外净增是它和自己禁止池外的差，另有各成分相对现任上下试改的本窗净增。收益不可直接相加。若有样例，标签后附是否正确、是否池外。不要把新旧规则在不同窗口的累计数直接比较。每轮给四个不同的程序，保留稳定选择，挑战偏见，尝试互补组合，明确如何处理池外。每个why写一句可检验的假设。下一对新窗前五各自不亏、合计严格提高且16倍前五净增加前二十净增为正，综合收益最高才可替代现任。只返回 JSON {"skills":[{"w":[八个数字],"cost":数字或null,"why":"经验"}]}。"""


def card(w, cost, why="probe"):
    return {"w": list(w), "cost": cost, "why": why}


BASE = card([0., 0., 0., 0., .5, 0., 0., 0.], None)
# An explicit training-exploration reference. It is never supplied as a proposal to the agent.
PILOT = card([.2, .5, .2, .5, .6, .5, .25, 0.], 0.)
PROBES = {
    "base": BASE, "open": dict(BASE, cost=0.), "costly": dict(BASE, cost=.12),
    "both": card([.3, .3, .3, .3, .5, 0., 0., 0.], 0.),
    "far": card([0., .5, 0., .5, .5, 0., 0., 0.], 0.),
    "close": card([.4, 0., .4, 0., .5, 0., 0., 0.], 0.),
    "main_only": card([.3, .5, 0., 0., .5, 0., 0., 0.], 0.),
    "aux_only": card([0., 0., .3, .5, .5, 0., 0., 0.], 0.),
}
for i, key in enumerate(FIELDS[:4]):
    for power in (0, 1):
        vector = list(BASE["w"])
        vector[i], vector[4] = .5, float(power)
        PROBES[f"{key}_{3+power}"] = card(vector, 0.)
for label, slot, x in (("prior", 5, .75), ("overlap", 6, .35), ("lighter", 7, -.6), ("stronger", 7, .6),
                       ("soft", 4, 0.), ("sharp", 4, 1.)):
    vector = list(PROBES["both"]["w"])
    vector[slot] = x
    PROBES[label] = card(vector, 0.)


def parse(reply, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    out, seen = {}, set()
    for c in reply.data["skills"][:4]:
        if (not isinstance(c, dict) or set(c) != {"w", "cost", "why"} or not isinstance(c["w"], list)
                or len(c["w"]) != len(FIELDS) or not isinstance(c["why"], str) or not 1 <= len(c["why"].strip()) <= 400):
            continue
        try:
            w = [number(a, lo, hi) for a, (lo, hi) in zip(c["w"], BOUNDS, strict=True)]
            cost = None if c["cost"] is None else number(c["cost"], -.15, .5)
        except (TypeError, ValueError, OverflowError):
            continue
        key = (*w, cost)
        if key in seen:
            continue
        seen.add(key)
        out[f"r{stage}_{len(out)+1}"] = card(w, cost, c["why"])
    return out


def start(bank):
    return bank["score"]+1.5*(bank["direct"]+.2*bank["freq"])


def scores(bank, rule):
    w = rule["w"]
    values = start(bank)
    for key, gain in zip(FIELDS[:4], w[:4], strict=True):
        if gain:
            values += gain*((1.-w[4])*bank[key+"3"] + w[4]*bank[key+"4"])
    if w[5]:
        values += (.5*w[5])*(bank["prior"]+bank["freq"])
    if w[6]:
        values -= w[6]*np.sqrt(bank["score"].clip(min=0)*(2*bank["direct"]).clip(min=0))
    if w[7]:
        values += w[7]*bank["direct"]
    return values


def rank(bank, rule, *, closed=False):
    value = scores(bank, rule)
    if closed or rule["cost"] is None:
        # Negative infinity is not accepted by the shared sorter. Slice instead.
        value, pool = value[:, :WIDTH], bank["id"][:, :WIDTH]
    else:
        value[:, WIDTH:] -= rule["cost"]
        pool = bank["id"]
    ids = slot_edits.sort_ids({"id": pool}, value)
    ids[bank["invalid"]] = -1
    return ids


def perturb(current):
    for i, (lo, hi) in enumerate(BOUNDS):
        for sign, name in ((1, "+"), (-1, "-")):
            w = list(current["w"])
            step = (.2, .35, .2, .35, .4, .5, .25, .5)[i]
            w[i] = round(min(hi, max(lo, w[i]+sign*step)), 6)
            if w[i] != current["w"][i]:
                yield "test_"+str(i)+name, card(w, current["cost"])
    for j, cost in enumerate((None, -.05, 0., .1)):
        if current["cost"] != cost:
            yield "gate_"+str(j), dict(current, cost=cost)


def packet(mode, group, bank, output, hits, history, decisions, offers, edits):
    data = {"轮次": len(offers)+1, "字段": list(FIELDS), "试验程序": PROBES, "此前自行拟定": offers}
    if mode == "hidden":
        return dict(data, 说明="不给病例、成绩和晋升信息，仅依据工具定义学习。")
    current = history[-1]["active"]

    def summary(k, ref):
        deltas = [np.subtract(h["totals"][k], h["totals"][ref]) for h in history if k in h["totals"]]
        return [*np.sum(deltas, axis=0).tolist(), [int(v[0]) for v in deltas]]

    def examples(key, ref, depth):
        diff = hits[key][:, 0 if depth == 5 else 1]-hits[ref][:, 0 if depth == 5 else 1]
        result = {}
        for sign, title in ((1, "新增"), (-1, "损失")):
            i = int(np.argmax(sign*diff))
            if sign*diff[i] <= 0:
                continue
            case = group[i]
            outside = set(bank["id"][i, WIDTH:])
            new, old = (set(output[k][i, :depth]) for k in (key, ref))

            def show(indices, row=case, pool=outside):
                return [[row.vocabulary[j], int(row.vocabulary[j] in row.herbs), int(j in pool)]
                        for j in sorted(indices)[:5]]

            result[title] = [case.text[:90], show(new-old), show(old-new)]
        return result

    tested = list(PROBES)+[k for group_ in offers for k in group_]
    effects = {k: summary(k, "base") for k in tested}
    imports = {k: summary(k, "closed_"+k)[:2] for k in tested}
    best = max(tested, key=lambda k: 16*effects[k][0]+effects[k][1])
    adjustments = {k: [*v["w"], v["cost"], *(hits[k]-hits[current]).sum(0).tolist()] for k, v in edits.items()}
    return dict(data, 静态与提案实测=effects, 池外净增=imports, 历次入选=[d["selected"] for d in decisions],
                本窗生效=current, 本窗试改_八项系数及成本及两项净增=adjustments,
                换位样例_原文换入换出={f"{best}对起点前五": examples(best, "base", 5),
                               f"{best}池外前二十": examples(best, "closed_"+best, 20)})


def validate(rows, bank):
    verify_split(rows, [])
    if (not rows or any(len(v) != len(rows) for v in bank.values()) or bank["repeat"].any()
            or bank["id"].shape != (len(rows), WIDTH+ADD) or bank["id"].dtype.kind not in "iu"
            or bank["id"].min() < 0 or bank["id"].max() >= len(rows[0].vocabulary)
            or np.any(np.diff(np.sort(bank["id"], axis=1), axis=1) == 0)
            or any(c.vocabulary != rows[0].vocabulary for c in rows)):
        raise ValueError("unmatched, recurring or invalid cases")


def run(rows, bank, out: Path, client, *, mode="shown", stop=None):
    if mode not in MODES:
        raise ValueError("unknown channel")
    validate(rows, bank)
    windows = schedule(rows, 8)
    cfg = {"channel": mode, "plan": digest(plan(rows)), "windows": digest(windows), "vocab": digest(rows[0].vocabulary),
           "evidence": {k: array_hash(v) for k, v in bank.items()},
           "code": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "decisions": [], "offers": []}
        history, decisions, offers = state["history"], state["decisions"], state["offers"]
        if (state["config"] != cfg or len(history) > len(windows)
                or len(offers) != sum(i < len(history) for i in (0, 2, 4))
                or len(decisions) != sum(i < len(history) for i in (2, 4, 6))):
            raise ValueError("changed learning conditions")
        for i, positions in enumerate(windows):
            if stop is not None and i >= stop:
                break
            group = [rows[j] for j in positions]
            file, memo = (out / k / f"{i:02d}.json" for k in ("rollouts", "feedback"))
            if i < len(history):
                record = history[i]
                if record["submission"] != digest(read_json(file)):
                    raise ValueError("changed rollout")
                if record["targets"] != digest([(r.cid, r.herbs) for r in group]):
                    raise ValueError("changed answers")
                if i in (0, 2, 4) and digest(read_json(memo)) != record["response"]:
                    raise ValueError("changed prompt")
                continue
            active = decisions[-1]["selected"] if decisions else "base"
            env = partial(bank, positions)
            main = {**PROBES, **{k: v for proposals in offers for k, v in proposals.items()}}
            edits = dict(perturb(main[active])) if i in (0, 2, 4) else {}
            closed = {"closed_"+k: dict(v, cost=None) for k, v in main.items()}
            rules = {**main, **closed, **edits}
            output = {k: rank(env, v) for k, v in rules.items()}
            trial = {"plan": plan(group), "programs": rules, "active": active, "pool": env["id"].tolist(),
                     "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != trial:
                raise ValueError("changed pending trial")
            atomic_text(file, json.dumps(trial, ensure_ascii=False, separators=(",", ":")))
            proof = digest(trial)
            targets, hits = reveal(group, output)
            item = {"targets": targets, "submission": proof, "active": active, "n": len(group),
                    "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i in (2, 4, 6):
                decisions.append(compositions.choose(history[-2:], offers[i//2-1], active))
            if i in (0, 2, 4):
                data = packet(mode, group, env, output, hits, history, decisions, offers, edits)
                reply = request(client, PROMPT, data, "reopen")
                response = {"prompt": data, "ok": reply.ok, "data": reply.data}
                checkpoint(memo, response)
                item["response"] = digest(response)
                offers.append(parse(reply, len(offers)+1))
            checkpoint(path, state)
    return state
