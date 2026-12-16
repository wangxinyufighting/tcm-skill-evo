"""Learn a default and sparse exceptions by reference to previously executed procedures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io import digest, directory_lock, read_json, save_json
from . import compositions, moment_rules, repeat_rules
from .agent import checkpoint, request
from .local_learning import partial, reveal
from .reading_stream import array_hash, schedule
from .transfer import plan, verify_split

MODES = ("shown", "hidden")
DOMAINS = {"read": moment_rules, "repeat": repeat_rules}
PROMPT = """你是冻结的历史方书标签复原智能体，不提供诊疗建议。你从每次实测的病例学习一条默认操作和少数有证据的例外，以预测未见病例。只允许引用给定操作名，不记录具体病例或标签，不得另写系数。default对全体生效，exceptions为个别情形改用另一项已有操作，最多两个例外，可空。每一轮写三个不同技能。第一条保留你判断最值得复用的一项完整操作，不改写也不分流。第二条根据失败和胜例处理例外，第三条可挑战自己的经验或探索别的操作。只作必要的修改。why用一句话写下可检验的教训。
给出的实测行按操作列出相对base的结果。第一项是累计综合净增(16倍前五净增加前二十净增)，随后为各窗前五净增、各窗前二十净增，最后是按三种情形各自的[累计前五净增,累计前二十净增]。病例展示主治、换入和换出以及是否正确。优先前五，兼顾前二十和多窗一致性。只用提出以后的两窗独立准入，前五每窗不亏且总前五提高，才选择相对现任累计综合净增最高的正收益技能整条替换。若无则保留原技能。只输出JSON {"skills":[{"default":"操作名","exceptions":{"情形名":"操作名"},"why":"经验"}]}。"""

GUIDE = {
    "read": "base为基础排序。工具按训练前缀的原文匹配程度投票并校正背景。span为一到四字连续短语，near为近距字对，long为远距字对，数字为匹配度的幂次，越大越重视多处匹配，cross用近远距匹配度的乘积再乘均值。_0表示无背景补偿，_1恢复部分背景频率。情形按远距三次匹配的总量，weak为稀少，mid为适中，rich为丰富。",
    "repeat": "训练史已有同一主治，三种情形one、few、many分别为一张、两三张、四张以上不同方。base保持原有高阶投票，reset停用高阶投票，mask仅屏蔽同文高阶投票，half为原投票减半，blend各半原投票与屏蔽版，minus及plus在原程序上少信或多信同文标签，prior停用高阶且加强背景，soft和repeat是在mask上稍微少信或多信同文标签。"
}


def menu(domain):
    # Exclude the manually designed composite in the reading experiment.
    return {k: v for k, v in DOMAINS[domain].PROBES.items() if k != "pilot"}


def default(name):
    return {"default": name, "exceptions": {}, "why": "probe"}


def parse(reply, domain, stage):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return {}
    allowed, bands = menu(domain), DOMAINS[domain].BANDS
    seen, answers = set(), {}
    for row in reply.data["skills"][:3]:
        if not isinstance(row, dict) or set(row) != {"default", "exceptions", "why"}:
            continue
        if not isinstance(row["why"], str) or not 0 < len(row["why"].strip()) <= 400:
            continue
        if not isinstance(row["default"], str) or row["default"] not in allowed:
            continue
        overrides = row["exceptions"]
        if not isinstance(overrides, dict) or len(overrides) > 2 or not set(overrides).issubset(bands):
            continue
        if not all(isinstance(v, str) and v in allowed for v in overrides.values()):
            continue
        key = tuple(overrides.get(k, row["default"]) for k in bands)
        if key in seen:
            continue
        seen.add(key)
        answers[f"r{stage}_{len(answers)+1}"] = {
            "default": row["default"], "exceptions": {k: overrides[k] for k in bands if k in overrides},
            "why": row["why"]}
    return answers


def execute(outputs, masks, item):
    values = outputs[item["default"]].copy()
    for k, name in item["exceptions"].items():
        values[masks[k]] = outputs[name][masks[k]]
    return values


def report(domain, mode, rows, output, hits, history, decisions, proposals):
    fact = {"任务": GUIDE[domain], "情形": DOMAINS[domain].BANDS, "可选操作": list(menu(domain)), "轮次": len(proposals)+1,
            "以往自行提出": proposals}
    if mode == "hidden":
        return dict(fact, 说明="无实测表、病例或晋升记录。仅根据定义提出三条技能。")

    def stats(k):
        tables = [w["effects"][k] for w in history if k in w["effects"]]
        total = np.sum(tables, axis=0)
        return [int(total[0] @ [16, 1]), [v[0][0] for v in tables], [v[0][1] for v in tables], total[1:].tolist()]

    records = {k: stats(k) for k in menu(domain)}
    order = sorted((k for k in records if k != "base"), key=lambda k: records[k][0])
    sample = compositions.examples(rows, output, hits, [order[0], *order[-2:]])
    return dict(fact, 分组规模=np.sum([w["support"] for w in history], axis=0).tolist(), 操作实测=records,
                技能实测={k: stats(k) for batch in proposals for k in batch}, 晋升记录=[d["selected"] for d in decisions],
                换位案例=sample)


def run(rows, bank, out: Path, client, *, domain, mode="shown", stop=None):
    verify_split(rows, [])
    if mode not in MODES or not rows or not all(len(x) == len(rows) for x in bank.values()):
        raise ValueError("invalid mode or unaligned cases")
    api = DOMAINS[domain]
    windows = schedule(rows, 6 if domain == "repeat" else 8)
    if not np.all(np.sum(list(api.bands(bank).values()), axis=0) == 1):
        raise ValueError("ineligible or multiply routed rows")
    cfg = {"source": digest(plan(rows)), "vocab": digest(rows[0].vocabulary), "windows": digest(windows),
           "bank": {k: array_hash(v) for k, v in bank.items()}, "mode": mode, "domain": domain,
           "algorithm": digest(Path(__file__).read_text(encoding="utf8"))}
    with directory_lock(out):
        path = out / "state.json"
        state = read_json(path) if path.exists() else {"config": cfg, "history": [], "decisions": [], "proposals": []}
        history, decisions, offers = state["history"], state["decisions"], state["proposals"]
        if state["config"] != cfg or len(history) > len(windows):
            raise ValueError("changed protocol")
        for i, ids in enumerate(windows):
            if stop is not None and i >= stop:
                break
            file = out / "rollouts" / f"{i:02d}.json"
            memo = out / "feedback" / f"{i:02d}.json"
            group = [rows[j] for j in ids]
            if i < len(history):
                if digest(read_json(file)) != history[i]["submission"]:
                    raise ValueError("changed submission")
                if digest([(r.cid, r.herbs) for r in group]) != history[i]["targets"]:
                    raise ValueError("changed labels")
                if i < len(windows)-2 and i % 2 == 0 and digest(read_json(memo)) != history[i]["feedback"]:
                    raise ValueError("changed feedback")
                continue
            active = decisions[-1]["selected"] if decisions else "base"
            env = partial(bank, ids)
            masks = api.bands(env)
            output = {k: api.rank(env, item) for k, item in menu(domain).items()}
            programs = {k: v for batch in offers for k, v in batch.items()}
            for k, item in programs.items():
                output[k] = execute(output, masks, item)
            payload = {"plan": plan(group), "menu": menu(domain), "programs": programs, "active": active,
                       "rankings": {k: v.tolist() for k, v in output.items()}}
            if file.exists() and read_json(file) != payload:
                raise ValueError("changed uncommitted trial")
            save_json(file, payload)
            targets, hits = reveal(group, output)
            item = {"n": len(group), "active": active, "targets": targets, "submission": digest(payload),
                    "support": [int(m.sum()) for m in masks.values()],
                    "effects": (api.effects if domain == "repeat" else api.outcomes)(env, hits),
                    "totals": {k: v.sum(0).tolist() for k, v in hits.items()}}
            history.append(item)
            if i and i % 2 == 0:
                decisions.append(compositions.choose(history[-2:], offers[-1], active))
            if i < len(windows)-2 and i % 2 == 0:
                info = report(domain, mode, group, output, hits, history, decisions, offers)
                reply = request(client, PROMPT, info, "procedure_memory")
                evidence = {"packet": info, "ok": reply.ok, "data": reply.data}
                save_json(memo, evidence)
                item["feedback"] = digest(evidence)
                offers.append(parse(reply, domain, len(offers)+1))
            checkpoint(path, state)
    return state
