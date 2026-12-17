"""Case-induced rules to correct persistent misranking after the reader changes."""
from __future__ import annotations

import numpy as np

from .recipes import number
from .transfer import verify_split

MODES = ("shown", "hidden", "restart")
GATES = ("all", "up", "down", "few", "many", "close", "far", "agree", "disagree", "old")
PROMPT = """你从已揭晓方书病例学习纠正候选排序偏差的技能，只研究标签复原，不给诊疗建议。每个版本的上游技能已给出20项排名。目标是后续新病例上逐行前五总命中增加。候选集固定，不允许在规则里写标签名。
你能编写由1至3条加法指令组成的完整程序。指令为[参照,病例校正,收缩,倍数,条件]。对历史上每次候选出现，记误差=实际是否命中减同一参照组的平均命中率。参照为rank按名次分组或score按支持分每0.1一档分组。病例校正可取0或1，取1再减该病例20个误差的均值。每个候选的历史修正量=该标签误差之和/(该标签入选次数+收缩)。收缩是10到1000的整数。满足条件时，给该标签当前支持分加上修正量乘以倍数，倍数取-4到4的非零数。然后重排，负误差通常表示原排名高估。修正过强可能颠倒本来排对的顺序。
条件all全部，up仅修正量为正，down仅负，few入选少于200，many入选至少200，close本例第五六分差小于0.04，far其余。若允许比较旧版，另有agree新旧修正量乘积为正，disagree乘积非正，old无条件使用旧版修正量。这三个条件仅在明确允许时可用。旧版修正量也只来自已揭晓训练病例。
若给出反馈，表格为[换对数,挤掉正确数,净增,逐窗净增]。样例给出原文、换入和挤出标签、是否命中、旧版及当前版的历史误差率。排名器升级后，部分旧错误已消失，注意保留有用的纠错同时避免新误伤。只看已有反馈，不猜测后续标签。后两窗用真实净命中验收，保留原判和沿用现有技能始终参与。请从正负例和窗口稳定性总结规律，提出4条不同的完整程序，可以修订、替换或延续旧程序，未给反馈则独立构思。只返回JSON {"skills":[{"steps":[["rank",1,100,1.0,"all"]],"why":"可验证的假设"}]}。"""


def rule(*steps, why="probe"):
    return {"steps": [list(x) for x in steps], "why": why}


def probes():
    return {"keep": rule(), **{
        f"{kind}_{center}_{s}_{w}": rule((kind, center, s, w, "all"))
        for kind in ("rank", "score") for center in (0, 1)
        for s in (30, 100, 300) for w in (.5, 1., 2., 3.)}}


PILOT = "score_1_30_2.0"


def parse(answer, i, allow):
    batch, seen = {}, set()
    if not answer.ok or not isinstance(answer.data.get("skills"), list):
        return batch
    for row in answer.data["skills"][:4]:
        if (not isinstance(row, dict) or set(row) != {"steps", "why"} or not isinstance(row["why"], str)
                or not 0 < len(row["why"].strip()) <= 320 or not isinstance(row["steps"], list)
                or not 1 <= len(row["steps"]) <= 3):
            continue
        steps = []
        for step in row["steps"]:
            if not isinstance(step, list) or len(step) != 5:
                break
            kind, center, smooth, weight, gate = step
            if kind not in ("rank", "score") or gate not in (GATES if allow else GATES[:-3]):
                break
            try:
                c, s = number(center, 0, 1, integer=True), number(smooth, 10, 1000, integer=True)
                w = number(weight, -4, 4)
            except (TypeError, ValueError, OverflowError):
                break
            if w == 0:
                break
            steps.append((kind, c, s, w, gate))
        key = tuple(sorted(steps))
        if len(steps) == len(row["steps"]) and key not in seen:
            seen.add(key)
            batch[f"r{i}_{len(batch)+1}"] = rule(*steps, why=row["why"])
    return batch


def validate(rows, data):
    if not rows:
        raise ValueError("empty queries")
    m = len(rows[0].vocabulary)
    expected = (len(rows), 20)
    if any(r.vocabulary != rows[0].vocabulary for r in rows):
        raise ValueError("mixed vocabulary")
    for key in ("old", "new"):
        if key not in data:
            continue
        ids = data[key]
        valid = ids[~np.all(ids == -1, axis=1)]
        if (ids.shape != expected or ids.dtype.kind not in "iu" or np.any(valid < 0) or np.any(valid >= m)
                or (np.diff(np.sort(valid), axis=1) == 0).any()):
            raise ValueError("invalid ranks")
    raw = data["confidence"]
    if raw.shape != expected or not np.isfinite(raw).all() or np.any(np.diff(raw, axis=1) > 0):
        raise ValueError("invalid confidence")


def ordinal(n):
    return np.broadcast_to(.85-.35*np.log(np.arange(1, 21)/5), (n, 20))


class Ledger:
    """Only store justified appearances, never a lookup from text to prescription."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.ids = set()
        self.rows = []

    def add(self, group, rank, score, y):
        verify_split(group, [])
        if self.ids.intersection(r.cid for r in group) or any(r.vocabulary != self.vocab for r in group):
            raise ValueError("self exposure or changed vocabulary")
        self.ids.update(r.cid for r in group)
        ok = rank[:, 0] >= 0
        self.rows.append((rank[ok], score[ok], np.take_along_axis(y[ok], rank[ok], axis=1)))

    def summarize(self):
        m = len(self.vocab)
        if not self.rows:
            return {k: np.zeros(m) for k in ("count", "rank0", "rank1", "score0", "score1")}
        rank, score, hits = (np.vstack(batch) for batch in zip(*self.rows, strict=True))
        if not len(rank):
            raise ValueError("no valid trials")
        ids = rank.ravel()
        bins = np.clip(np.floor(10*score).astype(int), 0, 30)
        average = np.bincount(bins.ravel(), hits.ravel())/np.maximum(1, np.bincount(bins.ravel()))
        totals = {"count": np.bincount(ids, minlength=m)}
        for key, target in (("rank", hits.mean(0)), ("score", average[bins])):
            error = hits-target
            for i in (0, 1):
                residual = error-i*error.mean(axis=1, keepdims=True)
                totals[key+str(i)] = np.bincount(ids, residual.ravel(), minlength=m)
        return totals


def rank(base, scores, repeat, memory, archive, program):
    value = scores.copy()
    for ref, center, shrink, w, cond in program["steps"]:
        key = ref+str(center)
        live = memory[key]/(memory["count"]+shrink)
        if cond in ("agree", "disagree", "old"):
            previous = archive[key]/(archive["count"]+shrink)
            if cond == "old":
                live = previous
            else:
                live = live*((live*previous > 0) == (cond == "agree"))
        if cond in ("few", "many"):
            live = live*((memory["count"] < 200) == (cond == "few"))
        if cond in ("up", "down"):
            live = live*((live > 0) == (cond == "up"))
        delta = w*live[base]
        if cond in ("close", "far"):
            delta *= (((scores[:, 4]-scores[:, 5]) < .04) == (cond == "close"))[:, None]
        value += delta
    order = np.argsort(-value, axis=1, kind="stable")
    return np.where(repeat[:, None], base, np.take_along_axis(base, order, 1))


def judge(rows, forecasts, vocab):
    observed = [(r.cid, r.herbs) for r in rows]
    y = np.zeros((len(rows), len(vocab)), bool)
    for i, (_, names) in enumerate(observed):
        y[i, [vocab[h] for h in names]] = True
    return y, observed, results(forecasts, y)


def results(forecasts, y):
    base = forecasts["keep"]
    ok = (base[:, :5] >= 0) & np.take_along_axis(y, base[:, :5], 1)
    stats = {}
    for k, v in forecasts.items():
        hit = (v[:, :5] >= 0) & np.take_along_axis(y, v[:, :5], 1)
        lost = int((ok & ~(base[:, :5, None] == v[:, None, :5]).any(2)).sum())
        gain = int(hit.sum()-ok.sum())
        stats[k] = [gain+lost, lost, gain]
    return stats


def decide(pair, choices, active):
    """Retirement is an explicit option after a version change, and after every review."""
    names = list(dict.fromkeys([active, "keep", *choices]))
    values = {k: [r[k][2] for r in pair] for k in names}
    # Require two non-losing windows against the unchanged ranking and a positive total.
    allowed = [k for k in names if min(values[k]) >= 0 and sum(values[k]) > 0]
    winner = max(allowed, key=lambda k: (sum(values[k]), min(values[k])), default="keep")
    return {"prior": active, "trials": values, "selected": winner}
