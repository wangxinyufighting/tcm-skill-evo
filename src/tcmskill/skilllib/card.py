"""技能卡与技能库：存取、版本、链接、战绩、检索（指南 15.1、15.2）。"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import sparse

SECTIONS = ("何时想到它", "我怎么想的", "立法", "组方", "变化", "容易错在哪", "说不清的")
STATUS = ("正常", "存疑", "已并入总纲")
KINDS = ("种子", "学到", "总纲")
# record 每条：[cid, f1（本例各次执行的平均）, category_f1, n_samples, spread, rank（首次执行在 8 个方案中的名次）,
#               plan_rank（揭晓前的排序位置）, diff_s0（f1 − S0 的 f1）]
R_F1, R_CAT, R_N, R_SPREAD, R_RANK, R_PLAN, R_DIFF = 1, 2, 3, 4, 5, 6, 7
RELATIONS = ("鉴别", "并列", "分支")
OPS = ("新增", "并入", "修订", "建立鉴别")


@dataclass
class SkillCard:
    id: str
    title: str
    body: str
    when: str                       # 「何时想到它」一段（检索与校验 1 用）
    key_signs: list
    syndrome: str
    principle: str
    core_herbs: list
    unexplained: list
    ambiguous: bool
    sources: list
    raw: dict                       # 复盘输出的「技能卡」原样（改写时整卡交回）
    variant_herbs: list = field(default_factory=list)
    kind: str = "学到"
    version: int = 1
    status: str = "正常"
    needs_fix: bool = False
    fix_errors: list = field(default_factory=list)
    links: list = field(default_factory=list)      # [对方 id, 关系, 区分办法]
    record: list = field(default_factory=list)     # 见 R_* 常量
    history: list = field(default_factory=list)
    created_step: int = 0
    updated_step: int = 0

    def uses(self) -> int:
        return len(self.record)

    @property
    def is_seed(self) -> bool:
        return self.kind == "种子"

    def mean_delta(self):
        """比 S0 的平均差值。"""
        d = [r[R_DIFF] for r in self.record if r[R_DIFF] is not None]
        return float(np.mean(d)) if d else None

    def retrieval_text(self) -> str:
        return "；".join([self.title, "、".join(self.key_signs), self.syndrome, self.principle, self.when])


def _s(x) -> str:
    return x.strip() if isinstance(x, str) else ("" if x is None else str(x))


def _lst(x) -> list:
    return [i for i in x if i is not None] if isinstance(x, list) else ([] if x in (None, "") else [x])


def render_section(name: str, raw: dict) -> str:
    v = raw.get(name)
    if name == "组方":
        rows = []
        for g in _lst(v):
            if isinstance(g, dict):
                rows.append(f"{'、'.join(map(_s, _lst(g.get('药'))))}：{_s(g.get('作用'))}")
            else:
                rows.append(_s(g))
        return "\n".join(f"- {r}" for r in rows) or "（无）"
    if name == "变化":
        rows = []
        for g in _lst(v):
            if isinstance(g, dict):
                herbs = "、".join(map(_s, _lst(g.get("药"))))
                rows.append(f"{_s(g.get('情形'))}：{_s(g.get('加减'))}" + (f"〔{herbs}〕" if herbs else "")
                            + f"（来源 {_s(g.get('来源')) or '—'}）")
            else:
                rows.append(_s(g))
        return "\n".join(f"- {r}" for r in rows) or "（暂无）"
    if name == "说不清的":
        return "、".join(map(_s, _lst(v))) or "无"
    return _s(v) or "（无）"


def fields_from_json(raw: dict, lexicon) -> dict:
    """复盘 / 复习输出的「技能卡」→ 卡片字段（药名归一）。"""
    raw = raw if isinstance(raw, dict) else {}
    secs = {n: render_section(n, raw) for n in SECTIONS}
    body = "\n".join(f"【{n}】" + ("\n" if secs[n].startswith("- ") else "") + secs[n] for n in SECTIONS)
    core = []
    for g in _lst(raw.get("组方")):
        if isinstance(g, dict):
            core += [_s(h) for h in _lst(g.get("药"))]
    core, _ = lexicon.normalize_list([h for h in core if h])
    unexplained, _ = lexicon.normalize_list([_s(h) for h in _lst(raw.get("说不清的")) if _s(h) and _s(h) != "无"])
    variant = []
    for g in _lst(raw.get("变化")):
        if isinstance(g, dict):
            variant += [_s(h) for h in _lst(g.get("药"))]
    variant, _ = lexicon.normalize_list([h for h in variant if h])
    return {"title": _s(raw.get("标题")) or "（无标题）", "body": body, "when": _s(raw.get("何时想到它")),
            "key_signs": [_s(x) for x in _lst(raw.get("关键表现")) if _s(x)], "syndrome": _s(raw.get("证")),
            "principle": _s(raw.get("治法")) or _s(raw.get("立法")), "core_herbs": core, "variant_herbs": variant, "unexplained": unexplained,
            "ambiguous": bool(raw.get("模糊")), "raw": copy.deepcopy(raw)}


SEEDS = {
    "S0": {"title": "通用开方", "principle": "凭自身中医知识辨证论治",
           "when": "每例都用；不依赖任何技能，是所有技能的参照线。",
           "body": "【何时想到它】每例都用；不依赖任何技能。\n"
                   "【我怎么想的】凭自身中医知识辨证、立法、选方用药，参考相似医案。\n"
                   "【立法】按辨证所得\n【组方】按辨证所得\n【变化】（无）\n【容易错在哪】（无）\n【说不清的】无"},
    "S1": {"title": "以最相似医案为底加减", "principle": "以最相似医案的原方为底加减",
           "when": "病例库里有相似医案时。",
           "body": "【何时想到它】病例库里有相似医案时。\n"
                   "【我怎么想的】以最相似的一个医案（C1）的原方为底，逐条对照两例表现的异同：相同的部分保留原方相应药组，"
                   "本例多出的表现加药，本例没有的表现减去相应的药。\n"
                   "【立法】沿用该医案的立法，按差异调整\n【组方】该医案原方，按差异加减\n【变化】（无）\n"
                   "【容易错在哪】只看字面相似，忽略两例的寒热虚实差别。\n【说不清的】无"},
    "S2": {"title": "沿用先例", "principle": "沿用描述完全相同的先例原方",
           "when": "库里有描述完全相同的更早病例时。",
           "body": "【何时想到它】库里有描述完全相同的更早病例（同文先例）时。\n"
                   "【我怎么想的】描述完全相同，先例的原方就是最直接的依据，沿用其原方；"
                   "几个先例的原方不一致时，自行取舍（取最常见的一首，或取各先例共有的药组再按描述补足）。\n"
                   "【立法】沿用先例\n【组方】先例原方\n【变化】（无）\n【容易错在哪】（无）\n【说不清的】无"},
}


def seed_card(sid: str) -> SkillCard:
    d = SEEDS[sid]
    return SkillCard(id=sid, title=d["title"], body=d["body"], when=d["when"], key_signs=[], syndrome="",
                     principle=d["principle"], core_herbs=[], unexplained=[], ambiguous=False, sources=[], raw={},
                     kind="种子")


class Library:
    def __init__(self, vectorizer=None):
        self.cards: dict[str, SkillCard] = {sid: seed_card(sid) for sid in SEEDS}
        self.next_id = 3
        self.version = 0
        self.vec = vectorizer
        self._rows: dict[str, tuple[int, object]] = {}

    # ------------------------------------------------------------------ 持久化
    def to_json(self) -> dict:
        return {"version": self.version, "next_id": self.next_id, "cards": [asdict(c) for c in self.cards.values()]}

    @classmethod
    def from_json(cls, d: dict, vectorizer=None) -> Library:
        lib = cls(vectorizer)
        lib.version, lib.next_id = int(d.get("version", 0)), int(d.get("next_id", 3))
        for c in d.get("cards", []):
            lib.cards[c["id"]] = SkillCard(**c)
        return lib

    def learned(self) -> list[str]:
        return [s for s, c in self.cards.items() if not c.is_seed]

    # ------------------------------------------------------------------ 变更（种子卡正文固定）
    def add(self, fields: dict, sources: list, step: int, **extra) -> str:
        cid = f"S{self.next_id}"
        self.next_id += 1
        self.cards[cid] = SkillCard(id=cid, sources=list(dict.fromkeys(sources)), created_step=step, updated_step=step,
                                    **fields, **extra)
        self.version += 1
        return cid

    def rewrite(self, sid: str, fields: dict, step: int, add_sources=(), reason: str = "") -> None:
        c = self.cards[sid]
        if c.is_seed:
            raise ValueError(f"种子卡 {sid} 不能改写")
        old = {k: v for k, v in asdict(c).items() if k not in ("history", "record", "links")}
        old["reason"] = reason
        c.history.append(old)
        for k, v in fields.items():
            setattr(c, k, v)
        c.sources = list(dict.fromkeys(c.sources + list(add_sources)))
        c.version += 1
        c.updated_step = step
        self.version += 1

    def link(self, a: str, b: str, rel: str, how: str) -> None:
        if a == b or a not in self.cards or b not in self.cards or self.cards[a].is_seed or self.cards[b].is_seed:
            return
        rel = rel if rel in RELATIONS else "鉴别"
        for x, y in ((a, b), (b, a)):
            links = self.cards[x].links
            links[:] = [lk for lk in links if lk[0] != y]
            links.append([y, rel, how])
        self.version += 1

    def set_status(self, sid: str, status: str, step: int) -> None:
        if not self.cards[sid].is_seed and self.cards[sid].status != status:
            self.cards[sid].status = status
            self.cards[sid].updated_step = step
            self.version += 1

    def add_record(self, sid: str, entry: list) -> None:
        if sid in self.cards:
            self.cards[sid].record.append(entry)
            self.version += 1

    # ------------------------------------------------------------------ 查询
    def attached(self, case_cids) -> dict[str, list[str]]:
        """病例 → 所挂技能（由哪张卡的 sources 包含它得到）。"""
        want = set(case_cids)
        out: dict[str, list[str]] = {c: [] for c in case_cids}
        for sid, card in self.cards.items():
            for s in card.sources:
                if s in want:
                    out[s].append(sid)
        return out

    def _matrix(self, ids):
        rows = []
        for sid in ids:
            c = self.cards[sid]
            got = self._rows.get(sid)
            if got is None or got[0] != c.version:
                got = (c.version, self.vec.transform([c.retrieval_text()]))
                self._rows[sid] = got
            rows.append(got[1])
        return sparse.vstack(rows).tocsr()

    def similarity(self, text: str, ids) -> np.ndarray:
        if not ids:
            return np.zeros(0)
        return (self._matrix(ids) @ self.vec.transform([text]).T).toarray().ravel()

    def retrieve(self, text: str, neighbor_cids, k: int, case_bonus: float, doubt_factor: float) -> list:
        """只检索学到的卡和总纲卡。得分 = 文本相似度（+ 挂在相似医案上）（× 存疑降权）；已并入总纲的卡不单独排序。"""
        ids = [s for s, c in self.cards.items() if not c.is_seed and c.status != "已并入总纲"]
        if not ids or k <= 0:
            return []
        sims = self.similarity(text, ids)
        near = set(neighbor_cids)
        scored = []
        for sid, s in zip(ids, sims):
            c = self.cards[sid]
            sc = float(s) + (case_bonus if near.intersection(c.sources) else 0.0)
            if c.status == "存疑":
                sc *= doubt_factor
            scored.append((sc, sid))
        scored.sort(key=lambda x: (-x[0], int(x[1][1:])))
        return [(sid, sc) for sc, sid in scored[:k]]

    def linked(self, ids, cap: int) -> list[str]:
        """前几张 + 它们以鉴别、并列相连的卡；总纲卡带出它的分支（去重，最多 cap 张）。"""
        out = list(ids)
        for sid in ids:
            c = self.cards[sid]
            for other, rel, _ in c.links:
                ok = rel in ("鉴别", "并列") or (rel == "分支" and c.kind == "总纲")
                if ok and other in self.cards and other not in out and not self.cards[other].is_seed:
                    out.append(other)
        return out[:cap]

    # ------------------------------------------------------------------ 渲染
    def render(self, sid: str, record: bool = False, status: bool = True) -> str:
        """卡片全文及相近思路。status=False 时不显示「存疑」（它来自战绩；专家评阅表不含战绩）。"""
        c = self.cards[sid]
        tag = {"种子": "（种子卡）", "总纲": "（总纲）"}.get(c.kind, "")
        tag += "（存疑）" if status and c.status == "存疑" else ""
        lines = [f"### {c.id} {c.title}{tag}", c.body]
        if not c.is_seed:
            near = []
            for other, rel, how in c.links:
                if other in self.cards:
                    near.append(f"{other}「{self.cards[other].title}」（{rel}）：{how or '—'}")
            lines.append("【相近思路】" + ("；".join(near) if near else "（暂无）"))
        if record:
            lines.append(f"【来源与战绩】来源 {'、'.join(c.sources) or '—'}；" + self.record_text(sid))
        return "\n".join(lines)

    def record_text(self, sid: str) -> str:
        c = self.cards[sid]
        if not c.record:
            return "尚未使用"
        md = c.mean_delta()
        return (f"用过 {len(c.record)} 次，平均 F1 {np.mean([r[R_F1] for r in c.record]):.2f}"
                + ("" if md is None else f"，比 S0 平均 {md:+.2f}"))

    def summary(self, sid: str) -> str:
        """交给读题排序的摘要：id、标题、何时想到它、立法、核心药组。"""
        c = self.cards[sid]
        if c.is_seed:
            return f"{c.id}（种子卡）{c.title}：{SEEDS[sid]['body'].split(chr(10))[1].removeprefix('【我怎么想的】')}"
        lifa = (c.raw or {}).get("立法") or c.principle
        return (f"{c.id} {c.title}｜何时想到它：{c.when[:100]}｜立法：{lifa or '—'}｜"
                f"核心药组：{'、'.join(c.core_herbs) or '—'}")

    def stats(self) -> dict:
        cs = [c for c in self.cards.values() if not c.is_seed]
        return {"cards": len(cs), "正常": sum(c.status == "正常" for c in cs), "存疑": sum(c.status == "存疑" for c in cs),
                "已并入总纲": sum(c.status == "已并入总纲" for c in cs), "总纲": sum(c.kind == "总纲" for c in cs),
                "needs_fix": sum(c.needs_fix for c in cs), "used": sum(bool(c.record) for c in cs),
                "links": sum(len(c.links) for c in cs) // 2,
                "sources_mean": float(np.mean([len(c.sources) for c in cs])) if cs else 0.0}


QUOTE_RE = re.compile(r"[“\"「'‘]([^”\"」'’]{1,40})[”\"」'’]")


def quoted_terms(text: str) -> list[str]:
    return [m.strip() for m in QUOTE_RE.findall(text or "") if m.strip()]
