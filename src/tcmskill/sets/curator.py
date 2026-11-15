"""技能库（第 2 版 3.4、3.6）：通用技能 1 份、输出策略与知识使用 1 份、每个病证类别（cat）1 份；原地修订、保留版本历史。

程序提供统计材料（带例数）；agent 自己（开思考）读统计材料、该批单例心得、代表病例、当前文档和账本行，
输出整份替换文档与修改说明，可以改写、删除，或把一个类别文档合并进另一个（拆分在"分型清单"内完成）。
校验只有三项：结构完整、长度不超限、引用的例数与统计材料一致；不通过就保留旧版并记录，不做语义审核。
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..knowledge_evolution import atomic_json
from .principle import cluster_types

SECTIONS = {"general": ["## 何时照抄", "## 如何取舍医案", "## 味数", "## 如何落实治法", "## 常见错误"],
            "policy": ["## 何时给备选", "## 给几个", "## 何时查哪种知识"],
            "cat": ["## 鉴别要点", "## 分型清单", "## 常见错误"]}
MAX_CHARS = {"general": 1400, "policy": 1000, "cat": 1500}
CURATE_TASK = "sets_curate"
CURATOR_SYSTEM = """你是一个中药开方智能体，现在整理你自己的技能库。技能文档会放进你之后开方时的提示词。
你会看到：程序统计材料（数字都已核对）、这一批的单例心得、少量代表病例、当前文档，以及该文档各版本的使用账本
（ΔF1 为同一病例上提供 / 不提供该文档时主方 F1 之差，带 95% 置信区间）。
请决定：保留（keep）、改写（rewrite）、删除（delete）{merge}。账本显示有害的写法要改掉或删掉。
写作要求：
1. 文档必须且只能包含以下小节，按此顺序：{sections}
2. 全文不超过 {max_chars} 字；写宽泛、可执行的规则，不写单个病例。
3. 凡写"N 例"，N 必须是统计材料里出现过的数字；不要编造数字。
4. 不确定的内容不写。
只输出一个 JSON 对象：{{"action":"keep|rewrite|delete{merge_opt}","document":"整份文档（keep/delete{merge_opt2} 时可为空）",{target}"changes":"修改说明（不超过 100 字）"}}"""


def doc_kind(doc_id):
    return doc_id if doc_id in ("general", "policy") else "cat"


def cited_counts(text):
    return {int(x) for x in re.findall(r"(\d+)\s*例", text)}


def validate(doc_id, text, stats_text) -> list[str]:
    kind, errs = doc_kind(doc_id), []
    pos = [text.find(s) for s in SECTIONS[kind]]
    if any(p < 0 for p in pos) or pos != sorted(pos):
        errs.append("structure")
    if len(text) > MAX_CHARS[kind]:
        errs.append("too_long")
    allowed = {int(x) for x in re.findall(r"\d+", stats_text)}
    bad = sorted(cited_counts(text) - allowed)
    if bad:
        errs.append(f"counts_not_in_stats:{bad[:5]}")
    return errs


class Library:
    """skills/<doc>/v<n>.md 与 v<n>.json（附件）；索引（当前版本、历史、合并去向）由 stream 的 state.json 统一提交。"""

    def __init__(self, root, index=None):
        self.root = Path(root)
        self.index = index or {}

    def resolve(self, doc_id):
        seen = set()
        while doc_id in self.index and self.index[doc_id].get("alias") and doc_id not in seen:
            seen.add(doc_id)
            doc_id = self.index[doc_id]["alias"]
        return doc_id

    def current(self, doc_id):
        e = self.index.get(doc_id)
        return e["version"] if e else None

    def text(self, doc_id, version=None):
        v = version or self.current(doc_id)
        p = self.root / doc_id / f"v{v}.md"
        return p.read_text(encoding="utf-8") if v and p.exists() else ""

    def active(self, doc_id):
        return bool(self.text(doc_id).strip())

    def new_version(self, doc_id, text, attachment, changes, at_case):
        e = self.index.setdefault(doc_id, {"version": 0, "history": []})
        v = max([h["version"] for h in e["history"]] + [0]) + 1
        (self.root / doc_id).mkdir(parents=True, exist_ok=True)
        (self.root / doc_id / f"v{v}.md").write_text(text, encoding="utf-8")
        atomic_json(self.root / doc_id / f"v{v}.json", attachment or {})
        e["history"].append({"version": v, "at_case": at_case, "changes": changes, "status": "current"})
        prev, e["version"] = e["version"], v
        return v, prev

    def revert(self, doc_id, reason, at_case):
        e = self.index[doc_id]
        older = [h["version"] for h in e["history"] if h["version"] < e["version"] and h["status"] != "reverted"]
        bad = e["version"]
        for h in e["history"]:
            if h["version"] == bad:
                h.update(status="reverted", reverted_at=at_case, reason=reason)
        e["version"] = older[-1] if older else 0
        return bad, e["version"]


# ---------------------------------------------------------------------- 程序统计材料
def _bigrams(text):
    t = re.sub(r"[^一-鿿]", "", text)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.3f}" if xs else "—"


def category_stats(records, cats, max_types=4, n_cues=5, n_core=8):
    """一个 cat 的统计材料：按原方治法构成分型（占比、类别、核心药组、描述线索、代表病例）与各项得分。"""
    n = len(records)
    prof = np.stack([cats.vec(r["gold"]) for r in records])
    all_bg = Counter(b for r in records for b in _bigrams(r["text"]))
    lines, types = [f"本类别已揭晓 {n} 例。", "", "分型（按原方功效类别构成聚类）："], []
    for ti, g in enumerate(cluster_types(prof, np.ones(n), max_k=max_types), 1):
        members = [records[j] for j in g]
        target = prof[g].mean(0)
        herbs = Counter(h for r in members for h in r["gold"])
        bg = Counter(b for r in members for b in _bigrams(r["text"]))
        cues = sorted(((c * n / (len(g) * all_bg[b]), b, c) for b, c in bg.items() if c >= 3 and all_bg[b] >= 3), reverse=True)[:n_cues]
        lines.append(f"- 型{ti}：{len(g)} 例（占 {round(100 * len(g) / n)}%），类别 {'、'.join(cats.cat_set(target)) or '—'}；"
                     f"核心药 {'、'.join(f'{h}({c})' for h, c in herbs.most_common(n_core))}；中位味数 {int(np.median([len(r['gold']) for r in members]))}")
        if cues:
            lines.append("  描述线索（该型例数 / 本类别例数）：" + "；".join(f"{b} {c}/{all_bg[b]}" for _, b, c in cues))
        lines += [f"  代表：{r['text'][:60]}" for r in members[:2]]
        types.append({"principle": cats.cat_set(target), "share": len(g) / n, "core_herbs": [h for h, _ in herbs.most_common(n_core)]})
    lines += ["", (f"主方 F1 {_mean([r['f1_main'] for r in records])}；照抄 C1 {_mean([r['copy_c1'] for r in records])}；"
                   f"F1@K（事后最好） {_mean([r['f1_at_k'] for r in records])}；主方治法级 F1 {_mean([r['cat_main'] for r in records])}。")]
    return "\n".join(lines), {"types": types}


def general_stats(records):
    lines = [f"已揭晓 {len(records)} 例。", "", "按先例类型（主方与照抄 C1 的平均 F1）："]
    by = defaultdict(list)
    for r in records:
        by[r["precedent"]].append(r)
    for k, rs in sorted(by.items()):
        lines.append(f"- {k}：{len(rs)} 例，主方 {_mean([r['f1_main'] for r in rs])}，照抄 C1 {_mean([r['copy_c1'] for r in rs])}")
    lines += ["", "按 C1 相似度分段："]
    for lo, hi in ((0.9, 1.01), (0.6, 0.9), (0.0, 0.6)):
        rs = [r for r in records if lo <= r["c1_sim"] < hi]
        if rs:
            lines.append(f"- {lo:.1f}–{min(hi, 1):.1f}：{len(rs)} 例，主方 {_mean([r['f1_main'] for r in rs])}，照抄 C1 {_mean([r['copy_c1'] for r in rs])}")
    gl, pl = [r["gold_len"] for r in records], [r["main_len"] for r in records]
    lines += ["", (f"味数：原方中位 {int(np.median(gl))}，主方中位 {int(np.median(pl))}；主方多于原方 3 味以上 "
                   f"{sum(p - g >= 3 for p, g in zip(pl, gl))} 例，少于原方 3 味以上 {sum(g - p >= 3 for p, g in zip(pl, gl))} 例。"),
              f"主方 F1 与治法级 F1：{_mean([r['f1_main'] for r in records])} / {_mean([r['cat_main'] for r in records])}。"]
    return "\n".join(lines), {}


def policy_stats(records, resource_lines):
    lines = [f"已揭晓 {len(records)} 例。", "", "按自评把握分段（主方 F1；给了备选时 F1@K − F1@1 的平均增益，事后量）："]
    for lo, hi in ((0.0, 0.4), (0.4, 0.7), (0.7, 1.01)):
        rs = [r for r in records if lo <= r["confidence"] < hi]
        if rs:
            alt = [r["f1_at_k"] - r["f1_main"] for r in rs if r["k"] > 1]
            lines.append(f"- 把握 {lo:.1f}–{min(hi, 1):.1f}：{len(rs)} 例，主方 {_mean([r['f1_main'] for r in rs])}；"
                         f"给备选 {len(alt)} 例，增益 {_mean(alt)}")
    lines += ["", "按要求的备选个数："]
    for need in sorted({r["k"] - 1 for r in records}):
        rs = [r for r in records if r["k"] - 1 == need]
        lines.append(f"- {need} 个：{len(rs)} 例，主方 {_mean([r['f1_main'] for r in rs])}，F1@K {_mean([r['f1_at_k'] for r in rs])}")
    q = Counter(t for r in records for t in r["query_types"])
    with_q = [r for r in records if r["query_types"]]
    lines += ["", (f"查询：{len(with_q)} 例提出过查询（{'、'.join(f'{k} {v} 次' for k, v in q.most_common()) or '无'}）；"
                   f"有查询的病例主方 {_mean([r['f1_main'] for r in with_q])}，无查询 {_mean([r['f1_main'] for r in records if not r['query_types']])}。")]
    if resource_lines:
        lines += ["", "知识资源账本："] + resource_lines
    return "\n".join(lines), {}


# ---------------------------------------------------------------------- 整理调用
def curate(llm, doc_id, stats_text, notes, examples, current, ledger_lines, merge_targets=()):
    kind = doc_kind(doc_id)
    can_merge = kind == "cat" and merge_targets
    system = CURATOR_SYSTEM.format(
        sections="、".join(SECTIONS[kind]), max_chars=MAX_CHARS[kind],
        merge="，或把本类别并入另一个类别文档（merge，target 填目标文档名）" if can_merge else "",
        merge_opt="|merge" if can_merge else "", merge_opt2="/merge" if can_merge else "",
        target='"target":"合并目标（仅 merge）",' if can_merge else "")
    user = "\n\n".join([f"【文档】{doc_id}", "【统计材料】\n" + stats_text,
                        "【单例心得】\n" + ("\n".join(notes) or "（无）"), "【代表病例】\n" + ("\n".join(examples) or "（无）"),
                        "【当前文档】\n" + (current or "（尚无）"), "【账本】\n" + ("\n".join(ledger_lines) or "（尚无）")]
                       + ([f"【可合并的目标】{'、'.join(merge_targets)}"] if can_merge else []) + ["请输出 JSON。"])
    r = llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}], task=CURATE_TASK,
                      meta={"doc": doc_id, "sections": SECTIONS[kind], "stats": stats_text})
    data = r.data if r.ok and isinstance(r.data, dict) else {}
    action = str(data.get("action") or "keep")
    target = str(data.get("target") or "")
    if action == "merge" and target not in merge_targets:
        action = "keep"
    return {"action": action if action in ("keep", "rewrite", "delete", "merge") else "keep", "target": target,
            "document": str(data.get("document") or ""), "changes": str(data.get("changes") or "")[:200],
            "error": None if r.ok else (r.error or "request_failed")}


def _mock_curate(meta):
    nums = re.findall(r"(\d+) 例", meta.get("stats", ""))
    body = "\n".join(f"{s}\n- （模拟）依据统计材料，共 {nums[0] if nums else 0} 例。" for s in meta["sections"])
    return {"action": "rewrite", "document": body, "changes": "（模拟）"}


def install_mock_curator(llm):
    from ..mock import MockLLM

    if isinstance(llm, MockLLM) and not hasattr(MockLLM, f"_h_{CURATE_TASK}"):
        setattr(MockLLM, f"_h_{CURATE_TASK}", staticmethod(_mock_curate))

