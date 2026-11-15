"""技能库：通用程序性技能 1 份 + 每个病证类别（cat）1 份，原地修订、保留版本历史。

先程序后 LLM：程序生成统计表（带例数）和结构化附件（分型构成、核心药组，供 G2 直接用）；
整理者 LLM（开思考）读统计表、代表病例、当前文档和账本行，输出整份替换文档。
校验只有三项：结构完整、长度不超限、引用的例数与统计表一致；不通过就保留旧版并记录。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..knowledge_evolution import atomic_json
from .principle import cluster_types

SECTIONS = {"general": ["## 何时照抄", "## 味数", "## 如何取舍医案", "## 常见错误"],
            "cat": ["## 鉴别要点", "## 分型清单", "## 常见错误"]}
MAX_CHARS = {"general": 1200, "cat": 1500}
CURATE_TASK = "sets_curate"
CURATOR_SYSTEM = """你是中药开方技能库的整理者。技能文档会放进开方智能体的提示词，帮助它只凭症状描述开方。
你会看到：程序统计表（数字都已核对）、少量代表病例、当前文档和该文档各版本的使用账本（ΔF1 为提供 / 不提供该文档时主方 F1 之差）。
请依据统计表和账本决定：保留（keep）、改写（rewrite）或删除（delete）这份文档。账本显示有害的写法要改掉或删除。
写作要求：
1. 文档必须且只能包含以下小节，按此顺序：{sections}
2. 全文不超过 {max_chars} 字；写宽泛、可执行的规则，不写单个病例。
3. 凡写"N 例"，N 必须是统计表里出现过的数字；不要编造数字。
4. 不确定的内容不写。
只输出一个 JSON 对象：{{"action":"keep|rewrite|delete","document":"整份文档（keep/delete 时可为空）","changes":"本次修改说明（不超过 100 字）"}}"""


def doc_kind(doc_id):
    return "general" if doc_id == "general" else "cat"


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
    """skills/<doc>/v<n>.md 与 v<n>.json（附件）；索引（当前版本、历史）由 stream 的 state.json 统一提交。"""

    def __init__(self, root, index=None):
        self.root = Path(root)
        self.index = index or {}

    def current(self, doc_id):
        e = self.index.get(doc_id)
        return e["version"] if e else None

    def text(self, doc_id, version=None):
        v = version or self.current(doc_id)
        p = self.root / doc_id / f"v{v}.md"
        return p.read_text(encoding="utf-8") if v and p.exists() else ""

    def attachment(self, doc_id):
        v = self.current(doc_id)
        p = self.root / doc_id / f"v{v}.json"
        return json.loads(p.read_text(encoding="utf-8")) if v and p.exists() else None

    def active(self, doc_id):
        return bool(self.text(doc_id).strip())

    def new_version(self, doc_id, text, attachment, changes, at_case):
        e = self.index.setdefault(doc_id, {"version": 0, "history": []})
        v = max([h["version"] for h in e["history"]] + [0]) + 1
        (self.root / doc_id).mkdir(parents=True, exist_ok=True)
        (self.root / doc_id / f"v{v}.md").write_text(text, encoding="utf-8")
        atomic_json(self.root / doc_id / f"v{v}.json", attachment or {})
        e["history"].append({"version": v, "at_case": at_case, "changes": changes, "status": "current"})
        prev = e["version"]
        e["version"] = v
        return v, prev

    def revert(self, doc_id, reason, at_case):
        e = self.index[doc_id]
        older = [h["version"] for h in e["history"] if h["version"] < e["version"] and h["status"] != "reverted"]
        bad = e["version"]
        for h in e["history"]:
            if h["version"] == bad:
                h["status"] = "reverted"
                h["reverted_at"] = at_case
                h["reason"] = reason
        e["version"] = older[-1] if older else 0
        return bad, e["version"]


# ---------------------------------------------------------------------- 程序统计
def _bigrams(text):
    t = re.sub(r"[^一-鿿]", "", text)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def category_stats(records, cats, res, max_types=4, n_cues=5, n_core=8):
    """一个 cat 的统计表与附件。records 只含已揭晓的训练病例。"""
    n = len(records)
    prof = np.stack([cats.vec(r["gold"]) for r in records])
    groups = cluster_types(prof, np.ones(n), max_k=max_types)
    all_bg = Counter(b for r in records for b in _bigrams(r["text"]))
    lines, types = [f"本类别已揭晓 {n} 例。", "", "分型（按原方功效类别构成聚类）："], []
    for ti, g in enumerate(groups, 1):
        members = [records[j] for j in g]
        target = prof[g].mean(0)
        herbs = Counter(h for r in members for h in r["gold"])
        core = [h for h, _ in herbs.most_common(n_core)]
        size = int(np.median([len(r["gold"]) for r in members]))
        bg = Counter(b for r in members for b in _bigrams(r["text"]))
        cues = sorted(((c * n / (len(g) * all_bg[b]), b, c) for b, c in bg.items() if c >= 3 and all_bg[b] >= 3),
                      reverse=True)[:n_cues]
        lines.append(f"- 型{ti}：{len(g)} 例（占 {round(100 * len(g) / n)}%），类别 {'、'.join(cats.cat_set(target)) or '—'}；"
                     f"核心药 {'、'.join(f'{h}({c})' for h, c in herbs.most_common(n_core))}；中位味数 {size}")
        if cues:
            lines.append("  描述线索（该型例数 / 本类别例数）：" + "；".join(f"{b} {c}/{all_bg[b]}" for _, b, c in cues))
        for r in members[:2]:
            lines.append(f"  代表：{r['text'][:60]}")
        types.append({"cat_set": cats.cat_set(target), "target": target.round(3).tolist(), "core_herbs": core,
                      "share": len(g) / n, "size": size, "n": len(g)})
    lines += ["", "各生成器平均得分（主方 = G0；F1@3 为三方中最好，事后量）："] + _generator_lines(records)
    return "\n".join(lines), {"types": types}


def _generator_lines(records):
    acc = defaultdict(list)
    for r in records:
        for src, f in r["scores"].items():
            acc[src.split(":")[0] if src.startswith("G2") else src].append(f)
        acc["F1@3"].append(r["f1_at"][-1])
    return [f"- {k}：{np.mean(v):.3f}（{len(v)} 例）" for k, v in sorted(acc.items())]


def general_stats(records):
    lines = [f"已揭晓 {len(records)} 例。", "", "按先例类型（主方 G0 与照抄 C1 的平均 F1）："]
    by = defaultdict(list)
    for r in records:
        by[r["precedent"]].append(r)
    for k, rs in sorted(by.items()):
        c1 = [r["scores"].get("G1:C1") for r in rs if r["scores"].get("G1:C1") is not None]
        lines.append(f"- {k}：{len(rs)} 例，G0 {np.mean([r['scores']['G0'] for r in rs]):.3f}，"
                     f"照抄 C1 {np.mean(c1) if c1 else float('nan'):.3f}")
    sims = np.array([r["c1_sim"] for r in records])
    lines += ["", "按 C1 相似度分段："]
    for lo, hi in ((0.9, 1.01), (0.6, 0.9), (0.0, 0.6)):
        rs = [r for r, s in zip(records, sims) if lo <= s < hi]
        if rs:
            c1 = [r["scores"].get("G1:C1", 0.0) for r in rs]
            lines.append(f"- {lo:.1f}–{min(hi, 1):.1f}：{len(rs)} 例，G0 {np.mean([r['scores']['G0'] for r in rs]):.3f}，照抄 C1 {np.mean(c1):.3f}")
    gl = [len(r["gold"]) for r in records]
    pl = [r["g0_len"] for r in records]
    lines += ["", (f"味数：原方中位 {int(np.median(gl))}，主方中位 {int(np.median(pl))}；主方多于原方 3 味以上 "
                   f"{sum(p - g >= 3 for p, g in zip(pl, gl))} 例，少于原方 3 味以上 {sum(g - p >= 3 for p, g in zip(pl, gl))} 例。")]
    return "\n".join(lines), {}


def curate(llm, doc_id, stats_text, examples, current, ledger_lines):
    kind = doc_kind(doc_id)
    system = CURATOR_SYSTEM.format(sections="、".join(SECTIONS[kind]), max_chars=MAX_CHARS[kind])
    user = "\n\n".join([f"【文档】{doc_id}", "【统计表】\n" + stats_text,
                        "【代表病例】\n" + ("\n".join(examples) or "（无）"),
                        "【当前文档】\n" + (current or "（尚无）"),
                        "【账本】\n" + ("\n".join(ledger_lines) or "（尚无）"), "请输出 JSON。"])
    r = llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": user}], task=CURATE_TASK,
                      meta={"doc": doc_id, "sections": SECTIONS[kind], "stats": stats_text})
    data = r.data if r.ok and isinstance(r.data, dict) else {}
    action = str(data.get("action") or "keep")
    return {"action": action if action in ("keep", "rewrite", "delete") else "keep",
            "document": str(data.get("document") or ""), "changes": str(data.get("changes") or "")[:200],
            "error": None if r.ok else (r.error or "request_failed")}


def _mock_curate(meta):
    nums = re.findall(r"(\d+) 例", meta.get("stats", ""))
    body = "\n".join(f"{s}\n- （模拟）依据统计表，共 {nums[0] if nums else 0} 例。" for s in meta["sections"])
    return {"action": "rewrite", "document": body, "changes": "（模拟）"}


def install_mock_curator(llm):
    from ..mock import MockLLM

    if isinstance(llm, MockLLM) and not hasattr(MockLLM, f"_h_{CURATE_TASK}"):
        setattr(MockLLM, f"_h_{CURATE_TASK}", staticmethod(_mock_curate))
