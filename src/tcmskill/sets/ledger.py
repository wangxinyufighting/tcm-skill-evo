"""账本：记账单位是"文档的某个版本"。配对 = 同一病例上提供 / 不提供该文档的主方。

止损（默认开）：配对数 ≥ min_pairs 且 ΔF1 的 95% 置信区间上界 < 0 → 退回上一版本。
这是流程里唯一的自动规则，发生在使用之后，不是入库前的门控。
"""
from __future__ import annotations

import numpy as np

from .policy import unit_hash


def sampled(cid, seed, p) -> bool:
    """按病例 ID 和种子确定的配对抽样。"""
    return unit_hash("ledger", seed, cid) < p


def mean_ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None, (None, None)
    m = float(x.mean())
    if len(x) < 2:
        return m, (None, None)
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return m, (m - 1.96 * se, m + 1.96 * se)


class Ledger:
    def __init__(self, rows=None):
        self.rows: dict[str, dict] = rows or {}

    @staticmethod
    def key(doc_id, version):
        return f"{doc_id}@v{version}"

    def row(self, doc_id, version):
        k = self.key(doc_id, version)
        if k not in self.rows:
            self.rows[k] = {"doc": doc_id, "version": int(version), "uses": 0, "pairs": [], "events": []}
        return self.rows[k]

    def use(self, doc_id, version, n=1):
        self.row(doc_id, version)["uses"] += n

    def pair(self, doc_id, version, cid, with_, without):
        """with_/without：{"f1", "f1_at_k", "category_f1"}。"""
        self.row(doc_id, version)["pairs"].append({"cid": cid, **{f"{k}_with": with_[k] for k in with_},
                                                   **{f"{k}_without": without[k] for k in without}})

    def summary(self, doc_id, version):
        r = self.row(doc_id, version)
        out = {"doc": doc_id, "version": int(version), "uses": r["uses"], "pairs": len(r["pairs"])}
        for m in ("f1", "f1_at_k", "category_f1"):
            d = [p[f"{m}_with"] - p[f"{m}_without"] for p in r["pairs"] if f"{m}_with" in p]
            mean, ci = mean_ci(d)
            out[f"d_{m}"], out[f"d_{m}_ci"] = mean, ci
        return out

    def should_revert(self, doc_id, version, min_pairs=50):
        s = self.summary(doc_id, version)
        return s["pairs"] >= min_pairs and s["d_f1_ci"][1] is not None and s["d_f1_ci"][1] < 0

    def event(self, doc_id, version, text):
        self.row(doc_id, version)["events"].append(text)

    def lines(self, doc_id) -> list[str]:
        out = []
        for r in sorted((r for r in self.rows.values() if r["doc"] == doc_id), key=lambda r: r["version"]):
            s = self.summary(doc_id, r["version"])
            ci = s["d_f1_ci"]
            out.append(f"v{s['version']}：使用 {s['uses']} 次，配对 {s['pairs']}，ΔF1 "
                       + ("—" if s["d_f1"] is None else f"{s['d_f1']:+.3f}")
                       + ("" if ci[0] is None else f"（95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]）")
                       + ("" if s["d_category_f1"] is None else f"，Δcategory F1 {s['d_category_f1']:+.3f}"))
        return out
