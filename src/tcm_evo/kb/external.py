from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data.dataset import text_key
from ..io import digest

AUTHORITATIVE_SOURCES = frozenset({
    "pharmacopoeia_patent_2015",
    "textbook_fangjixue",
    "tcmchat_formulas",
})

CLASSICAL_SOURCES = frozenset({
    "textbook_fangjixue",
    "zhongyi_graph",
    "linglan_doctors",
    "famous_doctor_cases",
})

SOURCE_LABELS = {
    "pharmacopoeia_patent_2015": "《中国药典临床用药须知》",
    "textbook_fangjixue": "《方剂学》统编教材",
    "tcmchat_formulas": "TCMChat君臣佐使方库",
    "tcm_mkg": "TCM-MKG(Zenodo)",
    "linglan_doctors": "LingLan名医医案",
    "zhongyi_graph": "中医古方图谱",
    "famous_doctor_cases": "名老中医临床医案",
}


class ExternalTCMKB:
    """Read-only, zero-leakage external open-source TCM Knowledge Base (Route A+).

    Integrates audited open-source TCM standards and formula databases:
      - National Standards GB/T 16751.1 (diseases) & GB/T 16751.2 (syndromes)
      - Zenodo TCM-MKG terminology, ICD-11 links, and formulas
      - 2015/2022 Chinese Pharmacopoeia clinical guidelines & herb monographs
      - National Textbooks (《方剂学》, 《中药学》) and classical canons (《本草纲目》, 《神农本草经》)
      - TCMChat Jun-Chen-Zuo-Shi structured formulas & classical herb-pair ("对药") monographs
      - LingLan & famous-doctor clinical cases, zhongyi-graph classical formulas

    Every external formula is pre-audited against PTM val/test splits (`ultra` mode enforces
    char 2-3gram cosine < 0.45 AND herb-set Jaccard < 0.80 against all val/test cases) and
    verified disjoint at evaluation time via `assert_disjoint()`.
    """

    def __init__(self, data: dict, *, clean_mode: str = "ultra", source_hash: str = "") -> None:
        if clean_mode not in {"ultra", "strict"}:
            raise ValueError(f"unsupported external_clean_mode: {clean_mode}")
        self.clean_mode = clean_mode
        self.source_hash = source_hash
        self.sources: tuple[str, ...] = tuple(data.get("sources", ()))
        key = "ultra_formulas" if clean_mode == "ultra" else "strict_formulas"
        raw_formulas = data.get(key) or data.get("formulas") or []
        self.formulas: list[dict] = [
            {
                "source": str(r.get("source", "external")),
                "name": str(r.get("name", "")),
                "indication": str(r.get("indication", "")),
                "rationale": str(r.get("rationale", "")),
                "caution": str(r.get("caution", "")),
                "herbs": list(r.get("herbs", ())),
                "jun_herbs": list(r.get("jun_herbs", ())),
                "chen_herbs": list(r.get("chen_herbs", ())),
            }
            for r in raw_formulas
            if r.get("herbs") and r.get("indication")
        ]
        self._formula_keys: set[str] = {text_key(r["indication"]) for r in self.formulas}
        self.gb_diseases: list[dict] = list(data.get("gb_diseases", ()))
        self.gb_syndromes: list[dict] = list(data.get("gb_syndromes", ()))
        self.tcm_mkg_terms: tuple[str, ...] = tuple(data.get("tcm_mkg_terms", ()))
        self.herb_monographs: dict[str, str] = dict(data.get("herb_monographs", {}))
        self.classical_pairs: list[dict] = list(data.get("classical_pairs", ()))

        # External classical herb-pair lookup (2,052 authoritative 对药 pairs)
        self._pair_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for p in self.classical_pairs:
            h1, h2, desc = str(p.get("h1", "")), str(p.get("h2", "")), str(p.get("desc", ""))
            if h1 and h2 and h1 != h2:
                self._pair_adj[h1].append((h2, desc))
                self._pair_adj[h2].append((h1, desc))

        # 1. GB/T 16751.1/2 National Standard Disease & Syndrome Matcher
        gb_entries = (
            [("国标病", str(x["name"]), str(x.get("desc", ""))) for x in self.gb_diseases if x.get("name")]
            + [("国标证", str(x["name"]), str(x.get("desc", ""))) for x in self.gb_syndromes if x.get("name")]
        )
        self._gb_meta = gb_entries
        if len(gb_entries) >= 2:
            self._gb_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
            self._gb_mat = self._gb_vec.fit_transform([f"{n} {d}" for _, n, d in gb_entries])
        else:
            self._gb_vec = None
            self._gb_mat = None

        # 2. External Authoritative Formula Index
        if len(self.formulas) >= 2:
            min_df = 2 if len(self.formulas) >= 50 else 1
            self._form_vec = TfidfVectorizer(
                analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=min_df, max_features=140000
            )
            self._form_mat = self._form_vec.fit_transform(
                [f"{r['name']} {r['indication']}" for r in self.formulas]
            )
        else:
            self._form_vec = None
            self._form_mat = None

        # 3. External Herb Monograph Index (2022 药典 + 中药学 + 本草纲目 + 神农本草经)
        self._mono_herbs = sorted(self.herb_monographs)
        if len(self._mono_herbs) >= 2:
            self._mono_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
            self._mono_mat = self._mono_vec.fit_transform([self.herb_monographs[h] for h in self._mono_herbs])
        else:
            self._mono_vec = None
            self._mono_mat = None

        self._sig = digest({
            "version": 1,
            "clean_mode": self.clean_mode,
            "source_hash": self.source_hash,
            "n_formulas": len(self.formulas),
            "n_monographs": len(self._mono_herbs),
            "n_gb": len(self._gb_meta),
            "n_pairs": len(self.classical_pairs),
        })

    @classmethod
    def load(cls, path: str | Path, *, clean_mode: str = "ultra") -> ExternalTCMKB:
        p = Path(path)
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        return cls(data, clean_mode=clean_mode, source_hash=hashlib.sha256(raw).hexdigest())

    def signature(self) -> str:
        return self._sig

    def assert_disjoint(self, cases) -> None:
        for case in cases:
            if text_key(case.text) in self._formula_keys:
                raise ValueError(f"ExternalTCMKB contains exact indication text_key of eval case {case.cid}")

    def ontology_terms(self) -> set[str]:
        """Expanded external TCM clinical terminology from GB/T 16751.1/2 & TCM-MKG D1."""
        terms: set[str] = set()
        for item in self.gb_diseases + self.gb_syndromes:
            name = str(item.get("name", "")).strip()
            if 2 <= len(name) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", name):
                terms.add(name)
                if name.endswith(("证", "病")) and len(name) >= 3:
                    terms.add(name[:-1])
        for term in self.tcm_mkg_terms:
            t = str(term).strip()
            if 2 <= len(t) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", t):
                terms.add(t)
                if t.endswith(("证", "病")) and len(t) >= 3:
                    terms.add(t[:-1])
        return terms

    def match_gb(self, text: str, limit: int = 4, min_sim: float = 0.12) -> list[dict]:
        if self._gb_vec is None or self._gb_mat is None or not text.strip():
            return []
        sims = (self._gb_vec.transform([text]) @ self._gb_mat.T).toarray().ravel()
        k = min(max(limit, 5), len(sims))
        if k <= 0:
            return []
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        out = []
        for idx in top:
            sim = float(sims[idx])
            if sim < min_sim:
                break
            kind, name, desc = self._gb_meta[int(idx)]
            out.append({
                "kind": kind,
                "name": name,
                "label": f"{kind}:{name}",
                "score": round(sim, 3),
                "desc": desc[:140],
            })
            if len(out) >= limit:
                break
        return out

    def batch_match_gb(self, texts: list[str], limit: int = 4, min_sim: float = 0.12) -> list[list[tuple[str, float]]]:
        if self._gb_vec is None or self._gb_mat is None or not texts:
            return [[] for _ in texts]
        Q = self._gb_vec.transform(texts)
        n = len(texts)
        k = min(max(limit + 1, 5), self._gb_mat.shape[0])
        out: list[list[tuple[str, float]]] = [[] for _ in range(n)]
        bs = 1000
        for start in range(0, n, bs):
            S = (Q[start:start + bs] @ self._gb_mat.T).toarray()
            for r in range(S.shape[0]):
                row = S[r]
                top = np.argpartition(-row, k - 1)[:k]
                top = top[np.argsort(-row[top])]
                items = []
                for idx in top:
                    sim = float(row[idx])
                    if sim < min_sim:
                        break
                    kind, name, _ = self._gb_meta[int(idx)]
                    items.append((f"{kind}:{name}", sim))
                    if len(items) >= limit:
                        break
                out[start + r] = items
        return out

    def match_formulas(self, text: str, top_k: int = 40, prompt_limit: int = 3,
                       *, style: str | None = None) -> dict:
        if self._form_vec is None or self._form_mat is None or not text.strip():
            return {"scores": {}, "readable_formulas": []}
        sims = (self._form_vec.transform([text]) @ self._form_mat.T).toarray().ravel()
        k = min(max(top_k, 80 if style == "历代古方" else top_k), len(sims))
        if k <= 0:
            return {"scores": {}, "readable_formulas": []}
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        raw_scores: dict[str, float] = defaultdict(float)
        readable: list[dict] = []
        seen_names: set[str] = set()
        for rank_idx, idx in enumerate(top):
            sim = float(sims[idx])
            if sim < 0.05:
                break
            rec = self.formulas[int(idx)]
            herbs = rec["herbs"]
            jun = set(rec.get("jun_herbs", ()))
            chen = set(rec.get("chen_herbs", ()))
            if rank_idx < top_k:
                w = (sim ** 2.2) * (0.45 / math.sqrt(len(herbs)) + 0.55 / len(herbs))
                if rec["source"] in AUTHORITATIVE_SOURCES:
                    w *= 1.25
                for pos, h in enumerate(herbs):
                    if h in jun:
                        rw = 1.45
                    elif h in chen:
                        rw = 1.15
                    else:
                        rw = 1.0 if pos < 4 else 0.72
                    raw_scores[h] += w * rw
            # Style-gated authoritative formulas for LLM prompt grounding:
            # For classical ancient cases ("历代古方"), prefer classical books & famous-doctor cases
            # to prevent modern patent-medicine clichés (e.g., 感冒清热颗粒 / 牛黄解毒片) from polluting ancient prompts.
            if len(readable) < prompt_limit and sim >= 0.08:
                if style == "历代古方" and rec["source"] not in CLASSICAL_SOURCES:
                    continue
                nm = rec["name"] or rec["source"]
                if nm not in seen_names:
                    seen_names.add(nm)
                    item = {
                        "name": nm,
                        "source": SOURCE_LABELS.get(rec["source"], rec["source"]),
                        "sim": round(sim, 3),
                        "herbs": herbs[:9],
                        "indication": rec["indication"][:100],
                    }
                    if jun or chen:
                        jc = []
                        if jun:
                            jc.append(f"君:{'、'.join(rec['jun_herbs'][:4])}")
                        if chen:
                            jc.append(f"臣:{'、'.join(rec['chen_herbs'][:4])}")
                        item["jun_chen"] = "；".join(jc)
                    if rec.get("rationale"):
                        item["rationale"] = rec["rationale"][:120]
                    readable.append(item)
        mx = max(raw_scores.values(), default=0.0)
        norm_scores = (
            {h: round(v / mx, 5) for h, v in sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:60]}
            if mx > 0.0 else {}
        )
        return {"scores": norm_scores, "readable_formulas": readable}

    def match_monographs(self, text: str, limit: int = 30) -> dict[str, float]:
        if self._mono_vec is None or self._mono_mat is None or not text.strip():
            return {}
        sims = (self._mono_vec.transform([text]) @ self._mono_mat.T).toarray().ravel()
        k = min(limit, len(sims))
        if k <= 0:
            return {}
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        mx = float(sims[top[0]]) if len(top) else 0.0
        if mx <= 0.03:
            return {}
        return {
            self._mono_herbs[int(j)]: round(float(sims[j]) / mx, 5)
            for j in top
            if float(sims[j]) > 0.03
        }

    def pair_neighbors(self, herb: str) -> list[str]:
        return [h2 for h2, _ in self._pair_adj.get(herb, ())]

    def classical_pairs_for(self, herbs: list[str], limit: int = 4) -> list[str]:
        """Return authoritative external classical herb-pair ('对药配伍') explanations."""
        out: list[str] = []
        seen: set[tuple[str, str]] = set()
        herb_set = set(herbs)
        # First prefer pairs where both herbs appear in candidate list
        for h1 in herbs[:10]:
            for h2, desc in self._pair_adj.get(h1, ()):
                if h2 in herb_set:
                    key = (min(h1, h2), max(h1, h2))
                    if key not in seen:
                        seen.add(key)
                        out.append(f"{h1}配{h2}：{desc[:85]}" if desc else f"{h1}配{h2}")
                        if len(out) >= limit:
                            return out
        # Fill remaining with top anchor pairings
        for h1 in herbs[:4]:
            for h2, desc in self._pair_adj.get(h1, ())[:2]:
                key = (min(h1, h2), max(h1, h2))
                if key not in seen:
                    seen.add(key)
                    out.append(f"{h1}配{h2}：{desc[:85]}" if desc else f"{h1}配{h2}")
                    if len(out) >= limit:
                        return out
        return out
