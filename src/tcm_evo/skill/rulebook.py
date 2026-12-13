from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
from rank_bm25 import BM25Plus

from ..data.dataset import text_key
from ..io import digest, read_json, save_json

CLASSICAL_1CHAR = frozenset(
    "咳喘哮痰血汗热寒虚实痛肿泻痢呕吐惊风湿燥毒瘀气阴阳性火水饮脓哑久暴冷胀满闷烦渴悸淋疸厥痹痿疮痈疽癣痒斑疹翳聋崩带胎产乳疝痔疟痫狂郁"
    "便尿口咽喉鼻目耳舌苔脉头面胸胁腹腰膝肢手足筋骨皮肤肠胃肝脾肺肾心胆神眠寐倦乏食纳酒虫石经月妇儿老表里上下赤白黄黑青红紫滑涩数迟沉浮弦细弱秘结闭滞逆陷散聚积块核瘤瘘疔疖丹疥"
    "眩晕昏迷抽搐颤抖痉挛麻木酸软无力畏恶喜清浊粘黏干枯润脱漏滑遗精瘫痪"
)

TCM_SYNONYMS = (
    ("咳逆", "咳嗽"), ("呛咳", "咳嗽"), ("久咳", "咳嗽"),
    ("喘促", "气喘"), ("喘息", "气喘"), ("喘满", "气喘"), ("喘急", "气喘"),
    ("咯血", "咳血"), ("唾血", "咳血"),
    ("不寐", "失眠"), ("不得眠", "失眠"), ("不得卧", "失眠"),
    ("下利", "腹泻"), ("泄泻", "腹泻"), ("溏泄", "腹泻"), ("水泻", "腹泻"),
    ("怔忡", "心悸"), ("惊悸", "心悸"),
    ("目眩", "眩晕"), ("头眩", "眩晕"), ("晕眩", "眩晕"),
    ("咽嗌", "咽喉"), ("喉痹", "咽喉肿痛"), ("乳蛾", "咽喉肿痛"),
    ("大便不通", "便秘"), ("大便燥结", "便秘"), ("大便秘结", "便秘"),
    ("溺赤", "小便赤"), ("小便短赤", "小便赤"), ("癃闭", "小便不利"),
    ("不思饮食", "纳差"), ("不思食", "纳差"), ("食欲不振", "纳差"), ("食少", "纳差"),
    ("倦怠", "乏力"), ("神疲", "乏力"), ("肢倦", "乏力"),
    ("经闭", "闭经"), ("经水不利", "月经不调"), ("经水不调", "月经不调"),
    ("恶风", "恶寒"), ("畏寒", "恶寒"),
    ("烦热", "发热"), ("壮热", "发热"), ("潮热", "发热"),
    ("口燥", "口干"), ("咽干", "口干"),
    ("腹中痛", "腹痛"), ("心腹痛", "腹痛"), ("脘腹痛", "胃痛"),
    ("胸满", "胸闷"), ("胸痞", "胸闷"),
)

NEG_PAT = re.compile(r"(?:不得|不能|不思|不知|不欲|不甚|不|无|非|未|莫)([\u4e00-\u9fff]{1,3})")
GENERIC_ENVOY_HERBS = frozenset({"甘草", "生姜", "大枣", "红枣", "粳米", "蜂蜜"})


class TCMRuleBook:
    """Pure lightweight, seen-only symbolic TCM Skill RuleBook (ZERO Ridge, ZERO kernel, ZERO .npz).

    Accumulated STRICTLY from the exact revealed training cases seen during online streaming
    (`len == len(history.rows)`). Combines only 100% doctor-readable symbolic rules:
      1. Negation-guarded TCM-KG / GB/T 16751 symptom & chief-complaint-pair rules (support,
         inverse-length recall utility, lift, and read-only KG verification);
      2. Classical "对药" herb-pair conditional-probability + lift compatibility rules;
      3. NetworkX Louvain + 3-herb/2-herb Classical Formula Archetype Cards ("经典方骨原型卡")
         indexed via BM25Plus over TCM ontology cues;
      4. Online Good-vs-Bad contrastive pitfall overlay from `ContrastiveLedger`.

    ZERO Ridge regression, ZERO kernel matrices, ZERO neural networks, ZERO `.npz` binaries,
    ZERO raw training case storage. Compact human-readable UTF-8 JSON (~200-600 KB).
    """

    def __init__(self) -> None:
        self.fitted: bool = False
        self.n_train: int = 0
        self.train_hash: str = ""
        self._cid_set: set[str] = set()
        self._key_set: set[str] = set()
        self.base_q: dict[str, float] = {}
        self.herb_inv: dict[str, float] = {}
        self.rules: dict[str, dict] = {}
        self.pair_rules: dict[str, list[dict]] = {}
        self.archetypes: list[dict] = []
        self._bm25_arch: BM25Plus | None = None
        self._arch_term_sets: list[set[str]] = []
        self.chronic_avoid: list[str] = []
        self.signature: str = ""

    @staticmethod
    def extract_triggers(
        text: str, kb, gb_matches: list[tuple[str, float]] | None = None,
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Extract strictly read-only TCM-KG ontology cues, negation guards, synonyms, pairs, and GB syndromes."""
        neg_spans: set[str] = set()
        neg_terms: list[str] = []
        for m in NEG_PAT.finditer(text):
            full, body = m.group(0), m.group(1)
            if 2 <= len(full) <= 4:
                neg_terms.append(f"否:{full}")
            if body:
                neg_spans.add(body[0])

        if hasattr(kb, "match_kg_ontology"):
            raw_matched = kb.match_kg_ontology(text)
        elif hasattr(kb, "match_ontology_cues"):
            raw_matched = kb.match_ontology_cues(text)
        else:
            raw_matched = list(dict.fromkeys(kb.match_symptoms(text) + kb.match_cues(text)))

        matched = [t for t in raw_matched if not (len(t) == 1 and t in neg_spans)]
        syn_bridged: list[str] = []
        for src, dst in TCM_SYNONYMS:
            if src in text and dst not in matched and dst not in syn_bridged:
                syn_bridged.append(dst)
        cues = list(dict.fromkeys(matched + syn_bridged))

        style = kb.clinical_style(text) if hasattr(kb, "clinical_style") else "历代古方"
        terms = [style] + cues + neg_terms
        primary = [t for t in cues if len(t) >= 2][:8]
        pairs = [
            f"{min(primary[i], primary[j])}+{max(primary[i], primary[j])}"
            for i in range(len(primary))
            for j in range(i + 1, len(primary))
        ]
        style_pairs = [f"{style}+{t}" for t in primary[:8]]
        syns = [f"证:{c['syndrome']}" for c in kb.candidates(text, limit=3)]
        if gb_matches is None and getattr(kb, "external_kb", None) is not None:
            gb_matches = [(g["label"], float(g["score"])) for g in kb.external_kb.match_gb(text, limit=3)]
        for gbl, _ in (gb_matches or ()):
            syns.append(gbl)
        return cues, terms, pairs + style_pairs, syns

    def _rebuild_bm25(self) -> None:
        docs = [a["bm25_doc"] for a in self.archetypes if a.get("bm25_doc")]
        self._bm25_arch = BM25Plus(docs) if docs else None
        self._arch_term_sets = [set(a["bm25_doc"]) for a in self.archetypes if a.get("bm25_doc")]

    def _refresh_signature(self) -> None:
        self.signature = digest({
            "version": 5,
            "n_train": self.n_train,
            "train_hash": self.train_hash,
            "n_rules": len(self.rules),
            "n_pairs": len(self.pair_rules),
            "n_archetypes": len(self.archetypes),
            "chronic_avoid": self.chronic_avoid,
        })

    def fit(self, train_cases, kb, *, ledger=None) -> TCMRuleBook:
        """Fit pure symbolic frequency/lift/co-occurrence rules ONLY on revealed online stream cases."""
        cases = list(train_cases)
        if any(c.split != "train" for c in cases):
            raise ValueError("TCMRuleBook accepts only train cases")
        if len(cases) < 10:
            self.fitted = False
            self.signature = digest({"version": 5, "n_train": len(cases), "fitted": False})
            return self
        n = len(cases)
        self.n_train = n
        self._cid_set = {c.cid for c in cases}
        self._key_set = {text_key(c.text)[:16] for c in cases}
        self.train_hash = hashlib.sha256(",".join(sorted(self._cid_set)).encode("utf-8")).hexdigest()

        h_doc: Counter[str] = Counter()
        h_q: dict[str, float] = defaultdict(float)
        pair_co: dict[str, Counter[str]] = defaultdict(Counter)
        herb_to_cases: dict[str, set[int]] = defaultdict(set)
        for idx, c in enumerate(cases):
            gs = sorted(set(c.herbs))
            if not gs:
                continue
            inv = 1.0 / len(gs)
            for i, h1 in enumerate(gs):
                h_doc[h1] += 1
                h_q[h1] += inv
                herb_to_cases[h1].add(idx)
                for h2 in gs[i + 1:]:
                    pair_co[h1][h2] += 1
                    pair_co[h2][h1] += 1

        min_h = 3 if n >= 200 else 2
        herbs = [h for h, cnt in sorted(h_doc.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= min_h]
        if len(herbs) < 3:
            self.fitted = False
            self.signature = digest({"version": 5, "n_train": n, "fitted": False})
            return self
        herb_set = set(herbs)
        self.base_q = {h: round(h_q[h] / n, 6) for h in herbs}
        base_p = {h: h_doc[h] / n for h in herbs}
        gmean = sum(h_q[h] / h_doc[h] for h in herbs) / max(1, len(herbs))
        self.herb_inv = {h: round((h_q[h] + 5.0 * gmean) / (h_doc[h] + 5.0), 5) for h in herbs}

        ext_kb = getattr(kb, "external_kb", None)
        gb_batch = (
            ext_kb.batch_match_gb([c.text for c in cases], limit=3)
            if ext_kb is not None else [[] for _ in cases]
        )
        trig_n: Counter[str] = Counter()
        cue_df: Counter[str] = Counter()
        trig_q: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        trig_c: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        case_cues_list: list[list[str]] = []
        for idx, c in enumerate(cases):
            gs = [h for h in set(c.herbs) if h in herb_set]
            cues, terms, pairs, syns = self.extract_triggers(c.text, kb, gb_matches=gb_batch[idx])
            case_cues_list.append(cues)
            for cue in set(cues):
                cue_df[cue] += 1
            if not gs:
                continue
            inv = 1.0 / len(gs)
            for t in set(terms) | set(pairs) | set(syns):
                trig_n[t] += 1
                dq, dc = trig_q[t], trig_c[t]
                for h in gs:
                    dq[h] += inv
                    dc[h] += 1

        kg_s2h = getattr(kb, "kg_sym_herbs", {})
        sym_herbs = getattr(kb, "symptom_herbs", {})
        min_df = max(3, int(0.01 * n)) if n >= 200 else 2
        self.rules = {}
        for t, cnt in sorted(trig_n.items()):
            is_pair = "+" in t
            if cnt < (max(4, min_df) if is_pair else min_df):
                continue
            if not is_pair and t not in {"历代古方", "现代药典"} and cnt / n > 0.72:
                continue
            dq, dc = trig_q[t], trig_c[t]
            pos = []
            for h, qsum in dq.items():
                if dc[h] < 2:
                    continue
                qh = (qsum + 4.0 * self.base_q[h]) / (cnt + 4.0)
                ph = (dc[h] + 4.0 * base_p[h]) / (cnt + 4.0)
                lift = qh / max(1e-6, self.base_q[h])
                if lift >= 1.18 or ph >= 0.25:
                    kg_v = (h in kg_s2h.get(t, ())) or (h in sym_herbs.get(t, ()))
                    w = qh * (1.0 + 0.85 * math.log1p(max(0.0, lift - 1.0))) * (1.12 if kg_v else 1.0)
                    pos.append((w, ph, lift, kg_v, h))
            pos.sort(key=lambda x: (-x[0], x[4]))
            if not pos:
                continue
            neg = []
            if cnt >= 10:
                for h, bp in base_p.items():
                    if bp < 0.05:
                        continue
                    ph = (dc.get(h, 0) + 4.0 * bp) / (cnt + 4.0)
                    if ph < 0.55 * bp:
                        neg.append(((bp - ph) / bp, h))
                neg.sort(key=lambda x: (-x[0], x[1]))
            idf = math.log((n + 1.0) / (cnt + 1.0)) + 1.0
            self.rules[t] = {
                "trigger": t,
                "n_cases": int(cnt),
                "idf": round(idf, 4),
                "is_pair": is_pair,
                "core_herbs": [
                    {
                        "herb": h,
                        "weight": round(w, 5),
                        "support": round(ph, 3),
                        "lift": round(lf, 2),
                        "kg_verified": bool(kg_v),
                    }
                    for w, ph, lf, kg_v, h in pos[:6]
                ],
                "avoid_herbs": [
                    {"herb": h, "ratio": round(r, 3)}
                    for r, h in neg[:3]
                ],
            }

        # Classical "对药" herb-pair rules (transparent conditional probability + lift, ZERO SGD/Ridge)
        self.pair_rules = {}
        min_h_pair = 6 if n >= 200 else 3
        min_co = 4 if n >= 200 else 2
        for h1, nbrs in sorted(pair_co.items()):
            if h_doc[h1] < min_h_pair or h1 not in base_p:
                continue
            ranked = []
            for h2, co in nbrs.items():
                if co < min_co or h2 not in base_p:
                    continue
                conf = co / h_doc[h1]
                lift = conf / max(1e-6, base_p[h2])
                if lift >= 1.35 and conf >= 0.14:
                    ranked.append((conf * min(2.0, math.log1p(lift)), conf, lift, h2))
            ranked.sort(key=lambda x: (-x[0], x[3]))
            if ranked:
                self.pair_rules[h1] = [
                    {"herb": h2, "weight": round(w, 4), "conf": round(cf, 3), "lift": round(lf, 2)}
                    for w, cf, lf, h2 in ranked[:5]
                ]

        # Classical Formula Archetype Cards ("经典方骨原型卡", pure symbolic BM25)
        self.archetypes = self._build_formula_archetypes(
            cases, case_cues_list, h_doc, base_p, pair_co, herb_to_cases, cue_df, n
        )
        self._rebuild_bm25()

        self.chronic_avoid = []
        if ledger is not None and getattr(ledger, "n_cases", 0) >= 20:
            self.merge_contrastive_pitfalls(ledger, kb)

        self.fitted = True
        self._refresh_signature()
        return self

    def _build_formula_archetypes(
        self, cases, case_cues_list, h_doc, base_p, pair_co, herb_to_cases, cue_df, n: int
    ) -> list[dict]:
        min_h_graph = max(4, n // 200) if n >= 200 else 2
        min_co_graph = max(3, n // 250) if n >= 200 else 2
        g_herb = nx.Graph()
        pair_skels = []
        for h1, nbrs in sorted(pair_co.items()):
            if h_doc[h1] < min_h_graph or h1 not in base_p:
                continue
            for h2, co in sorted(nbrs.items()):
                if h1 >= h2 or co < min_co_graph or h2 not in base_p:
                    continue
                lift = (co * n) / (h_doc[h1] * max(1, h_doc[h2]))
                if lift >= 1.4:
                    g_herb.add_edge(h1, h2, weight=math.log(lift) * math.log1p(co))
                if lift >= 1.8:
                    pair_skels.append((math.log1p(lift) * math.sqrt(co), (h1, h2)))
        pair_skels.sort(key=lambda x: (-x[0], x[1]))

        min_h_tri = max(5, n // 150) if n >= 200 else 2
        min_co_tri = max(4, n // 200) if n >= 200 else 2
        tri_counts: Counter[tuple[str, str, str]] = Counter()
        for c in cases:
            hs = sorted(h for h in set(c.herbs) if h_doc[h] >= min_h_tri)[:14]
            for i in range(len(hs)):
                h1 = hs[i]
                for j in range(i + 1, len(hs)):
                    h2 = hs[j]
                    if pair_co[h1][h2] < min_co_tri:
                        continue
                    for k in range(j + 1, len(hs)):
                        h3 = hs[k]
                        if pair_co[h1][h3] >= min_co_tri and pair_co[h2][h3] >= min_co_tri:
                            tri_counts[(h1, h2, h3)] += 1
        min_tri = max(4, n // 200) if n >= 200 else 2
        tri_scored = []
        for (h1, h2, h3), cnt in sorted(tri_counts.items()):
            if cnt < min_tri:
                continue
            exp_cnt = (h_doc[h1] / n) * (h_doc[h2] / n) * (h_doc[h3] / n) * n
            lift3 = cnt / max(exp_cnt, 1e-4)
            if lift3 >= 2.0:
                tri_scored.append((math.log1p(lift3) * math.sqrt(cnt), (h1, h2, h3)))
        tri_scored.sort(key=lambda x: (-x[0], x[1]))

        skeletons: list[tuple[str, set[str]]] = [
            ("角药方骨", set(tri)) for _, tri in tri_scored[:45]
        ] + [
            ("对药方骨", set(pr)) for _, pr in pair_skels[:35]
        ]
        if g_herb.number_of_edges() >= 3:
            for res in (2.0, 4.0):
                for comm in nx.community.louvain_communities(g_herb, weight="weight", resolution=res, seed=42):
                    if len(comm) >= 3:
                        skeletons.append(("配伍社群", set(comm)))

        min_match = 4 if n >= 200 else 2
        archetypes: list[dict] = []
        seen_skels: set[tuple[str, ...]] = set()
        for kind, skel in skeletons:
            key = tuple(sorted(skel))
            if key in seen_skels:
                continue
            seen_skels.add(key)
            if len(skel) <= 3:
                matched_idx = set.intersection(*(herb_to_cases[h] for h in key))
            else:
                cnt_c: Counter[int] = Counter()
                for h in key:
                    for idx in herb_to_cases[h]:
                        cnt_c[idx] += 1
                matched_idx = {idx for idx, v in cnt_c.items() if v >= 3}
            if len(matched_idx) < min_match:
                continue
            n_m = len(matched_idx)
            sym_cnt: Counter[str] = Counter()
            h_cnt: Counter[str] = Counter()
            for idx in matched_idx:
                for t in case_cues_list[idx]:
                    sym_cnt[t] += 1
                for h in cases[idx].herbs:
                    h_cnt[h] += 1
            core = []
            for h, cnt in sorted(h_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:8]:
                if h not in base_p:
                    continue
                sup = cnt / n_m
                lift = sup / max(1e-4, base_p[h])
                if sup >= 0.20:
                    w = sup * (0.5 + 0.5 * math.log1p(lift))
                    core.append({"herb": h, "weight": round(w, 4), "support": round(sup, 3), "lift": round(lift, 2)})
            top_syms = []
            for t, cnt in sym_cnt.items():
                if cnt < 2:
                    continue
                tf = cnt / n_m
                idf = math.log((n + 1.0) / (cue_df[t] + 1.0)) + 1.0
                top_syms.append((tf * idf, t))
            top_syms.sort(key=lambda x: (-x[0], x[1]))
            bm25_doc = []
            for sc_v, t in top_syms[:12]:
                bm25_doc.extend([t] * max(1, min(3, int(round(sc_v * 2.0)))))
            if bm25_doc and core:
                archetypes.append({
                    "kind": kind,
                    "skeleton": list(key[:4]),
                    "n_cases": int(n_m),
                    "typical_cues": [t for _, t in top_syms[:6]],
                    "bm25_doc": bm25_doc[:24],
                    "core_herbs": core,
                })
        return archetypes

    def merge_contrastive_pitfalls(self, ledger, kb) -> None:
        """Integrate Good-vs-Bad chronic false positives from online contrastive evolution."""
        summary = ledger.global_contrast_summary(kb, top_k=10)
        self.chronic_avoid = [row["herb"] for row in summary.get("top_bad_top5_false_positives", [])[:8]]
        for sym, bad_map in getattr(ledger, "sym_bad", {}).items():
            rule = self.rules.get(sym)
            if not rule:
                continue
            sc = max(1, int(ledger.sym_cases.get(sym, 1)))
            if sc < 5:
                continue
            existing = {a["herb"] for a in rule["avoid_herbs"]}
            core_set = {c["herb"] for c in rule["core_herbs"][:5]}
            sg = ledger.sym_gold.get(sym, {})
            for h, fp in sorted(bad_map.items(), key=lambda x: (-x[1], x[0])):
                gc = sg.get(h, 0)
                if h not in existing and h not in core_set and fp >= 3 and fp >= max(3 * gc, gc + 2):
                    rule["avoid_herbs"].append({"herb": h, "ratio": round(min(0.95, fp / sc), 3)})
                    existing.add(h)
                    if len(rule["avoid_herbs"]) >= 6:
                        break
        self._refresh_signature()

    def assert_disjoint(self, eval_cases) -> None:
        if not self.fitted:
            return
        for c in eval_cases:
            tk = text_key(c.text)
            if c.cid in self._cid_set or tk in self._key_set or tk[:16] in self._key_set:
                raise ValueError(f"TCMRuleBook leaks evaluation case {c.cid}")

    def match(self, text: str, kb, *, max_rules_prompt: int = 10, limit: int = 40,
              ext_ctx: dict | None = None) -> dict:
        """Match pure symbolic seen-only TCM rules + BM25 Classical Formula Archetypes."""
        if not self.fitted or not text.strip():
            return {"scores": {}, "readable_rules": [], "traceable_evidence": [],
                    "archetypes": [], "classical_pairs": [], "avoid_herbs": []}
        gb_pairs = [(g["label"], float(g["score"])) for g in (ext_ctx or {}).get("gb_diagnosis", ())]
        cues, terms, pairs, syns = self.extract_triggers(text, kb, gb_matches=gb_pairs or None)
        matched = [self.rules[t] for t in (set(terms) | set(pairs) | set(syns)) if t in self.rules]
        matched.sort(key=lambda r: (-(1.5 if r["is_pair"] else 1.0) * r["idf"], -r["n_cases"], r["trigger"]))

        sc: dict[str, float] = defaultdict(float)
        pen: dict[str, float] = defaultdict(float)
        herb_reasons: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for card in matched:
            is_named = not card["trigger"].startswith(("元:", "历代古方", "现代药典"))
            mult = (1.5 if card["is_pair"] else 1.0) * (card["idf"] ** 0.9)
            for item in card["core_herbs"]:
                contrib = mult * item["weight"]
                sc[item["herb"]] += contrib
                if is_named:
                    herb_reasons[item["herb"]].append((contrib, card["trigger"]))
            for item in card["avoid_herbs"]:
                pen[item["herb"]] += 0.15 * mult * item["ratio"]

        if not sc:
            sc = defaultdict(float, self.base_q)
        mx = max(sc.values(), default=1e-6)
        denom = max(1.0, float(len(matched)))
        for h in list(sc):
            sc[h] = max(0.0, sc[h] / mx - 0.12 * pen.get(h, 0.0) / denom)

        anchors = sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:4]
        for h1, v1 in anchors:
            for item in self.pair_rules.get(h1, ()):
                sc[item["herb"]] += 0.12 * v1 * item["weight"]

        tag_fn = getattr(kb, "herb_property_tag", lambda h: h)
        readable_archetypes: list[dict] = []
        if self._bm25_arch is not None and cues and self.archetypes:
            cue_set = set(cues)
            raw_asc = self._bm25_arch.get_scores(cues)
            asc = [
                float(raw_asc[i]) if (i < len(self._arch_term_sets) and (cue_set & self._arch_term_sets[i])) else 0.0
                for i in range(len(self.archetypes))
            ]
            top_a = sorted(range(len(self.archetypes)), key=lambda i: (-asc[i], i))[:8]
            mx_a = max((asc[i] for i in top_a), default=0.0)
            if mx_a > 0.0:
                arch_sc: dict[str, float] = defaultdict(float)
                for rank_i, i in enumerate(top_a):
                    if asc[i] <= 0.0:
                        break
                    wt = (asc[i] / mx_a) ** 1.5
                    ac = self.archetypes[i]
                    for item in ac["core_herbs"]:
                        arch_sc[item["herb"]] += wt * float(item["weight"])
                        if rank_i < 3:
                            herb_reasons[item["herb"]].append((0.25 * wt, f"方骨:{'+'.join(ac['skeleton'][:3])}"))
                    if rank_i < 4:
                        readable_archetypes.append({
                            "类型": ac.get("kind", "经典方骨"),
                            "方骨": "、".join(ac["skeleton"]),
                            "典型主症": "、".join(ac["typical_cues"][:6]),
                            "核心骨干药": [
                                f"{tag_fn(x['herb'])}({int(round(x['support'] * 100))}%)"
                                for x in ac["core_herbs"][:7]
                            ],
                            "案例数": ac["n_cases"],
                        })
                if arch_sc:
                    mx_as = max(arch_sc.values())
                    for h, v in arch_sc.items():
                        sc[h] += 0.30 * (v / mx_as)

        for h in list(sc):
            sc[h] *= self.herb_inv.get(h, 0.15) ** 0.22

        mx2 = max(sc.values(), default=1e-6)
        scores = {
            h: round(v / mx2, 4)
            for h, v in sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:limit]
            if v / mx2 > 0.01
        }

        traceable_evidence = []
        for h, sv in list(scores.items())[:15]:
            rs = [r for _, r in sorted(herb_reasons.get(h, ()), key=lambda x: -x[0])][:2]
            h_inv = float(self.herb_inv.get(h, 0.14))
            role_hint = "专证高特异君药" if (h_inv >= 0.165 and h not in GENERIC_ENVOY_HERBS) else "核心骨干药"
            traceable_evidence.append({
                "herb": tag_fn(h),
                "skill_score": round(sv, 2),
                "role_hint": role_hint,
                "clinical_basis": "、".join(dict.fromkeys(rs))[:90] if rs else "流式高频骨干",
            })

        prompt_cards = [
            r for r in matched if not r["trigger"].startswith(("元:", "历代古方", "现代药典"))
        ][:max_rules_prompt]
        readable_rules = [
            {
                "trigger": r["trigger"],
                "evidence_cases": r["n_cases"],
                "core_herbs": [
                    f"{tag_fn(x['herb'])}(支持率{int(round(x['support'] * 100))}%,特异度{x['lift']}x"
                    f"{'·KG核验' if x.get('kg_verified') else ''})"
                    for x in r["core_herbs"][:6]
                ],
                "avoid_herbs": [x["herb"] for x in r["avoid_herbs"][:3]],
            }
            for r in prompt_cards
        ]
        classical_pairs = []
        for h1, _ in anchors[:4]:
            nbrs = [x["herb"] for x in self.pair_rules.get(h1, ())[:3]]
            if nbrs:
                classical_pairs.append(f"{h1} 常配 {'/'.join(nbrs)}")
        avoid_herbs = list(dict.fromkeys(
            [h for r in prompt_cards[:6] for h in [x["herb"] for x in r["avoid_herbs"][:2]]]
            + self.chronic_avoid[:4]
        ))[:8]
        return {
            "scores": scores,
            "readable_rules": readable_rules,
            "traceable_evidence": traceable_evidence,
            "archetypes": readable_archetypes,
            "classical_pairs": classical_pairs,
            "avoid_herbs": avoid_herbs,
        }

    def to_dict(self) -> dict:
        return {
            "version": 5,
            "fitted": self.fitted,
            "n_train": self.n_train,
            "train_hash": self.train_hash,
            "train_cids": sorted(self._cid_set),
            "train_keys": sorted(self._key_set),
            "base_q": self.base_q,
            "herb_inv": self.herb_inv,
            "rules": self.rules,
            "pair_rules": self.pair_rules,
            "archetypes": self.archetypes,
            "chronic_avoid": self.chronic_avoid,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TCMRuleBook:
        obj = cls()
        obj.fitted = bool(data.get("fitted", False))
        obj.n_train = int(data.get("n_train", 0))
        obj.train_hash = str(data.get("train_hash", ""))
        obj._cid_set = set(data.get("train_cids", []))
        obj._key_set = set(data.get("train_keys", []))
        obj.base_q = {k: float(v) for k, v in data.get("base_q", {}).items()}
        obj.herb_inv = {k: float(v) for k, v in data.get("herb_inv", {}).items()}
        obj.rules = dict(data.get("rules", {}))
        obj.pair_rules = dict(data.get("pair_rules", {}))
        obj.archetypes = list(data.get("archetypes", []))
        obj.chronic_avoid = list(data.get("chronic_avoid", []))
        obj.signature = str(data.get("signature", ""))
        obj._rebuild_bm25()
        if not obj.signature and obj.fitted:
            obj._refresh_signature()
        return obj

    def save(self, path: str | Path) -> None:
        save_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> TCMRuleBook:
        return cls.from_dict(read_json(Path(path)))


def synthesize_skill_evidence(
    text: str,
    kb,
    *,
    doctrine_cards: list = (),
    syndrome_scored: list = (),
    herb_rule_cards: list = (),
    ledger=None,
    ext_ctx: dict | None = None,
    rulebook_match: dict | None = None,
    limit: int = 30,
) -> tuple[dict[str, float], list[dict], list[str]]:
    """Synthesize a clean, 100% doctor-readable clinical evidence table from active pure-skill/KB sources.

    ZERO Ridge, ZERO kernel matrices, ZERO neural weights. Combines ONLY explicitly enabled sources:
      1. Online-evolved SkillGraph (syndrome cards + modifications + herb_rules + doctrine + ledger pairs);
      2. Read-only ExternalTCMKB v3 (authoritative formulas with canonical similarity gating + monographs + KG);
      3. Optional lightweight seen-only symbolic RuleBook (pure frequency/lift/BM25 archetypes).
    """
    tag_fn = getattr(kb, "herb_property_tag", lambda h: h)
    case_syms = set(kb.match_cues(text) if hasattr(kb, "match_cues") else kb.match_symptoms(text))

    # 1. Online-evolved SkillGraph evidence
    sg_sc: dict[str, float] = defaultdict(float)
    reasons: dict[str, list[tuple[float, str]]] = defaultdict(list)
    avoid_set: list[str] = []

    for ret_score, card in syndrome_scored:
        st = card.stats.get(str(card.version), {})
        delta = st.get("mean_delta_top5", 0.0) or st.get("mean_delta_s0", 0.0)
        ev_w = 0.65 + 0.35 * min(1.0, len(card.evidence) / 3.0)
        rel = max(0.15, float(ret_score)) * ev_w * (
            1.0 + max(-0.25, min(0.45, 2.0 * delta)) if st.get("uses", 0) >= 2 else 1.0
        )
        label = f"方证卡:{card.syndrome[:12]}" + (f"({card.formula[:8]})" if card.formula else "")
        for rk, h in enumerate(card.core_herbs):
            hw = float(card.herb_weights.get(h, 0.65))
            val = rel * (0.45 + 0.55 * hw) / (1.0 + 0.22 * rk)
            sg_sc[h] += val
            reasons[h].append((val, label))
        for mod in card.modifications:
            cond = mod.get("condition", "")
            if cond and (cond in text or any(s in cond for s in case_syms if len(s) >= 2)):
                for h in mod.get("add", []):
                    val = rel * 0.55
                    sg_sc[h] += val
                    reasons[h].append((val, f"加减[{cond[:8]}]"))
        if len(card.evidence) >= 2:
            avoid_set.extend(card.avoid_herbs[:3])

    if herb_rule_cards:
        h_norm = max(1.0, len(herb_rule_cards) ** 0.55)
        for card in herb_rule_cards:
            combo = 1.40 if len(card.trigger) >= 2 else 1.0
            t_lbl = f"药症卡:{'+'.join(card.trigger[:2])}"
            for rk, h in enumerate(card.core_herbs):
                hw = float(card.herb_weights.get(h, 0.50))
                val = (0.75 / h_norm) * combo * hw / (1.0 + 0.18 * rk)
                sg_sc[h] += val
                reasons[h].append((val, t_lbl))
            avoid_set.extend(card.avoid_herbs[:2])

    for card in doctrine_cards:
        for h in card.core_herbs:
            hw = float(card.herb_weights.get(h, 0.25))
            if h in sg_sc:
                sg_sc[h] += 0.12 * hw
        avoid_set.extend(card.avoid_herbs[:4])

    if ledger is not None and getattr(ledger, "n_cases", 0) >= 12 and sg_sc:
        top_a = [h for h, _ in sorted(sg_sc.items(), key=lambda x: (-x[1], x[0]))[:4]]
        for h in list(sg_sc):
            syn = sum(ledger.pair_affinity(a, h) for a in top_a if a != h) / max(1, len(top_a))
            if syn > 0.0:
                sg_sc[h] += 0.15 * syn

    mx_sg = max(sg_sc.values(), default=0.0)
    sg_norm = {h: v / mx_sg for h, v in sg_sc.items()} if mx_sg > 0.0 else {}

    # 2. Read-only ExternalTCMKB v3 authoritative formulas & monographs
    ext_f_sc = (ext_ctx or {}).get("formula_scores") or {}
    ext_m_sc = (ext_ctx or {}).get("monograph_scores") or {}
    top_ls = float((ext_ctx or {}).get("formula_top_lex_sim", 0.0))
    ext_f_by_h: dict[str, list[str]] = defaultdict(list)
    for fm in (ext_ctx or {}).get("readable_formulas", ()):
        for h in fm.get("herbs", ()):
            ext_f_by_h[h].append(fm["name"])
    ext_norm: dict[str, float] = {}
    if ext_f_sc or ext_m_sc:
        raw_e: dict[str, float] = defaultdict(float)
        for h, v in ext_f_sc.items():
            raw_e[h] += float(v)
        for h, v in ext_m_sc.items():
            raw_e[h] += 0.15 * float(v)
        mx_e = max(raw_e.values(), default=0.0)
        if mx_e > 0.0:
            ext_norm = {h: v / mx_e for h, v in raw_e.items()}
            for h, v in sorted(ext_norm.items(), key=lambda x: -x[1])[:15]:
                if ext_f_by_h.get(h):
                    reasons[h].append((0.65 * v, f"外部方库:{ext_f_by_h[h][0]}"))

    # 3. Optional lightweight seen-only symbolic RuleBook
    rb_sc = (rulebook_match or {}).get("scores") or {}
    if rulebook_match:
        avoid_set.extend(rulebook_match.get("avoid_herbs", ())[:4])
        for row in rulebook_match.get("traceable_evidence", ())[:12]:
            h_raw = str(row.get("herb", "")).split("(", 1)[0].strip()
            basis = str(row.get("clinical_basis", "")).strip()
            if h_raw and basis and basis != "流式高频骨干":
                reasons[h_raw].append((0.45 * float(row.get("skill_score", 0.5)), f"流式规则:{basis[:24]}"))

    # Combine active normalized components transparently with confidence-gated SkillGraph trust!
    # Never let weak single-case card matches drown out authoritative external canons or multi-case rules.
    syn_conf = max(
        (min(1.0, max(0.0, (float(sc) - 0.32) / 0.55)) * min(1.0, len(c.evidence) / 2.0) for sc, c in syndrome_scored),
        default=0.0,
    )
    hr_conf = min(1.0, 0.25 * len(herb_rule_cards) + 0.25 * sum(1 for c in herb_rule_cards if len(c.trigger) >= 2))
    sg_conf = max(syn_conf, 0.70 * hr_conf)

    comb: dict[str, float] = defaultdict(float)
    w_ext = (0.85 + 1.80 * max(0.0, top_ls - 0.45)) if ext_norm else 0.0
    w_rb = 0.55 if rb_sc else 0.0
    if sg_norm:
        w_sg = 1.00 if (not ext_norm and not rb_sc) else (0.75 * sg_conf)
    else:
        w_sg = 0.0
    for h in set(sg_norm) | set(ext_norm) | set(rb_sc):
        comb[h] = w_sg * sg_norm.get(h, 0.0) + w_ext * ext_norm.get(h, 0.0) + w_rb * float(rb_sc.get(h, 0.0))

    mx_c = max(comb.values(), default=0.0)
    if mx_c <= 0.0:
        return {}, [], list(dict.fromkeys(avoid_set))[:8]

    scores = {
        h: round(v / mx_c, 4)
        for h, v in sorted(comb.items(), key=lambda x: (-x[1], x[0]))[:limit]
        if v / mx_c > 0.02
    }
    n_led = max(1, getattr(ledger, "n_cases", 0)) if ledger is not None else 0
    traceable_table = []
    for h, sv in list(scores.items())[:15]:
        rs = [r for _, r in sorted(reasons.get(h, ()), key=lambda x: -x[0])]
        clean_r = list(dict.fromkeys(rs))[:3]
        # Specificity hint from seen-only ledger inverse length (no full-train stats!)
        h_inv = 0.14
        if n_led >= 15 and ledger.gold_counts.get(h, 0) >= 2:
            h_inv = float(ledger.gold_r5_weight.get(h, 0.0)) / max(1, ledger.gold_counts.get(h, 1))
        role_hint = "专证高特异君药" if (h_inv >= 0.165 and h not in GENERIC_ENVOY_HERBS) else "核心骨干药"
        traceable_table.append({
            "herb": tag_fn(h),
            "skill_score": round(sv, 2),
            "role_hint": role_hint,
            "clinical_basis": "、".join(clean_r)[:95] if clean_r else "多源辨证共识",
        })
    return scores, traceable_table, list(dict.fromkeys(avoid_set))[:8]
