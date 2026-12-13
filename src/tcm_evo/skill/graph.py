from __future__ import annotations

import copy
import math
from itertools import combinations
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from ..io import read_json, save_json
from ..types import GraphEdge, SkillCard

KINDS = {"differential", "parallel", "parent_child"}
COLD_CUES = frozenset({
    "风寒", "外寒", "寒饮", "风冷", "恶寒", "畏寒", "虚寒", "冷痛", "冷汗", "厥冷", "寒疝", "温肺", "散寒", "温阳",
})
HEAT_CUES = frozenset({
    "风热", "肺热", "痰热", "壮热", "身热", "内热", "实热", "虚热", "骨蒸", "潮热", "盗汗",
    "热毒", "火毒", "痈肿", "咯血", "吐血", "衄血", "清热", "泻火", "凉血", "口渴", "烦渴", "痧麻",
})
SPECIALTY_GROUPS = (
    frozenset({"产后", "恶露", "血晕"}),
    frozenset({"妊娠", "胎动", "胎气", "安胎"}),
    frozenset({"外伤", "跌打", "金疮", "打扑", "折伤"}),
    frozenset({"疮疡", "痈肿", "肿毒", "瘰疬", "乳痈", "疥", "癣", "痔"}),
    frozenset({"目赤", "目昏", "青盲", "翳"}),
    frozenset({"慢惊", "急惊", "惊风", "疳积", "痘疹", "麻疹", "痧麻"}),
    frozenset({"肺痈", "吐脓", "脓血", "腥臭", "咳吐脓"}),
    frozenset({"咳血", "咯血", "吐血", "唾血", "衄血", "痰中带血"}),
)
MODERN_STYLE_CUES = frozenset({
    "用于", "支气管炎", "肺炎", "哮喘", "慢性胃炎", "慢性肾炎", "高血压", "糖尿病",
    "中成药", "现代药典", "胶囊", "颗粒", "口服液", "糖浆", "片剂", "放化疗", "肿瘤",
})
PATHOGENESIS_CORES = (
    "风寒", "风热", "风温", "痰热", "痰湿", "痰浊", "痰火", "寒痰", "燥痰",
    "寒饮", "水饮", "支饮", "悬饮", "肺热", "肺虚", "气虚", "阴虚", "阳虚",
    "脾虚", "肾虚", "血瘀", "气滞", "热毒", "肺痈", "肝郁", "湿热", "外寒内饮",
)


class ContrastiveLedger:
    """Online aggregate Good-vs-Bad contrastive statistics from revealed training cases only."""

    def __init__(self, data: dict | None = None):
        d = copy.deepcopy(data) if data else {}
        self.n_cases: int = int(d.get("n_cases", 0))
        self.gold_counts: dict[str, int] = dict(d.get("gold_counts", {}))
        self.gold_r5_weight: dict[str, float] = dict(d.get("gold_r5_weight", {}))
        self.good_top5_counts: dict[str, int] = dict(d.get("good_top5_counts", {}))
        self.bad_top5_counts: dict[str, int] = dict(d.get("bad_top5_counts", {}))
        self.missed_gold_counts: dict[str, int] = dict(d.get("missed_gold_counts", {}))
        self.sym_cases: dict[str, int] = dict(d.get("sym_cases", {}))
        self.sym_gold: dict[str, dict[str, int]] = {k: dict(v) for k, v in d.get("sym_gold", {}).items()}
        self.sym_r5: dict[str, dict[str, float]] = {k: dict(v) for k, v in d.get("sym_r5", {}).items()}
        self.sym_bad: dict[str, dict[str, int]] = {k: dict(v) for k, v in d.get("sym_bad", {}).items()}
        self.pair_sym_cases: dict[str, int] = dict(d.get("pair_sym_cases", {}))
        self.pair_sym_gold: dict[str, dict[str, int]] = {k: dict(v) for k, v in d.get("pair_sym_gold", {}).items()}
        self.pair_gold: dict[str, int] = dict(d.get("pair_gold", {}))
        self.gold_len_sum: int = int(d.get("gold_len_sum", 0))
        self.good_len_sum: int = int(d.get("good_len_sum", 0))
        self.good_n: int = int(d.get("good_n", 0))
        self.bad_len_sum: int = int(d.get("bad_len_sum", 0))
        self.bad_n: int = int(d.get("bad_n", 0))

    def to_dict(self) -> dict:
        # Keep top pairs bounded so checkpoint JSON stays compact and fast across 500-1000 case streams.
        top_pairs = dict(sorted(self.pair_gold.items(), key=lambda x: (-x[1], x[0]))[:1500])
        top_psym = [k for k, _ in sorted(self.pair_sym_cases.items(), key=lambda x: (-x[1], x[0]))[:1000]]
        return {
            "n_cases": self.n_cases,
            "gold_counts": dict(sorted(self.gold_counts.items())),
            "gold_r5_weight": {k: round(v, 4) for k, v in sorted(self.gold_r5_weight.items())},
            "good_top5_counts": dict(sorted(self.good_top5_counts.items())),
            "bad_top5_counts": dict(sorted(self.bad_top5_counts.items())),
            "missed_gold_counts": dict(sorted(self.missed_gold_counts.items())),
            "sym_cases": dict(sorted(self.sym_cases.items())),
            "sym_gold": {k: dict(sorted(v.items())) for k, v in sorted(self.sym_gold.items())},
            "sym_r5": {k: {hk: round(hv, 4) for hk, hv in sorted(v.items())} for k, v in sorted(self.sym_r5.items())},
            "sym_bad": {k: dict(sorted(v.items())) for k, v in sorted(self.sym_bad.items())},
            "pair_sym_cases": {k: self.pair_sym_cases[k] for k in sorted(top_psym)},
            "pair_sym_gold": {k: dict(sorted(self.pair_sym_gold.get(k, {}).items())) for k in sorted(top_psym)},
            "pair_gold": top_pairs,
            "gold_len_sum": self.gold_len_sum,
            "good_len_sum": self.good_len_sum,
            "good_n": self.good_n,
            "bad_len_sum": self.bad_len_sum,
            "bad_n": self.bad_n,
        }

    def update(self, text: str, gold: list[str], good_rx: list[list[str]], bad_rx: list[list[str]], kb,
               *, split: str = "train") -> None:
        if split != "train":
            raise ValueError("ContrastiveLedger accepts only train cases")
        gold_set = set(gold)
        if not gold_set:
            return
        self.n_cases += 1
        self.gold_len_sum += len(gold_set)
        inv_g = 1.0 / len(gold_set)
        for h in gold_set:
            self.gold_counts[h] = self.gold_counts.get(h, 0) + 1
            self.gold_r5_weight[h] = self.gold_r5_weight.get(h, 0.0) + inv_g
        for a, b in combinations(sorted(gold_set), 2):
            key = f"{a}|{b}"
            self.pair_gold[key] = self.pair_gold.get(key, 0) + 1
        good_top5 = set()
        for rx in good_rx:
            self.good_len_sum += len(set(rx))
            self.good_n += 1
            for h in list(dict.fromkeys(rx))[:5]:
                good_top5.add(h)
                self.good_top5_counts[h] = self.good_top5_counts.get(h, 0) + 1
        bad_fps = set()
        for rx in bad_rx:
            self.bad_len_sum += len(set(rx))
            self.bad_n += 1
            for h in list(dict.fromkeys(rx))[:5]:
                if h not in gold_set:
                    bad_fps.add(h)
                    self.bad_top5_counts[h] = self.bad_top5_counts.get(h, 0) + 1
        for h in gold_set - good_top5:
            self.missed_gold_counts[h] = self.missed_gold_counts.get(h, 0) + 1
        syms = kb.match_cues(text) if hasattr(kb, "match_cues") else [s for s in kb.match_symptoms(text) if len(s) >= 2]
        for s in syms:
            self.sym_cases[s] = self.sym_cases.get(s, 0) + 1
            sg = self.sym_gold.setdefault(s, {})
            sr = self.sym_r5.setdefault(s, {})
            sb = self.sym_bad.setdefault(s, {})
            for h in gold_set:
                sg[h] = sg.get(h, 0) + 1
                sr[h] = sr.get(h, 0.0) + inv_g
            for h in bad_fps:
                sb[h] = sb.get(h, 0) + 1
        # Track 2-cue combinatorial patterns (e.g., 咳嗽+风寒, 咳嗽+吐血, 气喘+浮肿).
        for s1, s2 in combinations(sorted(set(syms[:8])), 2):
            pkey = f"{s1}+{s2}"
            self.pair_sym_cases[pkey] = self.pair_sym_cases.get(pkey, 0) + 1
            psg = self.pair_sym_gold.setdefault(pkey, {})
            for h in gold_set:
                psg[h] = psg.get(h, 0) + 1

    def global_contrast_summary(self, kb, top_k: int = 12) -> dict:
        n = max(1, self.n_cases)
        top_gold = [
            {"herb": h, "rate": round(c / n, 3), "count": c,
             "r5_impact": round(self.gold_r5_weight.get(h, 0.0) / n, 4),
             "categories": sorted(kb.categories.get(h, ()))[:2]}
            for h, c in sorted(self.gold_counts.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        ]
        top_missed = [
            {"herb": h, "missed": c, "gold_count": self.gold_counts.get(h, 0),
             "categories": sorted(kb.categories.get(h, ()))[:2]}
            for h, c in sorted(self.missed_gold_counts.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            if c >= 2
        ]
        # Herbs heavily over-predicted in Bad Top-5 relative to low actual Gold rate (true modern clichés).
        # Never ban classical or specialty herbs that appear in >= 3.5% of Gold prescriptions!
        bad_ranked = []
        min_fp = 2 if n < 20 else max(4, int(0.05 * n))
        for h, fp in self.bad_top5_counts.items():
            gc = self.gold_counts.get(h, 0)
            gold_rate = gc / n
            if fp >= min_fp and gold_rate < 0.035 and fp >= max(3.5 * gc, gc + 3):
                bad_ranked.append((fp - gc, fp / max(1, fp + gc), h, fp, gc))
        bad_ranked.sort(key=lambda x: (-x[0], -x[1], x[2]))
        top_bad_fp = [
            {"herb": h, "bad_top5_fp": fp, "gold_count": gc, "fp_ratio": round(ratio, 3)}
            for _, ratio, h, fp, gc in bad_ranked[:top_k]
        ]
        # Herbs that ARE legitimate classical herbs (gold_rate >= 3.5%) yet chronically over-predicted
        # in Bad Top-5 (e.g. modern LLM overusing 白芍 instead of 赤芍): caution only, NOT hard avoid_herbs.
        overused = []
        for h, fp in self.bad_top5_counts.items():
            gc = self.gold_counts.get(h, 0)
            if fp >= max(4, int(0.06 * n)) and gc / n >= 0.035 and fp >= 1.6 * gc:
                overused.append((fp - gc, h, fp, gc))
        overused.sort(key=lambda x: (-x[0], x[1]))
        top_overused = [{"herb": h, "bad_top5_fp": fp, "gold_count": gc} for _, h, fp, gc in overused[:8]]
        pairs = []
        for key, cnt in sorted(self.pair_gold.items(), key=lambda x: (-x[1], x[0]))[:30]:
            if cnt < 3:
                continue
            a, b = key.split("|", 1)
            pa, pb = self.gold_counts.get(a, 1) / n, self.gold_counts.get(b, 1) / n
            lift = (cnt / n) / max(1e-6, pa * pb)
            if lift >= 1.2:
                pairs.append({"pair": [a, b], "count": cnt, "lift": round(lift, 2)})
        return {
            "n_cases": self.n_cases,
            "avg_gold_len": round(self.gold_len_sum / n, 1),
            "avg_good_len": round(self.good_len_sum / max(1, self.good_n), 1),
            "avg_bad_len": round(self.bad_len_sum / max(1, self.bad_n), 1),
            "top_gold_herbs": top_gold,
            "top_missed_gold_top5": top_missed,
            "top_bad_top5_false_positives": top_bad_fp,
            "top_overused_in_bad": top_overused,
            "top_herb_pairs": pairs[:12],
        }

    def pair_affinity(self, anchor: str, candidate: str) -> float:
        if anchor == candidate or self.n_cases < 8:
            return 0.0
        ca = self.gold_counts.get(anchor, 0)
        cb = self.gold_counts.get(candidate, 0)
        if ca < 3 or cb < 3:
            return 0.0
        a, b = sorted((anchor, candidate))
        co = self.pair_gold.get(f"{a}|{b}", 0)
        min_co = 2 if self.n_cases < 30 else 3
        if co < min_co:
            return 0.0
        cond = co / ca
        if self.n_cases >= 20:
            lift = (co / self.n_cases) / max(1e-6, (ca / self.n_cases) * (cb / self.n_cases))
            if lift < 0.95:
                return 0.0
            return min(1.0, cond * (0.70 + 0.30 * min(lift, 2.5) / 2.5))
        return cond

    def symptom_contrast_candidates(self, kb, *, min_cases: int = 4, min_support: int = 3,
                                    limit: int = 32, max_cue_rate: float = 0.35,
                                    min_prec: float = 0.22, min_lift: float = 1.35,
                                    max_herbs: int = 6, strict_lift: bool = False) -> list[dict]:
        n = max(1, self.n_cases)
        candidates = []
        # 1. Single discriminating cues (skip overly generic block-wide terms when n >= 25).
        for sym, sc in sorted(self.sym_cases.items(), key=lambda x: (-x[1], x[0])):
            if sc < min_cases:
                continue
            if n >= 25 and (sc / n) > max_cue_rate:
                continue
            sg = self.sym_gold.get(sym, {})
            sr = self.sym_r5.get(sym, {})
            sb = self.sym_bad.get(sym, {})
            direct_kb = kb.symptom_herbs.get(sym, frozenset())
            herbs_scored = []
            for h, cnt in sg.items():
                if cnt < min_support:
                    continue
                prec = cnt / sc
                base = self.gold_counts.get(h, 1) / n
                lift = prec / max(1e-6, base)
                r5_imp = sr.get(h, 0.0) / sc
                lift_ok = (lift >= min_lift) if strict_lift else (
                    lift >= min_lift or (prec >= max(0.45, min_prec) and lift >= 1.15)
                )
                if prec >= min_prec and lift_ok:
                    strength = round(prec * (0.55 + 0.45 * min(lift, 3.0)) + 0.6 * r5_imp, 3)
                    herbs_scored.append({
                        "herb": h, "count": cnt, "precision": round(prec, 3),
                        "lift": round(lift, 2), "r5_impact": round(r5_imp, 3),
                        "kb_supported": h in direct_kb, "weight": strength,
                    })
            herbs_scored.sort(key=lambda x: (-x["weight"], -x["precision"], x["herb"]))
            if len(herbs_scored) < 2:
                continue
            avoid = [
                h for h, fp in sorted(sb.items(), key=lambda x: (-x[1], x[0]))
                if fp >= max(4, int(0.05 * sc)) and sg.get(h, 0) / sc < 0.05
                and self.gold_counts.get(h, 0) / n < 0.035
                and fp >= max(3.5 * sg.get(h, 0), 4)
            ][:4]
            candidates.append({
                "symptom": sym, "triggers": [sym], "n_cases": sc,
                "recommended": herbs_scored[:max_herbs],
                "avoid_herbs": avoid,
                "syndromes": sorted(kb.symptom_syndromes.get(sym, ()))[:4],
            })
        # 2. High-specificity 2-cue combinations (e.g., 咳嗽+风寒, 咳嗽+呕吐, 咳嗽+吐血).
        pair_min_prec = max(0.28, min_prec + 0.05)
        pair_min_lift = max(1.45, min_lift + 0.10)
        for pkey, sc in sorted(self.pair_sym_cases.items(), key=lambda x: (-x[1], x[0])):
            if sc < max(min_cases, 4):
                continue
            s1, s2 = pkey.split("+", 1)
            if n >= 25 and (sc / n) > min(0.25, max_cue_rate):
                continue
            # In strict mode, never pair a block-wide generic cue (> max_cue_rate) to inflate 2-cue priority.
            if strict_lift and n >= 25 and (
                self.sym_cases.get(s1, 0) / n > max_cue_rate
                or self.sym_cases.get(s2, 0) / n > max_cue_rate
            ):
                continue
            sg = self.pair_sym_gold.get(pkey, {})
            herbs_scored = []
            for h, cnt in sg.items():
                if cnt < max(min_support, 3):
                    continue
                prec = cnt / sc
                base = self.gold_counts.get(h, 1) / n
                lift = prec / max(1e-6, base)
                if prec >= pair_min_prec and lift >= pair_min_lift:
                    strength = round(prec * (0.60 + 0.40 * min(lift, 3.5)), 3)
                    herbs_scored.append({
                        "herb": h, "count": cnt, "precision": round(prec, 3),
                        "lift": round(lift, 2), "r5_impact": 0.0,
                        "kb_supported": h in (kb.symptom_herbs.get(s1, frozenset()) | kb.symptom_herbs.get(s2, frozenset())),
                        "weight": strength,
                    })
            herbs_scored.sort(key=lambda x: (-x["weight"], -x["precision"], x["herb"]))
            if len(herbs_scored) >= 2:
                candidates.append({
                    "symptom": pkey, "triggers": [s1, s2], "n_cases": sc,
                    "recommended": herbs_scored[:max_herbs],
                    "avoid_herbs": [],
                    "syndromes": [],
                })
        candidates.sort(key=lambda x: (-len(x["triggers"]), -x["n_cases"], x["symptom"]))
        return candidates[:limit]


class SkillGraph:
    def __init__(self, cards: list[SkillCard] = (), next_id: int = 1,
                 ledger: ContrastiveLedger | None = None):
        self.cards = {card.sid: copy.deepcopy(card) for card in cards}
        if len(self.cards) != len(cards):
            raise ValueError("duplicate skill IDs")
        self.next_id = next_id
        self.ledger = copy.deepcopy(ledger) if ledger is not None else ContrastiveLedger()
        self._sem_cache: dict[tuple[str, int], object] = {}

    def to_dict(self) -> dict:
        out = {"next_id": self.next_id,
               "cards": [self.cards[sid].to_dict() for sid in sorted(self.cards)]}
        if self.ledger.n_cases > 0:
            out["ledger"] = self.ledger.to_dict()
        return out

    @classmethod
    def from_dict(cls, value: dict) -> SkillGraph:
        ledger = ContrastiveLedger(value.get("ledger")) if value.get("ledger") else ContrastiveLedger()
        return cls([SkillCard.from_dict(card) for card in value.get("cards", [])],
                   value.get("next_id", 1), ledger=ledger)

    @classmethod
    def load(cls, path: str | Path) -> SkillGraph:
        return cls.from_dict(read_json(path))

    def save(self, path: str | Path) -> None:
        save_json(path, self.to_dict())

    def add(self, card: SkillCard, *, split: str = "train") -> SkillCard:
        if split != "train":
            raise ValueError("only training cases may update skills")
        card = copy.deepcopy(card)
        while f"K{self.next_id:05d}" in self.cards:
            self.next_id += 1
        card.sid = f"K{self.next_id:05d}"
        self.next_id += 1
        card.version, card.history, card.stats, card.links = 1, [], {}, []
        card.status = "active"
        self.cards[card.sid] = card
        return card

    def revise(self, sid: str, replacement: SkillCard, *, split: str = "train") -> SkillCard:
        if split != "train":
            raise ValueError("only training cases may update skills")
        old = self.cards[sid]
        snapshot = {"body": old.body(), "version": old.version, "status": old.status}
        new = copy.deepcopy(replacement)
        new.sid = sid
        new.version = max([old.version, *(int(v) for v in old.stats)] +
                          [h["version"] for h in old.history]) + 1
        new.history = copy.deepcopy(old.history) + [snapshot]
        new.stats, new.links = copy.deepcopy(old.stats), copy.deepcopy(old.links)
        new.status = "active"
        self.cards[sid] = new
        return new

    def link(self, source: str, target: str, kind: str, evidence: list[str], boundary: str = "") -> None:
        if source == target:
            return
        if kind not in KINDS or source not in self.cards or target not in self.cards:
            raise ValueError("invalid graph edge")
        if kind == "differential" and not boundary:
            raise ValueError("differential edge requires an observable boundary")
        pairs = [(source, target), (target, source)] if kind != "parent_child" else [(source, target)]
        for a, b in pairs:
            existing = next((e for e in self.cards[a].links if e.target == b and e.kind == kind), None)
            if existing:
                existing.evidence = sorted(set(existing.evidence) | set(evidence))
                if boundary:
                    existing.boundary = boundary
            else:
                self.cards[a].links.append(GraphEdge(a, b, kind, sorted(set(evidence)), boundary))
            self.cards[a].links.sort(key=lambda e: (e.kind, e.target))

    def record(self, sid: str, version: int, f1: float, baseline: float, *, protected: bool = False,
               p5: float = 0.0, r5: float = 0.0, base_p5: float = 0.0, base_r5: float = 0.0) -> None:
        card = self.cards[sid]
        stats = card.stats.setdefault(str(version), {"uses": 0, "f1_sum": 0.0,
            "delta_s0_sum": 0.0, "mean_f1": 0.0, "mean_delta_s0": 0.0, "protected": 0,
            "p5_sum": 0.0, "r5_sum": 0.0, "delta_top5_sum": 0.0,
            "mean_p5": 0.0, "mean_r5": 0.0, "mean_delta_top5": 0.0})
        if protected:
            stats["protected"] += 1
            return
        stats["uses"] += 1
        stats["f1_sum"] += f1
        stats["delta_s0_sum"] += f1 - baseline
        stats["mean_f1"] = stats["f1_sum"] / stats["uses"]
        stats["mean_delta_s0"] = stats["delta_s0_sum"] / stats["uses"]
        top5_delta = (0.45 * p5 + 0.55 * r5) - (0.45 * base_p5 + 0.55 * base_r5)
        stats["p5_sum"] = stats.get("p5_sum", 0.0) + p5
        stats["r5_sum"] = stats.get("r5_sum", 0.0) + r5
        stats["delta_top5_sum"] = stats.get("delta_top5_sum", 0.0) + top5_delta
        stats["mean_p5"] = stats["p5_sum"] / stats["uses"]
        stats["mean_r5"] = stats["r5_sum"] / stats["uses"]
        stats["mean_delta_top5"] = stats["delta_top5_sum"] / stats["uses"]

    def merge(self, target: str, replacement: SkillCard, sources: list[str], evidence: list[str]) -> SkillCard:
        if not sources or target in sources or any(sid not in self.cards for sid in sources):
            raise ValueError("invalid merge sources")
        before = {(sid, edge.target, edge.kind): edge.to_dict()
                  for sid, card in self.cards.items() for edge in card.links}
        statuses = {sid: self.cards[sid].status for sid in sources}
        saved = self.revise(target, replacement)
        for sid in sorted(set(sources)):
            for edge in list(self.cards[sid].links):
                if edge.target != target and edge.target not in sources:
                    self.link(target, edge.target, edge.kind, edge.evidence, edge.boundary)
            self.cards[sid].status = "merged"
            self.link(target, sid, "parent_child", evidence)
        after = {(sid, edge.target, edge.kind): edge.to_dict()
                 for sid, card in self.cards.items() for edge in card.links}
        saved.history[-1]["merge_state"] = {
            "statuses": statuses, "added_edges": sorted(after.keys() - before.keys()),
            "updated_edges": [before[key] for key in sorted(before.keys() & after.keys())
                              if before[key] != after[key]],
        }
        return saved

    @staticmethod
    def _version_metrics(card: SkillCard, version: int) -> tuple[int, float, float]:
        st = card.stats.get(str(version), {})
        uses = int(st.get("uses", 0))
        if uses <= 0:
            return 0, 0.0, 0.0
        return uses, float(st.get("mean_delta_s0", 0.0)), float(st.get("mean_delta_top5", 0.0))

    @staticmethod
    def _effective_card_utility(card: SkillCard) -> tuple[int, float, float]:
        """Current version utility if >=2 uses, else cumulative across versions (prevents revision amnesia)."""
        cur = card.stats.get(str(card.version), {})
        if int(cur.get("uses", 0)) >= 2:
            return (
                int(cur["uses"]),
                float(cur.get("mean_delta_s0", 0.0)),
                float(cur.get("mean_delta_top5", 0.0)),
            )
        tot_u, df1_sum, dt5_sum = 0, 0.0, 0.0
        for st in card.stats.values():
            u = int(st.get("uses", 0))
            if u <= 0:
                continue
            tot_u += u
            df1_sum += float(st.get("delta_s0_sum", 0.0))
            dt5_sum += float(st.get("delta_top5_sum", 0.0))
        if tot_u <= 0:
            return 0, 0.0, 0.0
        return tot_u, df1_sum / tot_u, dt5_sum / tot_u

    @staticmethod
    def _is_failing_metrics(uses: int, df1: float, dt5: float, min_uses: int, delta: float) -> bool:
        return uses >= min_uses and (df1 < delta or dt5 < delta)

    def _failing_revision_tail(self, card: SkillCard, min_uses: int, delta: float) -> tuple[bool, set[int]]:
        """Detect both single-version and cross-version cumulative drift (eliminates version-reset immunity)."""
        cur_u, cur_df1, cur_dt5 = self._version_metrics(card, card.version)
        if self._is_failing_metrics(cur_u, cur_df1, cur_dt5, min_uses, delta):
            return True, {card.version}
        # Accumulate backwards across contiguous non-positive / unverified recent versions.
        versions = [card.version] + [int(h["version"]) for h in reversed(card.history)]
        tail_versions: set[int] = set()
        tot_u, df1_sum, dt5_sum = 0, 0.0, 0.0
        for v in versions:
            st = card.stats.get(str(v), {})
            u = int(st.get("uses", 0))
            if u > 0:
                v_df1 = float(st.get("mean_delta_s0", 0.0))
                v_dt5 = float(st.get("mean_delta_top5", 0.0))
                if v != card.version and v_df1 >= 0.0 and v_dt5 >= 0.0:
                    break
                tot_u += u
                df1_sum += float(st.get("delta_s0_sum", 0.0))
                dt5_sum += float(st.get("delta_top5_sum", 0.0))
            tail_versions.add(v)
            if tot_u >= min_uses:
                if (df1_sum / tot_u) < delta or (dt5_sum / tot_u) < delta:
                    return True, tail_versions
        return False, set()

    def stop_loss(self, min_uses: int = 5, delta: float = -0.02) -> list[dict]:
        events = []
        for sid in sorted(self.cards):
            card = self.cards[sid]
            if card.kind != "syndrome" or card.status != "active":
                continue
            failed, bad_tail = self._failing_revision_tail(card, min_uses, delta)
            if not failed:
                continue
            failed_version = card.version
            while card.history:
                previous = card.history.pop()
                # A version rollback must undo its merge side effects, not just its text.
                merge_state = previous.get("merge_state", {})
                for source, status in merge_state.get("statuses", {}).items():
                    self.cards[source].status = status
                for source, target, kind in merge_state.get("added_edges", []):
                    self.cards[source].links = [edge for edge in self.cards[source].links
                                               if (edge.target, edge.kind) != (target, kind)]
                for old_edge in merge_state.get("updated_edges", []):
                    owner = self.cards[old_edge["source"]]
                    owner.links = [edge for edge in owner.links
                                   if (edge.target, edge.kind) != (old_edge["target"], old_edge["kind"])]
                    owner.links.append(GraphEdge.from_dict(old_edge))
                    owner.links.sort(key=lambda edge: (edge.kind, edge.target))
                prev_v = int(previous["version"])
                hu, hdf1, hdt5 = self._version_metrics(card, prev_v)
                if self._is_failing_metrics(hu, hdf1, hdt5, min_uses, delta):
                    continue
                if prev_v in bad_tail and hu > 0 and (hdf1 < delta or hdt5 < delta):
                    continue
                for name, value in previous["body"].items():
                    setattr(card, name, copy.deepcopy(value))
                card.version, card.status = previous["version"], previous["status"]
                break
            else:
                card.status = "suspended"
            events.append({"sid": sid, "failed_version": failed_version,
                           "restored_version": card.version, "status": card.status})
        return events

    def retrieve_doctrine(self, exclude_cid: str | None = None) -> list[SkillCard]:
        cards = [copy.deepcopy(self.cards[sid]) for sid in sorted(self.cards)
                 if self.cards[sid].status == "active" and self.cards[sid].kind == "doctrine"
                 and (exclude_cid is None or exclude_cid not in self.cards[sid].evidence)]
        return cards[:2]

    def retrieve_herb_rules(self, text: str, kb, *, limit: int = 6,
                            exclude_cid: str | None = None) -> list[SkillCard]:
        matched_syms = set(kb.match_cues(text) if hasattr(kb, "match_cues") else kb.match_symptoms(text))
        scored = []
        for sid in sorted(self.cards):
            card = self.cards[sid]
            if card.status != "active" or card.kind != "herb_rule":
                continue
            if exclude_cid is not None and exclude_cid in card.evidence:
                continue
            # Require ALL trigger cues to match (so 2-cue rules like ["咳嗽", "风寒"] are ultra-precise!).
            if not card.trigger or not all((t in matched_syms or t in text) for t in card.trigger):
                continue
            idf = max(1.0 / (1.0 + 0.015 * self.ledger.sym_cases.get(t, 0)) for t in card.trigger)
            combo_bonus = 0.65 * (len(card.trigger) - 1)
            spec = combo_bonus + max(len(t) for t in card.trigger) * 0.20 + idf * 0.60
            scored.append((spec, len(card.trigger), card))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2].sid))
        return [copy.deepcopy(c) for _, _, c in scored[:limit]]

    def retrieve_with_scores(self, text: str, kb, *, limit: int = 2, include_links: bool = True,
                             exclude_cid: str | None = None, min_score: float = 0.0,
                             min_evidence: int = 1, encoder=None,
                             link_min_score: float | None = None) -> list[tuple[float, SkillCard]]:
        cards = [self.cards[sid] for sid in sorted(self.cards)
                 if self.cards[sid].status == "active" and self.cards[sid].kind == "syndrome"
                 and len(self.cards[sid].evidence) >= min_evidence
                 and (exclude_cid is None or exclude_cid not in self.cards[sid].evidence)]
        if not cards or limit <= 0:
            return []
        documents = [
            " ".join(
                list(card.trigger) * 2
                + [card.syndrome, card.formula]
                + [m.get("condition", "") for m in card.modifications if isinstance(m, dict)]
            )
            for card in cards
        ]
        try:
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
            matrix = vectorizer.fit_transform(documents)
            semantic = (matrix @ vectorizer.transform([text]).T).toarray().ravel()
        except ValueError:
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
            matrix = vectorizer.fit_transform(documents)
            semantic = (matrix @ vectorizer.transform([text]).T).toarray().ravel()
        neural_sims = None
        if encoder is not None:
            missing_idx = [i for i, card in enumerate(cards) if (card.sid, card.version) not in self._sem_cache]
            if missing_idx:
                embs = encoder([documents[i] for i in missing_idx])
                if embs is not None and len(embs) == len(missing_idx):
                    for pos, i in enumerate(missing_idx):
                        self._sem_cache[(cards[i].sid, cards[i].version)] = embs[pos]
            q_emb = encoder([text])
            if q_emb is not None and len(q_emb) == 1 and all((c.sid, c.version) in self._sem_cache for c in cards):
                q = q_emb[0]
                neural_sims = [max(0.0, float(self._sem_cache[(c.sid, c.version)] @ q)) for c in cards]
        syndromes = {item["syndrome"] for item in kb.candidates(text)}
        match_fn = kb.match_cues if hasattr(kb, "match_cues") else kb.match_symptoms
        case_cues = {s for s in match_fn(text) if len(s) >= 2}
        n_led = max(1, self.ledger.n_cases)

        def cue_idf(cue: str) -> float:
            if self.ledger.n_cases < 15:
                return 1.0
            sc = self.ledger.sym_cases.get(cue, 0)
            return math.log((n_led + 2.0) / (sc + 1.0)) / math.log(n_led + 2.0)

        def is_generic_cue(cue: str) -> bool:
            if self.ledger.n_cases < 20:
                return False
            return (self.ledger.sym_cases.get(cue, 0) / n_led) > 0.28

        case_cold = any(c in text for c in COLD_CUES)
        case_heat = any(c in text for c in HEAT_CUES)
        case_modern = (
            (hasattr(kb, "clinical_style") and kb.clinical_style(text) == "现代药典")
            or any(c in text for c in MODERN_STYLE_CUES)
        )
        case_specs = [g for g in SPECIALTY_GROUPS if any(c in text for c in g)]
        case_syn_cores = {core for core in PATHOGENESIS_CORES if any(core in s for s in syndromes)}

        scores = []
        for idx_c, (sim, card) in enumerate(zip(semantic, cards)):
            card_blob = " ".join(card.trigger + [card.syndrome, card.principle])
            card_cue_blob = " ".join(card.trigger + [card.syndrome])
            trig_num = 0.0
            trig_den = 0.0
            disc_trig_hits = 0.0
            for t in card.trigger:
                w_t = cue_idf(t)
                trig_den += w_t
                if t in text or t in case_cues:
                    trig_num += w_t
                    if not is_generic_cue(t):
                        disc_trig_hits += 1.0
                elif len(t) >= 4:
                    # Partial match for 2-char clinical bigrams inside compound trigger phrases (e.g. 倚息 / 脓血).
                    bigrams = [t[i:i + 2] for i in range(0, len(t) - 1, 2)]
                    hits = [bg for bg in bigrams if bg in text]
                    if hits:
                        trig_num += 0.55 * w_t * (len(hits) / max(1, len(bigrams)))
                        if any(not is_generic_cue(bg) for bg in hits):
                            disc_trig_hits += 0.5
            trig_hit = trig_num / max(1e-6, trig_den)
            card_cues = {s for s in match_fn(card_cue_blob) if len(s) >= 2}
            disc_cue_hits = 0
            if card_cues and case_cues:
                shared = case_cues & card_cues
                disc_cue_hits = sum(1 for c in shared if not is_generic_cue(c))
                num = sum(cue_idf(c) for c in shared)
                den = sum(cue_idf(c) for c in card_cues)
                cue_ov = num / max(1e-6, den)
            else:
                cue_ov = 0.0
            if card.syndrome in syndromes or any(s in card.syndrome for s in syndromes if len(s) >= 3):
                syn_hit = 1.0
            elif case_syn_cores and any(core in card.syndrome for core in case_syn_cores):
                syn_hit = 0.45
            else:
                syn_hit = 0.0
            eff_uses, eff_df1, eff_dt5 = self._effective_card_utility(card)
            util_adj = 0.0
            if eff_uses >= 2:
                d = eff_dt5 if eff_dt5 != 0.0 else eff_df1
                util_adj = max(-0.18, min(0.20, 0.55 * d))
            ev_bonus = min(0.08, 0.02 * max(0, len(card.evidence) - 1))
            nsim = neural_sims[idx_c] if neural_sims is not None else 0.0
            # Blend lexical TF-IDF with domain-adapted TCM semantic similarity (zeroed below 0.35 noise floor).
            sem_comb = float(sim) + (0.42 * max(0.0, (nsim - 0.35) / 0.65) if neural_sims is not None else 0.0)
            base_score = sem_comb + 0.24 * syn_hit + 0.36 * trig_hit + 0.24 * cue_ov
            # Precision guard: prevent a card from firing solely on a block-wide generic cue (e.g., 咳嗽 alone)
            # when no discriminating symptom cue or exact syndrome matches (skipped if neural encoder is active).
            if (neural_sims is None and self.ledger.n_cases >= 20
                    and disc_trig_hits <= 0.0 and disc_cue_hits == 0 and syn_hit < 1.0):
                base_score = min(base_score * 0.15, 0.08)
            # TCM pathogenesis polarity & specialty conflict gate.
            conflict = 0.0
            card_cold = any(c in card_blob for c in COLD_CUES)
            card_heat = any(c in card_blob for c in HEAT_CUES)
            if (case_heat and not case_cold and card_cold and not card_heat) or (
                case_cold and not case_heat and card_heat and not card_cold
            ):
                conflict += 0.28
            for grp in case_specs:
                if not any(c in card_blob for c in grp):
                    conflict += 0.24
                    break
            # Reverse specialty guard: do not let a specialty card (e.g., 肺痈/产后/妊娠/咯血/麻疹) fire onto plain cases.
            card_specs = [g for g in SPECIALTY_GROUPS if any(c in card_blob for c in g)]
            for grp in card_specs:
                if not any(c in text for c in grp):
                    conflict += 0.24
                    break
            # Clinical-style compatibility guard: prevent strictly classical formula cards from misfiring
            # onto modern pharmacopoeia patent-medicine entries ("用于...支气管炎...") and vice versa.
            card_full = " ".join(card.trigger + [card.syndrome, card.formula, card.reasoning])
            card_modern = any(c in card_full for c in MODERN_STYLE_CUES)
            if case_modern != card_modern and self.ledger.n_cases >= 20:
                base_score *= 0.40
                conflict += 0.22
            score = max(0.0, base_score + util_adj + ev_bonus - conflict) if base_score > 0 else 0.0
            scores.append(score)
        ranked = sorted(zip(scores, cards), key=lambda item: (-item[0], item[1].sid))
        eligible = {card.sid: card for card in cards}
        score_map = {card.sid: score for score, card in ranked}
        eff_link_min = min_score if link_min_score is None else link_min_score
        selected: list[tuple[float, SkillCard]] = []
        for score, card in ranked:
            if score <= 0 or score < min_score:
                continue
            if card.sid not in {c.sid for _, c in selected}:
                selected.append((score, card))
            if include_links:
                for edge in card.links:
                    if edge.kind in {"differential", "parallel"} and edge.target in eligible:
                        if edge.target not in {c.sid for _, c in selected}:
                            t_score = score_map.get(edge.target, 0.0)
                            if eff_link_min > 0.0 and t_score < eff_link_min:
                                continue
                            selected.append((t_score if eff_link_min > 0.0 else score_map.get(edge.target, score * 0.5),
                                             eligible[edge.target]))
            if len(selected) >= limit:
                break
        return [(sc, copy.deepcopy(card)) for sc, card in selected[:limit]]

    def retrieve(self, text: str, kb, *, limit: int = 2, include_links: bool = True,
                 exclude_cid: str | None = None, min_score: float = 0.0) -> list[SkillCard]:
        return [card for _, card in self.retrieve_with_scores(
            text, kb, limit=limit, include_links=include_links,
            exclude_cid=exclude_cid, min_score=min_score)]
