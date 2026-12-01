from __future__ import annotations

import copy
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from ..io import read_json, save_json
from ..types import GraphEdge, SkillCard

KINDS = {"differential", "parallel", "parent_child"}


class SkillGraph:
    def __init__(self, cards: list[SkillCard] = (), next_id: int = 1):
        self.cards = {card.sid: copy.deepcopy(card) for card in cards}
        if len(self.cards) != len(cards):
            raise ValueError("duplicate skill IDs")
        self.next_id = next_id

    def to_dict(self) -> dict:
        return {"next_id": self.next_id,
                "cards": [self.cards[sid].to_dict() for sid in sorted(self.cards)]}

    @classmethod
    def from_dict(cls, value: dict) -> SkillGraph:
        return cls([SkillCard.from_dict(card) for card in value.get("cards", [])], value.get("next_id", 1))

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

    def record(self, sid: str, version: int, f1: float, baseline: float, *, protected: bool = False) -> None:
        card = self.cards[sid]
        stats = card.stats.setdefault(str(version), {"uses": 0, "f1_sum": 0.0,
            "delta_s0_sum": 0.0, "mean_f1": 0.0, "mean_delta_s0": 0.0, "protected": 0})
        if protected:
            stats["protected"] += 1
            return
        stats["uses"] += 1
        stats["f1_sum"] += f1
        stats["delta_s0_sum"] += f1 - baseline
        stats["mean_f1"] = stats["f1_sum"] / stats["uses"]
        stats["mean_delta_s0"] = stats["delta_s0_sum"] / stats["uses"]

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

    def stop_loss(self, min_uses: int = 5, delta: float = -0.02) -> list[dict]:
        events = []
        for sid in sorted(self.cards):
            card = self.cards[sid]
            stats = card.stats.get(str(card.version), {})
            if card.status != "active" or stats.get("uses", 0) < min_uses or stats.get("mean_delta_s0", 0) >= delta:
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
                historical = card.stats.get(str(previous["version"]), {})
                if historical.get("uses", 0) >= min_uses and historical.get("mean_delta_s0", 0) < delta:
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

    def retrieve(self, text: str, kb, *, limit: int = 2, include_links: bool = True,
                 exclude_cid: str | None = None) -> list[SkillCard]:
        cards = [self.cards[sid] for sid in sorted(self.cards)
                 if self.cards[sid].status == "active" and
                 (exclude_cid is None or exclude_cid not in self.cards[sid].evidence)]
        if not cards or limit <= 0:
            return []
        documents = [" ".join(card.trigger + [card.syndrome, card.principle, card.reasoning]) for card in cards]
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
        matrix = vectorizer.fit_transform(documents)
        semantic = (matrix @ vectorizer.transform([text]).T).toarray().ravel()
        syndromes = {item["syndrome"] for item in kb.candidates(text)}
        scores = [float(sim) + 0.3 * (card.syndrome in syndromes)
                  + 0.2 * any(trigger in text for trigger in card.trigger)
                  for sim, card in zip(semantic, cards)]
        ranked = sorted(zip(scores, cards), key=lambda item: (-item[0], item[1].sid))
        eligible = {card.sid: card for card in cards}
        selected = []
        for score, card in ranked:
            if score <= 0:
                continue
            if card.sid not in {c.sid for c in selected}:
                selected.append(card)
            if include_links:
                for edge in card.links:
                    if edge.kind in {"differential", "parallel"} and edge.target in eligible:
                        if edge.target not in {c.sid for c in selected}:
                            selected.append(eligible[edge.target])
            if len(selected) >= limit:
                break
        return [copy.deepcopy(card) for card in selected[:limit]]
