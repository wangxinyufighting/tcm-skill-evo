from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from types import MappingProxyType

from ..data.lexicon import HerbLexicon, IncompatibilityChecker
from ..io import digest

RELATION_FILES = ("herb_symptom_db_knowledge.txt", "herb_symptom_knowledge.txt",
                  "symptom_herb_db_knowledge.txt", "symptom_herb_knowledge.txt",
                  "symptom_herb_tcm_mesh.txt")
KG_FILES = ("entitymapping.txt", "relationmapping.txt", "kg_final_two_hop.txt")
FORBIDDEN_KG = {"symPair-5.txt", "herbPair-40.txt", "train.txt", "test.txt", "kg_final_one_hop.txt"}


def read_kg_file(path: str | Path) -> str:
    path = Path(path)
    if path.name not in KG_FILES:
        raise ValueError(f"KG file not whitelisted: {path.name}")
    if path.is_symlink() and path.resolve().name not in KG_FILES:
        raise ValueError("KG symlink points outside the filename whitelist")
    return path.read_text(encoding="utf-8-sig")


class TCMKnowledgeBase:
    def __init__(self, lexicon: HerbLexicon, safety: IncompatibilityChecker | None = None,
                 herb_symptoms: dict | None = None, categories: dict | None = None,
                 descriptions: dict | None = None, symptom_syndromes: dict | None = None,
                 syndrome_herbs: dict | None = None, syndrome_principles: dict | None = None,
                 sources: dict | None = None):
        self.lexicon = lexicon
        self.safety = safety or IncompatibilityChecker({}, lexicon)
        self.herb_symptoms = MappingProxyType({h: frozenset(v) for h, v in (herb_symptoms or {}).items()})
        self.categories = MappingProxyType({h: frozenset(v) for h, v in (categories or {}).items()})
        self.descriptions = MappingProxyType(dict(descriptions or {}))
        self.symptom_syndromes = MappingProxyType({s: frozenset(v) for s, v in (symptom_syndromes or {}).items()})
        self.syndrome_herbs = MappingProxyType({s: frozenset(v) for s, v in (syndrome_herbs or {}).items()})
        self.syndrome_principles = MappingProxyType({s: frozenset(v) for s, v in (syndrome_principles or {}).items()})
        symptoms = set(self.symptom_syndromes)
        symptoms.update(s for values in self.herb_symptoms.values() for s in values)
        self.term_re = re.compile("|".join(map(re.escape, sorted(symptoms, key=lambda s: (-len(s), s))))) if symptoms else None
        self.sources = MappingProxyType(dict(sources or {}))
        # Category descriptions are another read-only source of symptom evidence.
        symptom_herbs: dict[str, set[str]] = defaultdict(set)
        for herb, terms in self.herb_symptoms.items():
            for term in terms:
                symptom_herbs[term].add(herb)
        for herb, desc in self.descriptions.items():
            for term in self.match_symptoms(desc):
                symptom_herbs[term].add(herb)
        self.symptom_herbs = MappingProxyType({s: frozenset(v) for s, v in symptom_herbs.items()})

    @classmethod
    def load(cls, ptm_dir: str | Path, lexicon: HerbLexicon,
             safety: IncompatibilityChecker, kg_dir: str | Path | None = None) -> TCMKnowledgeBase:
        root = Path(ptm_dir)
        h2s, cats, s2sy, sy2h, sy2p = (defaultdict(set) for _ in range(5))
        descriptions, sources = {}, {}

        def read(path):
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            return path.read_text(encoding="utf-8-sig")

        for name in RELATION_FILES:
            path = root / name
            if not path.exists():
                continue
            for line in read(path).splitlines():
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                head, tail = parts[0].strip(), parts[1].split()
                if name.startswith("herb_"):
                    for herb in lexicon.normalize(head):
                        h2s[herb].update(s for s in tail if s)
                else:
                    for herb in lexicon.normalize_list(tail)[0]:
                        h2s[herb].add(head)
        for path in sorted((root / "herb_category").glob("*/*.txt")):
            text = read(path).strip()
            for herb in lexicon.normalize(path.stem):
                cats[herb].add(path.parent.name.replace("（中药）", ""))
                descriptions[herb] = descriptions.get(herb, "") + " " + text
        path = root / "symptom_category.txt"
        if path.exists():
            for line in read(path).splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    s2sy[parts[0].strip()].update(parts[1].split())
        if kg_dir:
            kg_root = Path(kg_dir)
            forbidden = sorted(name for name in FORBIDDEN_KG if (kg_root / name).exists())
            if forbidden:
                raise ValueError(f"unsafe KG directory contains forbidden files: {forbidden}; use a separate whitelist-only directory")
            contents = {}
            for name in KG_FILES:
                contents[name] = read_kg_file(kg_root / name)
                sources[str(kg_root / name)] = hashlib.sha256((kg_root / name).read_bytes()).hexdigest()

            def mapping(text):
                result = {}
                for line in text.splitlines():
                    parts = line.rsplit("\t", 1)
                    if len(parts) == 2:
                        result[int(parts[1])] = parts[0].strip()
                return result

            entities, relations = mapping(contents[KG_FILES[0]]), mapping(contents[KG_FILES[1]])
            for line in contents[KG_FILES[2]].splitlines():
                if not line.strip():
                    continue
                head, relation, tail = map(int, line.split())
                if head not in entities or tail not in entities or relation not in relations:
                    raise ValueError("KG triple references an unknown entity/relation")
                a, r, b = entities[head], relations[relation], entities[tail]
                if r == "证候":
                    s2sy[a].add(b)
                elif r == "症状":
                    s2sy[b].add(a)
                elif r == "中药":
                    sy2h[a].update(lexicon.normalize(b))
                elif r == "治法":
                    sy2p[a].add(b)
                elif r in {"功能", "主治"}:
                    for herb in lexicon.normalize(a):
                        descriptions[herb] = descriptions.get(herb, "") + " " + b
        return cls(lexicon, safety, h2s, cats, descriptions, s2sy, sy2h, sy2p, sources)

    def signature(self) -> str:
        return digest({"sources": dict(self.sources), "lexicon": self.lexicon.surface,
                       "safety": self.safety.rules,
                       "herb_symptoms": {h: sorted(v) for h, v in self.herb_symptoms.items()},
                       "categories": {h: sorted(v) for h, v in self.categories.items()},
                       "descriptions": dict(self.descriptions),
                       "symptom_syndromes": {s: sorted(v) for s, v in self.symptom_syndromes.items()},
                       "syndrome_herbs": {s: sorted(v) for s, v in self.syndrome_herbs.items()},
                       "syndrome_principles": {s: sorted(v) for s, v in self.syndrome_principles.items()}})

    def match_symptoms(self, text: str) -> list[str]:
        if self.term_re is None:
            return []
        matches = []
        for clause in re.split(r"[，,。；;！!？?\n]", text):
            for match in self.term_re.finditer(clause):
                prefix = clause[max(0, match.start() - 5):match.start()]
                if re.search(r"(?:无|不|未见|否认|没有|不伴)(?:明显)?$", prefix):
                    continue
                if match.group() not in matches:
                    matches.append(match.group())
        return matches

    def candidates(self, text: str, limit: int = 8) -> list[dict]:
        matched = self.match_symptoms(text)
        by_syndrome: dict[str, list[str]] = defaultdict(list)
        for symptom in matched:
            for syndrome in self.symptom_syndromes.get(symptom, ()):
                by_syndrome[syndrome].append(symptom)
        ranked = sorted(by_syndrome, key=lambda s: (-len(by_syndrome[s]), s))[:limit]
        return [{"syndrome": s, "symptoms": by_syndrome[s],
                 "principles": sorted(self.syndrome_principles.get(s, ())),
                 "herbs": sorted(self.syndrome_herbs.get(s, ()))} for s in ranked]

    def evidence(self, text: str, max_syndromes: int = 8) -> dict:
        symptoms = self.match_symptoms(text)
        direct = {s: sorted(self.symptom_herbs.get(s, ())) for s in symptoms}
        paths = []
        seen_paths = set()
        for item in self.candidates(text, limit=max_syndromes):
            syndrome = item["syndrome"]
            for symptom in item["symptoms"]:
                for herb in item["herbs"]:
                    triple = (symptom, syndrome, herb)
                    if triple not in seen_paths:
                        seen_paths.add(triple)
                        paths.append([symptom, syndrome, herb])
        return {"symptoms": symptoms, "direct": direct, "paths": paths,
                "sym_available": any(direct.values()), "kg_available": bool(paths)}
