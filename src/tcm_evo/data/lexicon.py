from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


def strip_notes(text: str) -> str:
    for _ in range(5):
        cleaned = re.sub(r"[（(【\[][^（()）【】\[\]]*[）)】\]]", "", text)
        if cleaned == text:
            break
        text = cleaned
    return text


def fmm(text: str, vocabulary: dict[str, str]) -> list[str]:
    max_len = max(map(len, vocabulary), default=0)
    output, index = [], 0
    while index < len(text):
        for size in range(min(max_len, len(text) - index), 0, -1):
            token = text[index:index + size]
            if token in vocabulary:
                output.append(vocabulary[token])
                index += size
                break
        else:
            index += 1
    return list(dict.fromkeys(output))


class HerbLexicon:
    def __init__(self, vocab: Iterable[str], aliases: dict | None = None,
                 merge_processed: bool = True):
        aliases = aliases or {}
        self.surface = {name.strip(): name.strip() for name in vocab if name.strip()}
        for group in ("synonyms", "processed"):
            for canonical, names in aliases.get(group, {}).items():
                if canonical not in self.surface:
                    continue
                for name in names:
                    if group == "processed" and not merge_processed and name in self.surface:
                        continue
                    self.surface[name] = canonical
        for name in self.surface:
            target, visited = name, set()
            while self.surface.get(target, target) != target:
                if target in visited:
                    raise ValueError(f"cyclic herb alias: {name}")
                visited.add(target)
                target = self.surface[target]
            self.surface[name] = target
        self.labels = sorted(set(self.surface.values()))
        self.prefixes = sorted(aliases.get("strip_prefixes", []), key=len, reverse=True)
        self.suffixes = sorted(aliases.get("strip_suffixes", []), key=len, reverse=True)
        self.combos = {key: list(dict.fromkeys(self.surface[h] for h in values if h in self.surface))
                       for key, values in aliases.get("combos", {}).items()}

    @classmethod
    def load(cls, vocab_path: str | Path, alias_path: str | Path,
             merge_processed: bool = True) -> HerbLexicon:
        return cls(Path(vocab_path).read_text(encoding="utf-8-sig").splitlines(),
                   json.loads(Path(alias_path).read_text(encoding="utf-8")), merge_processed)

    def tokenize(self, text: str) -> list[str]:
        return fmm(strip_notes(text), self.surface)

    def normalize(self, name: str) -> list[str]:
        if not isinstance(name, str):
            return []
        clean = re.sub(r"\s+", "", strip_notes(name)).strip("，,、；;。")
        clean = re.sub(r"(?:各)?(?:[\d.]+|[一二三四五六七八九十百半两]+)(?:毫克|克|钱|两|分|g|mg|片|枚)(?:半)?$", "", clean)
        candidates = [clean]
        candidates += [clean[len(p):] for p in self.prefixes if clean.startswith(p)]
        candidates += [s[:-len(p)] for s in list(candidates) for p in self.suffixes if p and s.endswith(p)]
        for candidate in candidates:
            if candidate in self.surface:
                return [self.surface[candidate]]
            if candidate in self.combos:
                return list(self.combos[candidate])
        return []

    def normalize_list(self, herbs: Iterable[str]) -> tuple[list[str], list[str]]:
        output, unknown = [], []
        for herb in herbs:
            normalized = self.normalize(herb)
            if normalized:
                output.extend(normalized)
            else:
                unknown.append(str(herb))
        return list(dict.fromkeys(output)), unknown


class IncompatibilityChecker:
    def __init__(self, rules: dict | None, lexicon: HerbLexicon):
        data = rules or {}
        groups = {name: set(lexicon.normalize_list(herbs)[0])
                  for name, herbs in data.get("groups", {}).items()}
        self.rules: list[tuple[str, str, str]] = []
        for rule in data.get("rules", []):
            left = groups.get(rule["a"], set(lexicon.normalize(rule["a"])))
            for other in rule["b"]:
                right = groups.get(other, set(lexicon.normalize(other)))
                self.rules.extend((rule["type"], *sorted((a, b)))
                                  for a in left for b in right if a != b)
        self.rules = sorted(set(self.rules))

    @classmethod
    def load(cls, path: str | Path, lexicon: HerbLexicon) -> IncompatibilityChecker:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), lexicon)

    def violations(self, herbs: Iterable[str]) -> list[tuple[str, str, str]]:
        present = set(herbs)
        return [(kind, a, b) for kind, a, b in self.rules if a in present and b in present]
