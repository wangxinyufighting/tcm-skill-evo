from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..types import Case
from .lexicon import HerbLexicon


def clean_text(text: str) -> str:
    text = re.sub(r"(?:引)?《[^》]{0,80}》(?:卷[^：:，。\s]{0,8})?[：:]?", " ", text)
    text = re.sub(r"[（(][^()（）]*\d[^()（）]*[）)]", " ", text)
    text = re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]", " ", text)
    return re.sub(r"\s+", " ", text).strip(" ：:，,；;")


def text_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", clean_text(text)).lower()
    normalized = "".join(c for c in normalized if c.isalnum())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_cases(path: str | Path, lexicon: HerbLexicon, *, audit: list[dict] | None = None) -> list[Case]:
    cases = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            text = clean_text(row.get("text", row.get("desc", "")))
            if row.get("herb_text"):
                herbs = lexicon.tokenize(row["herb_text"])
            else:
                herbs, unknown = lexicon.normalize_list(row["herbs"])
                if unknown:
                    raise ValueError(f"{path}:{index}: unknown gold herbs: {unknown}")
            if not text or not herbs:
                if audit is None:
                    raise ValueError(f"{path}:{index}: empty text or prescription")
                audit.append({"cid": str(row["cid"]), "line": index,
                              "reason": "empty_text" if not text else "no_canonical_herbs_outside_notes"})
                continue
            cases.append(Case(str(row["cid"]), text, herbs, row.get("split", "train"), text_key(text)))
    _check_ids(cases)
    return cases


def load_raw_ptm(root: str | Path, lexicon: HerbLexicon, *, audit: list[dict] | None = None) -> list[Case]:
    """Reconstruct PTM's retained rows, then normalize the original herb strings.

    Official label-based train/test files are deliberately not consumed: this protocol
    creates new text-group-isolated splits, not the historical PTM split.
    """
    root = Path(root)
    symptoms = [s for s in (root / "symptom_contains.txt").read_text(encoding="utf-8").splitlines() if s]
    herbs = [h for h in (root / "herbs_contains.txt").read_text(encoding="utf-8").splitlines() if h]
    sym_re = re.compile("|".join(map(re.escape, symptoms)))
    herb_re = re.compile("|".join(map(re.escape, herbs)))
    cases = []
    for index, line in enumerate((root / "prescriptions.txt").read_text(encoding="utf-8").splitlines()):
        parts = line.split("\t")
        if len(parts) != 2 or not sym_re.search(parts[0]) or not herb_re.search(parts[1]):
            continue
        text, normalized = clean_text(parts[0]), lexicon.tokenize(parts[1])
        if text and normalized:
            cases.append(Case(f"ptm{index:06d}", text, normalized, "train", text_key(text)))
        elif audit is not None:
            audit.append({"cid": f"ptm{index:06d}", "line": index + 1,
                          "reason": "empty_text" if not text else "no_canonical_herbs_outside_notes"})
    return cases


def _check_ids(cases: list[Case]) -> None:
    ids = [c.cid for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case IDs")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", cid) for cid in ids):
        raise ValueError("case IDs must be safe ASCII filename components")


def assert_isolated(splits: dict[str, list[Case]]) -> None:
    ids, keys = set(), set()
    for split, cases in splits.items():
        _check_ids(cases)
        current_ids = {c.cid for c in cases}
        current_keys = {text_key(c.text) for c in cases}
        if ids & current_ids or keys & current_keys:
            raise ValueError("case ID or text_key leakage across splits")
        if any(c.split != split for c in cases):
            raise ValueError("case split does not match its partition")
        ids |= current_ids
        keys |= current_keys


def split_cases(cases: list[Case], cfg) -> dict[str, list[Case]]:
    _check_ids(cases)
    groups: dict[str, list[Case]] = defaultdict(list)
    for case in cases:
        if cfg.data.block_terms and not any(term in case.text for term in cfg.data.block_terms):
            continue
        cloned = copy.deepcopy(case)
        cloned.text_key = text_key(case.text)
        groups[cloned.text_key].append(cloned)
    keys = sorted(groups)
    random.Random(cfg.seed).shuffle(keys)
    n_val = int(len(keys) * cfg.data.val_fraction)
    n_test = int(len(keys) * cfg.data.test_fraction)
    selected = {"val": keys[:n_val], "test": keys[n_val:n_val + n_test],
                "train": keys[n_val + n_test:]}
    result = {}
    for split, group_keys in selected.items():
        partition = []
        for key in group_keys:
            conflict = len({tuple(sorted(c.herbs)) for c in groups[key]}) > 1
            for case in sorted(groups[key], key=lambda item: item.cid):
                case.split = split
                if split == "test":
                    short = len(re.sub(r"\W", "", case.text)) < cfg.data.rich_min_chars
                    case.strata = ["test_unseen", "test_ambiguous" if short or conflict else "test_rich"]
                partition.append(case)
        limit = cfg.data[f"n_{split}"]
        result[split] = partition[:limit] if limit else partition
    assert_isolated(result)
    return result


def text_similarity(left: str, right: str) -> float:
    def tokens(text):
        return {text[i:i + 2] for i in range(max(1, len(text) - 1))}
    a, b = tokens(left), tokens(right)
    return len(a & b) / max(1, len(a | b))


class RevealedHistory:
    def __init__(self, rows: list[dict] = ()):
        self.rows: dict[str, dict] = {}
        for row in rows:
            if row.get("split") != "train" or not row.get("revealed"):
                raise ValueError("history accepts only revealed training cases")
            if row["cid"] in self.rows:
                raise ValueError("duplicate history case")
            self.rows[row["cid"]] = copy.deepcopy(row)

    def add(self, case: Case, herbs: list[str], *, revealed: bool) -> None:
        if case.split != "train" or not revealed:
            raise ValueError("only revealed train cases may enter memory")
        if case.cid in self.rows:
            raise ValueError("case already revealed")
        self.rows[case.cid] = {**case.public(), "text_key": text_key(case.text),
                               "herbs": list(herbs), "split": "train", "revealed": True}

    def references(self, case: Case) -> list[list[str]]:
        key = text_key(case.text)
        refs = {tuple(row["herbs"]) for cid, row in self.rows.items()
                if cid != case.cid and row["text_key"] == key}
        return [list(ref) for ref in sorted(refs)]

    def retrieve(self, case: Case, k: int = 5) -> list[dict]:
        candidates = [(text_similarity(case.text, row["text"]), cid, row)
                      for cid, row in self.rows.items() if cid != case.cid]
        return [copy.deepcopy(row) for score, _, row in sorted(candidates, key=lambda x: (-x[0], x[1]))[:k]
                if score > 0]

    def to_list(self) -> list[dict]:
        return [copy.deepcopy(self.rows[cid]) for cid in sorted(self.rows)]
