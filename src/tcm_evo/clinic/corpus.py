"""Observation-only clinical vignettes, external annotations and source guards."""
from __future__ import annotations

import csv
import hashlib
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from ..apprentice import cases
from ..io import digest, read_json

SOURCES = {
    "train": ("TCM-RobustSDT", "ddc6f2217d285824f3bc3bdb28c36ce871fd57b9",
              "data/longitudinal/longitudinal.json", "9b4164bbc5daa5b6da16590f9988baeffeda4c2678361116d7d4c527b2abe053"),
    "exam": ("TCM-BEST4SDT", "60407f21403b3097a84bc9bb206b4715c296ecc6",
             "TCM_SDT.json", "d94711ac60db83e3a33c2c46b1d6efbf072565a22e8fd464f5f61b444860de59"),
}
ROOT = Path("runs/external")
PTM = Path("data/raw/PTM/data")
QUESTIONS = (("证型", 2), ("治法", 13))
PROTECT = re.compile(r"[0-9]|岁|某|住址|患者|电话|姓名|医院|教授|主任|先生|女士|地址|[A-Za-z@]")


def source(key, root=ROOT, *, fetch=False):
    repo, sha, filename, expected = SOURCES[key]
    path = root / repo / filename
    if fetch and not path.exists():
        url = f"https://raw.githubusercontent.com/DYJG-research/{repo}/{sha}/{filename}"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("download mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("changed source")
    return read_json(path)


@lru_cache
def lexicon(ptm=PTM):
    # Only the public symptom glossary, never the labels or descriptions of evaluation cases.
    terms = set()
    for name in ("symptom_contains.txt", "symptoms_contains_long.txt"):
        terms.update((ptm / name).read_text(encoding="utf-8-sig").splitlines())
    with (ptm / "symptoms.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in list(csv.reader(fh))[1:]:
            if len(row) == 3:
                terms.add(row[0])
                terms.update(re.split(r"[，。；、！？或,\s]", row[2]))
    table = {}
    for t in sorted(terms, key=lambda s: (-len(s), s)):
        if re.fullmatch("[一-鿿]{2,8}", t) and not PROTECT.search(t) and not re.search("周|日|月|年|次|院", t):
            table.setdefault(t[0], []).append(t)
    return table


SIGNS = re.compile(r"(?:舌(?:体|质|尖|边)?|苔|脉(?:象)?)[偏稍质色淡暗红绛嫩胖大瘦紫瘀点斑裂痕边齿印苔"
                   r"薄厚少白黄灰黑腻腐干润燥滑剥无光净弦浮沉迟细数濡缓涩微弱洪紧实虚软小结代有力而]{1,8}")


def clues(text, table):
    # Mask all unmatched prose. Retain short local negation markers and tongue/pulse morphology.
    result = []
    for part in re.split(r"[，,。；;！：:\n]", text):
        if re.search(r"否认|家族史|既往史|过敏史|婚育|个人史|父母|家人|子女|原用药|诊断为", part):
            continue
        i = 0
        while i < len(part):
            sign = SIGNS.match(part, i)
            word = next((w for w in table.get(part[i], ()) if part.startswith(w, i)), "")
            if sign and len(sign[0]) > len(word):
                word = sign[0]
            if word and word.endswith(("无", "有", "而")) and part.startswith(("无力", "有力", "而"), i+len(word)-1):
                word = word[:-1]
            if word:
                before = re.search("(未见|未诉|无明显|无|不伴|未|没有|否认|不)$", part[:i])
                result.append((before[0] if before else "") + word)
                i += len(word)
            else:
                i += 1
    return "、".join(dict.fromkeys(result))


def payload(s):
    return re.split("[：:]", s, maxsplit=1)[1].strip()


def options(item):
    out = {}
    for key, number in QUESTIONS:
        # This is question text. No parsing of fields containing correct choices.
        raw = payload(item["output"][number])
        pairs = re.findall(r"([A-Z])\s*[：:]\s*([^;；]+)", raw)
        choices = {k: v.strip() for k, v in pairs}
        if len(choices) < 2 or len(pairs) != len(choices) or any(PROTECT.search(v) for v in choices.values()):
            raise ValueError("bad choices")
        keys = sorted(choices, key=lambda k: digest([20261217, key, item["id"], k]))
        out[key] = {chr(65+i): choices[k] for i, k in enumerate(keys)}
    return out


def project(item, key, i, table):
    training = key == "train"
    text = item["trajectory"][0]["本轮病例"] if training else item["instruction"]
    description = clues(text, table)
    if not description or PROTECT.search(description):
        raise ValueError(f"empty or unsafe projection {key}:{i}")
    return cases.Observation(("R" if training else "B")+f"{i:03d}", "train" if training else "test", description)


def held_out(i):
    # Exclude the entire contiguous source block with reproduced first visits.
    return i not in (1, 30, 127) and not 151 <= i <= 200


def panel(key):
    data = source(key)
    rows, menu = [], {}
    for i, item in enumerate(data, 1):
        if key == "exam" and not held_out(i):
            continue
        row = project(item, key, i, lexicon())
        rows.append(row)
        if key == "exam":
            menu[row.cid] = options(item)
    cases.isolate([], rows)
    return rows, menu


@lru_cache
def herbs(ptm=PTM):
    names = set((ptm / "herbs_contains.txt").read_text(encoding="utf-8-sig").splitlines())
    return re.compile("|".join(sorted((w for w in names if re.fullmatch("[一-鿿]{2,}", w)),
                                     key=lambda w: (-len(w), w))))


def components(text):
    return list(dict.fromkeys(herbs().findall(re.sub(r"[（(][^）)]*[）)]", "", text))))


def teacher(visit):
    # Pair a heading only with drugs mentioned underneath it AND present in the actual formula.
    rx = components(visit["调方"])
    roles = {}
    for line in visit["方剂配伍规律"].splitlines():
        name, sep, body = line.strip().partition("：")
        if not sep or not re.fullmatch("[一-鿿、，]{2,14}", name):
            continue
        drugs = [d for d in components(body) if d in rx]
        if drugs:
            roles[str(len(roles)+1)] = [name, *drugs]
    reference = {"证型": visit["中医证型"], "病机": visit["病机"], "方解分工": roles, "药味": rx}
    if any(PROTECT.search(str(v)) for v in [reference["证型"], reference["病机"], *roles.values()]):
        raise ValueError("unsafe teacher annotation")
    return reference


def verify(folder, rows, seal):
    saved = read_json(folder / "sealed.json")
    if digest(saved) != seal or saved["plan"] != [r.to_dict() for r in rows]:
        raise ValueError("missing or different pre-reveal record")
    return saved["predictions"]


def reveal(folder, rows, seal):
    cases.isolate(rows, [])
    preds = verify(folder, rows, seal)
    data = source("train")
    facts = {}
    for r in rows:
        index = int(r.cid[1:])
        match = data[index-1]
        if r != project(match, "train", index, lexicon()):
            raise ValueError("unknown training case")
        facts[r.cid] = teacher(match["trajectory"][0])
    return facts, preds
