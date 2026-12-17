"""Transcription offsets in the cough chapter, not a list of domain rules."""
from __future__ import annotations

import hashlib
import re
import urllib.parse
import urllib.request
from pathlib import Path

from ..apprentice import cases
from ..io import digest, read_json

NAME = "367-临证指南医案.txt"
COMMIT = "f9e6807f4f7d897ad752e78bdcb9902a25ac7bae"
SHA = "d40ba20b21f3fd00b9cbefbe9de3e3df945d11903ddd5eb668ecff80bf65637e"
URL = f"https://raw.githubusercontent.com/wanghaisheng/tcm-entity/{COMMIT}/"+urllib.parse.quote(NAME)
# Zero-based nonempty line of the chapter -> observation-only clauses from the vignette.
# (i,start,end) selects part of clause i. Nothing is supplied to the reader except these slices.
OBSERVATIONS = {
    0: [1], 14: [1], 16: [1], 18: [1], 27: [0, (1, 2, None)], 31: [0, 1], 33: [1, 2],
    38: [0, 2, 3], 40: [(0, 0, 2), 1, 2], 50: [3, 4, 5, 6, 7],
    53: [1], 55: [0, 1], 59: [0, 1, 2], 62: [0, 1], 79: [0, 1, 2, 3, 4], 85: [0, 1],
    87: [0, 1], 89: [2], 102: [0, 1], 104: [0, 2],
    112: [0, 1, (2, -1, None), 3], 123: [0, 1, 2, 3, 4, 5], 125: [2],
    134: [(0, 0, 3), 2, 3], 140: [0, 1, 2], 142: [0, 1], 144: [1, 2], 155: [2, 3],
    157: [0, 1, 2], 161: [1, 2], 174: [2, 3, 4], 180: [0, 1, 3],
    183: [0], 187: [0, 1, 2, 8], 200: [0, 1, 2, 3, 4, 5], 203: [0, 1, 2, 3],
    205: [0, 1, 2, 3], 222: [0, 1, 2, 3, 4], 254: [0, 1], 258: [0, 3, 5, 6],
}
WRAPPED = {50, 79, 89, 180, 187, 200, 205, 258}


def fetch(path):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("unknown source")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return chapter(path)


def chapter(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("different edition")
    text = raw.decode("gb18030").split("<篇名>咳嗽\n")[1].split("<目录>")[0]
    return [s.strip() for s in text.splitlines() if s.strip()]


def excerpt(lines, i):
    raw = "".join(lines[i:i+1+int(i in WRAPPED)])
    return re.sub(r"^(?:属性：)?[一-鿿](?:（[^）]+）| )", "", raw).replace(" ", "")


def project(lines, i):
    pieces = excerpt(lines, i).split("。")
    observed = [pieces[j] if isinstance(j, int) else pieces[j[0]][j[1]:j[2]] for j in OBSERVATIONS[i]]
    if not all(observed):
        raise ValueError(f"missing source in line {i}")
    return cases.Observation(f"Y{i:03d}", "train", "。".join(observed)+"。")


def curriculum(lines):
    original = [project(lines, i) for i in OBSERVATIONS]
    cases.isolate(original, [])
    return [original[j::4] for j in range(4)]


def fact(lines, obs):
    i = int(obs.cid[1:])
    if obs.split != "train" or project(lines, i) != obs:
        raise ValueError("training observations only")
    formula = lines[i+1+int(i in WRAPPED)]
    # Omit preparation instructions and dose annotations. Preserve the book's spelling.
    ingredients = re.sub(r"（[^）]+）", "", formula).split()
    ingredients = [h for h in ingredients if not h.rstrip("。").endswith("汤煎")]
    if len(ingredients) < 2 or any(not re.fullmatch("[一-鿿]+", h) for h in ingredients):
        raise ValueError(f"invalid transcription at {i}")
    return {"观察": obs.text, "案文": excerpt(lines, i), "原方": ingredients}


def reveal(lines, rows, folder, receipt):
    saved = read_json(folder / "sealed.json")
    if digest(saved) != receipt or saved["plan"] != [row.to_dict() for row in rows]:
        raise ValueError("uncommitted judgments")
    cases.isolate(rows, [])
    return {row.cid: fact(lines, row) for row in rows}, saved["predictions"]["practice"]
