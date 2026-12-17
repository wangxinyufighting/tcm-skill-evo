"""Primitives for independent after-the-fact scoring of committed vignettes."""
from __future__ import annotations

import re
from itertools import combinations

from . import corpus, sitting


def correct(item, menu, key, i):
    """Recover gold by semantic option text, not by its position after shuffling."""
    original = dict(re.findall(r"([A-Z])\s*[：:]\s*([^;；]+)", corpus.payload(item["output"][i])))
    marked = set(re.findall("[A-J]", corpus.payload(item["output"][i-1])))
    gloss = {v: k for k, v in menu[key].items()}
    if not marked or not marked <= original.keys() or len(gloss) != len(original):
        raise ValueError("ambiguous answer")
    return {gloss[original[c].strip()] for c in marked}


def group_pairs(groups):
    return {pair for g in groups for pair in combinations(sorted(set(g)), 2)}


def annotated(item, menu):
    if menu != corpus.options(item):
        raise ValueError("question mismatch")
    answers = [correct(item, menu, key, i) for key, i in corpus.QUESTIONS]
    rx = corpus.components(corpus.payload(item["output"][14]))
    # This pair metric measures co-mention. A clause is not a verified pharmacological relation.
    segments = re.split(r"[;\n；。]", corpus.payload(item["output"][15]))
    pairs = group_pairs([set(corpus.components(s)) & set(rx) for s in segments])
    return answers[0], answers[1], rx, pairs


def triplet(prefix, a, b):
    return {prefix+"_n": len(a), prefix+"_ref": len(b), prefix+"_hit": len(set(a) & set(b))}


def exam_counts(p, target):
    sy, law, original, pairs = target
    d = p["answer"] if p["ok"] else {}
    guess = sitting.meds(p)
    result = {"valid": int(p["ok"]), "use": int(bool(d) and not d["借鉴"].strip().startswith("无"))}
    result.update(triplet("sy", d.get("证型选答", []), sy))
    result.update(triplet("law", d.get("治法选答", []), law))
    result.update(triplet("rx", guess, original))
    result.update(triplet("group", group_pairs([g[1:] for g in d.get("遣药", [])]), pairs))
    result["q5"] = len(set(guess[:5]) & set(original))
    return result


def ptm_counts(drugs, y, multiple, p=None):
    if len(drugs) != len(set(drugs)):
        raise ValueError("duplicate herbs")
    out = {"rx_ref": len(y)}
    if p is not None:
        out.update(triplet("rx", drugs, y))
        out.update({"valid": int(p["ok"]), "use": int(p["ok"] and not p["answer"]["借鉴"].strip().startswith("无"))})
    for k in (5, 10):
        subset = set(drugs[:k])
        best = max(multiple, key=lambda ref: len(subset.intersection(ref)))
        out.update({f"q{k}": len(subset.intersection(y)), f"m{k}": len(subset.intersection(best)),
                    f"n{k}": len(best)})
    return out
