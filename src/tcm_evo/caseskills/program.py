"""Bounded, non-Python skill interpreter and revealed evidence notebooks."""
from __future__ import annotations

import ast
import operator
import re
from array import array
from collections import Counter
from functools import lru_cache

import numpy as np

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: np.divide, ast.Pow: np.power}
FUNCTIONS = {"sqrt": np.sqrt, "log": np.log, "log1p": np.log1p, "abs": np.abs,
             "exp": np.exp, "min": np.minimum, "max": np.maximum, "tanh": np.tanh}
SIGNALS = set("PNCLKS")
ACTIONS = set("PABXQWYJDR")


@lru_cache(maxsize=256)
def expression(source, signals, errors=False, context=False):
    """Compile a small arithmetic tree to closures. No eval, calls to Python or indexing."""
    if not isinstance(source, str) or len(source) > 350:
        raise ValueError("invalid length")
    tree = ast.parse(source.strip(), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 145:
        raise ValueError("too many operations")

    def parse(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 10000:
            return lambda _: float(node.value)
        available = SIGNALS | set("MFUV") if errors else SIGNALS
        if context:
            available = available | {"Z"}
        if isinstance(node, ast.Name) and node.id in (available if signals else ACTIONS):
            return operator.itemgetter(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            child = parse(node.operand)
            return lambda env: -child(env)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            lhs, rhs, op = parse(node.left), parse(node.right), OPS[type(node.op)]
            return lambda env: op(lhs(env), rhs(env))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = FUNCTIONS.get(node.func.id)
            if fn is not None and len(node.args) == fn.nin:
                args = [parse(arg) for arg in node.args]
                return lambda env: fn(*(a(env) for a in args))
        raise ValueError("unsupported syntax")

    return parse(tree.body)


def parse_skills(result, *, errors=False, repair=False, context=False):
    valid = []
    if not result.ok or not isinstance(result.data.get("skills"), list):
        return valid
    for obj in result.data["skills"][:4]:
        try:
            card = {k: obj[k] for k in ("lesson", "evidence", "rank")}
            if not all(isinstance(s, str) and 0 < len(s) <= 350 for s in card.values()):
                continue
            expression(card["evidence"], True, errors, context)
            expression(card["rank"], False)
            required = "Z" if context else "MF" if repair else "C"
            if not any(c in card["evidence"] for c in required):
                continue
            if not any(c in card["rank"] for c in "ABXQWY"):
                continue
            valid.append(card)
        except (ValueError, TypeError, KeyError, SyntaxError, RecursionError):
            continue
    return valid


def triggers(text, cues):
    # K for a symptom, S for the joint symptom group, T for text fragments.
    yield "S" + " ".join(sorted(cues))
    for cue in sorted(cues):
        yield "K" + cue
    words = set()
    for segment in re.findall(r"[\u3400-\u9fff]+", text):
        for n in (1, 2, 3, 4):
            words.update(segment[i:i+n] for i in range(len(segment)-n+1))
    for word in sorted(words):
        yield "T" + word


class Notebook:
    """Sufficient evidence for each reusable trigger. No retrievable case or prescription."""
    def __init__(self, vocabulary):
        self.vocab = vocabulary
        self.idx = {h: i for i, h in enumerate(vocabulary)}
        self.seen = set()
        self.support = Counter()
        self.hits = {}
        self.total = np.zeros(len(vocabulary), dtype=np.float32)

    def observe(self, case, herbs, *, revealed):
        if not revealed or case.split != "train" or case.cid in self.seen:
            raise ValueError("expected a newly revealed training case")
        indices = sorted({self.idx[h] for h in herbs})
        self.seen.add(case.cid)
        self.total[indices] += 1
        for trigger in triggers(case.text, case.cues):
            self.support[trigger] += 1
            # Keep sparse counts as a bag of label IDs. Switch busy cells to dense counts.
            cell = self.hits.get(trigger)
            if cell is None:
                self.hits[trigger] = array("H", indices)
            elif isinstance(cell, array):
                cell.extend(indices)
                if len(cell) > len(self.vocab) // 2:
                    self.hits[trigger] = np.bincount(cell, minlength=len(self.vocab)).astype(np.float32)
            else:
                cell[indices] += 1

    def counts(self, t):
        cell = self.hits[t]
        if isinstance(cell, array):
            return np.bincount(cell, minlength=len(self.vocab)).astype(np.float32)
        return cell

    def evidence(self, case, draft=(), *, text=True, placebo=None):
        if case.cid in self.seen:
            raise ValueError("self exposure: case already observed")
        desc, cues = (case.text if text else ""), case.cues
        if placebo is not None:
            desc, cues = placebo
        cells = [t for t in triggers(desc, cues) if self.support[t] >= 3]
        counts = np.zeros((len(cells), len(self.vocab)), dtype=np.float32)
        for i, t in enumerate(cells):
            counts[i] = self.counts(t)
        cols = np.array([(self.support[t], len(t)-1, t[0] == "K", t[0] == "S")
                         for t in cells], dtype=np.float32).reshape(-1, 4)
        prior = (self.total + 0.1) / (len(self.seen) + 1)
        d = np.zeros_like(prior)
        r = np.zeros_like(prior)
        for rank, h in enumerate(draft[:20], 1):
            if h in self.idx:
                d[self.idx[h]] = (21 - rank) / 20
                r[self.idx[h]] = 1 / rank
        return {"P": prior, "C": counts, "N": cols[:, 0:1], "L": cols[:, 1:2],
                "K": cols[:, 2:3], "S": cols[:, 3:4]}, d, r, cells

    def scores(self, skill, observation, *, use_draft=True):
        signals, d, r, _cells = observation
        prior = signals["P"]
        with np.errstate(all="ignore"):
            errors = skill.get("errors", False)
            context = skill.get("context", False)
            fn = expression(skill["evidence"], True, errors, context)
            e = np.broadcast_to(fn(signals), signals["C"].shape)
            if skill.get("center"):
                # Null intervention: same support, type, length, and prior, zero association.
                null = {**signals, "C": signals["N"] * prior}
                if errors:
                    null.update(M=signals["N"] * signals["U"], F=signals["N"] * signals["V"])
                if context:
                    null["Z"] = 0.
                e = e - fn(null)
            if not np.isfinite(e).all():
                return None
            joint = signals["S"].ravel() > 0
            kw = signals["K"].ravel() > 0
            text = ~(joint | kw)
            a, b, x = e[text], e[kw], e[joint]
            env = {"P": prior, "A": a.sum(axis=0), "B": b.sum(axis=0), "X": x.sum(axis=0),
                   "Q": a.max(axis=0, initial=0), "W": float(len(a)), "Y": float(len(b)),
                   "J": float(signals["N"][joint].sum()),
                   "D": d if use_draft else 0., "R": r if use_draft else 0.}
            scores = np.broadcast_to(expression(skill["rank"], False)(env), prior.shape)
            if skill.get("repair"):
                change = self.scores(skill["repair"], observation, use_draft=use_draft)
                if change is None:
                    return None
                scores = scores + change
            return scores if np.isfinite(scores).all() else None

    def ranking(self, scores, restrict=None):
        if scores is None or scores.max() == scores.min():
            return []
        order = np.argsort(-scores, kind="stable")
        if restrict is not None:
            # Fixed pool intervention. Break ties by vocabulary, never by the original rank.
            pool = set(restrict)
            return [self.vocab[i] for i in order if self.vocab[i] in pool][:20]
        return [self.vocab[i] for i in order[:20]]

    def execute(self, skill, observation, *, use_draft=True, restrict=None):
        return self.ranking(self.scores(skill, observation, use_draft=use_draft), restrict)
