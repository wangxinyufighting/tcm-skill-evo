"""Label-blind state and actions for a case-written ranking skill. No gradients or case retrieval."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy import sparse

from ..io import digest
from .recipes import number
from .transfer import encoded, verify_split

# Each action defines two parts of ONE list. Missing parts preserve the current decision.
ROOT = [0., 0., 1.2, .32]
PROBES = {"uniform": ROOT, "rare": [0., 0., 1.4, .12], "single": [.35, 0., 1.2, .32],
          "pair": [0., .4, 1.2, .32], "firm": [0., .7, 1.2, .32], "mix": [.2, .2, 1.2, .32],
          "light": [.1, .15, 1.35, .14], "specific": [0., .55, 1.4, .46]}
# These are selectable states, not decisions. Thresholds come from training-only exploration.
INTERVALS = {"head": (2, 4), "clues": (20, 50), "mass": (.2, 1.35), "peak": (.20, .30),
             "agree": (.48, .66), "moves": (0, 2)}
SCOPES = [key+"_"+side for key in INTERVALS for side in ("low", "high")]


def anchors(x):
    return np.argsort(-x, axis=1, kind="stable")[:, :10]


def normalize(data, x):
    return data*np.sqrt(np.sum(x*x, axis=1, keepdims=True)/(np.sum(data*data, axis=1, keepdims=True)+1e-9))


def conditional(past, idx, targets, prior, x, ordered):
    """Estimate candidate support from anchor PAIRS. Sparse banking only on the revealed prefix."""
    pairs = sorted({tuple(sorted(ab)) for r in ordered for ab in combinations(r.tolist(), 2)})
    mapping = dict(zip(pairs, range(len(pairs)), strict=True))
    cols, ind = [], [0]
    for c in past:
        labels = sorted(idx[h] for h in c.herbs)
        cols.extend(mapping[ab] for ab in combinations(labels, 2) if ab in mapping)
        ind.append(len(cols))
    bank = sparse.csr_matrix((np.ones(len(cols), np.float32), cols, ind), shape=(len(past), len(mapping)))
    support = np.asarray(bank.sum(0)).reshape(-1, 1)
    count = (bank.T @ sparse.csr_matrix(targets)).toarray()
    # Apply shrinkage and require three observations. Anchors cannot vote for themselves.
    count -= support*prior
    count /= support+20
    count[support.ravel() < 3] = 0.
    for ab, i in mapping.items():
        count[i, list(ab)] = 0.
    out = np.zeros_like(x)
    w = np.take_along_axis(x, ordered, axis=1).clip(0)
    for a, b in combinations(range(ordered.shape[1]), 2):
        lookup = [mapping[tuple(sorted((i, j)))] for i, j in zip(ordered[:, a], ordered[:, b], strict=True)]
        out += (w[:, a]*w[:, b])[:, None]*count[lookup]
    return normalize(out, x)


def environment(past, rows, signals, draft=None):
    verify_split(past, rows)
    if not rows or not past or any(c.vocabulary != past[0].vocabulary for c in rows):
        raise ValueError("missing input or incompatible vocabulary")
    idx = {h: i for i, h in enumerate(past[0].vocabulary)}
    raw = encoded(past, idx)
    n = len(past)
    p = signals["original_prior"]
    if not np.array_equal((raw.sum(0)+.1)/(n+1), p):
        raise ValueError("different evidence prefix")
    x = (signals["original_span"]+signals["original_gap"]+signals["original_half"])/3
    if x.shape != (len(rows), len(idx)) or len(idx) < 20:
        raise ValueError("unaligned signals")
    top = anchors(x)
    base = raw.mean(0)
    cov = raw.T @ raw / n - np.outer(base, base)
    np.fill_diagonal(cov, 0.)
    weights = np.zeros_like(x)
    np.put_along_axis(weights, top, np.take_along_axis(x, top, axis=1).clip(0), axis=1)
    one = normalize((weights/(base+.01)) @ cov, x)
    two = conditional(past, idx, raw, p, x, top)
    env = {"p": p, "x": x, "one": one, "two": two}
    if draft is not None:
        env["draft"] = .09*draft["linear"] + .035*draft["reciprocal"]
        env["invalid"] = draft["invalid"]
    root = order(env, ROOT)
    strong = order(env, [0., .5, 1.2, .32])
    top20 = np.argsort(-p, kind="stable")[:20]
    env.update(head=np.isin(root[:, :5], top20).sum(1), clues=signals["original_width"].ravel(),
               mass=x.sum(1), peak=x.max(1), agree=(two*x).sum(1)/np.maximum((x*x).sum(1), 1e-8),
               moves=np.array([len(set(a[:5])-set(b[:5])) for a, b in zip(root, strong, strict=True)]))
    return env


def order(env, action):
    a, b, gain, power = action
    p = env["p"]
    z = p + gain*(env["x"] + a*env["one"] + b*env["two"])*(.13/(p+.03))**power
    if "draft" in env:
        z += env["draft"]
    if not np.isfinite(z).all():
        raise ValueError("invalid scores")
    return np.argsort(-z, axis=1, kind="stable")[:, :20]


def scope(env, key):
    if key == "all":
        return np.ones(len(env["x"]), bool)
    if key not in SCOPES:
        raise ValueError("unknown activation condition")
    signal, side = key.split("_")
    lo, hi = INTERVALS[signal]
    return env[signal] <= lo if side == "low" else env[signal] >= hi


def parse(item, local):
    if not isinstance(item, dict) or set(item) != {"lesson", "scope", "front", "back"}:
        raise ValueError("invalid fields")
    lesson, key = item["lesson"], item["scope"]
    if not isinstance(lesson, str) or not 1 <= len(lesson.strip()) <= 480:
        raise ValueError("missing lesson")
    if key not in (SCOPES if local else ["all"]):
        raise ValueError("bad scope")
    result = {"lesson": lesson.strip(), "scope": key}
    for name in ("front", "back"):
        values = item[name]
        if values is None and local:
            result[name] = None
        else:
            if not isinstance(values, list) or len(values) != 4:
                raise ValueError("invalid action")
            nums = [number(x, lo, hi) for x, (lo, hi) in zip(values, ((0, 1), (0, 1), (.5, 2.), (-.2, .6)))]
            if not all(math.isfinite(v) for v in nums) or nums[0]+nums[1] > 1.25:
                raise ValueError("invalid composition")
            result[name] = nums
    if result["front"] is None and result["back"] is None:
        raise ValueError("empty action")
    return result


def proposals(reply, local):
    if not reply.ok or not isinstance(reply.data.get("skills"), list):
        return []
    cards = {}
    for item in reply.data["skills"][:4]:
        try:
            card = parse(item, local)
        except (KeyError, ValueError, TypeError):
            continue
        key = digest({k: v for k, v in card.items() if k != "lesson"})
        cards.setdefault(key, card)
    return list(cards.values())


def replace_ranks(env, base, card):
    """Rank once. Refill positions 6..20 in first-occurrence order, even when the front changed."""
    a, b = card["front"], card["back"]
    front = base[:, :5] if a is None else order(env, a)[:, :5]
    back = base if b is None else order(env, b)
    remaining = ~(back[:, :, None] == front[:, None, :]).any(2)
    take = remaining & (remaining.cumsum(1) <= 15)
    return np.hstack((front, back[take].reshape(len(front), 15)))


def enact(env, initial, steps, keys, *, mode="agent"):
    """Return a single list and individual activation masks. No sibling evaluation input is consulted."""
    current = initial.copy()
    masks = []
    for step in steps:
        card = step["card"]
        active = scope(env, card["scope"])
        if card["scope"] != "all":
            if mode == "always":
                active = np.ones_like(active)
            elif mode == "sham":
                active = np.array([int(digest(["sham", step["stage"], k])[:12], 16)/2**48 < step["rate"]
                                   for k in keys])
        revised = replace_ranks(env, current, card)
        current = np.where(active[:, None], revised, current)
        masks.append(active)
    return current, masks
