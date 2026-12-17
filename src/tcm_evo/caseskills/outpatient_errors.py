"""A label-blind base ranking and an error book built only from prospective training misses."""
from __future__ import annotations

import numpy as np

from .outpatient import patient_check
from .outpatient_memory import features

ERRORS = ("error_history", "error_form", "error_context", "error_diagnosis")


def correction(history, errors, rows, width, block=192):
    patient_check(history, rows)
    if len(history) and (errors.shape != (len(history), width) or not np.isfinite(errors).all()):
        raise ValueError("broken feedback book")
    result = {k: np.zeros((len(rows), width), np.float32) for k in ERRORS}
    if not history:
        return result
    views = [features(history, rows, k) for k in ("cc", "hpi", "dx", "form")]
    for start in range(0, len(rows), block):
        part = slice(start, start+block)
        c, h, d, s = ((q[part] @ x.T).toarray().clip(0., 1.) for x, q in views)
        weights = (h**3, s**4, (.55*h+.2*c+.1*d+.15*s)**4, d**4)
        for key, scores in zip(ERRORS, weights, strict=True):
            result[key][part] = (scores @ errors)/(scores.sum(1, keepdims=True)+.5)
    return result
