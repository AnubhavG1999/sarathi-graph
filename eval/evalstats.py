"""Statistics for the eval: per-case outcomes, micro-averaged metrics, seeded bootstrap intervals and the exact sign
test. Standard library only. Nothing here sees message text.

A per-case outcome is a dict with integer tp, fp, fn and booleans noise (expected == []) and silent (nothing
injected). Precision and recall are micro-averaged over cases (summed tp/fp/fn); silence is the share of noise
cases where nothing was injected.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence

BOOT_SEED = 20261204
BOOT_N = 2000


def metrics(outcomes: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    tp = fp = fn = noise = silent = n = 0
    for o in outcomes:
        n += 1
        tp += o["tp"]
        fp += o["fp"]
        fn += o["fn"]
        if o["noise"]:
            noise += 1
            silent += int(o["silent"])
    return {"n": n, "noise": noise, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "silence": silent / noise if noise else None}


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default 'linear' method)."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap(outcomes: Sequence[Dict[str, Any]], n_resamples: int = BOOT_N, seed: int = BOOT_SEED,
              keys: Sequence[str] = ("precision", "recall", "silence"),
              level: float = 0.95) -> Dict[str, Optional[List[float]]]:
    """Percentile bootstrap over cases. Returns {metric: [low, high]} or None when the metric is undefined in every
    resample. Resamples where a metric is undefined (for example no predictions, so no precision) are left out of
    that metric's interval. The same seed and outcomes always give the same intervals."""
    out: Dict[str, Optional[List[float]]] = {k: None for k in keys}
    m = len(outcomes)
    if m == 0:
        return out
    rng = random.Random(seed)
    vals: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_resamples):
        sample = [outcomes[rng.randrange(m)] for _ in range(m)]
        mt = metrics(sample)
        for k in keys:
            if mt[k] is not None:
                vals[k].append(mt[k])
    a = (1.0 - level) / 2
    for k in keys:
        v = sorted(vals[k])
        if v:
            out[k] = [round(_quantile(v, a), 3), round(_quantile(v, 1 - a), 3)]
    return out


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test (binomial, p = 0.5) on wins vs losses; ties are dropped beforehand.
    Returns 1.0 when there are no untied pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def rounded(m: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
