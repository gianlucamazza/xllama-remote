# SPDX-License-Identifier: MIT
"""Small-sample statistics for the eval: no normal approximation, no dependency.

A suite of ~100 cases is too small for ``mean ± 1.96·SE`` (Bowyer et al.,
"Position: Don't use the CLT in LLM evals with fewer than a few hundred
datapoints", ICML 2025). So:

* intervals are a percentile bootstrap over **cases** (trials of one case are
  not independent), with a fixed seed so a report is reproducible;
* two reports are compared **paired** on the same cases (Miller, "Adding Error
  Bars to Evals", 2024), one outcome per case: an exact sign test on the cases
  that got better vs worse (McNemar's exact test when there is one trial per
  case) and a bootstrap interval for the mean per-case difference.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from math import comb

RESAMPLES = 2000
SEED = 1234  # fixed: the same report always gets the same interval


def sign_test(b: int, c: int) -> float:
    """Exact two-sided p-value for ``b`` vs ``c`` changed cases under H0: p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail: float = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_mean(values: Sequence[float], *, resamples: int = RESAMPLES) -> tuple[float, float]:
    """95% percentile interval of the mean of ``values`` (one value per case)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(SEED)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return (means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1])
