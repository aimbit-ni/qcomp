"""Small statistics helpers (qcomp): exact Poisson (Garwood) confidence intervals without scipy."""
from __future__ import annotations

import math


def _poisson_cdf(k: int, mu: float) -> float:
    """P(X <= k) for X ~ Poisson(mu)."""
    if mu <= 0:
        return 1.0
    total = 0.0
    log_term = -mu
    for i in range(k + 1):
        if i:
            log_term += math.log(mu) - math.log(i)
        total += math.exp(log_term)
    return min(1.0, total)


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


_Z975 = 1.959963984540054


def garwood(k: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided (1 - alpha) interval for the mean of a Poisson count k: exact (Garwood) for k < 100; for k >= 100
    the Wilson-Hilferty approximation of the chi-square quantiles (relative error < 1 %), since the exact CDF sum is
    O(k) per evaluation."""
    if k < 0:
        raise ValueError("count must be >= 0")
    if k >= 100 and abs(alpha - 0.05) < 1e-12:
        z = _Z975
        lower = k * (1 - 1 / (9 * k) - z / (3 * math.sqrt(k))) ** 3
        m = k + 1
        upper = m * (1 - 1 / (9 * m) + z / (3 * math.sqrt(m))) ** 3
        return lower, upper
    hi_start = max(10.0, 5.0 * (k + 10))
    upper = _bisect(lambda mu: _poisson_cdf(k, mu) <= alpha / 2, 0.0, hi_start)
    if k == 0:
        return 0.0, upper
    lower = _bisect(lambda mu: 1.0 - _poisson_cdf(k - 1, mu) >= alpha / 2, 0.0, hi_start)
    return lower, upper
