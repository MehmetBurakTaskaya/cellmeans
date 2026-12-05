"""Bootstrap intervals for paired comparisons across seeds."""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000
ALPHA = 0.05


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _interval(samples: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    # No interpolation: censored epoch counts are coded as inf, and a quantile
    # interpolated between a finite value and inf is undefined.
    lo, hi = np.nanquantile(samples, [alpha / 2, 1 - alpha / 2], method="inverted_cdf")
    return float(lo), float(hi)


def bootstrap_ci(values, statistic=np.mean, n_boot: int = N_BOOT, seed: int = 0):
    """Point estimate and percentile interval of a statistic of one sample.

    The statistic must accept an ``axis`` argument (np.mean, np.median).
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    with np.errstate(invalid="ignore"):
        boot = statistic(values[idx], axis=1)
    lo, hi = _interval(boot)
    return float(statistic(values)), lo, hi


def paired_diff_ci(a, b, n_boot: int = N_BOOT, seed: int = 0):
    """Mean of a - b over paired seeds, with a percentile interval."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired samples differ in length")
    return bootstrap_ci(a - b, np.mean, n_boot, seed)


def paired_ratio_ci(num, den, n_boot: int = N_BOOT, seed: int = 0):
    """Geometric mean of num / den over paired seeds, with an interval."""
    logs = np.log(np.asarray(num, dtype=np.float64)) - np.log(np.asarray(den, dtype=np.float64))
    est, lo, hi = bootstrap_ci(logs, np.mean, n_boot, seed)
    return float(np.exp(est)), float(np.exp(lo)), float(np.exp(hi))


def _mean_offdiag(matrix: np.ndarray, idx: np.ndarray) -> float:
    # A seed drawn twice would contribute ARI = 1 with itself; such pairs are
    # dropped so that the bootstrap does not inflate stability.
    sub = matrix[np.ix_(idx, idx)]
    distinct = idx[:, None] != idx[None, :]
    if not distinct.any():
        return np.nan
    return float(sub[distinct].mean())


def stability_ci(matrix: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Mean pairwise ARI between seeds, resampling seeds (not pairs).

    The m(m-1)/2 pairs share seeds and are not independent, so the unit that
    is resampled is the seed.
    """
    m = len(matrix)
    idx = _rng(seed).integers(0, m, size=(n_boot, m))
    boot = np.array([_mean_offdiag(matrix, row) for row in idx])
    lo, hi = _interval(boot)
    return _mean_offdiag(matrix, np.arange(m)), lo, hi


def stability_diff_ci(matrix_a: np.ndarray, matrix_b: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
    """Stability of a minus stability of b, the same seeds resampled for both."""
    m = len(matrix_a)
    if matrix_b.shape != matrix_a.shape:
        raise ValueError("stability matrices differ in shape")
    idx = _rng(seed).integers(0, m, size=(n_boot, m))
    boot = np.array([_mean_offdiag(matrix_a, row) - _mean_offdiag(matrix_b, row) for row in idx])
    lo, hi = _interval(boot)
    full = np.arange(m)
    return _mean_offdiag(matrix_a, full) - _mean_offdiag(matrix_b, full), lo, hi


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0):
    """Spearman correlation with a percentile interval over resampled pairs."""
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def rho(ix):
        rx, ry = rankdata(x[ix]), rankdata(y[ix])
        if rx.std() == 0 or ry.std() == 0:
            return np.nan
        return float(np.corrcoef(rx, ry)[0, 1])

    n = len(x)
    idx = _rng(seed).integers(0, n, size=(n_boot, n))
    boot = np.array([rho(row) for row in idx])
    lo, hi = _interval(boot)
    return rho(np.arange(n)), lo, hi


def first_budget_reaching(budgets, losses, target: float) -> float:
    """Smallest budget whose loss is at or below the target, or inf if none."""
    order = np.argsort(budgets)
    for i in order:
        if losses[i] <= target:
            return float(budgets[i])
    return float("inf")
