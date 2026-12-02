"""Paired statistics for the v2 decoder ladder (docs/v2_design_note.md section 2).

All decoders decode the *same* syndromes of each trajectory (common random
numbers), so decoder comparisons are paired over trajectories -- the Layer-2
units of the two-layer Monte Carlo, whose per-trajectory rates already fold
in Layer-1 shot noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest, norm


def paired_difference(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[float, float]:
    """Mean and standard error of the per-trajectory difference ``a - b``.

    Parameters
    ----------
    a, b
        Per-trajectory rates, shape ``(n_traj,)``.

    Returns
    -------
    (mean, se)
        ``se = std(a - b, ddof=1) / sqrt(n_traj)`` (0.0 if n_traj < 2).
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diff.size
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return float(diff.mean()), se


def one_sided_p(mean: float, se: float) -> float:
    """One-sided p-value for H1: true mean > 0 (normal approximation)."""
    if se <= 0.0:
        return 0.0 if mean > 0 else 1.0
    return float(norm.sf(mean / se))


def sign_test_p(n_pos: int, n_neg: int) -> float:
    """Exact one-sided binomial sign-test p-value for H1: P(+) > 1/2."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    return float(binomtest(n_pos, n, 0.5, alternative="greater").pvalue)


def holm(pvalues: NDArray[np.float64], alpha: float = 0.05) -> NDArray[np.bool_]:
    """Holm-Bonferroni step-down rejections at family-wise level ``alpha``.

    Returns
    -------
    ndarray of bool, same shape as ``pvalues``: True where H0 is rejected.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    m = p.size
    reject = np.zeros(m, dtype=np.bool_)
    for rank, idx in enumerate(order):
        if p[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


@dataclass(frozen=True)
class RecoveryEstimate:
    """Recovery fraction R = (p_D0 - p_D2) / (p_D0 - p_D1) with paired CI.

    Attributes
    ----------
    r
        Point estimate (ratio of means); NaN if the denominator is 0.
    ci_lo, ci_hi
        Paired-bootstrap percentile interval (NaN if undefined).
    num_mean, num_se
        Paired mean and se of ``D0 - D2`` (the decision statistic, C3).
    den_mean, den_se
        Paired mean and se of ``D0 - D1`` (the recoverable gap).
    """

    r: float
    ci_lo: float
    ci_hi: float
    num_mean: float
    num_se: float
    den_mean: float
    den_se: float

    @property
    def evaluable(self) -> bool:
        """Locked C3 rule: the recoverable gap is resolved, ``den >= 4 se``."""
        return self.den_se > 0.0 and self.den_mean >= 4.0 * self.den_se


def recovery_fraction(
    rates_blind: NDArray[np.float64],
    rates_oracle: NDArray[np.float64],
    rates_aware: NDArray[np.float64],
    *,
    rng: np.random.Generator,
    n_boot: int = 4000,
    ci: float = 0.95,
) -> RecoveryEstimate:
    """Recovery fraction with a paired bootstrap over trajectories.

    Trajectory indices are resampled jointly across the three decoders, and
    R is recomputed as a ratio of means in each resample.

    Parameters
    ----------
    rates_blind, rates_oracle, rates_aware
        Per-trajectory rates of D0, D1, D2, each shape ``(n_traj,)``.
    rng
        Generator for the bootstrap.
    n_boot, ci
        Number of resamples and central interval mass.
    """
    r0 = np.asarray(rates_blind, dtype=np.float64)
    r1 = np.asarray(rates_oracle, dtype=np.float64)
    r2 = np.asarray(rates_aware, dtype=np.float64)
    num_mean, num_se = paired_difference(r0, r2)
    den_mean, den_se = paired_difference(r0, r1)
    r = num_mean / den_mean if den_mean != 0.0 else float("nan")
    n = r0.size
    idx = rng.integers(0, n, size=(n_boot, n))
    num_b = (r0[idx] - r2[idx]).mean(axis=1)
    den_b = (r0[idx] - r1[idx]).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = num_b / den_b
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        lo = hi = float("nan")
    else:
        lo, hi = (float(x) for x in np.percentile(boots, [50 * (1 - ci), 50 * (1 + ci)]))
    return RecoveryEstimate(r, lo, hi, num_mean, num_se, den_mean, den_se)
