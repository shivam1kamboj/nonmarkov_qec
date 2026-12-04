"""Analytic validation V-b of the LMMSE smoother (docs/v2_design_note.md 6)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from nonmarkov_qec.decoders.smoother import (
    ar1_filter_steady_state,
    ar1_smoother_steady_state,
    lmmse_posterior,
)

SIGMA2 = 1.0
R = 0.5


def _ou_cov(n: int, tau: float) -> NDArray[np.float64]:
    k = np.arange(n)
    return SIGMA2 * np.exp(-np.abs(k[:, None] - k[None, :]) / tau)


@pytest.mark.parametrize("tau", [2.0, 20.0])
def test_riccati_filter_steady_state(tau: float) -> None:
    """Posterior variance at the chain end == steady-state Riccati P_f."""
    n = int(20 * tau + 200)
    a = np.exp(-1.0 / tau)
    q = SIGMA2 * (1 - a * a)
    post = lmmse_posterior(_ou_cov(n, tau), np.eye(n), np.full(n, R))
    p_f, _ = ar1_filter_steady_state(a, q, R)
    assert post.posterior_cov[-1, -1] == pytest.approx(p_f, rel=1e-9)


@pytest.mark.parametrize("tau", [2.0, 20.0])
def test_rts_smoother_steady_state(tau: float) -> None:
    """Posterior variance in the bulk == steady-state RTS P_s."""
    n = int(40 * tau + 400)
    a = np.exp(-1.0 / tau)
    q = SIGMA2 * (1 - a * a)
    post = lmmse_posterior(_ou_cov(n, tau), np.eye(n), np.full(n, R))
    p_s = ar1_smoother_steady_state(a, q, R)
    assert post.posterior_cov[n // 2, n // 2] == pytest.approx(p_s, rel=1e-9)


def test_batch_equals_rts_recursion() -> None:
    """Batch posterior mean == explicit Kalman filter + RTS smoother."""
    tau, n = 4.0, 60
    a = np.exp(-1.0 / tau)
    q = SIGMA2 * (1 - a * a)
    rng = np.random.default_rng(0)
    y = rng.normal(size=n)
    post = lmmse_posterior(_ou_cov(n, tau), np.eye(n), np.full(n, R))
    batch = post.gain @ y
    # Kalman forward pass, stationary prior x_0 ~ N(0, sigma^2)
    xf = np.empty(n)
    pf = np.empty(n)
    xp = np.empty(n)
    pp = np.empty(n)
    m_prev, p_prev = 0.0, SIGMA2
    for k in range(n):
        if k == 0:
            xp[k], pp[k] = 0.0, SIGMA2
        else:
            xp[k], pp[k] = a * m_prev, a * a * p_prev + q
        g = pp[k] / (pp[k] + R)
        xf[k] = xp[k] + g * (y[k] - xp[k])
        pf[k] = (1 - g) * pp[k]
        m_prev, p_prev = xf[k], pf[k]
    xs = xf.copy()
    for k in range(n - 2, -1, -1):
        j = a * pf[k] / pp[k + 1]
        xs[k] = xf[k] + j * (xs[k + 1] - xp[k + 1])
    assert np.allclose(batch, xs, atol=1e-12, rtol=0)


def test_lmmse_diagonal_and_full_noise_agree() -> None:
    p = _ou_cov(10, 3.0)
    h = np.random.default_rng(1).normal(size=(4, 10))
    a = lmmse_posterior(p, h, np.full(4, 0.3))
    b = lmmse_posterior(p, h, 0.3 * np.eye(4))
    assert np.allclose(a.gain, b.gain) and np.allclose(a.posterior_cov, b.posterior_cov)
