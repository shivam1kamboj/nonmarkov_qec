"""Linear minimum-mean-square-error (LMMSE) smoothing for the D2 decoder.

Design note: docs/v2_design_note.md section 3.5 and validation V-b.

The batch posterior used by the correlation-aware decoder is the LMMSE
estimate of a latent vector ``x`` (prior mean ``mu``, covariance ``P``) from
linear observations ``y = H x + v`` with ``Cov(v) = R``:

    x_hat = mu + K (y - H mu),    K = P H^T (H P H^T + R)^{-1},
    Cov(x | y) = P - K H P.

For a single Ornstein-Uhlenbeck (AR(1)) state observed with Gaussian noise,
this batch solution coincides with the Kalman filter (Kalman 1960) followed by
the Rauch-Tung-Striebel smoother (Rauch, Tung & Striebel 1965); for a general
known covariance it is the Gaussian-process posterior (Rasmussen & Williams
2006, ch. 2). Without Gaussianity it is still the best *linear* estimator
given the first two moments (Anderson & Moore 1979, ch. 5).

The steady-state helpers below give the closed-form Riccati solutions used by
the analytic validation tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LinearPosterior:
    """LMMSE gain and posterior covariance.

    Attributes
    ----------
    gain
        ``K``, shape ``(n_latent, n_obs)``.
    posterior_cov
        ``P - K H P``, shape ``(n_latent, n_latent)``.
    """

    gain: NDArray[np.float64]
    posterior_cov: NDArray[np.float64]


def lmmse_posterior(
    prior_cov: NDArray[np.float64],
    obs_matrix: NDArray[np.float64],
    obs_noise_cov: NDArray[np.float64],
) -> LinearPosterior:
    """Batch LMMSE gain and posterior covariance (Anderson & Moore 1979, ch. 5).

    Parameters
    ----------
    prior_cov
        ``P``, shape ``(n_latent, n_latent)``, symmetric positive semidefinite.
    obs_matrix
        ``H``, shape ``(n_obs, n_latent)``.
    obs_noise_cov
        ``R``, shape ``(n_obs, n_obs)`` or ``(n_obs,)`` for a diagonal ``R``.

    Returns
    -------
    LinearPosterior
        ``gain`` of shape ``(n_latent, n_obs)``; ``posterior_cov`` of shape
        ``(n_latent, n_latent)``.
    """
    r = np.asarray(obs_noise_cov, dtype=np.float64)
    if r.ndim == 1:
        r = np.diag(r)
    hp = obs_matrix @ prior_cov
    s = hp @ obs_matrix.T + r
    # K = P H^T S^{-1} = (S^{-1} H P)^T, S symmetric.
    gain = np.linalg.solve(s, hp).T
    post = prior_cov - gain @ hp
    return LinearPosterior(gain=np.asarray(gain), posterior_cov=np.asarray(post))


def ar1_filter_steady_state(a: float, q: float, r: float) -> tuple[float, float]:
    """Steady-state Kalman variances for x_{k+1} = a x_k + w, y_k = x_k + v.

    Solves the scalar discrete algebraic Riccati equation (Anderson & Moore
    1979, ch. 4). With predicted variance ``M`` and filtered variance
    ``P_f = M r / (M + r)``, the fixed point ``M = a^2 P_f + q`` is the
    positive root of ``M^2 + M (r (1 - a^2) - q) - q r = 0``.

    Parameters
    ----------
    a
        AR(1) coefficient (``exp(-dt / tau_c)`` for OU).
    q
        Process-noise variance ``Var(w)``.
    r
        Observation-noise variance ``Var(v)``.

    Returns
    -------
    (P_f, M)
        Steady-state filtered and one-step-predicted variances.
    """
    b = r * (1.0 - a * a) - q
    m_pred = 0.5 * (-b + math.sqrt(b * b + 4.0 * q * r))
    p_f = m_pred * r / (m_pred + r)
    return p_f, m_pred


def ar1_smoother_steady_state(a: float, q: float, r: float) -> float:
    """Steady-state RTS smoothed variance for the AR(1) model above.

    RTS recursion (Rauch, Tung & Striebel 1965):
    ``P_s = P_f + J^2 (P_s' - M)`` with ``J = a P_f / M``. At steady state
    ``P_s' = P_s``, giving ``P_s = (P_f - J^2 M) / (1 - J^2)``.
    """
    p_f, m_pred = ar1_filter_steady_state(a, q, r)
    j = a * p_f / m_pred
    return (p_f - j * j * m_pred) / (1.0 - j * j)
