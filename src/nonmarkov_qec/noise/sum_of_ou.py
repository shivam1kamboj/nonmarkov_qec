"""Sum-of-OU process sampler for approximating 1/f noise.

Implements SumOfOUProcess, which sums N independent Ornstein-Uhlenbeck
processes with logarithmically-spaced correlation times to approximate
a 1/f power spectrum over a target frequency band.

Construction follows docs/sum_of_ou.md. The summed process is:

    X_sum(t) = sum_{j=1}^{N} X_j(t),    X_j ~ OU(tau_j, sigma_j)

with log-spaced tau_j and equal per-component variance (v1 weighting):

    sigma_j = sigma_total / sqrt(N)

References
----------
- docs/sum_of_ou.md — design note for this module.
- Kogan, "Electronic Noise and Fluctuations in Solids", Cambridge (1996) —
  standard treatment of 1/f from summed Lorentzians.
- Gillespie, Phys. Rev. E 54, 2084 (1996) — exact-update OU recursion.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess


class SumOfOUProcess:
    """Sum of N independent OU processes approximating a 1/f power spectrum.

    The summed process is:

        X_sum(t) = sum_{j=1}^{N} X_j(t),    X_j ~ OU(tau_j, sigma_j)

    Correlation times tau_j are log-spaced between tau_min and tau_max.
    Per-component standard deviation is sigma_j = sigma_total / sqrt(N)
    (v1 equal-variance weighting), so Var(X_sum) = sigma_total^2.

    The power spectrum approximates 1/f between the corner frequencies
    f_low = 1/(2*pi*tau_max) and f_high = 1/(2*pi*tau_min). See
    docs/sum_of_ou.md for the analytic spectrum and autocorrelation.

    Parameters
    ----------
    tau_min
        Shortest correlation time (sets the high-frequency edge of the
        1/f band). Must be > 0 and < tau_max.
    tau_max
        Longest correlation time (sets the low-frequency edge of the
        1/f band). Must be > tau_min.
    n_components
        Number of OU components N. Must be >= 1. A rule of thumb of
        >= 2-3 components per decade keeps the 1/f slope within ~a few
        percent across the band.
    sigma_total
        Total stationary standard deviation of the summed process.
        Must be > 0.

    Attributes
    ----------
    tau_min, tau_max, n_components, sigma_total
        As given.
    taus : ndarray of shape (n_components,)
        Log-spaced correlation times tau_j.
    sigmas : ndarray of shape (n_components,)
        Per-component standard deviations sigma_j = sigma_total / sqrt(N).
    """

    def __init__(
        self,
        tau_min: float,
        tau_max: float,
        n_components: int,
        sigma_total: float,
    ) -> None:
        if tau_min <= 0:
            raise ValueError(f"tau_min must be > 0, got {tau_min}")
        if tau_max <= 0:
            raise ValueError(f"tau_max must be > 0, got {tau_max}")
        if tau_min >= tau_max:
            raise ValueError(f"tau_min must be < tau_max, got {tau_min} >= {tau_max}")
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        if sigma_total <= 0:
            raise ValueError(f"sigma_total must be > 0, got {sigma_total}")

        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.n_components = int(n_components)
        self.sigma_total = float(sigma_total)

        self.taus: NDArray[np.float64] = np.logspace(
            np.log10(self.tau_min),
            np.log10(self.tau_max),
            num=self.n_components,
            dtype=np.float64,
        )
        sigma_j = self.sigma_total / np.sqrt(self.n_components)
        self.sigmas: NDArray[np.float64] = np.full(
            self.n_components, sigma_j, dtype=np.float64
        )

    @classmethod
    def from_frequency_band(
        cls,
        f_min: float,
        f_max: float,
        n_components: int,
        sigma_total: float,
    ) -> SumOfOUProcess:
        """Construct a SumOfOUProcess from a target 1/f frequency band.

        Converts a frequency band [f_min, f_max] to a correlation-time range
        via the corner-frequency relation f = 1 / (2 * pi * tau):

            tau_min = 1 / (2 * pi * f_max)   (high frequency -> short tau)
            tau_max = 1 / (2 * pi * f_min)   (low frequency  -> long tau)

        Note the inversion: f_max (the high-frequency edge of the band) maps
        to the *shortest* correlation time, and f_min maps to the longest.
        All remaining validation and construction are delegated to the core
        constructor.

        Parameters
        ----------
        f_min
            Lower edge of the target 1/f band (Hz or consistent units).
            Must be > 0 and < f_max.
        f_max
            Upper edge of the target 1/f band. Must be > 0 and > f_min.
        n_components
            Number of OU components. Passed through to the core constructor.
        sigma_total
            Total stationary standard deviation of the summed process.
            Passed through to the core constructor.

        Returns
        -------
        SumOfOUProcess
            Constructed with tau_min = 1/(2*pi*f_max) and
            tau_max = 1/(2*pi*f_min).
        """
        if f_min <= 0:
            raise ValueError(f"f_min must be > 0, got {f_min}")
        if f_max <= 0:
            raise ValueError(f"f_max must be > 0, got {f_max}")
        if f_min >= f_max:
            raise ValueError(f"f_min must be < f_max, got {f_min} >= {f_max}")

        tau_min = 1.0 / (2.0 * np.pi * f_max)
        tau_max = 1.0 / (2.0 * np.pi * f_min)
        return cls(tau_min, tau_max, n_components, sigma_total)

    def sample(
        self,
        n_steps: int,
        dt: float,
        n_trajectories: int = 1,
        rng: np.random.Generator | None = None,
        x0: float | NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Sample trajectories of the sum-of-OU process.

        Parameters
        ----------
        n_steps
            Number of time steps (excluding the initial point).
        dt
            Time step size. Same units as tau_min / tau_max.
        n_trajectories
            Number of independent trajectories.
        rng
            NumPy random generator. If None, a fresh default_rng() is used.
            Pass a seeded generator for reproducible results. A single rng
            is threaded through all components so the full sum is
            reproducible from one seed.
        x0
            Not supported in v1. Must be None. The summed process has no
            unique decomposition of a scalar initial value across N
            components with different relaxation rates; each component
            instead draws from its own stationary distribution N(0, sigma_j^2),
            giving X_sum(0) ~ N(0, sigma_total^2). Pass x0=None or omit it.
            A NotImplementedError is raised if x0 is not None.
            Kept in the signature for API consistency with OUProcess.sample().

        Returns
        -------
        ndarray of shape (n_trajectories, n_steps + 1)
            Sampled trajectories of X_sum, including the initial point at index 0.

        Notes
        -----
        Components are sampled in the order they appear in self.taus
        (ascending tau). This ordering determines each component's share of
        random draws from the shared rng; results are fully reproducible
        from one seed but will differ if n_components or tau_min/tau_max change.
        """
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps}")
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if x0 is not None:
            raise NotImplementedError(
                "x0 is not supported in v1. The summed process has no unique "
                "decomposition of an initial value across components with "
                "different relaxation rates. Omit x0 or pass None."
            )

        if rng is None:
            rng = np.random.default_rng()

        out = np.zeros((n_trajectories, n_steps + 1), dtype=np.float64)

        for tau_j, sigma_j in zip(self.taus, self.sigmas, strict=True):
            component = OUProcess(tau_c=tau_j, sigma=sigma_j)
            out += component.sample(
                n_steps=n_steps,
                dt=dt,
                n_trajectories=n_trajectories,
                rng=rng,
                x0=None,
            )

        return out

    def autocovariance(self, lags: NDArray[np.float64] | float) -> NDArray[np.float64]:
        """Stationary autocovariance C(lag) = sum_j sigma_j^2 exp(-|lag| / tau_j).

        Sum of the component OU autocovariances, by independence of the
        components (docs/sum_of_ou.md, "Analytic spectrum"). Added in v2 for
        the correlation-aware decoder's prior (docs/v2_design_note.md 3.1).

        Parameters
        ----------
        lags
            Time lags, same units as tau_min / tau_max (scalar or array).

        Returns
        -------
        ndarray
            Same shape as ``np.asarray(lags)``.
        """
        lag = np.abs(np.asarray(lags, dtype=np.float64))
        out = np.zeros_like(lag)
        for tau_j, sigma_j in zip(self.taus, self.sigmas, strict=True):
            out = out + sigma_j**2 * np.exp(-lag / tau_j)
        return out


class LorentzianSumProcess:
    """Weighted sum of independent OU components (a general Lorentzian mixture).

    ``X(t) = sum_j X_j(t)``, ``X_j ~ OU(tau_j, sigma_j)`` with arbitrary
    per-component weights, generalising :class:`SumOfOUProcess` (equal
    weights). Spectrum ``S(f) = sum_j 2 sigma_j^2 tau_j / (1 + (2 pi f tau_j)^2)``
    and autocovariance ``C(lag) = sum_j sigma_j^2 exp(-|lag| / tau_j)``
    (docs/sum_of_ou.md). Added in v2 for fitting a measured S(f)
    (docs/v2_design_note.md section 4).

    Parameters
    ----------
    taus
        Component correlation times, shape ``(N,)``, all > 0.
    sigmas
        Component standard deviations, shape ``(N,)``, all >= 0, not all 0.
    """

    def __init__(self, taus: NDArray[np.float64], sigmas: NDArray[np.float64]) -> None:
        t = np.asarray(taus, dtype=np.float64)
        s = np.asarray(sigmas, dtype=np.float64)
        if t.shape != s.shape or t.ndim != 1 or t.size == 0:
            raise ValueError("taus and sigmas must be non-empty 1-D arrays of equal length")
        if np.any(t <= 0):
            raise ValueError("all taus must be > 0")
        if np.any(s < 0) or not np.any(s > 0):
            raise ValueError("sigmas must be >= 0 and not all zero")
        keep = s > 0
        self.taus: NDArray[np.float64] = t[keep]
        self.sigmas: NDArray[np.float64] = s[keep]
        self.sigma_total = float(np.sqrt(np.sum(self.sigmas**2)))

    @classmethod
    def from_psd(
        cls,
        freqs: NDArray[np.float64],
        psd: NDArray[np.float64],
        *,
        n_components: int | None = None,
        sigma_total: float = 1.0,
    ) -> LorentzianSumProcess:
        """Fit a sampled PSD with log-spaced Lorentzians by non-negative least squares.

        Correlation times are log-spaced over ``[1/(2 pi f_max), 1/(2 pi
        f_min)]`` with ``n_components`` (default ``max(2, ceil(5 * decades))``: a
        finer grid than the 2.5/decade used for band edges, because a
        measured spectrum need not be 1/f and NNLS prunes unused components;
        docs/sum_of_ou.md, docs/v2_design_note.md section 4). The fit minimises the
        *relative* residual ``sum_f (model(f)/psd(f) - 1)^2`` with
        non-negative component variances (scipy NNLS), then rescales to total
        variance ``sigma_total^2`` -- only the spectral SHAPE matters, since
        sigma cancels in the injection map.

        Parameters
        ----------
        freqs
            Positive frequencies, shape ``(K,)``, in 1 / (time unit of dt).
        psd
            Positive one-sided PSD values at ``freqs``, shape ``(K,)`` (any
            overall scale).
        n_components
            Number of log-spaced Lorentzians.
        sigma_total
            Total stationary standard deviation of the fitted process.
        """
        from scipy.optimize import nnls

        f = np.asarray(freqs, dtype=np.float64)
        s = np.asarray(psd, dtype=np.float64)
        if f.shape != s.shape or f.ndim != 1 or f.size < 2:
            raise ValueError("freqs and psd must be 1-D arrays of equal length >= 2")
        if np.any(f <= 0) or np.any(s <= 0):
            raise ValueError("freqs and psd must be positive")
        f_min, f_max = float(f.min()), float(f.max())
        decades = np.log10(f_max / f_min)
        n = n_components if n_components is not None else max(2, int(np.ceil(5.0 * decades)))
        if n < 1:
            raise ValueError("n_components must be >= 1")
        taus = np.logspace(
            np.log10(1.0 / (2 * np.pi * f_max)), np.log10(1.0 / (2 * np.pi * f_min)), n
        )
        basis = 2.0 * taus[None, :] / (1.0 + (2.0 * np.pi * f[:, None] * taus[None, :]) ** 2)
        weights, _ = nnls(basis / s[:, None], np.ones_like(s))
        if not np.any(weights > 0):
            raise ValueError("PSD fit produced no positive component")
        var = weights * sigma_total**2 / weights.sum()
        return cls(taus, np.sqrt(var))

    def sample(
        self,
        n_steps: int,
        dt: float,
        n_trajectories: int = 1,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """Sample trajectories, shape ``(n_trajectories, n_steps + 1)``.

        Components are sampled in order of ``taus`` from one shared ``rng``
        (exact OU update, Gillespie 1996); each starts stationary.
        """
        if rng is None:
            rng = np.random.default_rng()
        out = np.zeros((n_trajectories, n_steps + 1), dtype=np.float64)
        for tau_j, sigma_j in zip(self.taus, self.sigmas, strict=True):
            out += OUProcess(tau_c=float(tau_j), sigma=float(sigma_j)).sample(
                n_steps=n_steps, dt=dt, n_trajectories=n_trajectories, rng=rng
            )
        return out

    def autocovariance(self, lags: NDArray[np.float64] | float) -> NDArray[np.float64]:
        """``C(lag) = sum_j sigma_j^2 exp(-|lag| / tau_j)``; same shape as ``lags``."""
        lag = np.abs(np.asarray(lags, dtype=np.float64))
        out = np.zeros_like(lag)
        for tau_j, sigma_j in zip(self.taus, self.sigmas, strict=True):
            out = out + sigma_j**2 * np.exp(-lag / tau_j)
        return out

    def psd(self, freqs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Two-sided-convention Lorentzian sum ``sum_j 2 sigma_j^2 tau_j / (1 + (2 pi f tau_j)^2)``."""
        f = np.asarray(freqs, dtype=np.float64)
        return np.asarray(
            np.sum(
                2 * self.sigmas[None, :] ** 2 * self.taus[None, :]
                / (1 + (2 * np.pi * f[:, None] * self.taus[None, :]) ** 2),
                axis=1,
            ),
            dtype=np.float64,
        )
