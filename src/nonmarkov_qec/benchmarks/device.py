"""Device-calibration entry point: measured parameters in, configured noise model out.

Design note: docs/v2_design_note.md sections 4-5.

A :class:`DeviceCalibration` holds the parameter sheet (section 4) in SI
units. :func:`from_device_calibration` converts it to the harness clock
(one circuit moment, dt = 1) using the moment duration ``t_moment``:

    tau [moments]     = tau [s] / t_moment
    f   [1/moment]    = f [Hz] * t_moment

and returns a :class:`NoiseModelConfig` whose ``run_point`` evaluates the
paired decoder ladder (:func:`run_point_v2`) for that device. Because sigma
cancels in the injection map (alpha = m p_b / sigma, docs/benchmarking.md),
every process is built with unit total variance; only its temporal SHAPE
and the relative fluctuation ``m`` matter.

Exactly one temporal description is required: a single correlation time
``tau_c`` (OU), a 1/f band ``f_band`` (sum-of-OU, ``ceil(2.5 * decades)``
components, docs/sum_of_ou.md), or a sampled spectrum ``psd`` (NNLS
Lorentzian fit, :meth:`LorentzianSumProcess.from_psd`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nonmarkov_qec.benchmarks.sweep_v2 import PointResult, run_point_v2
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import Placement, SampledProcess
from nonmarkov_qec.noise.sum_of_ou import LorentzianSumProcess, SumOfOUProcess


def _check_prob(name: str, value: float) -> None:
    if not 0.0 <= value < 0.5:
        raise ValueError(f"{name} must be in [0, 0.5), got {value}")


@dataclass(frozen=True)
class DeviceCalibration:
    """Measured noise parameters of a device (design note section 4), SI units.

    Attributes
    ----------
    p_gate
        Mean per-gate dephasing probability (maps to ``p_0``).
    p_meas
        Mean readout assignment error.
    m
        Relative fluctuation ``std(p) / mean(p)``.
    t_moment
        Duration of one circuit moment (gate layer), seconds.
    p_2q
        Mean extra per-qubit dephasing per two-qubit gate; ``None`` disables
        the A2 placement.
    tau_c
        Correlation time of the rate fluctuation, seconds (OU).
    f_band
        ``(f_min, f_max)`` of a 1/f band, Hz (sum-of-OU).
    psd
        ``(freqs [Hz], S(f))`` sampled spectrum, each shape ``(K,)``; any
        overall scale (Lorentzian NNLS fit).
    rho
        Equal-time cross-qubit correlation of the fluctuations (A3).
    modulate_readout
        Whether readout errors fluctuate with the field (A1).
    """

    p_gate: float
    p_meas: float
    m: float
    t_moment: float
    p_2q: float | None = None
    tau_c: float | None = None
    f_band: tuple[float, float] | None = None
    psd: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    rho: float = 0.0
    modulate_readout: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.p_gate < 0.5:
            raise ValueError(f"p_gate must be in (0, 0.5), got {self.p_gate}")
        _check_prob("p_meas", self.p_meas)
        if self.p_2q is not None:
            _check_prob("p_2q", self.p_2q)
        if self.m < 0:
            raise ValueError(f"m must be >= 0, got {self.m}")
        if self.t_moment <= 0:
            raise ValueError(f"t_moment must be > 0, got {self.t_moment}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")
        given = [x is not None for x in (self.tau_c, self.f_band, self.psd)]
        if sum(given) != 1:
            raise ValueError(
                "give exactly one temporal description: tau_c, f_band or psd "
                f"(got {sum(given)})"
            )
        if self.tau_c is not None and self.tau_c <= 0:
            raise ValueError(f"tau_c must be > 0, got {self.tau_c}")
        if self.f_band is not None:
            f_min, f_max = self.f_band
            if not 0.0 < f_min < f_max:
                raise ValueError(f"f_band must satisfy 0 < f_min < f_max, got {self.f_band}")

    @classmethod
    def from_series(
        cls,
        t: NDArray[np.float64],
        p_series: NDArray[np.float64],
        *,
        p_meas: float,
        t_moment: float,
        p_2q: float | None = None,
        rho: float = 0.0,
        modulate_readout: bool = True,
    ) -> DeviceCalibration:
        """Fit ``(p_gate, m, tau_c)`` from a repeated-calibration series ``p(t)``.

        - ``p_gate = mean(p)``, ``m = std(p, ddof=1) / mean(p)``.
        - ``tau_c``: exponential fit to the normalized sample autocorrelation
          ``rho(k)`` over lags ``1..k_e``, where ``k_e`` is the first lag with
          ``rho(k) < 1/e``. The fit ``log rho(k) = c - k dt / tau_c`` keeps an
          intercept so a white measurement-noise floor (which lowers every
          lag > 0 by the same factor) does not bias ``tau_c``. The noise does
          inflate ``m``; subtract its variance first if it is not small.

        Parameters
        ----------
        t
            Uniformly spaced sample times, seconds, shape ``(N,)``, N >= 16.
        p_series
            Measured probabilities at ``t``, shape ``(N,)``.
        p_meas, t_moment, p_2q, rho, modulate_readout
            Passed through (see the class attributes).

        Raises
        ------
        ValueError
            Non-uniform sampling, non-positive mean, or a decay faster than
            two samples (``tau_c`` unresolved: sample faster).
        """
        tt = np.asarray(t, dtype=np.float64)
        p = np.asarray(p_series, dtype=np.float64)
        if tt.ndim != 1 or tt.shape != p.shape or tt.size < 16:
            raise ValueError("t and p_series must be 1-D, equal length, >= 16 samples")
        steps = np.diff(tt)
        dt = float(steps.mean())
        if dt <= 0 or not np.allclose(steps, dt, rtol=1e-6, atol=0.0):
            raise ValueError("t must be uniformly spaced and increasing")
        mean = float(p.mean())
        if mean <= 0:
            raise ValueError("mean of p_series must be > 0")
        m = float(p.std(ddof=1) / mean)
        x = p - mean
        n = x.size
        nfft = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(x, nfft)
        acov = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
        acf = acov / acov[0]
        below = np.flatnonzero(acf[1:] < math.exp(-1.0))
        k_e = int(below[0]) + 1 if below.size else n - 1
        lags = np.arange(1, k_e + 1)
        lags = lags[acf[lags] > 0]
        if lags.size < 2:
            raise ValueError("autocorrelation decays within ~1 sample: tau_c unresolved")
        slope, _ = np.polyfit(lags * dt, np.log(acf[lags]), 1)
        if slope >= 0:
            raise ValueError("autocorrelation does not decay: tau_c unresolved")
        return cls(
            p_gate=mean,
            p_meas=p_meas,
            m=m,
            t_moment=t_moment,
            p_2q=p_2q,
            tau_c=float(-1.0 / slope),
            rho=rho,
            modulate_readout=modulate_readout,
        )


@dataclass(frozen=True)
class NoiseModelConfig:
    """A device's noise model on the harness clock (returned by :func:`from_device_calibration`).

    Attributes
    ----------
    process
        Unit-variance noise process in moment units (dt = 1).
    model
        Arm label: ``"ou"``, ``"sum_of_ou"`` or ``"psd_fit"``.
    placement
        Noise placement (A1 if readout is modulated, A2 if ``p_2q`` given,
        A3 via ``rho``).
    p_0, p_meas, p_2q, m
        Base probabilities and modulation depth.
    tau_c
        Correlation time in moments (NaN unless the device gave ``tau_c``).
    rounds
        QEC rounds (``None``: ``rounds = distance``).
    """

    process: SampledProcess
    model: str
    placement: Placement
    p_0: float
    p_meas: float
    p_2q: float | None
    m: float
    tau_c: float
    rounds: int | None

    def run_point(
        self,
        distance: int,
        *,
        shots: int,
        n_traj: int,
        seed: int,
        decoders: Sequence[str] = ("blind",),
    ) -> PointResult:
        """Evaluate this device at one code distance (paired two-layer MC).

        Thin wrapper over :func:`run_point_v2` with sigma = 1.
        """
        return run_point_v2(
            self.process,
            self.model,
            distance,
            self.p_0,
            m=self.m,
            sigma=1.0,
            placement=self.placement,
            p_meas=self.p_meas,
            p_2q=self.p_2q,
            rounds=self.rounds,
            shots=shots,
            n_traj=n_traj,
            seed=seed,
            decoders=decoders,
            tau_c=None if math.isnan(self.tau_c) else self.tau_c,
        )


def from_device_calibration(
    device: DeviceCalibration, *, rounds: int | None = None
) -> NoiseModelConfig:
    """Convert a measured parameter sheet to a configured noise model.

    Parameters
    ----------
    device
        The calibration (SI units).
    rounds
        QEC rounds per memory experiment; ``None`` means ``rounds = distance``.

    Returns
    -------
    NoiseModelConfig
        Process in moment units: ``tau_c / t_moment`` (OU); band edges
        ``f * t_moment`` into :meth:`SumOfOUProcess.from_frequency_band` with
        ``ceil(2.5 * decades)`` components; or the PSD frequencies
        ``f * t_moment`` into :meth:`LorentzianSumProcess.from_psd`.
    """
    t_mom = device.t_moment
    process: SampledProcess
    tau_mom = float("nan")
    if device.tau_c is not None:
        tau_mom = device.tau_c / t_mom
        process = OUProcess(tau_c=tau_mom, sigma=1.0)
        model = "ou"
    elif device.f_band is not None:
        f_min, f_max = device.f_band
        n_comp = max(2, math.ceil(2.5 * math.log10(f_max / f_min)))
        process = SumOfOUProcess.from_frequency_band(
            f_min * t_mom, f_max * t_mom, n_components=n_comp, sigma_total=1.0
        )
        model = "sum_of_ou"
    else:
        assert device.psd is not None
        freqs, spec = device.psd
        process = LorentzianSumProcess.from_psd(
            np.asarray(freqs, dtype=np.float64) * t_mom,
            np.asarray(spec, dtype=np.float64),
            sigma_total=1.0,
        )
        model = "psd_fit"
    placement = Placement(
        gate_dephasing=True,
        measurement=device.modulate_readout,
        two_qubit=device.p_2q is not None,
        rho=device.rho,
    )
    return NoiseModelConfig(
        process=process,
        model=model,
        placement=placement,
        p_0=device.p_gate,
        p_meas=device.p_meas,
        p_2q=device.p_2q,
        m=device.m,
        tau_c=tau_mom,
        rounds=rounds,
    )
