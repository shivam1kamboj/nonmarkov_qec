"""Tests for the device-calibration API (docs/v2_design_note.md sections 4-6)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import nonmarkov_qec
from nonmarkov_qec.benchmarks.device import (
    DeviceCalibration,
    NoiseModelConfig,
    from_device_calibration,
)
from nonmarkov_qec.benchmarks.sweep_v2 import run_point_v2
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import Placement
from nonmarkov_qec.noise.sum_of_ou import LorentzianSumProcess, SumOfOUProcess

# Design-note section 4 placeholders (NOT measurements).
SC_LIKE = dict(p_gate=1e-3, p_meas=5e-3, p_2q=1e-3, m=0.5, f_band=(1e-3, 1e6), rho=0.2,
               t_moment=140e-9)
NA_LIKE = dict(p_gate=2e-3, p_meas=5e-3, p_2q=2e-3, m=0.3, tau_c=50e-3, rho=0.5,
               t_moment=1e-3)


def test_from_device_calibration_units() -> None:
    """s -> moments and Hz -> 1/moment; band -> sum-of-OU tau range."""
    na = from_device_calibration(DeviceCalibration(**NA_LIKE))  # type: ignore[arg-type]
    assert isinstance(na.process, OUProcess)
    assert na.tau_c == 50e-3 / 1e-3
    assert na.process.tau_c == na.tau_c
    assert na.model == "ou"
    assert na.placement == Placement(measurement=True, two_qubit=True, rho=0.5)
    assert (na.p_0, na.p_meas, na.p_2q, na.m) == (2e-3, 5e-3, 2e-3, 0.3)

    sc = from_device_calibration(DeviceCalibration(**SC_LIKE), rounds=4)  # type: ignore[arg-type]
    assert isinstance(sc.process, SumOfOUProcess)
    assert sc.model == "sum_of_ou" and math.isnan(sc.tau_c) and sc.rounds == 4
    t_mom = 140e-9
    ref = SumOfOUProcess.from_frequency_band(
        1e-3 * t_mom, 1e6 * t_mom, n_components=math.ceil(2.5 * 9), sigma_total=1.0
    )
    assert sc.process.n_components == 23
    assert np.array_equal(sc.process.taus, ref.taus)
    assert sc.process.taus.min() == pytest.approx(1.0 / (2 * np.pi * 1e6 * t_mom), rel=1e-12)
    assert sc.process.taus.max() == pytest.approx(1.0 / (2 * np.pi * 1e-3 * t_mom), rel=1e-12)
    assert sc.process.sigma_total == 1.0

    no_ro = from_device_calibration(
        DeviceCalibration(p_gate=1e-3, p_meas=1e-3, m=0.5, t_moment=1e-6, tau_c=1e-5,
                          modulate_readout=False)
    )
    assert no_ro.placement == Placement()
    assert nonmarkov_qec.from_device_calibration is from_device_calibration


def test_psd_input_maps_frequencies() -> None:
    """A sampled S(f) in Hz is fitted on the moment clock (f * t_moment)."""
    t_mom = 1e-6
    true = LorentzianSumProcess(np.array([3.0, 80.0]), np.array([0.6, 0.8]))
    f_mom = np.geomspace(1e-4, 0.5, 120)
    dev = DeviceCalibration(p_gate=1e-3, p_meas=1e-3, m=0.5, t_moment=t_mom,
                            psd=(f_mom / t_mom, 5.0 * true.psd(f_mom)))
    cfg = from_device_calibration(dev)
    assert cfg.model == "psd_fit" and isinstance(cfg.process, LorentzianSumProcess)
    direct = LorentzianSumProcess.from_psd(f_mom, true.psd(f_mom), sigma_total=1.0)
    assert np.allclose(cfg.process.taus, direct.taus, rtol=1e-12)
    assert np.allclose(cfg.process.sigmas, direct.sigmas, rtol=1e-9)


def test_psd_fit_recovers_mixture() -> None:
    """NNLS Lorentzian fit recovers a synthetic mixture's autocovariance to 1% of C(0)."""
    true = LorentzianSumProcess(np.array([0.7, 13.0, 410.0]), np.array([0.5, 0.6, 0.62]))
    f = np.geomspace(1e-4, 1.0, 200)
    fit = LorentzianSumProcess.from_psd(f, 37.0 * true.psd(f), sigma_total=true.sigma_total)
    lags = np.arange(0, 2000, dtype=np.float64)
    err = np.abs(fit.autocovariance(lags) - true.autocovariance(lags)).max()
    assert err <= 1e-2 * true.sigma_total**2
    assert fit.sigma_total == pytest.approx(true.sigma_total, rel=1e-12)
    assert np.all(fit.sigmas > 0)


def test_lorentzian_sum_sample_matches_autocovariance() -> None:
    proc = LorentzianSumProcess(np.array([2.0, 30.0]), np.array([0.6, 0.8]))
    x = proc.sample(n_steps=400, dt=1.0, n_trajectories=4000, rng=np.random.default_rng(1))
    assert x.shape == (4000, 401)
    for lag in (0, 1, 10, 50):
        emp = float(np.mean(x[:, 100] * x[:, 100 + lag]))
        ref = float(proc.autocovariance(float(lag)))
        assert abs(emp - ref) < 4 * math.sqrt((1 + ref**2) / 4000) + 1e-12


@pytest.mark.parametrize(
    "temporal",
    [
        dict(tau_c=1e-3, f_band=(1.0, 10.0)),
        dict(tau_c=1e-3, psd=(np.array([1.0, 2.0]), np.array([1.0, 0.5]))),
        dict(f_band=(1.0, 10.0), psd=(np.array([1.0, 2.0]), np.array([1.0, 0.5]))),
        dict(),
    ],
    ids=["tau+band", "tau+psd", "band+psd", "none"],
)
def test_device_rejects_ambiguous_temporal_input(temporal: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="exactly one temporal"):
        DeviceCalibration(p_gate=1e-3, p_meas=1e-3, m=0.5, t_moment=1e-6, **temporal)  # type: ignore[arg-type]


def test_device_rejects_bad_values() -> None:
    base = dict(p_gate=1e-3, p_meas=1e-3, m=0.5, t_moment=1e-6, tau_c=1e-5)
    for key, bad in (("p_gate", 0.0), ("p_meas", 0.6), ("m", -0.1), ("t_moment", 0.0),
                     ("rho", 1.5), ("tau_c", -1.0)):
        with pytest.raises(ValueError):
            DeviceCalibration(**{**base, key: bad})  # type: ignore[arg-type]


def _series(seed: int, p0: float, m: float, tau: float, dt: float, n: int) -> np.ndarray:
    x = OUProcess(tau, 1.0).sample(n - 1, dt, 1, np.random.default_rng(seed))[0]
    return p0 * (1.0 + m * x)


@pytest.mark.statistical
def test_from_series_recovery() -> None:
    """OU-modulated p(t) with known (p0, m, tau_c): 20/20 seeds recovered within 4 MC sigma.

    MC sigma: analytic for the mean (Var = (m p0)^2 * 2 tau / T for an OU
    series of duration T >> tau); for m and tau_c, the spread over 60
    independent reference seeds (disjoint from the 20 test seeds).
    """
    p0, m, tau, dt, n = 2e-3, 0.3, 20.0, 0.5, 40000
    t = np.arange(n) * dt

    def fit(seed: int) -> tuple[float, float, float]:
        c = DeviceCalibration.from_series(t, _series(seed, p0, m, tau, dt, n),
                                          p_meas=5e-3, t_moment=1e-3)
        assert c.tau_c is not None
        return c.p_gate, c.m, c.tau_c

    ref = np.array([fit(10_000 + s) for s in range(60)])
    sd = ref.std(axis=0, ddof=1)
    sd[0] = m * p0 * math.sqrt(2 * tau / (n * dt))
    truth = np.array([p0, m, tau])
    test = np.array([fit(s) for s in range(20)])
    assert np.all(np.abs(test - truth) < 4 * sd)


def test_from_series_measurement_noise_floor() -> None:
    """A white readout-noise floor lowers rho(k>0) uniformly; the intercept absorbs it."""
    p0, m, tau, dt, n = 2e-3, 0.3, 20.0, 0.5, 40000
    p = _series(3, p0, m, tau, dt, n)
    noisy = p + np.random.default_rng(4).normal(0, 0.5 * m * p0, n)
    c = DeviceCalibration.from_series(np.arange(n) * dt, noisy, p_meas=5e-3, t_moment=1e-3)
    assert c.tau_c is not None and abs(c.tau_c - tau) < 0.25 * tau


def test_from_series_rejects_bad_input() -> None:
    t = np.arange(100.0)
    with pytest.raises(ValueError):
        DeviceCalibration.from_series(t[:10], np.ones(10), p_meas=1e-3, t_moment=1.0)
    with pytest.raises(ValueError):
        DeviceCalibration.from_series(t**2, np.ones(100), p_meas=1e-3, t_moment=1.0)
    white = 1e-3 * (1 + 0.3 * np.random.default_rng(0).normal(size=100))
    with pytest.raises(ValueError, match="unresolved"):
        DeviceCalibration.from_series(t, white, p_meas=1e-3, t_moment=1.0)


def test_config_run_point_matches_run_point_v2() -> None:
    cfg = from_device_calibration(DeviceCalibration(**NA_LIKE))  # type: ignore[arg-type]
    assert isinstance(cfg, NoiseModelConfig)
    a = cfg.run_point(3, shots=200, n_traj=3, seed=11, decoders=("blind", "aware"))
    b = run_point_v2(
        OUProcess(50.0, 1.0), "ou", 3, 2e-3, m=0.3,
        placement=Placement(measurement=True, two_qubit=True, rho=0.5),
        p_meas=5e-3, p_2q=2e-3, shots=200, n_traj=3, seed=11,
        decoders=("blind", "aware"), tau_c=50.0,
    )
    assert np.array_equal(a.errors, b.errors)
    assert a.config == "A123-rho0.5" and a.tau_c == 50.0
