"""Tests for the v2 paired harness and paired statistics (design note 2, 6)."""

from __future__ import annotations

import numpy as np
import pytest

from nonmarkov_qec.benchmarks.paired import (
    holm,
    paired_difference,
    recovery_fraction,
    sign_test_p,
)
from nonmarkov_qec.benchmarks.sweep import run_point
from nonmarkov_qec.benchmarks.sweep_v2 import point_seed, run_point_v2, run_sweep_v2
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import Placement
from nonmarkov_qec.noise.white import WhiteNoiseProcess


@pytest.mark.parametrize(
    "process", [WhiteNoiseProcess(1.0), OUProcess(tau_c=10.0, sigma=1.0)], ids=["white", "ou"]
)
@pytest.mark.parametrize("d", [3, 5])
def test_run_point_v2_bit_identical_v1(process: WhiteNoiseProcess | OUProcess, d: int) -> None:
    """E4(i): default placement + blind decoder == v1 run_point, exactly."""
    kw = dict(m=0.5, sigma=1.0, shots=300, n_traj=6, seed=12345)
    v1 = run_point(process, "x", d, 4e-3, **kw)  # type: ignore[arg-type]
    v2 = run_point_v2(process, "x", d, 4e-3, **kw)  # type: ignore[arg-type]
    assert v2.rate("blind") == v1.rate
    assert v2.stderr("blind") == v1.stderr


def test_paired_sampling_common_random_numbers() -> None:
    """D0 in a multi-decoder run == D0-only run (decoders draw no RNG)."""
    proc = OUProcess(tau_c=20.0, sigma=1.0)
    kw = dict(
        m=0.5,
        placement=Placement(measurement=True, two_qubit=True, rho=0.5),
        shots=400,
        n_traj=5,
        seed=7,
    )
    solo = run_point_v2(proc, "ou", 3, 4e-3, decoders=("blind",), **kw)  # type: ignore[arg-type]
    multi = run_point_v2(proc, "ou", 3, 4e-3, decoders=("blind", "oracle", "aware"), **kw)  # type: ignore[arg-type]
    assert np.array_equal(solo.errors[0], multi.errors[0])


def test_result_rows_record_metadata() -> None:
    res = run_point_v2(
        OUProcess(20.0, 1.0),
        "ou",
        3,
        3e-3,
        m=0.5,
        placement=Placement(measurement=True, two_qubit=True, rho=0.5),
        shots=100,
        n_traj=3,
        seed=99,
        decoders=("blind", "aware"),
        tau_c=20.0,
    )
    assert res.config == "A123-rho0.5"
    assert res.rho == 0.5
    assert res.tau_c == 20.0
    assert res.seed == 99
    assert res.decoders == ("blind", "aware")
    assert res.errors.shape == (2, 3)
    with pytest.raises(ValueError):
        run_point_v2(OUProcess(1.0, 1.0), "x", 3, 3e-3, m=0.5, shots=1, n_traj=1, seed=0,
                     decoders=("correlated",))


def test_run_sweep_v2_seeds_deterministic() -> None:
    grid = np.array([3e-3, 4e-3])
    a = run_sweep_v2(WhiteNoiseProcess(1.0), "w", [3], grid, m=0.5, shots=50, n_traj=2,
                     base_seed=1, spawn_prefix=(4, 0, 0))
    b = run_sweep_v2(WhiteNoiseProcess(1.0), "w", [3], grid, m=0.5, shots=50, n_traj=2,
                     base_seed=1, spawn_prefix=(4, 0, 0))
    assert [r.seed for r in a] == [point_seed(1, (4, 0, 0, 0, i)) for i in range(2)]
    assert all(np.array_equal(x.errors, y.errors) for x, y in zip(a, b, strict=True))
    assert a[0].seed != a[1].seed


def test_paired_difference_and_holm() -> None:
    a = np.array([0.3, 0.5, 0.4, 0.6])
    b = np.array([0.1, 0.2, 0.2, 0.3])
    mean, se = paired_difference(a, b)
    d = a - b
    assert mean == pytest.approx(d.mean())
    assert se == pytest.approx(d.std(ddof=1) / 2.0)
    rej = holm(np.array([0.001, 0.04, 0.03, 0.2]), alpha=0.05)
    assert rej.tolist() == [True, False, False, False]
    assert sign_test_p(10, 0) < 0.001 and sign_test_p(0, 0) == 1.0


@pytest.mark.statistical
def test_recovery_fraction_synthetic() -> None:
    """Known R = 0.4: the estimate lies within its CI and close to truth."""
    rng = np.random.default_rng(3)
    n = 400
    base = rng.uniform(0.02, 0.06, size=n)
    gap = 0.01
    d0 = base + rng.normal(0, 0.002, n)
    d1 = base - gap + rng.normal(0, 0.002, n)
    d2 = base - 0.4 * gap + rng.normal(0, 0.002, n)
    est = recovery_fraction(d0, d1, d2, rng=np.random.default_rng(4), n_boot=2000)
    assert est.ci_lo < est.r < est.ci_hi
    assert abs(est.r - 0.4) < 0.05
    assert est.ci_lo < 0.4 < est.ci_hi
    assert est.evaluable
    flat = recovery_fraction(d0, d0, d0, rng=np.random.default_rng(5), n_boot=100)
    assert np.isnan(flat.r) and not flat.evaluable
