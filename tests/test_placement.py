"""Tests for v2 noise placements (docs/v2_design_note.md sections 3.1-3.2, 6)."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from nonmarkov_qec.codes.base import CodeCircuit
from nonmarkov_qec.codes.surface_code import surface_code
from nonmarkov_qec.noise.injection import compile_injection_template, inject_from_template
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import (
    KIND_DEPHASING,
    KIND_MEASUREMENT,
    KIND_TWO_QUBIT,
    Placement,
    SiteTemplate,
    analysis_circuit,
    compile_site_template,
    field_covariance,
    inject_sites,
    mix_common_mode,
    sample_noise_field,
    site_probabilities,
)
from nonmarkov_qec.noise.sum_of_ou import SumOfOUProcess
from nonmarkov_qec.noise.white import WhiteNoiseProcess

P0, M, SIGMA = 3e-3, 0.5, 1.0
PLACEMENTS = [
    Placement(),
    Placement(measurement=True),
    Placement(two_qubit=True),
    Placement(measurement=True, two_qubit=True),
    Placement(measurement=True, two_qubit=True, rho=0.5),
    Placement(measurement=True, two_qubit=True, rho=1.0),
]
PROCESSES = [
    WhiteNoiseProcess(SIGMA),
    OUProcess(tau_c=20.0, sigma=SIGMA),
    SumOfOUProcess(0.5, 200.0, 8, SIGMA),
]


def _tmpl(d: int, placement: Placement) -> tuple[CodeCircuit, SiteTemplate]:
    code = surface_code(d, d)
    return code, compile_site_template(
        code.circuit, placement, p_0=P0, m=M, sigma=SIGMA, p_meas=P0
    )


def test_placement_labels() -> None:
    assert Placement().label == "V1"
    assert Placement(measurement=True, two_qubit=True).label == "A12"
    assert Placement(measurement=True, two_qubit=True, rho=0.5).label == "A123-rho0.5"
    with pytest.raises(ValueError):
        Placement(rho=1.5)


@pytest.mark.parametrize("d", [3, 5])
def test_v1_template_text_identity(d: int) -> None:
    """Default placement reproduces v1's sampled circuit exactly (bit-identity)."""
    code, tmpl = _tmpl(d, Placement())
    rng = np.random.default_rng(7)
    field = rng.normal(size=(code.n_qubits, code.n_cycles))
    v1 = inject_from_template(
        compile_injection_template(code.circuit, p_meas=P0), field, p_0=P0, m=M, sigma=SIGMA
    )
    v2 = inject_sites(tmpl, site_probabilities(tmpl, field))
    assert str(v1) == str(v2)
    assert v1 == v2


@pytest.mark.parametrize("placement", PLACEMENTS, ids=lambda p: p.label)
def test_site_template_arm_independent(placement: Placement) -> None:
    """Analytic matched marginal: the site template never depends on the arm.

    The template is a function of (circuit, placement, rates) only, and every
    field row is marginally N(0, sigma^2) in every arm, so every site has the
    marginal clip(N(p_b, (m p_b)^2)) in every arm (design note 3.2).
    """
    _, t1 = _tmpl(3, placement)
    _, t2 = _tmpl(3, placement)
    assert t1.template == t2.template
    assert t1.analysis_template == t2.analysis_template
    for name in ("kind", "row", "moment", "p_base", "alpha", "slot_sites"):
        assert np.array_equal(getattr(t1, name), getattr(t2, name))
    # alpha = m * p_b / sigma exactly for modulated sites
    mod = t1.alpha != 0.0
    assert np.array_equal(t1.alpha[mod], M * t1.p_base[mod] / SIGMA)
    # exact field variance under mixing equals sigma^2 for every arm
    rows = np.arange(4, dtype=np.intp)
    mom = np.zeros(4, dtype=np.intp)
    for proc in PROCESSES:
        cov = field_covariance(proc, placement.rho, rows, mom, rows, mom)
        assert np.allclose(np.diag(cov), SIGMA**2, rtol=1e-12, atol=0)


@pytest.mark.parametrize("rho", [0.0, 0.25, 0.5, 1.0])
def test_common_mode_exact(rho: float) -> None:
    """V-a: the mixing map's exact covariance is sigma^2 (diag) and rho sigma^2."""
    n = 5
    # Mixing matrix W: X = W @ [ind_0..ind_{n-1}, c]
    w = np.hstack([np.sqrt(1.0 - rho) * np.eye(n), np.sqrt(rho) * np.ones((n, 1))])
    cov = w @ w.T
    assert np.allclose(np.diag(cov), 1.0, rtol=1e-12)
    off = cov[~np.eye(n, dtype=bool)]
    assert np.allclose(off, rho, rtol=1e-12, atol=1e-15)
    # mix_common_mode applies exactly this W
    raw = np.random.default_rng(1).normal(size=(n + 1, 3))
    assert np.allclose(mix_common_mode(raw, rho), w @ raw, rtol=0, atol=1e-14)


@pytest.mark.statistical
@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_common_mode_empirical(rho: float) -> None:
    """V-a empirical: var -> sigma^2, equal-time corr -> rho, lag-1 corr -> c(1)."""
    tau = 5.0
    proc = OUProcess(tau_c=tau, sigma=SIGMA)
    rng = np.random.default_rng(2026)
    n_draw = 4000
    fields = np.stack(
        [sample_noise_field(proc, 2, 3, rho, rng) for _ in range(n_draw)]
    )  # (n_draw, 2, 3)
    x0, x1 = fields[:, 0, 0], fields[:, 1, 0]
    se = 1.0 / np.sqrt(n_draw)
    assert abs(x0.var() - 1.0) < 4 * np.sqrt(2.0) * se
    assert abs(np.corrcoef(x0, x1)[0, 1] - rho) < 4 * se + 1e-12
    lag1 = np.corrcoef(fields[:, 0, 0], fields[:, 0, 1])[0, 1]
    assert abs(lag1 - np.exp(-1.0 / tau)) < 4 * se


def test_rho_zero_consumes_rng_like_v1() -> None:
    proc = OUProcess(tau_c=3.0, sigma=SIGMA)
    a = sample_noise_field(proc, 17, 23, 0.0, np.random.default_rng(5))
    b = proc.sample(n_steps=22, dt=1.0, n_trajectories=17, rng=np.random.default_rng(5))
    assert np.array_equal(a, b)


@pytest.mark.statistical
@pytest.mark.parametrize(
    "placement", [Placement(measurement=True, two_qubit=True, rho=0.5)], ids=["A123"]
)
def test_site_marginal_matched_per_placement(placement: Placement) -> None:
    """White vs OU vs sum-of-OU: per-site mean p_b and std m p_b (pre-clip)."""
    _code, tmpl = _tmpl(3, placement)
    mod = np.flatnonzero(tmpl.alpha != 0.0)
    n_draw = 600
    for proc in PROCESSES:
        rng = np.random.default_rng(11)
        lin = np.empty((n_draw, mod.size))
        for i in range(n_draw):
            f = sample_noise_field(proc, tmpl.n_rows, tmpl.n_moments, placement.rho, rng)
            x = f[tmpl.row[mod], tmpl.moment[mod]]
            lin[i] = tmpl.p_base[mod] + tmpl.alpha[mod] * x
        # pooled standardized residual: mean 0, var 1 under the matched marginal
        z = (lin - tmpl.p_base[mod]) / (M * tmpl.p_base[mod])
        # per-draw means are correlated across sites; test on one site per row
        first = z[:, 0]
        assert abs(first.mean()) < 4 / np.sqrt(n_draw)
        assert abs(first.var() - 1.0) < 4 * np.sqrt(2.0 / n_draw)


def test_a1_a2_instruction_counts() -> None:
    d = 3
    code, tmpl = _tmpl(d, Placement(measurement=True, two_qubit=True))
    n_anc = len(code.ancilla_qubits)
    meas = tmpl.kind == KIND_MEASUREMENT
    # every ancilla measured every round, plus final data readout
    assert int(np.count_nonzero(meas & (tmpl.alpha != 0))) == n_anc * d
    assert int(np.count_nonzero(meas & (tmpl.alpha == 0))) == d * d
    # A2: two sites per CX pair; couplers = 24 at d=3
    flat = code.circuit.flattened()
    n_pairs = sum(
        len(it.targets_copy()) // 2
        for it in flat
        if isinstance(it, stim.CircuitInstruction) and it.name == "CX"
    )
    assert int(np.count_nonzero(tmpl.kind == KIND_TWO_QUBIT)) == 2 * n_pairs
    assert tmpl.n_couplers == 24
    # coupler rows are reused across rounds and live above the qubit rows
    rows2 = tmpl.row[tmpl.kind == KIND_TWO_QUBIT]
    assert rows2.min() >= tmpl.n_qubits
    assert np.unique(rows2).size == tmpl.n_couplers
    assert int(np.count_nonzero(tmpl.kind == KIND_DEPHASING)) == 177
    _, t5 = _tmpl(5, Placement(two_qubit=True))
    assert t5.n_couplers == 80
    assert t5.n_moments == 37


def test_a1_modulates_mr_probabilities() -> None:
    code, tmpl = _tmpl(3, Placement(measurement=True))
    field = np.zeros((tmpl.n_rows, tmpl.n_moments))
    anc = code.ancilla_qubits[0]
    field[anc, :] = 2.0
    probs = site_probabilities(tmpl, field)
    meas = np.flatnonzero((tmpl.kind == KIND_MEASUREMENT) & (tmpl.qubit == anc))
    assert np.allclose(probs[meas], P0 * (1 + 2 * M))
    circ = inject_sites(tmpl, probs)
    assert circ.num_detectors == surface_code(3, 3).circuit.num_detectors


@pytest.mark.parametrize("placement", PLACEMENTS[:4], ids=lambda p: p.label)
def test_analysis_circuit_same_dem_as_sampled(placement: Placement) -> None:
    """The tagged analysis circuit has the sampled circuit's DEM.

    Stim keeps differently-tagged errors separate, so the analysis DEM lists
    one error per site; XOR-merging them by symptom must reproduce the
    sampled circuit's (untagged, merged) DEM.
    """
    _code, tmpl = _tmpl(3, placement)
    field = np.random.default_rng(3).normal(size=(tmpl.n_rows, tmpl.n_moments))
    probs = site_probabilities(tmpl, field)
    dem_s = inject_sites(tmpl, probs).detector_error_model(decompose_errors=True)
    dem_a = analysis_circuit(tmpl, probs).detector_error_model(decompose_errors=True)

    def merged(dem: stim.DetectorErrorModel) -> dict[str, float]:
        out: dict[str, float] = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            key = " ".join(str(t) for t in inst.targets_copy())
            p = inst.args_copy()[0]
            q = out.get(key, 0.0)
            out[key] = q * (1 - p) + p * (1 - q)
        return out

    ms, ma = merged(dem_s), merged(dem_a)
    assert ms.keys() == ma.keys()
    for key, p in ms.items():
        assert ma[key] == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_autocovariance_closed_forms() -> None:
    lags = np.array([0.0, 1.0, 3.0])
    ou = OUProcess(tau_c=2.0, sigma=1.5)
    assert np.allclose(ou.autocovariance(lags), 2.25 * np.exp(-lags / 2.0))
    wh = WhiteNoiseProcess(1.5)
    assert np.array_equal(wh.autocovariance(lags), np.array([2.25, 0.0, 0.0]))
    so = SumOfOUProcess(1.0, 10.0, 3, 1.5)
    expect = sum(s**2 * np.exp(-lags / t) for t, s in zip(so.taus, so.sigmas, strict=True))
    assert np.allclose(so.autocovariance(lags), expect)
    assert np.isclose(so.autocovariance(0.0), 2.25)


@pytest.mark.statistical
def test_autocovariance_matches_empirical() -> None:
    rng = np.random.default_rng(9)
    for proc in PROCESSES[1:]:
        x = proc.sample(n_steps=6, dt=1.0, n_trajectories=20000, rng=rng)
        for lag in (0, 1, 4):
            emp = float(np.mean(x[:, 0] * x[:, lag]))
            ref = float(proc.autocovariance(float(lag)))
            assert abs(emp - ref) < 4 * np.sqrt(2.0 / 20000)
