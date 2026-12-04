"""Tests for the v2 decoder ladder (docs/v2_design_note.md 3.4-3.6, 6)."""

from __future__ import annotations

import inspect

import numpy as np
import pymatching
import pytest

from nonmarkov_qec.codes.surface_code import surface_code
from nonmarkov_qec.decoders.correlation_aware import (
    EDGE_P_FLOOR,
    CorrelationAwareDecoder,
    SiteEdgeMap,
    oracle_matching,
)
from nonmarkov_qec.decoders.matching import matching_from_circuit
from nonmarkov_qec.noise.injection import compile_injection_template, inject_from_template
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import (
    Placement,
    SiteTemplate,
    compile_site_template,
    inject_sites,
    sample_noise_field,
    site_probabilities,
)

P0, M, SIGMA = 3e-3, 0.5, 1.0
PLACEMENTS = [
    Placement(),
    Placement(measurement=True, two_qubit=True),
    Placement(measurement=True, two_qubit=True, rho=1.0),
]


def _setup(d: int, placement: Placement) -> tuple[SiteTemplate, SiteEdgeMap]:
    code = surface_code(d, d)
    tmpl = compile_site_template(code.circuit, placement, p_0=P0, m=M, sigma=SIGMA, p_meas=P0)
    return tmpl, SiteEdgeMap(tmpl)


def _weights(mt: pymatching.Matching) -> dict[tuple[int, int], tuple[float, frozenset[int]]]:
    out: dict[tuple[int, int], tuple[float, frozenset[int]]] = {}
    for u, v, data in mt.edges():
        key = (u, -1) if v is None else (min(u, v), max(u, v))
        out[key] = (float(data["weight"]), frozenset(data["fault_ids"]))
    return out


def _assert_same_graph(a: pymatching.Matching, b: pymatching.Matching) -> None:
    wa, wb = _weights(a), _weights(b)
    assert wa.keys() == wb.keys()
    for k, (w, f) in wa.items():
        assert wb[k][0] == pytest.approx(w, rel=1e-9)
        assert wb[k][1] == f


@pytest.mark.parametrize("d", [3, 5])
def test_oracle_dem_zero_field(d: int) -> None:
    """V-c: map weights at zero field == v1 constant-p_0 matching."""
    code = surface_code(d, d)
    tmpl, smap = _setup(d, Placement())
    zero = np.zeros((code.n_qubits, code.n_cycles))
    v1_const = inject_from_template(
        compile_injection_template(code.circuit, p_meas=P0), zero, p_0=P0, m=M, sigma=SIGMA
    )
    _assert_same_graph(matching_from_circuit(v1_const), oracle_matching(smap, site_probabilities(tmpl, zero)))


@pytest.mark.parametrize("placement", PLACEMENTS, ids=lambda p: p.label)
def test_site_edge_map_random_field(placement: Placement) -> None:
    """V-c: map weights == noisy-circuit DEM weights; >= 99.9% prediction agreement."""
    tmpl, smap = _setup(3, placement)
    rng = np.random.default_rng(4)
    field = 0.5 * rng.normal(size=(tmpl.n_rows, tmpl.n_moments))
    probs = site_probabilities(tmpl, field)
    assert np.all(probs > 0)
    noisy = inject_sites(tmpl, probs)
    m_dem = matching_from_circuit(noisy)
    m_map = oracle_matching(smap, probs)
    _assert_same_graph(m_dem, m_map)
    det, _ = noisy.compile_detector_sampler(seed=5).sample(4000, separate_observables=True)
    agree = np.mean(m_dem.decode_batch(det) == m_map.decode_batch(det))
    assert agree >= 0.999


def test_no_hyperedges_v2_placements() -> None:
    """D3 is dropped because every v2 placement is graphlike (design note 3.4)."""
    for d in (3, 5):
        for placement in PLACEMENTS:
            code = surface_code(d, d)
            tmpl = compile_site_template(
                code.circuit, placement, p_0=P0, m=M, sigma=SIGMA, p_meas=P0
            )
            noisy = inject_sites(tmpl, tmpl.p_base.copy())
            for inst in noisy.detector_error_model(decompose_errors=False).flattened():
                if inst.type == "error":
                    n_det = sum(t.is_relative_detector_id() for t in inst.targets_copy())
                    assert n_det <= 2
            # SiteEdgeMap's constructor itself raises on any non-graphlike site.
            SiteEdgeMap(tmpl)


def test_clip_policy() -> None:
    """Forced clips: edges absent from the noisy DEM <=> map p_e == floor."""
    tmpl, smap = _setup(3, Placement(measurement=True))
    field = np.zeros((tmpl.n_rows, tmpl.n_moments))
    field[:, ::2] = -10.0  # p = clip(p0 (1 - 5), 0, 1) = 0 on even moments
    probs = site_probabilities(tmpl, field)
    assert np.any(probs == 0.0)
    p_e = smap.edge_probabilities(probs)
    noisy = inject_sites(tmpl, probs)
    w_dem = _weights(matching_from_circuit(noisy))
    for j, key in enumerate(smap.edges):
        if key in w_dem:
            expected = np.log((1 - p_e[j]) / p_e[j])
            assert w_dem[key][0] == pytest.approx(expected, rel=1e-9)
            assert p_e[j] > EDGE_P_FLOOR
        else:
            assert p_e[j] == EDGE_P_FLOOR


def test_aware_with_true_probs_equals_oracle() -> None:
    """V-d: D2's reweight path fed the exact probabilities == D1, exactly."""
    tmpl, smap = _setup(3, Placement(measurement=True, two_qubit=True))
    dec = CorrelationAwareDecoder(smap, tmpl, OUProcess(tau_c=20.0, sigma=SIGMA))
    rng = np.random.default_rng(8)
    field = sample_noise_field(OUProcess(20.0, SIGMA), tmpl.n_rows, tmpl.n_moments, 0.0, rng)
    probs = site_probabilities(tmpl, field)
    active = smap.site_edge >= 0
    p_e_via_d2 = smap._combine(smap.site_edge[active], probs[active])
    d2_graph = smap.matching_from_edge_probs(p_e_via_d2)
    d1_graph = oracle_matching(smap, probs)
    assert np.array_equal(p_e_via_d2, smap.edge_probabilities(probs))
    det, _ = inject_sites(tmpl, probs).compile_detector_sampler(seed=9).sample(
        2000, separate_observables=True
    )
    assert np.array_equal(d1_graph.decode_batch(det), d2_graph.decode_batch(det))
    assert dec.first_pass.num_edges == d1_graph.num_edges


@pytest.mark.parametrize("d", [3, 5])
def test_aware_decode_batch_with_true_probs_equals_oracle(
    d: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V-d end to end: ``decode_batch`` fed the true rates predicts as D1, shot for shot."""
    tmpl, smap = _setup(d, Placement(measurement=True, two_qubit=True))
    proc = OUProcess(tau_c=200.0, sigma=SIGMA)
    dec = CorrelationAwareDecoder(smap, tmpl, proc)
    field = sample_noise_field(
        proc, tmpl.n_rows, tmpl.n_moments, 0.0, np.random.default_rng(8)
    )
    probs = site_probabilities(tmpl, field)
    true_active = probs[smap.site_edge >= 0]
    monkeypatch.setattr(dec, "posterior_site_probs", lambda matched: true_active)
    det, _ = inject_sites(tmpl, probs).compile_detector_sampler(seed=9).sample(
        5000, separate_observables=True
    )
    oracle = oracle_matching(smap, probs).decode_batch(det)
    assert np.array_equal(dec.decode_batch(det), oracle)
    assert not np.array_equal(dec.first_pass.decode_batch(det), oracle)


def test_leakage_signature() -> None:
    """D2's constructor and decode take statistics / syndromes only."""
    params = set(inspect.signature(CorrelationAwareDecoder.__init__).parameters)
    assert params == {"self", "site_map", "tmpl", "process", "rho"}
    dparams = set(inspect.signature(CorrelationAwareDecoder.decode_batch).parameters)
    assert dparams == {"self", "detectors"}


def _sample(tmpl: SiteTemplate, seed: int, shots: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = sample_noise_field(OUProcess(20.0, SIGMA), tmpl.n_rows, tmpl.n_moments, 0.0, rng)
    noisy = inject_sites(tmpl, site_probabilities(tmpl, field) * 3.0)
    det, _ = noisy.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return np.asarray(det)


def test_leakage_per_shot_independence() -> None:
    """Shot i's prediction is unchanged when other shots are permuted/replaced/removed."""
    tmpl, smap = _setup(3, Placement(measurement=True, two_qubit=True, rho=0.5))
    dec = CorrelationAwareDecoder(smap, tmpl, OUProcess(20.0, SIGMA))
    det = _sample(tmpl, 1, 600)
    base = dec.decode_batch(det)
    perm = np.random.default_rng(2).permutation(det.shape[0])
    assert np.array_equal(dec.decode_batch(det[perm]), base[perm])
    other = _sample(tmpl, 3, 600)
    mixed = det.copy()
    mixed[1::2] = other[1::2]
    assert np.array_equal(dec.decode_batch(mixed)[0::2], base[0::2])
    for i in (0, 17, 333):
        assert np.array_equal(dec.decode_batch(det[i : i + 1])[0], base[i])


def test_leakage_deterministic() -> None:
    tmpl, smap = _setup(3, Placement(measurement=True))
    det = _sample(tmpl, 4, 400)
    a = CorrelationAwareDecoder(smap, tmpl, OUProcess(20.0, SIGMA)).decode_batch(det)
    b = CorrelationAwareDecoder(smap, tmpl, OUProcess(20.0, SIGMA)).decode_batch(det)
    assert np.array_equal(a, b)


def test_aware_reduces_to_prior_without_events() -> None:
    """No detection events -> prediction 0 (no correction)."""
    tmpl, smap = _setup(3, Placement())
    dec = CorrelationAwareDecoder(smap, tmpl, OUProcess(20.0, SIGMA))
    det = np.zeros((5, smap.num_detectors), dtype=np.bool_)
    assert not dec.decode_batch(det).any()


@pytest.mark.statistical
def test_edge_lmmse_bernoulli_covariance() -> None:
    """N4: with true fault indicators, Cov(p, y) == C_p A^T and Var(y_e) == ybar(1-ybar).

    Monte Carlo over OU fields and Bernoulli faults (d=3, A12, tau=20).
    Checked to first order in p: tolerance is 4 MC sigma plus the O(p^2)
    linearization bias.
    """
    tmpl, smap = _setup(3, Placement(measurement=True, two_qubit=True))
    proc = OUProcess(20.0, SIGMA)
    dec = CorrelationAwareDecoder(smap, tmpl, proc)
    pr = dec._prior
    rng = np.random.default_rng(21)
    n_draw = 20000
    act = pr.active
    edge_of = pr.edge_of_active
    n_e = smap.n_edges
    ys = np.empty((n_draw, n_e))
    ps = np.empty((n_draw, act.size))
    for i in range(n_draw):
        f = sample_noise_field(proc, tmpl.n_rows, tmpl.n_moments, 0.0, rng)
        p = site_probabilities(tmpl, f)[act]
        fault = rng.random(act.size) < p
        y = np.bincount(edge_of, weights=fault.astype(float), minlength=n_e) % 2
        ys[i], ps[i] = y, p
    # Var(y_e) == ybar(1 - ybar)
    var_emp = ys.var(axis=0)
    var_ref = pr.y_bar * (1 - pr.y_bar)
    se = np.sqrt(var_ref / n_draw) * 2
    assert np.all(np.abs(var_emp - var_ref) < 4 * se + 0.05 * var_ref)
    # Cov(p_s, y_{e(s)}) == (C_p A^T)[s, e(s)] for a few sites
    a_mat = np.zeros((n_e, act.size))
    a_mat[edge_of, np.arange(act.size)] = 1.0
    alpha = tmpl.alpha[act]
    for s in (0, 5, 40):
        e = edge_of[s]
        emp = np.cov(ps[:, s], ys[:, e])[0, 1]
        sites_e = np.flatnonzero(edge_of == e)
        ref = sum(
            alpha[s] * alpha[t] * float(proc.autocovariance(abs(float(tmpl.moment[act][s] - tmpl.moment[act][t]))))
            * (1.0 if tmpl.row[act][s] == tmpl.row[act][t] else 0.0)
            for t in sites_e
        )
        se_c = np.std(ps[:, s]) * np.sqrt(pr.y_bar[e]) / np.sqrt(n_draw)
        assert abs(emp - ref) < 4 * se_c + 0.05 * abs(ref)
