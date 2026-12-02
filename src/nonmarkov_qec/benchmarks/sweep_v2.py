"""v2 harness: paired two-layer Monte Carlo over placements and the decoder ladder.

Design note: docs/v2_design_note.md sections 2.5, 3.3-3.6.

For each trajectory the noisy circuit's syndromes are sampled ONCE and
decoded by every requested decoder (common random numbers):

- ``"blind"``  (D0): v1's fixed decoder, built once per point on the
  constant-p_0 circuit via :func:`matching_from_circuit` (identical to v1).
- ``"oracle"`` (D1): MWPM with the realized per-site probabilities, through
  the :class:`SiteEdgeMap` (validated against the noisy DEM, V-c).
- ``"aware"``  (D2): :class:`CorrelationAwareDecoder`, constructed once per
  point from known statistics BEFORE any trajectory is drawn (leakage rule).

With the default placement and ``decoders=("blind",)`` the RNG streams, the
sampled circuits and the decoder are exactly v1's, so ``run_point_v2``
reproduces v1 ``run_point`` bit-identically for the same seed (E4(i)).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nonmarkov_qec.codes.surface_code import surface_code
from nonmarkov_qec.decoders.correlation_aware import (
    CorrelationAwareDecoder,
    SiteEdgeMap,
    oracle_matching,
)
from nonmarkov_qec.decoders.matching import matching_from_circuit
from nonmarkov_qec.noise.placement import (
    Placement,
    SampledProcess,
    compile_site_template,
    inject_sites,
    sample_noise_field,
    site_probabilities,
)

#: Decoder names: D0 blind (v1), D1 oracle, D2 correlation-aware.
DECODERS: tuple[str, ...] = ("blind", "oracle", "aware")


@dataclass(frozen=True)
class PointResult:
    """One grid point of the paired v2 harness.

    Attributes
    ----------
    model
        Arm label (e.g. ``"white"``, ``"ou"``).
    config
        Placement label (``Placement.label``).
    rho
        Common-mode fraction.
    tau_c
        Correlation time in moments (NaN for white / not applicable).
    distance, p_0, shots, n_traj, seed
        As passed to :func:`run_point_v2`.
    decoders
        Decoder names, in the row order of ``errors``.
    errors
        Shape ``(n_decoders, n_traj)``: logical-error counts per trajectory.
    """

    model: str
    config: str
    rho: float
    tau_c: float
    distance: int
    p_0: float
    shots: int
    n_traj: int
    seed: int
    decoders: tuple[str, ...]
    errors: NDArray[np.int64]

    def rates(self, decoder: str) -> NDArray[np.float64]:
        """Per-trajectory rates ``errors / shots`` for one decoder, shape (n_traj,)."""
        return np.asarray(
            self.errors[self.decoders.index(decoder)] / self.shots, dtype=np.float64
        )

    def rate(self, decoder: str) -> float:
        """Two-layer estimate ``mean_i(r_i)``."""
        return float(self.rates(decoder).mean())

    def stderr(self, decoder: str) -> float:
        """Two-layer stderr ``std_i(r_i) / sqrt(n_traj)`` (0 if n_traj == 1)."""
        r = self.rates(decoder)
        return float(r.std(ddof=1) / np.sqrt(self.n_traj)) if self.n_traj > 1 else 0.0


def run_point_v2(
    process: SampledProcess,
    model: str,
    distance: int,
    p_0: float,
    *,
    m: float,
    sigma: float = 1.0,
    placement: Placement | None = None,
    p_meas: float | None = None,
    p_2q: float | None = None,
    rounds: int | None = None,
    shots: int,
    n_traj: int,
    seed: int,
    decoders: Sequence[str] = ("blind",),
    tau_c: float | None = None,
) -> PointResult:
    """Evaluate one point with paired decoding (design note 3.3-3.4).

    Parameters
    ----------
    process
        Noise process (``sample`` + ``autocovariance``); rows are field rows
        (qubits, then couplers), columns are moments (dt = 1).
    model
        Arm label stored in the result.
    distance, p_0
        Code distance and base dephasing probability.
    m, sigma
        Modulation depth and stationary std (alpha = m p_b / sigma).
    placement
        Noise placement; default is the v1 placement.
    p_meas, p_2q
        Base readout / A2 probabilities; both default to ``p_0``.
    rounds
        QEC rounds; defaults to ``distance``.
    shots, n_traj
        Layer-1 shots per trajectory and Layer-2 trajectories.
    seed
        Per-point seed; trajectory and shot streams are derived exactly as
        in v1 ``run_point``.
    decoders
        Subset of :data:`DECODERS`.
    tau_c
        Correlation time label (moments) stored in the result.

    Returns
    -------
    PointResult
    """
    for dec in decoders:
        if dec not in DECODERS:
            raise ValueError(f"unknown decoder {dec!r}; choose from {DECODERS}")
    plc = Placement() if placement is None else placement
    if rounds is None:
        rounds = distance
    p_meas_eff = p_0 if p_meas is None else p_meas

    code = surface_code(distance, rounds)
    tmpl = compile_site_template(
        code.circuit, plc, p_0=p_0, m=m, sigma=sigma, p_meas=p_meas_eff, p_2q=p_2q
    )

    # D0: v1's fixed decoder on the constant-p_0 circuit (zero field).
    zero = np.zeros((tmpl.n_rows, tmpl.n_moments), dtype=np.float64)
    blind = matching_from_circuit(inject_sites(tmpl, site_probabilities(tmpl, zero)))

    smap: SiteEdgeMap | None = None
    aware: CorrelationAwareDecoder | None = None
    if "oracle" in decoders or "aware" in decoders:
        smap = SiteEdgeMap(tmpl)
    if "aware" in decoders:
        assert smap is not None
        # Constructed from known statistics before any trajectory is drawn.
        aware = CorrelationAwareDecoder(smap, tmpl, process)

    ss = np.random.SeedSequence(seed)
    traj_seed, shot_seed = ss.spawn(2)
    traj_rng = np.random.default_rng(traj_seed)
    shot_rng = np.random.default_rng(shot_seed)

    errors = np.zeros((len(decoders), n_traj), dtype=np.int64)
    for i in range(n_traj):
        field = sample_noise_field(process, tmpl.n_rows, tmpl.n_moments, plc.rho, traj_rng)
        probs = site_probabilities(tmpl, field)
        noisy = inject_sites(tmpl, probs)
        sampler = noisy.compile_detector_sampler(seed=int(shot_rng.integers(2**63)))
        det, obs = sampler.sample(shots, separate_observables=True)
        actual = obs[:, 0]
        for j, dec in enumerate(decoders):
            if dec == "blind":
                pred = blind.decode_batch(det)
            elif dec == "oracle":
                assert smap is not None
                pred = oracle_matching(smap, probs).decode_batch(det)
            else:
                assert aware is not None
                pred = aware.decode_batch(det)
            errors[j, i] = int(np.count_nonzero(pred[:, 0] != actual))

    return PointResult(
        model=model,
        config=plc.label,
        rho=plc.rho,
        tau_c=float("nan") if tau_c is None else float(tau_c),
        distance=distance,
        p_0=p_0,
        shots=shots,
        n_traj=n_traj,
        seed=seed,
        decoders=tuple(decoders),
        errors=errors,
    )


def point_seed(base_seed: int, key: Sequence[int]) -> int:
    """Deterministic per-point integer seed: ``SeedSequence(base, spawn_key=key)``."""
    ss = np.random.SeedSequence(base_seed, spawn_key=tuple(int(k) for k in key))
    return int(ss.generate_state(1)[0])


def run_sweep_v2(
    process: SampledProcess,
    model: str,
    distances: Sequence[int],
    p_0_grid: NDArray[np.float64],
    *,
    m: float,
    sigma: float = 1.0,
    placement: Placement | None = None,
    p_meas: float | None = None,
    p_2q: float | None = None,
    shots: int,
    n_traj: int,
    base_seed: int,
    spawn_prefix: Sequence[int] = (),
    decoders: Sequence[str] = ("blind",),
    tau_c: float | None = None,
) -> list[PointResult]:
    """Sweep :func:`run_point_v2` over (distance x p_0 grid).

    Point (i_d, i_p) uses ``point_seed(base_seed, (*spawn_prefix, i_d, i_p))``.

    Returns
    -------
    list of PointResult, row-major in (distance, p_0).
    """
    out: list[PointResult] = []
    for i_d, d in enumerate(distances):
        for i_p, p0 in enumerate(np.asarray(p_0_grid, dtype=np.float64)):
            out.append(
                run_point_v2(
                    process,
                    model,
                    int(d),
                    float(p0),
                    m=m,
                    sigma=sigma,
                    placement=placement,
                    p_meas=p_meas,
                    p_2q=p_2q,
                    shots=shots,
                    n_traj=n_traj,
                    seed=point_seed(base_seed, (*spawn_prefix, i_d, i_p)),
                    decoders=decoders,
                    tau_c=tau_c,
                )
            )
    return out
