"""v2 noise placements: composable correlated-noise sites on a Stim circuit.

Design note: docs/v2_design_note.md, sections 3.1 (noise field) and 3.2 (sites).

A *placement* selects which error instructions ("sites") are modulated by a
noise trajectory:

- ``gate_dephasing`` (v1, default on): ``Z_ERROR`` after every gate in
  ``DATA_GATES`` on each of its qubit targets -- ancillas included (run-log
  flag F1) -- driven by that qubit's row of the noise field.
- ``measurement`` (A1): the ``MR`` flip probability of each ancilla
  measurement follows the ancilla's own row.
- ``two_qubit`` (A2): after every two-qubit gate on pair (a, b), one extra
  ``Z_ERROR`` on each of a and b at a common rate driven by a per-coupler row
  (rate-correlated, not event-correlated; design note 3.2).
- ``rho`` (A3): common-mode mixing of every row,
  ``X_r = sqrt(rho) X_c + sqrt(1 - rho) X_r^ind``.

Every site maps a field value to a probability through the v1 linear map
``p_s = clip(p_b(s) + alpha_s * X_{row(s)}(moment(s)), 0, 1)`` with
``alpha_s = m * p_b(s) / sigma``. Because every row of the field is marginally
N(0, sigma^2) in every arm, the per-site marginal is identical across arms by
construction (the matched-marginal principle).

With the default placement the sampled circuit is identical to the v1
template path (``compile_injection_template`` / ``inject_from_template``),
which is what makes v2 reproduce v1 bit-identically for the same seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import stim
from numpy.typing import NDArray

from nonmarkov_qec.noise.injection import DATA_GATES, MEASUREMENT_GATES, PASSTHROUGH

#: Two-qubit gate names that receive A2 sites (one per qubit of each pair).
TWO_QUBIT_GATES: frozenset[str] = frozenset({"CX", "CNOT", "CZ"})

#: Site-kind codes stored in :attr:`SiteTemplate.kind`.
KIND_DEPHASING = 0
KIND_MEASUREMENT = 1
KIND_TWO_QUBIT = 2

#: Gates whose measurement is followed by a reset (ancilla measurements).
_MEASURE_RESET: frozenset[str] = frozenset({"MR", "MRX", "MRY", "MRZ"})

_PLACEHOLDER = "{:.17g}"


class SampledProcess(Protocol):
    """A stationary noise process usable as the v2 noise-field source."""

    def sample(
        self,
        n_steps: int,
        dt: float,
        n_trajectories: int = ...,
        rng: np.random.Generator | None = ...,
    ) -> NDArray[np.float64]: ...

    def autocovariance(self, lags: NDArray[np.float64] | float) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class Placement:
    """Which noise sites are trajectory-modulated (design note section 3.2).

    Attributes
    ----------
    gate_dephasing
        v1 path: ``Z_ERROR`` after each ``DATA_GATES`` gate on every target.
    measurement
        A1: ancilla ``MR`` flip probability modulated by the ancilla's row.
    two_qubit
        A2: coupler-driven extra dephasing on both qubits of each CX.
    rho
        A3 common-mode fraction in [0, 1]. 0 means independent rows.
    """

    gate_dephasing: bool = True
    measurement: bool = False
    two_qubit: bool = False
    rho: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")

    @property
    def label(self) -> str:
        """Short configuration label, e.g. ``"V1"``, ``"A12"``, ``"A123-rho0.5"``."""
        parts = ""
        if self.measurement:
            parts += "1"
        if self.two_qubit:
            parts += "2"
        if self.rho > 0.0:
            parts += "3"
        base = "V1" if not parts else f"A{parts}"
        if not self.gate_dephasing:
            base += "-nodeph"
        if self.rho > 0.0:
            base += f"-rho{self.rho:g}"
        return base


def mix_common_mode(
    raw: NDArray[np.float64], rho: float
) -> NDArray[np.float64]:
    """Apply common-mode mixing to independently sampled rows.

    ``X_r = sqrt(rho) * raw[-1] + sqrt(1 - rho) * raw[r]`` for every row
    ``r < raw.shape[0] - 1``. If the rows of ``raw`` are independent,
    zero-mean, stationary Gaussian processes with a common autocovariance
    ``C(lag)``, the output rows have autocovariance ``C(lag)`` and equal-time
    (indeed equal-lag) cross-covariance ``rho * C(lag)`` -- the marginal is
    preserved exactly (design note 3.1).

    Parameters
    ----------
    raw
        Shape ``(n_rows + 1, n_moments)``; the last row is the common mode.
    rho
        Common-mode fraction in [0, 1].

    Returns
    -------
    ndarray of shape (n_rows, n_moments)
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    common = raw[-1:, :]
    ind = raw[:-1, :]
    return np.asarray(np.sqrt(rho) * common + np.sqrt(1.0 - rho) * ind, dtype=np.float64)


def sample_noise_field(
    process: SampledProcess,
    n_rows: int,
    n_moments: int,
    rho: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Sample one noise field for one trajectory (design note 3.1).

    With ``rho == 0`` this is exactly v1's call
    ``process.sample(n_steps=n_moments - 1, dt=1.0, n_trajectories=n_rows,
    rng=rng)``, so the RNG stream is consumed identically (bit-identity).
    With ``rho > 0`` one extra row is drawn in the same call and used as the
    common mode (:func:`mix_common_mode`).

    Parameters
    ----------
    process
        Stationary noise process with ``.sample(n_steps, dt, n_trajectories,
        rng) -> (n_trajectories, n_steps + 1)``.
    n_rows
        Number of field rows (qubits, plus couplers when A2 is on).
    n_moments
        Number of circuit moments (TICK count + 1).
    rho
        Common-mode fraction in [0, 1].
    rng
        Generator for the draw.

    Returns
    -------
    ndarray of shape (n_rows, n_moments)
        Row ``r``, column ``k`` is ``X_r(k)``; the clock is one moment (dt=1).
    """
    if rho == 0.0:
        return process.sample(
            n_steps=n_moments - 1, dt=1.0, n_trajectories=n_rows, rng=rng
        )
    raw = process.sample(
        n_steps=n_moments - 1, dt=1.0, n_trajectories=n_rows + 1, rng=rng
    )
    return mix_common_mode(raw, rho)


def field_covariance(
    process: SampledProcess,
    rho: float,
    rows_a: NDArray[np.intp],
    moments_a: NDArray[np.intp],
    rows_b: NDArray[np.intp],
    moments_b: NDArray[np.intp],
) -> NDArray[np.float64]:
    """Exact covariance of noise-field entries (design note 3.1).

    ``Cov(X_r(k), X_r'(k')) = C(|k - k'|) * [rho + (1 - rho) * (r == r')]``,
    where ``C`` is ``process.autocovariance``.

    Returns
    -------
    ndarray of shape (len(rows_a), len(rows_b))
    """
    lag = np.abs(moments_a[:, None] - moments_b[None, :]).astype(np.float64)
    same = (rows_a[:, None] == rows_b[None, :]).astype(np.float64)
    return np.asarray(
        process.autocovariance(lag) * (rho + (1.0 - rho) * same), dtype=np.float64
    )


@dataclass(frozen=True)
class SiteTemplate:
    """Precompiled noise sites for one (circuit, placement, rates) point.

    Arrays are indexed by site ``s`` (shape ``(n_sites,)``).

    Attributes
    ----------
    template
        Stim circuit text for SAMPLING. Placeholders ``{:.17g}`` appear for
        the sites listed in ``slot_sites`` (in that order). Unmodulated
        measurement sites are written literally, grouped exactly as in v1.
    analysis_template
        Stim circuit text for DEM ANALYSIS only (never sampled): every site
        is its own instruction tagged ``[s<index>]`` with a placeholder,
        in site order, so ``explain_detector_error_model_errors`` maps each
        DEM error to its sites through ``noise_tag``.
    slot_sites
        Site indices in the order of ``template``'s placeholders.
    kind
        Site kind (``KIND_DEPHASING``, ``KIND_MEASUREMENT``, ``KIND_TWO_QUBIT``).
    qubit
        Qubit the site's error acts on.
    row
        Noise-field row driving the site.
    moment
        Moment index k of the site.
    p_base, alpha
        Base probability and sensitivity; ``p_s = clip(p_base + alpha * X)``.
    n_qubits, n_couplers, n_moments
        Field dimensions: ``n_rows = n_qubits + n_couplers``.
    couplers
        Coupler pairs ``(a, b)`` with ``a < b``; coupler ``e`` is row
        ``n_qubits + e``.
    placement
        The placement compiled.
    """

    template: str
    analysis_template: str
    slot_sites: NDArray[np.intp]
    kind: NDArray[np.int8]
    qubit: NDArray[np.intp]
    row: NDArray[np.intp]
    moment: NDArray[np.intp]
    p_base: NDArray[np.float64]
    alpha: NDArray[np.float64]
    n_qubits: int
    n_couplers: int
    n_moments: int
    couplers: tuple[tuple[int, int], ...]
    placement: Placement = field(default_factory=Placement)

    @property
    def n_sites(self) -> int:
        """Number of noise sites."""
        return int(self.kind.shape[0])

    @property
    def n_rows(self) -> int:
        """Number of noise-field rows (qubits + couplers)."""
        return self.n_qubits + self.n_couplers


def compile_site_template(
    base_circuit: stim.Circuit,
    placement: Placement,
    *,
    p_0: float,
    m: float,
    sigma: float,
    p_meas: float,
    p_2q: float | None = None,
) -> SiteTemplate:
    """Compile a bare circuit into a :class:`SiteTemplate` (design note 3.2).

    Parameters
    ----------
    base_circuit
        Noiseless Stim circuit (may contain REPEAT blocks; flattened here).
    placement
        Which sites are modulated.
    p_0
        Base per-gate dephasing probability.
    m
        Modulation depth; ``alpha_s = m * p_base(s) / sigma``.
    sigma
        Stationary standard deviation of every field row.
    p_meas
        Base measurement flip probability (all measurement targets).
    p_2q
        Base A2 probability; defaults to ``p_0``. Ignored unless
        ``placement.two_qubit``.

    Returns
    -------
    SiteTemplate
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    p2q = p_0 if p_2q is None else p_2q
    circuit = base_circuit.flattened()

    # Qubit count follows the v1 template rule (data + measurement targets).
    n_qubits = 0
    couplers: dict[tuple[int, int], int] = {}
    for it in circuit:
        if isinstance(it, stim.CircuitRepeatBlock):
            raise AssertionError("unexpected CircuitRepeatBlock after flattened()")
        if it.name in DATA_GATES or it.name in MEASUREMENT_GATES:
            for t in it.targets_copy():
                if t.is_qubit_target:
                    n_qubits = max(n_qubits, t.value + 1)
        if placement.two_qubit and it.name in TWO_QUBIT_GATES:
            vals = [t.value for t in it.targets_copy() if t.is_qubit_target]
            for a, b in zip(vals[::2], vals[1::2], strict=True):
                key = (min(a, b), max(a, b))
                if key not in couplers:
                    couplers[key] = len(couplers)

    alpha_g = m * p_0 / sigma
    alpha_m = m * p_meas / sigma
    alpha_2 = m * p2q / sigma

    lines: list[str] = []
    alines: list[str] = []
    slot_sites: list[int] = []
    kind: list[int] = []
    qubit: list[int] = []
    row: list[int] = []
    moment: list[int] = []
    p_base: list[float] = []
    alpha: list[float] = []

    def add_site(k_: int, q_: int, r_: int, kmom: int, pb: float, al: float) -> int:
        s = len(kind)
        kind.append(k_)
        qubit.append(q_)
        row.append(r_)
        moment.append(kmom)
        p_base.append(pb)
        alpha.append(al)
        return s

    k = 0
    for it in circuit:
        assert isinstance(it, stim.CircuitInstruction)
        name = it.name
        if name == "TICK":
            lines.append("TICK")
            alines.append("TICK")
            k += 1
        elif name in DATA_GATES:
            lines.append(str(it))
            alines.append(str(it))
            targets = [t.value for t in it.targets_copy() if t.is_qubit_target]
            if placement.gate_dephasing:
                for q in targets:
                    s = add_site(KIND_DEPHASING, q, q, k, p_0, alpha_g)
                    lines.append(f"Z_ERROR({_PLACEHOLDER}) {q}")
                    alines.append(f"Z_ERROR[s{s}]({_PLACEHOLDER}) {q}")
                    slot_sites.append(s)
            if placement.two_qubit and name in TWO_QUBIT_GATES:
                for a, b in zip(targets[::2], targets[1::2], strict=True):
                    e = couplers[(min(a, b), max(a, b))]
                    for q in (a, b):
                        s = add_site(KIND_TWO_QUBIT, q, n_qubits + e, k, p2q, alpha_2)
                        lines.append(f"Z_ERROR({_PLACEHOLDER}) {q}")
                        alines.append(f"Z_ERROR[s{s}]({_PLACEHOLDER}) {q}")
                        slot_sites.append(s)
        elif name in MEASUREMENT_GATES:
            targets = [t.value for t in it.targets_copy() if t.is_qubit_target]
            modulated = placement.measurement and name in _MEASURE_RESET
            site_ids = [
                add_site(KIND_MEASUREMENT, q, q, k, p_meas, alpha_m if modulated else 0.0)
                for q in targets
            ]
            if modulated:
                for q, s in zip(targets, site_ids, strict=True):
                    lines.append(f"{name}({_PLACEHOLDER}) {q}")
                    slot_sites.append(s)
            else:
                # Literal, grouped exactly as the v1 template (bit-identity).
                lines.append(f"{name}({p_meas!r}) " + " ".join(str(q) for q in targets))
            for q, s in zip(targets, site_ids, strict=True):
                alines.append(f"{name}[s{s}]({_PLACEHOLDER}) {q}")
        elif name in PASSTHROUGH:
            lines.append(str(it))
            alines.append(str(it))
        else:
            raise ValueError(f"unrecognised gate '{name}' in base circuit")

    ordered = sorted(couplers.items(), key=lambda kv: kv[1])
    return SiteTemplate(
        template="\n".join(lines),
        analysis_template="\n".join(alines),
        slot_sites=np.asarray(slot_sites, dtype=np.intp),
        kind=np.asarray(kind, dtype=np.int8),
        qubit=np.asarray(qubit, dtype=np.intp),
        row=np.asarray(row, dtype=np.intp),
        moment=np.asarray(moment, dtype=np.intp),
        p_base=np.asarray(p_base, dtype=np.float64),
        alpha=np.asarray(alpha, dtype=np.float64),
        n_qubits=n_qubits,
        n_couplers=len(couplers),
        n_moments=k + 1,
        couplers=tuple(pair for pair, _ in ordered),
        placement=placement,
    )


def site_probabilities(
    tmpl: SiteTemplate, noise_field: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per-site probabilities ``clip(p_base + alpha * X[row, moment], 0, 1)``.

    Parameters
    ----------
    tmpl
        Compiled site template.
    noise_field
        Shape ``(n_rows, n_moments)`` (at least ``tmpl.n_rows`` rows).

    Returns
    -------
    ndarray of shape (n_sites,)
    """
    if noise_field.shape[1] != tmpl.n_moments:
        raise ValueError(
            f"template expects {tmpl.n_moments} moments but field has "
            f"{noise_field.shape[1]} columns"
        )
    if noise_field.shape[0] < tmpl.n_rows:
        raise ValueError(
            f"field has {noise_field.shape[0]} rows but template needs {tmpl.n_rows}"
        )
    x = noise_field[tmpl.row, tmpl.moment]
    return np.asarray(np.clip(tmpl.p_base + tmpl.alpha * x, 0.0, 1.0), dtype=np.float64)


def inject_sites(tmpl: SiteTemplate, probs: NDArray[np.float64]) -> stim.Circuit:
    """Build the sampled noisy circuit from per-site probabilities.

    Parameters
    ----------
    tmpl
        Compiled site template.
    probs
        Shape ``(n_sites,)``, e.g. from :func:`site_probabilities`.
    """
    vals = probs[tmpl.slot_sites].tolist()
    return stim.Circuit(tmpl.template.format(*vals))


def analysis_circuit(tmpl: SiteTemplate, probs: NDArray[np.float64]) -> stim.Circuit:
    """Build the tagged analysis circuit (never sampled; DEM analysis only)."""
    return stim.Circuit(tmpl.analysis_template.format(*probs.tolist()))
