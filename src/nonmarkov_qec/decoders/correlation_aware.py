"""Decoder ladder for v2: site->edge map, oracle (D1), correlation-aware (D2).

Design note: docs/v2_design_note.md sections 3.4-3.6.

- :class:`SiteEdgeMap` maps every noise site of a :class:`SiteTemplate` to
  the matching-graph edge its fault flips (every v2 placement is graphlike,
  so each site maps to at most one edge). It is read from the DEM of the
  *tagged analysis circuit* (one ``[s<i>]`` tag per site; stim >= 1.15).
  Edge probabilities combine their sites with the XOR rule
  ``p_e = (1 - prod_s (1 - 2 p_s)) / 2`` -- the rule stim uses to merge
  identical-symptom faults and pymatching uses to merge parallel edges --
  floored at ``EDGE_P_FLOOR`` (clip policy, design note 3.4).
- D1 (oracle) is MWPM with the realized per-site probabilities through the
  map (:meth:`SiteEdgeMap.matching_for`).
- D2 (:class:`CorrelationAwareDecoder`) uses only the known noise statistics
  and each shot's own syndrome (leakage rule, design note 3.6): first-pass
  MWPM -> matched-edge indicators y -> LMMSE posterior mean of the site
  probabilities -> reweighted second-pass MWPM through the same map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import scipy.sparse as sp
import stim
from numpy.typing import NDArray

from nonmarkov_qec.decoders.smoother import lmmse_posterior
from nonmarkov_qec.noise.placement import (
    SampledProcess,
    SiteTemplate,
    analysis_circuit,
    field_covariance,
)

#: Floor on matching-edge probabilities (weight ~= 27.6): an edge whose sites
#: all clipped to p = 0 stays in the graph but is effectively forbidden.
EDGE_P_FLOOR = 1e-12

#: Clip range for D2's posterior site probabilities.
SITE_P_MIN = 1e-6
SITE_P_MAX = 0.5 - 1e-6

_PROBE_P = 0.01

EdgeKey = tuple[int, int]


def _edge_key(a: int, b: int) -> EdgeKey:
    """Canonical edge key: (lo, hi) for detector pairs, (det, -1) for boundary."""
    if a < 0 or b < 0:
        return (max(a, b), -1)
    return (min(a, b), max(a, b))


def edge_weights(p_e: NDArray[np.float64]) -> NDArray[np.float64]:
    """MWPM weights ``ln((1 - p_e) / p_e)``; same shape as ``p_e``."""
    return np.asarray(np.log1p(-p_e) - np.log(p_e), dtype=np.float64)


class SiteEdgeMap:
    """Exact site -> matching-edge map for one :class:`SiteTemplate`.

    Attributes
    ----------
    site_edge
        Shape ``(n_sites,)``: edge index of each site's fault, or -1 if the
        fault flips no detector and no observable.
    edges
        Edge keys ``(u, v)`` (``v = -1`` for a boundary edge), length n_edges.
    edge_observable
        Shape ``(n_edges,)`` bool: whether the edge flips logical observable 0.
    num_detectors
        Number of detectors in the circuit.
    check_matrix
        ``H`` (csc, ``(num_detectors, n_edges)``) for ``Matching.from_check_matrix``.
    faults_matrix
        ``F`` (csc, ``(1, n_edges)``): observable incidence.
    """

    def __init__(self, tmpl: SiteTemplate) -> None:
        probe = np.full(tmpl.n_sites, _PROBE_P)
        circuit = analysis_circuit(tmpl, probe)
        if circuit.num_observables != 1:
            raise ValueError(
                f"SiteEdgeMap requires exactly 1 observable, got {circuit.num_observables}"
            )
        dem = circuit.detector_error_model(decompose_errors=True)
        site_edge = np.full(tmpl.n_sites, -1, dtype=np.intp)
        index: dict[EdgeKey, int] = {}
        obs_flag: list[bool] = []
        for inst in dem.flattened():
            if not isinstance(inst, stim.DemInstruction) or inst.type != "error":
                continue
            tag = inst.tag
            if not tag.startswith("s"):
                raise ValueError(f"untagged DEM error {inst!s}")
            site = int(tag[1:])
            dets: list[int] = []
            obs = False
            for t in inst.targets_copy():
                if t.is_separator():
                    raise ValueError(f"site {site} fault is not graphlike: {inst!s}")
                if t.is_relative_detector_id():
                    dets.append(int(t.val))
                elif t.is_logical_observable_id():
                    obs = not obs
            if len(dets) == 0 or len(dets) > 2:
                raise ValueError(f"site {site} fault is not graphlike: {inst!s}")
            key = _edge_key(dets[0], dets[1] if len(dets) == 2 else -1)
            if key not in index:
                index[key] = len(index)
                obs_flag.append(obs)
            elif obs_flag[index[key]] != obs:
                raise ValueError(f"edge {key} has inconsistent observable membership")
            if site_edge[site] != -1:
                raise ValueError(f"site {site} maps to more than one DEM error")
            site_edge[site] = index[key]

        self.site_edge: NDArray[np.intp] = site_edge
        self.edges: list[EdgeKey] = sorted(index, key=lambda k: index[k])
        self._index = index
        self.edge_observable: NDArray[np.bool_] = np.asarray(obs_flag, dtype=np.bool_)
        self.num_detectors = int(dem.num_detectors)
        n_e = len(self.edges)
        rows: list[int] = []
        cols: list[int] = []
        for j, (u, v) in enumerate(self.edges):
            rows.append(u)
            cols.append(j)
            if v >= 0:
                rows.append(v)
                cols.append(j)
        self.check_matrix = sp.csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
            shape=(self.num_detectors, n_e),
        )
        fcols = np.flatnonzero(self.edge_observable)
        self.faults_matrix = sp.csc_matrix(
            (np.ones(fcols.size, dtype=np.uint8), (np.zeros(fcols.size, dtype=np.intp), fcols)),
            shape=(1, n_e),
        )

    @property
    def n_edges(self) -> int:
        """Number of matching edges."""
        return len(self.edges)

    def edge_index(self, a: int, b: int) -> int:
        """Edge index for a detector pair (or a detector and -1 for the boundary)."""
        return self._index[_edge_key(a, b)]

    def edge_probabilities(self, site_probs: NDArray[np.float64]) -> NDArray[np.float64]:
        """XOR-combined edge probabilities from per-site probabilities.

        Parameters
        ----------
        site_probs
            Shape ``(n_sites,)``.

        Returns
        -------
        ndarray of shape (n_edges,)
            ``max((1 - prod_s (1 - 2 p_s)) / 2, EDGE_P_FLOOR)`` over the sites
            of each edge.
        """
        active = self.site_edge >= 0
        return self._combine(self.site_edge[active], site_probs[active])

    def _combine(
        self, edge_of_site: NDArray[np.intp], p: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        pc = np.clip(p, 0.0, 0.5)
        with np.errstate(divide="ignore"):
            log_term = np.log1p(-2.0 * pc)
        total = np.bincount(edge_of_site, weights=log_term, minlength=self.n_edges)
        p_e = 0.5 * (1.0 - np.exp(total))
        return np.asarray(np.maximum(p_e, EDGE_P_FLOOR), dtype=np.float64)

    def matching_from_edge_probs(self, p_e: NDArray[np.float64]) -> pymatching.Matching:
        """PyMatching graph on the fixed edge structure with weights from ``p_e``."""
        return pymatching.Matching.from_check_matrix(
            self.check_matrix,
            weights=edge_weights(p_e),
            faults_matrix=self.faults_matrix,
            use_virtual_boundary_node=True,
        )

    def matching_for(self, site_probs: NDArray[np.float64]) -> pymatching.Matching:
        """MWPM graph for given per-site probabilities (D1 with the true ones)."""
        return self.matching_from_edge_probs(self.edge_probabilities(site_probs))


def oracle_matching(
    site_map: SiteEdgeMap, true_site_probs: NDArray[np.float64]
) -> pymatching.Matching:
    """D1: MWPM with the realized trajectory's exact per-site probabilities."""
    return site_map.matching_for(true_site_probs)


@dataclass(frozen=True)
class _Prior:
    active: NDArray[np.intp]
    edge_of_active: NDArray[np.intp]
    p_bar: NDArray[np.float64]
    y_bar: NDArray[np.float64]
    gain: NDArray[np.float64]
    offset: NDArray[np.float64]


class CorrelationAwareDecoder:
    """D2: single-shot, spectrum-informed reweighting decoder.

    The constructor takes ONLY known noise statistics (leakage rule, design
    note 3.6): the site template (sites, base rates, sensitivities), the
    process's autocovariance, and the common-mode fraction. It never sees a
    trajectory, a realized circuit, or another shot's syndrome; decoding is
    deterministic and per-shot independent.

    Parameters
    ----------
    site_map
        Site->edge map for ``tmpl``.
    tmpl
        Compiled site template (known statistics only).
    process
        Noise process; only ``autocovariance`` is used.
    rho
        Common-mode fraction; defaults to ``tmpl.placement.rho``.
    """

    def __init__(
        self,
        site_map: SiteEdgeMap,
        tmpl: SiteTemplate,
        process: SampledProcess,
        *,
        rho: float | None = None,
    ) -> None:
        self.site_map = site_map
        rho_eff = tmpl.placement.rho if rho is None else float(rho)
        active = np.flatnonzero(site_map.site_edge >= 0).astype(np.intp)
        edge_of = site_map.site_edge[active]
        p_bar = tmpl.p_base[active]
        alpha = tmpl.alpha[active]
        rows = tmpl.row[active]
        moms = tmpl.moment[active]
        # Prior covariance of site probabilities (design note 3.5 step 3).
        c_p = np.outer(alpha, alpha) * field_covariance(
            process, rho_eff, rows, moms, rows, moms
        )
        n_e = site_map.n_edges
        a_mat = np.zeros((n_e, active.size), dtype=np.float64)
        a_mat[edge_of, np.arange(active.size)] = 1.0
        y_bar = site_map._combine(edge_of, p_bar)
        a_c_at = a_mat @ c_p @ a_mat.T
        d_e = y_bar * (1.0 - y_bar) - np.diag(a_c_at)
        d_e = np.maximum(d_e, 1e-15)
        post = lmmse_posterior(c_p, a_mat, d_e)
        self._prior = _Prior(
            active=active,
            edge_of_active=edge_of,
            p_bar=p_bar,
            y_bar=y_bar,
            gain=post.gain,
            offset=p_bar - post.gain @ y_bar,
        )
        self.first_pass = site_map.matching_from_edge_probs(y_bar)

    def posterior_site_probs(self, matched_edges: NDArray[np.intp]) -> NDArray[np.float64]:
        """LMMSE posterior mean of active-site probabilities given matched edges.

        Returns
        -------
        ndarray of shape (n_active_sites,), clipped to [SITE_P_MIN, SITE_P_MAX].
        """
        pr = self._prior
        p_hat = pr.offset + pr.gain[:, matched_edges].sum(axis=1)
        return np.asarray(np.clip(p_hat, SITE_P_MIN, SITE_P_MAX), dtype=np.float64)

    def _matched_edges(self, syndrome: NDArray[np.bool_]) -> NDArray[np.intp]:
        pairs = self.first_pass.decode_to_edges_array(syndrome)
        idx = [self.site_map.edge_index(int(a), int(b)) for a, b in pairs]
        return np.asarray(sorted(idx), dtype=np.intp)

    def decode_batch(self, detectors: NDArray[np.bool_]) -> NDArray[np.uint8]:
        """Decode each shot independently; returns predictions ``(shots, 1)``.

        Parameters
        ----------
        detectors
            Shape ``(shots, num_detectors)`` bool detection events.
        """
        shots = detectors.shape[0]
        out = np.zeros((shots, 1), dtype=np.uint8)
        cache: dict[tuple[int, ...], int] = {}
        pr = self._prior
        for i in range(shots):
            syn = detectors[i]
            if not syn.any():
                continue
            matched = self._matched_edges(syn)
            key = tuple(int(e) for e in matched)
            hit = cache.get(key)
            if hit is None:
                p_hat = self.posterior_site_probs(matched)
                p_e = self.site_map._combine(pr.edge_of_active, p_hat)
                m2 = self.site_map.matching_from_edge_probs(p_e)
                hit = int(m2.decode(syn)[0])
                cache[key] = hit
            out[i, 0] = hit
        return out
