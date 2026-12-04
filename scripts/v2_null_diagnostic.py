"""POST-HOC diagnostic for the C3 null: why does D2 not change predictions?

Exploratory. Written AFTER the locked analysis (scripts/v2_analysis.py) and
not part of any claim verdict. It uses seeds disjoint from production
(exp key 5) and compares, on the same syndromes:

- blind (D0), oracle (D1), aware (D2, as shipped);
- "extrinsic": D2 with each matched edge's own indicator removed from the
  estimate of that edge's own site probabilities, so that the first pass
  cannot vouch for itself.

Run from the repo root:
    uv run python scripts/v2_null_diagnostic.py
Writes docs/figures/v2/null_diagnostic.csv.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray
from v2_common import A_CONFIGS, ARMS, CONFIGS, OUT, PROD_BASE, M, arm_label, process_for

from nonmarkov_qec.benchmarks.sweep_v2 import point_seed
from nonmarkov_qec.codes.surface_code import surface_code
from nonmarkov_qec.decoders.correlation_aware import (
    SITE_P_MAX,
    SITE_P_MIN,
    CorrelationAwareDecoder,
    SiteEdgeMap,
    edge_weights,
    oracle_matching,
)
from nonmarkov_qec.decoders.matching import matching_from_circuit
from nonmarkov_qec.noise.placement import (
    compile_site_template,
    inject_sites,
    sample_noise_field,
    site_probabilities,
)

EXP_DIAG = 5
D, SHOTS, N_TRAJ = 5, 4000, 150


class ExtrinsicDecoder(CorrelationAwareDecoder):
    """D2 without self-evidence: an edge's own indicator does not move its own sites."""

    def posterior_site_probs(self, matched_edges: NDArray[np.intp]) -> NDArray[np.float64]:
        pr = self._prior
        p_hat = pr.offset + pr.gain[:, matched_edges].sum(axis=1)
        for e in matched_edges:
            own = pr.edge_of_active == e
            p_hat[own] -= pr.gain[own, e] * (1.0 - pr.y_bar[e])
        return np.asarray(np.clip(p_hat, SITE_P_MIN, SITE_P_MAX), dtype=np.float64)


def run(args: tuple[int, int, float]) -> list[object]:
    cfg, arm, p0 = args
    plc, proc = CONFIGS[cfg], process_for(arm)
    tmpl = compile_site_template(surface_code(D, D).circuit, plc, p_0=p0, m=M, sigma=1.0,
                                 p_meas=p0, p_2q=p0)
    zero = np.zeros((tmpl.n_rows, tmpl.n_moments))
    blind = matching_from_circuit(inject_sites(tmpl, site_probabilities(tmpl, zero)))
    smap = SiteEdgeMap(tmpl)
    aware = CorrelationAwareDecoder(smap, tmpl, proc)
    extr = ExtrinsicDecoder(smap, tmpl, proc)
    t_ss, s_ss = np.random.SeedSequence(point_seed(PROD_BASE, (EXP_DIAG, cfg, arm, D, 0))).spawn(2)
    t_rng, s_rng = np.random.default_rng(t_ss), np.random.default_rng(s_ss)
    err = np.zeros((4, N_TRAJ))
    flips = np.zeros(4, dtype=int)
    for i in range(N_TRAJ):
        probs = site_probabilities(
            tmpl, sample_noise_field(proc, tmpl.n_rows, tmpl.n_moments, plc.rho, t_rng))
        sampler = inject_sites(tmpl, probs).compile_detector_sampler(
            seed=int(s_rng.integers(2**63)))
        det, obs = sampler.sample(SHOTS, separate_observables=True)
        preds = [blind.decode_batch(det), oracle_matching(smap, probs).decode_batch(det),
                 aware.decode_batch(det), extr.decode_batch(det)]
        for j, pred in enumerate(preds):
            err[j, i] = np.count_nonzero(pred[:, 0] != obs[:, 0])
            flips[j] += np.count_nonzero(pred[:, 0] != preds[0][:, 0])
    # Largest weight change D2 can make from one matched edge, vs the oracle's typical one.
    pr = aware._prior
    w0 = edge_weights(pr.y_bar)
    dw_max = 0.0
    for e in range(smap.n_edges):
        p_e = smap._combine(pr.edge_of_active, aware.posterior_site_probs(np.array([e])))
        dw = np.abs(edge_weights(p_e) - w0)
        dw_max = max(dw_max, float(dw.max()))
    dw_oracle = float(np.median(np.abs(edge_weights(smap.edge_probabilities(probs)) - w0)))

    def stat(j: int) -> tuple[float, float]:
        diff = (err[0] - err[j]) / SHOTS
        return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(N_TRAJ))

    row: list[object] = [plc.label, arm_label(arm), p0, float(err[0].mean() / SHOTS)]
    for j in (1, 2, 3):
        row += [*stat(j), int(flips[j])]
    return [*row, dw_max, dw_oracle]


def main() -> None:
    data = json.loads((OUT / "pilot.json").read_text())["p_hat"]
    ph = {int(v["cfg"]): float(v["p_hat_2sf"]) for v in data.values()}
    jobs = [(c, a, ph[c]) for c in A_CONFIGS for a in ARMS if a in (3, 4)]
    head = ["config", "arm", "p_0", "pL_blind"]
    for n in ("oracle", "aware", "extrinsic"):
        head += [f"gain_{n}", f"se_{n}", f"flips_{n}"]
    head += ["max_dw_one_edge", "median_dw_oracle"]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(run, jobs))
    with (OUT / "null_diagnostic.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([head, *rows])
    print(" ".join(head))
    for r in rows:
        print(*(f"{x:.3g}" if isinstance(x, float) else x for x in r))


if __name__ == "__main__":
    main()
