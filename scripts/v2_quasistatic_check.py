"""POST-HOC check of the rho = 1 threshold drop against its quasi-static limit.

Exploratory; not part of any claim verdict. For rho = 1 and tau_c -> infinity
every site sees the same constant X ~ N(0, 1) for a whole patch, so
p_L = E_X[p_L(p_b (1 + m X))]. This script evaluates that average by
stratified quadrature over X (no OU process involved) and extracts the
crossing, to compare with the simulated tau_c = 200 arm.

Run from the repo root:
    uv run python scripts/v2_quasistatic_check.py
Writes docs/figures/v2/quasistatic_check.csv.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm
from v2_common import A_MULTIPLIERS, CONFIGS, DISTANCES, OUT, PROD_BASE, M

from nonmarkov_qec.benchmarks.sweep_v2 import point_seed
from nonmarkov_qec.benchmarks.threshold import crossing_threshold
from nonmarkov_qec.codes.surface_code import surface_code
from nonmarkov_qec.decoders.matching import matching_from_circuit
from nonmarkov_qec.noise.placement import compile_site_template, inject_sites, site_probabilities

EXP_QS = 6
N_X, SHOTS = 64, 20000


def run(args: tuple[int, int, float]) -> tuple[int, float, float, float, float, float]:
    """(d, p_0, p_L averaged over X, stderr, p_L at X = 0, stderr)."""
    d, i, p0 = args
    tmpl = compile_site_template(surface_code(d, d).circuit, CONFIGS[3], p_0=p0, m=M, sigma=1.0,
                                 p_meas=p0, p_2q=p0)
    ones = np.ones((tmpl.n_rows, tmpl.n_moments))
    blind = matching_from_circuit(inject_sites(tmpl, site_probabilities(tmpl, 0.0 * ones)))
    rng = np.random.default_rng(point_seed(PROD_BASE, (EXP_QS, 3, 4, d, i)))

    def rate(x: float, shots: int) -> float:
        c = inject_sites(tmpl, site_probabilities(tmpl, x * ones))
        det, obs = c.compile_detector_sampler(seed=int(rng.integers(2**63))).sample(
            shots, separate_observables=True)
        return float(np.mean(blind.decode_batch(det)[:, 0] != obs[:, 0]))

    r = np.array([rate(float(x), SHOTS) for x in norm.ppf((np.arange(N_X) + 0.5) / N_X)])
    r0 = rate(0.0, N_X * SHOTS)
    n = N_X * SHOTS
    return (d, p0, float(r.mean()), float(np.sqrt(np.mean(r * (1 - r)) / n)), r0,
            float(np.sqrt(r0 * (1 - r0) / n)))


def main() -> None:
    data = json.loads((OUT / "pilot.json").read_text())["p_hat"]
    ph = next(float(v["p_hat_2sf"]) for v in data.values() if int(v["cfg"]) == 3)
    grid = ph * A_MULTIPLIERS
    jobs = [(d, i, float(p)) for d in DISTANCES for i, p in enumerate(grid)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(run, jobs))
    a = {d: np.array([r[1:] for r in res if r[0] == d]) for d in DISTANCES}
    out = [["limit", "p_th", "ci_lo", "ci_hi"]]
    for name, c in (("quasi_static_rho1", 1), ("constant_p", 3)):
        est = crossing_threshold(grid, a[3][:, c], a[3][:, c + 1], a[5][:, c], a[5][:, c + 1],
                                 rng=np.random.default_rng(99), n_boot=4000, ci=0.95)
        out.append([name, repr(est.p_th), repr(est.ci_lo), repr(est.ci_hi)])
        print(f"{name}: p_th = {est.p_th:.4e} [{est.ci_lo:.4e}, {est.ci_hi:.4e}]")
    with (OUT / "quasistatic_check.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows(out)


if __name__ == "__main__":
    main()
