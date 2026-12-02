"""v2 production runs: E4 (regression, runs first), E1/E2 (thresholds + ladder), E3 (Lambda).

Locked by docs/v2_design_note.md section 2.5. The A-configuration grids are
fixed by the pilot (docs/figures/v2/pilot.json, logged in docs/v2_run_log.md
before this script ran).

Run from the repo root:
    uv run python scripts/v2_production.py
Writes docs/figures/v2/{e4,e12,e3}_{raw,summary}.csv. Exits non-zero (and runs
nothing after E4) if E4(ii) fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from v2_common import (
    A_CONFIGS,
    A_MULTIPLIERS,
    ARMS,
    CONFIGS,
    DISTANCES,
    EXP_E3,
    EXP_E4,
    EXP_E12,
    OUT,
    PROD_BASE,
    V1_GRID,
    V1_P0_LAMBDA,
    Cell,
    arm_label,
    boot_rng,
    run_cells,
    threshold_for,
    write_raw,
    write_summary,
)

LADDER = ("blind", "oracle", "aware")
SHOTS = 4000
SHOTS_E3 = 20000

# v1 docs/results.md section 6 CIs (x 1e-3) for E4(ii).
V1_TABLE = {0: (3.24e-3, 3.48e-3), 1: (3.10e-3, 3.29e-3), 4: (3.20e-3, 3.46e-3)}


def n_traj(arm: int, e3: bool = False) -> int:
    if ARMS[arm] is None:
        return 100
    return 200 if e3 else 150


def p_hat() -> dict[int, float]:
    data = json.loads((OUT / "pilot.json").read_text())["p_hat"]
    return {int(v["cfg"]): float(v["p_hat_2sf"]) for v in data.values()}


def _longest_first(cells: list[Cell]) -> list[Cell]:
    return sorted(cells, key=lambda c: (-c.distance, -c.shots * c.n_traj))


def stage_e4() -> bool:
    cells = [
        Cell(EXP_E4, 0, arm, d, i, float(p), SHOTS, n_traj(arm), LADDER, PROD_BASE)
        for arm in ARMS
        for d in DISTANCES
        for i, p in enumerate(V1_GRID)
    ]
    res = run_cells(_longest_first(cells))
    write_raw(OUT / "e4_raw.csv", res)
    write_summary(OUT / "e4_summary.csv", res)
    ok = True
    for arm, (lo, hi) in V1_TABLE.items():
        rows = [x for x in res if x[0].arm == arm]
        est = threshold_for(rows, "blind", boot_rng(PROD_BASE, (EXP_E4, 0, arm)))
        overlap = est.ci_lo <= hi and lo <= est.ci_hi
        ok &= bool(overlap)
        print(f"[E4(ii)] {arm_label(arm)}: p_th = {est.p_th:.4e} CI [{est.ci_lo:.4e}, "
              f"{est.ci_hi:.4e}] vs v1 [{lo:.3e}, {hi:.3e}] -> "
              f"{'overlap' if overlap else 'NO OVERLAP'}", flush=True)
    return ok


def _g_sign(rows: list[tuple[Cell, object]]) -> int:
    """+1 if p_L(d=5) > p_L(d=3) at every point (D0), -1 if < everywhere, else 0."""
    by: dict[tuple[int, float], float] = {}
    for cell, r in rows:
        by[(cell.distance, cell.p_0)] = r.rate("blind")  # type: ignore[attr-defined]
    p0s = sorted({p for (_d, p) in by})
    g = np.array([by[(5, p)] - by[(3, p)] for p in p0s])
    if np.all(g > 0):
        return 1
    if np.all(g < 0):
        return -1
    return 0


def stage_e12() -> None:
    ph = p_hat()
    cells = [
        Cell(EXP_E12, cfg, arm, d, i, float(ph[cfg] * mult), SHOTS, n_traj(arm), LADDER,
             PROD_BASE)
        for cfg in A_CONFIGS
        for arm in ARMS
        for d in DISTANCES
        for i, mult in enumerate(A_MULTIPLIERS)
    ]
    res = run_cells(_longest_first(cells))
    # Locked unbracketed rule: extend once by 3 geometric points (design note C1).
    ratio = float(A_MULTIPLIERS[1] / A_MULTIPLIERS[0])
    ext: list[Cell] = []
    for cfg in A_CONFIGS:
        for arm in ARMS:
            rows = [x for x in res if x[0].cfg == cfg and x[0].arm == arm]
            sign = _g_sign(rows)  # type: ignore[arg-type]
            if sign == 0:
                continue
            if sign > 0:
                mults = A_MULTIPLIERS[0] / ratio ** np.arange(1, 4)
                idx = (9, 10, 11)
            else:
                mults = A_MULTIPLIERS[-1] * ratio ** np.arange(1, 4)
                idx = (12, 13, 14)
            print(f"[E1 extend] {CONFIGS[cfg].label} {arm_label(arm)}: g "
                  f"{'> 0' if sign > 0 else '< 0'} everywhere -> +3 points", flush=True)
            ext += [
                Cell(EXP_E12, cfg, arm, d, i, float(ph[cfg] * mu), SHOTS, n_traj(arm),
                     LADDER, PROD_BASE)
                for d in DISTANCES
                for i, mu in zip(idx, mults, strict=True)
            ]
    if ext:
        res += run_cells(_longest_first(ext))
    write_raw(OUT / "e12_raw.csv", res)
    write_summary(OUT / "e12_summary.csv", res)


def stage_e3() -> None:
    ph = p_hat()
    p_lam = {0: V1_P0_LAMBDA, **{cfg: 0.5 * ph[cfg] for cfg in A_CONFIGS}}
    cells = [
        Cell(EXP_E3, cfg, arm, d, 0, float(p_lam[cfg]), SHOTS_E3, n_traj(arm, e3=True),
             LADDER, PROD_BASE)
        for cfg in CONFIGS
        for arm in ARMS
        for d in DISTANCES
    ]
    res = run_cells(_longest_first(cells))
    write_raw(OUT / "e3_raw.csv", res)
    write_summary(OUT / "e3_summary.csv", res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "e4", "e12", "e3"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.stage in ("all", "e4"):
        print("== E4 ==", flush=True)
        if not stage_e4():
            print("E4(ii) FAILED: halting production (design note E4).", flush=True)
            return 1
        print(f"E4 done ({time.time() - t0:.0f} s)", flush=True)
    if args.stage in ("all", "e12"):
        print("== E1/E2 ==", flush=True)
        stage_e12()
        print(f"E1/E2 done ({time.time() - t0:.0f} s)", flush=True)
    if args.stage in ("all", "e3"):
        print("== E3 ==", flush=True)
        stage_e3()
        print(f"E3 done ({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
