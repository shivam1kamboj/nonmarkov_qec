"""v2 pilot (docs/v2_design_note.md section 2.5, "Pilot rule").

White arms only, blind decoder (D0) only: p_0 in geomspace(1e-3, 6e-3, 8),
shots = 2000, N_traj = 40, d in {3, 5}, separate pilot seed base. Each
configuration's white threshold is rounded to 2 significant figures and
fixes that configuration's production p_0 grid. No OU-arm rate informs any
grid. If the white crossing is not bracketed, re-run once on
geomspace(5e-4, 1.2e-2, 12).

A second, separate step times one OU point per configuration with the full
decoder ladder (compute sizing only; rates discarded).

Run from the repo root:
    uv run python scripts/v2_pilot.py
Writes docs/figures/v2/pilot_summary.csv, pilot.json.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from v2_common import (
    CONFIGS,
    DISTANCES,
    EXP_PILOT,
    OUT,
    PILOT_BASE,
    Cell,
    boot_rng,
    round_sig,
    run_cell_timed,
    run_cells,
    threshold_for,
    write_summary,
)

GRID = np.geomspace(1e-3, 6e-3, 8)
GRID_RETRY = np.geomspace(5e-4, 1.2e-2, 12)
SHOTS, N_TRAJ = 2000, 40
TIMING_TAU_ARM = 3
TIMING_SHOTS, TIMING_TRAJ = 4000, 8


def pilot_cells(cfg: int, grid: np.ndarray, attempt: int) -> list[Cell]:
    return [
        Cell(exp=EXP_PILOT, cfg=cfg, arm=0, distance=d, i_p0=100 * attempt + i, p_0=float(p),
             shots=SHOTS, n_traj=N_TRAJ, decoders=("blind",), base=PILOT_BASE)
        for d in DISTANCES
        for i, p in enumerate(grid)
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cells = [c for cfg in CONFIGS for c in pilot_cells(cfg, GRID, 0)]
    results = run_cells(cells)
    p_hat: dict[str, dict[str, object]] = {}
    all_results = list(results)
    for cfg, plc in CONFIGS.items():
        rows = [x for x in results if x[0].cfg == cfg]
        est = threshold_for(rows, "blind", boot_rng(PILOT_BASE, (EXP_PILOT, cfg, 0)))
        attempt = 0
        if math.isnan(est.p_th):
            print(f"[{plc.label}] not bracketed on the pilot grid: retrying", flush=True)
            attempt = 1
            rows = run_cells(pilot_cells(cfg, GRID_RETRY, 1))
            all_results += rows
            est = threshold_for(rows, "blind", boot_rng(PILOT_BASE, (EXP_PILOT, cfg, 1)))
        p_hat[plc.label] = {
            "cfg": cfg,
            "p_th": est.p_th,
            "ci": [est.ci_lo, est.ci_hi],
            "n_boot_valid": est.n_boot_valid,
            "p_hat_2sf": round_sig(est.p_th, 2),
            "attempt": attempt,
        }
        print(f"[{plc.label}] white D0 p_th = {est.p_th:.4e} CI [{est.ci_lo:.4e}, "
              f"{est.ci_hi:.4e}] -> p_hat = {round_sig(est.p_th, 2):.2e}", flush=True)
    write_summary(OUT / "pilot_summary.csv", all_results)
    t_pilot = time.time() - t0

    # Timing only (rates discarded): OU tau_c = 20, full ladder, at p_hat.
    timing_cells = [
        Cell(exp=EXP_PILOT, cfg=cfg, arm=TIMING_TAU_ARM, distance=d, i_p0=999,
             p_0=float(p_hat[plc.label]["p_hat_2sf"]) if not math.isnan(
                 float(p_hat[plc.label]["p_hat_2sf"])) else 3.3e-3,  # type: ignore[arg-type]
             shots=TIMING_SHOTS, n_traj=TIMING_TRAJ, decoders=("blind", "oracle", "aware"),
             base=PILOT_BASE)
        for cfg, plc in CONFIGS.items()
        for d in DISTANCES
    ]
    timing: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for cell, _res, secs in ex.map(run_cell_timed, timing_cells):
            per = secs / (cell.shots * cell.n_traj)
            timing[f"{CONFIGS[cell.cfg].label}_d{cell.distance}"] = per
            print(f"[timing] {CONFIGS[cell.cfg].label} d={cell.distance}: "
                  f"{secs:.1f} s for {cell.n_traj}x{cell.shots} -> {per * 1e6:.1f} us/shot",
                  flush=True)
    (OUT / "pilot.json").write_text(json.dumps(
        {"p_hat": p_hat, "sec_per_shot_full_ladder": timing,
         "pilot_wall_s": t_pilot, "grid": GRID.tolist(), "shots": SHOTS, "n_traj": N_TRAJ},
        indent=2))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
