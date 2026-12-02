"""Shared configuration and helpers for the v2 production drivers (scripts/v2_*.py).

Everything here is LOCKED by docs/v2_design_note.md section 2.5. Changing a
value after the design note's approval is a protocol violation.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import csv
import math
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nonmarkov_qec.benchmarks.sweep_v2 import PointResult, point_seed, run_point_v2
from nonmarkov_qec.benchmarks.threshold import ThresholdEstimate, crossing_threshold
from nonmarkov_qec.noise.ornstein_uhlenbeck import OUProcess
from nonmarkov_qec.noise.placement import Placement, SampledProcess
from nonmarkov_qec.noise.white import WhiteNoiseProcess

OUT = Path("docs/figures/v2")

M = 0.5
SIGMA = 1.0
DISTANCES = (3, 5)
N_BOOT = 4000

# Configurations: integer key (seed spawn) -> (label, placement).
CONFIGS: dict[int, Placement] = {
    0: Placement(),
    1: Placement(measurement=True, two_qubit=True),
    2: Placement(measurement=True, two_qubit=True, rho=0.5),
    3: Placement(measurement=True, two_qubit=True, rho=1.0),
}
A_CONFIGS = (1, 2, 3)

# Arms: integer key -> tau_c in moments (None = white).
ARMS: dict[int, float | None] = {0: None, 1: 0.2, 2: 2.0, 3: 20.0, 4: 200.0}

V1_GRID = np.array([2.0, 2.6, 3.2, 3.8, 4.4, 5.2, 6.2]) * 1e-3
A_MULTIPLIERS = np.geomspace(0.55, 1.45, 9)
V1_P0_LAMBDA = 1.7e-3

PROD_BASE = 20261201
PILOT_BASE = 20261130
EXP_E12, EXP_E3, EXP_E4, EXP_PILOT = 1, 3, 4, 0
BOOT_KEY = 99


def process_for(arm: int) -> SampledProcess:
    tau = ARMS[arm]
    return WhiteNoiseProcess(sigma_total=SIGMA) if tau is None else OUProcess(tau, SIGMA)


def arm_label(arm: int) -> str:
    tau = ARMS[arm]
    return "white" if tau is None else f"ou_tau{tau:g}"


@dataclass(frozen=True)
class Cell:
    """One grid point to run. ``key`` is the full seed spawn key."""

    exp: int
    cfg: int
    arm: int
    distance: int
    i_p0: int
    p_0: float
    shots: int
    n_traj: int
    decoders: tuple[str, ...]
    base: int

    @property
    def key(self) -> tuple[int, ...]:
        return (self.exp, self.cfg, self.arm, self.distance, self.i_p0)

    @property
    def seed(self) -> int:
        return point_seed(self.base, self.key)


def run_cell(cell: Cell) -> tuple[Cell, PointResult]:
    plc = CONFIGS[cell.cfg]
    p_2q = cell.p_0 if plc.two_qubit else None
    res = run_point_v2(
        process_for(cell.arm),
        arm_label(cell.arm),
        cell.distance,
        cell.p_0,
        m=M,
        sigma=SIGMA,
        placement=plc,
        p_meas=cell.p_0,
        p_2q=p_2q,
        shots=cell.shots,
        n_traj=cell.n_traj,
        seed=cell.seed,
        decoders=cell.decoders,
        tau_c=ARMS[cell.arm],
    )
    return cell, res


def run_cells(
    cells: Sequence[Cell], *, workers: int = 8, log: bool = True
) -> list[tuple[Cell, PointResult]]:
    """Run cells in a process pool; results are returned in input order."""
    out: dict[int, tuple[Cell, PointResult]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_cell, c): i for i, c in enumerate(cells)}
        for n_done, fut in enumerate(as_completed(futs), start=1):
            i = futs[fut]
            out[i] = fut.result()
            if log and (n_done % max(1, len(cells) // 20) == 0 or n_done == len(cells)):
                print(f"  {n_done}/{len(cells)} cells done", flush=True)
    return [out[i] for i in range(len(cells))]


RAW_FIELDS = ["exp", "cfg", "arm", "distance", "i_p0", "p_0", "seed", "traj"]
SUMMARY_FIELDS = ["exp", "config", "cfg", "arm", "model", "rho", "tau_c", "distance", "i_p0",
                  "p_0", "shots", "n_traj", "seed", "decoder", "rate", "stderr"]


def write_raw(path: Path, results: Iterable[tuple[Cell, PointResult]]) -> None:
    """Wide raw table: one row per (cell, trajectory), one ``errors_<decoder>`` column each.

    Per-trajectory rate = errors / shots (shots in the summary CSV).
    """
    rows = list(results)
    decs = rows[0][1].decoders if rows else ()
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([*RAW_FIELDS, *(f"errors_{d}" for d in decs)])
        for cell, r in rows:
            assert r.decoders == decs
            for t in range(r.n_traj):
                w.writerow([cell.exp, cell.cfg, cell.arm, r.distance, cell.i_p0, repr(r.p_0),
                            r.seed, t, *(int(r.errors[j, t]) for j in range(len(decs)))])


def write_summary(path: Path, results: Iterable[tuple[Cell, PointResult]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SUMMARY_FIELDS)
        for cell, r in results:
            for dec in r.decoders:
                w.writerow([cell.exp, r.config, cell.cfg, cell.arm, r.model, r.rho, r.tau_c,
                            r.distance, cell.i_p0, repr(r.p_0), r.shots, r.n_traj, r.seed,
                            dec, repr(r.rate(dec)), repr(r.stderr(dec))])


def threshold_for(
    results: Sequence[tuple[Cell, PointResult]], decoder: str, rng: np.random.Generator
) -> ThresholdEstimate:
    """Crossing threshold from one arm's d=3 / d=5 curves (same p_0 grid)."""
    curves: dict[int, list[tuple[float, float, float]]] = {3: [], 5: []}
    for _cell, r in results:
        curves[r.distance].append((r.p_0, r.rate(decoder), r.stderr(decoder)))
    lo = sorted(curves[3])
    hi = sorted(curves[5])
    p0 = np.array([x[0] for x in lo])
    assert np.allclose(p0, [x[0] for x in hi])
    return crossing_threshold(
        p0,
        np.array([x[1] for x in lo]),
        np.array([x[2] for x in lo]),
        np.array([x[1] for x in hi]),
        np.array([x[2] for x in hi]),
        rng=rng,
        n_boot=N_BOOT,
        ci=0.95,
    )


def boot_rng(base: int, key: Sequence[int]) -> np.random.Generator:
    """Bootstrap generator: the point key with a trailing 99 (design note 2.5)."""
    return np.random.default_rng(np.random.SeedSequence(base, spawn_key=(*key, BOOT_KEY)))


def round_sig(x: float, sig: int = 2) -> float:
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))



def run_cell_timed(cell: Cell) -> tuple[Cell, PointResult, float]:
    """``run_cell`` plus its single-process wall time in seconds."""
    import time

    t0 = time.perf_counter()
    c, r = run_cell(cell)
    return c, r, time.perf_counter() - t0
