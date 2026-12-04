"""v2 analysis: thresholds, claim verdicts C1-C4 / E4, recovery R, Lambda, figures.

Reads docs/figures/v2/{e4,e12,e3}_{raw,summary}.csv written by
scripts/v2_production.py and applies the criteria LOCKED in
docs/v2_design_note.md section 2. Nothing here is tuned to the data.

Run from the repo root:
    uv run python scripts/v2_analysis.py
Writes docs/figures/v2/{thresholds,points,recovery,lambda}.csv, claims.json,
and the v2 figures (DPI 300).
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from v2_common import (
    A_CONFIGS,
    ARMS,
    BOOT_KEY,
    CONFIGS,
    EXP_E3,
    EXP_E4,
    EXP_E12,
    N_BOOT,
    OUT,
    PROD_BASE,
    arm_label,
)

from nonmarkov_qec.benchmarks.paired import (
    holm,
    one_sided_p,
    paired_difference,
    recovery_fraction,
    sign_test_p,
)

DECS = ("blind", "oracle", "aware")
DLABEL = {"blind": "D0 blind", "oracle": "D1 oracle", "aware": "D2 aware"}
Z4 = 4.0
SIGN_ALPHA = 3e-5
SPARSE_MIN = 10
V1_TABLE = {0: (3.24e-3, 3.48e-3), 1: (3.10e-3, 3.29e-3), 4: (3.20e-3, 3.46e-3)}
CFG_LABEL = {0: "V1", 1: "A12", 2: "A123-rho0.5", 3: "A123-rho1.0"}
DPI = 300


@dataclass
class Point:
    exp: int
    cfg: int
    arm: int
    distance: int
    i_p0: int
    p_0: float
    shots: int
    seed: int
    errors: dict[str, list[int]] = field(default_factory=dict)

    def rates(self, dec: str) -> np.ndarray:
        return np.asarray(self.errors[dec], dtype=np.float64) / self.shots

    def rate(self, dec: str) -> float:
        return float(self.rates(dec).mean())

    def stderr(self, dec: str) -> float:
        r = self.rates(dec)
        return float(r.std(ddof=1) / math.sqrt(r.size)) if r.size > 1 else 0.0

    @property
    def key(self) -> tuple[int, int, int, int, int]:
        return (self.exp, self.cfg, self.arm, self.distance, self.i_p0)


def load(stage: str) -> dict[tuple[int, int, int, int, int], Point]:
    shots: dict[tuple[int, ...], int] = {}
    with (OUT / f"{stage}_summary.csv").open() as fh:
        for row in csv.DictReader(fh):
            k = tuple(int(row[c]) for c in ("exp", "cfg", "arm", "distance", "i_p0"))
            shots[k] = int(row["shots"])
    pts: dict[tuple[int, int, int, int, int], Point] = {}
    with (OUT / f"{stage}_raw.csv").open() as fh:
        for row in csv.DictReader(fh):
            k = tuple(int(row[c]) for c in ("exp", "cfg", "arm", "distance", "i_p0"))
            if k not in pts:
                pts[k] = Point(*k, p_0=float(row["p_0"]), shots=shots[k],  # type: ignore[misc]
                               seed=int(row["seed"]), errors={d: [] for d in DECS})
            for d in DECS:
                pts[k].errors[d].append(int(row[f"errors_{d}"]))
    return pts


# --------------------------------------------------------------- thresholds
def _first_crossing(p0: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Identical to nonmarkov_qec.benchmarks.threshold._first_crossing."""
    g = hi - lo
    idx = np.where(np.diff(np.sign(g)) > 0)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    g0, g1 = float(g[i]), float(g[i + 1])
    return float(p0[i] + (p0[i + 1] - p0[i]) * (-g0) / (g1 - g0))


@dataclass
class Threshold:
    p_th: float
    ci_lo: float
    ci_hi: float
    n_valid: int
    boots: np.ndarray
    p_min: float
    p_max: float
    g_sign: int  # +1: d5 worse everywhere; -1: d5 better everywhere; 0: mixed

    @property
    def frac_valid(self) -> float:
        return self.n_valid / N_BOOT

    def describe(self) -> str:
        if math.isnan(self.p_th):
            if self.g_sign > 0:
                return f"< {self.p_min:.3e} (unbracketed)"
            if self.g_sign < 0:
                return f"> {self.p_max:.3e} (unbracketed)"
            return "no crossing"
        return f"{self.p_th:.3e} [{self.ci_lo:.3e}, {self.ci_hi:.3e}]"


def threshold(pts: list[Point], dec: str, rng: np.random.Generator) -> Threshold:
    """Same estimator and RNG consumption as v1 ``crossing_threshold`` (n_boot=4000, 95%)."""
    p3 = sorted((p for p in pts if p.distance == 3), key=lambda p: p.p_0)
    p5 = sorted((p for p in pts if p.distance == 5), key=lambda p: p.p_0)
    p0 = np.array([p.p_0 for p in p3])
    assert np.allclose(p0, [p.p_0 for p in p5])
    r3 = np.array([p.rate(dec) for p in p3])
    s3 = np.array([p.stderr(dec) for p in p3])
    r5 = np.array([p.rate(dec) for p in p5])
    s5 = np.array([p.stderr(dec) for p in p5])
    pth = _first_crossing(p0, r3, r5)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        boots[b] = _first_crossing(
            p0, np.clip(rng.normal(r3, s3), 0.0, None), np.clip(rng.normal(r5, s5), 0.0, None)
        )
    valid = boots[~np.isnan(boots)]
    lo, hi = (np.percentile(valid, [2.5, 97.5]) if valid.size else (np.nan, np.nan))
    g = r5 - r3
    sign = 1 if np.all(g > 0) else (-1 if np.all(g < 0) else 0)
    return Threshold(pth, float(lo), float(hi), int(valid.size), boots, float(p0.min()),
                     float(p0.max()), sign)


def boot_rng(key: tuple[int, ...]) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(PROD_BASE, spawn_key=(*key, BOOT_KEY)))


def thr_key(exp: int, cfg: int, arm: int, dec: str) -> tuple[int, ...]:
    j = DECS.index(dec)
    return (exp, cfg, arm) if j == 0 else (exp, cfg, arm, j)


def delta_ci(a: Threshold, b: Threshold) -> tuple[float, float, int]:
    """95% CI of a - b from the independent bootstrap samples (both valid)."""
    ok = ~np.isnan(a.boots) & ~np.isnan(b.boots)
    if not ok.any():
        return float("nan"), float("nan"), 0
    d = a.boots[ok] - b.boots[ok]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi), int(ok.sum())


def ci_overlap(a: Threshold, b: Threshold) -> bool:
    return bool(a.ci_lo <= b.ci_hi and b.ci_lo <= a.ci_hi)


# ------------------------------------------------------------- paired tests
def paired_violation(a: np.ndarray, b: np.ndarray, errs_a: np.ndarray, errs_b: np.ndarray
                     ) -> tuple[bool, str, float, float, float]:
    """Is mean(a - b) > 4 se?  Sparse fallback: exact sign test on pooled net counts.

    Returns (violation, method, mean, se, p_or_z).
    """
    mean, se = paired_difference(a, b)
    diff = errs_a.astype(np.int64) - errs_b.astype(np.int64)
    if np.count_nonzero(diff) < SPARSE_MIN:
        n_pos = int(diff[diff > 0].sum())
        n_neg = int(-diff[diff < 0].sum())
        p = sign_test_p(n_pos, n_neg)
        return p < SIGN_ALPHA, "sign", mean, se, p
    z = mean / se if se > 0 else (math.inf if mean > 0 else 0.0)
    return z > Z4, "z", mean, se, z


def main() -> None:
    pts = {**load("e4"), **load("e12"), **load("e3")}
    groups: dict[tuple[int, int, int], list[Point]] = defaultdict(list)
    for p in pts.values():
        groups[(p.exp, p.cfg, p.arm)].append(p)

    # ------------------------------------------------------- thresholds
    thr: dict[tuple[int, int, int, str], Threshold] = {}
    for (exp, cfg, arm), g in groups.items():
        if exp == EXP_E3:
            continue
        for dec in DECS:
            thr[(exp, cfg, arm, dec)] = threshold(g, dec, boot_rng(thr_key(exp, cfg, arm, dec)))
    with (OUT / "thresholds.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["exp", "config", "arm", "tau_c", "decoder", "p_th", "ci_lo", "ci_hi",
                    "frac_boot_valid", "p_min", "p_max", "g_sign"])
        for (exp, cfg, arm, dec), t in sorted(thr.items()):
            w.writerow([exp, CFG_LABEL[cfg], arm_label(arm), ARMS[arm], dec, repr(t.p_th),
                        repr(t.ci_lo), repr(t.ci_hi), t.frac_valid, t.p_min, t.p_max, t.g_sign])

    claims: dict[str, object] = {}

    # ------------------------------------------------------------- E4
    e4: dict[str, object] = {}
    ok_ii = True
    for arm, (lo, hi) in V1_TABLE.items():
        t = thr[(EXP_E4, 0, arm, "blind")]
        ov = t.ci_lo <= hi and lo <= t.ci_hi
        ok_ii &= bool(ov)
        e4[f"ii_{arm_label(arm)}"] = {"p_th": t.p_th, "ci": [t.ci_lo, t.ci_hi],
                                      "v1_ci": [lo, hi], "overlap": bool(ov)}
    e4["ii_verdict"] = "PASS" if ok_ii else "FAIL"
    ok_iv = True
    for dec in DECS:
        ov = ci_overlap(thr[(EXP_E4, 0, 1, dec)], thr[(EXP_E4, 0, 0, dec)])
        ok_iv &= ov
        e4[f"iv_{dec}"] = bool(ov)
    e4["iv_verdict"] = "PASS" if ok_iv else "FAIL"
    claims["E4"] = e4

    # ------------------------------------------------------------- C1
    c1: dict[str, object] = {}
    for cfg in A_CONFIGS:
        white = thr[(EXP_E12, cfg, 0, "blind")]
        t200 = thr[(EXP_E12, cfg, 4, "blind")]
        t02 = thr[(EXP_E12, cfg, 1, "blind")]
        inconclusive = []
        for name, t in (("white", white), ("tau200", t200), ("tau0.2", t02)):
            bracketed = not math.isnan(t.p_th)
            if bracketed and t.frac_valid < 0.9:
                inconclusive.append(name)
            if not bracketed and t.g_sign == 0:
                inconclusive.append(name)
        # (a) tau=200 CI entirely below white CI (or the unbracketed record below it)
        if math.isnan(t200.p_th) and t200.g_sign > 0:
            a = t200.p_min < white.ci_lo
        else:
            a = t200.ci_hi < white.ci_lo
        d_lo, d_hi, _ = delta_ci(t02, white)
        b = d_lo <= 0.0 <= d_hi
        # tau*: smallest tau with non-overlap below white
        tau_star = None
        for arm in (1, 2, 3, 4):
            t = thr[(EXP_E12, cfg, arm, "blind")]
            below = (t.p_min < white.ci_lo) if (math.isnan(t.p_th) and t.g_sign > 0) \
                else (t.ci_hi < white.ci_lo)
            if below:
                tau_star = ARMS[arm]
                break
        deltas = {}
        for arm in (1, 2, 3, 4):
            lo_, hi_, n_ = delta_ci(thr[(EXP_E12, cfg, arm, "blind")], white)
            t = thr[(EXP_E12, cfg, arm, "blind")]
            deltas[arm_label(arm)] = {"delta": t.p_th - white.p_th, "ci": [lo_, hi_],
                                      "n_pairs": n_}
        verdict = "INCONCLUSIVE" if inconclusive else ("PASS" if (a and b) else "FAIL")
        c1[CFG_LABEL[cfg]] = {"verdict": verdict, "a_tau200_below_white": bool(a),
                              "b_tau0.2_returns_to_white": bool(b),
                              "inconclusive_arms": inconclusive, "tau_star": tau_star,
                              "white": white.describe(), "tau200": t200.describe(),
                              "tau0.2": t02.describe(), "delta_p_th": deltas}
    c1["headline"] = c1["A12"]["verdict"]  # type: ignore[index]
    claims["C1"] = c1

    # ------------------------------------------------------- per-point rows
    point_rows = []
    c2_viol = []
    c4_viol = []
    c4_twosided = []
    n_c2_tests = 0
    for p in sorted(pts.values(), key=lambda q: q.key):
        r = {d: p.rates(d) for d in DECS}
        e = {d: np.asarray(p.errors[d]) for d in DECS}
        v12 = paired_violation(r["oracle"], r["aware"], e["oracle"], e["aware"])
        v20 = paired_violation(r["aware"], r["blind"], e["aware"], e["blind"])
        m02, se02 = paired_difference(r["blind"], r["aware"])
        m01, se01 = paired_difference(r["blind"], r["oracle"])
        row = {"exp": p.exp, "config": CFG_LABEL[p.cfg], "arm": arm_label(p.arm),
               "tau_c": ARMS[p.arm], "distance": p.distance, "i_p0": p.i_p0, "p_0": p.p_0,
               **{f"rate_{d}": p.rate(d) for d in DECS},
               **{f"se_{d}": p.stderr(d) for d in DECS},
               "d0_minus_d2": m02, "se_d0_minus_d2": se02,
               "d0_minus_d1": m01, "se_d0_minus_d1": se01,
               "c2_d1_d2_method": v12[1], "c2_d1_d2_violation": v12[0],
               "c2_d2_d0_method": v20[1], "c2_d2_d0_violation": v20[0]}
        point_rows.append(row)
        if p.exp in (EXP_E12, EXP_E3):
            n_c2_tests += 2
            for name, v in (("D1>D2", v12), ("D2>D0", v20)):
                if v[0]:
                    c2_viol.append({"point": list(p.key), "config": CFG_LABEL[p.cfg],
                                    "arm": arm_label(p.arm), "test": name, "method": v[1],
                                    "mean": v[2], "se": v[3], "stat": v[4]})
        in_c4 = p.cfg == 0 or p.arm in (0, 1)
        if in_c4:
            if v20[0]:
                c4_viol.append({"point": list(p.key), "config": CFG_LABEL[p.cfg],
                                "arm": arm_label(p.arm), "method": v20[1], "mean": v20[2],
                                "se": v20[3]})
            m, se = paired_difference(r["aware"], r["blind"])
            if se > 0 and abs(m) > Z4 * se:
                c4_twosided.append({"point": list(p.key), "config": CFG_LABEL[p.cfg],
                                    "arm": arm_label(p.arm), "d2_minus_d0": m, "se": se})
    with (OUT / "points.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(point_rows[0]))
        w.writeheader()
        w.writerows(point_rows)

    claims["C2"] = {"verdict": "PASS" if not c2_viol else "FAIL", "n_tests": n_c2_tests,
                    "violations": c2_viol}

    # ------------------------------------------------------------- C4
    c4_thr = []
    for (exp, cfg, arm, dec), t in thr.items():
        if dec != "aware" or not (cfg == 0 or arm in (0, 1)):
            continue
        t0 = thr[(exp, cfg, arm, "blind")]
        if not ci_overlap(t, t0):
            c4_thr.append({"exp": exp, "config": CFG_LABEL[cfg], "arm": arm_label(arm),
                           "d2": t.describe(), "d0": t0.describe()})
    claims["C4"] = {"verdict": "PASS" if not (c4_viol or c4_thr) else "FAIL",
                    "point_violations": c4_viol, "threshold_non_overlap": c4_thr,
                    "two_sided_disagreements_reported": c4_twosided}

    # ------------------------------------------------------------- C3 / R
    rec_rows = []
    primaries = []
    for p in sorted(pts.values(), key=lambda q: q.key):
        if p.distance != 5 or p.exp == EXP_E4:
            continue
        est = recovery_fraction(p.rates("blind"), p.rates("oracle"), p.rates("aware"),
                                rng=boot_rng(p.key), n_boot=N_BOOT)
        primary = (p.cfg in A_CONFIGS and p.arm in (3, 4)
                   and ((p.exp == EXP_E12 and p.i_p0 == 4) or p.exp == EXP_E3))
        row = {"exp": p.exp, "config": CFG_LABEL[p.cfg], "arm": arm_label(p.arm),
               "tau_c": ARMS[p.arm], "i_p0": p.i_p0, "p_0": p.p_0, "R": est.r,
               "ci_lo": est.ci_lo, "ci_hi": est.ci_hi, "num": est.num_mean,
               "num_se": est.num_se, "den": est.den_mean, "den_se": est.den_se,
               "evaluable": est.evaluable, "primary": primary,
               "p_one_sided": one_sided_p(est.num_mean, est.num_se)}
        rec_rows.append(row)
        if primary:
            primaries.append(row)
    evaluable = [r for r in primaries if r["evaluable"]]
    if evaluable:
        rej = holm(np.array([r["p_one_sided"] for r in evaluable]), alpha=0.05)
        for r, k in zip(evaluable, rej, strict=True):
            r["holm_significant"] = bool(k)
        n_sig = int(rej.sum())
        if n_sig == len(evaluable):
            c3v = "PASS"
        elif n_sig == 0:
            c3v = "FAIL (NULL)"
        else:
            c3v = "FAIL (PARTIAL)"
    else:
        c3v = "INCONCLUSIVE"
    with (OUT / "recovery.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[*rec_rows[0], "holm_significant"])
        w.writeheader()
        w.writerows(rec_rows)
    claims["C3"] = {"verdict": c3v, "n_primary": len(primaries), "n_evaluable": len(evaluable),
                    "primary_points": primaries}

    # ----------------------------------------------------------- Lambda (E3)
    lam_rows = []
    for (exp, cfg, arm), g in sorted(groups.items()):
        if exp != EXP_E3:
            continue
        p3 = next(p for p in g if p.distance == 3)
        p5 = next(p for p in g if p.distance == 5)
        rng = boot_rng((EXP_E3, cfg, arm, 0, 0))
        for dec in DECS:
            r3, r5 = p3.rates(dec), p5.rates(dec)
            lam = r3.mean() / r5.mean() if r5.mean() > 0 else float("nan")
            i3 = rng.integers(0, r3.size, size=(N_BOOT, r3.size))
            i5 = rng.integers(0, r5.size, size=(N_BOOT, r5.size))
            with np.errstate(divide="ignore", invalid="ignore"):
                b = r3[i3].mean(axis=1) / r5[i5].mean(axis=1)
            b = b[np.isfinite(b)]
            lo, hi = np.percentile(b, [2.5, 97.5]) if b.size else (np.nan, np.nan)
            lam_rows.append({"config": CFG_LABEL[cfg], "arm": arm_label(arm),
                             "tau_c": ARMS[arm], "p_0": p3.p_0, "decoder": dec,
                             "pL_d3": r3.mean(), "pL_d5": r5.mean(), "Lambda": lam,
                             "ci_lo": float(lo), "ci_hi": float(hi)})
    with (OUT / "lambda.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lam_rows[0]))
        w.writeheader()
        w.writerows(lam_rows)

    (OUT / "claims.json").write_text(json.dumps(claims, indent=2, default=float))
    figures(thr, rec_rows, lam_rows, pts)
    print("E4(ii):", e4["ii_verdict"], " E4(iv):", e4["iv_verdict"])
    for cfg in A_CONFIGS:
        c = c1[CFG_LABEL[cfg]]
        print(f"C1 {CFG_LABEL[cfg]}: {c['verdict']}  (a)={c['a_tau200_below_white']} "  # type: ignore[index]
              f"(b)={c['b_tau0.2_returns_to_white']} tau*={c['tau_star']}")  # type: ignore[index]
    print("C2:", claims["C2"]["verdict"], f"({len(c2_viol)} violations / {n_c2_tests} tests)")  # type: ignore[index]
    print("C3:", c3v, f"({len(evaluable)}/{len(primaries)} primary points evaluable)")
    print("C4:", claims["C4"]["verdict"],  # type: ignore[index]
          f"({len(c4_viol)} point violations, {len(c4_thr)} threshold non-overlaps)")


# ------------------------------------------------------------------ figures
TAU_X = {1: 0.2, 2: 2.0, 3: 20.0, 4: 200.0}
COLORS = {"blind": "#1f4e79", "oracle": "#2e7d32", "aware": "#c55a11"}


def _pt(t: Threshold) -> tuple[float, float, float]:
    return t.p_th, t.p_th - t.ci_lo, t.ci_hi - t.p_th


def figures(thr: dict[tuple[int, int, int, str], Threshold], rec_rows: list[dict[str, object]],
            lam_rows: list[dict[str, object]], pts: dict[tuple[int, ...], Point]) -> None:
    # Fig 1: C1 -- D0 threshold vs tau_c per configuration, white band.
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
    for ax, (cfg, exp) in zip(axes, [(0, EXP_E4), (1, EXP_E12), (2, EXP_E12), (3, EXP_E12)],
                              strict=True):
        for dec in DECS:
            w = thr[(exp, cfg, 0, dec)]
            if dec == "blind":
                ax.axhspan(w.ci_lo * 1e3, w.ci_hi * 1e3, color="0.85", label="white D0 95% CI")
            xs, ys, el, eh = [], [], [], []
            for arm, x in TAU_X.items():
                t = thr[(exp, cfg, arm, dec)]
                if math.isnan(t.p_th):
                    continue
                xs.append(x * {"blind": 1.0, "oracle": 1.12, "aware": 0.89}[dec])
                ys.append(t.p_th * 1e3)
                # Percentile CI need not contain the point estimate: clip bars at 0.
                el.append(max(t.p_th - t.ci_lo, 0.0) * 1e3)
                eh.append(max(t.ci_hi - t.p_th, 0.0) * 1e3)
            ax.errorbar(xs, ys, yerr=[el, eh], fmt="o-", ms=4, capsize=2, color=COLORS[dec],
                        label=DLABEL[dec])
        ax.set_xscale("log")
        ax.set_xlim(0.1, 400)
        ax.set_title(CFG_LABEL[cfg])
        ax.set_xlabel(r"$\tau_c$ (moments)")
    axes[0].set_ylabel(r"$p_\mathrm{th}$ ($\times10^{-3}$)")
    qs_path = OUT / "quasistatic_check.csv"
    if qs_path.exists():
        # Post-hoc quasi-static prediction (scripts/v2_quasistatic_check.py).
        with qs_path.open(newline="") as fh:
            qs = {r["limit"]: float(r["p_th"]) for r in csv.DictReader(fh)}
        axes[3].axhline(qs["quasi_static_rho1"] * 1e3, color="k", lw=1, ls=":",
                        label=r"quasi-static prediction ($\rho=1$, post hoc)")
    handles, labels = axes[3].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncol=5, loc="lower center")
    fig.suptitle("Matched-marginal thresholds vs correlation time (d=3/5 crossing, 95% CI)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "thresholds_vs_tau.png", dpi=DPI)
    plt.close(fig)

    # Fig 2: recovery fraction R at the C3 primary points.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (exp, title) in zip(axes, [(EXP_E12, r"d=5, 5th grid point ($0.89\,\hat p_{th}$)"),
                                       (EXP_E3, r"d=5, $p_0^\Lambda$ (sub-threshold)")],
                                strict=True):
        for k, cfg in enumerate(A_CONFIGS):
            rows = [r for r in rec_rows if r["exp"] == exp and r["config"] == CFG_LABEL[cfg]
                    and (exp == EXP_E3 or r["i_p0"] == 4) and r["arm"] != "white"]
            rows.sort(key=lambda r: float(r["tau_c"]))  # type: ignore[arg-type]
            x = np.array([float(r["tau_c"]) for r in rows]) * (1 + 0.08 * (k - 1))  # type: ignore[arg-type]
            y = np.array([float(r["R"]) for r in rows])  # type: ignore[arg-type]
            lo = np.array([float(r["ci_lo"]) for r in rows])  # type: ignore[arg-type]
            hi = np.array([float(r["ci_hi"]) for r in rows])  # type: ignore[arg-type]
            ok = np.isfinite(y) & np.array([bool(r["evaluable"]) for r in rows])
            ax.errorbar(x[ok], y[ok], yerr=[np.maximum(y - lo, 0)[ok], np.maximum(hi - y, 0)[ok]], fmt="o-", ms=4,
                        capsize=2, label=CFG_LABEL[cfg])
        ax.axhline(0, color="k", lw=0.6)
        ax.axhline(1, color="k", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(0.1, 400)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$\tau_c$ (moments)")
    axes[0].set_ylabel(r"$R=(p_L^{D0}-p_L^{D2})/(p_L^{D0}-p_L^{D1})$")
    axes[0].legend(fontsize=8)
    fig.suptitle("Recovery fraction (evaluable points only; paired-bootstrap 95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "recovery_vs_tau.png", dpi=DPI)
    plt.close(fig)

    # Fig 3: Lambda per decoder vs tau_c.
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, cfg in zip(axes, CONFIGS, strict=True):
        for dec in DECS:
            rows = [r for r in lam_rows if r["config"] == CFG_LABEL[cfg]
                    and r["decoder"] == dec and r["arm"] != "white"]
            rows.sort(key=lambda r: float(r["tau_c"]))  # type: ignore[arg-type]
            x = np.array([float(r["tau_c"]) for r in rows])  # type: ignore[arg-type]
            x = x * {"blind": 1.0, "oracle": 1.12, "aware": 0.89}[dec]
            y = np.array([float(r["Lambda"]) for r in rows])  # type: ignore[arg-type]
            lo = np.array([float(r["ci_lo"]) for r in rows])  # type: ignore[arg-type]
            hi = np.array([float(r["ci_hi"]) for r in rows])  # type: ignore[arg-type]
            ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], fmt="o-", ms=4, capsize=2,
                        color=COLORS[dec], label=DLABEL[dec])
            w = next(r for r in lam_rows if r["config"] == CFG_LABEL[cfg]
                     and r["decoder"] == dec and r["arm"] == "white")
            ax.axhline(float(w["Lambda"]), color=COLORS[dec], lw=0.8, ls="--")  # type: ignore[arg-type]
        ax.set_xscale("log")
        ax.set_xlim(0.1, 400)
        ax.set_title(f"{CFG_LABEL[cfg]}  ($p_0$={float(rows[0]['p_0'])*1e3:.2f}e-3)")  # type: ignore[arg-type]
        ax.set_xlabel(r"$\tau_c$ (moments)")
    axes[0].set_ylabel(r"$\Lambda = p_L^{d=3}/p_L^{d=5}$")
    axes[0].legend(fontsize=7)
    fig.suptitle("Sub-threshold suppression (dashed: white arm)")
    fig.tight_layout()
    fig.savefig(OUT / "lambda_vs_tau.png", dpi=DPI)
    plt.close(fig)

    # Fig 4: p_L curves, A12, white vs tau=200, all decoders.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, arm in zip(axes, (0, 4), strict=True):
        for dec in DECS:
            for d, ls in ((3, "--"), (5, "-")):
                pp = sorted((p for p in pts.values() if p.exp == EXP_E12 and p.cfg == 1
                             and p.arm == arm and p.distance == d), key=lambda p: p.p_0)
                pp = [p for p in pp if p.rate(dec) > 0]
                ax.errorbar([p.p_0 * 1e3 for p in pp], [p.rate(dec) for p in pp],
                            markerfacecolor="none", markersize={"blind": 8}.get(dec, 4),
                            yerr=[p.stderr(dec) for p in pp], fmt="o" + ls, capsize=2,
                            color=COLORS[dec], label=f"{DLABEL[dec]}, d={d}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.9, 1.2, 1.6, 2.2], labels=["0.9", "1.2", "1.6", "2.2"])
        ax.set_xticks([], minor=True)
        ax.set_title(f"A12, {arm_label(arm)}")
        ax.set_xlabel(r"$p_0$ ($\times10^{-3}$)")
    axes[0].set_ylabel(r"$p_L$")
    axes[0].legend(fontsize=6, ncol=2, handlelength=4)
    fig.tight_layout()
    fig.savefig(OUT / "curves_A12.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
